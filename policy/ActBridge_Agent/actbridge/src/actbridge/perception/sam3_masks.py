"""SAM 3 masks, in process or from a segmentation service, so the model's heavy dependencies stay out of the policy.

SAM 3 needs torch and pins numpy below 2, which the policy's environment does not have; the service runs in an
environment that does and answers over local HTTP. One service also serves every policy server on the machine,
so the checkpoint sits in GPU memory once. This file only needs numpy and Pillow (plus torch and `sam3` where the
model runs), and runs as a script without importing the rest of actbridge (it is not named sam3.py: a script's
own folder comes first on the import path, so that name would shadow the `sam3` package):

    python actbridge/src/actbridge/perception/sam3_masks.py --port 19500 --checkpoint /workspace/models/sam3/sam3.pt

Requests and replies are `.npz` bodies: `image` and either `prompt` or `point` ((row, col)) in, `masks`
([n, height, width] packed bits) and `scores` out, best first.
"""

from __future__ import annotations

import argparse
import io
import logging
import threading
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

LOGGER = logging.getLogger("actbridge.sam3")


@dataclass(frozen=True)
class Mask:
    mask: np.ndarray  # bool [height, width]
    score: float

    @property
    def pixels(self) -> int:
        return int(self.mask.sum())

    def centroid(self) -> tuple[float, float]:
        """(row, col) of the mask's center."""
        rows, cols = np.nonzero(self.mask)
        return float(rows.mean()), float(cols.mean())


class Sam3Segmenter:
    """SAM 3 in this process (`pip install sam3`, a checkpoint such as `sam3.pt`), loaded on first use.

    Text prompts use the image processor's concept prompt. A point prompt is a click for SAM 3's instance
    predictor (the SAM 1 task, `predict_inst`; a box prompt would instead be an exemplar of what to find, and
    returned only the box's own area).
    """

    takes_text = True

    def __init__(self, checkpoint: str, device: str = "cuda"):
        self.checkpoint, self.device = checkpoint, device
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> Any:
        if self._processor is None:
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model

            self._model = build_sam3_image_model(checkpoint_path=self.checkpoint, device=self.device,
                                                 enable_inst_interactivity=True)
            self._processor = Sam3Processor(self._model, device=self.device)
        return self._processor

    def segment(self, image: np.ndarray, prompt: str | None = None, point: tuple[float, float] | None = None) -> list[Mask]:
        import torch

        # SAM 3's weights run in bfloat16 on CUDA: outside autocast its first linear layer gets float input and
        # fails ("mat1 and mat2 must have the same dtype").
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if self.device.startswith("cuda") else torch.autocast("cpu", enabled=False)
        with torch.inference_mode(), autocast:
            return self._segment(image, prompt, point)

    def _segment(self, image: np.ndarray, prompt: str | None, point: tuple[float, float] | None) -> list[Mask]:
        from PIL import Image

        processor = self.load()
        image = np.asarray(image)[..., :3]
        height, width = image.shape[:2]
        state = processor.set_image(Image.fromarray(image))
        if prompt is not None:
            output = processor.set_text_prompt(state=state, prompt=prompt)
            masks, scores = output["masks"], output["scores"]
        elif point is not None:
            row, col = point
            masks, scores, _ = self._model.predict_inst(state, point_coords=np.array([[col, row]], dtype=np.float32),
                                                        point_labels=np.array([1]), multimask_output=True)
        else:
            raise ValueError("segment needs a prompt or a point")
        masks = np.asarray(_numpy(masks)).reshape(-1, height, width) > 0.5
        scores = np.asarray(_numpy(scores), dtype=np.float64).reshape(-1)
        return [Mask(masks[i], float(scores[i])) for i in np.argsort(-scores)]


def _numpy(value: Any) -> Any:
    detach = getattr(value, "detach", None)
    return detach().float().cpu().numpy() if detach is not None else value


def _pack(**arrays: Any) -> bytes:
    out = io.BytesIO()
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in arrays.items() if v is not None})
    return out.getvalue()


def _unpack(body: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(body), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


class HttpSegmenter:
    """A segmentation service's client (see the module docstring)."""

    takes_text = True

    def __init__(self, url: str, timeout: float = 60.0):
        self.url, self.timeout = url.rstrip("/") + "/segment", timeout

    def segment(self, image: np.ndarray, prompt: str | None = None, point: tuple[float, float] | None = None) -> list[Mask]:
        body = _pack(image=np.asarray(image, dtype=np.uint8)[..., :3], prompt=prompt,
                     point=None if point is None else np.asarray(point, dtype=np.float64))
        request = urllib.request.Request(self.url, data=body, method="POST", headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:  # noqa: S310 - a local service
            data = _unpack(reply.read())
        height, width = np.asarray(image).shape[:2]
        packed = data["masks"]
        masks = np.unpackbits(packed, axis=-1)[..., : height * width].reshape(-1, height, width).astype(bool) if packed.size else []
        return [Mask(m, float(s)) for m, s in zip(masks, data["scores"])]


def serve(segmenter: Sam3Segmenter, host: str, port: int) -> None:
    lock = threading.Lock()  # one model, one request at a time

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - http.server's name
            try:
                data = _unpack(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                prompt = str(data["prompt"]) if "prompt" in data else None
                point = tuple(float(v) for v in data["point"]) if "point" in data else None
                with lock:
                    found = segmenter.segment(data["image"], prompt=prompt, point=point)
                masks = np.stack([m.mask.reshape(-1) for m in found]) if found else np.zeros((0, 0), bool)
                body = _pack(masks=np.packbits(masks, axis=-1), scores=np.array([m.score for m in found]))
                self.send_response(200)
            except Exception as exc:  # noqa: BLE001 - the client gets the error, the service stays up
                LOGGER.exception("segment failed")
                body = str(exc).encode()
                self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - quiet per-request logging
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    LOGGER.info("SAM 3 service on http://%s:%d", host, port)
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve SAM 3 masks over local HTTP")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19500)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    segmenter = Sam3Segmenter(args.checkpoint, args.device)
    segmenter.load()  # before listening: clients wait for the port, not for the first request
    serve(segmenter, args.host, args.port)


if __name__ == "__main__":
    main()
