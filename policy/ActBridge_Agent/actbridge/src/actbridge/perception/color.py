"""A flat coloured region found from RGB alone: the connected pixels near a seed's colour (a flood fill).

What `ColorSegmenter` (point prompts without a learned model) is built on. It was part of the planar module of
earlier versions, whose outline projection and rigid fit are no longer part of this package.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from actbridge.errors import PerceptionError


@dataclass(frozen=True)
class Region:
    pixels: np.ndarray  # [n, 2] (px, py) of the region
    color: np.ndarray  # mean RGB of the region


def color_region(image: np.ndarray, px: float, py: float, tolerance: float = 45.0, search: int = 6) -> Region:
    """The connected region around pixel (px, py) whose colors are within `tolerance` of the seed's."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] < 3:
        raise PerceptionError("RGB image unavailable")
    h, w = image.shape[:2]
    x, y = int(round(px)), int(round(py))
    if not (0 <= x < w and 0 <= y < h):
        raise PerceptionError("seed outside the image")
    rgb = image[..., :3].astype(np.float64)
    patch = rgb[max(0, y - 1): y + 2, max(0, x - 1): x + 2].reshape(-1, 3)
    color = np.median(patch, axis=0)
    mask = np.linalg.norm(rgb - color, axis=2) <= tolerance
    if not mask[y, x]:  # pointing lands near an edge: take the closest pixel of that color
        ys, xs = np.nonzero(mask[max(0, y - search): y + search + 1, max(0, x - search): x + search + 1])
        if len(xs) == 0:
            raise PerceptionError("no region of the seed's color at the pointed spot")
        nearest = int(np.argmin((xs - min(x, search)) ** 2 + (ys - min(y, search)) ** 2))
        x, y = int(xs[nearest]) + max(0, x - search), int(ys[nearest]) + max(0, y - search)
    seen = np.zeros_like(mask)
    seen[y, x] = True
    queue, pixels = deque([(y, x)]), []
    while queue:
        cy, cx = queue.popleft()
        pixels.append((cx, cy))
        for ny in (cy - 1, cy, cy + 1):
            for nx in (cx - 1, cx, cx + 1):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
    pixels = np.asarray(pixels, dtype=np.float64)
    if not 30 <= len(pixels) <= 0.2 * h * w:
        raise PerceptionError(f"region of {len(pixels)} pixels is too small or too large; point inside the object")
    return Region(pixels, rgb[pixels[:, 1].astype(int), pixels[:, 0].astype(int)].mean(axis=0))
