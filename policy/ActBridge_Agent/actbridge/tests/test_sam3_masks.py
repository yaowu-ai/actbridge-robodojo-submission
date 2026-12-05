"""perception.sam3_masks: the segmentation service and its client, with a stand-in for the model."""

from __future__ import annotations

import socket
import threading

import numpy as np

from actbridge.perception import sam3_masks as sam3


class Squares:
    """Masks a square around the point, or for prompt "two" two squares (the larger scored higher)."""

    def segment(self, image, prompt=None, point=None):
        h, w = image.shape[:2]
        if prompt == "two":
            a, b = np.zeros((h, w), bool), np.zeros((h, w), bool)
            a[10:20, 10:20], b[30:60, 30:60] = True, True
            return [sam3.Mask(b, 0.9), sam3.Mask(a, 0.4)]
        if point is not None:
            m = np.zeros((h, w), bool)
            r, c = map(int, point)
            m[r - 3:r + 4, c - 3:c + 4] = True
            return [sam3.Mask(m, 0.7)]
        return []


def test_masks_and_scores_survive_the_round_trip():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    threading.Thread(target=sam3.serve, args=(Squares(), "127.0.0.1", port), daemon=True).start()
    client = sam3.HttpSegmenter(f"http://127.0.0.1:{port}")
    image = np.zeros((70, 90, 3), np.uint8)
    for _ in range(50):
        try:
            two = client.segment(image, prompt="two")
            break
        except OSError:
            threading.Event().wait(0.05)
    assert [m.score for m in two] == [0.9, 0.4] and two[0].pixels == 900 and two[1].pixels == 100
    point = client.segment(image, point=(40.0, 50.0))
    assert point[0].pixels == 49 and point[0].centroid() == (40.0, 50.0)
    assert client.segment(image, prompt="nothing") == []
