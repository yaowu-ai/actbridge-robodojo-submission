"""Camera rays: cut by a horizontal plane, or triangulated across views."""

from __future__ import annotations

import numpy as np

from actbridge.errors import PerceptionError


def ray_plane(origin: np.ndarray, direction: np.ndarray, z: float) -> np.ndarray:
    if abs(direction[2]) < 1e-6:
        raise PerceptionError("ray is parallel to the plane")
    scale = (z - origin[2]) / direction[2]
    if scale <= 0:
        raise PerceptionError("plane is behind the camera")
    return origin + scale * direction


def triangulate(rays: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float]:
    """Point closest to all rays (least squares) and the largest point-to-ray distance."""
    a = np.zeros((3, 3))
    b = np.zeros(3)
    for origin, direction in rays:
        projector = np.eye(3) - np.outer(direction, direction)
        a += projector
        b += projector @ origin
    point = np.linalg.solve(a, b)
    gap = max(float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (point - o))) for o, d in rays)
    return point, gap
