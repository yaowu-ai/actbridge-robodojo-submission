"""Rigid-body helpers shared by perception and primitives. Quaternions are [w, x, y, z]."""

from __future__ import annotations

import math

import numpy as np


def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    trace = np.trace(m)
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        quat = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        quat = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        quat = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        quat = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    quat = np.asarray(quat)
    return quat if quat[0] >= 0 else -quat


def top_down_rotation(current: np.ndarray, finger: np.ndarray | None = None) -> np.ndarray:
    """Flange orientation with +x (approach) pointing down.

    `finger` is the desired horizontal squeeze axis (flange ±y); the fingers are
    symmetric, so its sign is chosen to stay closest to the current wrist yaw.
    Without it the current finger axis is kept.
    """
    approach = np.array([0.0, 0.0, -1.0])
    current_finger = np.asarray(current, dtype=np.float64)[:, 1].copy()
    current_finger[2] = 0.0
    axis = current_finger if finger is None else np.asarray(finger, dtype=np.float64).copy()
    axis[2] = 0.0
    if np.linalg.norm(axis) < 1e-3:
        axis = current_finger if np.linalg.norm(current_finger) >= 1e-3 else np.array([1.0, 0.0, 0.0])
    axis /= np.linalg.norm(axis)
    if finger is not None and float(axis @ current_finger) < 0:
        axis = -axis
    return np.column_stack([approach, axis, np.cross(approach, axis)])


def quat_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Rotation angle between two orientations (rad)."""
    dot = abs(float(np.dot(np.asarray(a, dtype=np.float64) / np.linalg.norm(a), np.asarray(b, dtype=np.float64) / np.linalg.norm(b))))
    return 2.0 * math.acos(min(1.0, dot))


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation from orientation `a` (t=0) to `b` (t=1) along the shorter arc."""
    a = np.asarray(a, dtype=np.float64) / np.linalg.norm(a)
    b = np.asarray(b, dtype=np.float64) / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        result = a + (b - a) * t
    else:
        theta = math.acos(dot)
        result = (math.sin((1 - t) * theta) * a + math.sin(t * theta) * b) / math.sin(theta)
    result /= np.linalg.norm(result)
    return result if result[0] >= 0 else -result
