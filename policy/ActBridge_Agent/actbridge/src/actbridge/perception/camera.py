"""Pinhole cameras in the USD convention: the camera looks down its local -Z with +Y up."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from actbridge.device.card import CameraSpec, DeviceCard
from actbridge.errors import PerceptionError
from actbridge.geometry import quat_to_mat
from actbridge.primitives.base import Observation


@dataclass(frozen=True)
class PinholeCamera:
    intrinsic: np.ndarray  # 3x3
    camera_to_world: np.ndarray  # 4x4
    width: int
    height: int

    @property
    def origin(self) -> np.ndarray:
        return self.camera_to_world[:3, 3]

    def pixel(self, u: float, v: float) -> tuple[float, float]:
        """Normalized [0,1] image coordinates -> pixel coordinates (same convention as the depth pipeline)."""
        return u * (self.width - 1), v * (self.height - 1)

    def ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """World-frame (origin, unit direction) of the ray through normalized image point (u, v)."""
        px, py = self.pixel(u, v)
        k = self.intrinsic
        direction = np.array([(px - k[0, 2]) / k[0, 0], -(py - k[1, 2]) / k[1, 1], -1.0])
        direction = self.camera_to_world[:3, :3] @ direction
        return self.origin.copy(), direction / np.linalg.norm(direction)

    def project(self, world: np.ndarray) -> tuple[np.ndarray, float]:
        """World point -> (pixel [px, py], depth along the optical axis)."""
        local = self.camera_to_world[:3, :3].T @ (np.asarray(world, dtype=np.float64) - self.origin)
        depth = -local[2]
        if depth <= 0:
            raise PerceptionError("point is behind the camera")
        k = self.intrinsic
        return np.array([k[0, 0] * local[0] / depth + k[0, 2], -k[1, 1] * local[1] / depth + k[1, 2]]), float(depth)


def _transform(position, quat) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = quat_to_mat(np.asarray(quat, dtype=np.float64))
    transform[:3, 3] = position
    return transform


def camera_from_spec(spec: CameraSpec, obs: Observation | None = None) -> PinholeCamera:
    intrinsic = np.array([[spec.fx, 0.0, spec.cx], [0.0, spec.fy, spec.cy], [0.0, 0.0, 1.0]])
    if spec.mount_arm is None:
        camera_to_world = _transform(spec.position, spec.quat)
    else:
        if obs is None:
            raise PerceptionError("an arm-mounted camera needs the observation its image came from")
        flange = obs.pose(spec.mount_arm)
        camera_to_world = _transform(flange[:3], flange[3:]) @ _transform(spec.position, spec.quat)
    return PinholeCamera(intrinsic, camera_to_world, spec.width, spec.height)


def camera_model(card: DeviceCard, name: str, obs: Observation | None = None) -> PinholeCamera:
    if name not in card.cameras:
        raise PerceptionError(f"camera {name!r} is not calibrated in device card {card.name!r}")
    return camera_from_spec(card.cameras[name], obs)
