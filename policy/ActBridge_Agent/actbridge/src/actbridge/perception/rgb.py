"""RGB-only 3D: calibrated camera rays, triangulated across views or cut by the table plane.

A model points at the same physical spot in one or more images. With two
views (head + wrist) the rays are triangulated; with one view the ray is
intersected with the horizontal plane at the object's estimated top height.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from actbridge.device.card import DeviceCard
from actbridge.errors import PerceptionError
from actbridge.perception.camera import PinholeCamera, camera_model
from actbridge.primitives.base import Observation
from actbridge.primitives.grasp import GraspTarget



@dataclass(frozen=True)
class ImagePoint:
    camera: str
    u: float
    v: float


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


def _max_ray_angle(rays: list[tuple[np.ndarray, np.ndarray]]) -> float:
    best = 0.0
    for i, (_, di) in enumerate(rays):
        for _, dj in rays[i + 1 :]:
            best = max(best, float(np.degrees(np.arccos(np.clip(di @ dj, -1.0, 1.0)))))
    return best


def locate(
    card: DeviceCard,
    obs: Observation,
    points: list[ImagePoint],
    top_height_hint: float | None = None,
    extra_rays: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """World position of the spot the model pointed at in one or more views.

    `extra_rays` are rays from earlier observations of the same static spot
    (e.g. the head view at decision time when refining from the wrist).
    """
    if card.table is None:
        raise PerceptionError(f"device card {card.name!r} has no table plane")
    rays = [camera_model(card, p.camera, obs).ray(p.u, p.v) for p in points] + list(extra_rays or [])
    evidence: dict[str, Any] = {"views": [p.camera for p in points], "rays": len(rays)}
    spec = card.perception
    if len(rays) >= 2 and _max_ray_angle(rays) >= spec.min_ray_angle_deg:
        point, gap = triangulate(rays)
        evidence.update(ray_gap_m=gap, ray_angle_deg=_max_ray_angle(rays))
        if gap <= spec.max_ray_gap and card.table.z - spec.below_table_tolerance <= point[2] <= card.table.z + 0.5:
            # Thin objects triangulate slightly into the table under pointing noise; nothing is below it.
            z = max(float(point[2]), card.table.z)
            # Triangulation fixes the height; the nearest camera's ray fixes x/y far better
            # than the least-squares point (pointing noise mostly spreads along the far rays).
            nearest = min(rays, key=lambda ray: float(np.linalg.norm(ray[0] - point)))
            evidence.update(method="triangulated", triangulated_z=float(point[2]))
            return ray_plane(*nearest, z), evidence
        evidence["triangulation_rejected"] = point.tolist()
    height = top_height_hint if top_height_hint is not None else spec.default_top_height
    point = ray_plane(*rays[0], card.table.z + height)
    evidence.update(method="plane", plane_z=card.table.z + height)
    return point, evidence


def image_angle_to_world_axis(camera: PinholeCamera, u: float, v: float, angle_deg: float, z: float) -> np.ndarray | None:
    """Horizontal world direction of an image-space direction through (u, v), on the plane at height z."""
    theta = np.radians(angle_deg)
    step = 25.0
    du, dv = step * np.cos(theta) / (camera.width - 1), step * np.sin(theta) / (camera.height - 1)
    start = ray_plane(*camera.ray(u, v), z)
    end = ray_plane(*camera.ray(u + du, v + dv), z)
    axis = end - start
    axis[2] = 0.0
    norm = np.linalg.norm(axis)
    return axis / norm if norm > 1e-6 else None


def grasp_target_from_views(
    card: DeviceCard,
    obs: Observation,
    points: list[ImagePoint],
    arm: str,
    grasp_angle_deg: float,
    top_height_hint: float | None = None,
    extra_rays: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> GraspTarget:
    """GraspTarget from pointed image locations; the angle is read in the first view."""
    point, evidence = locate(card, obs, points, top_height_hint, extra_rays)
    if not card.workspace.contains(point):
        raise PerceptionError(f"located target outside safe workspace: {point.tolist()}")
    first = points[0]
    axis = image_angle_to_world_axis(camera_model(card, first.camera, obs), first.u, first.v, grasp_angle_deg, point[2])
    assert card.table is not None
    evidence.update(
        world_target=point.tolist(),
        table_z=card.table.z,
        object_top_z=float(point[2]),
        object_height_m=float(point[2] - card.table.z),
        squeeze_axis=None if axis is None else axis.tolist(),
    )
    return GraspTarget(arm, point, float(point[2]), card.table.z, axis, evidence)
