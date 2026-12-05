"""Object masks from a promptable segmenter, measured into world geometry from RGB views alone.

`Segmenter` is anything that turns an image and a prompt (a phrase, or a pixel on the object) into scored masks;
`perception.sam3_masks` runs Meta's SAM 3, in process or as a local service; `ColorSegmenter` needs no model and takes a
pixel only (the colour region around it). `measure` turns masks of one
object in calibrated views into its top height, center, footprint size and heading:

- With two or more views it sweeps horizontal planes from the table up, projects every view's mask onto each
  plane and intersects them (the visual hull's cross-section); the top is where that cross-section starts to
  collapse, and the cross-section there is the footprint (see `_hull_top`). Two views bound the footprint
  from two directions only, so its size reads up to ~2 cm large; the height and center are tighter.
- With one view the height is not observable from the mask alone; it is fixed by assuming the footprint is
  as deep as it is wide, with the mask's nearest edge standing on the table. The result says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from actbridge.device.card import DeviceCard
from actbridge.errors import PerceptionError
from actbridge.perception.camera import PinholeCamera
from actbridge.perception.color import color_region
from actbridge.perception.sam3_masks import Mask

MAX_SAMPLES = 4000  # mask pixels projected per view (subsampled evenly beyond this)
ELONGATED = 1.2  # a footprint this much longer than wide has a short side to grip across


class Segmenter(Protocol):
    #: Whether `segment` takes a phrase; a segmenter without text takes `point` only.
    takes_text: bool

    def segment(self, image: np.ndarray, prompt: str | None = None, point: tuple[float, float] | None = None) -> list[Mask]:
        """Masks for `prompt` (a phrase) or for the object under `point` ((row, col)), best first."""
        ...


class ColorSegmenter:
    """Point prompts only, without a learned model: the connected region around the pixel whose colour is within
    `tolerance` of the seed's (`color.color_region`). A region larger than a fifth of the image is the table or
    a background, not an object, and counts as nothing found. Shading splits a rounded object's faces, so its mask
    may cover only the lit part."""

    takes_text = False

    def __init__(self, tolerance: float = 45.0, search: int = 6):
        self.tolerance, self.search = tolerance, search

    def segment(self, image: np.ndarray, prompt: str | None = None, point: tuple[float, float] | None = None) -> list[Mask]:
        if point is None:
            raise PerceptionError("the colour segmenter needs a point, not a phrase")
        try:
            region = color_region(image, point[1], point[0], self.tolerance, self.search)
        except PerceptionError:
            return []
        mask = np.zeros(np.asarray(image).shape[:2], bool)
        mask[region.pixels[:, 1].astype(int), region.pixels[:, 0].astype(int)] = True
        return [Mask(mask, 1.0)]


# Measurement ------------------------------------------------------------------------------------------


@dataclass
class Measurement:
    center: np.ndarray  # world [x, y, z]: footprint center on the top plane
    top_z: float
    length: float  # footprint extent along its long axis (m)
    width: float  # footprint extent across it (m)
    yaw_deg: float  # heading of the long axis from world +x, counter-clockwise seen from above, in [0, 180)
    method: str  # "visual hull" or "one view"
    views: list[str] = field(default_factory=list)
    agreement: float | None = None  # largest hull cross-section over the largest single-view footprint on the table

    @property
    def grasp_yaw(self) -> float | None:
        """The straight-down wrist yaw that closes the fingers across the footprint's short side, in [-90, 90)
        (`kinematics.wrist_rotation`: yaw 0 closes them along x); None when the footprint is about round."""
        if self.width <= 0 or self.length < ELONGATED * self.width:
            return None
        return (self.yaw_deg + 90.0 + 90.0) % 180.0 - 90.0

    def to_dict(self) -> dict[str, Any]:
        grasp = self.grasp_yaw
        return {"center_xyz": [round(float(v), 4) for v in self.center], "top_z": round(self.top_z, 4),
                "length_m": round(self.length, 4), "width_m": round(self.width, 4), "yaw_deg": round(self.yaw_deg, 1),
                "grasp_yaw": None if grasp is None else round(grasp, 1), "method": self.method, "views": self.views,
                **({} if self.agreement is None else {"agreement": round(self.agreement, 3)})}


def mask_rays(camera: PinholeCamera, mask: np.ndarray, limit: int = MAX_SAMPLES) -> tuple[np.ndarray, np.ndarray]:
    """World ray directions [n, 3] through the mask's pixels (subsampled), and their (row, col) pixels."""
    rows, cols = np.nonzero(mask)
    if len(rows) > limit:
        keep = np.linspace(0, len(rows) - 1, limit).astype(int)
        rows, cols = rows[keep], cols[keep]
    k = camera.intrinsic
    local = np.stack([(cols - k[0, 2]) / k[0, 0], -(rows - k[1, 2]) / k[1, 1], -np.ones(len(rows))])
    return (camera.camera_to_world[:3, :3] @ local).T, np.stack([rows, cols], axis=1)


def on_plane(origin: np.ndarray, rays: np.ndarray, z: float) -> np.ndarray:
    """XY [n, 2] where the rays meet the plane at height `z` (rays that never reach it are dropped)."""
    down = rays[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (z - origin[2]) / down
    ok = np.isfinite(scale) & (scale > 0)
    return (origin[None, :2] + rays[ok, :2] * scale[ok, None])


def _cells(xy: np.ndarray, cell: float) -> set[tuple[int, int]]:
    if len(xy) == 0:
        return set()
    grid = np.floor(xy / cell).astype(np.int64)
    # Dilate by one cell: neighbouring samples of a far view land a few cells apart.
    shifted = np.concatenate([grid + (dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    return set(map(tuple, shifted))


def _shape(xy: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Center, long extent, short extent and long-axis heading (deg, [0, 180)) of a planar point set."""
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2 if len(xy) < 3 else None
    if center is not None:
        return center, 0.0, 0.0, 0.0
    mean = xy.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((xy - mean).T))
    axis = vectors[:, -1]
    along, across = (xy - mean) @ axis, (xy - mean) @ np.array([-axis[1], axis[0]])
    lo, hi = np.percentile(along, [2, 98])
    lo2, hi2 = np.percentile(across, [2, 98])
    center = mean + axis * (lo + hi) / 2 + np.array([-axis[1], axis[0]]) * (lo2 + hi2) / 2
    yaw = math.degrees(math.atan2(axis[1], axis[0])) % 180.0
    return center, float(hi - lo), float(hi2 - lo2), yaw


def measure(card: DeviceCard, views: list[tuple[str, PinholeCamera, Mask]], top_z: float | None = None) -> Measurement:
    """World geometry of the one object whose masks `views` holds (first view preferred when only one is kept).

    With `top_z` (the object's top height, when it is known) nothing is assumed about its shape: the hull is cut
    at that plane, or one view's mask projected onto it gives the top's far edge, and the center is half the
    top's width in from that edge (exact for a round or square top). That is how a thin tall object (a bolt)
    is placed to millimetres from one view, where the deep-as-wide assumption puts it a centimetre off.
    """
    if card.table is None:
        raise PerceptionError(f"device card {card.name!r} has no table plane")
    spec, table = card.perception, card.table.z
    views = [view for view in views if view[2].pixels >= spec.min_mask_pixels]
    if not views:
        raise PerceptionError("no view has a mask large enough to measure")
    projected = [(name, camera, *mask_rays(camera, mask.mask)) for name, camera, mask in views]
    if len(projected) >= 2:
        found = _hull_top(card, projected, top_z)
        if found is not None:
            return found
    name, camera, rays, _ = projected[0]
    return _one_view(card, name, camera, rays) if top_z is None else _one_view_at(name, camera, rays, top_z)


def _hull_top(card: DeviceCard, projected: list, top_z: float | None = None) -> Measurement | None:
    """The top of the visual hull: every view's mask projected onto rising planes and intersected.

    Below the top the intersection keeps about the object's cross-section, because each view's side faces
    smear toward that view's camera and the smears point different ways; above it, the views' projections
    slide apart and the intersection shrinks fast. The top is the highest plane that still keeps
    `hull_keep` of the largest cross-section, and the intersection there is the footprint.
    """
    spec, table = card.perception, card.table.z  # type: ignore[union-attr]
    best_area, profile = 0, []
    for height in np.arange(0.0, spec.sweep_max_height + 1e-9, spec.sweep_step):
        z = table + float(height)
        shared: set | None = None
        for _, camera, rays, _ in projected:
            cells = _cells(on_plane(camera.origin, rays, z), spec.footprint_cell)
            shared = cells if shared is None else shared & cells
        area = len(shared or ())
        profile.append((z, area, shared))
        best_area = max(best_area, area)
    if best_area == 0:
        return None
    first_area = max(len(_cells(on_plane(c.origin, r, table), spec.footprint_cell)) for _, c, r, _ in projected)
    agreement = best_area / first_area if first_area else 0.0
    if agreement < spec.min_view_agreement:
        return None  # the masks are of different things (or one view's mask is cut off)
    if top_z is None:
        z, _, shared = max((entry for entry in profile if entry[1] >= spec.hull_keep * best_area), key=lambda e: e[0])
    else:
        z, _, shared = min(profile, key=lambda entry: abs(entry[0] - top_z))
        z = float(top_z)
        if not shared:
            return None
    xy = (np.array(sorted(shared), dtype=np.float64) + 0.5) * spec.footprint_cell
    center, length, width, yaw = _shape(xy)
    # Each cell was dilated by one on every side before intersecting.
    length, width = max(length - 2 * spec.footprint_cell, 0.0), max(width - 2 * spec.footprint_cell, 0.0)
    return Measurement(np.array([*center, z]), z, length, width, yaw, "visual hull", [p[0] for p in projected], agreement)


def _ground_axes(camera: PinholeCamera) -> tuple[np.ndarray, np.ndarray]:
    """The camera's viewing direction on the table plane, and the horizontal axis across it."""
    forward = camera.camera_to_world[:3, :3] @ np.array([0.0, 0.0, -1.0])
    forward = forward[:2] / max(np.linalg.norm(forward[:2]), 1e-9)
    return forward, np.array([-forward[1], forward[0]])


def _one_view_at(name: str, camera: PinholeCamera, rays: np.ndarray, top_z: float) -> Measurement:
    """One view of an object whose top height is known (see `measure`)."""
    top = on_plane(camera.origin, rays, top_z)
    if len(top) < 3:
        raise PerceptionError(f"{name} does not see that plane at this mask")
    # Below the top plane, the side faces project toward the point under the camera (radially, so an object off
    # the camera's axis smears sideways too): measure along that radial direction, where only the far edge is the
    # top's own, and across it, where the smear adds nothing.
    nadir = camera.origin[:2]
    forward = np.median(top, axis=0) - nadir
    forward /= max(float(np.linalg.norm(forward)), 1e-9)
    lateral = np.array([-forward[1], forward[0]])
    along, side = (top - nadir) @ forward, (top - nadir) @ lateral
    far = float(along.max())
    # The top's own pixels are those within about its width of the far edge; nearer ones are side faces and
    # whatever the object stands on (a bolt's base plate is wider than its tip, and set its center ~5 mm toward
    # the camera when the whole mask's width was used). Narrow the band to the top's width until it settles.
    # The extremes, not percentiles: a thin object's mask is ~100 pixels at ~2 mm each.
    keep = np.ones(len(top), bool)
    for _ in range(4):
        lo, hi = float(side[keep].min()), float(side[keep].max())
        band = along >= far - (hi - lo)
        if band.sum() < 3 or np.array_equal(band, keep):
            break
        keep = band
    lo, hi = float(side[keep].min()), float(side[keep].max())
    width = hi - lo
    center = nadir + forward * (far - width / 2) + lateral * float((lo + hi) / 2)
    _, length, across, yaw = _shape(top[keep])
    return Measurement(np.array([*center, top_z]), float(top_z), max(length, width), min(across, width) if across else width,
                       yaw, "one view, known top", [name])


def _one_view(card: DeviceCard, name: str, camera: PinholeCamera, rays: np.ndarray) -> Measurement:
    """One view: the nearest mask edge stands on the table and the footprint is as deep as it is wide."""
    table, spec = card.table.z, card.perception  # type: ignore[union-attr]
    forward = camera.camera_to_world[:3, :3] @ np.array([0.0, 0.0, -1.0])
    forward = forward[:2] / max(np.linalg.norm(forward[:2]), 1e-9)
    lateral = np.array([-forward[1], forward[0]])
    ground = on_plane(camera.origin, rays, table)
    if len(ground) < 3:
        raise PerceptionError(f"{name} looks past the table at this mask")
    depth_at_table = (ground - camera.origin[:2]) @ forward
    near = float(np.percentile(depth_at_table, 2))
    side = ground @ lateral
    width = float(np.percentile(side, 98) - np.percentile(side, 2))

    def far_edge(height: float) -> float:
        xy = on_plane(camera.origin, rays, table + height)
        return float(np.percentile((xy - camera.origin[:2]) @ forward, 98)) if len(xy) else near

    low, high = 0.0, spec.sweep_max_height
    if far_edge(low) - near <= width:
        height = 0.0
    elif far_edge(high) - near >= width:
        height = high
    else:
        for _ in range(40):  # the far edge comes toward the camera as the plane rises
            mid = (low + high) / 2
            low, high = (mid, high) if far_edge(mid) - near > width else (low, mid)
        height = (low + high) / 2
    z = table + height
    top = on_plane(camera.origin, rays, z)
    center = camera.origin[:2] + forward * (near + width / 2) + lateral * float(np.median(top @ lateral) - camera.origin[:2] @ lateral)
    _, length, across, yaw = _shape(top)
    return Measurement(np.array([*center, z]), z, max(length, width), min(across, width) if across else width, yaw,
                       "one view", [name])
