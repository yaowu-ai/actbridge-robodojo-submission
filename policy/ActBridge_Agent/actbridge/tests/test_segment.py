"""perception.segment.measure on box masks rendered into calibrated views."""

from __future__ import annotations

import math

import numpy as np
import pytest

from actbridge.device.card import DeviceCard
from actbridge.geometry import mat_to_quat
from actbridge.perception.camera import PinholeCamera, camera_model
from actbridge.perception.segment import Mask, measure

CARD = DeviceCard.builtin("robodojo_dual_x5")
TABLE = CARD.table.z


def look_at(origin, target, width=640, height=480, f=400.0) -> PinholeCamera:
    """A camera at `origin` looking at `target` (USD convention: -Z forward, +Y up)."""
    back = np.asarray(origin, float) - np.asarray(target, float)
    back /= np.linalg.norm(back)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, up, back], axis=1)
    pose[:3, 3] = origin
    return PinholeCamera(np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]]), pose, width, height)


def box_mask(camera: PinholeCamera, center, size, height, yaw_deg) -> Mask:
    """The exact silhouette of a box standing on the table: every pixel whose ray hits it (slab test)."""
    rows, cols = np.mgrid[0 : camera.height, 0 : camera.width]
    k = camera.intrinsic
    local = np.stack([(cols - k[0, 2]) / k[0, 0], -(rows - k[1, 2]) / k[1, 1], -np.ones_like(rows, float)], axis=-1)
    rays = local @ camera.camera_to_world[:3, :3].T
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    to_box = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])  # world -> box frame
    origin = to_box @ (camera.origin - np.array([*center, TABLE]))
    direction = rays @ to_box.T
    lo, hi = np.array([-size[0] / 2, -size[1] / 2, 0.0]), np.array([size[0] / 2, size[1] / 2, height])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - origin) / direction, (hi - origin) / direction
    near = np.nanmax(np.minimum(t1, t2), axis=-1)
    far = np.nanmin(np.maximum(t1, t2), axis=-1)
    return Mask((far >= near) & (far > 0), 0.9)


HEAD = camera_model(CARD, "cam_head")
SIDE = look_at([0.45, 0.15, TABLE + 0.35], [0.1, 0.05, TABLE])


def test_two_views_find_the_top_the_center_and_the_heading():
    center, size, height, yaw = (0.1, 0.05), (0.08, 0.04), 0.06, 30.0
    views = [("cam_head", HEAD, box_mask(HEAD, center, size, height, yaw)),
             ("side", SIDE, box_mask(SIDE, center, size, height, yaw))]
    found = measure(CARD, views)
    assert found.method == "visual hull"
    assert found.top_z == pytest.approx(TABLE + height, abs=0.008)
    np.testing.assert_allclose(found.center[:2], center, atol=0.01)
    # Two views bound the footprint from two directions only: the hull overestimates it by up to ~2 cm.
    assert found.length == pytest.approx(0.08, abs=0.02) and found.width == pytest.approx(0.04, abs=0.02)
    assert min(abs(found.yaw_deg - yaw), 180 - abs(found.yaw_deg - yaw)) < 10


def test_one_view_of_a_square_block_gets_its_height_from_the_square_footprint():
    center, size, height = (-0.05, 0.0), (0.05, 0.05), 0.05
    found = measure(CARD, [("cam_head", HEAD, box_mask(HEAD, center, size, height, 0.0))])
    assert found.method == "one view"
    assert found.top_z == pytest.approx(TABLE + height, abs=0.015)
    np.testing.assert_allclose(found.center[:2], center, atol=0.015)


def test_a_tiny_mask_is_not_measured():
    from actbridge.errors import PerceptionError

    with pytest.raises(PerceptionError):
        measure(CARD, [("cam_head", HEAD, Mask(np.zeros((480, 640), bool), 0.9))])


def test_a_known_top_places_a_thin_tall_bolt_from_one_view():
    # fasten_screws' bolts: about 1 cm across and 5.25 cm tall, where the deep-as-wide guess goes a centimetre off.
    center, size, height = (-0.185, -0.168), (0.011, 0.011), 0.0525
    mask = box_mask(HEAD, center, size, height, 0.0)
    guessed = measure(CARD, [("cam_head", HEAD, mask)])
    known = measure(CARD, [("cam_head", HEAD, mask)], top_z=TABLE + height)
    assert known.method == "one view, known top"
    assert np.linalg.norm(known.center[:2] - center) < 0.002 < 0.008 < np.linalg.norm(guessed.center[:2] - center)


def test_a_bolt_on_a_wider_base_is_placed_by_its_tip():
    # The base plate under a bolt is wider than its tip; only the top's own pixels may set the center.
    center, height = (0.28, -0.19), 0.0525
    tip = box_mask(HEAD, center, (0.011, 0.011), height, 0.0)
    base = box_mask(HEAD, center, (0.03, 0.03), 0.006, 0.0)
    mask = Mask(tip.mask | base.mask, 0.9)
    found = measure(CARD, [("cam_head", HEAD, mask)], top_z=TABLE + height)
    assert np.linalg.norm(found.center[:2] - center) < 0.002


def test_an_elongated_footprint_gives_the_yaw_that_grips_its_short_side():
    center, size, height, yaw = (0.1, 0.05), (0.08, 0.03), 0.02, 30.0
    views = [("cam_head", HEAD, box_mask(HEAD, center, size, height, yaw)),
             ("side", SIDE, box_mask(SIDE, center, size, height, yaw))]
    found = measure(CARD, views)
    # Fingers close along the line at grasp_yaw from +x: across the 3 cm side means perpendicular to the long one.
    assert abs(((found.grasp_yaw - (yaw + 90)) + 90) % 180 - 90) < 10
    square = measure(CARD, [("cam_head", HEAD, box_mask(HEAD, center, (0.05, 0.05), 0.05, 0.0))], top_z=TABLE + 0.05)
    assert square.grasp_yaw is None
