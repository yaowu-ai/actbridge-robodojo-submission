"""The `robo` object the model's code drives the device with.

Every call reads or moves the real device through the `StepBridge`: motions are actbridge primitives run to
their end by the `Driver` and return what was measured afterwards, so the code can check and correct itself.
Positions are world metres (x across the table, y away from the robot, z up) and the grasp point is the
fingertips (`gripper.fingertip_offset` beyond the flange). Wrist angles are degrees (`kinematics.wrist_rotation`).
A call that can't be done (out of reach, a bad argument) raises `RoboError` with the reason and costs no step.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from actbridge.agent.bridge import StepBridge
from actbridge.agent.driver import Driven, Driver, jsonable, step_limit
from actbridge.device.card import DeviceCard
from actbridge.device.robodojo import RoboDojoObs
from actbridge.errors import ActBridgeError, PerceptionError
from actbridge.geometry import mat_to_quat, quat_angle, quat_to_mat, slerp
from actbridge.kinematics import ArmKinematics, wrist_angles, wrist_rotation
from actbridge.perception.camera import PinholeCamera, camera_model
from actbridge.perception.rgb import ray_plane, triangulate
from actbridge.perception.segment import Mask, Segmenter, measure
from actbridge.primitives.motion import HoldStill, JointHome, MoveTip, SetGripper, fingertip

ARMS = ("left", "right")
HISTORY_CAMERA = "cam_head"  # the camera whose frames are kept for looking back (`image(step=...)`)
HISTORY_LIMIT = 400  # frames kept; beyond it every other old one is dropped, so the whole episode stays covered
WAIT_CHUNK = 5  # `wait` holds in chunks this long and keeps a frame after each (a demonstration is seen every 5 steps)
LOCATE_DISAGREE = 0.02  # a re-measured center this far from the previous one is flagged
LOCATE_SAME_OBJECT = 0.06  # a pointed object's previous measurement is the nearest one within this distance
TRIANGULATE_GAP = 0.008  # two rays passing farther apart than this are flagged as not the same spot


class RoboError(ActBridgeError):
    """A robo call that could not be done; the message says why and what to do instead."""


@dataclass
class GripView:
    """The wrist image a hold check compares with: taken at the close, and again after a turn or a stopped move
    while holding (`perception.hold_turn_deg`), with the fingertip height and wrist orientation it was taken at."""

    image: np.ndarray
    z: float
    quat: np.ndarray


class Robo:
    OPEN, CLOSE = 1.0, 0.0  # gripper commands

    def __init__(self, card: DeviceCard, bridge: StepBridge, segmenter: Segmenter | None = None,
                 log: Callable[..., None] = lambda phase, **d: None):
        self.card, self.bridge, self.segmenter, self.log = card, bridge, segmenter, log
        self.driver = Driver(card, bridge, log)
        self.kinematics = {arm: ArmKinematics(card.kinematics, card.arms[arm].base) for arm in ARMS}
        self.shown: list[tuple[str, np.ndarray]] = []  # images to attach to the next reply
        self.masks: dict[str, Mask] = {}  # the last mask found in each camera
        self.grip_views: dict[str, GripView] = {}  # per arm: what the hold check compares the wrist view with
        self.frames: list[tuple[int, bytes]] = []  # (episode step, JPEG of the HISTORY_CAMERA frame), oldest first
        self.located: list[tuple[str | None, np.ndarray]] = []  # (phrase or None for a pointed object, center)
        self.finished = False
        first = self._obs()
        self.start = first  # the episode's first observation (its images are `image(camera, start=True)`)
        self.start_joints = {arm: np.asarray(first.joints(arm), dtype=np.float64) for arm in ARMS}
        self.home_rotation = {arm: self.kinematics[arm].fk(self.start_joints[arm])[:3, :3] for arm in ARMS}
        self._record(first)

    # Reading ----------------------------------------------------------------------------------------

    def _obs(self) -> RoboDojoObs:
        return RoboDojoObs(self.bridge.observe())

    @property
    def task(self) -> str:
        """The task instruction of this episode."""
        return self._obs().instruction

    def _budget(self) -> tuple[int, int] | None:
        """(steps taken, step limit): the steps counted by this episode's driver, the limit as the deploy adapter
        tags it onto the observation; None without a limit."""
        limit = step_limit(self._obs().raw)
        return None if limit is None else (self.driver.steps, limit)

    def steps(self) -> dict[str, int | None]:
        """Control steps taken and the episode's limit."""
        spent = self._budget()
        return {"taken": self.driver.steps, "limit": spent[1] if spent else None}

    def state(self) -> dict[str, Any]:
        """Each arm's grasp point, wrist angles, gripper reading and command, and the step budget."""
        obs = self._obs()
        arms = {}
        for arm in ARMS:
            pose = obs.pose(arm)
            pitch, yaw, roll = wrist_angles(self.home_rotation[arm], quat_to_mat(pose[3:]))
            arms[arm] = {"tip": fingertip(pose, self.card.gripper.fingertip_offset), "pitch": pitch, "yaw": yaw,
                         "roll": roll, "gripper": obs.gripper(arm), "gripper_command": self.driver.commands.get(arm),
                         "holding": self._holding(arm, obs)}
        return jsonable({**arms, "steps": self.steps()})

    def _holding(self, arm: str, obs: RoboDojoObs) -> bool:
        return self._hold_check(arm, obs)[0]

    def _closed_on(self, arm: str, obs: RoboDojoObs) -> bool:
        """Commanded closed and the reading says something is between the fingers. What robo itself acts on (opening
        at home, swapping the fingers, offering the other arm): a wrist view alone wrongly said "not held" after
        wrist turns and on thin handles (v4.0-full: 296 of 472 such verdicts kept their reading), and acting on it
        turned a held mallet half round and opened the hand at home."""
        command = self.driver.commands.get(arm)
        return command is not None and command < 0.5 and obs.gripper(arm) > self.card.gripper.miss_threshold

    def _take_view(self, arm: str, obs: RoboDojoObs) -> None:
        image = obs.images().get(f"cam_{arm}_wrist")
        if image is not None:
            pose = obs.pose(arm)
            self.grip_views[arm] = GripView(image.copy(), float(fingertip(pose, self.card.gripper.fingertip_offset)[2]),
                                            np.asarray(pose[3:], dtype=np.float64))

    def _hold_check(self, arm: str, obs: RoboDojoObs) -> tuple[bool, str, float | None]:
        """Whether the arm holds something, how that was judged ('wrist view', 'wrist view unsure: gripper reading'
        or 'gripper reading'), and the wrist view's change (None when it was not used).

        The reading alone was right 60% of the time after a lift (a gripper closed on an object's edge reads the
        same whether it lifts it or not). Once the fingertips are `perception.hold_check_rise` above where they
        closed, the wrist camera decides: it rises with the fingers, so a held object still fills the square around
        the fingertips as it did at the close, and one left on the table recedes (card lessons).
        """
        closed = self._closed_on(arm, obs)
        view = self.grip_views.get(arm)
        spec = self.card.perception
        if not closed or view is None:
            return closed, "gripper reading", None
        tip = fingertip(obs.pose(arm), self.card.gripper.fingertip_offset)
        if tip[2] - view.z < spec.hold_check_rise:
            return closed, "gripper reading", None
        camera = f"cam_{arm}_wrist"
        image = obs.images().get(camera)
        if image is None or image.shape != view.image.shape:
            return closed, "gripper reading", None
        try:
            pixel, _ = self.camera(camera).project(tip)
            row, col = int(round(float(pixel[1]))), int(round(float(pixel[0])))
        except (PerceptionError, RoboError):
            row, col = image.shape[0] // 2, image.shape[1] // 2
        half = spec.hold_patch_half
        box = (slice(max(row - half, 0), row + half), slice(max(col - half, 0), col + half))
        change = float(np.abs(image[box].astype(np.float32) - view.image[box].astype(np.float32)).mean())
        if spec.hold_patch_diff < change <= spec.hold_patch_unsure:
            return closed, "wrist view unsure: gripper reading", round(change, 1)
        return change <= spec.hold_patch_diff, "wrist view", round(change, 1)

    def image(self, camera: str = "cam_head", start: bool = False, step: int | None = None) -> np.ndarray:
        """The camera's current RGB image, [height, width, 3] uint8, row 0 at the top. With `start`, its image at
        the episode's start; with `step`, cam_head's frame kept at or just before that episode step (`history()`
        lists them: one after every move and every 5 steps of a wait)."""
        if step is not None:
            if camera != HISTORY_CAMERA:
                raise RoboError(f"only {HISTORY_CAMERA} frames are kept; image({HISTORY_CAMERA!r}, step=...)")
            if self.frames and step > self.frames[-1][0]:
                raise RoboError(f"no frame after step {self.frames[-1][0]} yet (the episode is there now); "
                                f"robo.history() lists the kept steps")
            earlier = [frame for frame in self.frames if frame[0] <= step] or self.frames[:1]
            return np.asarray(Image.open(io.BytesIO(earlier[-1][1])).convert("RGB"))
        images = (self.start if start else self._obs()).images()
        if camera not in images:
            raise RoboError(f"no image from {camera!r}; cameras: {sorted(images)}")
        return images[camera]

    def show(self, *cameras: str, step: int | None = None, crop: Any = None) -> dict[str, Any] | None:
        """Attach these cameras' current images to the reply of this cell (default: cam_head); with `step`,
        cam_head's frame kept at that episode step.

        With `crop=(row0, col0, row1, col1)` (pixels of that camera), only that part is attached, enlarged so
        small things can be told apart. A pixel (r, c) of the enlarged image is
        (row0 + r / scale, col0 + c / scale) in the camera: use that camera pixel with `locate(point=...)`,
        `back_project` or `triangulate`. Returns {"scale": ..., "origin": (row0, col0)} when cropping."""
        reply = None
        for camera in cameras or ("cam_head",):
            image = self.image(camera, step=step)
            label = camera if step is None else f"{camera} at step {step}"
            if crop is not None:
                image, reply = self._crop(image, crop)
                label += (f" crop rows {reply['origin'][0]}-{reply['end'][0]}, cols {reply['origin'][1]}-{reply['end'][1]}, "
                          f"enlarged x{reply['scale']:g} (camera pixel = origin + pixel / scale)")
            self.shown.append((label, image))
        return reply

    def _crop(self, image: np.ndarray, crop: Any) -> tuple[np.ndarray, dict[str, Any]]:
        try:
            r0, c0, r1, c1 = (int(round(float(v))) for v in crop)
        except (TypeError, ValueError):
            raise RoboError("crop must be (row0, col0, row1, col1) in pixels") from None
        height, width = image.shape[:2]
        r0, r1 = sorted((max(0, min(r0, height)), max(0, min(r1, height))))
        c0, c1 = sorted((max(0, min(c0, width)), max(0, min(c1, width))))
        if r1 - r0 < 4 or c1 - c0 < 4:
            raise RoboError(f"crop {tuple(crop)} leaves less than 4 x 4 pixels of a {height} x {width} image")
        scale = min(self.card.perception.show_zoom_max, height / (r1 - r0), width / (c1 - c0))
        scale = max(1.0, round(scale, 2))
        part = Image.fromarray(np.ascontiguousarray(image[r0:r1, c0:c1]))
        part = part.resize((int(round((c1 - c0) * scale)), int(round((r1 - r0) * scale))), Image.BICUBIC)
        return np.asarray(part), {"scale": scale, "origin": (r0, c0), "end": (r1, c1)}

    def history(self) -> list[int]:
        """The episode steps at which a cam_head frame was kept, oldest first (look at one with image/show(step=))."""
        return [step for step, _ in self.frames]

    def _record(self, obs: RoboDojoObs | None = None) -> None:
        obs = obs or self._obs()
        image = obs.images().get(HISTORY_CAMERA)
        if image is None:
            return
        step = self.driver.steps
        if self.frames and self.frames[-1][0] == step:
            return
        buffer = io.BytesIO()
        Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="JPEG", quality=90)
        self.frames.append((int(step), buffer.getvalue()))
        if len(self.frames) > HISTORY_LIMIT:  # thin the older half, keep the start
            half = len(self.frames) // 2
            self.frames = self.frames[:1] + self.frames[1:half][1::2] + self.frames[half:]

    def camera(self, name: str = "cam_head") -> PinholeCamera:
        try:
            return camera_model(self.card, name, self._obs())
        except PerceptionError as exc:
            raise RoboError(str(exc)) from None

    def camera_info(self, name: str = "cam_head") -> dict[str, Any]:
        """Intrinsics (3x3) and camera-to-world pose (4x4, USD convention: looks down its -Z, +Y up) right now."""
        camera = self.camera(name)
        return jsonable({"intrinsic": camera.intrinsic, "camera_to_world": camera.camera_to_world,
                         "width": camera.width, "height": camera.height}, digits=6)

    def project(self, point: Any, camera: str = "cam_head") -> dict[str, Any]:
        """Where a world point appears in a camera: (row, col) and its depth."""
        try:
            pixel, depth = self.camera(camera).project(np.asarray(point, dtype=np.float64))
        except PerceptionError as exc:
            raise RoboError(str(exc)) from None
        return jsonable({"row": pixel[1], "col": pixel[0], "depth": depth}, digits=2)

    def back_project(self, row: float, col: float, camera: str = "cam_head", z: float | None = None) -> list[float]:
        """The world point where the pixel's ray meets the horizontal plane at height `z` (default: the table)."""
        origin, direction = self._ray(row, col, camera)
        try:
            point = ray_plane(origin, direction, self.card.table.z if z is None else z)
        except PerceptionError as exc:
            raise RoboError(f"pixel ({row}, {col}) of {camera}: {exc}") from None
        return jsonable(point)

    def _ray(self, row: float, col: float, camera: str) -> tuple[np.ndarray, np.ndarray]:
        cam = self.camera(camera)
        k = cam.intrinsic
        direction = cam.camera_to_world[:3, :3] @ np.array([(col - k[0, 2]) / k[0, 0], -(row - k[1, 2]) / k[1, 1], -1.0])
        return np.asarray(cam.origin, dtype=np.float64), direction / np.linalg.norm(direction)

    def triangulate(self, pixel_a: Any, camera_a: str, pixel_b: Any, camera_b: str) -> dict[str, Any]:
        """The world point seen at pixel_a = (row, col) in camera_a and pixel_b in camera_b: the same small spot
        pointed in two views. Returns `point`, `gap_m` (how far apart the two
        rays pass: more than ~5 mm means the two pixels are not the same spot) and `angle_deg` between the rays
        (below ~10 the height is poor: take the second view from another side, e.g. a wrist camera above).
        Unlike `locate`, nothing is segmented, so it works on thin or tiny things and on parts of an object."""
        rays = []
        for pixel, camera in ((pixel_a, camera_a), (pixel_b, camera_b)):
            try:
                row, col = (float(v) for v in pixel)
            except (TypeError, ValueError):
                raise RoboError("pixels must be (row, col)") from None
            rays.append(self._ray(row, col, camera))
        (oa, da), (ob, db) = rays
        angle = float(np.degrees(np.arccos(np.clip(abs(float(da @ db)), -1.0, 1.0))))
        if angle < 1.0:
            raise RoboError(f"the two rays are almost parallel ({angle:.1f} deg): use views from different sides")
        point, gap = triangulate(rays)
        reply = {"point": point, "gap_m": round(gap * 2, 4), "angle_deg": round(angle, 1)}
        if gap * 2 > TRIANGULATE_GAP:
            reply["note"] = "the rays pass far apart: the two pixels are probably not the same spot; look again"
        return jsonable(reply)

    # Perception -------------------------------------------------------------------------------------

    def segment(self, camera: str = "cam_head", prompt: str | None = None, point: Any = None,
                min_score: float = 0.3) -> dict[str, Any]:
        """Segment `prompt` (a short phrase, e.g. "red cube") or the object under `point` ((row, col)) in a camera.

        Returns found, score, pixel count, centroid (row, col), bounding box and mean colour; the mask itself is
        kept in `robo.masks[camera]` (bool array) for further computation.
        """
        if self.segmenter is None:
            raise RoboError("no segmenter is configured on this device")
        if (prompt is None) == (point is None):
            raise RoboError("segment needs exactly one of prompt=... or point=(row, col)")
        if prompt is not None and not getattr(self.segmenter, "takes_text", True):
            raise RoboError("this device's segmenter takes no phrases: find the object in the image yourself and "
                            "pass point=(row, col), a pixel inside it")
        image = self.image(camera)
        found = self.segmenter.segment(image, prompt=prompt, point=None if point is None else tuple(map(float, point)))
        found = [m for m in found if m.score >= min_score and m.pixels >= self.card.perception.min_mask_pixels]
        if not found:
            self.masks.pop(camera, None)
            return {"found": False, "camera": camera}
        best = found[0]
        self.masks[camera] = best.mask
        rows, cols = np.nonzero(best.mask)
        return jsonable({"found": True, "camera": camera, "score": best.score, "pixels": best.pixels,
                         "centroid_rc": best.centroid(), "bbox_rc": [rows.min(), cols.min(), rows.max(), cols.max()],
                         "color": image[best.mask].mean(axis=0), "others": len(found) - 1}, digits=3)

    def locate(self, prompt: str | None = None, point: Any = None, camera: str = "cam_head",
               cameras: tuple[str, ...] = ("cam_head", "cam_left_wrist", "cam_right_wrist"),
               min_score: float = 0.3, top_z: float | None = None) -> dict[str, Any]:
        """Find an object and measure it: center (on its top), top height, footprint size and heading.

        By phrase (`prompt`, segmented in every camera) or by a pixel inside it (`point` = (row, col) in `camera`);
        a pointed object is then looked up in the other cameras where its rough position projects, and a view
        whose region has another colour is left out. With two or more views it measures the visual hull (height
        and center to about a centimetre); with one it assumes the footprint is as deep as wide (`method` says
        which). A wrist camera close above an object gives the best second view. When the object's top height
        is known (from a measurement you trust), pass `top_z`: the center is then measured on that plane, to a
        few millimetres even from one view and even for a thin tall object.
        """
        if (prompt is None) == (point is None):
            raise RoboError("locate needs exactly one of prompt=... or point=(row, col)")
        views, scores = [], []

        def add(name: str, found: dict[str, Any]) -> None:
            views.append((name, self.camera(name), Mask(self.masks[name], found["score"])))
            scores.append(found["score"])

        if prompt is not None:
            for name in cameras:
                try:
                    found = self.segment(name, prompt=prompt, min_score=min_score)
                except RoboError:
                    if not getattr(self.segmenter, "takes_text", True):
                        raise
                    continue
                if found["found"]:
                    add(name, found)
        else:
            first = self.segment(camera, point=point, min_score=min_score)
            if first["found"]:
                add(camera, first)
                self._seed_other_views(camera, first, cameras, min_score, add)
        what = {"prompt": prompt} if prompt is not None else {"point": list(point), "camera": camera}
        if not views:
            return {"found": False, **what}
        try:
            measured = measure(self.card, views, top_z)
        except PerceptionError as exc:
            return {"found": False, **what, "error": str(exc)}
        found = measured.to_dict()
        spec = self.card.perception
        if found["length_m"] > spec.max_object_extent:  # agent_probe_1029: 1.35 x 0.93 m regions
            return {"found": False, **what, "views": found.get("views"),
                    "error": f"the region found is {found['length_m']:.2f} x {found['width_m']:.2f} m: the table or the "
                             "background, not an object; point at a pixel well inside the object or name it differently"}
        reply = {"found": True, **what, **found, "score": round(max(scores), 3)}
        self._compare_with_earlier(prompt, reply)
        return reply

    def _compare_with_earlier(self, prompt: str | None, reply: dict[str, Any]) -> None:
        """Flag a center far from this object's previous measurement (agent_probe_meas_1029: 26% of wrist
        re-measurements were > 3 cm off, and grasping there lifted 2 of 49)."""
        center = np.asarray(reply["center_xyz"], dtype=np.float64)
        if prompt is not None:
            earlier = [c for p, c in self.located if p == prompt]
        else:
            near = [c for _, c in self.located if np.linalg.norm(c[:2] - center[:2]) < LOCATE_SAME_OBJECT]
            earlier = sorted(near, key=lambda c: float(np.linalg.norm(c[:2] - center[:2])))[:1]
        self.located.append((prompt, center))
        if not earlier:
            return
        previous = earlier[-1]
        shift = float(np.linalg.norm(previous[:2] - center[:2]))
        if shift > LOCATE_DISAGREE:
            reply["previous_center"] = jsonable(previous)
            reply["shift_m"] = round(shift, 4)
            reply["note"] = (f"{shift * 100:.1f} cm from this object's previous measurement: it moved, or one of the two "
                             "is wrong; look at the images (show) before using either")

    def _seed_other_views(self, camera: str, first: dict[str, Any], cameras: tuple[str, ...], min_score: float,
                          add: Callable[[str, dict[str, Any]], None]) -> None:
        """Segment the pointed object in the other cameras, seeded where its one-view position projects."""
        mask = self.masks[camera]
        try:
            rough = measure(self.card, [(camera, self.camera(camera), Mask(mask, first["score"]))])
        except PerceptionError:
            return
        color = np.asarray(first["color"], dtype=np.float64)
        # The top's center, and halfway down: one of them lands inside the object's silhouette in most views.
        seeds = [rough.center, np.array([*rough.center[:2], (rough.top_z + self.card.table.z) / 2])]
        for name in cameras:
            if name == camera:
                continue
            try:
                cam = self.camera(name)
            except RoboError:
                continue
            for seed in seeds:
                try:
                    pixel, _ = cam.project(seed)
                except PerceptionError:
                    continue
                col, row = float(pixel[0]), float(pixel[1])
                if not (0 <= row < cam.height and 0 <= col < cam.width):
                    continue
                found = self.segment(name, point=(row, col), min_score=min_score)
                if found["found"] and np.linalg.norm(np.asarray(found["color"]) - color) <= self.card.perception.max_view_color_gap:
                    add(name, found)
                    break
                self.masks.pop(name, None)

    # Motion -----------------------------------------------------------------------------------------

    def _arm(self, arm: str) -> str:
        if arm not in ARMS:
            raise RoboError(f"arm must be 'left' or 'right', not {arm!r}")
        if self.finished:
            raise RoboError("give_up() was called: the episode is over")
        return arm

    def _drive(self, primitive: Any) -> Driven:
        driven = self.driver.run(primitive)
        self.log("robo", primitive=primitive.name, success=driven.result.success,
                 failure=driven.result.failure_code, steps=driven.steps)
        self._record()
        return driven

    def move_to(self, arm: str, tip: Any, pitch: float | None = None, yaw: float | None = None,
                roll: float | None = None, gripper: float | None = None) -> dict[str, Any]:
        """Move the arm's grasp point to `tip` ([x, y, z]) with the wrist at (pitch, yaw, roll), then set the
        gripper (0 closed .. 1 open) if given. An angle left out keeps its current value (all left out: the
        wrist keeps its orientation exactly). Returns where the grasp point ended, how far that is off, and the
        wrist angles reached."""
        self._arm(arm)
        tip = np.asarray(tip, dtype=np.float64).reshape(-1)
        if tip.size != 3 or not np.isfinite(tip).all():
            raise RoboError("tip must be [x, y, z] in metres")
        current = self._obs().pose(arm)[3:]
        if pitch is None and yaw is None and roll is None:
            quat = np.asarray(current, dtype=np.float64)
            pitch, yaw, roll = wrist_angles(self.home_rotation[arm], quat_to_mat(quat))
        else:
            now = wrist_angles(self.home_rotation[arm], quat_to_mat(current))
            pitch, yaw, roll = (now[i] if value is None else float(value) for i, value in enumerate((pitch, yaw, roll)))
            quat = mat_to_quat(wrist_rotation(self.home_rotation[arm], pitch, yaw, roll))
        if gripper is not None and gripper >= 0.5:
            self.grip_views.pop(arm, None)
        elif gripper is not None and arm not in self.grip_views:  # closing on the way: the view before the move
            self._take_view(arm, self._obs())
        spec = self.card.manipulation
        if gripper is None:  # keep commanding the last opening: repeating a closed grip's reading would loosen it
            command = self.driver.gripper_command(arm, self._obs())
            # A closed gripper carries: shorter hops (agent_probe_carry_1030, card lessons).
            move = MoveTip(arm, tip, quat, gripper=command, settle=False, settle_max=spec.move_settle_max,
                           hop=spec.hold_hop_length if command < 0.5 else None, turn_limit=self._turn_limit(arm))
        else:
            move = MoveTip(arm, tip, quat, gripper=float(np.clip(gripper, 0.0, 1.0)), settle_max=spec.move_settle_max,
                           turn_limit=self._turn_limit(arm))
        flange, clamped = move.target(self.card)
        miss = self._path_miss(arm, flange, quat, move.turn_limit)
        adjusted = None
        if miss > self.card.kinematics.ik_unreachable:
            options = self._reachable(arm, tip, pitch, yaw, roll)
            # The nearest wrist of the same arm, when it is close to the asked one: a pitch a little lower, or (when
            # nothing is held, so nothing turns with it) the same grip with the fingers swapped.
            holding = self._closed_on(arm, self._obs())
            near = [(p, y) for other, p, y in options if other == arm and
                    abs(p - pitch) <= self.card.kinematics.auto_adjust_pitch and (y == yaw or not holding)]
            if not near:
                reach = float(np.linalg.norm(flange[:2] - np.asarray(self.card.arms[arm].base[:2])))
                hint = ("; reachable instead: " + "; ".join(f"{o} arm with pitch {p:g}, yaw {y:g}"
                                                            for o, p, y in options)) if options else \
                       "; no other wrist angle or arm reaches it either: try a nearer or lower point"
                raise RoboError(f"the {arm} arm can't reach {tip.round(3).tolist()} with pitch {pitch:g}, yaw {yaw:g}, "
                                f"roll {roll:g} (flange {reach:.2f} m from its mount horizontally, IK misses by "
                                f"{miss * 1000:.0f} mm){hint}")
            adjusted = f"pitch {near[0][0]:g}, yaw {near[0][1]:g} (pitch {pitch:g}, yaw {yaw:g} can't reach)"
            if near[0][1] != yaw:  # v4.0-ab7 swap_T: a turn computed from the asked yaw put a block 180 deg wrong
                adjusted += ("; the fingers are swapped (yaw half a turn from the one asked): what you grip here turns "
                             "with the reached yaw, so work out later turns from the reply's `yaw`")
            pitch, yaw = near[0]
            quat = mat_to_quat(wrist_rotation(self.home_rotation[arm], pitch, yaw, roll))
            move = MoveTip(arm, tip, quat, gripper=move.gripper, settle=move.settle, settle_max=move.settle_max, hop=move.hop,
                           turn_limit=move.turn_limit)
            flange, clamped = move.target(self.card)
        driven = self._drive(move)
        data = driven.result.data
        obs = self._obs()
        reached = wrist_angles(self.home_rotation[arm], quat_to_mat(obs.pose(arm)[3:]))
        view = self.grip_views.get(arm)
        if view is not None and move.gripper < 0.5 and (
                not driven.result.success or
                np.degrees(quat_angle(view.quat, obs.pose(arm)[3:])) > self.card.perception.hold_turn_deg):
            self._take_view(arm, obs)  # turned or stopped: the wrist camera sees another scene now
        held, how, change = self._hold_check(arm, obs)
        note = self._stopped_note(driven.result.failure_code, data)
        if how == "wrist view" and not held and self._closed_on(arm, obs):
            note["hold_note"] = ( f"the wrist view says the object was left behind, but the fingers still read "
                                 f"{obs.gripper(arm):.2f} (closed on something): show the wrist camera before acting on "
                                 "it; robo keeps the grip closed either way")
        return jsonable({"ok": driven.result.success, "tip": data.get("tip"), "error_m": data.get("error_m"),
                         "pitch": reached[0], "yaw": reached[1], "roll": reached[2], "clamped": clamped,
                         "failure": driven.result.failure_code, "steps": driven.steps, "gripper": obs.gripper(arm),
                         "holding": held, "hold_check": how, **({} if change is None else {"hold_change": change}),
                         **note, **({} if adjusted is None else {"adjusted": adjusted})})

    def _stopped_note(self, failure: str | None, data: dict[str, Any]) -> dict[str, Any]:
        """Why a reachable move ended short (its IK was checked before it ran, so something was in the way); for a
        descent, the height the fingertips came to rest at, which is where the surface under them is (v4.0-full:
        descents onto objects measured too low stopped 3-7 cm high and the model closed on nothing there)."""
        if failure != "unreached" or data.get("tip") is None or data.get("goal") is None:
            return {}
        reached, goal = np.asarray(data["tip"], dtype=np.float64), np.asarray(data["goal"], dtype=np.float64)
        short = reached - goal
        if short[2] > self.card.reach.tolerance and float(np.linalg.norm(short[:2])) < short[2]:
            return {"stopped": f"the fingertips came to rest at z {reached[2]:.3f}, {short[2] * 100:.1f} cm above the "
                               "goal: something under them (the object's top, a rim, an edge) is about that high; "
                               "measure again before closing here"}
        return {"stopped": f"stopped {float(np.linalg.norm(short)) * 100:.1f} cm short of the goal: something was in "
                           "the way (contact), or the joints lagged; look before going on"}

    def turn_held(self, arm: str, pitch: float | None = None, yaw: float | None = None, roll: float | None = None,
                  then: Any = None) -> dict[str, Any]:
        """Turn the wrist (and what the arm holds) to (pitch, yaw, roll) at the nearest spot where that turn can be
        done, e.g. pitch 0 to let a long object gripped from above hang straight down. Angles left out keep their
        value. Turning on the spot often has no IK (a level wrist can't fold in close to the arm's mount or reach far
        out); robo searches spots up to ~25 cm around the fingertips (and a little higher or lower) for one the arm
        reaches with its current wrist and where the turn then works, checked along both moves as they run. With
        `then` ([x, y, z], e.g. above where the object goes), the spot must also let the turned wrist get there.
        Moves there, turns, and returns the spot, both moves' replies and `then_reachable`; costs no step when no
        spot works (RoboError says so: try the other arm, or set the object down and grip it another way)."""
        self._arm(arm)
        obs = self._obs()
        pose, joints = obs.pose(arm), np.asarray(obs.joints(arm), dtype=np.float64)
        here = fingertip(pose, self.card.gripper.fingertip_offset)
        now = wrist_angles(self.home_rotation[arm], quat_to_mat(pose[3:]))
        target = tuple(now[i] if value is None else float(value) for i, value in enumerate((pitch, yaw, roll)))
        quat_now = np.asarray(pose[3:], dtype=np.float64)
        quat_turned = mat_to_quat(wrist_rotation(self.home_rotation[arm], *target))
        goal = None if then is None else np.asarray(then, dtype=np.float64).reshape(-1)
        if goal is not None and (goal.size != 3 or not np.isfinite(goal).all()):
            raise RoboError("then must be [x, y, z] in metres")
        spec, limit = self.card.manipulation, self.card.kinematics.ik_unreachable
        floor = self.card.table.z + spec.turn_clearance
        spots = []
        count = int(spec.turn_search_radius // spec.turn_search_step) if spec.turn_search_step > 0 else 0
        offsets = [spec.turn_search_step * k for k in range(-count, count + 1)]  # 0 included: the spot itself first
        for dz in spec.turn_search_heights:
            z = max(float(here[2]) + dz, floor)
            for dx in offsets:
                for dy in offsets:
                    if dx * dx + dy * dy <= spec.turn_search_radius ** 2:
                        spot = np.array([here[0] + dx, here[1] + dy, z])
                        cost = float(np.linalg.norm(spot - here)) + (0.0 if goal is None else float(np.linalg.norm(goal - spot)))
                        spots.append((cost, tuple(spot)))
        offset = self.card.gripper.fingertip_offset
        turned_axis = quat_to_mat(quat_turned)[:, 0] * offset
        found = None
        for _, spot in sorted(set(spots))[: spec.turn_search_max]:
            spot = np.asarray(spot)
            flange_now = spot - quat_to_mat(quat_now)[:, 0] * offset
            miss, at_spot = self._path(arm, pose, joints, flange_now, quat_now, self._turn_limit(arm))
            if miss > limit:
                continue
            flange_turned = spot - turned_axis
            miss, turned = self._path(arm, np.concatenate([flange_now, quat_now]), at_spot, flange_turned, quat_turned,
                                      self._turn_limit(arm))
            if miss > limit:
                continue
            if goal is not None and self._path(arm, np.concatenate([flange_turned, quat_turned]), turned, goal - turned_axis,
                                               quat_turned, self._turn_limit(arm))[0] > limit:
                continue
            found = spot
            break
        if found is None:
            raise RoboError(f"no spot within {spec.turn_search_radius * 100:.0f} cm of the {arm} fingertips lets the wrist turn "
                            f"to pitch {target[0]:g}, yaw {target[1]:g}, roll {target[2]:g}"
                            + ("" if goal is None else f" and then reach {goal.round(3).tolist()}")
                            + ": try the other arm, another yaw, or set the object down and grip it another way")
        moved = self.move_to(arm, found.tolist())
        turned_reply = self.move_to(arm, found.tolist(), pitch=target[0], yaw=target[1], roll=target[2])
        return jsonable({"spot": found, "moved_m": float(np.linalg.norm(found - here)), "move": moved, "turn": turned_reply,
                         "ok": bool(moved["ok"] and turned_reply["ok"]), "holding": turned_reply["holding"],
                         **({} if goal is None else {"then_reachable": True})})

    def can_reach(self, arm: str, tip: Any, pitch: float = 90.0, yaw: float = 0.0, roll: float = 0.0) -> bool:
        """Whether the arm's grasp point can get to `tip` with that wrist from where it is now (checked along the
        move, as `move_to` runs it; nothing moves). Plan with it: which arm takes an object to where it goes, and
        with which wrist, before gripping it."""
        tip = np.asarray(tip, dtype=np.float64).reshape(-1)
        if tip.size != 3 or not np.isfinite(tip).all():
            raise RoboError("tip must be [x, y, z] in metres")
        quat = mat_to_quat(wrist_rotation(self.home_rotation[self._arm(arm)], float(pitch), float(yaw), float(roll)))
        flange, _ = MoveTip(arm, tip, quat).target(self.card)
        return bool(self._path_miss(arm, flange, quat, self._turn_limit(arm)) <= self.card.kinematics.ik_unreachable)

    def reach_options(self, tip: Any, pitch: float | None = None, yaw: float | None = None, roll: float = 0.0,
                      arm: str | None = None) -> list[dict[str, Any]]:
        """Every (arm, pitch, yaw) whose `move_to` gets to `tip` from where the arms are now; costs no step.
        `pitch` / `yaw` / `arm` left out are searched (pitch 90 down to 0 in 15 degree steps, yaw every 45 degrees;
        a given yaw also tries yaw + 180, the same grasp with the fingers swapped, for an arm that holds nothing).
        Steeper wrists first. Use it instead of trying `can_reach` by hand: probing wrists one move at a
        time costs hundreds of steps."""
        tip = np.asarray(tip, dtype=np.float64).reshape(-1)
        if tip.size != 3 or not np.isfinite(tip).all():
            raise RoboError("tip must be [x, y, z] in metres")
        obs = self._obs()
        arms = (self._arm(arm),) if arm is not None else ARMS
        pitches = [float(pitch)] if pitch is not None else [90.0, 75.0, 60.0, 45.0, 30.0, 15.0, 0.0]
        found = []
        for name in arms:
            held = self._closed_on(name, obs)
            if yaw is None:
                yaws = [float(y) for y in range(-180, 180, 45)]
            else:
                yaws = [float(yaw)] + ([] if held else [(float(yaw) + 360.0) % 360.0 - 180.0])
            for p in pitches:
                for y in dict.fromkeys(yaws):
                    if self.can_reach(name, tip, pitch=p, yaw=y, roll=roll):
                        found.append({"arm": name, "pitch": p, "yaw": y, "holding": held})
        return found

    def plan_grip(self, pick: Any, place: Any, grasp_yaw: float | None = None, turn: float = 0.0,
                  pitches: Any = (90.0, 75.0, 60.0)) -> dict[str, Any]:
        """Which free arm and wrist grip an object at `pick` and set it down at `place` without a handover; costs
        no step. The grip closes across `grasp_yaw` (from `locate`; None: any of every 45 degrees), either way round
        (yaw or yaw + 180), and the object must end turned by `turn` degrees (about the vertical, counter-clockwise
        from above), so the place's wrist yaw is the grip's yaw + turn. Returns the options, steepest first, each with
        `arm`, `grip_yaw`, `pick_pitch`, `place_yaw`, `place_pitch`; none means no single arm does both: plan a
        handover. The place is checked from where the arm is now, so check it again with `can_reach` once lifted."""
        pick_tip = np.asarray(pick, dtype=np.float64).reshape(-1)
        place_tip = np.asarray(place, dtype=np.float64).reshape(-1)
        if pick_tip.size != 3 or place_tip.size != 3:
            raise RoboError("pick and place must be [x, y, z] in metres")
        obs = self._obs()
        yaws = [float(y) for y in range(-180, 180, 45)] if grasp_yaw is None else \
            list(dict.fromkeys([float(grasp_yaw), (float(grasp_yaw) + 360.0) % 360.0 - 180.0]))
        options = []
        for arm in ARMS:
            if self._closed_on(arm, obs):
                continue
            for y in yaws:
                place_yaw = (y + float(turn) + 180.0) % 360.0 - 180.0
                grip = next((p for p in pitches if self.can_reach(arm, pick_tip, float(p), y)), None)
                if grip is None:
                    continue
                put = next((p for p in pitches if self.can_reach(arm, place_tip, float(p), place_yaw)), None)
                if put is not None:
                    options.append({"arm": arm, "grip_yaw": y, "pick_pitch": float(grip), "place_yaw": place_yaw,
                                    "place_pitch": float(put)})
        options.sort(key=lambda o: -(o["pick_pitch"] + o["place_pitch"]))
        return {"options": options, **({} if options else {
            "note": "no free arm reaches both with one grip: set the object down where both arms reach (check with "
                    "reach_options) and grip it again with the other arm"})}

    def _reachable(self, arm: str, tip: np.ndarray, pitch: float, yaw: float, roll: float,
                   limit: int = 3) -> list[tuple[str, float, float]]:
        """Wrists and arms that do reach `tip`, nearest to the asked wrist first: the same yaw turned half round
        (the same grip with the fingers swapped), a lower pitch (tilting the fingers out reaches farther), and the
        other arm when it is free. Each is checked along its own move, as `move_to` would run it."""
        obs = self._obs()
        candidates = []
        for other in [arm] + [a for a in ARMS if a != arm and not self._closed_on(a, obs)]:
            for p in dict.fromkeys([pitch, 75.0, 60.0, 45.0]):
                for y in (yaw, (yaw + 180.0 + 180.0) % 360.0 - 180.0):
                    if (other, p, y) != (arm, pitch, yaw):
                        candidates.append((other != arm, abs(p - pitch), y != yaw, other, p, y))
        found = []
        for *_, other, p, y in sorted(candidates):
            quat = mat_to_quat(wrist_rotation(self.home_rotation[other], p, y, roll))
            flange, _ = MoveTip(other, tip, quat).target(self.card)
            if self._path_miss(other, flange, quat, self._turn_limit(other)) <= self.card.kinematics.ik_unreachable:
                found.append((other, p, y))
                if len(found) == limit:
                    break
        return found

    def _turn_limit(self, arm: str) -> float | None:
        """The wrist's turn per control step for this arm's next move: faster with the gripper commanded open
        (`manipulation.free_turn_deg`), nothing in it to shake out."""
        if self.driver.gripper_command(arm, self._obs()) < 0.5:
            return None
        return self.card.manipulation.free_turn_deg

    def _path_miss(self, arm: str, flange: np.ndarray, quat: np.ndarray, turn_limit: float | None = None) -> float:
        """How far the IK ends from the goal when solved along the move's own hops, each from the last solution
        (as the driver commands it); one solve straight from the current joints often fails on long moves."""
        obs = self._obs()
        return self._path(arm, obs.pose(arm), np.asarray(obs.joints(arm), dtype=np.float64), flange, quat, turn_limit)[0]

    def _path(self, arm: str, start: np.ndarray, joints: np.ndarray, flange: np.ndarray, quat: np.ndarray,
              turn_limit: float | None = None) -> tuple[float, np.ndarray]:
        """`_path_miss` from a given flange pose and joints: the IK miss at the goal and the joints there."""
        spec = self.card.manipulation
        count = max(1, int(np.ceil(np.linalg.norm(flange - start[:3]) / spec.hop_length)),
                    int(np.ceil(np.degrees(quat_angle(start[3:], quat)) / (turn_limit or spec.max_turn_deg))))
        miss = 0.0
        for i in range(1, count + 1):
            t = i / count
            pose = np.concatenate([start[:3] + (flange - start[:3]) * t, slerp(start[3:], quat, t)])
            joints, miss = self.kinematics[arm].ik(pose, joints)
        return miss, joints

    def set_gripper(self, arm: str, opening: float) -> dict[str, Any]:
        """Open (1) or close (0) the gripper where the arm is, until the fingers stop moving. Returns the reading,
        `holding` (closed on something), and `width_m`, the gap between the fingers (about the width of what they
        hold, to ~15%): check it against the object's measured width to tell a good grip from a wrong one."""
        self._arm(arm)
        before = self._obs()
        if opening < 0.5:  # the wrist view at the close, for the hold check after a lift
            self._take_view(arm, before)
        else:
            self.grip_views.pop(arm, None)
        driven = self._drive(SetGripper(arm, float(np.clip(opening, 0.0, 1.0))))
        obs = self._obs()
        reply = {"gripper": obs.gripper(arm), "holding": self._holding(arm, obs), "steps": driven.steps}
        if opening < 0.5:
            reply["width_m"] = driven.result.data.get("width_m")
        return jsonable(reply)

    def home(self, arm: str = "both", open_gripper: bool | None = None) -> dict[str, Any]:
        """Send an arm (or 'both') back to its start pose in joint space. The gripper opens unless it is closed on
        something by its reading (`open_gripper` overrides): most tasks ask to finish with both arms at their
        start poses and both grippers open."""
        arms = ARMS if arm == "both" else (self._arm(arm),)
        obs = self._obs()
        grippers = {}
        for name in arms:
            opening = open_gripper if open_gripper is not None else not self._closed_on(name, obs)
            grippers[name] = self.card.gripper.open if opening else self.driver.gripper_command(name, obs)
            if opening:
                self.grip_views.pop(name, None)
        others = {a: self.driver.gripper_command(a, obs) for a in ARMS if a not in arms}
        first, *rest = arms  # both arms in the same steps, not one after the other
        driven = self._drive(JointHome(first, self.start_joints[first], grippers[first], others,
                                       also={a: (self.start_joints[a], grippers[a]) for a in rest}, settle_early=True))
        results = {}
        for name in arms:
            if driven.result.success:
                self.driver.commands[name] = grippers[name]
            results[name] = {"ok": driven.result.success, "failure": driven.result.failure_code, "steps": driven.steps}
            if grippers[name] < 0.5:
                results[name]["kept_closed"] = ("the fingers read closed on something, so the grip stays closed; "
                                                f"home('{name}', open_gripper=True) opens it")
        return jsonable(results)

    def park(self, arm: str = "both") -> dict[str, Any]:
        """Move an arm (or 'both') out of the way between sub-tasks: fingertips `manipulation.park_height` above the
        table and `park_forward` in front of its mount, pointing straight down, the gripper as it is. Cheaper than
        `home` for the next grasp (the wrist is already down); `home` once at the end, when the task asks to finish there."""
        arms = ARMS if arm == "both" else (self._arm(arm),)
        spec, results = self.card.manipulation, {}
        # From some arm poses the path to the park pose has no IK (v4.1-smoke: fasten_screws, 3 refusals): then a
        # spot nearby, then home.
        spots = [(0.0, 0.0), (0.05, -0.05), (-0.05, 0.03), (0.1, -0.05)]
        for name in arms:
            base = self.card.arms[name].base
            for forward, up in spots:
                tip = [float(base[0]), float(base[1]) + spec.park_forward + forward,
                       self.card.table.z + spec.park_height + up]
                if self.can_reach(name, tip, pitch=90.0, yaw=0.0, roll=0.0):
                    results[name] = self.move_to(name, tip, pitch=90.0, yaw=0.0, roll=0.0)
                    break
            else:
                results[name] = {**self.home(name)[name], "note": "no park spot reached from this pose: went home"}
        return results

    def wait(self, steps: int = 5) -> dict[str, Any]:
        """Hold everything still for a few control steps (something settling or playing out)."""
        if self.finished:
            raise RoboError("give_up() was called: the episode is over")
        left, spent = max(1, min(int(steps), 50)), 0
        while left > 0:  # in chunks, keeping a frame after each
            driven = self._drive(HoldStill(min(left, WAIT_CHUNK)))
            spent, left = spent + driven.steps, left - WAIT_CHUNK
        return {"steps": spent}

    def help(self, name: str | None = None) -> str:
        """The description of `robo.<name>` (without a name: every call's first line)."""
        if name is None:
            calls = [n for n in dir(self) if not n.startswith("_") and callable(getattr(self, n))]
            return "\n".join(f"{n}: {(getattr(self, n).__doc__ or '').strip().splitlines()[0] if getattr(self, n).__doc__ else ''}" for n in calls)
        target = getattr(self, name, None)
        if target is None or name.startswith("_"):
            raise RoboError(f"robo has no {name!r}")
        return (target.__doc__ or "(no description)").strip()

    def give_up(self, sure: bool = False) -> None:
        """End the episode as failed, for a task that can't be done. A task that succeeds ends by itself (the
        benchmark judges every step), so never call this to say you are finished. With more than a quarter of the
        step budget left it only says so, `sure` or not: an episode given up early loses what it could still
        do."""
        # v4.0-ab6: an episode given up at step 432 of 1050 kept 0.15 of the score it could still raise; v4.0-full:
        # two more gave up with sure=True at 121 of 700 and 787 of 1300.
        spent = self._budget()
        if spent and spent[1] and spent[0] < spent[1] * 0.75:
            tail = "try another way (another arm, another grip, another order)"
            raise RoboError(f"{spent[1] - spent[0]} of {spent[1]} steps are left: look "
                            f"again (show) and carry on with what can still be done; {tail}")
        self.finished = True
        self.bridge.finish()
