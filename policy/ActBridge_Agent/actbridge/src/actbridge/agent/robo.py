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
from typing import Any

import numpy as np
from PIL import Image

from actbridge.agent.bridge import StepBridge
from actbridge.agent.driver import Driven, Driver, jsonable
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
HISTORY_CAMERA = "cam_head"  # the camera whose frames are kept for looking back (`image(frame=...)`)
HISTORY_LIMIT = 400  # frames kept; beyond it every other old one is dropped, so the whole episode stays covered


class RoboError(ActBridgeError):
    """A robo call that could not be done; the message says why and what to do instead."""


class Robo:
    OPEN, CLOSE = 1.0, 0.0  # gripper commands

    def __init__(self, card: DeviceCard, bridge: StepBridge, segmenter: Segmenter | None = None,
                 log: Callable[..., None] = lambda phase, **d: None):
        self.card, self.bridge, self.segmenter, self.log = card, bridge, segmenter, log
        self.driver = Driver(card, bridge, log)
        self.kinematics = {arm: ArmKinematics(card.kinematics, card.arms[arm].base) for arm in ARMS}
        self.shown: list[tuple[str, np.ndarray]] = []  # images to attach to the next reply
        self.masks: dict[str, Mask] = {}  # the last mask found in each camera
        self.frames: list[tuple[int, int, bytes]] = []  # (frame number, step it was taken at, JPEG), oldest first
        self.frame_count = 0  # frames taken so far: the model sees frame numbers, never step counts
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

    def state(self) -> dict[str, Any]:
        """Each arm's grasp point, wrist angles, gripper reading and command."""
        obs = self._obs()
        arms = {}
        for arm in ARMS:
            pose = obs.pose(arm)
            pitch, yaw, roll = wrist_angles(self.home_rotation[arm], quat_to_mat(pose[3:]))
            arms[arm] = {"tip": fingertip(pose, self.card.gripper.fingertip_offset), "pitch": pitch, "yaw": yaw,
                         "roll": roll, "gripper": obs.gripper(arm), "gripper_command": self.driver.commands.get(arm),
                         "holding": self._holding(arm, obs)}
        return jsonable(arms)

    def _holding(self, arm: str, obs: RoboDojoObs) -> bool:
        """Commanded closed and the gripper reading says something is between the fingers
        (`gripper.miss_threshold`). The only hold signal there is: the wrist camera is not consulted."""
        command = self.driver.commands.get(arm)
        return command is not None and command < 0.5 and obs.gripper(arm) > self.card.gripper.miss_threshold

    def image(self, camera: str = "cam_head", start: bool = False, frame: int | None = None) -> np.ndarray:
        """The camera's current RGB image, [height, width, 3] uint8, row 0 at the top. With `start`, its image at
        the episode's start; with `frame`, cam_head's kept frame of that number, or the nearest kept one before it
        (`history()` lists them: frame 0 is the start, then one after every move and several during a wait)."""
        if frame is not None:
            if camera != HISTORY_CAMERA:
                raise RoboError(f"only {HISTORY_CAMERA} frames are kept; image({HISTORY_CAMERA!r}, frame=...)")
            if self.frames and frame > self.frames[-1][0]:
                raise RoboError(f"no frame after frame {self.frames[-1][0]} yet (the episode is there now); "
                                f"robo.history() lists the kept frames")
            earlier = [kept for kept in self.frames if kept[0] <= frame] or self.frames[:1]
            return np.asarray(Image.open(io.BytesIO(earlier[-1][2])).convert("RGB"))
        images = (self.start if start else self._obs()).images()
        if camera not in images:
            raise RoboError(f"no image from {camera!r}; cameras: {sorted(images)}")
        return images[camera]

    def show(self, *cameras: str, frame: int | None = None, crop: Any = None) -> dict[str, Any] | None:
        """Attach these cameras' current images to the reply of this cell (default: cam_head); with `frame`,
        cam_head's kept frame of that number.

        With `crop=(row0, col0, row1, col1)` (pixels of that camera), only that part is attached, enlarged so
        small things can be told apart. A pixel (r, c) of the enlarged image is
        (row0 + r / scale, col0 + c / scale) in the camera: use that camera pixel with `locate(point=...)`,
        `back_project` or `triangulate`. Returns {"scale": ..., "origin": (row0, col0)} when cropping."""
        reply = None
        for camera in cameras or ("cam_head",):
            image = self.image(camera, frame=frame)
            label = camera if frame is None else f"{camera} frame {frame}"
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
        """The numbers of the cam_head frames kept, oldest first (look at one with image/show(frame=))."""
        return [number for number, _, _ in self.frames]

    def _record(self, obs: RoboDojoObs | None = None) -> None:
        obs = obs or self._obs()
        image = obs.images().get(HISTORY_CAMERA)
        if image is None:
            return
        step = self.driver.steps
        if self.frames and self.frames[-1][1] == step:
            return
        buffer = io.BytesIO()
        Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="JPEG", quality=90)
        self.frames.append((self.frame_count, int(step), buffer.getvalue()))
        self.frame_count += 1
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
        pointed in two views. Returns `point`, `gap_m` (how far apart the two rays pass at their closest) and
        `angle_deg` between the rays. Unlike `locate`, nothing is segmented, so it works on thin or tiny things
        and on parts of an object."""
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
        return jsonable({"point": point, "gap_m": round(gap * 2, 4), "angle_deg": round(angle, 1)})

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
        whose region has another colour is left out. With two or more views it measures the visual hull; with one
        it assumes the footprint is as deep as wide (`method` says which). With `top_z` (the object's top height),
        the center is measured on that plane.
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
        return {"found": True, **what, **found, "score": round(max(scores), 3)}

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
        if gripper is None:  # keep commanding the last opening: repeating a closed grip's reading would loosen it
            move = MoveTip(arm, tip, quat, gripper=self.driver.gripper_command(arm, self._obs()), settle=False)
        else:
            move = MoveTip(arm, tip, quat, gripper=float(np.clip(gripper, 0.0, 1.0)))
        flange, clamped = move.target(self.card)
        miss = self._path_miss(arm, flange, quat)
        if miss > self.card.kinematics.ik_unreachable:
            reach = float(np.linalg.norm(flange[:2] - np.asarray(self.card.arms[arm].base[:2])))
            raise RoboError(f"the {arm} arm can't reach {tip.round(3).tolist()} with pitch {pitch:g}, yaw {yaw:g}, "
                            f"roll {roll:g} (flange {reach:.2f} m from its mount horizontally, IK misses by "
                            f"{miss * 1000:.0f} mm)")
        driven = self._drive(move)
        data = driven.result.data
        obs = self._obs()
        reached = wrist_angles(self.home_rotation[arm], quat_to_mat(obs.pose(arm)[3:]))
        return jsonable({"ok": driven.result.success, "tip": data.get("tip"), "error_m": data.get("error_m"),
                         "pitch": reached[0], "yaw": reached[1], "roll": reached[2], "clamped": clamped,
                         "failure": driven.result.failure_code, "gripper": obs.gripper(arm),
                         "holding": self._holding(arm, obs)})

    def can_reach(self, arm: str, tip: Any, pitch: float = 90.0, yaw: float = 0.0, roll: float = 0.0) -> bool:
        """Whether the arm's grasp point can get to `tip` with that wrist from where it is now (checked along the
        move, as `move_to` runs it; nothing moves)."""
        tip = np.asarray(tip, dtype=np.float64).reshape(-1)
        if tip.size != 3 or not np.isfinite(tip).all():
            raise RoboError("tip must be [x, y, z] in metres")
        quat = mat_to_quat(wrist_rotation(self.home_rotation[self._arm(arm)], float(pitch), float(yaw), float(roll)))
        flange, _ = MoveTip(arm, tip, quat).target(self.card)
        return bool(self._path_miss(arm, flange, quat) <= self.card.kinematics.ik_unreachable)

    def _path_miss(self, arm: str, flange: np.ndarray, quat: np.ndarray) -> float:
        """How far the IK ends from the goal when solved along the move's own hops, each from the last solution
        (as the driver commands it)."""
        obs = self._obs()
        start, joints = obs.pose(arm), np.asarray(obs.joints(arm), dtype=np.float64)
        spec = self.card.manipulation
        count = max(1, int(np.ceil(np.linalg.norm(flange - start[:3]) / spec.hop_length)),
                    int(np.ceil(np.degrees(quat_angle(start[3:], quat)) / spec.max_turn_deg)))
        miss = 0.0
        for i in range(1, count + 1):
            t = i / count
            pose = np.concatenate([start[:3] + (flange - start[:3]) * t, slerp(start[3:], quat, t)])
            joints, miss = self.kinematics[arm].ik(pose, joints)
        return miss

    def set_gripper(self, arm: str, opening: float) -> dict[str, Any]:
        """Open (1) or close (0) the gripper where the arm is, and wait for the fingers. Returns the reading and
        `holding` (closed on something)."""
        self._arm(arm)
        self._drive(SetGripper(arm, float(np.clip(opening, 0.0, 1.0))))
        obs = self._obs()
        return jsonable({"gripper": obs.gripper(arm), "holding": self._holding(arm, obs)})

    def home(self, arm: str = "both", open_gripper: bool | None = None) -> dict[str, Any]:
        """Send an arm (or 'both') back to its start pose in joint space. The gripper opens unless it is closed on
        something by its reading (`open_gripper` overrides)."""
        arms = ARMS if arm == "both" else (self._arm(arm),)
        obs = self._obs()
        grippers = {}
        for name in arms:
            opening = open_gripper if open_gripper is not None else not self._holding(name, obs)
            grippers[name] = self.card.gripper.open if opening else self.driver.gripper_command(name, obs)
        others = {a: self.driver.gripper_command(a, obs) for a in ARMS if a not in arms}
        first, *rest = arms  # both arms in the same steps, not one after the other
        driven = self._drive(JointHome(first, self.start_joints[first], grippers[first], others,
                                       also={a: (self.start_joints[a], grippers[a]) for a in rest}))
        results = {}
        for name in arms:
            if driven.result.success:
                self.driver.commands[name] = grippers[name]
            results[name] = {"ok": driven.result.success, "failure": driven.result.failure_code}
            if grippers[name] < 0.5:
                results[name]["kept_closed"] = ("the fingers read closed on something, so the grip stays closed; "
                                                f"home('{name}', open_gripper=True) opens it")
        return jsonable(results)

    def wait(self, steps: int = 5) -> dict[str, Any]:
        """Hold everything still for a few control steps (something settling or playing out). A cam_head frame
        is kept after every step."""
        if self.finished:
            raise RoboError("give_up() was called: the episode is over")
        for _ in range(max(1, min(int(steps), 50))):
            self._drive(HoldStill(1))
        return {"ok": True}

    def help(self, name: str | None = None) -> str:
        """The description of `robo.<name>` (without a name: every call's first line)."""
        if name is None:
            calls = [n for n in dir(self) if not n.startswith("_") and callable(getattr(self, n))]
            return "\n".join(f"{n}: {(getattr(self, n).__doc__ or '').strip().splitlines()[0] if getattr(self, n).__doc__ else ''}" for n in calls)
        target = getattr(self, name, None)
        if target is None or name.startswith("_"):
            raise RoboError(f"robo has no {name!r}")
        return (target.__doc__ or "(no description)").strip()

    def give_up(self) -> None:
        """End the episode as failed, for a task that can't be done. A task that succeeds ends by itself, so
        never call this to say you are finished."""
        self.finished = True
        self.bridge.finish()
