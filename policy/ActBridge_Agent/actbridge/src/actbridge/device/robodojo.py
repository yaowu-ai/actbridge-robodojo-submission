"""RoboDojo observation/action codec for the dual-arm EE action space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from actbridge.errors import DeviceError
from actbridge.primitives.base import ArmTarget, Step

IMAGE_KEYS = ("color", "colors", "rgb", "image")
PREFERRED_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def decode_rgb(value: Any) -> np.ndarray:
    """A camera's colour image as an RGB uint8 array. XPolicyLab's policy server decodes every observation before
    the policy sees it, so the image is already an array: nothing is decoded here."""
    array = np.asarray(value)
    if array.ndim == 3 and array.shape[-1] >= 3 and array.dtype == np.uint8:
        return np.ascontiguousarray(array[..., :3])
    raise DeviceError(f"expected a decoded RGB image (uint8 [height, width, 3]), got {type(value).__name__} "
                      f"{getattr(array, 'shape', '')}")


@dataclass
class RoboDojoObs:
    """One RoboDojo `get_obs()` dict, with typed accessors for the parts primitives use."""

    raw: dict[str, Any]

    @property
    def state(self) -> dict[str, Any]:
        return self.raw.get("state", {})

    @property
    def instruction(self) -> str:
        return str(self.raw.get("instruction", ""))

    @property
    def detailed_instruction(self) -> str:
        """The task's official detailed description, where the environment supplies one (`extra_info`)."""
        value = (self.raw.get("extra_info") or {}).get("detailed_instruction")
        if isinstance(value, (list, tuple)):
            value = "\n".join(str(part) for part in value)
        return str(value or "").strip()

    @property
    def arms(self) -> tuple[str, ...]:
        return ("left", "right")

    def pose(self, arm: str) -> np.ndarray:
        value = np.asarray(self.state.get(f"{arm}_ee_pose"), dtype=np.float64).reshape(-1)
        if value.size != 7:
            raise DeviceError(f"missing {arm}_ee_pose in robot state")
        return value

    def gripper(self, arm: str) -> float:
        return float(np.asarray(self.state.get(f"{arm}_ee_joint_state", [1.0])).reshape(-1)[0])

    def joints(self, arm: str) -> np.ndarray | None:
        """The arm's joint positions (rad), or None when the env config does not observe them."""
        value = self.state.get(f"{arm}_arm_joint_state")
        return None if value is None else np.asarray(value, dtype=np.float64).reshape(-1)

    def camera(self, name: str) -> dict[str, Any]:
        camera = self.raw.get("vision", {}).get(name)
        if not isinstance(camera, dict):
            raise DeviceError(f"camera {name!r} is missing")
        return camera

    def images(self) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = {}
        vision = self.raw.get("vision", {})
        if not isinstance(vision, dict):
            return result
        for name in (*PREFERRED_CAMERAS, *vision.keys()):
            if name in result or not isinstance(vision.get(name), dict):
                continue
            for key in IMAGE_KEYS:
                if key in vision[name]:
                    result[name] = decode_rgb(vision[name][key])
                    break
        return result


def to_action(step: Step, hold: dict[str, ArmTarget]) -> dict[str, list[float]]:
    """Full dual-arm action; arms the step doesn't drive stay at `hold`.

    Flange poses (RoboDojo solves IK for each) unless the step gives joint positions, which
    RoboDojo applies directly. One action can't mix the two, so a joint step must cover both arms.
    """
    targets = {arm: step.get(arm) or hold[arm] for arm in ("left", "right")}
    in_joints = [target.joints is not None for target in targets.values()]
    if any(in_joints) and not all(in_joints):
        raise DeviceError("a joint-space step must give joint positions for both arms")
    action: dict[str, list[float]] = {}
    for arm, target in targets.items():
        if target.joints is not None:
            action[f"{arm}_arm_joint_state"] = np.asarray(target.joints, dtype=np.float64).tolist()
        else:
            action[f"{arm}_ee_pose"] = np.asarray(target.pose, dtype=np.float64).tolist()
        action[f"{arm}_ee_joint_state"] = [float(target.gripper)]
    return action
