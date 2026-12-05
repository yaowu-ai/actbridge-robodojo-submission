"""Arm kinematics from the device card, and flange-pose steps turned into joint steps solved from the current joints.

A device that solves IK itself for every flange-pose step may pick a solution on another joint branch than the
arm is on (RoboDojo's cuRobo keeps the cheapest of many seeds, and the X5's joints 1-5 may turn +-10 rad), so
the arm can wind a joint up by a full turn within one step and later blow up in physics. `JointSpace` solves
each step here instead, starting from the joints the previous step ended on, and commands the joints.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from actbridge.device.card import DeviceCard, KinematicsSpec
from actbridge.geometry import quat_to_mat
from actbridge.primitives.base import ArmTarget, Observation, Step


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * k @ k


def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF convention: fixed-axis roll about x, then pitch about y, then yaw about z."""
    return _axis_rotation((0, 0, 1), yaw) @ _axis_rotation((0, 1, 0), pitch) @ _axis_rotation((1, 0, 0), roll)


def _rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Rotation vector (world frame) that turns `current` into `target`."""
    relative = target @ current.T
    angle = math.acos(max(-1.0, min(1.0, (np.trace(relative) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:  # a half turn: take the axis from the symmetric part
        axis = np.sqrt(np.maximum(np.diag(relative) + 1.0, 0.0) / 2.0)
        norm = np.linalg.norm(axis)
    return axis / norm * angle


class ArmKinematics:
    """Forward and inverse kinematics of one arm, in the world frame (the flange is the chain's last link)."""

    def __init__(self, spec: KinematicsSpec, base: tuple[float, float, float]):
        self.spec = spec
        self.base = np.eye(4)
        self.base[:3, :3] = _axis_rotation((0, 0, 1), math.radians(spec.base_yaw_deg))
        self.base[:3, 3] = base
        self.origins = []
        for joint in spec.joints:
            origin = np.eye(4)
            origin[:3, :3] = _rpy(*joint.origin_rpy)
            origin[:3, 3] = joint.origin_xyz
            self.origins.append(origin)

    def frames(self, joints: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """The flange's world transform, and each joint's world axis and position (for the Jacobian)."""
        transform = self.base.copy()
        axes, points = [], []
        for origin, joint, angle in zip(self.origins, self.spec.joints, joints):
            transform = transform @ origin
            axis = transform[:3, :3] @ np.asarray(joint.axis, dtype=np.float64)
            axes.append(axis / np.linalg.norm(axis))
            points.append(transform[:3, 3].copy())
            turn = np.eye(4)
            turn[:3, :3] = _axis_rotation(joint.axis, float(angle))
            transform = transform @ turn
        return transform, axes, points

    def fk(self, joints: np.ndarray) -> np.ndarray:
        return self.frames(joints)[0]

    def ik(self, pose: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, float]:
        """Joints that put the flange at `pose` ([x, y, z, qw, qx, qy, qz]), found from `seed` (damped least
        squares, every joint kept within +-joint_limit), and the position error left (m)."""
        spec = self.spec
        target_rotation = quat_to_mat(np.asarray(pose[3:], dtype=np.float64))
        target_position = np.asarray(pose[:3], dtype=np.float64)
        joints = np.clip(np.asarray(seed, dtype=np.float64).copy(), -spec.joint_limit, spec.joint_limit)
        weight = spec.ik_rotation_weight
        for _ in range(spec.ik_iterations):
            transform, axes, points = self.frames(joints)
            position_error = target_position - transform[:3, 3]
            rotation_error = _rotation_error(target_rotation, transform[:3, :3])
            if np.linalg.norm(position_error) < spec.ik_tolerance and weight * np.linalg.norm(rotation_error) < spec.ik_tolerance:
                break
            error = np.concatenate([position_error, weight * rotation_error])
            jacobian = np.zeros((6, len(joints)))
            for i, (axis, point) in enumerate(zip(axes, points)):
                jacobian[:3, i] = np.cross(axis, transform[:3, 3] - point)
                jacobian[3:, i] = weight * axis
            damping = spec.ik_damping**2 * np.eye(6)
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, error)
            joints = np.clip(joints + step, -spec.joint_limit, spec.joint_limit)
        reached = self.fk(joints)
        miss = float(np.linalg.norm(reached[:3, 3] - target_position))
        miss = max(miss, weight * float(np.linalg.norm(_rotation_error(target_rotation, reached[:3, :3]))))
        return joints, miss


class JointSpace:
    """Commands joints solved here from flange-pose steps, each step starting from the joints the last one ended on.

    Every get_action starts from the observed joints, after checking that FK of them gives the observed flange
    (`check_tolerance`); without joint readings, or when they disagree, the episode keeps flange-pose steps.
    A pose no solve gets within `ik_unreachable` of leaves the arm at its joints, as the device's IK does.
    Steps that already give joints (an unwinding) pass unchanged; so do the calls in which an arm reads out of
    `recovery.joint_bound`, whose solve would start from the broken state.
    """

    def __init__(self, card: DeviceCard, log: Callable[..., None] = lambda phase, **details: None):
        if card.kinematics is None:
            raise ValueError(f"device card {card.name!r} has no kinematics section")
        self.card, self.log = card, log
        self.arms = {arm: ArmKinematics(card.kinematics, spec.base) for arm, spec in card.arms.items()}
        self.reset()

    def reset(self) -> None:
        self.off: str | None = None  # why this episode fell back to flange-pose steps

    def _observed(self, obs: Observation) -> dict[str, np.ndarray] | None:
        joints = {}
        for arm, kinematics in self.arms.items():
            reading = getattr(obs, "joints", lambda _: None)(arm)
            if reading is None:
                self._fall_back("no joint readings")
                return None
            reading = np.asarray(reading, dtype=np.float64)
            if not np.isfinite(reading).all() or np.abs(reading).max() > self.card.recovery.joint_bound:
                return None  # wound or broken: this call stays in flange poses (an unwinding is joints anyway)
            flange = kinematics.fk(reading)
            observed = obs.pose(arm)
            miss = float(np.linalg.norm(flange[:3, 3] - observed[:3]))
            if miss > self.card.kinematics.check_tolerance:
                self._fall_back(f"FK of the {arm} arm's joints is {miss * 1000:.1f} mm from its observed flange")
                return None
            joints[arm] = reading
        return joints

    def _fall_back(self, reason: str) -> None:
        if self.off is None:
            self.off = reason
            self.log("joint_space_off", reason=reason)

    def convert(self, chunk: list[Step], hold: dict[str, ArmTarget], obs: Observation) -> list[Step]:
        """`chunk` with every flange-pose step turned into a joint step for every arm (or unchanged, see above)."""
        if self.off is not None:
            return chunk
        seeds = self._observed(obs)
        if seeds is None:
            return chunk
        converted = []
        for step in chunk:
            if any(target.joints is not None for target in step.values()):
                converted.append(step)
                seeds.update({arm: np.asarray(t.joints, dtype=np.float64) for arm, t in step.items() if t.joints is not None})
                continue
            new = {}
            for arm, kinematics in self.arms.items():
                target = step.get(arm) or hold[arm]
                joints, miss = kinematics.ik(target.pose, seeds[arm])
                if miss > self.card.kinematics.ik_unreachable:
                    joints = seeds[arm]  # unreachable: stay, as the device does when its IK fails
                seeds[arm] = joints
                new[arm] = ArmTarget(target.pose, target.gripper, joints)
            converted.append(new)
        return converted


TOP_DOWN_BAND_DEG = 5.0  # pitch this close to straight down reads as straight down in `wrist_angles`


def wrist_rotation(home: np.ndarray, pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Flange rotation for wrist angles relative to the arm's start rotation `home` (FK of its start joints).

    The start pose (all angles 0) points the fingers level, away from the robot. `pitch` tilts them down about
    the finger-opening axis (90 = straight down), `yaw` turns that heading about the vertical (+ toward the
    robot's left), and `roll` turns the fingers about their own axis.
    """
    turn = _axis_rotation((0, 0, 1), math.radians(yaw_deg)) @ home
    return turn @ _axis_rotation((0, 1, 0), math.radians(pitch_deg)) @ _axis_rotation((1, 0, 0), math.radians(roll_deg))


def wrist_angles(home: np.ndarray, rotation: np.ndarray) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees of a flange `rotation`, the inverse of `wrist_rotation`.

    Pointing straight down the heading is undefined, and within a few degrees of it yaw and roll are mostly noise
    (a top-down wrist off by 0.6 degrees read roll 15 degrees, median, up to 180): there roll reads 0 and yaw is
    how the fingers lie, which puts the angles at most ~4 degrees from the rotation (for |roll| <= 45).
    """
    finger = rotation[:, 0]
    start_heading, start_left, up = home[:, 0], home[:, 1], home[:, 2]  # the start pose's finger, opening and up axes
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(finger @ up)))))
    if abs(abs(pitch) - 90.0) < TOP_DOWN_BAND_DEG:
        opening = rotation[:, 1]  # pitch and yaw only turn the opening axis about the vertical
        return pitch, _wrap(math.degrees(math.atan2(float(opening @ -start_heading), float(opening @ start_left)))), 0.0
    yaw = math.degrees(math.atan2(float(finger @ start_left), float(finger @ start_heading)))
    base = wrist_rotation(home, pitch, yaw, 0.0)
    rest = base.T @ rotation  # what is left is a turn about the finger axis
    roll = math.degrees(math.atan2(float(rest[2, 1]), float(rest[1, 1])))
    return pitch, _wrap(yaw), _wrap(roll)


def _wrap(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0
