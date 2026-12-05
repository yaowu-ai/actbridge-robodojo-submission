"""Joint readings, joint-space actions and unwinding a wound-up arm (JointHome)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from actbridge.device.card import DeviceCard
from actbridge.device.robodojo import RoboDojoObs, to_action
from actbridge.errors import DeviceError
from actbridge.primitives.base import ArmTarget, PrimitiveContext
from actbridge.primitives.motion import JointHome, wound

CARD = DeviceCard.builtin("robodojo_dual_x5")
POSE = np.array([0.3, -0.2, 1.0, 1.0, 0.0, 0.0, 0.0])
# The press probe's right arm just before it blew up: 4th joint at 4.7 rad, 5th a full turn round.
WOUND = np.array([0.80, 1.88, 1.59, 4.70, -6.28, 0.05])
HOME = np.zeros(6)


class JointArm:
    """Arms whose joints track joint-space commands, optionally stopping short on one joint."""

    arms = ("left", "right")

    def __init__(self, right_joints, stuck_at: float | None = None):
        self.joints_now = {"left": np.full(6, 0.1), "right": np.asarray(right_joints, dtype=np.float64)}
        self.grippers = {"left": 0.3, "right": 1.0}
        self.stuck_at = stuck_at  # the right arm's 5th joint can't get above this
        self.steps: list[dict] = []

    def pose(self, arm):
        return POSE.copy()

    def gripper(self, arm):
        return self.grippers[arm]

    def joints(self, arm):
        return self.joints_now[arm].copy()

    def apply(self, chunk):
        for step in chunk:
            self.steps.append(step)
            for arm, target in step.items():
                assert target.joints is not None
                joints = np.asarray(target.joints, dtype=np.float64).copy()
                if arm == "right" and self.stuck_at is not None:
                    joints[4] = min(joints[4], self.stuck_at)
                self.joints_now[arm] = joints


def run(primitive, arm):
    log = []
    generator = primitive.run(PrimitiveContext(CARD, lambda phase, **d: log.append({"phase": phase, **d})), arm)
    chunk = next(generator)
    while True:
        arm.apply(chunk)
        try:
            chunk = generator.send(arm)
        except StopIteration as stop:
            return stop.value, log


def test_joint_readings_and_wound_arms():
    obs = RoboDojoObs({"state": {"right_arm_joint_state": WOUND.tolist(), "right_ee_pose": POSE.tolist()}})
    np.testing.assert_allclose(obs.joints("right"), WOUND)
    assert obs.joints("left") is None and not wound(CARD, None)
    assert wound(CARD, WOUND) and wound(CARD, [0, 0, 0, 0, math.nan, 0])
    assert not wound(CARD, [0.8, 2.2, 2.1, -1.6, 0.0, 1.0])  # a deep press: normal work stays within +-3.2 rad


def test_joint_steps_become_joint_actions_and_cannot_mix_with_poses():
    joint_step = {arm: ArmTarget(POSE, 0.0, np.full(6, 0.5)) for arm in ("left", "right")}
    action = to_action(joint_step, {})
    assert set(action) == {"left_arm_joint_state", "right_arm_joint_state", "left_ee_joint_state", "right_ee_joint_state"}
    assert action["left_arm_joint_state"] == [0.5] * 6
    with pytest.raises(DeviceError):
        to_action({"right": ArmTarget(POSE, 0.0, np.zeros(6))}, {"left": ArmTarget(POSE, 1.0), "right": ArmTarget(POSE, 1.0)})


def test_unwinding_turns_the_arm_home_in_small_steps_while_the_other_arm_holds():
    arm = JointArm(WOUND)
    result, log = run(JointHome("right", HOME, 1.0, {"left": 0.0}), arm)
    assert result.success and log[-1]["outcome"] == "home"
    np.testing.assert_allclose(arm.joints_now["right"], HOME)
    path = [np.asarray(s["right"].joints) for s in arm.steps]
    steps = np.abs(np.diff(np.vstack([WOUND, *path]), axis=0)).max(axis=1)
    assert steps.max() <= CARD.recovery.joint_step + 1e-9
    assert len(path) == math.ceil(6.28 / CARD.recovery.joint_step) + CARD.recovery.settle
    # The other arm keeps its joints and the gripper command it was given (a held object stays held).
    assert all(np.allclose(s["left"].joints, 0.1) and s["left"].gripper == 0.0 for s in arm.steps)


def test_unwinding_reports_an_arm_that_does_not_get_home_or_is_too_far_gone():
    result, log = run(JointHome("right", HOME, 1.0), JointArm(WOUND, stuck_at=-3.0))
    assert not result.success and result.failure_code == "stuck" and log[-1]["error_rad"] == pytest.approx(3.0)
    blown_up = JointArm([-79.5, -34.9, -47.6, 104.5, 423.5, -27.0])
    result, log = run(JointHome("right", HOME, 1.0), blown_up)
    assert result.failure_code == "too_far" and blown_up.steps == [{}]  # nothing commanded beyond max_travel


def test_an_early_settle_stops_holding_once_the_joints_are_home_and_more_arms_go_together():
    arm = JointArm(WOUND)
    result, _ = run(JointHome("right", HOME, 1.0, also={"left": (HOME, 1.0)}, settle_early=True), arm)
    assert result.success and len(arm.steps) == math.ceil(6.28 / CARD.recovery.joint_step)  # no hold: already home
    np.testing.assert_allclose(arm.joints_now["right"], HOME)
    np.testing.assert_allclose(arm.joints_now["left"], HOME)
    assert all(s["left"].gripper == 1.0 for s in arm.steps)
    stuck = JointArm(WOUND, stuck_at=-3.0)
    result, _ = run(JointHome("right", HOME, 1.0, settle_early=True), stuck)
    assert not result.success and len(stuck.steps) == math.ceil(6.28 / CARD.recovery.joint_step) + CARD.recovery.settle
