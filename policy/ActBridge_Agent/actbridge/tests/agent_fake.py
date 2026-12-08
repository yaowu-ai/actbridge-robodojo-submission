"""A kinematic dual-X5 that plays a `StepBridge` the way RoboDojo's client plays the policy server."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from actbridge.agent.bridge import StepBridge
from actbridge.device.card import DeviceCard
from actbridge.geometry import mat_to_quat
from actbridge.kinematics import ArmKinematics

CARD = DeviceCard.builtin("robodojo_dual_x5")
KIN = {arm: ArmKinematics(CARD.kinematics, spec.base) for arm, spec in CARD.arms.items()}


class JointDevice:
    """Joint actions in; the flange pose (FK of the joints) and the gripper out. It ends the episode after `step_lim`
    steps, as the benchmark does, and never tells the policy that number.

    A gripper commanded closed reads `held` (0 = closed on nothing).
    """

    def __init__(self, step_lim: int = 2000, held: float = 0.0, instruction: str = "Pick up the block."):
        self.joints = {arm: np.zeros(6) for arm in KIN}
        self.grip = {arm: 1.0 for arm in KIN}
        self.steps, self.step_lim, self.held, self.instruction = 0, step_lim, held, instruction
        self.actions: list[dict[str, Any]] = []
        self.waits = 0

    def obs(self) -> dict[str, Any]:
        state = {}
        for arm, kin in KIN.items():
            flange = kin.fk(self.joints[arm])
            state[f"{arm}_arm_joint_state"] = self.joints[arm].tolist()
            state[f"{arm}_ee_pose"] = [*flange[:3, 3], *mat_to_quat(flange[:3, :3])]
            state[f"{arm}_ee_joint_state"] = [self.grip[arm]]
        # What deploy.py sends: the environment's observation, nothing added.
        return {"state": state, "vision": {}, "instruction": self.instruction}

    def apply(self, action: dict[str, Any]) -> None:
        self.actions.append(action)
        for arm in KIN:
            if f"{arm}_arm_joint_state" in action:
                self.joints[arm] = np.asarray(action[f"{arm}_arm_joint_state"], dtype=np.float64)
            command = action[f"{arm}_ee_joint_state"][0]
            self.grip[arm] = self.held if command < 0.5 else command
        self.steps += 1

    def play(self, bridge: StepBridge, max_requests: int = 10_000) -> None:
        """deploy.py's loop: observation, then actions (or a wait), until the agent finishes or the episode's steps are spent."""
        for _ in range(max_requests):
            if self.steps >= self.step_lim:
                break
            bridge.update_obs(self.obs())
            actions = bridge.get_action()
            if isinstance(actions, dict):
                self.waits += 1
                continue
            if not actions:
                break
            for action in actions:
                self.apply(action)
                if self.steps >= self.step_lim:
                    break
        bridge.update_obs(self.obs())
        bridge.close()

    def start(self, bridge: StepBridge) -> threading.Thread:
        thread = threading.Thread(target=self.play, args=(bridge,), daemon=True)
        thread.start()
        return thread
