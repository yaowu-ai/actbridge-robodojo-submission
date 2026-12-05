"""Runs actbridge primitives to their end through a `StepBridge`, commanding the arms in joints.

Each chunk of flange poses a primitive yields is solved into joints from the arms' current joints
(`JointSpace`), so the device never has to pick an IK branch itself. An arm a step leaves out holds its pose
with the gripper last commanded to it in this episode (its reading would loosen a held object's grip).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from actbridge.agent.bridge import StepBridge
from actbridge.device.card import DeviceCard
from actbridge.device.robodojo import RoboDojoObs, to_action
from actbridge.errors import ActBridgeError
from actbridge.kinematics import JointSpace
from actbridge.primitives.base import ArmTarget, Primitive, PrimitiveContext, PrimitiveResult


def jsonable(value: Any, digits: int = 4) -> Any:
    """`value` with numpy types turned into plain lists and numbers (floats rounded), for traces and replies."""
    if isinstance(value, dict):
        return {str(k): jsonable(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v, digits) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist(), digits)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return round(value, digits)
    return value


def step_limit(raw: dict[str, Any]) -> int | None:
    """The episode's step limit as the deploy adapter tags it onto each observation, if it does. The steps taken
    are counted on the policy side (`Driver.steps`): nothing else is read from the environment object."""
    try:
        return int(raw["step_lim"])
    except (KeyError, TypeError, ValueError):
        return None


@dataclass
class Driven:
    result: PrimitiveResult
    steps: int
    phases: list[dict[str, Any]] = field(default_factory=list)


class Driver:
    def __init__(self, card: DeviceCard, bridge: StepBridge, log: Callable[..., None] = lambda phase, **d: None):
        self.card, self.bridge, self.log = card, bridge, log
        self.commands: dict[str, float] = {}  # arm -> gripper last commanded this episode
        self.steps = 0  # steps this driver had the device play (one driver per episode: the episode's step count)

    def obs(self) -> RoboDojoObs:
        return RoboDojoObs(self.bridge.observe())

    def gripper_command(self, arm: str, obs: RoboDojoObs) -> float:
        return self.commands.get(arm, obs.gripper(arm))

    def run(self, primitive: Primitive, card: DeviceCard | None = None) -> Driven:
        """Run `primitive` to its end (with `card` in place of the device's, for a program that tunes it); it
        stops early with failure `step_limit` when the episode's budget is spent."""
        card = card or self.card
        phases: list[dict[str, Any]] = []

        def log(phase: str, **details: Any) -> None:
            phases.append(jsonable({"phase": phase, **details}))
            self.log(phase, **details)

        joints = JointSpace(card, log)
        obs = self.obs()
        hold = {arm: ArmTarget(obs.pose(arm), self.gripper_command(arm, obs)) for arm in obs.arms}
        run = primitive.run(PrimitiveContext(card, log), obs)
        steps = 0
        try:
            chunk = next(run)
            while True:
                converted = joints.convert(chunk, hold, obs)
                if any(target.joints is None for step in converted for target in step.values()):
                    raise ActBridgeError(f"the arms can't be commanded in joints ({joints.off or 'a joint reading is out of bounds'})")
                actions = [to_action(step, hold) for step in converted]
                for step in converted:
                    for arm, target in step.items():
                        hold[arm] = ArmTarget(target.pose, target.gripper)
                        self.commands[arm] = float(target.gripper)
                raw = self.bridge.run(actions)
                steps += len(actions)
                self.steps += len(actions)
                obs = RoboDojoObs(raw)
                limit = step_limit(raw)
                if limit is not None and self.steps >= limit:
                    return Driven(PrimitiveResult(False, "step_limit"), steps, phases)
                chunk = run.send(obs)
        except StopIteration as stop:
            result = stop.value if isinstance(stop.value, PrimitiveResult) else PrimitiveResult(True)
        return Driven(result, steps, phases)
