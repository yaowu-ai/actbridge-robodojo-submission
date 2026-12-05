"""Plain motions: move an arm to a pose, or keep everything still."""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np

from actbridge.device.card import DeviceCard
from actbridge.geometry import quat_angle, quat_to_mat, slerp
from actbridge.primitives.base import ArmTarget, Observation, Primitive, PrimitiveContext, PrimitiveResult, PrimitiveRun


class MoveTo(Primitive):
    """Move one arm to a flange pose in short straight-line hops, gripper unchanged.

    Only the position is interpolated; every hop commands the target orientation, so pass
    the current orientation unless a wrist turn is intended (each step is one IK solve).

    Post: success when the arm ends within the card's reach tolerance, else failure `unreached`.
    """

    name: ClassVar[str] = "move_to"

    def __init__(self, arm: str, pose: np.ndarray, steps: int = 4, settle: int = 1):
        self.arm, self.pose, self.steps, self.settle = arm, np.asarray(pose, dtype=np.float64), steps, settle

    def run(self, ctx: PrimitiveContext, obs: Observation) -> PrimitiveRun:
        start, gripper = obs.pose(self.arm), obs.gripper(self.arm)
        chunk = []
        for i in range(1, self.steps + 1):
            t = i / self.steps
            pose = np.concatenate([start[:3] + (self.pose[:3] - start[:3]) * t, self.pose[3:]])
            chunk.append({self.arm: ArmTarget(pose, gripper)})
        chunk += [{self.arm: ArmTarget(self.pose, gripper)}] * self.settle
        obs = yield chunk
        error = float(np.linalg.norm(obs.pose(self.arm)[:3] - self.pose[:3]))
        if error > ctx.card.reach.tolerance:
            return PrimitiveResult(False, "unreached", {"error_m": error})
        return PrimitiveResult(True, data={"error_m": error})


def fingertip(pose: np.ndarray, offset: float) -> np.ndarray:
    """World position of the fingertip pads for a flange pose (the fingers extend along flange +x)."""
    return np.asarray(pose[:3], dtype=np.float64) + quat_to_mat(pose[3:])[:, 0] * offset


class MoveTip(Primitive):
    """Move one arm's fingertips to a world point with a given flange orientation, then set the gripper.

    This is the free-form motion a planner composes skills from, so it guards the device
    instead of the task: the flange is clamped into the card's workspace and the fingertips
    are kept `contact.table_clearance` above the table. Position moves in hops of at most
    `manipulation.hop_length` (or the `hop` given) and the wrist turns at most `manipulation.max_turn_deg` per step,
    because each step is one IK solve. A gripper change happens after arriving, held for
    `gripper.max_close_checks` steps so the fingers finish moving. With `settle=False` the gripper
    command is sent from the first step and nothing extra is held: for a caller that already
    commanded this opening and only needs to repeat it (a held object keeps a closed gripper's
    reading partly open, so repeating the reading instead would loosen the grip).

    Post: success when the fingertips end within the card's reach tolerance of the (clamped)
    target, else failure `unreached` (contact stopped the arm, or IK could not reach the pose).
    `data` has the reached fingertip position, the miss distance and whether the target was clamped.
    """

    name: ClassVar[str] = "move_tip"
    trace_fields: ClassVar[dict[str, str]] = {
        "move.error_m": "distance between the commanded and reached fingertip position (m)",
        "move.turn_deg": "wrist rotation the move commanded (deg)",
    }

    def __init__(
        self, arm: str, tip: np.ndarray, quat: np.ndarray, gripper: float | None = None, settle: bool = True,
        settle_max: int = 0, hop: float | None = None, turn_limit: float | None = None,
    ):
        self.arm = arm
        self.turn_limit = turn_limit
        self.settle_max = settle_max
        self.tip = np.asarray(tip, dtype=np.float64)
        self.quat = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
        self.gripper = gripper
        self.settle = settle
        self.hop = hop

    def target(self, card) -> tuple[np.ndarray, bool]:
        """Flange position for the requested fingertips after the safety clamps, and whether they changed it."""
        tip = self.tip.copy()
        if card.table is not None:
            tip[2] = max(tip[2], card.table.z + card.contact.table_clearance)
        flange = tip - quat_to_mat(self.quat)[:, 0] * card.gripper.fingertip_offset
        bounds = (card.workspace.x, card.workspace.y, card.workspace.z)
        flange = np.array([min(max(value, lo), hi) for value, (lo, hi) in zip(flange, bounds)])
        reached_tip = flange + quat_to_mat(self.quat)[:, 0] * card.gripper.fingertip_offset
        return flange, bool(np.linalg.norm(reached_tip - self.tip) > 1e-9)

    def run(self, ctx: PrimitiveContext, obs: Observation) -> PrimitiveRun:
        card, spec = ctx.card, ctx.card.manipulation
        start, gripper = obs.pose(self.arm), obs.gripper(self.arm)
        if self.gripper is not None and not self.settle:
            gripper = self.gripper
        flange, clamped = self.target(card)
        turn = quat_angle(start[3:], self.quat)
        hop = self.hop or spec.hop_length
        count = max(
            1,
            # The epsilon keeps an exact multiple of the limit from costing an extra step on some
            # platforms' rounding (a 3 cm move with 3 cm hops took 2 hops on Linux, 1 on macOS).
            math.ceil(float(np.linalg.norm(flange - start[:3])) / hop - 1e-9),
            math.ceil(math.degrees(turn) / (self.turn_limit or spec.max_turn_deg) - 1e-9),
        )
        chunk = []
        for i in range(1, count + 1):
            t = i / count
            pose = np.concatenate([start[:3] + (flange - start[:3]) * t, slerp(start[3:], self.quat, t)])
            chunk.append({self.arm: ArmTarget(pose, gripper)})
        final = np.concatenate([flange, self.quat])
        if self.gripper is None or not self.settle:
            chunk.append({self.arm: ArmTarget(final, gripper)})
        else:
            chunk += [{self.arm: ArmTarget(final, self.gripper)}] * card.gripper.max_close_checks
        obs = yield chunk
        goal = fingertip(final, card.gripper.fingertip_offset)
        error = float(np.linalg.norm(fingertip(obs.pose(self.arm), card.gripper.fingertip_offset) - goal))
        held = chunk[-1]
        settled = 0
        # The joints lag the commanded hops, most on long moves that also turn the wrist: hold at the goal while
        # each step still brings the fingertips closer (agent_probe_1029: 30% of approaches ended > 1 cm short).
        while settled < self.settle_max and error > spec.move_settle_error:
            obs = yield [held]
            settled += 1
            now = float(np.linalg.norm(fingertip(obs.pose(self.arm), card.gripper.fingertip_offset) - goal))
            closer, error = error - now, now
            if closer < spec.move_settle_progress:
                break
        reached = fingertip(obs.pose(self.arm), card.gripper.fingertip_offset)
        ctx.log("move", error_m=error, turn_deg=math.degrees(turn), clamped=clamped, target=goal, settled=settled)
        data = {"error_m": error, "tip": reached, "goal": goal, "clamped": clamped}
        if error > card.reach.tolerance:
            return PrimitiveResult(False, "unreached", data)
        return PrimitiveResult(True, data=data)


class SetGripper(Primitive):
    """Command one arm's gripper in place and wait, a step at a time, until the fingers stop moving.

    The arm holds the pose it started at. The reading counts as settled once it changes less than
    `gripper.settled_delta` between steps after at least `gripper.min_settle_checks` steps, or after
    `gripper.max_close_checks` steps. Post: success always; `data` has the settled reading, whether it is above
    `gripper.miss_threshold` (something is between the fingers) and the gap that reading means
    (`gripper.width_per_reading`).
    """

    name: ClassVar[str] = "set_gripper"

    def __init__(self, arm: str, opening: float):
        self.arm, self.opening = arm, float(opening)

    def run(self, ctx: PrimitiveContext, obs: Observation) -> PrimitiveRun:
        spec = ctx.card.gripper
        pose = obs.pose(self.arm)
        previous = obs.gripper(self.arm)
        for step in range(1, spec.max_close_checks + 1):
            obs = yield [{self.arm: ArmTarget(pose, self.opening)}]
            reading = obs.gripper(self.arm)
            settled = step >= spec.min_settle_checks and abs(reading - previous) < spec.settled_delta
            previous = reading
            if settled:
                break
        data = {"reading": previous, "closed_on_something": previous > spec.miss_threshold,
                "width_m": previous * spec.width_per_reading, "steps": step}
        ctx.log("set_gripper", arm=self.arm, command=self.opening, **data)
        return PrimitiveResult(True, data=data)


class HoldStill(Primitive):
    """Keep every arm where it was for `steps` control steps (e.g. while a planner retries)."""

    name: ClassVar[str] = "hold_still"

    def __init__(self, steps: int = 5):
        self.steps = steps

    def run(self, ctx: PrimitiveContext, obs: Observation) -> PrimitiveRun:
        yield [{}] * self.steps
        return PrimitiveResult(True)


def wound(card: DeviceCard, joints: np.ndarray | None) -> bool:
    """Whether an arm's joint reading is outside what flange-pose control leaves it in (wound up or blown up)."""
    if joints is None:
        return False
    joints = np.asarray(joints, dtype=np.float64)
    return bool(not np.isfinite(joints).all() or np.abs(joints).max() > card.recovery.joint_bound)


class JointHome(Primitive):
    """Drive one arm's joints back to `home` (its starting joints) in joint space, bypassing IK.

    For an arm whose joints got wound up (see `wound`): flange-pose steps would keep asking the
    simulator's IK from that state. The arm moves at most `recovery.joint_step` per joint per step,
    and the other arms hold the joints they have. `gripper` is commanded throughout; `grippers` gives
    the other arms' gripper commands (default: their readings, which for a held object are partly open).
    `also` sends more arms home in the same steps ({arm: (home, gripper)}), instead of one after the other.
    `settle_early` stops holding at home once every moving joint is within `recovery.settle_tolerance`,
    instead of always holding `recovery.settle` steps.
    Pre: the device observes joint positions (`obs.joints`).
    Post: success when every joint ends within `recovery.tolerance` of `home`; failure `too_far`
    (nothing commanded) when that needs more than `recovery.max_travel` on some joint, `stuck` otherwise.
    """

    name: ClassVar[str] = "joint_home"
    trace_fields: ClassVar[dict[str, str]] = {
        "joint_home.travel_rad": "largest joint change the unwinding had to make (rad)",
        "joint_home.error_rad": "largest joint error from home after unwinding (rad)",
    }

    def __init__(self, arm: str, home: np.ndarray, gripper: float, grippers: dict[str, float] | None = None,
                 also: dict[str, tuple[np.ndarray, float]] | None = None, settle_early: bool = False):
        self.arm, self.home, self.gripper = arm, np.asarray(home, dtype=np.float64), gripper
        self.grippers = grippers or {}
        self.moving = {arm: (self.home, gripper)}
        self.moving.update({name: (np.asarray(h, dtype=np.float64), g) for name, (h, g) in (also or {}).items()})
        self.settle_early = settle_early

    def run(self, ctx: PrimitiveContext, obs: Observation) -> PrimitiveRun:
        spec = ctx.card.recovery
        joints = {arm: np.asarray(obs.joints(arm), dtype=np.float64) for arm in obs.arms}  # type: ignore[attr-defined]
        start = joints[self.arm]
        travels = {arm: float(np.abs(home - joints[arm]).max()) if np.isfinite(joints[arm]).all() else math.inf
                   for arm, (home, _) in self.moving.items()}
        travel = max(travels.values())
        if travel > spec.max_travel:
            ctx.log("joint_home", arm=self.arm, outcome="too_far", travel_rad=travel, joints=start)
            yield [{}]
            return PrimitiveResult(False, "too_far", {"travel_rad": travel})
        holds = {
            arm: ArmTarget(obs.pose(arm), self.grippers.get(arm, obs.gripper(arm)), joints[arm])
            for arm in obs.arms
            if arm not in self.moving
        }
        poses = {arm: obs.pose(arm) for arm in self.moving}

        def step(t: float) -> dict[str, ArmTarget]:
            return {**holds, **{arm: ArmTarget(poses[arm], gripper, joints[arm] + (home - joints[arm]) * t)
                                for arm, (home, gripper) in self.moving.items()}}

        def error(obs: Observation) -> float:
            return max(float(np.abs(np.asarray(obs.joints(arm), dtype=np.float64) - home).max())  # type: ignore[attr-defined]
                       for arm, (home, _) in self.moving.items())

        count = max(1, math.ceil(travel / spec.joint_step - 1e-9))
        chunk = [step(i / count) for i in range(1, count + 1)]
        if not self.settle_early:
            obs = yield chunk + [step(1.0)] * spec.settle
        else:  # hold at home only while some joint is still more than settle_tolerance off
            obs = yield chunk
            for _ in range(spec.settle):
                if error(obs) <= spec.settle_tolerance:
                    break
                obs = yield [step(1.0)]
        error_rad = error(obs)
        ok = error_rad <= spec.tolerance
        ctx.log("joint_home", arm=self.arm, outcome="home" if ok else "stuck", travel_rad=travel, error_rad=error_rad,
                joints=start, arms=sorted(self.moving))
        return PrimitiveResult(ok, None if ok else "stuck", {"travel_rad": travel, "error_rad": error_rad})
