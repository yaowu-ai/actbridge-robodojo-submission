"""Top-down parallel-gripper grasping: grasp-and-lift, hold, release.

Migrated from the self-iterated luna_policy.py state machine. Every number
comes from the DeviceCard; the task only supplies where the object is.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from actbridge.device.card import DeviceCard
from actbridge.geometry import mat_to_quat, quat_to_mat, top_down_rotation
from actbridge.primitives.base import ArmTarget, Observation, Primitive, PrimitiveContext, PrimitiveResult, PrimitiveRun, Step


@dataclass(frozen=True)
class GraspTarget:
    """Where to grasp, in the world frame. Produced by perception, consumed by TopDownGrasp."""

    arm: str
    point: np.ndarray  # selected surface point on the object's top [x, y, z]
    object_top_z: float
    table_z: float | None
    squeeze_axis: np.ndarray | None = None  # horizontal direction the fingers close along
    evidence: dict[str, Any] = field(default_factory=dict, compare=False)  # how perception got here, for traces


def moves(arm: str, start: np.ndarray, end: np.ndarray, quat: np.ndarray, count: int, gripper: float) -> list[Step]:
    # Each step is one IK solve + control step; short hops keep IK near the
    # current configuration instead of jumping to a far branch.
    return [
        {arm: ArmTarget(np.concatenate([start[:3] + (end[:3] - start[:3]) * (i / count), quat]), gripper)}
        for i in range(1, count + 1)
    ]


def holds(arm: str, pose: np.ndarray, gripper: float, count: int) -> list[Step]:
    return [{arm: ArmTarget(np.asarray(pose), gripper)}] * count


def reachable_lift_point(card: DeviceCard, flange_point: np.ndarray, arm: str, height: float, max_reach: float) -> np.ndarray:
    """Raise the flange by `height`, pulling it toward the arm mount if needed to stay within `max_reach`."""
    base = np.asarray(card.arms[arm].base)
    lifted = flange_point + np.array([0.0, 0.0, height])
    offset = lifted - base
    if np.linalg.norm(offset) <= max_reach:
        return lifted
    horizontal = offset[:2]
    allowed = math.sqrt(max(max_reach**2 - offset[2] ** 2, 0.0))
    scale = allowed / max(np.linalg.norm(horizontal), 1e-6)
    return np.array([*(base[:2] + horizontal * scale), lifted[2]])


def horizontal_reach(card: DeviceCard, arm: str, point: np.ndarray) -> float:
    """Horizontal distance of a world point from the arm's mount (m)."""
    return float(np.linalg.norm(np.asarray(point, dtype=np.float64)[:2] - np.asarray(card.arms[arm].base)[:2]))


def top_down_reachable(card: DeviceCard, arm: str, point: np.ndarray) -> bool:
    """Whether a top-down wrist can get down to `point` (always True when the card has no measured limit)."""
    limit = card.reach.top_down_horizontal
    return limit is None or horizontal_reach(card, arm, point) <= limit


def _outward(card: DeviceCard, arm: str, point: np.ndarray, opening: np.ndarray | None) -> np.ndarray:
    """Horizontal unit vector the fingers can tilt toward: across the opening axis, away from the mount."""
    radial = np.asarray(point, dtype=np.float64)[:2] - np.asarray(card.arms[arm].base)[:2]
    radial /= max(float(np.linalg.norm(radial)), 1e-9)
    if opening is None:
        return radial
    across = np.array([-opening[1], opening[0]], dtype=np.float64)
    norm = float(np.linalg.norm(across))
    if norm < 1e-9:
        return radial
    across /= norm
    return across if float(across @ radial) >= 0 else -across


def grasp_tilt(card: DeviceCard, arm: str, point: np.ndarray, opening: np.ndarray | None = None) -> float | None:
    """Outward finger tilt (deg) a grasp at `point` needs: 0 when straight down reaches, None when no card tilt does.

    The fingers tilt about their opening axis (`opening`, horizontal; None = the best case, opening across the
    direction from the mount), which moves the flange toward the mount by fingertip_offset * sin(tilt) times how
    much the tilt direction points away from the mount.
    """
    limit = card.reach.top_down_horizontal
    if limit is None or horizontal_reach(card, arm, point) <= limit:
        return 0.0
    base = np.asarray(card.arms[arm].base)[:2]
    outward = _outward(card, arm, point, opening)
    for tilt in card.reach.grasp_tilts:
        flange = np.asarray(point, dtype=np.float64)[:2] - outward * math.sin(math.radians(tilt)) * card.gripper.fingertip_offset
        if float(np.linalg.norm(flange - base)) <= limit:
            return float(tilt)
    return None


def tilt_outward(rotation: np.ndarray, outward: np.ndarray, tilt_deg: float) -> np.ndarray:
    """A top-down flange `rotation` with the fingers tilted `tilt_deg` toward horizontal `outward` about the opening axis."""
    t = math.radians(tilt_deg)
    opening = rotation[:, 1]
    approach = np.array([math.sin(t) * outward[0], math.sin(t) * outward[1], -math.cos(t)])
    return np.column_stack([approach, opening, np.cross(approach, opening)])


@dataclass
class GraspPlan:
    arm: str
    quat: np.ndarray
    grasp_tip: np.ndarray
    pregrasp: np.ndarray  # flange poses [x, y, z, qw, qx, qy, qz]
    grasp: np.ndarray
    lift_start: np.ndarray
    lift: np.ndarray
    lift_reach: float
    tilt_deg: float = 0.0

    def flange(self, point: np.ndarray) -> np.ndarray:
        return np.concatenate([point, self.quat])


def plan_top_down_grasp(card: DeviceCard, target: GraspTarget, current_pose: np.ndarray, lift_height: float) -> GraspPlan:
    # ee_pose is the flange, not the fingertips: command a top-down wrist and
    # offset the flange upward so the finger pads reach the grasp point.
    rotation = top_down_rotation(quat_to_mat(current_pose[3:]), target.squeeze_axis)
    # Beyond straight-down reach, tilt the fingers outward so the flange stays within reach
    # (None: no tilt reaches either; go straight down and let the descent report the miss).
    tilt = grasp_tilt(card, target.arm, target.point, rotation[:, 1]) or 0.0
    if tilt:
        rotation = tilt_outward(rotation, _outward(card, target.arm, target.point, rotation[:, 1]), tilt)
    quat = mat_to_quat(rotation)
    tip_to_flange = -rotation[:, 0] * card.gripper.fingertip_offset

    object_top = target.object_top_z
    depth_below_top = card.grasp.min_depth
    if target.table_z is not None:
        depth_below_top = min(card.grasp.max_depth, max(card.grasp.min_depth, 0.5 * (object_top - target.table_z)))
    grasp_z = object_top - depth_below_top
    if target.table_z is not None:
        grasp_z = min(object_top, max(grasp_z, target.table_z + card.contact.table_clearance))
    grasp_tip = np.array([target.point[0], target.point[1], grasp_z])
    grasp_point = grasp_tip + tip_to_flange
    reach = card.reach.max_reach
    return GraspPlan(
        arm=target.arm,
        quat=quat,
        grasp_tip=grasp_tip,
        pregrasp=np.concatenate([grasp_point + [0.0, 0.0, card.grasp.pregrasp_height], quat]),
        grasp=np.concatenate([grasp_point, quat]),
        lift_start=np.concatenate([grasp_point + [0.0, 0.0, card.grasp.lift_clearance], quat]),
        lift=np.concatenate([reachable_lift_point(card, grasp_point, target.arm, lift_height, reach), quat]),
        lift_reach=reach,
        tilt_deg=tilt,
    )


def release(ctx: PrimitiveContext, arm: str, current: np.ndarray, retreat_z: float, quat: np.ndarray) -> PrimitiveRun:
    """Open in place, then back straight up to `retreat_z`."""
    retreat = np.array([current[0], current[1], retreat_z])
    yield holds(arm, current, ctx.card.gripper.open, 2) + moves(arm, current, retreat, quat, 3, ctx.card.gripper.open)
    return PrimitiveResult(True)


Refiner = Callable[[Observation, GraspTarget], GraspTarget | None]
REFINE_MIN_SHIFT = 0.003  # re-aim only for corrections larger than this (m)
REFINE_MIN_TURN_DEG = 10.0  # ...or for squeeze axes turned more than this (deg)


def _turned(before: np.ndarray | None, after: np.ndarray | None) -> bool:
    """Whether a refined squeeze axis differs from the old one (fingers are symmetric: ±axis is the same grasp)."""
    if before is None or after is None:
        return before is not after
    return abs(float(np.asarray(before) @ np.asarray(after))) < np.cos(np.radians(REFINE_MIN_TURN_DEG))


class TopDownGrasp(Primitive):
    """Approach from above, (optionally re-aim from the pregrasp view), descend, close, verify and lift.

    Pre: `target.arm` is free and the target is inside the card's workspace.
    `refine`, if given, is called once at the pregrasp pose with the new
    observation (a close-up wrist view) and may return a corrected target.
    Post (success): the object is held at `data['lift_pose']`. On an empty
    gripper the fingers are opened and the arm retreats before returning
    failure `empty_gripper`. A descent that ends more than `reach.descend_miss`
    from the target horizontally backs off open and returns `unreached`.
    """

    name: ClassVar[str] = "top_down_grasp"
    trace_fields: ClassVar[dict[str, str]] = {
        "refine.shift_m": "distance the close-up wrist re-aim moved the target (m)",
        "refine.trusted": "whether the re-aim was within perception.max_refine_shift and used",
        "descend.stall_m": "how far ABOVE the planned grasp height the flange stopped because the fingers touched "
        "something (m); ~0 when the descent completes. A positive stall on most attempts means the fingertips reach "
        "lower than the card predicts for a given flange height (e.g. gripper.fingertip_offset too short) or the "
        "surface is higher than estimated; large isolated stalls usually mean the fingers landed on the object.",
        "descend.error_m": "3-D distance between the planned and reached grasp flange position (m); includes the stall",
        "descend.outcome": "unreached = the descent ended more than reach.descend_miss from the target horizontally "
        "(out of reach or blocked); the grasp backed off without closing",
        "close.outcome": "holding = gripper reading stayed above gripper.miss_threshold after closing; empty_gripper = it did not",
        "close.gripper": "normalized gripper reading after closing (1 open, 0 fully closed on nothing)",
        "lift.outcome": "lifted = reached the lift pose holding; ik_shortfall_retry = stopped short (IK) and retried "
        "closer to the mount; empty_gripper = object lost while lifting",
        "lift.shortfall_m": "how far below the planned lift height the flange ended (m)",
    }

    def __init__(self, target: GraspTarget, lift_height: float, refine: Refiner | None = None):
        self.target = target
        self.lift_height = lift_height
        self.refine = refine
        self.plan: GraspPlan | None = None

    def run(self, ctx: PrimitiveContext, obs: Observation) -> PrimitiveRun:
        card, arm = ctx.card, self.target.arm
        opened, closed = card.gripper.open, card.gripper.closed
        plan = self.plan = plan_top_down_grasp(card, self.target, obs.pose(arm), self.lift_height)

        obs = yield moves(arm, obs.pose(arm), plan.pregrasp, plan.quat, 4, opened) + holds(arm, plan.pregrasp, opened, 2)
        if self.refine is not None:
            refined = self.refine(obs, self.target)
            if refined is not None:
                shift = float(np.linalg.norm(np.asarray(refined.point) - np.asarray(self.target.point)))
                trusted = shift <= card.perception.max_refine_shift
                ctx.log("refine", shift_m=shift, trusted=trusted, target=refined.point, evidence=refined.evidence)
                if trusted and (shift > REFINE_MIN_SHIFT or _turned(self.target.squeeze_axis, refined.squeeze_axis)):
                    self.target = refined
                    plan = self.plan = plan_top_down_grasp(card, refined, obs.pose(arm), self.lift_height)
                    obs = yield moves(arm, obs.pose(arm), plan.pregrasp, plan.quat, 2, opened) + holds(arm, plan.pregrasp, opened, 2)
        # Pause open at the grasp height so the lagging joint controller settles before closing.
        obs = yield moves(arm, obs.pose(arm), plan.grasp, plan.quat, 3, opened) + holds(arm, plan.grasp, opened, 3)

        current = obs.pose(arm)
        stall = float(current[2] - plan.grasp[2])
        tip_below_flange = float(plan.grasp[2] - plan.grasp_tip[2])
        error = float(np.linalg.norm(current[:3] - plan.grasp[:3]))
        off = float(np.linalg.norm(current[:2] - plan.grasp[:2]))
        if card.reach.descend_miss is not None and off > card.reach.descend_miss:
            # Closing here would grab at nothing and read as a miss, inviting another try at the same spot.
            ctx.log("descend", error_m=error, stall_m=stall, outcome="unreached", off_m=off)
            retreat = np.array([current[0], current[1], plan.pregrasp[2]])
            yield moves(arm, current, retreat, plan.quat, 3, opened)
            return PrimitiveResult(False, "unreached", {"phase": "descend", "off_m": off,
                                                        "reach_m": horizontal_reach(card, arm, plan.grasp_tip)})
        ctx.log("descend", error_m=error, stall_m=stall, **({"tilt_deg": plan.tilt_deg} if plan.tilt_deg else {}))
        if stall > card.contact.stall:
            plan.grasp = plan.flange(np.array([plan.grasp[0], plan.grasp[1], current[2] + card.contact.backoff]))
        last = obs.gripper(arm)
        obs = yield holds(arm, plan.grasp, closed, 5)

        checks = 0
        while True:
            gripper = obs.gripper(arm)
            still_closing = last - gripper > card.gripper.settled_delta
            checks += 1
            last = gripper
            if not (still_closing and gripper > card.gripper.miss_threshold and checks < card.gripper.max_close_checks):
                break
            obs = yield holds(arm, plan.grasp, closed, 3)

        if gripper <= card.gripper.miss_threshold:
            return (yield from self._release(ctx, obs, "close"))
        ctx.log("close", outcome="holding", gripper=gripper)
        # How far the object reaches below the fingertips, if it stood on the table: a place uses it
        # to release just above the receiving surface instead of dropping the object.
        hang = None if self.target.table_z is None else float(obs.pose(arm)[2] - tip_below_flange - self.target.table_z)
        obs = yield (
            moves(arm, obs.pose(arm), plan.lift_start, plan.quat, 4, closed)
            + moves(arm, plan.lift_start, plan.lift, plan.quat, 8, closed)
            + holds(arm, plan.lift, closed, 6)
        )

        retries = 0
        while True:
            gripper = obs.gripper(arm)
            if gripper <= card.gripper.miss_threshold:
                return (yield from self._release(ctx, obs, "lift"))
            current = obs.pose(arm)
            shortfall = float(plan.lift[2] - current[2])
            if shortfall > card.reach.tolerance and retries < card.reach.max_retries and plan.lift_reach > card.reach.min_reach:
                # IK found no top-down solution for part of the lift; stay closer to the mount.
                retries += 1
                plan.lift_reach = max(card.reach.min_reach, plan.lift_reach - card.reach.retry_step)
                plan.lift = plan.flange(reachable_lift_point(card, plan.grasp[:3], arm, self.lift_height, plan.lift_reach))
                ctx.log("lift", outcome="ik_shortfall_retry", shortfall_m=shortfall, new_reach=plan.lift_reach)
                obs = yield moves(arm, current, plan.lift, plan.quat, 8, closed) + holds(arm, plan.lift, closed, 6)
                continue
            ctx.log("lift", outcome="lifted", shortfall_m=shortfall, gripper=gripper)
            return PrimitiveResult(
                True, data={"arm": arm, "lift_pose": plan.lift, "pregrasp_z": float(plan.pregrasp[2]), "hang_m": hang}
            )

    def _release(self, ctx: PrimitiveContext, obs: Observation, phase: str) -> PrimitiveRun:
        assert self.plan is not None
        gripper = obs.gripper(self.target.arm)
        ctx.log(phase, outcome="empty_gripper", gripper=gripper)
        yield from release(ctx, self.target.arm, obs.pose(self.target.arm), float(self.plan.pregrasp[2]), self.plan.quat)
        return PrimitiveResult(False, "empty_gripper", {"gripper": gripper, "phase": phase})  # close: missed; lift: dropped


class HoldLifted(Primitive):
    """Keep a grasped object at `pose`; release and fail with `dropped` if the gripper empties.

    Never succeeds on its own: the task ends the episode or interrupts it.
    """

    name: ClassVar[str] = "hold_lifted"
    trace_fields: ClassVar[dict[str, str]] = {"hold.outcome": "empty_gripper = object dropped while being held up"}

    def __init__(self, arm: str, pose: np.ndarray, retreat_z: float):
        self.arm = arm
        self.pose = np.asarray(pose)
        self.retreat_z = retreat_z

    def run(self, ctx: PrimitiveContext, obs: Observation) -> PrimitiveRun:
        closed = ctx.card.gripper.closed
        while True:
            gripper = obs.gripper(self.arm)
            if gripper <= ctx.card.gripper.miss_threshold:
                ctx.log("hold", outcome="empty_gripper", gripper=gripper)
                yield from release(ctx, self.arm, obs.pose(self.arm), self.retreat_z, self.pose[3:])
                return PrimitiveResult(False, "dropped", {"gripper": gripper})
            obs = yield holds(self.arm, self.pose, closed, 5)
