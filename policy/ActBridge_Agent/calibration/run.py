"""The scripted measurements of PROTOCOL.md, driven through the package's own motion layer.

    python calibration/run.py --port 19777 --logs calibration/logs --stage moves

Runs in the policy's Python environment and talks to calibration/scene.py. Every motion is an actbridge primitive
run by the agent's `Driver` (IK in `JointSpace`, joint actions), so what is measured is the motion layer the agent
uses. No language model, no perception: object poses come from the scene, which is what makes it a calibration.

Stages (one log file each, `<logs>/<stage>.jsonl`; a rerun continues after the trials already logged):
    moves     500 random free moves at every pair of hop length and turn limit
    closes    200 closes on nothing
    grasps    every grid object at 10 poses: centred grasps carried at each hop length, and two off-centre grasps
    descents  descents to 0-10 mm above the table
    home      joint-space homing from 200 random poses
Everything random comes from SEED and the trial's own indices, so every stage and every rerun draws the same trials.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import grid  # noqa: E402
from actbridge.agent.driver import Driver  # noqa: E402
from actbridge.device.card import DeviceCard  # noqa: E402
from actbridge.device.robodojo import RoboDojoObs  # noqa: E402
from actbridge.geometry import mat_to_quat, quat_angle, slerp  # noqa: E402
from actbridge.kinematics import ArmKinematics, wrist_rotation  # noqa: E402
from actbridge.primitives.base import ArmTarget, Primitive, PrimitiveResult  # noqa: E402
from actbridge.primitives.motion import JointHome, MoveTip, fingertip  # noqa: E402

SEED = 20261209
ARMS = ("left", "right")
HOPS = (0.01, 0.02, 0.03, 0.04, 0.05)  # m
TURNS = (5.0, 10.0, 15.0, 20.0)  # degrees
MOVES = 500
EXTRA_STEPS = 10  # steps held at the goal after a move, and at home after a homing
CLOSE_STEPS = 15  # steps a close is held while its reading is recorded
EMPTY_CLOSES = 200
POSES = 10  # per grid object
APPROACH = 0.10  # m above the object's top before the descent
LIFT = 0.10  # m
CARRY = 0.20  # m
HELD_RISE = 0.05  # an object is held when it rose this much with the hand ...
HELD_NEAR = 0.05  # ... and its centre is this close to the fingertips horizontally (m)
TOP_PINCH = 0.003  # the "top" grasp closes this far below the object's top (m)
CLEARANCES = tuple(round(0.001 * i, 3) for i in range(11))
DESCENT_SPOTS = 10  # per arm
HOMINGS = 200
# Where trials are drawn, in front of each arm's mount: x from the workcell's centre line outward, y along the table.
X_RANGE, Y_RANGE = (0.05, 0.45), (-0.30, 0.15)
MOVE_HEIGHT = (0.05, 0.30)  # free moves: fingertips this far above the table
MOVE_PITCH, YAW = (30.0, 90.0), (-45.0, 45.0)


class Stay(Primitive):
    """Command one arm to `pose` with `gripper` for `steps` steps."""

    name: ClassVar[str] = "stay"

    def __init__(self, arm: str, pose: np.ndarray, gripper: float, steps: int):
        self.arm, self.pose, self.gripper, self.steps = arm, np.asarray(pose, dtype=np.float64), gripper, steps

    def run(self, ctx, obs):
        yield [{self.arm: ArmTarget(self.pose, self.gripper)}] * self.steps
        return PrimitiveResult(True)


class StayJoints(Primitive):
    """Command every arm's joints (`targets`: arm -> (joints, gripper)) for one step."""

    name: ClassVar[str] = "stay_joints"

    def __init__(self, targets: dict[str, tuple[np.ndarray, float]]):
        self.targets = targets

    def run(self, ctx, obs):
        yield [{arm: ArmTarget(obs.pose(arm), gripper, np.asarray(joints, dtype=np.float64))
                for arm, (joints, gripper) in self.targets.items()}]
        return PrimitiveResult(True)


class Scene:
    """The scene's client. To the `Driver` it is the bridge: `observe()` and `run(actions)`."""

    def __init__(self, port: int):
        self.stream = socket.create_connection(("127.0.0.1", port)).makefile("rw")
        self.trail: list[tuple[dict, dict]] = []  # (action, state after it), every step since the last clear
        self.last: dict[str, Any] = {}

    def call(self, **message: Any) -> dict:
        self.stream.write(json.dumps(message) + "\n")
        self.stream.flush()
        reply = json.loads(self.stream.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def observe(self) -> dict:
        return self.last

    def run(self, actions: list[dict]) -> dict:
        states = self.call(op="run", actions=actions)["states"]
        self.trail += list(zip(actions, states))
        self.last = states[-1]
        return self.last

    def reset(self, name: str | None = None, pose: list[float] | None = None) -> None:
        self.last = self.call(op="reset", object=name, pose=pose)

    def reset_robot(self) -> None:
        self.last = self.call(op="reset_robot")


class Rig:
    def __init__(self, scene: Scene, card: DeviceCard):
        self.scene, self.card = scene, card
        self.driver = Driver(card, scene)  # type: ignore[arg-type]
        self.kinematics = {arm: ArmKinematics(card.kinematics, spec.base) for arm, spec in card.arms.items()}
        scene.reset()
        scene.reset_robot()
        obs = self.obs()
        self.start = {arm: np.asarray(obs.joints(arm), dtype=np.float64) for arm in ARMS}
        self.home_rotation = {arm: self.kinematics[arm].fk(self.start[arm])[:3, :3] for arm in ARMS}

    def obs(self) -> RoboDojoObs:
        return RoboDojoObs(self.scene.last)

    def tip(self, arm: str, state: dict | None = None) -> np.ndarray:
        pose = RoboDojoObs(state or self.scene.last).pose(arm)
        return fingertip(pose, self.card.gripper.fingertip_offset)

    def commanded_tip(self, arm: str, action: dict) -> np.ndarray:
        flange = self.kinematics[arm].fk(np.asarray(action[f"{arm}_arm_joint_state"], dtype=np.float64))
        return flange[:3, 3] + flange[:3, 0] * self.card.gripper.fingertip_offset

    def quat(self, arm: str, pitch: float, yaw: float) -> np.ndarray:
        return mat_to_quat(wrist_rotation(self.home_rotation[arm], pitch, yaw, 0.0))

    def with_card(self, **sections: dict[str, Any]) -> DeviceCard:
        """The card with some sections' fields replaced (the setting under test)."""
        return self.card.model_copy(update={name: getattr(self.card, name).model_copy(update=fields)
                                            for name, fields in sections.items()})

    def path(self, arm: str, joints: np.ndarray, tip: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, float]:
        """IK along a move's hops from `joints`, as the driver commands it: the joints it ends on and its miss."""
        start = np.eye(4) @ self.kinematics[arm].fk(joints)
        start_pose = np.concatenate([start[:3, 3], mat_to_quat(start[:3, :3])])
        flange, _ = MoveTip(arm, tip, quat).target(self.card)
        spec = self.card.manipulation
        count = max(1, math.ceil(float(np.linalg.norm(flange - start_pose[:3])) / spec.hop_length - 1e-9),
                    math.ceil(math.degrees(quat_angle(start_pose[3:], quat)) / spec.max_turn_deg - 1e-9))
        miss = 0.0
        for i in range(1, count + 1):
            t = i / count
            pose = np.concatenate([start_pose[:3] + (flange - start_pose[:3]) * t, slerp(start_pose[3:], quat, t)])
            joints, miss = self.kinematics[arm].ik(pose, joints)
            if miss > self.card.kinematics.ik_unreachable:
                return joints, miss
        return joints, miss

    def move(self, arm: str, tip: np.ndarray, quat: np.ndarray, gripper: float, card: DeviceCard | None = None):
        """A `MoveTip` with the gripper commanded from the first step and one step after the last hop, as the
        agent's `move_to` runs it without a gripper change. Returns the result and the steps it took."""
        before = len(self.scene.trail)
        driven = self.driver.run(MoveTip(arm, tip, quat, gripper=gripper, settle=False), card)
        return driven.result, self.scene.trail[before:]

    def stay(self, arm: str, tip: np.ndarray, quat: np.ndarray, gripper: float, steps: int) -> list[tuple[dict, dict]]:
        flange, _ = MoveTip(arm, tip, quat).target(self.card)
        before = len(self.scene.trail)
        self.driver.run(Stay(arm, np.concatenate([flange, quat]), gripper, steps))
        return self.scene.trail[before:]

    def home(self) -> None:
        """Both arms to their start joints, grippers open; the scene resets them if that fails."""
        result = self.driver.run(JointHome("left", self.start["left"], 1.0, also={"right": (self.start["right"], 1.0)})).result
        if not result.success:
            self.scene.reset_robot()
        self.driver.commands.clear()
        self.scene.trail.clear()


class Log:
    """One stage's records. The trials already done are those in any log of the directory, so a stage split over
    several scenes, or split differently on a rerun, repeats nothing."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done = {json.loads(line)["id"] for other in path.parent.glob("*.jsonl")
                     for line in other.read_text().splitlines() if line.strip()}

    def write(self, **record: Any) -> None:
        with self.path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        self.done.add(record["id"])


def rng(*key: int) -> np.random.Generator:
    return np.random.default_rng([SEED, *key])


def spot(rig: Rig, arm: str, random: np.random.Generator) -> np.ndarray:
    """A point on the table in front of `arm`."""
    side = -1.0 if arm == "left" else 1.0
    return np.array([side * random.uniform(*X_RANGE), random.uniform(*Y_RANGE), rig.card.table.z])


def free_goals(rig: Rig, arm: str, count: int, key: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """`count` (fingertips, wrist) goals in the air, each reachable by IK from the one before (the first from home)."""
    random, joints, goals = rng(key, ARMS.index(arm)), rig.start[arm], []
    while len(goals) < count:
        tip = spot(rig, arm, random) + [0.0, 0.0, random.uniform(*MOVE_HEIGHT)]
        quat = rig.quat(arm, random.uniform(*MOVE_PITCH), random.uniform(*YAW))
        ended, miss = rig.path(arm, joints, tip, quat)
        if miss <= rig.card.kinematics.ik_unreachable:
            goals.append((tip, quat))
            joints = ended
    return goals


# Stages --------------------------------------------------------------------------------------------------------


def run_moves(rig: Rig, log: Log, limit: int | None, part: tuple[int, int] = (0, 1)) -> None:
    per_arm = (limit or MOVES) // 2
    goals = {arm: free_goals(rig, arm, per_arm, 1) for arm in ARMS}
    default_hop, default_turn = rig.card.manipulation.hop_length, rig.card.manipulation.max_turn_deg

    def sweep(hop: float, turn: float) -> None:
        card = rig.with_card(manipulation={"hop_length": hop, "max_turn_deg": turn})
        for arm in ARMS:
            ids = [f"moves/h{hop:g}/t{turn:g}/{arm}/{i}" for i in range(per_arm)]
            if all(i in log.done for i in ids):
                continue
            rig.home()  # the whole chain again: every move starts where the one before it ended
            for trial, (tip, quat) in zip(ids, goals[arm]):
                result, steps = rig.move(arm, tip, quat, 1.0, card)
                goal = np.asarray(result.data["goal"])
                tracking = [float(np.linalg.norm(rig.tip(arm, state) - rig.commanded_tip(arm, action)))
                            for action, state in steps[:-1]]
                after = [float(result.data["error_m"])]
                for _, state in rig.stay(arm, tip, quat, 1.0, EXTRA_STEPS):
                    after.append(float(np.linalg.norm(rig.tip(arm, state) - goal)))
                if trial not in log.done:
                    log.write(id=trial, kind="move", arm=arm, hop=hop, turn=turn, tracking=tracking, after=after,
                              goal=goal.tolist())
                rig.scene.trail.clear()

    # Every pair of settings, so the rules can be read from the log whichever pair they pick. The card's own
    # hop length and turn limit come first; `part` (i, n) takes every n-th pair, for scenes running side by side.
    pairs = sorted(((hop, turn) for hop in HOPS for turn in TURNS),
                   key=lambda pair: (pair[0] != default_hop and pair[1] != default_turn, pair))
    for index, (hop, turn) in enumerate(pairs):
        if index % part[1] == part[0]:
            sweep(hop, turn)


def run_closes(rig: Rig, log: Log, limit: int | None) -> None:
    per_arm = (limit or EMPTY_CLOSES) // 2
    for arm in ARMS:
        rig.home()
        for index, (tip, quat) in enumerate(free_goals(rig, arm, per_arm, 2)):
            trial = f"closes/{arm}/{index}"
            rig.move(arm, tip, quat, 1.0)
            readings = [RoboDojoObs(state).gripper(arm) for _, state in rig.stay(arm, tip, quat, 0.0, CLOSE_STEPS)]
            fingers = rig.scene.last["fingers"][arm]
            rig.stay(arm, tip, quat, 1.0, CLOSE_STEPS)
            if trial not in log.done:
                log.write(id=trial, kind="close", arm=arm, object=None, readings=readings, fingers=fingers)
            rig.scene.trail.clear()


def grasp_plan(rig: Rig, spec: dict, pose: int, index: int) -> dict:
    """Arm, spot, yaw and carry direction of one object pose, drawn until the card's IK reaches every stage of the
    grasp (from home: above the object, at it, lifted, carried)."""
    random = rng(3, index, pose)
    while True:
        arm = ARMS[int(random.integers(2))]
        base = spot(rig, arm, random)
        yaw = float(random.uniform(*YAW))
        heading = float(random.uniform(0.0, 2 * math.pi))
        quat = rig.quat(arm, 90.0, yaw)
        top = base + [0.0, 0.0, spec["height"]]
        carried = top + [CARRY * math.cos(heading), CARRY * math.sin(heading), LIFT]
        joints, reachable = rig.start[arm], True
        for tip in (top + [0, 0, APPROACH], base, top + [0, 0, LIFT], carried):
            joints, miss = rig.path(arm, joints, np.asarray(tip), quat)
            if miss > rig.card.kinematics.ik_unreachable:
                reachable = False
                break
        if reachable:
            return {"arm": arm, "base": base.tolist(), "yaw": yaw, "heading": heading}


def run_grasps(rig: Rig, log: Log, limit: int | None, images: Path, part: tuple[int, int] = (0, 1)) -> None:
    default_hop = rig.card.manipulation.hop_length
    variants = [("centre", hop) for hop in HOPS] + [("edge", default_hop), ("top", default_hop)]
    count = 0
    for index, spec in enumerate(grid.objects()):
        if index % part[1] != part[0]:  # `part` (i, n): every n-th object
            continue
        for pose in range(POSES):
            plan = grasp_plan(rig, spec, pose, index)
            arm, base, yaw = plan["arm"], np.asarray(plan["base"]), plan["yaw"]
            quat = rig.quat(arm, 90.0, yaw)
            rotation = wrist_rotation(rig.home_rotation[arm], 90.0, yaw, 0.0)
            for variant, hop in variants:
                trial = f"grasps/{spec['name']}/{pose}/{variant}/h{hop:g}"
                if trial in log.done:
                    continue
                if limit is not None and count >= limit:
                    return
                count += 1
                # The grasp point: mid-height on the object's axis; "edge" half a width along the finger pads'
                # width (the flange's z axis), "top" just below the object's top.
                grasp = base + [0.0, 0.0, spec["height"] / 2]
                if variant == "edge":
                    grasp = grasp + rotation[:, 2] * spec["width"] / 2
                if variant == "top":
                    grasp = base + [0.0, 0.0, max(spec["height"] - TOP_PINCH, 0.0)]
                rig.home()
                half_yaw = math.radians(yaw) / 2  # the object turned with the wrist, so the fingers close across its faces
                rig.scene.reset(spec["name"], [*base[:2], base[2] + spec["height"] / 2 + 0.002,
                                               math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)])
                rest = np.asarray(rig.scene.last["object"][:3])
                rig.move(arm, base + [0.0, 0.0, spec["height"] + APPROACH], quat, 1.0)
                rig.move(arm, grasp, quat, 1.0)
                readings = [RoboDojoObs(state).gripper(arm) for _, state in rig.stay(arm, grasp, quat, 0.0, CLOSE_STEPS)]
                common = {"arm": arm, "object": spec, "pose": pose, "variant": variant, "plan": plan}
                if variant == "centre" and hop == default_hop:
                    log_close = {"readings": readings, "fingers": rig.scene.last["fingers"][arm]}
                else:
                    log_close = None
                card = rig.with_card(manipulation={"hop_length": hop})
                rig.move(arm, grasp + [0.0, 0.0, LIFT], quat, 0.0, card)

                def held() -> bool:
                    body, tip = np.asarray(rig.scene.last["object"][:3]), rig.tip(arm)
                    return bool(body[2] - rest[2] > HELD_RISE and np.linalg.norm(body[:2] - tip[:2]) < HELD_NEAR)

                lifted, reading = held(), rig.obs().gripper(arm)
                image = None
                if hop == default_hop:
                    image = str(images / f"{trial.replace('/', '_')}.jpg")
                    rig.scene.call(op="image", camera=f"cam_{arm}_wrist", path=image)
                kept = None
                if variant == "centre":
                    heading = plan["heading"]
                    end = grasp + [CARRY * math.cos(heading), CARRY * math.sin(heading), LIFT]
                    rig.move(arm, end, quat, 0.0, card)
                    kept = held()
                    rig.stay(arm, end, quat, 1.0, CLOSE_STEPS)
                else:
                    rig.stay(arm, grasp + [0.0, 0.0, LIFT], quat, 1.0, CLOSE_STEPS)
                # One line per trial; analyze.py reads the close, lift and carry records out of it.
                log.write(id=trial, kind="grasp", hop=hop, close=log_close, reading=reading, held=lifted, kept=kept,
                          image=image and Path(image).name, rest=rest.tolist(), **common)
                rig.scene.trail.clear()


def run_descents(rig: Rig, log: Log, limit: int | None) -> None:
    for arm in ARMS:
        random, quat, spots = rng(4, ARMS.index(arm)), rig.quat(arm, 90.0, 0.0), []
        while len(spots) < (limit or DESCENT_SPOTS):
            base = spot(rig, arm, random)
            joints, high = rig.path(arm, rig.start[arm], base + [0.0, 0.0, 0.05], quat)
            if high <= rig.card.kinematics.ik_unreachable and rig.path(arm, joints, base, quat)[1] <= rig.card.kinematics.ik_unreachable:
                spots.append(base)
        for index, base in enumerate(spots):
            for clearance in CLEARANCES:
                trial = f"descents/{arm}/{index}/c{clearance:g}"
                if trial in log.done:
                    continue
                rig.home()
                rig.move(arm, base + [0.0, 0.0, 0.05], quat, 1.0)
                card = rig.with_card(contact={"table_clearance": clearance})
                result, _ = rig.move(arm, base + [0.0, 0.0, clearance], quat, 1.0, card)
                log.write(id=trial, kind="descent", arm=arm, clearance=clearance, error=float(result.data["error_m"]),
                          spot=base.tolist())
                rig.scene.trail.clear()


def run_home(rig: Rig, log: Log, limit: int | None) -> None:
    per_arm = (limit or HOMINGS) // 2
    card = rig.with_card(recovery={"settle": 0})
    for arm in ARMS:
        other = "right" if arm == "left" else "left"
        rig.home()
        for index, (tip, quat) in enumerate(free_goals(rig, arm, per_arm, 5)):
            trial = f"home/{arm}/{index}"
            rig.move(arm, tip, quat, 1.0)
            result = rig.driver.run(JointHome(arm, rig.start[arm], 1.0), card).result

            def error() -> float:
                return float(np.abs(np.asarray(rig.obs().joints(arm)) - rig.start[arm]).max())

            errors = [error()]
            for _ in range(EXTRA_STEPS):
                rig.driver.run(StayJoints({arm: (rig.start[arm], 1.0), other: (np.asarray(rig.obs().joints(other)), 1.0)}))
                errors.append(error())
            if trial not in log.done:
                log.write(id=trial, kind="home", arm=arm, errors=errors, travel=result.data.get("travel_rad"),
                          failure=result.failure_code)
            rig.scene.trail.clear()


STAGES = {"moves": run_moves, "closes": run_closes, "grasps": run_grasps, "descents": run_descents, "home": run_home}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=19777)
    parser.add_argument("--logs", type=Path, default=Path(__file__).resolve().parent / "logs")
    parser.add_argument("--images", type=Path, help="where the lifts' wrist images go (default <logs>/images)")
    parser.add_argument("--stage", choices=sorted(STAGES), action="append", required=True)
    parser.add_argument("--part", default="0/1", help="moves and grasps: i/n runs every n-th pair of settings or object, into <stage>_i.jsonl")
    parser.add_argument("--limit", type=int, help="fewer trials per stage, to check that the scripts run")
    args = parser.parse_args()
    scene = Scene(args.port)
    print(f"[run] scene: {scene.call(op='info')}", flush=True)
    rig = Rig(scene, DeviceCard.builtin("robodojo_dual_x5"))
    for stage in args.stage:
        part = tuple(int(v) for v in args.part.split("/"))
        log = Log(args.logs / (f"{stage}_{part[0]}.jsonl" if stage in ("moves", "grasps") and part[1] > 1 else f"{stage}.jsonl"))
        print(f"[run] {stage}: {len(log.done)} trials logged already", flush=True)
        if stage == "grasps":
            run_grasps(rig, log, args.limit, args.images or args.logs / "images", part)  # type: ignore[arg-type]
        elif stage == "moves":
            run_moves(rig, log, args.limit, part)  # type: ignore[arg-type]
        else:
            STAGES[stage](rig, log, args.limit)
        print(f"[run] {stage}: {len(log.done)} trials logged", flush=True)
    scene.call(op="close")
