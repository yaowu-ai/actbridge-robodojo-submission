"""calibration/analyze.py applies PROTOCOL.md's rules; checked here on made-up records."""

from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("analyze", Path(__file__).parents[1] / "calibration" / "analyze.py")
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def test_the_gripper_threshold_is_midway_and_the_hold_is_the_99th_percentile_of_settling():
    closes = [{"kind": "close", "object": None, "readings": [0.6, 0.2, 0.01, 0.008, 0.008]}] * 5
    closes += [{"kind": "close", "object": {"width": 0.02}, "readings": [0.6, 0.3, 0.21, 0.2, 0.2, 0.2]}] * 5
    found = analyze.gripper(closes)
    assert found["miss_threshold"] == 0.104 and found["max_close_checks"] == 4
    overlapping = closes + [{"kind": "close", "object": {"width": 0.001}, "readings": [0.5, 0.004, 0.004]}]
    assert analyze.gripper(overlapping)["miss_threshold"] is None  # no value is made up when the rule gives none


def test_the_largest_hop_and_turn_under_the_tracking_limit_and_the_tolerance_rounded_up():
    moves = []
    for hop, error in ((0.02, 0.004), (0.03, 0.008), (0.04, 0.02)):  # at the card's turn limit
        moves += [{"kind": "move", "hop": hop, "turn": 10.0, "tracking": [error] * 5, "after": [0.012, 0.002, 0.001]}] * 4
    for turn, error in ((5.0, 0.002), (15.0, 0.004), (20.0, 0.03)):  # at the card's hop length
        moves += [{"kind": "move", "hop": 0.03, "turn": turn, "tracking": [error] * 5, "after": [0.012, 0.002, 0.001]}] * 4
    found = analyze.moves(moves, 0.03, 10.0)
    assert found["hop_length"] == 0.03 and found["max_turn_deg"] == 15.0
    assert found["moves_at_chosen_settings"] == 4 and found["tolerance"] == 0.015 and found["move_settle_max"] == 0
    assert found["share_beyond_tolerance_by_extra_steps"] == [0.0, 0.0, 0.0]


def test_the_lowest_clearance_every_descent_reaches_and_the_smallest_settle():
    descents = [{"kind": "descent", "clearance": c, "error": e} for c, e in
                ((0.0, 0.02), (0.002, 0.012), (0.003, 0.004), (0.003, 0.006), (0.005, 0.002))]
    assert analyze.clearance(descents, 0.01)["table_clearance"] == 0.003
    homes = [{"kind": "home", "errors": [0.4, 0.15, 0.05, 0.01]}, {"kind": "home", "errors": [0.3, 0.2, 0.12, 0.02]}]
    assert analyze.homing(homes)["settle"] == 3


def test_shorter_carry_hops_return_only_when_the_kept_shares_differ_beyond_their_intervals():
    def trials(hop, kept, n):
        return [{"kind": "grasp", "hop": hop, "kept": i < kept} for i in range(n)]

    same = analyze.carry(trials(0.01, 95, 100) + trials(0.03, 93, 100))
    assert not same["hops_differ"] and same["hold_hop_length"] is None
    apart = analyze.carry(trials(0.01, 97, 100) + trials(0.02, 95, 100) + trials(0.03, 60, 100))
    assert apart["hops_differ"] and apart["hold_hop_length"] == 0.02


def test_another_hold_check_is_considered_only_when_the_reading_is_wrong_in_more_than_a_tenth_of_lifts():
    lifts = [{"kind": "lift", "reading": 0.2, "held": True}] * 95 + [{"kind": "lift", "reading": 0.2, "held": False}] * 5
    assert analyze.hold(lifts, 0.1)["another_hold_check"] is False
    lifts += [{"kind": "lift", "reading": 0.2, "held": False}] * 10
    assert analyze.hold(lifts, 0.1)["another_hold_check"] is True


def test_a_grasp_record_is_read_as_a_close_a_lift_and_a_carry():
    def grasp(variant, hop, held, kept=None, close=False):
        return {"kind": "grasp", "variant": variant, "hop": hop, "object": {"width": 0.04}, "reading": 0.3 if held else 0.0,
                "held": held, "kept": kept, "close": {"readings": [0.6, 0.31, 0.3, 0.3]} if close else None}

    records = {"close": [{"kind": "close", "object": None, "readings": [0.5, 0.01, 0.01]}] * 3,
               "grasp": [grasp("centre", 0.03, True, True, close=True), grasp("centre", 0.01, True, True),
                         grasp("edge", 0.03, False), grasp("top", 0.03, False)]}
    found = analyze.analyze(records)
    assert found["gripper"]["closes_on_object"] == 1 and found["gripper"]["miss_threshold"] == 0.155
    assert found["carry"]["kept_by_hop"] == {0.01: "1 of 1", 0.03: "1 of 1"}
    assert found["hold"]["lifts"] == 3 and found["hold"]["another_hold_check"] is False


# The runner against a kinematic stand-in for the scene: the arms go exactly where they are commanded, a gripper
# reads its command, and a gripped object follows the hand. It checks that every stage runs and logs, not physics.


def _fake_scene(port_holder, ready):
    import json
    import socket

    import numpy as np

    from actbridge.device.card import DeviceCard
    from actbridge.geometry import mat_to_quat
    from actbridge.kinematics import ArmKinematics

    card = DeviceCard.builtin("robodojo_dual_x5")
    arms = {arm: ArmKinematics(card.kinematics, spec.base) for arm, spec in card.arms.items()}
    joints = {arm: np.zeros(6) for arm in arms}
    grippers = {arm: 1.0 for arm in arms}
    world = {"object": None, "carried_by": None}

    def tip(arm):
        flange = arms[arm].fk(joints[arm])
        return flange[:3, 3] + flange[:3, 0] * card.gripper.fingertip_offset

    def state():
        robot = {}
        for arm in arms:
            flange = arms[arm].fk(joints[arm])
            robot[f"{arm}_arm_joint_state"] = joints[arm].tolist()
            robot[f"{arm}_ee_pose"] = [*flange[:3, 3], *mat_to_quat(flange[:3, :3])]
            held = world["carried_by"] == arm
            robot[f"{arm}_ee_joint_state"] = [max(grippers[arm], 0.3) if held else grippers[arm]]
        return {"state": robot, "fingers": {arm: [0.0, 0.0] for arm in arms}, "object": world["object"]}

    def play(action):
        for arm in arms:
            joints[arm] = np.asarray(action[f"{arm}_arm_joint_state"], dtype=float)
            grippers[arm] = float(action[f"{arm}_ee_joint_state"][0])
            if world["object"] is not None:
                near = np.linalg.norm(np.asarray(world["object"][:3]) - tip(arm)) < 0.06
                if grippers[arm] < 0.5 and near and world["carried_by"] is None:
                    world["carried_by"] = arm
                if grippers[arm] >= 0.5 and world["carried_by"] == arm:
                    world["carried_by"] = None
                if world["carried_by"] == arm:
                    world["object"][:3] = tip(arm).tolist()
        return state()

    listener = socket.create_server(("127.0.0.1", 0))
    port_holder.append(listener.getsockname()[1])
    ready.set()
    connection, _ = listener.accept()
    with connection, connection.makefile("rw") as stream:
        for line in stream:
            message = json.loads(line)
            op = message["op"]
            if op == "run":
                reply = {"states": [play(action) for action in message["actions"]]}
            elif op == "reset":
                world.update(object=message.get("pose") and list(message["pose"]), carried_by=None)
                reply = state()
            elif op == "reset_robot":
                for arm in arms:
                    joints[arm], grippers[arm] = np.zeros(6), 1.0
                reply = state()
            else:
                reply = {}
            stream.write(json.dumps(reply) + "\n")
            stream.flush()
            if op == "close":
                break


def test_the_runner_plays_every_stage_against_a_kinematic_scene(tmp_path):
    import subprocess
    import sys
    import threading

    port, ready = [], threading.Event()
    threading.Thread(target=_fake_scene, args=(port, ready), daemon=True).start()
    assert ready.wait(10)
    root = Path(__file__).parents[1]
    done = subprocess.run(
        [sys.executable, str(root / "calibration" / "run.py"), "--port", str(port[0]), "--logs", str(tmp_path), "--limit", "4",
         "--stage", "moves", "--stage", "closes", "--stage", "grasps", "--stage", "descents", "--stage", "home"],
        capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    found = analyze.analyze(analyze.load(tmp_path))
    # Commanded and reached coincide in the stand-in: the largest settings pass, nothing needs settling.
    assert found["moves"]["hop_length"] == 0.05 and found["moves"]["max_turn_deg"] == 20.0
    assert found["moves"]["moves_at_chosen_settings"] == 4 and found["moves"]["tolerance"] == 0.005
    assert found["gripper"]["closes_empty"] == 4 and found["gripper"]["closes_on_object"] >= 1
    assert found["contact"]["table_clearance"] == 0.0 and found["recovery"]["settle"] == 0
    assert set(found["carry"]["kept_by_hop"]) and found["hold"]["lifts"] >= 1


def test_the_amended_rules_compare_turns_at_the_chosen_hop_and_drop_moves_and_closes_that_never_happened():
    """PROTOCOL.md, "Deviations after the run": the rules as written stay available and are reported beside these."""
    def move(hop, turn, tracking, after):
        return {"kind": "move", "hop": hop, "turn": turn, "tracking": [tracking] * 5, "after": [after] * 11}

    moves = [move(0.01, turn, 0.002, 0.001) for turn in (10.0, 20.0) for _ in range(50)]
    moves += [move(0.03, turn, 0.05, 0.001) for turn in (10.0, 20.0) for _ in range(50)]
    moves += [move(0.01, 20.0, 0.0, 0.3)] * 5  # never started: the arm stood still, far from the goal
    written = analyze.moves(moves, 0.03, 10.0)
    assert written["hop_length"] == 0.01 and written["max_turn_deg"] is None and "tolerance" not in written
    amended = analyze.moves(moves, 0.03, 10.0, amended=True)
    assert amended["max_turn_deg"] == 20.0 and amended["moves_that_arrived"] == 50 and amended["tolerance"] == 0.005

    closes = [{"object": None, "readings": [0.5, 0.0, 0.0]}] * 10
    closes += [{"object": {}, "held": True, "readings": [0.5, 0.2, 0.2]}] * 10 + [{"object": {}, "held": False, "readings": [0.5, 0.0, 0.0]}]
    assert analyze.gripper(closes)["miss_threshold"] is None
    assert analyze.gripper(closes, amended=True)["miss_threshold"] == 0.1

