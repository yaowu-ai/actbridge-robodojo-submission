"""Turn the calibration scene's records into device-card values, by the rules of PROTOCOL.md and nothing else.

    python calibration/analyze.py calibration/logs > calibration/results.yaml

Input: every `*.jsonl` under the given directory, one record per trial (written by calibration/run.py):
    {"kind": "close", "object": null, "readings": [r after step 1, r after step 2, ...]}          a close on nothing
    {"kind": "move", "hop": m, "turn": deg, "tracking": [m per hop], "after": [m after 0, 1, 2, ... extra steps]}
    {"kind": "descent", "clearance": m, "error": m}
    {"kind": "home", "errors": [largest joint error (rad) after 0, 1, 2, ... extra steps]}
    {"kind": "grasp", "variant": "centre" | "edge" | "top", "hop": m, "object": {...}, "close": {"readings": [...]} | null,
     "reading": r after the lift, "held": bool after the lift, "kept": bool after the carry | null}
A grasp record is read three ways: its close (centred grasps at the card's hop length) with the closes, its lift
(every grasp lifted at the card's hop length) for the hold check, its carry (centred grasps) for the hop while holding.
Each function below is one row of PROTOCOL.md; the constants in capitals are that row's numbers.

The output has two parts. `as_written` applies the rules exactly as they stood before the run. `amended` applies them
with the three changes of PROTOCOL.md's "Deviations after the run" (`amended=True` below marks each one); the device
card takes its values from `amended`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

SETTLED_CHANGE = 0.005  # a gripper reading has settled when it changes less than this in a step
TOLERANCE_ROUND = 0.005  # reach.tolerance is rounded up to this
TRACKING_LIMIT = 0.01  # largest 99th-percentile tracking error a hop or turn setting may have (m)
CLEARANCE_ROUND = 0.001
SETTLE_SHARE = 0.05  # moves allowed to end beyond the tolerance without extra steps
HOLD_WRONG_SHARE = 0.10  # lifts the reading may call wrongly before another hold check is considered
JOINT_TOLERANCE = 0.1  # recovery.tolerance (rad), the card's value
STOPPED_SHORT = 0.01  # amended rules: a move still this far from its goal after the extra steps never arrived (m)


def load(directory: Path) -> dict[str, list[dict]]:
    records: dict[str, list[dict]] = {}
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                records.setdefault(record["kind"], []).append(record)
    return records


def round_up(value: float, unit: float) -> float:
    return round(math.ceil(value / unit - 1e-9) * unit, 6)


def settle_step(readings: list[float]) -> int:
    """The first step (from 1) after which the reading changes by less than SETTLED_CHANGE per step."""
    for step in range(1, len(readings)):
        if abs(readings[step] - readings[step - 1]) < SETTLED_CHANGE:
            return step
    return len(readings)


def gripper(closes: list[dict], amended: bool = False) -> dict:
    """Amended: only the closes whose lift then held the object count as readings on an object."""
    empty = [c["readings"][-1] for c in closes if c["object"] is None]
    held = [c["readings"][-1] for c in closes if c["object"] is not None and (c.get("held", True) or not amended)]
    out = {"closes_empty": len(empty), "closes_on_object": len(held), "largest_empty_reading": max(empty),
           "smallest_object_reading": min(held)}
    if min(held) <= max(empty):
        out["miss_threshold"] = None  # the readings overlap: no threshold separates them
    else:
        out["miss_threshold"] = round((max(empty) + min(held)) / 2, 4)
    out["max_close_checks"] = int(math.ceil(np.percentile([settle_step(c["readings"]) for c in closes], 99)))
    return out


def settings(records: list[dict], hop_default: float, turn_default: float, amended: bool = False) -> dict:
    """Hop lengths are compared at the card's turn limit and turn limits at the card's hop length. Amended: turn
    limits are compared at the hop length just chosen."""
    def p99(group: list[dict]) -> float:
        return float(np.percentile(np.concatenate([m["tracking"] for m in group if m["tracking"]] or [[0.0]]), 99))

    hops = sorted({m["hop"] for m in records if m["turn"] == turn_default})
    by_hop = {h: p99([m for m in records if m["turn"] == turn_default and m["hop"] == h]) for h in hops}
    ok_hops = [h for h in hops if by_hop[h] < TRACKING_LIMIT]
    turns_at = max(ok_hops) if amended and ok_hops else hop_default
    turns = sorted({m["turn"] for m in records if m["hop"] == turns_at})
    by_turn = {t: p99([m for m in records if m["hop"] == turns_at and m["turn"] == t]) for t in turns}
    ok_turns = [t for t in turns if by_turn[t] < TRACKING_LIMIT]
    return {"tracking_p99_by_hop": {float(h): round(v, 5) for h, v in by_hop.items()},
            "tracking_p99_by_turn": {float(t): round(v, 5) for t, v in by_turn.items()},
            "hop_length": max(ok_hops) if ok_hops else None, "max_turn_deg": max(ok_turns) if ok_turns else None}


def moves(records: list[dict], hop_default: float, turn_default: float, amended: bool = False) -> dict:
    """Amended: moves that stopped short of their goal are left out of the tolerance and the settling question."""
    out = settings(records, hop_default, turn_default, amended)
    # The tolerance and the settling question are read from the moves made at the pair of settings chosen above.
    chosen = [m for m in records if m["hop"] == out["hop_length"] and m["turn"] == out["max_turn_deg"]]
    out["moves_at_chosen_settings"] = len(chosen)
    if amended:
        chosen = [m for m in chosen if m["after"][-1] <= STOPPED_SHORT]
        out["moves_that_arrived"] = len(chosen)
    if not chosen:
        return out
    first = np.array([m["after"][0] for m in chosen])
    out["tolerance"] = round_up(float(np.percentile(first, 99)), TOLERANCE_ROUND)
    steps = min(len(m["after"]) for m in chosen)
    beyond = [float(np.mean(np.array([m["after"][k] for m in chosen]) > out["tolerance"])) for k in range(steps)]
    out["share_beyond_tolerance_by_extra_steps"] = [round(b, 4) for b in beyond]
    # The tolerance is a 99th percentile of the same errors, so about 1% of moves end beyond it without extra
    # steps; the rule is applied as written all the same.
    out["move_settle_max"] = 0 if beyond[0] <= SETTLE_SHARE else next((k for k, b in enumerate(beyond) if b <= SETTLE_SHARE), None)
    return out


def clearance(descents: list[dict], tolerance: float) -> dict:
    heights = sorted({d["clearance"] for d in descents})
    reached = {h: all(d["error"] <= tolerance for d in descents if d["clearance"] == h) for h in heights}
    lowest = None
    for h in reversed(heights):  # from the top down: the lowest height from which every height above also works
        if not reached[h]:
            break
        lowest = h
    return {"reached_by_clearance": {float(h): bool(v) for h, v in reached.items()},
            "table_clearance": None if lowest is None else round_up(lowest, CLEARANCE_ROUND)}


def homing(records: list[dict]) -> dict:
    steps = min(len(r["errors"]) for r in records)
    worst = [max(r["errors"][k] for r in records) for k in range(steps)]
    return {"trials": len(records), "settle": next((k for k, e in enumerate(worst) if e <= JOINT_TOLERANCE), None)}


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, d = successes / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def carry(records: list[dict]) -> dict:
    """Every hop length carries the same object poses, so the shares are compared over all of them."""
    hops = sorted({r["hop"] for r in records})
    kept = {h: (sum(bool(r["kept"]) for r in records if r["hop"] == h), sum(1 for r in records if r["hop"] == h)) for h in hops}
    intervals = {h: wilson(*kept[h]) for h in hops}
    best = max(hops, key=lambda h: kept[h][0] / max(kept[h][1], 1))
    # Hop lengths differ "by more than the 95% interval" when some hop's interval lies wholly below the best one's.
    differs = any(intervals[h][1] < intervals[best][0] for h in hops)
    within = [h for h in hops if intervals[h][1] >= intervals[best][0]]
    return {"kept_by_hop": {float(h): f"{k} of {n}" for h, (k, n) in kept.items()}, "hops_differ": differs,
            "hold_hop_length": max(within) if differs else None}


def hold(records: list[dict], miss_threshold: float | None) -> dict:
    if miss_threshold is None:
        return {"lifts": len(records), "reading_wrong_share": None, "another_hold_check": None}
    wrong = [(r["reading"] > miss_threshold) != r["held"] for r in records]
    share = float(np.mean(wrong))
    return {"lifts": len(records), "reading_wrong_share": round(share, 4), "another_hold_check": share > HOLD_WRONG_SHARE}


def analyze(records: dict[str, list[dict]], hop_default: float = 0.03, turn_default: float = 10.0,
            amended: bool = False) -> dict:
    """`hop_default` and `turn_default` are the card's values when the scene ran."""
    grasps = records.get("grasp", [])
    closes = records.get("close", []) + [{"object": g["object"], "held": bool(g["held"]), **g["close"]}
                                         for g in grasps if g.get("close")]
    carries = [g for g in grasps if g["variant"] == "centre" and g.get("kept") is not None]
    lifts = [g for g in grasps if g["hop"] == hop_default]
    out: dict = {}
    if any(c["object"] is None for c in closes) and any(c["object"] is not None for c in closes):
        out["gripper"] = gripper(closes, amended)
    if "move" in records:
        out["moves"] = moves(records["move"], hop_default, turn_default, amended)
    tolerance = out.get("moves", {}).get("tolerance")
    if "descent" in records and tolerance is not None:
        out["contact"] = clearance(records["descent"], tolerance)
    if "home" in records:
        out["recovery"] = homing(records["home"])
    if carries:
        out["carry"] = carry(carries)
    if lifts:
        out["hold"] = hold(lifts, out.get("gripper", {}).get("miss_threshold"))
        out["hold"]["by_variant"] = {v: f"{sum(bool(g['held']) for g in lifts if g['variant'] == v)} held of "
                                        f"{sum(1 for g in lifts if g['variant'] == v)}" for v in ("centre", "edge", "top")}
    return out


if __name__ == "__main__":
    logs = load(Path(sys.argv[1]))
    print(yaml.safe_dump({"as_written": analyze(logs), "amended": analyze(logs, amended=True)}, sort_keys=False))
