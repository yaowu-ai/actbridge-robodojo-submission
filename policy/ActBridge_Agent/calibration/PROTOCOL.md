# Calibration protocol (run on 2026-12-09)

Status: the RoboDojo committee was asked on 2026-12-09 whether measuring hand-set motion constants in a self-built scene, without any RoboDojo task, layout, object or score, with primitive shapes and scripted motions, counts as a layout rollout under section 3 of the Agent Track Rules. Its answer: in principle this conforms, subject to its review of the update. The rules below were written before that answer and before any data existed. The scene ran on 2026-12-09 (run `run1`, the scripts as of commit dadea84, 13,140 records in `calibration/logs/`). Three rules gave no usable value as written and were amended after we had seen the data; "Deviations after the run" states each one with both outcomes. Everything above that section is as it stood before the run.

## Purpose

v1.2 removed every constant and skill that had been developed from rollouts on RoboDojo's layouts (`docs/agent_submission.md`, 7.8). Some constants of the motion layer are still set by hand (7.3). This protocol measures those, and decides whether three removed device-level behaviours return, from data that contains no RoboDojo task, layout, object or score.

## Scene

- The workcell only: the two X5 arms, the table and the three cameras, built from RoboDojo's robot, camera and scene configuration (the files `calibration/derive_device.py` reads).
- Objects: Isaac Sim primitive shapes only (cuboids, cylinders, thin plates), in the sizes and friction values of the grid below, placed at random poses drawn from a fixed seed inside the arms' reach.
- Not loaded: any RoboDojo task, `Eval_Layout` file, task asset, reward manager or checker. The scene script imports nothing from `task/`.
- Motions are scripted (no language model), so no model choice can be read from the results.

Object grid, fixed before any run: widths 0.02 / 0.04 / 0.06 m, heights 0.01 / 0.04 / 0.10 m, cuboid and cylinder, friction 0.5 and 1.0; 10 random poses each.

## Measurements and decision rules

Each rule is fixed here, before the data exists. The value that comes out is the value used, also when it differs from v1.1's.

| Constant | Measurement | Rule |
| --- | --- | --- |
| `gripper.miss_threshold` | reading after closing on nothing (200 closes) and on each grid object | midway between the largest empty reading and the smallest reading on an object |
| `gripper.max_close_checks` | steps until the reading changes by less than 0.005 per step, same closes | the 99th percentile, rounded up |
| `reach.tolerance` | fingertip error one step after a free move's last hop, 500 random reachable moves, nothing in contact | the 99th percentile, rounded up to 5 mm |
| `manipulation.hop_length`, `max_turn_deg` | the same moves at hops of 0.01–0.05 m and turns of 5–20 degrees | the largest setting whose 99th-percentile tracking error during the move stays under 0.01 m |
| `contact.table_clearance` | lowest commanded fingertip height at which a descent ends within `reach.tolerance`, empty table | that height, rounded up to 1 mm |
| `recovery.*` | joint-space homing from 200 random poses | the smallest settle count after which all joints are within `recovery.tolerance` in every trial |

Behaviours removed in v1.2 that may return only if the scene shows the need, by the rule stated:

| Behaviour | Measurement | Returns if |
| --- | --- | --- |
| Holding a move at its goal for extra steps | fingertip error after the last hop, with 0–10 extra steps | the error without extra steps exceeds `reach.tolerance` in more than 5% of moves; the step count is then the smallest that brings it under 5% |
| Shorter hops while holding | grid objects gripped at mid-height and carried 0.20 m at each hop length | the share of objects still held differs between hop lengths by more than its 95% interval; the hop is then the longest within that interval of the best |
| A hold check beyond the gripper reading | lifts of gripped and of missed-but-pinched grid objects, with wrist images | the reading alone is wrong in more than 10% of lifts; thresholds are then fitted on half the poses and reported on the other half |

Reachability helpers (`reach_options` and similar) need no simulator: they are queries on the URDF's kinematics. Whether one returns is decided from an offline study of the URDF (`calibration/reach_study.py`, to be written), not from this scene.

## Details fixed on 2026-12-09, before the first run

The tables above leave these open. They were written down with the scripts, before the scene had run once, and none was chosen from a result.

- Scripts: `scene.py` builds the workcell from RoboDojo's managers and plays joint actions as the evaluation client does; `run.py` drives the measurements through this package's own `Driver` and primitives; `analyze.py` applies the rules. `grid.py` is the object grid. Every random draw comes from one seed (20261209).
- Objects: a cuboid is width x width x height, a cylinder has the width as its diameter and stands on its end; density 500 kg/m3; static and dynamic friction equal. The 36 objects exist in the scene from the start; those not in use lie on the ground under the table.
- Where trials are drawn: on the table in front of each arm, 0.05-0.45 m from the centre line and y from -0.30 to 0.15 m, kept when the card's own IK reaches every pose of the trial. Free moves: fingertips 0.05-0.30 m above the table, pitch 30-90 degrees, yaw within 45 degrees, each move starting where the one before ended. One arm moves; the other stays at its start pose.
- Hop lengths 0.01 / 0.02 / 0.03 / 0.04 / 0.05 m are compared at the card's turn limit, turn limits 5 / 10 / 15 / 20 degrees at the card's hop length; `reach.tolerance` and the extra-steps question are read from the 500 moves at the pair chosen. The 500 moves are run at all 20 pairs, so the log holds them whichever pair that is.
- Tracking error: after each hop, the distance between the fingertips observed and the fingertips of the joints commanded for that hop.
- A close is held 15 steps and its reading recorded after each. Closes on objects are the centred grasps made at the card's hop length (one per object pose, 360).
- A grasp: from 0.10 m above the object, straight down, fingers closing across it at mid-height; lift 0.10 m; carry 0.20 m in a drawn direction. The lift and the carry use the hop length under test. An object counts as held when it has risen 0.05 m and its centre is within 0.05 m of the fingertips horizontally (the scene's own object pose). The kept shares are compared over all object poses, the same ones at every hop length.
- Missed-but-pinched grasps, two per object pose: "edge", the grasp point half a width off the object's axis along the finger pads; "top", closing 3 mm below the object's top. Each lift's wrist image is saved; the images are published only if the hold check returns, since nothing else uses them.
- Descents: 10 spots per arm, commanded heights 0 to 10 mm above the table in 1 mm steps, from 0.05 m above, fingers open and pointing straight down.
- Homing: from the end of a free move, without the card's settle steps, then 10 more steps at home; the settle count is the first step count at which every trial is within tolerance.
- The camera stand that RoboDojo's evaluation layouts place behind the arms is not in the scene (it comes from a layout file).

One rule cannot do what its row suggests, and is left as written: `reach.tolerance` is the 99th percentile of the error after a move, so by construction about 1% of moves end beyond it, never more than 5%. The extra steps at the goal therefore do not return.

## Deviations after the run (2026-12-09)

These three changes were made after the data existed. Each closes a gap in how a rule was written; none uses a RoboDojo task, layout, object or score, and none was chosen to reach a particular value. `analyze.py` computes both versions and `results.yaml` holds both (`as_written`, `amended`); the device card takes the amended values.

| Rule as written | What happened | Amended rule | As written | Amended |
| --- | --- | --- | --- | --- |
| Turn limits are compared at the card's hop length (0.03 m) | The hop rule chose 0.01 m; at 0.03 m every turn limit is over the tracking limit (77-106 mm), so the turn rule had no setting to choose and no pair of settings existed for the tolerance, settling and clearance rules | Turn limits are compared at the hop length the hop rule chose | `max_turn_deg` none; `reach.tolerance`, extra steps and `table_clearance` not computed | 20 degrees (3 mm at each of 5-20 degrees) |
| `reach.tolerance` is the 99th percentile of the error after every move | Moves are chained, each starting where the one before ended. When one ended in a pose from which the card's IK found no path to the next goals, the following moves did not start (tracking error 0, the arm still). 648 of the 10,000 moves ended that way, 18 of the 500 at the chosen pair, so the 99th percentile measures them (0.32 m) and not the error of a move | Moves still more than 0.01 m from their goal after the 10 extra steps are left out. The errors after 10 steps fall in two groups with nothing between 3.2 mm and 17.8 mm | 0.325 m if the amended turn rule is used; otherwise not computed | 0.01 m (482 moves); no extra steps (0.2% of moves beyond it); `table_clearance` 0 |
| `miss_threshold` is midway between the largest empty reading and the smallest reading on an object | "Closes on objects" counted every centred grasp, and 34 of the 360 did not grip the object (the 0.01 m high objects of 0.02 m width, mostly): 29 of those read 0.0, like an empty close, so the readings overlap | Only closes whose lift then held the object count as readings on an object | none; the hold-check question not computed | 0.0736 (empty 0.0, smallest held 0.147); the reading is wrong in 0.7% of 1,080 lifts, so no further hold check |

Not amended: the tracking error still counts every move, including those that did not start (their tracking error is 0, which can only lower a percentile; at hop 0.01 m the 99th percentile is 3 mm and at 0.02 m it is 34 mm, and leaving those moves out changes neither side of the limit).

## Results

`calibration/results.yaml`, section `amended`, against the card before the run:

| Constant | Before (set by hand) | Measured |
| --- | --- | --- |
| `gripper.miss_threshold` | 0.03 | 0.0736 |
| `gripper.max_close_checks` | 6 | 9 |
| `reach.tolerance` | 0.015 m | 0.01 m |
| `manipulation.hop_length` | 0.03 m | 0.01 m |
| `manipulation.max_turn_deg` | 10 | 20 |
| `contact.table_clearance` | 0.005 m | 0 |
| `recovery.settle` | 5 | 0 |

Behaviours that do not return: extra steps at a move's goal (0.2% of moves end beyond the tolerance); shorter hops while holding (326-330 of 360 objects kept at every hop length, no difference beyond the interval); a hold check beyond the gripper reading (wrong in 0.7% of lifts). The wrist images are therefore not published.

Known limits of the run. The chained moves mean one bad pose removes the moves after it, so fewer than 500 moves stand behind the tolerance. A hop of 0.01 m makes every move take about three times the control steps of the 0.03 m used before; the rule gives that value and it is used. The scene's readings after a close are the commanded gripper value held near the measured finger position, as RoboDojo's observation defines it. The reach study (`calibration/reach_study.py`) has not been written; no reachability helper returns.

## What is published

The scene script, the scripted motions, every raw record (`calibration/logs/`), the analysis script and its output, in this repository. Each value written into the device card cites its record in `sources`.

## What is not done

No episode on a RoboDojo layout is used to check, compare or select anything in v1.2 or after it. The frozen version's summary is run once, as the committee recommends, and nothing is changed from it.
