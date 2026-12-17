# ActBridge_Agent v1.2: notes for the Agent Track review

v1.0 was our first public release (internal version 4.3.2). After the committee's code review of 2026-12-08, v1.1 removed the episode's step limit from everything the agent reads or decides on (section 7.7), v1.2 removed what had been developed from rollouts on RoboDojo's layouts (section 7.8), and v1.3 replaced the hand-set motion constants by values measured in our own calibration scene (section 7.9). The internal version numbers below (2.0–4.3.2) refer to our own development history.

This file shows what the RoboDojo Agent Track Rules (published 2026-11-14) ask a submission to make reviewable:
- the fixed harness, its tools, memory and context assembly;
- where task-dependent text comes from;
- the general skill library;
- the external models;
- what we disclose about the development history.

Paths are relative to this adapter's directory.

## 1. The system in one page

```text
RoboDojo client (deploy.py) ──────obs─────────> XPolicyLab policy server ──> model.py (Model)
        ▲                                                                       │
        └────────── joint action chunks / {"wait": true} ──────────────────────┘
                                                                                │ StepBridge
                               agent thread, one per episode (actbridge/agent/runtime.py, CodeAgent)
                               ├─ model turn: hosted LLM on a Responses API, one tool (run_python)
                               ├─ sandbox (actbridge/agent/sandbox.py): runs the model's Python cell
                               └─ robo (actbridge/agent/robo.py): measurement and motion; every motion is
                                  solved into joints on the policy side and played through the bridge
                               SAM 3 service (actbridge/perception/sam3_masks.py): masks for locate/segment
```

The first observation of an episode starts the agent thread. The model gets:
- the fixed system text;
- an opening message with the instruction, the official Detail Description and the current `cam_head` image;
- one tool, `run_python`.

Each cell runs to its end. Motions inside a cell happen in order on the robot, and each returns what was measured afterwards. While the model is thinking, `get_action` answers `{"wait": true}` and the client asks again without stepping. The episode ends when RoboDojo ends it, on success or at the step limit. The agent never declares success, and it is not told the step limit or how many steps it has used.

The fixed parts are the same for every task and every episode: one system text, one tool, one robot API, one sandbox, one motion layer and one set of budgets. Nothing is chosen by task name, seed, layout or object. The task name reaches the policy server only as XPolicyLab's standard run setting, and it is written into the episode's trace record. It is not in any text the model reads, and not in anything the model's code can read.

## 2. Everything the model reads

| What | Where it comes from | Same for every task |
| --- | --- | --- |
| System text, part 1 | `actbridge/src/actbridge/agent/knowledge.md`: frames, cameras and what each `robo` call does. The device card's numbers are filled in (`agent/knowledge.py`) | yes |
| System text, part 2 | `BENCHMARK_RULES` in `src/actbridge_robodojo/agent.py`: how an episode runs (follow the description; the episode ends by itself) | yes |
| Opening message | `opening()` in `src/actbridge_robodojo/agent.py`: `Task: <obs["instruction"]>`, then `Official task description:` with `obs["extra_info"]["detailed_instruction"]` word for word, then the current `cam_head` image | the frame is fixed; the content is this episode's |
| Tool | `run_python` (`agent/runtime.py`) | yes |
| Tool results | the cell's printed output and final expression (up to 8000 characters), images the cell attaches with `robo.show`. Only the last 3 images stay attached; older ones are replaced by a fixed note | this episode's |
| Call descriptions | `robo.help(name)`: the docstrings of `robo`'s calls | yes |
| Fixed runtime messages | a nudge when the model answers without a tool call (`NUDGE` in `agent/runtime.py`), and the fixed refusal notes of the sandbox and of `robo` | yes |

The system text names no task and no object of a single task. It states no checker threshold or tolerance and no scoring rule. `tests/test_agent.py::test_only_the_environments_description_depends_on_the_task` checks the system text and every `robo.help` text against the 42 task names and a list of task-traceable words. The adapter holds no task text at all. If the environment supplies no Detail Description, the agent does not start (the episode's record says why, and the arms hold): there is no stored text to fall back to.

## 3. Tools and the general skill library

The model has one tool, `run_python`. Its code runs in `agent/sandbox.py`:
- imports are limited to `math`, `cmath`, `statistics`, `random`, `itertools`, `functools`, `collections`, `heapq`, `bisect`, `json`, `re`, `string`, `dataclasses`, `typing`, `enum`, `copy`, `numpy` and `time`;
- builtins that reach files, the interpreter or the process (`open`, `exec`, `eval`, `__import__`, ...) are removed, and dunder attributes are refused;
- variables persist within the episode.

The skill library is `robo` (`agent/robo.py`, described in `knowledge.md`):

| Group | Calls | What they are |
| --- | --- | --- |
| Reading | `task`, `state`, `show`, `image`, `history`, `camera_info` | the instruction, the arms' grasp points, wrist angles and gripper readings, camera images now and from earlier steps of this episode, camera intrinsics and poses |
| Geometry | `project`, `back_project`, `triangulate` | pinhole camera geometry: world point to pixel, pixel ray to a horizontal plane, two-view triangulation with the ray gap |
| Perception | `segment`, `locate` | one SAM 3 mask from a text prompt or a pixel; an object's measured top, footprint and orientation from the masks in two or more views (visual hull) or one view |
| Motion | `move_to`, `can_reach`, `set_gripper`, `home`, `wait` | a straight-line move of the grasp point with a given wrist, solved in joint space and checked for reachability before anything moves; the same check without moving; gripper open/close; return to the start pose; holding still |
| Other | `help`, `give_up` | call descriptions; give up an impossible task |

None of them contains a task procedure, a waypoint or a threshold of any task.

## 4. Memory

Memory is local to the episode. Each episode gets:
- a new agent thread, conversation and sandbox namespace;
- a new `robo` with its own step count and frame history.

All of them end with the episode. The only files written are the trace records (`runs/<model>/calls.jsonl`, `episodes.jsonl`). The policy only appends to them and never reads them back. No store, cache or service carries anything from one episode to another.

## 5. Observation and execution boundaries

- **Observation.** The agent uses:
  - the three RGB images, the arms' joint states, flange poses and gripper readings;
  - `instruction` and `extra_info.detailed_instruction`.

  Nothing else in the observation is used.
- **From the environment object.** Only the standard `get_obs()`, `take_action()` and `is_episode_end()` calls. It reads no step limit, no step counter, no success flag, score, reward, layout, object pose or checker state. It writes nothing to the environment object. `tests/test_deploy.py` checks both.
- **Steps.** The policy counts the steps it played itself, for its trace records and to avoid keeping the same `cam_head` frame twice. The model never sees that count: cell outputs have no step footer, no `robo` call returns a step count, and the kept frames are numbered in order (`robo.history()`, `show(frame=k)`). It is not compared with any limit. `tests/test_agent.py::test_the_model_is_told_no_step_limit_and_no_step_count` checks the system text and the cell outputs.
- **Actions.** Every action goes through `take_action` and uses one control step. While the model thinks, no step is taken, skipped or added. When the agent stops before the episode ends (it gave up, or its 5400 s model budget ran out), the adapter sends hold actions until RoboDojo ends the episode. The policy never resets the environment and never sees the official result.
- **Camera geometry.** The intrinsics and the head camera's pose come from RoboDojo's camera configuration, and the wrist cameras' mounts from the robot's URDF and configuration (`calibration/derive_device.py`). These are properties of the robot, the same for every task.

## 6. Models and services

| Part | What | Version |
| --- | --- | --- |
| Planning model | `gpt-6.2-sol`, reasoning effort `high`, through an OpenAI-style Responses API; endpoint and key given to the committee directly | the provider's model id |
| Segmentation | SAM 3 (`facebook/sam3`, `sam3.pt`), local HTTP service, bfloat16 autocast | `sam3` at `RLinf/sam3@c1f6b1e`, torch 2.8.0 cu128 |
| Motion | policy-side kinematics and joint-space IK of the X5 from RoboDojo's `X5A.urdf` (`actbridge/kinematics.py`) | this repository |

No VLA, no retrieval store, no other perception model and no human in the loop.

## 7. What we disclose

**7.1 Earlier internal versions used per-task material.** v1.0 does not. From 2026-10-18 to 2026-11-13, under the committee's earlier verbal answers, our versions 2.0–4.2 used per-task text notes, per-task programs and (in v1/v2) the task wiki. Our earlier self-reported result of 60.88 (v4.2) was obtained with them. After the Agent Track Rules of 2026-11-14:
- version 4.3 removed all notes and programs (2026-11-17);
- version 4.3.1 also withdrew every general skill that was first built during work on one or two evaluation tasks: `pour`, `grip_side`, `measure_upright`, `outline`, `fit_outline`, `slide`, `touch`, `insert`, `set_down`, `program`. Their knowledge text, a thin-grip hold rule and a long-strip locate exception went with them.

The versions are summarised in `docs/development_log.md`.

**7.2 Up to v1.1, the remaining skills and the general advice were developed on the public layouts. v1.2 removes them.** We had built and measured them in RoboDojo episodes on the public evaluation layouts of seeds 0 and 1, in comparisons pooled over many tasks (typically 7–24 configurations per comparison), with seed 2 held out. The committee's review of 2026-12-08 found that this does not conform: feedback from layout rollouts may not be used to tune parameters or to improve prompts, tools or skills, and pooling it over tasks makes no exception. It named the hold-check thresholds, the low grip and carry hops, the `park` fallback spots, the wrist-yaw hints and `knowledge.md`. v1.2 removes these and everything else of the same kind; section 7.8 lists each item.

**7.3 Device constants now come from RoboDojo's own files.** `calibration/derive_device.py` computes them from the robot's URDF and finger mesh and from the robot, camera and scene configuration, without a simulator; `calibration/derive_device.log` is its output.
- Fingertip length: 0.1576 m, joint7's origin plus the far end of the finger mesh. Up to v1.1 it was 0.157, measured from descents in simulation.
- Table height: 0.765 m, the table's centre height plus half its thickness. Up to v1.1 it was 0.7656, from depth images of our early runs.
- Cameras: the head camera from the camera configuration; the wrist cameras from the URDF's fixed joints and the robot configuration. Up to v1.1 the wrist mounts were fitted from traced runs. The computed mounts agree with the fitted ones to 0.001 mm.
- Kinematics: the URDF's joints, as before; the joint limit is joint6's own (3.14 rad).

The card's `sources` section says where each value comes from. Some constants are still set by hand and were set while we developed in RoboDojo's simulator: the reading above which a closed gripper counts as holding (0.03), the steps a gripper command is held (6), the hop length and turn per control step (0.03 m, 10 degrees), the reached tolerance (0.015 m), the table clearance (0.005 m), the joint-home settings and the IK solver's settings. They are identical for every task. Those were v1.2's values. v1.3 measures them in a scene that contains no RoboDojo layout or object (7.9), except the joint-home step, travel and tolerance and the IK solver's settings, which stay set by hand.

**7.4 Model and effort.** v1.2 runs `gpt-6.2-sol` at reasoning effort `high`. The effort is the setting the team designates for its submission. The model was chosen, up to v1.1, after a comparison on the public layouts: `gpt-6.2-sol` over `gpt-6.1-sol` from 8 units on seed 0 (+8.4 ± 17.7 points per unit, 2 SE). It is unchanged in v1.2; we cannot show that this choice is independent of that comparison, and leave it to the committee to rule on.

**7.5 The code of our local submission run, and how this package differs.** The run `v4.3.1-s0` used our own WebSocket server. It ran on two code versions:
- **4.3.1** (`8cf084b`): every unit, 1679 episode starts;
- **4.3.2-dev** (`da4ebac`): the last 34 of play_Xylophone's 50 episodes. That unit had been cut off by our runner and was resumed after this commit.

4.3.2 adds a 600 s limit on a cell's own computing time (waiting for the robot does not count), and fixes the record of a given-up episode. In 4.3.1, cells had no limit: finite cells ran up to 42 minutes, and five units were cut off by our runner after 45 minutes without a step. v1.0 carries 4.3.2, so a cell that never ends cannot hold an episode forever. That run's deploy loop:
- marked a given-up episode as failed by writing the environment's success flag;
- read the step counter `take_action_cnt`;
- added the task name to the observation (used for traces only).

This package instead:
- runs under XPolicyLab's policy server;
- holds the arms after a give-up and writes nothing to the environment;
- counts steps on the policy side;
- takes the task name from the run settings;
- drops an image-decoding fallback the XPolicyLab server makes unnecessary.

Its agent, prompt, tools and constants are those of internal 4.3.2. `docs/development_log.md` lists the changes.

**7.6 Self-test submitted.** On 2026-11-23 we submitted RoboDojo's own `summarize` output of `v4.3.1-s0`. It is `results/v4.3.1-s0/official_summary.md` at the repository root; the policy there is named `ActBridgeCode_gpt_6_2_sol`.
- **Scope:** seed 0, the 34 non-Open tasks (46 configurations), native episode counts (50, or 25 + 25).
- **Model:** `gpt-6.2-sol` at effort `high`.
- **Scores:** Generalization 49.62, Precision 49.52, Long-Horizon 63.58, Memory 90.43. Their mean, the Agent-board score, is **63.29** (SR 56.27).

Every unit ran once. Units interrupted by infrastructure (cut off by our runner, a host restart) were resumed from RoboDojo's own per-episode manifest under the same run. No unit was rerun for its score.

**7.7 v1.1: the step limit is removed (committee review, 2026-12-08).** v1.0 and the self-test run `v4.3.1-s0` gave the agent the episode's step limit:
- `deploy.py` read `TASK_ENV.step_lim` and added it to each observation;
- the footer of every cell said `N steps in this cell; X of Y taken`, and `robo.steps()` / `robo.state()["steps"]` returned the same two numbers;
- the system text told the model that the step budget is what limits it;
- `robo.give_up` was refused while more than a quarter of the limit was left, and the motion driver stopped a move when the count reached the limit.

The committee ruled that reasoning or gating on `step_lim` or on the steps left is not allowed. v1.1 removes all of it:
- `deploy.py` passes `get_obs()` on unchanged;
- cell outputs have no footer; `robo.steps` is gone and `robo.state()` has only the arms; the replies of `move_to`, `set_gripper`, `home` and `wait` no longer carry a `steps` entry; kept `cam_head` frames are numbered in order instead of by step (`show(frame=k)`);
- the system text does not mention a step budget;
- `robo.give_up()` asks the model to look again, and `robo.give_up(sure=True)` gives up (v1.2 removed the asking: `give_up()` gives up, 7.8);
- the driver knows no limit: RoboDojo ends the episode.

The self-test score of 7.6 was obtained with the step limit visible, so it does not describe v1.1. We have run no simulator episode with v1.1 and chose nothing in it from rollout results.

**7.8 v1.2: what came from layout rollouts is removed (committee review, 2026-12-08).** "From" is where the item's value or its existence came from in our development; the runs are named in `docs/removed_in_v1.2.md`, which keeps the v1.1 card's `lessons` word for word.

| Item in v1.1 | From | v1.2 |
| --- | --- | --- |
| Hold check by the wrist camera: rise 0.06 m, patch 140 px, change thresholds 50 / 65, view retaken after a 15 degree turn, `hold_check` / `hold_change` / `hold_note` in replies | scripted grasps with ground truth on 9 tasks; agent runs | removed; `holding` is the gripper reading alone |
| Carry hops of 0.02 m with the gripper closed | carry probe on 11 tasks | removed; every move uses the same hop |
| Advice to grip low, and the 0.045 m depth | the same carry probe | removed from `knowledge.md` |
| Settling a move for up to 6 more steps | scripted picks on 9 tasks | removed |
| `robo.park` and its fallback spots | a probe on 7 tasks; one task's smoke run | removed |
| The wrist adjusted by `move_to` itself (lower pitch, fingers swapped) and the "fingers are swapped" hint; "reachable instead" in refusals | agent runs; one task's failure | removed; an unreachable wrist is refused, nothing else |
| `robo.reach_options`, `robo.plan_grip`, `robo.turn_held` | agent runs (refused moves, refused turns) | removed |
| `stopped` notes on a descent that ended short | agent runs | removed |
| `locate`: the "table or the background" refusal (0.60 m), the `shift_m` note (0.02 m) | measurement probes | removed |
| `triangulate`: the "not the same spot" note (8 mm) and the 5 mm / 10 degree hints | failure analysis of an agent run | removed; `gap_m` and `angle_deg` are still returned |
| `set_gripper`: `width_m` (0.10 m per unit of reading), settling that ends when the reading stops changing | traces of one task; agent runs | removed; a gripper command is held a fixed 6 steps |
| `robo.home` ending its hold early (0.02 rad) | agent runs | removed |
| `give_up` asking once more before giving up | agent runs | removed; `give_up()` gives up |
| The sandbox's hint after a refused import | an agent run | removed |
| A frame kept every 5 steps of `robo.wait` | an agent run on one task | a frame after every step: no interval to choose |
| `knowledge.md`: the "Working well" section and the advice in the call descriptions; "for most tasks: both grippers fully open and both arms back at their start poses" in the episode rules | agent runs | removed; the text describes frames, units and what each call does |
| Fingertip length, table height, wrist camera mounts, joint bound 3.45 rad | measured or fitted in simulation runs | computed from RoboDojo's files (7.3) |
| The older grasp primitives and their constants (reach radius, grasp tilts, descent miss, grasp depths), unused by this agent | earlier versions' runs | deleted from the package |

What v1.2 cannot undo, and asks the committee to rule on:
- **The design itself.** Code as actions, the `robo` calls that remain (`move_to` with a reachability check before anything moves, `locate` from SAM 3 masks, the frame history), joint-space control on the policy side: all of it was designed while we ran RoboDojo, and choices among designs were informed by what we saw there.
- **Service safeguards.** The retry of transient gateway errors, sending less after repeated refusals, the 600 s limit on a cell's computing time, the 5400 s model budget, and dropping older images to keep requests cacheable. They were added after such failures in our runs. They concern the service, not manipulation.
- **Hand-set constants** (7.3).
- **The planning model** (7.4).

We do not know v1.2's score. The self-test of 7.6 (63.29) was obtained with v1.0's code, and does not describe v1.2. One check that the package runs was made on 2026-12-09 (fresh XPolicyLab, RoboDojo a2bf7a7, seed 0): the `EVAL_ENV_TYPE=debug` loop, 10 of 10 episodes, and two tasks in the simulator, stack_blocks and swap_blocks, 2 episodes each, all four successful. Nothing in v1.2 was changed after it. Four episodes say nothing about the score. The committee recommends re-running the full summary once the version is frozen; we will, and its results will not be used to change the version.

**7.9 v1.3: the hand-set motion constants are measured in our own scene (2026-12-09).** We asked the committee whether measuring them in a self-built scene counts as a layout rollout; it answered that in principle this conforms, subject to its review. The scene (`calibration/scene.py`) is the workcell alone, the two arms, the table and the cameras from RoboDojo's robot, camera and scene configuration, with 36 primitive shapes (cuboids and cylinders in a fixed grid of sizes and friction) and scripted motions. It loads no RoboDojo task, layout file, task asset or checker, and no language model takes part. The rules that turn records into values were written in `calibration/PROTOCOL.md` before the scene ran.

| Constant | v1.2 (set by hand) | v1.3 (measured) |
| --- | --- | --- |
| Reading above which a closed gripper counts as holding | 0.03 | 0.0736 |
| Steps a gripper command is held | 6 | 9 |
| Hop length, turn per control step | 0.03 m, 10 degrees | 0.01 m, 20 degrees |
| Reached tolerance | 0.015 m | 0.01 m |
| Table clearance | 0.005 m | 0 |
| Settle steps at home | 5 | 0 |

Three of the rules gave no usable value as written, and we amended them after seeing the data: turn limits are compared at the hop length chosen, not at the card's earlier one; moves that never started because the move before them ended in a pose without a path are left out of the tolerance; and only closes that actually gripped the object count as readings on an object. `PROTOCOL.md`, "Deviations after the run", gives each rule as written, why it failed and both outcomes, and `calibration/results.yaml` holds both computations. We ask the committee to look at these three in particular. By the protocol's rules none of the removed behaviours (extra steps at a goal, shorter hops while holding, a hold check beyond the reading) returns.

All 13,140 records are in `calibration/logs/`. v1.3 has not been run on any RoboDojo layout: the package check above was made with v1.2, and v1.3 differs from it only in these card values. With v1.3 we ran the `EVAL_ENV_TYPE=debug` loop alone (2026-12-09, 10 of 10 episodes finished), which loads no layout and gives no score. Its score is unknown.

**7.10 v1.3: our self-test and the committee's evaluation.** After v1.3 was frozen we ran the full summary once, as the committee had recommended: seed 0, the 34 non-Open tasks (46 configurations), native episode counts, `gpt-6.2-sol` at effort `high`. Nothing was changed from it. RoboDojo's `summarize` output is `results/v1.3-s0/official_summary.md` at the repository root.
- **Self-test, seed 0:** Generalization 31.73, Precision 24.34, Long-Horizon 38.52, Memory 69.30. Agent-board score **40.97** (SR 26.81). v1.0 had scored 63.29 on the same seed (7.6).
- **Committee's evaluation, seed 3:** Generalization 31.54, Precision 28.22, Long-Horizon 41.20, Memory 72.95. Agent-board score **43.48** (SR 29.21). The committee's summary is `results/official-seed3/official_summary.md`. The entry was added to the leaderboard on 2026-12-16 as "ActBridge v1.0", without a star.
