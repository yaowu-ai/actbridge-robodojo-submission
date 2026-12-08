# ActBridge_Agent v1.1: notes for the Agent Track review

v1.0 was our first public release (internal version 4.3.2). v1.1 is v1.0 with the episode's step limit removed from everything the agent reads or decides on, after the committee's code review of 2026-12-08 (section 7.7). The internal version numbers below (2.0–4.3.2) refer to our own development history.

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
| System text, part 1 | `actbridge/src/actbridge/agent/knowledge.md`: frames, cameras, the `robo` API, general working advice. The device card's numbers are filled in (`agent/knowledge.py`) | yes |
| System text, part 2 | `BENCHMARK_RULES` in `src/actbridge_robodojo/agent.py`: how an episode runs (follow the description, including its final state; the episode ends by itself) | yes |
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
| Motion | `move_to`, `turn_held`, `set_gripper`, `home`, `park`, `wait` | a straight-line move of the grasp point with a given wrist, solved in joint space and checked for reachability before anything moves; turning a held object where the turn is reachable; gripper open/close with a settled reading; return to the start pose; a fixed out-of-the-way pose; holding still |
| Planning | `can_reach`, `reach_options`, `plan_grip` | reachability queries: which arms and wrists reach a point, or carry an object from one point to another |
| Other | `help`, `give_up` | call descriptions; give up an impossible task (the first call only asks the model to look again; `sure=True` confirms it) |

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
- **Camera geometry.** The intrinsics and the head camera's pose come from RoboDojo's public camera configuration. The wrist cameras' mounts on the flange were fitted once from our traced runs against the simulator's camera matrices (`actbridge/src/actbridge/devices/robodojo_dual_x5.yaml`, `cameras`). These are properties of the robot, the same for every task.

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

**7.2 The remaining skills and the general advice were developed on the public layouts.** We built and measured them in RoboDojo episodes on the public evaluation layouts of seeds 0 and 1, in comparisons pooled over many tasks (typically 7–24 configurations per comparison). Seed 2 was kept for held-out checks. This applies to:
- the hold check: wrist-view thresholds from scripted grasps on 9 tasks;
- the low grip and short carry hops: 11 tasks;
- `park`, `reach_options` / `plan_grip`, the give-up guard;
- several lines of `knowledge.md`'s "Working well".

None of it is chosen by task. We did not tune anything on a single task for this version. The device card's `lessons` record where each measured constant came from, and some of these name the tasks measured on. The model never sees them.

**7.3 Device constants measured in simulation.**
- Fingertip length: 0.157 m beyond the flange. RoboDojo's config says 0.145, but descents planned with it stalled on the table.
- Table height: 0.7656 m, from depth images of our early depth-based runs.
- Kinematics: RoboDojo's `X5A.urdf`, checked against observed flange poses.
- Gripper reading thresholds, and the step lengths of the motion layer.

These describe the robot and the fixed scene, and are identical for every task.

**7.4 The model and effort were chosen after local comparisons.**
- **Effort:** `high` over `medium` from 24 paired units (+11.3 ± 8.3 points per unit, 2 SE).
- **Model:** `gpt-6.2-sol` over `gpt-6.1-sol` from 8 units on seed 0, 4 episodes each (+8.4 ± 17.7). We cannot say the choice was independent of rollout results.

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
- `robo.give_up()` asks the model to look again, and `robo.give_up(sure=True)` gives up;
- the driver knows no limit: RoboDojo ends the episode.

The self-test score of 7.6 was obtained with the step limit visible, so it does not describe v1.1. We have run no simulator episode with v1.1 and chose nothing in it from rollout results.
