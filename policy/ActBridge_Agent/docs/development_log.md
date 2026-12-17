# ActBridge_Agent: development log

v1.0, the first public release, is internal version 4.3.2; v1.1 is v1.0 without the step limit; v1.2 is v1.1 without what was developed from rollouts on RoboDojo's layouts; v1.3 is v1.2 with the hand-set motion constants measured in our own calibration scene. The table lists internal versions.

All runs were local self-tests on RoboDojo's public evaluation layouts: seeds 0 and 1 for development, seed 2 held
out. They ran on RunPod RTX GPUs and were scored by RoboDojo's own client and `summarize`.

| Internal version | Date | What it was | Per-task material |
| --- | --- | --- | --- |
| 1.0–1.2 | 2026-10-13 – 10-20 | Planner choosing skills (pick, place, press, push, move) per decision, actbridge primitives, EE actions | none (1.1 tried the task wiki; off by default after an A/B) |
| 2.0–2.10 | 10-20 – 10-25 | 1.x plus per-task text skills and per-task programs | yes |
| 3.0–3.3 | 10-26 – 10-29 | Built on PyRUA-Lean's runtime, with per-task notes and programs | yes |
| 4.0–4.2 | 11-01 – 11-03 | Our own code-as-action agent (this design), with per-task notes and programs; v4.2 self-reported 60.88 | yes |
| 4.3 | 11-17 | Agent Track Rules of 11-14: notes and programs removed, the Detail Description as the only task text, general skills | no |
| 4.3.1 | 11-20 | Clean package: general skills first built during work on one or two evaluation tasks withdrawn (`pour`, `grip_side`, `measure_upright`, `outline`, `fit_outline`, `slide`, `touch`, `insert`, `set_down`, `program`); the description read from the observation; model `gpt-6.2-sol` | no |
| 4.3.2 | 11-21 | 600 s limit on a cell's own computing time; the record of a given-up episode fixed | no |
| **v1.0** (public) | 12-05 | 4.3.2 packaged as this XPolicyLab adapter (below) | no |
| **v1.1** (public) | 12-08 | v1.0 without the episode's step limit, after the committee's code review (below) | no |
| **v1.2** | 12-08 | v1.1 without the skills, constants and advice developed from layout rollouts (below) | no |
| **v1.3** | 12-09 | v1.2 with the card's hand-set motion constants measured in a calibration scene without RoboDojo layouts or objects (below) | no |

## Submitted self-test (2026-11-23)

`results/v4.3.1-s0/official_summary.md` (repository root), RoboDojo's `summarize` output.
- **Run:** seed 0, the 46 non-Open configurations, native episode counts, `gpt-6.2-sol` at effort `high`, RoboDojo c3af1ac.
- **Scores:** Generalization 49.62, Precision 49.52, Long-Horizon 63.58, Memory 90.43. Agent-board score (their mean) **63.29**, SR 56.27.
- **Code:** 4.3.1 for every unit except the last 34 of play_Xylophone's 50 episodes, which ran on 4.3.2-dev after that interrupted unit was resumed.
- **Interruptions:** units interrupted by infrastructure were resumed from RoboDojo's per-episode manifest; none was rerun for its score.

## Choices made from local comparisons (up to v1.1)

v1.2 keeps the model (`docs/agent_submission.md`, 7.4). Reasoning effort `high` is the team's designated setting.

- **Planning model.** `gpt-6.2-sol` over `gpt-6.1-sol`: +8.4 ± 17.7 points per unit over 8 units (seed 0, 4 episodes each, 2 SE). `claude-opus-5-5` (−10.1 ± 26.6) and `claude-sonnet-5-5` (−27.4 ± 17.5) were also tried.

## Internal 4.3.2 → v1.0 (packaging only)

The agent, its prompt, tools, skills and constants are those of commit `da4ebac` (4.3.2). It is `8cf084b` (4.3.1, the code of almost all of `v4.3.1-s0`) plus the cell time limit. Changes:

1. `model.py` serves the agent under XPolicyLab's policy server, in place of our own WebSocket server (same protocol).
2. A given-up episode: the arms hold until RoboDojo ends the episode. Before, the deploy loop wrote the environment's success flag.
3. Steps are counted on the policy side. Before, the deploy loop read `take_action_cnt` from the environment.
4. The task name comes from XPolicyLab's run settings, for traces only. Before, it was added to the observation.
5. Camera images are only taken already decoded (the XPolicyLab server decodes them); the decoding fallback is removed.
6. The model endpoint is read from `ACTBRIDGE_API_BASE_URL` / `ACTBRIDGE_API_KEY`. Our own names are still accepted.
7. Repository: our RunPod orchestration, measurement scripts and internal notes are left out.

Tests: 110 CPU tests (`uv run pytest -q`); XPolicyLab's `EVAL_ENV_TYPE=debug` closed loop, plain and with `DEBUG_OBS_ENCODED=1`, 10 of 10 episodes each (XPolicyLab main 6c6fb8e, 2026-12-05). No simulator episode has been run with this package yet.

## v1.0 → v1.1 (committee review, 2026-12-08)

The committee's code review found that v1.0 reasons and gates on `step_lim` and the steps left, which the rules do not allow. v1.1 removes the step limit everywhere:

1. `deploy.py` no longer reads `TASK_ENV.step_lim`; the observation is `get_obs()` unchanged.
2. Cell outputs no longer end with a step footer. `robo.steps()`, the `steps` entry of `robo.state()` and the `steps` entry in the replies of `move_to`, `set_gripper`, `home` and `wait` are removed. Kept `cam_head` frames are numbered in order (`show(frame=k)`), not by step. Step counts stay in the trace records only.
3. `knowledge.md` and the episode rules no longer mention a step budget.
4. `robo.give_up()` is no longer gated on the share of the limit spent: without `sure=True` it asks the model to look again, with it the agent gives up.
5. The motion driver no longer stops a move at the limit; RoboDojo ends the episode.

Tests: 113 CPU tests. No simulator episode has been run with v1.1, and nothing in it was chosen from rollout results. The submitted self-test (`v4.3.1-s0`, 63.29) ran with the step limit visible to the model.

## v1.1 → v1.2 (committee review, 2026-12-08)

The committee found that hold-check thresholds, the low grip and carry hops, `park`'s fallback spots, wrist-yaw hints and `knowledge.md` had been adjusted from runs and failures on RoboDojo's tasks. The rules exclude feedback from layout rollouts for tuning parameters and for improving prompts, tools and skills, pooled over tasks or not. v1.2 removes everything of that kind, not only the items named. `docs/agent_submission.md`, section 7.8, lists each item; `docs/removed_in_v1.2.md` keeps the v1.1 card's `lessons`.

1. `robo`: the wrist-camera hold check, the shorter carry hops, move settling, `park`, `reach_options`, `plan_grip`, `turn_held`, the wrist adjusted by `move_to`, and the notes and hints attached to replies and refusals are removed. `give_up()` gives up without asking again. `wait` keeps a frame after every step.
2. `knowledge.md` describes frames, units and what each call does; the "Working well" section and all advice are removed. The episode rules no longer say what most tasks ask for.
3. Device card: fingertip length, table height, camera intrinsics and mounts, and the joint limit are computed from RoboDojo's URDF, finger mesh and configuration files by `calibration/derive_device.py`. `lessons` is replaced by `sources`. The older grasp primitives and their constants are deleted.
4. Model and reasoning effort are unchanged (`gpt-6.2-sol`, `high`); section 7.4 of the review notes.
5. `calibration/PROTOCOL.md` proposes how the constants still set by hand would be measured in a scene without RoboDojo layouts or objects. It has not been run.

Tests: 94 CPU tests. Nothing in v1.2 was chosen from rollout results. Its score is unknown; the submitted self-test (63.29) does not describe it. One check that the package runs was made on 2026-12-09 (fresh XPolicyLab, RoboDojo a2bf7a7, seed 0): the `EVAL_ENV_TYPE=debug` loop, 10 of 10 episodes, and two tasks in the simulator, stack_blocks and swap_blocks, 2 episodes each, all four successful. Nothing in v1.2 was changed after it. Four episodes say nothing about the score. The committee recommends re-running the full summary once the version is frozen; we will, and its results will not be used to change the version.

## v1.2 → v1.3 (calibration scene, 2026-12-09)

The committee answered that measuring hand-set constants in a self-built scene conforms in principle, subject to its review. `calibration/scene.py` builds the workcell alone with 36 primitive shapes; `calibration/run.py` drives scripted moves, closes, grasps, descents and homings through the package's own driver; `calibration/analyze.py` applies the rules of `calibration/PROTOCOL.md`, written before the run. Run `run1`: 10,000 moves (500 at each of 20 hop and turn settings), 200 empty closes, 2,520 grasps, 220 descents, 200 homings, on three RTX 4090 pods.

Card values changed: hold reading 0.03 → 0.0736, gripper steps 6 → 9, hop 0.03 → 0.01 m, turn 10 → 20 degrees, tolerance 0.015 → 0.01 m, table clearance 0.005 → 0, home settle 5 → 0. No removed behaviour returns. Three rules were amended after the data was seen, because as written they gave no usable value; `PROTOCOL.md` lists them with both outcomes, and `results.yaml` holds both.

Tests: 101 CPU tests. v1.3 has not been run on a RoboDojo layout, and nothing in it was chosen from one; the `EVAL_ENV_TYPE=debug` loop, which loads no layout, finished 10 of 10 episodes with it (2026-12-09). The full summary will be run once on the frozen version and nothing will be changed from it.

## v1.3: self-test and official evaluation (2026-12)

- **Self-test:** seed 0, the 46 non-Open configurations, native episode counts, `gpt-6.2-sol` at effort `high`; run once on the frozen version, nothing changed from it. Generalization 31.73, Precision 24.34, Long-Horizon 38.52, Memory 69.30; Agent-board score **40.97**, SR 26.81 (`results/v1.3-s0/official_summary.md`). v1.0 on the same seed: 63.29.
- **Committee's evaluation:** seed 3, the same scope. Generalization 31.54, Precision 28.22, Long-Horizon 41.20, Memory 72.95; Agent-board score **43.48**, SR 29.21 (`results/official-seed3/official_summary.md`). Listed on the leaderboard on 2026-12-16 as "ActBridge v1.0", without a star.
