# ActBridge_Agent: development log

v1.0, the first public release, is internal version 4.3.2; v1.1 is v1.0 without the step limit. The table lists internal versions.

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

## Submitted self-test (2026-11-23)

`results/v4.3.1-s0/official_summary.md` (repository root), RoboDojo's `summarize` output.
- **Run:** seed 0, the 46 non-Open configurations, native episode counts, `gpt-6.2-sol` at effort `high`, RoboDojo c3af1ac.
- **Scores:** Generalization 49.62, Precision 49.52, Long-Horizon 63.58, Memory 90.43. Agent-board score (their mean) **63.29**, SR 56.27.
- **Code:** 4.3.1 for every unit except the last 34 of play_Xylophone's 50 episodes, which ran on 4.3.2-dev after that interrupted unit was resumed.
- **Interruptions:** units interrupted by infrastructure were resumed from RoboDojo's per-episode manifest; none was rerun for its score.

## Choices made from local comparisons

- **Reasoning effort.** `high` over `medium`: +11.3 ± 8.3 points per unit (2 SE) over 24 paired units.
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
