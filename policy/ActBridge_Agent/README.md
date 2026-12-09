# ActBridge_Agent

**Contributor:** Yaowu Tech · ActBridge | **Paper:** Not applicable | **arXiv:** Not applicable | **Original code:** this directory

ActBridge_Agent is an API-driven agent for the RoboDojo Agent track. During each episode a hosted language model writes Python cells against a small robot API, `robo`. With it the model measures the scene from the three RGB cameras and SAM 3 masks, moves the arms and works the grippers. Every motion is solved on the policy side and sent as joint actions (`action_type=joint`, `env_cfg_type=arx_x5`, one environment per policy server). The prompt, tools and code are the same for every task. The only task-dependent text is the official Detail Description, read from the observation. The device layer is vendored in `actbridge/` (device card, kinematics, motion primitives, perception, the code-agent runtime), and the RoboDojo layer in `src/actbridge_robodojo/`. The design follows PyRUA-Lean's code-as-action idea; no PyRUA-Lean code or text is included (see `NOTICE` at the repository root).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

`install.sh` creates two conda environments:

- the policy env, `actbridge-agent`: Python 3.13, XPolicyLab, actbridge and this adapter, pinned by `requirements.txt` (exported from `uv.lock`);
- the SAM 3 env, `actbridge-sam3`: Python 3.12, CUDA torch 2.8 (cu128), `sam3` at a pinned revision and numpy 1.x. SAM 3 runs there as a local HTTP service, because it needs numpy below 2.

```bash
cd XPolicyLab/policy/ActBridge_Agent
bash install.sh [policy_env] [sam3_env]       # defaults: actbridge-agent actbridge-sam3
bash download_checkpoint.sh [sam3_env]        # SAM 3's sam3.pt -> checkpoints/sam3/sam3.pt
```

With `ACTBRIDGE_SKIP_SAM3=1`, `install.sh` builds only the policy env, which is enough for the debug check.

## Data Processing

Not applicable. The policy has no training stage: the planning model is a hosted API model, and SAM 3 is used as released. No `process_data.sh`.

## Training

Not applicable: this is an eval-only submission, and there is no training code to release. No `train.sh`.

## Evaluation

```bash
export ACTBRIDGE_API_BASE_URL=<Responses API endpoint>   # e.g. https://host/v1 (POST {base}/responses)
export ACTBRIDGE_API_KEY=<key>
cd XPolicyLab/policy/ActBridge_Agent
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> joint <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example
bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 actbridge-agent <eval_env>

# Wiring check (no simulator, no model call, no API key or SAM 3 needed)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 actbridge-agent <eval_env>
```

`ckpt_name` is not read. `setup_eval_policy_server.sh` first starts the SAM 3 service on a free local port, on `policy_gpu_id`, then the policy server, and stops both when `eval.sh` ends. On the GPU, SAM 3 takes about 6.5 GB and Isaac Sim about 7.7 GB, so one 24 GB card runs one evaluation at a time.

## Configuration

`deploy.yml` keys beyond the standard set. The environment variables in brackets take precedence.

| Key | Default | Meaning |
| --- | --- | --- |
| `model` (`ACTBRIDGE_MODEL`) | `gpt-6.2-sol` | planning model |
| `effort` (`ACTBRIDGE_EFFORT`) | `high` | reasoning effort |
| `segmenter` (`ACTBRIDGE_SEGMENTER`) | set by the server script | URL of a SAM 3 service; set it to use one that is already running (the script then starts none) |
| `poll_s` | 20 | longest `get_action` wait before answering `{"wait": true}` |
| `budget_s` | 5400 | model wall time per episode; after it the arms hold until the episode ends |
| `trace_dir` (`ACTBRIDGE_TRACE_DIR`) | `runs` | per-episode records, relative to this directory |

Environment only:
- `ACTBRIDGE_API_BASE_URL` and `ACTBRIDGE_API_KEY`: the model endpoint, an OpenAI-style Responses API (`POST {base}/responses` with `reasoning.effort`, function tools and image inputs). No endpoint or key is stored in any file.
- `ACTBRIDGE_SAM3_ENV`: the SAM 3 conda env.
- `ACTBRIDGE_SAM3_CHECKPOINT`: the path of `sam3.pt`.

### Model API access

The submitted configuration is `gpt-6.2-sol` at reasoning effort `high`, reached through our own OpenAI-compatible gateway. We give the endpoint and a key to the committee directly, not through the repository. Any endpoint that serves the same model on the Responses API works without code changes.

## Notes

- **`deploy.py` differs from `demo_policy` in one way**, explained in its docstring: it handles an explicit `{"wait": true}` reply by asking again without stepping the simulation. The observation is passed on as `get_obs()` returns it. Nothing is read from the environment object besides the standard calls (no `step_lim`, since v1.1), and nothing is written to it.
- **Ending an episode.** The agent never ends an episode itself: RoboDojo ends it on success or at the step limit. The agent does not know the step limit or how many steps are left. When the agent gives up (only for an impossible task) or runs out of `budget_s`, the adapter holds both arms until RoboDojo ends the episode.
- **Images.** `model.py` never decodes images: the policy server decodes every observation. The image grep finds one `Image.open`, in `actbridge/agent/robo.py`. It reads back the agent's own cam_head frame history, which it saved with Pillow from already-decoded observations.
- **Records.** Each episode writes `runs/<model>/calls.jsonl` (every model reply and Python cell, with its output) and `runs/<model>/episodes.jsonl` (start and end records with token usage and steps).
- **Version.** v1.0 was our first public release (internal version 4.3.2). After the committee's review of 2026-12-08, v1.1 removed the step limit, v1.2 removed everything developed from rollouts on RoboDojo's layouts, and v1.3 measured the remaining hand-set motion constants in a calibration scene without RoboDojo layouts or objects (`docs/development_log.md`, `docs/agent_submission.md` 7.8 and 7.9). Internal version numbers appear only in `docs/` and in run names such as `v4.3.1-s0`.
- **Submitted self-test.** Seed 0, 46 non-Open configurations: Agent-board score 63.29, obtained with v1.0's code; it does not describe v1.3, whose full self-test has not been run yet (a 4-episode check that the v1.2 package runs, and the debug loop with v1.3: `docs/development_log.md`). The summary is `results/v4.3.1-s0/official_summary.md` at the repository root, under the run's policy name `ActBridgeCode_gpt_6_2_sol`.
- **Agent track review.** What the model reads, its tools and memory, and what is disclosed about development are in [docs/agent_submission.md](docs/agent_submission.md). The versions and runs are in [docs/development_log.md](docs/development_log.md).
- **Tests.** `uv run pytest -q` in this directory runs 94 CPU tests. They cover the adapter and the agent against a kinematic X5, and need neither XPolicyLab nor a model.
