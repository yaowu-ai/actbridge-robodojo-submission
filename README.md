# ActBridge Agent

**A task-agnostic code-as-action agent for bimanual manipulation, submitted to the RoboDojo Agent track.**

Yaowu Tech · DeepSense &nbsp;|&nbsp; v1.3 &nbsp;|&nbsp; Apache-2.0 &nbsp;|&nbsp;
[Paper (PDF)](paper/actbridge_agent.pdf) &nbsp;|&nbsp;
[Open logs](https://github.com/yaowu-ai/actbridge-robodojo-submission/releases/tag/v1.0) &nbsp;|&nbsp;
[Review notes](policy/ActBridge_Agent/docs/agent_submission.md) &nbsp;|&nbsp;
[Development log](policy/ActBridge_Agent/docs/development_log.md)

![Architecture of ActBridge Agent](docs/assets/architecture.png)

During an episode a hosted language model writes Python cells against a small robot API, `robo`. With it the model
measures the scene from three RGB cameras and SAM 3 masks, checks what the arms can reach, and moves them. The
system text, the tool and the code are identical for every task. The only task-dependent input is RoboDojo's
official Detail Description, read from the observation, as the
[Agent Track Rules](https://robodojo-benchmark.com/leaderboard/protocol) of 14 November 2026 require. There are no
per-task notes, programs or examples, no memory across episodes, and no training stage.

## Result

> **This result is v1.0's, not the current code's.** After the committee's code review of 8 December 2026, v1.1
> removed the episode's step limit and v1.2 removed every skill, constant and piece of advice that had been developed
> from rollouts on RoboDojo's layouts
> ([review notes, 7.7 to 7.9](policy/ActBridge_Agent/docs/agent_submission.md)); v1.3 measured the remaining hand-set
> motion constants in a calibration scene without RoboDojo layouts or objects. v1.3's full self-test has not
> been run yet and its score is unknown. The paper and the open logs describe v1.0.

Self-evaluation of v1.0, scored by RoboDojo's own `summarize`: seed 0, the 34 scored tasks
(46 configurations) at their native 50 episodes per task, 1,700 episodes, `gpt-6.2-sol` at reasoning effort `high`.

| | Generalization | Precision | Long-Horizon | Memory | **Agent-board score** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Score | 49.62 | 49.52 | 63.58 | 90.43 | **63.29** |
| Success rate (%) | 43.50 | 42.25 | 49.00 | 90.33 | 56.27 |

The Agent board ranks by the mean of these four dimensions; Open tasks are not counted. The full output is
[`results/v4.3.1-s0/official_summary.md`](results/v4.3.1-s0/official_summary.md) (`v4.3.1-s0` is our internal run
name, and the policy there is called `ActBridgeCode_gpt_6_2_sol`).

Three things to know when reading this number:

- It is our own run, not a committee-run result, on one seed.
- The run used our own policy server; this package serves the same agent under XPolicyLab's server. The
  differences are listed in the [review notes, section 7.5](policy/ActBridge_Agent/docs/agent_submission.md).
- Every unit ran once. Units interrupted by infrastructure were resumed from RoboDojo's per-episode manifest;
  none was rerun for its score.

![Head-camera frames from three episodes of the submitted run](docs/assets/episodes.png)

*Three episodes of the submitted run, with the share of the episode elapsed. Top: a stack solved by one arm in a
fifth of the step budget. Middle: a bimanual fold that needs nearly all of it. Bottom: a typical failure, an
insertion that runs out of steps and ends with partial credit.*

<details>
<summary>Per-task scores, compared with our earlier version that used per-task knowledge</summary>

![Per-task scores of v4.2 and ActBridge Agent](docs/assets/per_task.png)

Open circles are our internal version 4.2, which had per-task notes or programs on the 12 tasks marked †, and
scored 62.2 on the same four dimensions. It does not conform to the current rules. On those 12 tasks the conforming
agent is 12.0 ± 12.4 points lower; on the other 22 it is 10.2 ± 6.5 higher (± 2 SE over tasks; the two versions
also differ in the model and in general changes).

</details>

## How it works

The figure at the top shows the parts; a process-level diagram is in the
[review notes, section 1](policy/ActBridge_Agent/docs/agent_submission.md).

- **One tool.** The model calls `run_python` with a cell; the cell's printed output and attached camera views
  come back. A cell can hold a whole sub-task whose branches check each motion's reply.
- **Thinking costs no steps.** While the model thinks, the policy answers `{"wait": true}` and the client asks
  again without stepping the simulation.
- **`robo`**, about fifteen calls (v1.2):

  | Group | Calls |
  | --- | --- |
  | Reading | `task`, `state`, `show`, `image`, `history`, `camera_info` |
  | Geometry | `project`, `back_project`, `triangulate` |
  | Perception | `segment`, `locate` (SAM 3 masks; size and position from the visual hull of two or more views) |
  | Motion | `move_to`, `can_reach`, `set_gripper`, `home`, `wait` |
  | Other | `help`, `give_up` |

- **Motion is checked before it runs.** Every move is solved in joint space along its path first, so an
  unreachable target is refused without spending a step.
- **Enforced by a test.** `tests/test_agent.py::test_only_the_environments_description_depends_on_the_task` checks
  the system text and every `robo.help` text against the task names and a list of task-traceable words.

## Quick start

Copy the adapter into an XPolicyLab checkout inside a RoboDojo workspace:

```bash
cp -R policy/ActBridge_Agent <RoboDojo>/XPolicyLab/policy/
cd <RoboDojo>/XPolicyLab/policy/ActBridge_Agent
bash install.sh                 # conda envs: actbridge-agent (policy), actbridge-sam3 (SAM 3 service)
bash download_checkpoint.sh     # sam3.pt -> checkpoints/sam3/

export ACTBRIDGE_API_BASE_URL=<Responses API endpoint>   # POST {base}/responses
export ACTBRIDGE_API_KEY=<key>
bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 actbridge-agent <eval_env>
```

To check the wiring without a simulator, a model or a key:

```bash
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 actbridge-agent <eval_env>
```

Requirements: an RTX GPU with 24 GB for one evaluation at a time (Isaac Sim about 7.7 GB, SAM 3 about 6.5 GB), and
an OpenAI-style Responses API that serves the planning model with function tools and image inputs. No endpoint or
key is stored in the repository. Installation details, every configuration key and the adapter's notes are in
[`policy/ActBridge_Agent/README.md`](policy/ActBridge_Agent/README.md).

The CPU tests need neither XPolicyLab nor a model:

```bash
cd policy/ActBridge_Agent && uv run pytest -q
```

## Repository layout

```text
policy/ActBridge_Agent/          the XPolicyLab policy adapter; copy into XPolicyLab/policy/
├── model.py, deploy.py, deploy.yml, eval.sh, install.sh, ...
├── src/actbridge_robodojo/      RoboDojo layer: system text assembly, opening message, budgets
├── actbridge/                   device layer: device card, kinematics, motion primitives, perception,
│                                the code-agent runtime (step bridge, sandbox, robo)
├── docs/agent_submission.md     what the model reads, its tools and memory, what we disclose
└── docs/development_log.md      versions, the submitted run, packaging changes
results/v4.3.1-s0/               RoboDojo's summarize output of the submitted self-test
paper/actbridge_agent.pdf        the paper (preprint)
```

## Open development and evaluation logs

The archive attached to the [v1.0 release](https://github.com/yaowu-ai/actbridge-robodojo-submission/releases/tag/v1.0)
(`actbridge-agent-logs-v4.3.1-s0.tar.xz`, 19 MB) holds what section 5 of the protocol asks for:

- the complete record of the submitted run: RoboDojo's result file and the agent's trace for each of the 1,700
  episodes (every cell the model wrote, its output, every executed motion, every failed model request);
- the development ledger from the first version of this runtime onward, with every paired A/B, including the
  versions that used per-task knowledge and the changes that were rejected;
- per-episode tables and the scripts that produce the paper's figures and tables.

Identifiers of our model gateway are redacted in the logs; nothing else is edited.

## Development history, in brief

Earlier internal versions (2.0 to 4.2, October and early November 2026) used per-task notes and programs, which
the committee's earlier answers allowed. After the rules of 14 November, version 4.3 removed them, and version
4.3.1 also withdrew every general-looking skill that had first been built while working on one or two evaluation
tasks (`pour`, `slide`, `insert` and others). What remained in v1.0 was developed and measured in comparisons
pooled over many tasks on the public layouts of seeds 0 and 1. v1.0 is internal version 4.3.2 packaged for XPolicyLab.
The committee's code review of 8 December found two things that do not conform: the agent read the episode's step
limit, and pooled rollouts on the layouts had been used to tune it. v1.1 removed the first and v1.2 the second; v1.3 measured the hand-set motion constants in our own scene. The
[review notes](policy/ActBridge_Agent/docs/agent_submission.md) state all of this in detail.

## Paper

*ActBridge Agent: Task-Agnostic Code-as-Action for Bimanual Manipulation.* Honggang Jiang\*, Wen Tian, Zhihao Xu, Wenzhuo Xue, Hongru Hua, Yanjian Zou, Donghai Shi. Yaowu Tech · DeepSense. (\* project lead and core contributor)
[PDF](paper/actbridge_agent.pdf) (preprint, 24 pages); the arXiv link will be added here.

## License and acknowledgements

Apache-2.0 (`LICENSE`, `NOTICE`). The agent follows the code-as-action design of
[PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) as a separate implementation: no PyRUA-Lean code or text
is included. SAM 3 is used as released, under its own license. `eval.sh`, `setup_eval_env_client.sh` and
`__init__.py` come from XPolicyLab's `demo_policy`. Thanks to the RoboDojo committee for the benchmark and the
Agent Track protocol.

## Team

Honggang Jiang (project lead and core contributor), Wen Tian, Zhihao Xu, Wenzhuo Xue, Hongru Hua, Yanjian Zou and
Donghai Shi, all at
Yaowu Tech · DeepSense. Contact: jianghonggang@yaowutech.com
