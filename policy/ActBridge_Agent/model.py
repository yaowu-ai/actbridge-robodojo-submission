"""XPolicyLab adapter of the actbridge code agent (RoboDojo Agent track).

Each episode runs one agent thread: a hosted language model writes Python against a small robot API (`robo`:
measure with the cameras and SAM 3 masks, move the arms, open and close the grippers), and every motion is sent
to RoboDojo as joint actions. The thread drives the robot synchronously; `StepBridge` turns that into this
class's `update_obs` / `get_action`. While the model is still thinking, `get_action` answers `{"wait": True}`
after at most `poll_s`, and `deploy.py` asks again without stepping the simulation.

When the agent stops before the benchmark ends the episode (it gave up, or its model-time budget ran out),
`get_action` holds both arms where they are until RoboDojo closes the episode. The adapter never writes to the
environment's success flag or reads any result.

The same text, tools and code serve every task. The only task-dependent text the model reads is the official
Detail Description, taken word for word from `obs["extra_info"]["detailed_instruction"]`. The task name from
XPolicyLab's run settings goes into the trace records only.

With `EVAL_ENV_TYPE=debug` (XPolicyLab's wiring check, no simulator) the adapter makes no model call and
answers hold actions, so the check needs neither an API key nor SAM 3.
"""

from __future__ import annotations

import atexit
import logging
import os
import signal
from pathlib import Path
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate

POLICY_DIR = Path(__file__).resolve().parent
ARMS = ("left", "right")
HOLD_STEPS = 20  # steps per hold chunk once the agent has stopped
DEBUG_HOLD_STEPS = 2


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        super().__init__()
        self.model_cfg = model_cfg
        action_type = model_cfg.get("action_type") or "joint"
        if action_type != "joint":
            raise ValueError(f"ActBridge_Agent sends joint actions only (action_type=joint), got {action_type!r}")
        if model_cfg.get("eval_batch"):
            raise ValueError("ActBridge_Agent runs one environment per policy server (eval_batch: false)")
        self.task_name = str(model_cfg.get("task_name") or "")
        self.debug = os.environ.get("EVAL_ENV_TYPE", "").lower() == "debug"
        self.last_obs: dict[str, Any] | None = None
        self.policy = None
        if self.debug:
            print("[ActBridge_Agent] EVAL_ENV_TYPE=debug: wiring check, hold actions, no model call")
            return
        self.policy = self._build_policy(model_cfg)
        atexit.register(self.policy.shutdown)  # the last episode's end record, when the server stops
        self._stop_on_sigterm()
        print(f"[ActBridge_Agent] model {self.factory.model}, effort {self.factory.config.effort}, "
              f"segmenter {self.segmenter_spec or 'none'}, traces under {self.trace_dir}")

    def _build_policy(self, cfg: dict[str, Any]):
        from actbridge.agent.policy import CodeAgentPolicy
        from actbridge.agent.runtime import AgentConfig
        from actbridge.device.card import DeviceCard

        from actbridge_robodojo.agent import DEVICE, Factory, segmenter_from
        from actbridge_robodojo.version import VERSION

        logging.basicConfig(level=getattr(logging, str(cfg.get("log_level") or "INFO").upper()),
                            format="%(asctime)s %(levelname)s %(message)s")
        model = os.environ.get("ACTBRIDGE_MODEL") or cfg.get("model") or "gpt-6.2-sol"
        effort = os.environ.get("ACTBRIDGE_EFFORT") or cfg.get("effort") or "high"
        trace_root = os.environ.get("ACTBRIDGE_TRACE_DIR") or cfg.get("trace_dir") or "runs"
        self.trace_dir = Path(trace_root) if Path(trace_root).is_absolute() else POLICY_DIR / trace_root
        self.segmenter_spec = os.environ.get("ACTBRIDGE_SEGMENTER") or cfg.get("segmenter")
        config = AgentConfig(effort=effort, budget_s=float(cfg.get("budget_s") or AgentConfig.budget_s))
        self.factory = Factory(model, DeviceCard.builtin(DEVICE), self.trace_dir, config,
                               segmenter_from(self.segmenter_spec), detail=True, task_name=self.task_name)
        task_name = self.task_name

        def on_end(summary: dict[str, Any]) -> None:
            self.factory.episodes.write(durable=True, event="end", version=VERSION,
                                        **{**summary, "task_name": summary.get("task_name") or task_name})

        return CodeAgentPolicy(self.factory, poll_s=float(cfg.get("poll_s") or 20.0), on_end=on_end)

    def _stop_on_sigterm(self) -> None:
        """eval.sh stops the server with SIGTERM once the client has exited. Write the running episode's end record
        first (atexit does not run on a signal), then terminate as the default handler would."""
        policy = self.policy

        def stop(signum: int, frame: Any) -> None:
            policy.shutdown()
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)

        try:
            signal.signal(signal.SIGTERM, stop)
        except ValueError:  # not in the main thread: atexit still writes the record on a normal exit
            pass

    # XPolicyLab interface ---------------------------------------------------------------------------

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.last_obs = obs
        if self.policy is not None:
            self.policy.update_obs(obs)

    def get_action(self) -> list[dict[str, Any]] | dict[str, Any]:
        if self.policy is None:
            return self._hold(DEBUG_HOLD_STEPS)
        result = self.policy.get_action()
        if isinstance(result, list) and not result:  # the agent has stopped: hold until RoboDojo ends the episode
            return self._hold(HOLD_STEPS)
        return result

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        raise NotImplementedError("ActBridge_Agent runs one environment per policy server (eval_batch: false)")

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[Any]:
        raise NotImplementedError("ActBridge_Agent runs one environment per policy server (eval_batch: false)")

    def reset(self) -> None:
        """A new episode: the previous one's agent is stopped and its end record written."""
        self.last_obs = None
        if self.policy is not None:
            self.policy.reset()

    def on_trial_end(self, result: Any = None) -> None:
        """The episode is over (the result is not read): stop its agent and write its record now."""
        if self.policy is not None:
            self.policy.reset()

    # Hold actions -----------------------------------------------------------------------------------

    def _hold(self, steps: int) -> list[dict[str, Any]]:
        """`steps` joint actions that keep both arms at their current joints and each gripper at the command the
        agent last gave it (its reading where it gave none)."""
        if self.last_obs is None:
            raise RuntimeError("get_action before any observation")
        state = self.last_obs.get("state") or {}
        commands = self._gripper_commands()
        action: dict[str, np.ndarray] = {}
        for arm in ARMS:
            joints = np.asarray(state[f"{arm}_arm_joint_state"], dtype=np.float64).reshape(-1)
            reading = np.asarray(state[f"{arm}_ee_joint_state"], dtype=np.float64).reshape(-1)
            gripper = np.full_like(reading, commands[arm]) if arm in commands else reading
            action[f"{arm}_arm_joint_state"] = joints
            action[f"{arm}_ee_joint_state"] = gripper
        return [{key: value.copy() for key, value in action.items()} for _ in range(steps)]

    def _gripper_commands(self) -> dict[str, float]:
        episode = getattr(self.policy, "current", None)
        agent = getattr(episode, "agent", None)
        if agent is None:
            return {}
        return dict(agent.robo.driver.commands)
