"""model.py, the XPolicyLab adapter, on the kinematic X5: hold actions in the wiring check and after the agent stops."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actbridge" / "tests"))
from agent_fake import JointDevice  # noqa: E402

from actbridge_robodojo import agent as agent_code  # noqa: E402

OFFICIAL = {"extra_info": {"detailed_instruction": "## Description\n\nDo the thing."}}
CFG = {"policy_name": "ActBridge_Agent", "action_type": "joint", "eval_batch": False, "task_name": "fasten_screws",
       "model": "gpt-6.2-sol", "effort": "high", "poll_s": 1.0}


class GiveUpModel:
    """Waits 3 steps, then gives up."""

    def __init__(self, *args, **kwargs):
        self.turns = 0

    def respond(self, items, tools, effort="medium", max_output_tokens=8192, instructions=None):
        self.turns += 1
        code = "robo.wait(3)" if self.turns == 1 else "robo.give_up(sure=True)"
        return {"output": [{"type": "function_call", "call_id": str(self.turns), "name": "run_python",
                            "arguments": json.dumps({"code": code})}], "usage": {"input_tokens": 1}}


def _model(monkeypatch, tmp_path, **cfg):
    from ActBridge_Agent.model import Model

    monkeypatch.setenv("ACTBRIDGE_TRACE_DIR", str(tmp_path))
    return Model({**CFG, **cfg})


def test_the_wiring_check_holds_without_a_model(monkeypatch, tmp_path):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    model = _model(monkeypatch, tmp_path)
    obs = JointDevice().obs()
    obs["state"]["left_arm_joint_state"] = [0.1] * 6
    model.reset()
    model.update_obs(obs)
    chunk = model.get_action()
    assert len(chunk) == 2 and model.policy is None
    np.testing.assert_allclose(chunk[0]["left_arm_joint_state"], [0.1] * 6)
    assert set(chunk[0]) == {"left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state"}


def test_after_giving_up_the_arms_hold_until_the_episode_ends(monkeypatch, tmp_path):
    monkeypatch.delenv("EVAL_ENV_TYPE", raising=False)
    monkeypatch.setattr(agent_code, "HttpGatewayClient", GiveUpModel)
    model = _model(monkeypatch, tmp_path)
    device = JointDevice(step_lim=4)
    model.reset()
    played = 0
    for _ in range(200):
        model.update_obs({**device.obs(), **OFFICIAL})
        actions = model.get_action()
        if isinstance(actions, dict):
            assert actions == {"wait": True}
            continue
        if len(actions) == 20:  # the hold chunk
            break
        for action in actions:
            device.apply(action)
            played += 1
    else:
        pytest.fail("no hold chunk")
    assert played == 3
    joints = device.obs()["state"]["right_arm_joint_state"]
    assert all(np.allclose(a["right_arm_joint_state"], joints) for a in actions)
    model.on_trial_end()
    records = [json.loads(line) for line in (tmp_path / "gpt_6_2_sol" / "episodes.jsonl").read_text().splitlines()]
    assert [r["event"] for r in records] == ["start", "end"]
    assert records[1]["ended"] == "gave_up" and records[1]["task_name"] == "fasten_screws" and records[1]["steps"] == 3


def test_only_joint_actions_and_one_env(monkeypatch, tmp_path):
    monkeypatch.setenv("EVAL_ENV_TYPE", "debug")
    with pytest.raises(ValueError, match="joint"):
        _model(monkeypatch, tmp_path, action_type="ee")
    with pytest.raises(ValueError, match="eval_batch"):
        _model(monkeypatch, tmp_path, eval_batch=True)
