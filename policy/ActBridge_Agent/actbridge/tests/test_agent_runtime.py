"""The code agent's turn loop and policy wrapper, with a scripted model on the kinematic dual X5."""

from __future__ import annotations

import json

import numpy as np

from actbridge.agent.bridge import StepBridge
from actbridge.agent.policy import CodeAgentPolicy
from actbridge.agent.robo import Robo
from actbridge.agent.runtime import IMAGE_DROPPED, OUTPUT_CUT, AgentConfig, CodeAgent
from actbridge.errors import GatewayRejected
from agent_fake import CARD, JointDevice


class ScriptedModel:
    """Answers each turn with the next cell of `cells` (a str), or with plain text (a dict {"text": ...})."""

    def __init__(self, cells):
        self.cells, self.seen = list(cells), []

    def respond(self, items, tools, effort="medium", max_output_tokens=8192, instructions=None):
        self.seen.append(list(items))
        step = self.cells.pop(0) if self.cells else {"text": "nothing left"}
        if isinstance(step, dict):
            return {"output": [{"type": "message", "content": [{"type": "output_text", "text": step["text"]}]}],
                    "usage": {"input_tokens": 10, "output_tokens": 1}}
        return {"output": [{"type": "function_call", "call_id": f"c{len(self.seen)}", "name": "run_python",
                            "arguments": json.dumps({"code": step})}], "usage": {"input_tokens": 10, "output_tokens": 5}}


def _agent(model, device, records, **config):
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge)
    return CodeAgent(model, robo, "instructions", [{"type": "input_text", "text": robo.task}],
                     AgentConfig(**config), records.append)


def test_cells_run_against_robo_and_their_output_returns_to_the_model():
    device, records = JointDevice(), []
    model = ScriptedModel([
        "s = robo.state()\nprint(round(s['right']['pitch']))",
        f"r = robo.move_to('right', [0.2, -0.05, {CARD.table.z + 0.12}])\nr['ok']",
        "undefined_name",
    ])
    agent = _agent(model, device, records, nudges=0)
    assert agent.run() == "nudges_spent"
    outputs = [item["output"] for item in agent.items if item.get("type") == "function_call_output"]
    assert outputs[0].startswith("0\n") and "True" in outputs[1] and "NameError" in outputs[2]
    assert records[1]["steps"] > 0 and device.steps == records[1]["steps"]
    assert agent.usage["input_tokens"] == 40


def test_text_replies_are_nudged():
    device, records = JointDevice(), []
    agent = _agent(ScriptedModel([{"text": "thinking"}, "robo.wait(2)"]), device, records, nudges=1)
    assert agent.run() == "nudges_spent"
    assert any(item.get("role") == "user" and "still running" in item["content"][0]["text"] for item in agent.items)
    assert device.steps == 2


def test_only_the_latest_images_keep_their_pixels_after_a_batch():
    device, records = JointDevice(), []
    agent = _agent(ScriptedModel([]), device, records, keep_images=2, drop_batch=1)
    image = {"type": "input_image", "image_url": "data:"}
    agent.items += [{"role": "user", "content": [image]} for _ in range(3)]
    agent._drop_old_images()  # makes room for one more
    kept = [any(p.get("type") == "input_image" for p in item["content"]) for item in agent.items[1:]]
    assert kept == [False, False, True]


def test_the_policy_runs_an_episode_until_the_agent_ends_it():
    device = JointDevice(step_lim=4)  # give_up needs three quarters of the budget spent
    summaries = []

    def factory(bridge, first):
        robo = Robo(CARD, bridge)
        return CodeAgent(ScriptedModel(["robo.wait(3)", "robo.give_up(sure=True)"]), robo, "", [], AgentConfig())

    policy = CodeAgentPolicy(factory, poll_s=1.0, on_end=summaries.append)
    policy.reset()
    played = 0
    for _ in range(50):
        policy.update_obs(device.obs())
        actions = policy.get_action()
        if isinstance(actions, dict):
            continue
        if not actions:
            break
        for action in actions:
            device.apply(action)
            played += 1
    assert played == 3
    policy.reset()
    assert summaries and summaries[0]["ended"] == "gave_up"
    np.testing.assert_allclose(device.joints["left"], 0.0)


class StuckModel:
    """A model call that does not return until released (the agent thread is busy when the episode ends)."""

    def __init__(self):
        import threading

        self.release = threading.Event()

    def respond(self, items, tools, effort="medium", max_output_tokens=8192, instructions=None):
        self.release.wait(5)
        return {"output": [{"type": "function_call", "call_id": "x", "name": "run_python",
                            "arguments": json.dumps({"code": "robo.wait(1)"})}]}


def _stuck_policy(summaries):
    model = StuckModel()

    def factory(bridge, first):
        return CodeAgent(model, Robo(CARD, bridge), "", [], AgentConfig())

    return CodeAgentPolicy(factory, poll_s=0.05, join_s=0.05, on_end=summaries.append), model


def test_the_last_episode_gets_its_record_when_the_server_stops():
    device, summaries = JointDevice(), []
    policy, model = _stuck_policy(summaries)
    policy.update_obs(device.obs())
    assert policy.get_action() == {"wait": True}
    policy.shutdown()  # SIGTERM after the client exited: no reset comes
    assert len(summaries) == 1 and summaries[0]["ended"] == "episode_over" and summaries[0]["agent_running"]
    model.release.set()
    policy.current.thread.join(2)
    assert len(summaries) == 1  # the thread's own end does not write a second record


def test_a_reset_while_the_model_thinks_writes_one_record_per_episode():
    device, summaries = JointDevice(), []
    policy, model = _stuck_policy(summaries)
    for _ in range(2):
        policy.update_obs(device.obs())
        policy.get_action()
        policy.reset()
    model.release.set()
    import time

    time.sleep(0.3)
    assert [s["episode"] for s in summaries] == [1, 2]


def test_history_is_rewritten_only_in_batches():
    device, records = JointDevice(), []
    agent = _agent(ScriptedModel([]), device, records, keep_images=2, drop_batch=3)
    image = {"type": "input_image", "image_url": "data:"}
    agent.items += [{"role": "user", "content": [image]} for _ in range(4)]
    before = json.dumps(agent.items)
    agent._drop_old_images()  # 4 < 2 + 3: the prefix stays byte for byte (the prompt cache holds)
    assert json.dumps(agent.items) == before
    agent.items.append({"role": "user", "content": [image]})
    agent._drop_old_images()
    kept = [any(p.get("type") == "input_image" for p in item["content"]) for item in agent.items[1:]]
    assert kept == [False, False, False, False, True]


def test_without_a_turn_cap_the_episode_runs_until_the_device_ends_it():
    device, records = JointDevice(step_lim=40), []
    agent = _agent(ScriptedModel(["robo.wait(3)"] * 30), device, records)  # 30 turns, more than enough steps
    assert agent.run() == "episode_over" and device.steps == 40


def test_robo_help_gives_a_calls_description():
    device, records = JointDevice(), []
    agent = _agent(ScriptedModel([]), device, records)
    assert "angle left out keeps its" in agent.robo.help("move_to")
    assert "move_to:" in agent.robo.help()


class RefusingModel(ScriptedModel):
    """Refuses every request while it carries image pixels or more than one output longer than 300 characters."""

    def respond(self, items, tools, effort="medium", max_output_tokens=8192, instructions=None):
        heavy = any(p.get("type") == "input_image" for item in items if isinstance(item.get("content"), list)
                    for p in item["content"]) or sum(len(item.get("output", "")) > 300 for item in items) > 1
        if heavy:
            self.refusals = getattr(self, "refusals", 0) + 1
            raise GatewayRejected("Responses API HTTP 400: Upstream rejected the request", 400, {})
        return super().respond(items, tools, effort, max_output_tokens, instructions)


def test_repeated_refusals_send_less_until_the_gateway_takes_it():
    device, records = JointDevice(), []
    model = RefusingModel(["robo.wait(2)"])
    agent = _agent(model, device, records, nudges=0, shrink_after=2, retry_s=0.0)
    image = {"type": "input_image", "image_url": "data:"}
    agent.items += [{"role": "user", "content": [image]},
                    *({"type": "function_call_output", "call_id": f"x{i}", "output": "y" * 1000} for i in range(6))]
    assert agent.run() == "nudges_spent"
    assert model.refusals == 6 and device.steps == 2
    recovered = [r for r in records if r.get("event") == "rejection_recovered"]
    assert recovered and recovered[0]["level"] == 3 and recovered[0]["refused"] == 6
    assert agent.items[1]["content"][0]["text"] == IMAGE_DROPPED
    assert all(item["output"].endswith(OUTPUT_CUT) for item in agent.items[2:7]) and len(agent.items[7]["output"]) == 1000


def test_a_cell_that_only_computes_is_stopped_and_the_episode_goes_on():
    device, records = JointDevice(), []
    model = ScriptedModel(["kept = 7\nwhile True:\n    try:\n        x = sum(range(1000))\n    except Exception:\n        pass",
                           "print(kept)\nrobo.wait(3)"])
    agent = _agent(model, device, records, nudges=0, cell_compute_s=0.3)
    assert agent.run() == "nudges_spent"
    outputs = [item["output"] for item in agent.items if item.get("type") == "function_call_output"]
    assert "stopped: this cell computed" in outputs[0] and outputs[1].startswith("7\n")  # names survive, the next cell runs
    assert "stopped" in records[0]["error"] and records[1]["error"] is None and device.steps == 3


def test_waiting_for_the_device_is_not_the_cells_computing_time():
    import time

    class SlowDevice(JointDevice):  # each step takes longer than the cell's whole computing allowance
        def obs(self):
            time.sleep(0.05)
            return super().obs()

    device, records = SlowDevice(), []
    agent = _agent(ScriptedModel(["robo.wait(20)\nprint('done')"]), device, records, nudges=0, cell_compute_s=0.4)
    assert agent.run() == "nudges_spent"
    assert records[0]["error"] is None and records[0]["steps"] == 20 and "done" in records[0]["output"]
