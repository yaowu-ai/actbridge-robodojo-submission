"""actbridge_robodojo.agent: the code agent's RoboDojo layer on the kinematic X5."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from actbridge.agent.bridge import StepBridge
from actbridge.agent.robo import Robo
from actbridge.agent.runtime import AgentConfig
from actbridge_robodojo import agent as agent_code

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actbridge" / "tests"))
from agent_fake import CARD, JointDevice  # noqa: E402

# RoboDojo's 42 tasks: none may be named in the model's text or chosen on in code.
TASK_NAMES = (
    "stack_bowls", "push_T", "pack_objects_into_box", "fold_clothes", "hang_mugs", "sweep_blocks", "pour_liquid_into_cup",
    "make_toast", "arrange_largest_number", "sort_nesting_dolls_by_size", "store_laptop_and_headphones", "stack_blocks",
    "cover_blocks", "match_and_pick_from_conveyor", "swap_blocks", "swap_T", "press_by_number", "imitate_sorting_sequence",
    "fasten_screws", "plug_in_charger", "insert_tubes", "pour_balls_into_vase", "play_Xylophone", "deposit_coin",
    "insert_key", "build_tower", "fill_pen_holder", "classify_objects", "put_bottles_into_dustbin", "play_tic_tac_toe",
    "fill_egg_holder", "organize_table", "make_kong", "play_stacking_toy", "align_blocks", "general_pickup",
    "solve_equation", "stack_blocks_by_language", "classify_objects_by_language", "pick_from_conveyor_by_image",
    "store_tools_in_toolbox", "pour_by_language",
)

DETAIL = "## Description\n\nDo the thing, then return both arms.\n\n## Scoring\n\n- **0 points:** nothing done."
OFFICIAL = {"extra_info": {"detailed_instruction": DETAIL}}  # what the environment adds to every observation


class OneCellModel:
    def __init__(self, *args, **kwargs):
        self.turns = 0

    def respond(self, items, tools, effort="medium", max_output_tokens=8192, instructions=None):
        self.turns += 1
        OneCellModel.instructions = instructions
        code = "robo.wait(3)" if self.turns == 1 else "robo.give_up()"
        return {"output": [{"type": "function_call", "call_id": str(self.turns), "name": "run_python",
                            "arguments": json.dumps({"code": code})}], "usage": {"input_tokens": 1}}


def test_the_factory_builds_an_episode_that_traces_its_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_code, "HttpGatewayClient", OneCellModel)
    factory = agent_code.Factory("gpt-6.1-sol", CARD, tmp_path, AgentConfig(), segmenter=None)
    device, bridge = JointDevice(instruction="Fasten the nuts."), StepBridge(poll_s=1.0)
    first = {**device.obs(), **OFFICIAL, "task_name": "fasten_screws"}
    device.start(bridge)
    agent = factory(bridge, first)
    assert agent.run() == "gave_up"
    assert "How an episode runs" in OneCellModel.instructions and "robo.move_to" in OneCellModel.instructions
    calls = [json.loads(line) for line in (tmp_path / "gpt_6_1_sol" / "calls.jsonl").read_text().splitlines()]
    cells = [c for c in calls if "cell" in c]
    assert [c["code"] for c in cells] == ["robo.wait(3)", "robo.give_up()"]
    assert all(c["task_name"] == "fasten_screws" and c["version"] for c in cells)
    assert any(c.get("event") == "motion" and c["primitive"] == "hold_still" for c in calls)
    start = json.loads((tmp_path / "gpt_6_1_sol" / "episodes.jsonl").read_text().splitlines()[0])
    assert start["detail"] and start["detail_chars"] == len(DETAIL) and start["instruction"] == "Fasten the nuts."


def test_without_a_model_the_opening_tells_the_agent_to_point(tmp_path, monkeypatch):
    from actbridge.perception.segment import ColorSegmenter

    monkeypatch.setattr(agent_code, "HttpGatewayClient", OneCellModel)
    factory = agent_code.Factory("gpt-6.1-sol", CARD, tmp_path, AgentConfig(), segmenter=ColorSegmenter())
    device, bridge = JointDevice(), StepBridge(poll_s=1.0)
    device.start(bridge)
    agent = factory(bridge, {**device.obs(), **OFFICIAL, "task_name": "stack_blocks"})
    assert "takes no phrases" in agent.items[0]["content"][0]["text"]
    bridge.close()


def test_sigterm_writes_the_running_episodes_end_record(tmp_path):
    import os
    import signal
    import socket
    import subprocess
    import time

    from websockets.sync.client import connect

    from actbridge.server.ws import decode_frame, encode_frame

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # A gateway nobody listens on: the episode's model calls fail and are retried, so the agent is busy.
    env = {**os.environ, "YW_GATEWAY_BASE_URL": "http://127.0.0.1:9", "YW_GATEWAY_API_KEY": "test"}
    server = subprocess.Popen([sys.executable, "-m", "actbridge_robodojo.agent", "--model", "gpt-6.1-sol",
                               "--port", str(port), "--trace-dir", str(tmp_path), "--poll", "0.2"],
                              cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):  # up to 30 s: the server's imports are slow while the rest of the suite runs
            try:
                ws = connect(f"ws://127.0.0.1:{port}", max_size=None)
                break
            except OSError:
                time.sleep(0.1)
        call = lambda frame: decode_frame(ws.send(encode_frame(frame)) or ws.recv())  # noqa: E731
        call({"message_type": "reset", "message_id": "r"})
        obs = {**JointDevice().obs(), **OFFICIAL, "task_name": "stack_blocks", "layout_id": 3}
        call({"message_type": "call", "message_id": "u", "payload": {"func_name": "update_obs", "obs": obs}})
        reply = call({"message_type": "call", "message_id": "g", "payload": {"func_name": "get_action"}})
        assert reply["payload"]["result"] == {"wait": True}
        ws.close()
        server.send_signal(signal.SIGTERM)
        server.wait(10)
    finally:
        server.kill()
    records = [json.loads(line) for line in (tmp_path / "gpt_6_1_sol" / "episodes.jsonl").read_text().splitlines()]
    assert [r["event"] for r in records] == ["start", "end"]
    assert records[1]["ended"] == "episode_over" and records[1]["layout_id"] == 3 and records[1]["version"]


def test_the_description_is_the_environments_own_text_and_a_run_without_it_stops(tmp_path, monkeypatch):
    assert agent_code.detail_description({**JointDevice().obs(), **OFFICIAL}) == DETAIL
    assert agent_code.detail_description(JointDevice().obs()) is None
    monkeypatch.setattr(agent_code, "HttpGatewayClient", OneCellModel)
    factory = agent_code.Factory("gpt-6.1-sol", CARD, tmp_path, AgentConfig(), segmenter=None)
    device, bridge = JointDevice(), StepBridge(poll_s=1.0)
    device.start(bridge)
    with pytest.raises(RuntimeError, match="detailed task description"):
        factory(bridge, {**device.obs(), "task_name": "stack_blocks"})  # an old checkout: no official text
    agent = factory(bridge, {**device.obs(), **OFFICIAL, "task_name": "stack_blocks"})
    assert "Official task description:\n" + DETAIL in agent.items[0]["content"][0]["text"]
    bridge.close()


def test_the_model_is_told_no_step_limit_and_no_step_count():
    """Committee review (2026-12-08): no reasoning or gating on step_lim or on the steps left."""
    from actbridge.agent import runtime

    text = "\n".join([agent_code.instructions(CARD), runtime.NUDGE, runtime.CELL_STOPPED, runtime.RUN_PYTHON["description"]])
    for word in ("step_lim", "step limit", "step budget", "steps left", "steps are left", "budget", "{taken", "robo.steps"):
        assert word not in text.lower(), word
    device, bridge, records = JointDevice(step_lim=6), StepBridge(poll_s=1.0), []
    assert "step_lim" not in device.obs()
    device.start(bridge)
    model = OneCellModel()
    agent = runtime.CodeAgent(model, Robo(CARD, bridge), "", [], AgentConfig(), trace=records.append)
    assert agent.run() == "gave_up"
    outputs = [item["output"] for item in agent.items if item.get("type") == "function_call_output"]
    assert outputs[0] == "{'ok': True}"  # the cell's own value (what robo.wait returned) and no footer after it
    assert all("steps" not in out and "taken" not in out for out in outputs)
    assert [r["steps"] for r in records if "cell" in r][0] == 3  # the trace record still has the cell's steps


def test_only_the_environments_description_depends_on_the_task(tmp_path):
    """Agent Track Rules (2026-11-14): no per-task notes, no code or text chosen by task name."""
    import inspect

    args = agent_code.parser().parse_args(["--model", "gpt-6.1-sol"])
    assert args.detail and not any(hasattr(args, name) for name in ("notes", "programs", "scripted"))
    assert list(inspect.signature(agent_code.instructions).parameters) == ["card"]  # the system text takes no task
    text = agent_code.instructions(CARD)
    for word in ("0.8", "tolerance", "threshold", "20 deg", "0.15 m", "task notes", "robo.program"):  # no checker
        # condition in it, and nothing that points at per-task notes or programs
        assert word not in text, word
    names = list(TASK_NAMES)
    for name in names:  # no task is named in it
        assert name not in text, name
    device = JointDevice()
    bridge = StepBridge(poll_s=1.0)
    device.start(bridge)
    robo = Robo(CARD, bridge)
    calls = [n for n in dir(robo) if not n.startswith("_") and callable(getattr(robo, n))]
    # The skills withdrawn in 4.3.1 (each came out of work on one or two evaluation tasks) are gone, not hidden.
    for gone in ("pour", "grip_side", "measure_upright", "outline", "fit_outline", "slide", "touch", "insert", "program",
                 # v1.2: what came out of RoboDojo rollouts (committee review, 2026-12-08)
                 "park", "reach_options", "plan_grip", "turn_held"):
        assert gone not in calls and not hasattr(robo, gone) and f"robo.{gone}" not in text, gone
    # No experience told through one task's objects or scene, and no reference to our runs: the knowledge text and
    # every call's description speak of objects only by shape (thin, long, round, a container, an opening).
    marks = ("button", "coin", "mallet", "tile", "demonstrat", "peg tip", "holder", "basket", "rack", "liquid", "bottle",
             "vase", "balls", "partial progress", "scores", "probe", "ab7", "-full", "PyRUA", "task notes", "v4.",
             "working well", "wrist view", "hold_check", "grip low", "most tasks")
    for where, words in (("knowledge", text), *((call, robo.help(call)) for call in calls)):
        assert not any(name in words for name in names), where
        for mark in marks:
            assert mark.lower() not in words.lower(), (where, mark)
    # Nor does any module of the package name a task outside comments on where a measurement came from.
    source = Path(agent_code.__file__).read_text()
    assert "task_name" in source and not any(f'"{name}"' in source for name in names)
    bridge.close()


def test_no_source_file_cites_a_run_on_the_benchmarks_layouts():
    """Committee review (2026-12-08): nothing in the package is justified by a rollout on RoboDojo's layouts. The
    record of what earlier versions were built from is in docs/ only."""
    import re

    root = Path(agent_code.__file__).parents[2]
    files = [*root.glob("actbridge/src/**/*.py"), *root.glob("actbridge/src/**/*.md"), *root.glob("actbridge/src/**/*.yaml"),
             *root.glob("src/**/*.py"), root / "model.py", root / "deploy.py"]
    assert len(files) > 20
    cited = re.compile(r"agent_probe|\bv\d\.\d+-|full-sol|-ab\d|smoke|\d+ of \d+ |lessons")
    for path in files:
        if path.name == "version.py":  # names the run our submitted self-test came from
            continue
        found = cited.search(path.read_text())
        assert not found, (path.name, found.group(0))
