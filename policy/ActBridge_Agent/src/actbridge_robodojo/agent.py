"""The actbridge code agent on RoboDojo: the model writes Python against `robo`.

The device side (bridge, driver, `robo`, sandbox, turn loop) is `actbridge.agent`; this module adds what is
RoboDojo's: how an episode runs, and the task's official detailed description as the environment hands it out
with the first observation (`extra_info.detailed_instruction`; the only task-dependent text the Agent Track Rules
of 2026-11-14 allow). Nothing here is looked up by task name. Each
episode writes `<trace-dir>/<model>/calls.jsonl` (one record per cell or reply) and `episodes.jsonl`.

XPolicyLab's policy server serves it through `policy/ActBridge_Agent/model.py`; `main` here is a standalone
WebSocket server speaking the same protocol, for local runs without XPolicyLab's server.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
from pathlib import Path
from typing import Any

from actbridge.agent.bridge import StepBridge
from actbridge.agent.knowledge import device_knowledge
from actbridge.agent.policy import CodeAgentPolicy
from actbridge.agent.robo import Robo
from actbridge.agent.runtime import AgentConfig, CodeAgent
from actbridge.device.card import DeviceCard
from actbridge.device.robodojo import RoboDojoObs
from actbridge.llm.gateway import HttpGatewayClient, image_part, text_part
from actbridge.perception.sam3_masks import HttpSegmenter, Sam3Segmenter
from actbridge.perception.segment import ColorSegmenter, Segmenter
from actbridge.server.ws import serve_policy
from actbridge.trace import JsonlTrace
from actbridge_robodojo.version import VERSION

DEVICE = "robodojo_dual_x5"
MODELS = ("gpt-6-luna", "gpt-5.6-luna", "gpt-6-sol", "gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-sol", "gemini-3.8-flash",
          "gemini-4-argon")

# The same for every task, and nothing the task descriptions do not say themselves: how an episode runs. It holds
# no judging condition. (PyRUA-Lean's leaderboard entry was marked non-conforming for return-to-origin tolerances
# and gripper thresholds in its general operating document; RoboDojo Agent Track Rules of 2026-11-14, section 1.)
BENCHMARK_RULES = """# How an episode runs
- The official task description below the instruction says what must be done and in what state to finish. Follow
  it exactly, including the final state it asks for (for most tasks: both grippers fully open and both arms back
  at their start poses, `robo.home("both")`).
- The episode ends by itself when the benchmark finds the task done, or when its step budget runs out. You never
  declare success.
"""


def detail_description(first: dict[str, Any]) -> str | None:
    """The official detailed description of this episode's task (its description and scoring milestones), word for
    word as the environment supplies it in the observation. None when the environment gives none."""
    text = RoboDojoObs(first).detailed_instruction
    return text or None


def instructions(card: DeviceCard) -> str:
    return "\n\n".join([device_knowledge(card), BENCHMARK_RULES])


def opening(robo: Robo, detail: str | None = None) -> list[dict[str, Any]]:
    obs = robo.driver.obs()
    lines = [f"Task: {obs.instruction}"]
    if detail:
        lines += ["", "Official task description:", detail, ""]
    if robo.segmenter is not None and not getattr(robo.segmenter, "takes_text", True):
        lines.append("Segmentation here takes no phrases: find objects in the images yourself and pass a pixel inside "
                     "them, `robo.locate(point=(row, col), camera=...)`.")
    lines.append("This is the scene now (cam_head). Start by measuring what you need.")
    content = [text_part("\n".join(lines))]
    head = obs.images().get("cam_head")
    if head is not None:
        content.append(image_part(head))
    return content


class Factory:
    def __init__(self, model: str, card: DeviceCard, trace_dir: Path, config: AgentConfig,
                 segmenter: Segmenter | None, detail: bool = True, task_name: str = ""):
        self.model, self.card, self.config, self.detail = model, card, config, detail
        self.task_name = task_name  # XPolicyLab's run setting, for the traces only
        self.segmenter = segmenter
        out = trace_dir / model.replace(".", "_").replace("-", "_")  # the safe name the other policies trace under
        self.calls, self.episodes = JsonlTrace(out / "calls.jsonl"), JsonlTrace(out / "episodes.jsonl")

    def __call__(self, bridge: StepBridge, first: dict[str, Any]) -> CodeAgent:
        # The task's name is written to the traces only: no text or code is chosen by it.
        tags = {"version": VERSION, "task_name": self.task_name or str(first.get("task_name") or ""),
                "layout_id": first.get("layout_id")}

        def log(phase: str, **details: Any) -> None:
            if phase == "robo":
                self.calls.write(event="motion", **tags, **details)

        detail = detail_description(first) if self.detail else None
        if self.detail and detail is None:
            raise RuntimeError("the environment supplied no detailed task description (extra_info.detailed_instruction): "
                               "update the RoboDojo checkout, or pass --no-detail")
        robo = Robo(self.card, bridge, self.segmenter, log)
        agent = CodeAgent(HttpGatewayClient(self.model), robo, instructions(self.card), opening(robo, detail), self.config,
                          lambda record: self.calls.write(**tags, **record))
        self.episodes.write(event="start", **tags, model=self.model, detail=self.detail, detail_chars=len(detail or ""),
                            instruction=RoboDojoObs(first).instruction)
        return agent


def segmenter_from(spec: str | None) -> Segmenter | None:
    """The `--segmenter` choice: 'color', a SAM 3 service URL, a SAM 3 checkpoint path, or none."""
    if spec == "color":
        return ColorSegmenter()
    if spec and spec.startswith("http"):
        return HttpSegmenter(spec)
    if spec:
        segmenter = Sam3Segmenter(spec)
        segmenter.load()  # before listening: the first episode must not wait minutes for it
        return segmenter
    return None


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Serve the actbridge code agent to RoboDojo over WebSocket")
    result.add_argument("--model", choices=MODELS, required=True)
    result.add_argument("--host", default="127.0.0.1")
    result.add_argument("--port", type=int, default=19001)
    result.add_argument("--card", type=Path, help=f"device card YAML (default: built-in {DEVICE})")
    result.add_argument("--trace-dir", type=Path, default=Path("comparison_results"))
    result.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
    result.add_argument("--max-turns", type=int, default=AgentConfig.max_turns,
                        help="model turns per episode before it ends (default: none; the step budget ends it)")
    result.add_argument("--budget-s", type=float, default=AgentConfig.budget_s, help="wall time per episode (s)")
    result.add_argument("--detail", action=argparse.BooleanOptionalAction, default=True,
                        help="give the task's official detailed description from the environment (the only "
                             "task-dependent text the Agent Track Rules allow)")
    result.add_argument("--segmenter", default=os.environ.get("ACTBRIDGE_SEGMENTER"),
                        help="'color' (no model: colour regions around a pointed pixel), a SAM 3 service URL "
                             "(actbridge/perception/sam3_masks.py), or a SAM 3 checkpoint path to run it in this process; "
                             "without one, locate and segment are unavailable")
    result.add_argument("--poll", type=float, default=20.0, help="longest get_action wait before answering 'wait' (s)")
    result.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return result


def main() -> None:
    args = parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")
    card = DeviceCard.load(args.card) if args.card else DeviceCard.builtin(DEVICE)
    segmenter = segmenter_from(args.segmenter)
    factory = Factory(args.model, card, args.trace_dir, AgentConfig(effort=args.effort, max_turns=args.max_turns, budget_s=args.budget_s),
                      segmenter, args.detail)
    policy = CodeAgentPolicy(factory, poll_s=args.poll, on_end=lambda summary: factory.episodes.write(durable=True, event="end", version=VERSION, **summary))

    def stop(signum: int, frame: Any) -> None:
        # The runner stops the server with SIGTERM once the client has exited: the last episode has no reset
        # after it, so its end record is written here.
        policy.shutdown()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    try:
        asyncio.run(serve_policy(policy, args.host, args.port, server_name="robodojo_actbridge_code"))
    except KeyboardInterrupt:
        policy.shutdown()


if __name__ == "__main__":
    main()
