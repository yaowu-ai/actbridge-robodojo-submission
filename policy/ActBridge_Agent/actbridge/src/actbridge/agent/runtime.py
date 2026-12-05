"""The model's turn loop: it writes a cell of Python, the sandbox runs it against `robo`, the output goes back.

The conversation is kept here as Responses-API input items (the gateway stores nothing). Each turn the model
either calls `run_python` (one or more times) or answers in text; a text answer gets a nudge to keep acting,
up to `nudges` times, since the episode only ends when the benchmark judges it or its step budget runs out.
Images the code asked for with `robo.show` follow the cell's output as a user message. Once more than
`keep_images + drop_batch` image messages hold pixels, all but the latest `keep_images` are reduced to a note at
once: the gateway caches the conversation's unchanged prefix, so history is rewritten only every `drop_batch`
images instead of at every one (which made every turn a cache miss, ~1M uncached input tokens an episode).

A cell that computes for `cell_compute_s` without moving the device is stopped and told so (waiting for the
device does not count): cells have no other limit, and a search that does not end held an episode until its
runner gave up (v4.3.1-s0: finite cells of up to 42 minutes, and five units cut off after 45 minutes without a step).

The episode ends when the benchmark ends it (its step budget, or success), after `budget_s` of wall time, or
after `max_turns` turns when set. A turn cap alone ended v4.0-ab episodes with hundreds of steps unused.

A request the gateway refuses outright (HTTP 400 "Upstream rejected the request") was retried unchanged in v4.0-full
600+ times over 84 minutes while the arms stood still. Every `shrink_after` refusals in a row now send less: first
no image pixels at all, then older cell outputs cut short, then every output but the last.
"""

from __future__ import annotations

import ctypes
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from actbridge.agent.bridge import EpisodeOver
from actbridge.agent.robo import Robo
from actbridge.agent.sandbox import CellResult, Sandbox
from actbridge.errors import GatewayError, GatewayRejected
from actbridge.llm.gateway import image_part, text_part

LOGGER = logging.getLogger("actbridge.agent")

RUN_PYTHON = {
    "type": "function",
    "name": "run_python",
    "description": ("Run a cell of Python. Names persist between cells; `robo`, `np` and `math` are defined. print() "
                    "and a final expression are returned to you; robo.show(camera) attaches that camera's image."),
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "The Python cell."}},
                   "required": ["code"], "additionalProperties": False},
}
NUDGE = ("The episode is still running. Keep working toward the task with run_python: check the scene, act, and "
         "check again. The benchmark ends the episode itself once the task is done.")
IMAGE_DROPPED = "[an earlier image, no longer attached]"
OUTPUT_CUT = " [... cut short to keep the request small]"
SHRINK_LEVELS = 3
CELL_STOPPED = ("stopped: this cell computed for {seconds:.0f} s without moving the device (a loop that does not end, or a "
                "search over too many candidates). Names defined before it stopped are kept. Do the work in smaller "
                "pieces: fewer candidates per cell, a coarser grid first.")


class CellTimeout(BaseException):
    """Raised inside the agent thread when a cell computes too long; not an Exception, so the cell's own
    `except Exception` does not swallow it."""


class Client(Protocol):
    def respond(self, items: list[dict[str, Any]], tools: list[dict[str, Any]], effort: str = ...,
                max_output_tokens: int = ..., instructions: str | None = ...) -> dict[str, Any]: ...


@dataclass
class AgentConfig:
    effort: str = "medium"
    max_output_tokens: int = 8192
    max_turns: int | None = None
    budget_s: float = 5400.0
    nudges: int = 20
    keep_images: int = 3
    drop_batch: int = 6
    shrink_after: int = 3
    retry_s: float = 5.0
    cell_compute_s: float = 600.0  # a cell computing this long without a device step is stopped


class CodeAgent:
    def __init__(self, client: Client, robo: Robo, instructions: str, opening: list[dict[str, Any]],
                 config: AgentConfig | None = None, trace: Callable[[dict[str, Any]], None] = lambda record: None,
                 names: dict[str, Any] | None = None):
        import math

        import numpy as np

        self.client, self.robo, self.instructions = client, robo, instructions
        self.config = config or AgentConfig()
        self.trace = trace
        self.items: list[dict[str, Any]] = [{"role": "user", "content": opening}]
        self.sandbox = Sandbox({"robo": robo, "np": np, "math": math, **(names or {})}, passthrough=(EpisodeOver,))
        self.cells = 0
        self.usage: dict[str, int] = {}

    def run(self) -> str:
        """Run turns until the episode ends; returns why it stopped."""
        nudges = refused = level = 0
        deadline = time.monotonic() + self.config.budget_s
        turn = -1
        while True:
            turn += 1
            if self.config.max_turns is not None and turn >= self.config.max_turns:
                return "turns_spent"
            if time.monotonic() > deadline:
                return "time_spent"
            try:
                response = self.client.respond(self.items, [RUN_PYTHON], self.config.effort,
                                               self.config.max_output_tokens, self.instructions)
            except GatewayRejected as exc:
                refused += 1
                if refused % self.config.shrink_after == 0 and level < SHRINK_LEVELS:
                    level += 1
                    self._shrink(level)
                self.trace({"turn": turn, "event": "gateway_error", "error": str(exc)[:500], "refused": refused,
                            "level": level})
                time.sleep(self.config.retry_s)
                continue
            except GatewayError as exc:
                self.trace({"turn": turn, "event": "gateway_error", "error": str(exc)[:500]})
                time.sleep(self.config.retry_s)
                continue
            if refused:
                self.trace({"turn": turn, "event": "rejection_recovered", "refused": refused, "level": level})
                refused = 0
            self._add_usage(response.get("usage") or {})
            output = [item for item in response.get("output", []) if item.get("type") in {"message", "function_call"}]
            self.items += [_replayable(item) for item in output]
            calls = [item for item in output if item.get("type") == "function_call"]
            if not calls:
                text = " ".join(part.get("text", "") for item in output for part in item.get("content", []))
                self.trace({"turn": turn, "event": "text", "text": text[:2000]})
                if nudges >= self.config.nudges:
                    return "nudges_spent"
                nudges += 1
                self.items.append({"role": "user", "content": [text_part(NUDGE)]})
                continue
            for call in calls:
                try:
                    self._run_call(turn, call)
                except EpisodeOver:
                    # After give_up the device may close the episode before the cell's footer is read.
                    return "gave_up" if self.robo.finished else "episode_over"
            if self.robo.finished:
                return "gave_up"

    def _run_call(self, turn: int, call: dict[str, Any]) -> None:
        try:
            code = json.loads(call.get("arguments") or "{}").get("code", "")
        except json.JSONDecodeError:
            code = ""
        self.cells += 1
        self.robo.shown.clear()
        before, started = self.robo.driver.steps, time.monotonic()
        if code:
            try:
                result = self._run_cell(code)
            except EpisodeOver:
                # The episode ended inside this cell (its budget, or the task was done): keep the cell in the trace.
                # v4.3-conf: the pour that ran out of budget was missing from every trace, so it looked uncalled.
                self.trace({"turn": turn, "cell": self.cells, "code": code, "output": self.sandbox._trim()[-4000:],
                            "error": None, "ended": "episode_over", "steps": self.robo.driver.steps - before,
                            "seconds": round(time.monotonic() - started, 2), "shown": []})
                raise
            output, error = result.output, result.error
        else:
            output, error = "", "run_python needs {\"code\": \"...\"}"
        steps = self.robo.driver.steps - before
        text = output + (f"\nError:\n{error}" if error else "") + f"\n[{self._footer(steps)}]"
        self.items.append({"type": "function_call_output", "call_id": call.get("call_id"), "output": text.strip()})
        if self.robo.shown:
            self._drop_old_images()
            parts = [text_part(f"Images from cell {self.cells}:")]
            for camera, image in self.robo.shown:
                parts += [text_part(camera), image_part(image)]
            self.items.append({"role": "user", "content": parts})
        self.trace({"turn": turn, "cell": self.cells, "code": code, "output": output[-4000:], "error": error,
                    "steps": steps, "seconds": round(time.monotonic() - started, 2),
                    "shown": [camera for camera, _ in self.robo.shown]})

    def _run_cell(self, code: str) -> CellResult:
        """Run the cell with a watch on its own computing time (`AgentConfig.cell_compute_s`)."""
        limit, bridge, agent_thread = self.config.cell_compute_s, self.robo.bridge, threading.get_ident()
        done = threading.Event()
        bridge.computing_since = time.monotonic()

        def watch() -> None:
            while not done.wait(min(1.0, limit / 4)):
                since = bridge.computing_since
                if since is not None and time.monotonic() - since > limit:
                    bridge.computing_since = time.monotonic()  # armed again, should the cell catch it and go on
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(agent_thread), ctypes.py_object(CellTimeout))

        watcher = threading.Thread(target=watch, daemon=True, name="cell-watch")
        watcher.start()
        try:
            try:
                return self.sandbox.run(code)
            finally:
                done.set()
                watcher.join()
                time.sleep(0)  # a stop raised as the cell ended arrives here, inside the handler below
        except CellTimeout:
            LOGGER.warning("cell %d stopped after %.0f s of computing without a device step", self.cells, limit)
            return CellResult(self.sandbox._trim(), CELL_STOPPED.format(seconds=limit))

    def _footer(self, steps: int) -> str:
        try:
            budget = self.robo.steps()
        except EpisodeOver:
            if self.robo.finished:  # after give_up the device may have closed the episode already: the cell still counts
                return f"{steps} steps"
            raise
        except Exception:  # noqa: BLE001 - the footer is a courtesy
            return f"{steps} steps"
        return f"{steps} steps in this cell; {budget['taken']} of {budget['limit']} taken"

    def _drop_old_images(self) -> None:
        """Before an image message is added: once `keep_images + drop_batch` messages hold pixels, keep them only
        in the latest `keep_images - 1` (the new one makes `keep_images`)."""
        holding = [item for item in self.items if item.get("role") == "user" and isinstance(item.get("content"), list)
                   and any(p.get("type") == "input_image" for p in item["content"])]
        if len(holding) < self.config.keep_images + self.config.drop_batch:
            return
        for item in holding[: len(holding) - (self.config.keep_images - 1)]:
            item["content"] = [p if p.get("type") != "input_image" else text_part(IMAGE_DROPPED) for p in item["content"]]

    def _shrink(self, level: int) -> None:
        """Send less after repeated refusals: level 1 drops every image's pixels, 2 cuts cell outputs older than
        the last 4 to 400 characters, 3 cuts every output but the last to 200."""
        for item in self.items:
            if item.get("role") == "user" and isinstance(item.get("content"), list):
                item["content"] = [p if p.get("type") != "input_image" else text_part(IMAGE_DROPPED) for p in item["content"]]
        if level < 2:
            return
        outputs = [item for item in self.items if item.get("type") == "function_call_output"]
        keep, limit = (4, 400) if level == 2 else (1, 200)
        for item in outputs[: max(len(outputs) - keep, 0)]:
            if len(item["output"]) > limit:
                item["output"] = item["output"][:limit] + OUTPUT_CUT

    def _add_usage(self, usage: dict[str, Any]) -> None:
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            if isinstance(usage.get(key), int):
                self.usage[key] = self.usage.get(key, 0) + usage[key]


def _replayable(item: dict[str, Any]) -> dict[str, Any]:
    """A reply item as it can be sent back as input (status and ids the gateway assigned are left out)."""
    if item.get("type") == "function_call":
        return {"type": "function_call", "call_id": item.get("call_id"), "name": item.get("name"),
                "arguments": item.get("arguments", "")}
    text = "".join(part.get("text", "") for part in item.get("content", []) if isinstance(part, dict))
    return {"role": "assistant", "content": text}
