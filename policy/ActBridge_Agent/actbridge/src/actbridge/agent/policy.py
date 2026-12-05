"""The code agent as a policy the WebSocket server serves (`reset` / `update_obs` / `get_action`).

The first observation after a reset starts the episode's agent thread on a fresh `StepBridge`; later
observations and action requests go through that bridge. When the agent's run ends without the benchmark
having ended the episode (turns or nudges spent, give_up, a crash), the bridge is finished, so the next
`get_action` answers [] and the client ends the episode as failed instead of waiting forever.

Every episode gets exactly one end record (`on_end`). Normally the agent thread writes it when its run returns.
An episode can also end while the thread is still in a model call: at a reset the thread gets `join_s` to stop,
and after the last episode the server is stopped (`shutdown`, on SIGTERM) without any reset. Then the record is
written from what the agent has so far, marked `"ended": "episode_over"` with `"agent_running": True`.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from actbridge.agent.bridge import StepBridge
from actbridge.agent.runtime import CodeAgent

LOGGER = logging.getLogger("actbridge.agent")

#: Builds the episode's agent on its bridge from the first observation (the task layer decides prompt, notes
#: and programs from the task named there).
AgentFactory = Callable[[StepBridge, dict[str, Any]], CodeAgent]


@dataclass
class _Episode:
    number: int
    bridge: StepBridge
    first: dict[str, Any]
    thread: threading.Thread | None = None
    agent: CodeAgent | None = None
    written: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class CodeAgentPolicy:
    def __init__(self, factory: AgentFactory, poll_s: float = 20.0, join_s: float = 10.0,
                 on_end: Callable[[dict[str, Any]], None] = lambda summary: None):
        self.factory, self.poll_s, self.join_s, self.on_end = factory, poll_s, join_s, on_end
        self.current: _Episode | None = None
        self.episode = 0

    @property
    def bridge(self) -> StepBridge | None:
        return None if self.current is None else self.current.bridge

    def reset(self) -> None:
        self._end_current()
        self.current = None

    def shutdown(self) -> None:
        """The server is stopping: end the running episode and write its record now."""
        self._end_current(join_s=0.0)

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.current is None:
            self.episode += 1
            episode = _Episode(self.episode, StepBridge(self.poll_s), obs)
            episode.bridge.update_obs(obs)
            episode.thread = threading.Thread(target=self._run, args=(episode,), daemon=True, name=f"agent-{episode.number}")
            self.current = episode
            episode.thread.start()
        else:
            self.current.bridge.update_obs(obs)

    def get_action(self) -> list[dict[str, Any]] | dict[str, Any]:
        if self.current is None:
            return []
        return self.current.bridge.get_action()

    def _end_current(self, join_s: float | None = None) -> None:
        episode = self.current
        if episode is None:
            return
        episode.bridge.close()
        if episode.thread is not None:
            episode.thread.join(self.join_s if join_s is None else join_s)
            if episode.thread.is_alive():
                LOGGER.warning("episode %d's agent is still in a model call; its record is written now", episode.number)
                self._write(episode, {"ended": "episode_over", "agent_running": True})

    def _run(self, episode: _Episode) -> None:
        details: dict[str, Any]
        try:
            episode.agent = self.factory(episode.bridge, episode.first)
            details = {"ended": episode.agent.run()}
        except Exception as exc:  # noqa: BLE001 - a crashed agent must end its episode, not hang it
            LOGGER.exception("episode %d's agent failed", episode.number)
            details = {"ended": "crashed", "error": f"{type(exc).__name__}: {exc}"[:1000]}
        finally:
            episode.bridge.finish()
        self._write(episode, details)

    def _write(self, episode: _Episode, details: dict[str, Any]) -> None:
        with episode.lock:
            if episode.written:
                return
            episode.written = True
        summary: dict[str, Any] = {"episode": episode.number, "task_name": episode.first.get("task_name"),
                                   "layout_id": episode.first.get("layout_id"), **details}
        agent = episode.agent
        if agent is not None:
            summary.update(cells=agent.cells, usage=dict(agent.usage), steps=agent.robo.driver.steps)
        try:
            self.on_end(summary)
        except Exception:  # noqa: BLE001 - say so in the log: a lost end record is otherwise silent
            LOGGER.exception("episode %d's end record could not be written", episode.number)
            raise
        LOGGER.info("episode %d ended (%s); its record is written", episode.number, summary.get("ended"))
