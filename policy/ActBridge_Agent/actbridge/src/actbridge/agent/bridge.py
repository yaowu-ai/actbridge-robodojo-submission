"""Connects an agent thread that drives the device synchronously to the policy server's request loop.

The device asks for actions (`update_obs` then `get_action`); the agent instead calls `run(actions)` and gets
back the observation taken after them. `StepBridge` turns one into the other: `get_action` hands out the
actions the agent posted, and the next `update_obs` wakes the agent with its observation. While the agent is
thinking (a model call, a computation) `get_action` answers `WAIT` after at most `poll_s`, so the device's
request never times out, and the client re-asks without stepping the simulation.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from actbridge.errors import ActBridgeError

#: `get_action`'s answer while the agent has not posted actions yet: the client asks again without stepping.
WAIT: dict[str, Any] = {"wait": True}


class EpisodeOver(ActBridgeError):
    """The episode ended (reset, or the device stopped asking) while the agent was waiting on it."""


class StepBridge:
    def __init__(self, poll_s: float = 20.0):
        self.poll_s = poll_s
        self._cond = threading.Condition()
        self._obs: dict[str, Any] | None = None
        self._seq = 0  # observations received
        self._pending: list[dict[str, Any]] | None = None  # actions posted, not yet handed out
        self._handed_at: int | None = None  # observation count when the posted actions were handed out
        self._finished = False
        self._closed = False
        #: When the agent last had the device's answer (None while it waits for the device): since then it computes.
        self.computing_since: float | None = time.monotonic()

    # Server side ------------------------------------------------------------------------------------

    def update_obs(self, obs: dict[str, Any]) -> None:
        with self._cond:
            self._obs = obs
            self._seq += 1
            self._cond.notify_all()

    def get_action(self) -> list[dict[str, Any]] | dict[str, Any]:
        """The agent's next actions; `WAIT` while it has none within `poll_s`; [] once it has finished."""
        deadline = time.monotonic() + self.poll_s
        with self._cond:
            while self._pending is None and not self._finished:
                left = deadline - time.monotonic()
                if left <= 0:
                    return WAIT
                self._cond.wait(left)
            if self._pending is None:
                return []
            actions, self._pending = self._pending, None
            self._handed_at = self._seq
            self._cond.notify_all()
            return actions

    def close(self) -> None:
        """End the episode: an agent waiting on the device (or calling it later) gets `EpisodeOver`."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    # Agent side -------------------------------------------------------------------------------------

    @property
    def closed(self) -> bool:
        return self._closed

    def observe(self, timeout: float | None = None) -> dict[str, Any]:
        """The latest observation (waiting for the first one)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._obs is not None or self._closed, timeout):
                raise EpisodeOver("no observation arrived")
            if self._closed:
                raise EpisodeOver("the episode is over")
            assert self._obs is not None
            return self._obs

    def run(self, actions: list[dict[str, Any]]) -> dict[str, Any]:
        """Have the device play `actions` (non-empty), and return the observation taken after them."""
        if not actions:
            raise ValueError("run needs at least one action")
        with self._cond:
            if self._closed:
                raise EpisodeOver("the episode is over")
            if self._finished:
                raise ActBridgeError("the agent already finished")
            self._pending, self._handed_at = list(actions), None
            self._cond.notify_all()
            self.computing_since = None  # waiting for the device is not the cell's own time
            try:
                self._cond.wait_for(lambda: self._closed or (self._handed_at is not None and self._seq > self._handed_at))
            finally:
                self.computing_since = time.monotonic()
            if self._closed:
                raise EpisodeOver("the episode is over")
            assert self._obs is not None
            return self._obs

    def finish(self) -> None:
        """The agent is done: from now on `get_action` answers [] (the client ends the episode)."""
        with self._cond:
            self._finished = True
            self._cond.notify_all()
