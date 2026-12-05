from __future__ import annotations

import asyncio
import time

import pytest

from actbridge.errors import ActBridgeError
from actbridge.server.ws import PolicyServer


class SlowPolicy:
    """Answers with its env index and how many observations it has seen; each answer takes 0.2 s."""

    def __init__(self, env_idx: int = -1):
        self.env_idx = env_idx
        self.seen: list[dict] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1
        self.seen = []

    def update_obs(self, obs: dict) -> None:
        self.seen.append(obs)

    def get_action(self) -> list[dict]:
        time.sleep(0.2)
        return [{"env": self.env_idx, "obs": self.seen[-1]["tag"], "count": len(self.seen)}]


def call(server: PolicyServer, func_name: str, obs=None):
    request = {"message_type": "call", "message_id": "", "payload": {"func_name": func_name, "obs": obs}}
    return asyncio.run(server.dispatch(request))["payload"].get("result")


def test_batched_calls_route_to_per_env_instances_concurrently():
    server = PolicyServer(SlowPolicy(), factory=SlowPolicy)
    call(server, "update_obs_batch", [{"tag": "a"}, {"tag": "b"}, {"tag": "c"}, {"tag": "d"}])
    started = time.perf_counter()
    actions = call(server, "get_action_batch", [0, 2, 3, 5])
    assert time.perf_counter() - started < 0.6  # four 0.2 s answers overlap
    assert [a[0]["env"] for a in actions] == [0, 2, 3, 5]
    assert [a[0]["obs"] for a in actions] == ["a", "b", "c", "d"]

    call(server, "update_obs_batch", [{"tag": "e"}])
    assert call(server, "get_action_batch", [2]) == [[{"env": 2, "obs": "e", "count": 2}]]

    asyncio.run(server.dispatch({"message_type": "reset"}))
    assert all(p.resets == 1 and not p.seen for p in server.instances.values())


def test_batched_calls_need_matching_observations_and_a_factory():
    server = PolicyServer(SlowPolicy(), factory=SlowPolicy)
    call(server, "update_obs_batch", [{"tag": "a"}])
    with pytest.raises(ActBridgeError, match="after 1 observations"):
        call(server, "get_action_batch", [0, 1])
    single = PolicyServer(SlowPolicy())
    call(single, "update_obs_batch", [{"tag": "a"}])
    with pytest.raises(ActBridgeError, match="factory"):
        call(single, "get_action_batch", [0])


def test_single_env_calls_are_unchanged():
    policy = SlowPolicy()
    server = PolicyServer(policy, factory=SlowPolicy)
    call(server, "update_obs", {"tag": "x"})
    assert call(server, "get_action") == [{"env": -1, "obs": "x", "count": 1}]
    assert not server.instances
