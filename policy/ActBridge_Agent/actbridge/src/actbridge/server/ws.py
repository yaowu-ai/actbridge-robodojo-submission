"""XPolicyLab-compatible WebSocket policy server (msgpack frames).

Serves any object with `reset()`, `update_obs(obs)` and `get_action()`; the
RoboDojo client side is `XPolicyLab/policy/<NAME>/deploy.py`.

With a policy factory the server also answers RoboDojo's batched calls
(`update_obs_batch(obs_list)` then `get_action_batch(env_idx_list)`): each
simulated env gets its own policy instance, and their `get_action` calls run
concurrently, so one env's model latency overlaps the others'.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from collections.abc import Callable
from typing import Any, Protocol
from uuid import uuid4

import msgpack
import msgpack_numpy
from websockets.asyncio.server import ServerConnection, serve

from actbridge.errors import ActBridgeError

LOGGER = logging.getLogger("actbridge.server")


class Policy(Protocol):
    def reset(self) -> None: ...

    def update_obs(self, obs: dict[str, Any]) -> None: ...

    def get_action(self) -> list[dict[str, Any]]: ...


def _decode_object(value: dict[Any, Any]) -> Any:
    decoded = msgpack_numpy.decode(value)
    if isinstance(decoded, dict) and not all(isinstance(key, str) for key in decoded):
        return {str(key) if isinstance(key, int) else key: item for key, item in decoded.items()}
    return decoded


def decode_frame(data: bytes) -> dict[str, Any]:
    frame = msgpack.unpackb(data, raw=False, strict_map_key=False, object_hook=_decode_object)
    if not isinstance(frame, dict):
        raise ActBridgeError("WebSocket frame must be a msgpack map")
    return frame


def encode_frame(frame: dict[str, Any]) -> bytes:
    return msgpack.packb(frame, default=msgpack_numpy.encode, use_bin_type=True)


class PolicyServer:
    def __init__(self, policy: Policy, server_name: str = "actbridge", factory: Callable[[int], Policy] | None = None):
        self.policy = policy
        self.server_name = server_name
        self.factory = factory  # env_idx -> policy for batched evaluation
        self.instances: dict[int, Policy] = {}
        self.pending_obs: list[Any] = []
        self.instance_id = uuid4().hex
        self.cache: dict[str, bytes] = {}
        self.lock = asyncio.Lock()

    @staticmethod
    def _reply(request: dict[str, Any], message_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message_type": message_type,
            "message_id": str(request.get("message_id", "")),
            "evaluation_id": str(request.get("evaluation_id", "")),
            "action_case_id": request.get("action_case_id"),
            "trial_id": request.get("trial_id"),
            "repeat_index": request.get("repeat_index"),
            "step": int(request.get("step", 0)),
            "sent_at": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        }

    async def dispatch(self, request: dict[str, Any]) -> dict[str, Any] | None:
        message_type = request.get("message_type")
        if message_type == "close":
            return None
        if message_type == "hello":
            payload = {"ok": True, "server": self.server_name, "server_instance_id": self.instance_id}
            return self._reply(request, "hello_ack", payload)
        if message_type in {"heartbeat", "trial_end"}:
            return self._reply(request, f"{message_type}_ack", {"ok": True})
        if message_type == "reset":
            # RoboDojo resets once per batch of envs, so every per-env instance starts a new episode.
            for policy in (self.policy, *self.instances.values()):
                await asyncio.to_thread(policy.reset)
            return self._reply(request, "reset_result", {"ok": True})
        if message_type != "call":
            raise ActBridgeError(f"unsupported message_type {message_type!r}")

        payload = request.get("payload") or {}
        func_name = payload.get("func_name")
        if func_name == "update_obs":
            await asyncio.to_thread(self.policy.update_obs, payload.get("obs"))
            result = None
        elif func_name == "get_action":
            result = await asyncio.to_thread(self.policy.get_action)
        elif func_name == "update_obs_batch":
            self.pending_obs = list(payload.get("obs") or [])
            result = None
        elif func_name == "get_action_batch":
            result = await self._get_action_batch([int(i) for i in payload.get("obs") or []])
        else:
            raise ActBridgeError(f"unsupported model method {func_name!r}")
        body: dict[str, Any] = {"ok": True}
        if result is not None:
            body["result"] = result
        return self._reply(request, "call_result", body)

    def instance(self, env_idx: int) -> Policy:
        if self.factory is None:
            raise ActBridgeError("batched calls need a policy factory")
        if env_idx not in self.instances:
            self.instances[env_idx] = self.factory(env_idx)
        return self.instances[env_idx]

    async def _get_action_batch(self, env_idx_list: list[int]) -> list[Any]:
        """Actions for each env in `env_idx_list`, from the observations of the preceding update_obs_batch."""
        if len(self.pending_obs) != len(env_idx_list):
            raise ActBridgeError(f"get_action_batch for {len(env_idx_list)} envs after {len(self.pending_obs)} observations")
        policies = [self.instance(env_idx) for env_idx in env_idx_list]

        def act(policy: Policy, obs: Any) -> Any:
            policy.update_obs(obs)
            return policy.get_action()

        return list(await asyncio.gather(*(asyncio.to_thread(act, p, o) for p, o in zip(policies, self.pending_obs))))

    async def handler(self, websocket: ServerConnection) -> None:
        async for raw in websocket:
            if not isinstance(raw, (bytes, bytearray)):
                continue
            request: dict[str, Any] | None = None
            try:
                request = decode_frame(bytes(raw))
                message_id = str(request.get("message_id", ""))
                if message_id in self.cache:
                    await websocket.send(self.cache[message_id])
                    continue
                async with self.lock:
                    response = await self.dispatch(request)
                if response is None:
                    await websocket.close()
                    return
                encoded = encode_frame(response)
                if message_id:
                    self.cache[message_id] = encoded
                await websocket.send(encoded)
            except Exception as exc:
                LOGGER.exception("policy request failed")
                if request is None:
                    continue
                error = self._reply(request, "error", {"code": "internal", "message": str(exc), "details": {}})
                await websocket.send(encode_frame(error))


async def serve_policy(
    policy: Policy, host: str, port: int, server_name: str = "actbridge", factory: Callable[[int], Policy] | None = None
) -> None:
    server = PolicyServer(policy, server_name, factory)
    async with serve(server.handler, host, port, max_size=None, compression=None, ping_interval=20, ping_timeout=20):
        LOGGER.info("%s listening on ws://%s:%d", server_name, host, port)
        await asyncio.Future()
