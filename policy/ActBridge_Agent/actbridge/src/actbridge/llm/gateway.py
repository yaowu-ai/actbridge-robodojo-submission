"""LLM clients for the YW gateway (OpenAI Responses API) with structured JSON output.

`GatewayClient` goes through LangChain (`langchain-openai`'s ChatOpenAI on the Responses API). On top of the
plain request it adds what LangChain makes cheap to get right:
- transient failures (5xx, 429, timeouts, dropped connections) are retried with exponential backoff and
  jitter (`Runnable.with_retry`); refusals (other 4xx) are not, and raise `GatewayRejected` with the request;
- the reply is parsed against the strict JSON schema, and a reply cut off by `max_output_tokens`
  (reasoning tokens count against it) is asked again with double the budget;
- a parsed reply that still breaks the schema (a value out of range, a missing or unknown key, a wrong enum)
  gets one repair turn: the model sees its reply and the violations and answers again;
- an optional fallback model (`ACTBRIDGE_FALLBACK_MODEL`) answers when the primary fails after its retries;
- LangSmith tracing works through LangChain's environment variables (`LANGSMITH_TRACING=true`, ...).
`HttpGatewayClient` is the earlier plain-HTTP client, kept for A/B runs (`ACTBRIDGE_LLM_CLIENT=http`).
Both return `(parsed reply, response)` where the response carries `id`, `usage` (Responses-API shape) and,
for the LangChain client, `repairs` and `budget_doublings`.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from io import BytesIO
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from dotenv import find_dotenv, load_dotenv
from PIL import Image

from actbridge.errors import GatewayError, GatewayRejected

LOGGER = logging.getLogger("actbridge.gateway")
GATEWAY_ATTEMPTS = 5
GATEWAY_BACKOFF_SECONDS = 3.0
EMPTY_REPLY_ATTEMPTS = 3
REPAIR_ATTEMPTS = 1  # repair turns for a parsed reply that breaks the schema
REPAIR_PROMPT = """Your reply above does not satisfy the required JSON schema:
{problems}
Reply again with the complete JSON object, keeping everything else the same and fixing only these values."""


def image_data_url(image: np.ndarray, max_edge: int = 1024) -> str:
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
    if max(pil.size) > max_edge:
        scale = max_edge / max(pil.size)
        pil = pil.resize(
            (max(1, round(pil.width * scale)), max(1, round(pil.height * scale))),
            Image.Resampling.LANCZOS,
        )
    output = BytesIO()
    pil.save(output, format="JPEG", quality=88, optimize=True)
    return f"data:image/jpeg;base64,{base64.b64encode(output.getvalue()).decode('ascii')}"


def text_part(text: str) -> dict[str, Any]:
    return {"type": "input_text", "text": text}


def image_part(image: np.ndarray, detail: str = "high") -> dict[str, Any]:
    return {"type": "input_image", "image_url": image_data_url(image), "detail": detail}


def response_output_text(response: dict[str, Any]) -> str:
    if isinstance(response.get("output_text"), str):
        return response["output_text"]
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                return content["text"]
    raise GatewayError("Responses API returned no output_text")


def _credentials() -> tuple[str, str]:
    # Search from the working directory: the default search starts at this module's
    # location, which is the library checkout, not the project that holds .env.
    load_dotenv(find_dotenv(usecwd=True))
    # ACTBRIDGE_API_* name the model endpoint (an OpenAI-style Responses API); the YW_GATEWAY_* names are the ones
    # our own runs used and still work.
    base_url = (os.getenv("ACTBRIDGE_API_BASE_URL") or os.getenv("YW_GATEWAY_BASE_URL", "")).rstrip("/")
    api_key = os.getenv("ACTBRIDGE_API_KEY") or os.getenv("YW_GATEWAY_API_KEY", "")
    if not base_url or not api_key:
        raise GatewayError("ACTBRIDGE_API_BASE_URL and ACTBRIDGE_API_KEY must be set")
    return base_url, api_key


def make_client(model: str, timeout: float = 180.0, kind: str | None = None) -> GatewayClient | HttpGatewayClient:
    """The configured client: `kind` or ACTBRIDGE_LLM_CLIENT ("langchain", the default, or "http")."""
    kind = (kind or os.getenv("ACTBRIDGE_LLM_CLIENT") or "langchain").lower()
    if kind == "http":
        return HttpGatewayClient(model, timeout)
    if kind != "langchain":
        raise GatewayError(f"unknown LLM client {kind!r} (langchain or http)")
    return GatewayClient(model, timeout)


def schema_violations(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """What in `value` breaks `schema` (the JSON-schema subset our strict schemas use)."""
    problems: list[str] = []
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind] if kind else []
    checks = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    if kinds:
        ok = False
        for k in kinds:
            if k in ("number", "integer"):
                ok |= isinstance(value, (int, float)) and not isinstance(value, bool) and (k == "number" or float(value).is_integer())
            else:
                ok |= isinstance(value, checks.get(k, object))
        if not ok:
            return [f"{path}: expected {kind}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{path}: {value} is above the maximum {schema['maximum']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        problems += [f"{path}: missing {key!r}" for key in schema.get("required", []) if key not in value]
        if schema.get("additionalProperties") is False:
            problems += [f"{path}: unknown key {key!r}" for key in value if key not in properties]
        for key, item in value.items():
            if key in properties:
                problems += schema_violations(item, properties[key], f"{path}.{key}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            problems += schema_violations(item, schema["items"], f"{path}[{i}]")
    return problems


def _lc_content(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Responses-API input parts (text_part / image_part) as LangChain message content blocks."""
    blocks = []
    for part in content:
        if part["type"] == "input_text":
            blocks.append({"type": "text", "text": part["text"]})
        elif part["type"] == "input_image":
            blocks.append({"type": "image_url", "image_url": {"url": part["image_url"], "detail": part.get("detail", "auto")}})
        else:
            raise GatewayError(f"unsupported content part {part['type']!r}")
    return blocks


def _usage(message: Any) -> dict[str, Any] | None:
    """LangChain usage metadata in the Responses-API shape our traces and cost accounting read."""
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        return None
    return {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "input_tokens_details": {"cached_tokens": (usage.get("input_token_details") or {}).get("cache_read", 0)},
        "output_tokens_details": {"reasoning_tokens": (usage.get("output_token_details") or {}).get("reasoning", 0)},
    }


def _add_usage(total: dict[str, Any] | None, more: dict[str, Any] | None) -> dict[str, Any] | None:
    if total is None or more is None:
        return more or total
    summed = {key: total[key] + more[key] for key in ("input_tokens", "output_tokens", "total_tokens")}
    summed["input_tokens_details"] = {"cached_tokens": total["input_tokens_details"]["cached_tokens"] + more["input_tokens_details"]["cached_tokens"]}
    summed["output_tokens_details"] = {"reasoning_tokens": total["output_tokens_details"]["reasoning_tokens"] + more["output_tokens_details"]["reasoning_tokens"]}
    return summed


class GatewayClient:
    """Structured requests through LangChain; see the module docstring for what it adds."""

    def __init__(self, model: str, timeout: float = 180.0, fallback_model: str | None = None):
        from langchain_openai import ChatOpenAI  # imported here so the HTTP client works without LangChain

        self.base_url, self.api_key = _credentials()
        self.model = model
        self.timeout = timeout
        self.fallback_model = fallback_model if fallback_model is not None else os.getenv("ACTBRIDGE_FALLBACK_MODEL") or None
        self._chat = ChatOpenAI
        self._models: dict[tuple[str, str, int], Any] = {}

    def _runnable(self, schema: dict[str, Any], name: str, effort: str, max_output_tokens: int) -> Any:
        import openai

        transient = (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError, openai.InternalServerError)

        def chain(model: str) -> Any:
            key = (model, effort, max_output_tokens)
            if key not in self._models:
                self._models[key] = self._chat(
                    model=model, base_url=self.base_url, api_key=self.api_key, use_responses_api=True,
                    reasoning={"effort": effort}, max_tokens=max_output_tokens, timeout=self.timeout, max_retries=0,
                )
            structured = self._models[key].with_structured_output(
                {**schema, "title": name}, method="json_schema", strict=True, include_raw=True
            )
            # Gateway 5xx/429 or a dropped connection must not abort the episode: RoboDojo then abandons
            # the layout and silently evaluates the next one.
            return structured.with_retry(retry_if_exception_type=transient, stop_after_attempt=GATEWAY_ATTEMPTS,
                                         wait_exponential_jitter=True)

        primary = chain(self.model)
        if self.fallback_model and self.fallback_model != self.model:
            return primary.with_fallbacks([chain(self.fallback_model)], exceptions_to_handle=transient)
        return primary

    def _invoke(self, runnable: Any, messages: list[Any], payload: dict[str, Any]) -> dict[str, Any]:
        import openai

        try:
            return runnable.invoke(messages)
        except openai.APIStatusError as exc:  # a 4xx other than 429: retrying it unchanged won't help
            detail = str(getattr(exc, "body", None) or exc)[:1000]
            raise GatewayRejected(f"Responses API HTTP {exc.status_code}: {detail}", exc.status_code, payload) from exc
        except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError, openai.InternalServerError) as exc:
            raise GatewayError(f"Responses API failed after {GATEWAY_ATTEMPTS} attempts: {exc}") from exc

    def structured(
        self,
        content: list[dict[str, Any]],
        schema: dict[str, Any],
        name: str,
        effort: str = "low",
        max_output_tokens: int = 2000,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """One user turn whose reply must match `schema`. Returns (parsed JSON, response summary)."""
        from langchain_core.messages import AIMessage, HumanMessage

        messages: list[Any] = [HumanMessage(content=_lc_content(content))]
        usage: dict[str, Any] | None = None
        problems: list[str] = []
        doublings = repairs = 0
        while True:
            payload = {"model": self.model, "reasoning": {"effort": effort}, "input": [{"role": "user", "content": content}],
                       "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
                       "max_output_tokens": max_output_tokens, "client": "langchain", "repairs": repairs}
            result = self._invoke(self._runnable(schema, name, effort, max_output_tokens), messages, payload)
            raw, parsed = result.get("raw"), result.get("parsed")
            usage = _add_usage(usage, _usage(raw))
            if parsed is None:
                meta = getattr(raw, "response_metadata", {}) or {}
                reason = (meta.get("incomplete_details") or {}).get("reason") or meta.get("status")
                problems.append(f"{result.get('parsing_error')!r} (status/reason: {reason}, max_output_tokens={max_output_tokens})")
                if doublings + 1 >= EMPTY_REPLY_ATTEMPTS:
                    raise GatewayError(f"no usable reply after {EMPTY_REPLY_ATTEMPTS} attempts: {problems}")
                LOGGER.warning("unusable reply, retrying with double the token budget: %s", problems[-1])
                doublings += 1
                max_output_tokens *= 2
                continue
            violations = schema_violations(parsed, schema)
            if violations and repairs < REPAIR_ATTEMPTS:
                LOGGER.warning("reply breaks the schema, asking for a repair: %s", "; ".join(violations)[:300])
                repairs += 1
                messages = [messages[0], AIMessage(content=json.dumps(parsed)), HumanMessage(content=REPAIR_PROMPT.format(
                    problems="\n".join(f"- {v}" for v in violations[:20])))]
                continue
            if violations:
                raise GatewayError(f"reply still breaks the schema after {repairs} repair(s): {violations[:5]}")
            response = {"id": getattr(raw, "id", None), "usage": usage, "model": (raw.response_metadata or {}).get("model_name"),
                        "client": "langchain", "repairs": repairs, "budget_doublings": doublings}
            return parsed, response


class HttpGatewayClient:
    """The plain-HTTP client (urllib), kept for A/B comparison with the LangChain one."""

    def __init__(self, model: str, timeout: float = 180.0):
        base_url, api_key = _credentials()
        self.url = f"{base_url}/responses"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        # A gateway 5xx/429 or dropped connection must not abort the episode:
        # RoboDojo then abandons the seed and silently evaluates the next layout.
        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        last_error = ""
        for attempt in range(GATEWAY_ATTEMPTS):
            if attempt:
                time.sleep(GATEWAY_BACKOFF_SECONDS * attempt)
            try:
                with urlopen(request, timeout=self.timeout) as result:  # noqa: S310 - configured API gateway
                    return json.load(result)
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                if exc.code != 429 and exc.code < 500:
                    raise GatewayRejected(f"Responses API HTTP {exc.code}: {detail}", exc.code, payload) from exc
                last_error = f"HTTP {exc.code}: {detail}"
            except (URLError, TimeoutError, ConnectionError) as exc:
                last_error = f"connection failed: {getattr(exc, 'reason', exc)}"
            LOGGER.warning("gateway attempt %d/%d failed: %s", attempt + 1, GATEWAY_ATTEMPTS, last_error[:200])
        raise GatewayError(f"Responses API failed after {GATEWAY_ATTEMPTS} attempts: {last_error}")

    def structured(
        self,
        content: list[dict[str, Any]],
        schema: dict[str, Any],
        name: str,
        effort: str = "low",
        max_output_tokens: int = 2000,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """One user turn whose reply must match `schema`. Returns (parsed JSON, raw response).

        Reasoning tokens count against `max_output_tokens`; a reply cut off before any
        text is retried with double the budget instead of failing the episode.
        """
        problems: list[str] = []
        for _ in range(EMPTY_REPLY_ATTEMPTS):
            payload = {
                "model": self.model,
                "reasoning": {"effort": effort},
                "input": [{"role": "user", "content": content}],
                "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
                "max_output_tokens": max_output_tokens,
            }
            response = self._post_with_retries(payload)
            try:
                return json.loads(response_output_text(response)), response
            except (GatewayError, json.JSONDecodeError) as exc:
                reason = (response.get("incomplete_details") or {}).get("reason") or response.get("status")
                problems.append(f"{exc} (status/reason: {reason}, max_output_tokens={max_output_tokens})")
                LOGGER.warning("unusable reply, retrying: %s", problems[-1])
                max_output_tokens *= 2
        raise GatewayError(f"no usable reply after {EMPTY_REPLY_ATTEMPTS} attempts: {problems}")

    def respond(
        self,
        items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        effort: str = "medium",
        max_output_tokens: int = 8192,
        instructions: str | None = None,
    ) -> dict[str, Any]:
        """One turn of a tool-calling conversation: the raw response for `items` (Responses-API input items).

        Tools are sent with `strict: false` (the gateway makes them strict otherwise, which refuses optional
        parameters). A reply cut off by `max_output_tokens` before any text or tool call is asked again with
        double the budget. The caller keeps the conversation: it appends the reply's `message` and
        `function_call` items (reasoning items are not sent back) and its own `function_call_output` items.
        """
        response: dict[str, Any] = {}
        for _ in range(EMPTY_REPLY_ATTEMPTS):
            payload: dict[str, Any] = {
                "model": self.model,
                "reasoning": {"effort": effort},
                "input": items,
                "tools": [{**tool, "strict": False} for tool in tools],
                "max_output_tokens": max_output_tokens,
            }
            if instructions:
                payload["instructions"] = instructions
            response = self._post_with_retries(payload)
            if any(item.get("type") in {"function_call", "message"} for item in response.get("output", [])):
                return response
            reason = (response.get("incomplete_details") or {}).get("reason") or response.get("status")
            LOGGER.warning("reply without text or tool call (%s), retrying with %d tokens", reason, 2 * max_output_tokens)
            max_output_tokens *= 2
        return response
