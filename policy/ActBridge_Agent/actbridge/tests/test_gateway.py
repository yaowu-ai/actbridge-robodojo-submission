"""The LangChain gateway client: content conversion, truncation and repair turns, refusals, usage."""

from __future__ import annotations

import httpx
import numpy as np
import openai
import pytest
from langchain_core.messages import AIMessage

from actbridge.errors import GatewayError, GatewayRejected
from actbridge.llm import gateway
from actbridge.llm.gateway import GatewayClient, HttpGatewayClient, image_part, make_client, schema_violations, text_part

SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": ["pick", "wait"]}, "u": {"type": "number", "minimum": 0, "maximum": 1}},
    "required": ["action", "u"],
    "additionalProperties": False,
}


def _raw(status="completed", tokens=(100, 20, 5)):
    return AIMessage(content="", id="resp_1", response_metadata={"status": status, "model_name": "m",
                                                               **({"incomplete_details": {"reason": "max_output_tokens"}} if status != "completed" else {})},
                     usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": tokens[0] + tokens[1],
                                     "input_token_details": {"cache_read": 0}, "output_token_details": {"reasoning": tokens[2]}})


class FakeRunnable:
    def __init__(self, replies, log):
        self.replies, self.log = replies, log

    def invoke(self, messages):
        self.log.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("YW_GATEWAY_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("YW_GATEWAY_API_KEY", "test")
    made = GatewayClient("gpt-test")
    made.calls, made.budgets = [], []

    def install(*replies):
        runnable = FakeRunnable(list(replies), made.calls)

        def fake(schema, name, effort, max_output_tokens):
            made.budgets.append(max_output_tokens)
            return runnable
        monkeypatch.setattr(made, "_runnable", fake)
    made.install = install
    return made


def test_schema_violations_name_what_is_wrong():
    assert schema_violations({"action": "pick", "u": 0.5}, SCHEMA) == []
    problems = schema_violations({"action": "jump", "u": 1.7, "x": 1}, SCHEMA)
    assert any("not one of" in p for p in problems) and any("above the maximum" in p for p in problems)
    assert any("unknown key 'x'" in p for p in problems)
    assert schema_violations({"action": "wait"}, SCHEMA) == ["$: missing 'u'"]


def test_parts_become_langchain_blocks(client):
    client.install({"raw": _raw(), "parsed": {"action": "wait", "u": 0.2}, "parsing_error": None})
    image = np.zeros((8, 8, 3), np.uint8)
    reply, response = client.structured([text_part("hi"), image_part(image, detail="low")], SCHEMA, "probe")
    assert reply == {"action": "wait", "u": 0.2}
    blocks = client.calls[0][0].content
    assert blocks[0] == {"type": "text", "text": "hi"}
    assert blocks[1]["type"] == "image_url" and blocks[1]["image_url"]["detail"] == "low"
    assert blocks[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert response["id"] == "resp_1" and response["client"] == "langchain"
    assert response["usage"]["output_tokens_details"]["reasoning_tokens"] == 5


def test_a_cut_off_reply_is_asked_again_with_double_the_budget(client):
    client.install({"raw": _raw("incomplete"), "parsed": None, "parsing_error": ValueError("Invalid json output")},
                   {"raw": _raw(), "parsed": {"action": "pick", "u": 0.4}, "parsing_error": None})
    reply, response = client.structured([text_part("x")], SCHEMA, "probe", max_output_tokens=1000)
    assert reply["action"] == "pick" and client.budgets == [1000, 2000] and response["budget_doublings"] == 1
    assert response["usage"]["input_tokens"] == 200  # both attempts are billed


def test_a_reply_that_breaks_the_schema_gets_one_repair_turn(client):
    client.install({"raw": _raw(), "parsed": {"action": "pick", "u": 1.4}, "parsing_error": None},
                   {"raw": _raw(), "parsed": {"action": "pick", "u": 0.9}, "parsing_error": None})
    reply, response = client.structured([text_part("x")], SCHEMA, "probe")
    assert reply["u"] == 0.9 and response["repairs"] == 1
    repair = client.calls[1]
    assert len(repair) == 3 and "above the maximum" in repair[2].content and '"u": 1.4' in repair[1].content


def test_a_reply_still_broken_after_the_repair_fails(client):
    bad = {"raw": _raw(), "parsed": {"action": "pick", "u": 1.4}, "parsing_error": None}
    client.install(bad, dict(bad))
    with pytest.raises(GatewayError, match="still breaks the schema"):
        client.structured([text_part("x")], SCHEMA, "probe")


def test_a_refusal_carries_the_request_for_saving(client):
    request = httpx.Request("POST", "https://gateway.example/v1/responses")
    refusal = openai.BadRequestError("Upstream rejected the request", response=httpx.Response(400, request=request),
                                     body={"error": "Upstream rejected the request"})
    client.install(refusal)
    with pytest.raises(GatewayRejected) as caught:
        client.structured([text_part("x")], SCHEMA, "probe")
    assert caught.value.status == 400 and caught.value.payload["input"][0]["content"] == [text_part("x")]


def test_the_client_is_chosen_by_environment(monkeypatch):
    monkeypatch.setenv("YW_GATEWAY_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("YW_GATEWAY_API_KEY", "test")
    assert isinstance(make_client("m"), GatewayClient)
    monkeypatch.setenv("ACTBRIDGE_LLM_CLIENT", "http")
    assert isinstance(make_client("m"), HttpGatewayClient)
    with pytest.raises(GatewayError):
        make_client("m", kind="grpc")


def test_the_retry_and_fallback_chain_is_built(monkeypatch):
    monkeypatch.setenv("YW_GATEWAY_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("YW_GATEWAY_API_KEY", "test")
    plain = GatewayClient("m")._runnable(SCHEMA, "probe", "low", 100)
    with_fallback = GatewayClient("m", fallback_model="m2")._runnable(SCHEMA, "probe", "low", 100)
    assert type(plain).__name__ == "RunnableRetry"
    assert type(with_fallback).__name__ == "RunnableWithFallbacks"
    assert gateway.GATEWAY_ATTEMPTS == plain.max_attempt_number
