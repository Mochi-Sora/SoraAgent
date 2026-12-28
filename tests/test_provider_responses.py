"""Tests for the OpenAI Responses API provider and wire helpers."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from sora_agent.providers import (
    Message,
    OpenAIChatProvider,
    ProviderConfigError,
    ToolCall,
    default_provider,
)
from sora_agent.providers_responses import (
    OpenAIResponsesProvider,
    ProviderResponseError,
    consume_response_stream,
    responses_payload,
    turn_from_response,
)
from sora_agent.tools import Tool


def _add(a: int, b: int = 0) -> int:
    return a + b


def _tool() -> Tool:
    return Tool(_add, "add", "Add two numbers")


def _fake_openai(monkeypatch: pytest.MonkeyPatch, response=None, stream=None):
    captured: dict[str, object] = {}

    class FakeResponses:
        def create(self, **kwargs):
            captured["request"] = kwargs
            if kwargs.get("stream"):
                return stream
            return response

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured["client"] = kwargs
            self.responses = FakeResponses()

    monkeypatch.setitem(
        sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI)
    )
    return captured


class _Stream(list):
    def __init__(self, events) -> None:
        super().__init__(events)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_responses_payload_maps_messages_and_tools() -> None:
    messages = [
        Message("system", "Be concise."),
        Message("user", "Add 2 and 3."),
        Message(
            "assistant",
            "",
            tool_calls=[
                ToolCall("call_1", "add", {"a": 2, "b": 3}, '{"a": 2, "b": 3}')
            ],
        ),
        Message("tool", "5", tool_call_id="call_1", name="add"),
    ]

    payload = responses_payload(
        "gpt-6.3-astra",
        messages,
        [_tool()],
        stream=True,
        temperature=None,
    )

    assert payload["model"] == "gpt-6.3-astra"
    assert payload["store"] is False
    assert payload["stream"] is True
    assert payload["instructions"] == "Be concise."
    assert payload["input"] == [
        {"role": "user", "content": "Add 2 and 3."},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "add",
            "arguments": '{"a": 2, "b": 3}',
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "5"},
    ]
    assert payload["tools"] == [
        {
            "type": "function",
            "name": "add",
            "description": "Add two numbers",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer", "default": 0},
                },
                "required": ["a"],
            },
        }
    ]
    assert "temperature" not in payload


def test_responses_payload_includes_temperature_when_set() -> None:
    payload = responses_payload(
        "gpt-6.3-astra", [Message("user", "hi")], [], stream=False, temperature=0.2
    )

    assert payload["temperature"] == 0.2
    assert "instructions" not in payload


def test_turn_from_response_reads_text_tool_calls_and_usage() -> None:
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="Hello")],
            ),
            SimpleNamespace(
                type="function_call",
                call_id="call_1",
                name="add",
                arguments='{"a": 2, "b": 3}',
            ),
        ],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
        error=None,
    )

    turn = turn_from_response(response)

    assert turn.text == "Hello"
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].id == "call_1"
    assert turn.tool_calls[0].name == "add"
    assert turn.tool_calls[0].arguments == {"a": 2, "b": 3}
    assert turn.usage is not None
    assert turn.usage.prompt_tokens == 10
    assert turn.usage.completion_tokens == 5
    assert turn.usage.total_tokens == 15


def test_turn_from_response_reports_failed_response() -> None:
    response = SimpleNamespace(
        output=[],
        usage=None,
        error={"code": "invalid_request_error", "message": "bad input"},
    )

    with pytest.raises(ProviderResponseError, match="bad input"):
        turn_from_response(response)


def test_responses_provider_complete_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="ok")],
            )
        ],
        usage=SimpleNamespace(input_tokens=4, output_tokens=1, total_tokens=5),
        error=None,
    )
    captured = _fake_openai(monkeypatch, response=response)
    provider = OpenAIResponsesProvider(
        model="gpt-6.3-astra", api_key="k", timeout=12.0
    )

    turn = provider.complete_turn([Message("user", "ping")], [])

    assert turn.text == "ok"
    request = captured["request"]
    assert isinstance(request, dict)
    assert request["model"] == "gpt-6.3-astra"
    assert request["stream"] is False
    assert captured["client"] == {
        "api_key": "k",
        "base_url": None,
        "timeout": 12.0,
    }


def test_responses_provider_stream_turn_assembles_deltas_and_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completed = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="Hello")],
            ),
            SimpleNamespace(
                type="function_call",
                call_id="call_1",
                name="add",
                arguments='{"a": 2, "b": 3}',
            ),
        ],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
        error=None,
    )
    stream = _Stream(
        [
            SimpleNamespace(type="response.output_text.delta", delta="Hel"),
            SimpleNamespace(type="response.output_text.delta", delta="lo"),
            SimpleNamespace(
                type="response.output_item.done",
                output_index=1,
                item=SimpleNamespace(
                    type="function_call",
                    call_id="call_1",
                    name="add",
                    arguments='{"a": 2, "b": 3}',
                ),
            ),
            SimpleNamespace(
                type="response.completed", response=completed
            ),
        ]
    )
    captured = _fake_openai(monkeypatch, stream=stream)
    provider = OpenAIResponsesProvider(model="gpt-6.3-astra", api_key="k")
    deltas: list[str] = []

    turn = provider.stream_turn(
        [Message("user", "ping")], [_tool()], deltas.append
    )

    assert deltas == ["Hel", "lo"]
    assert turn.text == "Hello"
    assert [call.name for call in turn.tool_calls] == ["add"]
    assert turn.tool_calls[0].arguments == {"a": 2, "b": 3}
    assert turn.usage is not None and turn.usage.total_tokens == 15
    assert stream.closed
    request = captured["request"]
    assert isinstance(request, dict)
    assert request["stream"] is True


def test_responses_stream_uses_done_items_without_completed_event() -> None:
    stream = _Stream(
        [
            SimpleNamespace(type="response.output_text.delta", delta="Hi"),
            SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item=SimpleNamespace(
                    type="function_call",
                    call_id="call_9",
                    name="add",
                    arguments='{"a": 1, "b": 1}',
                ),
            ),
        ]
    )
    deltas: list[str] = []

    turn = consume_response_stream(stream, deltas.append)

    assert turn.text == "Hi"
    assert turn.tool_calls[0].id == "call_9"
    assert turn.tool_calls[0].arguments == {"a": 1, "b": 1}
    assert turn.usage is None
    assert stream.closed


def test_responses_stream_reports_error_event() -> None:
    stream = _Stream(
        [
            SimpleNamespace(
                type="response.failed",
                response=SimpleNamespace(
                    error={"code": "server_error", "message": "boom"}
                ),
            )
        ]
    )

    with pytest.raises(ProviderResponseError, match="boom"):
        consume_response_stream(stream, lambda _: None)


def test_responses_stream_respects_should_stop() -> None:
    stream = _Stream(
        [
            SimpleNamespace(type="response.output_text.delta", delta="a"),
            SimpleNamespace(type="response.output_text.delta", delta="b"),
        ]
    )
    deltas: list[str] = []
    calls = {"n": 0}

    def should_stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 1

    turn = consume_response_stream(
        stream, deltas.append, should_stop=should_stop
    )

    assert turn.text == "a"
    assert deltas == ["a"]
    assert stream.closed


def test_default_provider_routes_responses_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    responses = default_provider(
        "openai", model="gpt-6.3-astra", api_key="k"
    )
    chat = default_provider("openai", model="gpt-5.4-mini", api_key="k")
    manual = default_provider("openai", model="my-custom-model", api_key="k")

    assert isinstance(responses, OpenAIResponsesProvider)
    assert isinstance(chat, OpenAIChatProvider)
    assert isinstance(manual, OpenAIChatProvider)
    assert manual.model == "my-custom-model"


def test_default_provider_responses_requires_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ProviderConfigError, match="OPENAI_API_KEY"):
        default_provider("openai", model="gpt-6.3-astra")


def test_default_openai_model_stays_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    provider = default_provider("openai", api_key="k")

    assert isinstance(provider, OpenAIChatProvider)
    assert provider.model == "gpt-5.4-mini"
