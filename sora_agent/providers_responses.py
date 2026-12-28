"""OpenAI Responses API provider and shared wire-format helpers.

Newer OpenAI models expose function and parallel tool calling through the
Responses API, and the Codex OAuth provider speaks the same format.  Keeping
the payload, response, and stream translation here lets both providers reuse
one implementation.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .providers import (
    Message,
    ModelTurn,
    ProviderConfigError,
    TokenUsage,
    ToolCall,
    _check_base_url,
    _parse_arguments,
)

if TYPE_CHECKING:
    from .tools import Tool


class ProviderResponseError(RuntimeError):
    """The Responses API reported a failed response or stream error."""


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def responses_payload(
    model: str,
    messages: list[Message],
    tools: list[Tool],
    *,
    stream: bool,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Translate SoraAgent messages and tools into a Responses API request."""
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            if message.content:
                instructions.append(message.content)
        elif message.role == "user":
            items.append({"role": "user", "content": message.content})
        elif message.role == "assistant":
            if message.content:
                items.append({"role": "assistant", "content": message.content})
            for call in message.tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.raw_arguments
                        or json.dumps(call.arguments, default=str),
                    }
                )
        elif message.role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id or message.name,
                    "output": message.content,
                }
            )

    payload: dict[str, Any] = {
        "model": model,
        "input": items,
        "store": False,
        "stream": stream,
    }
    if instructions:
        payload["instructions"] = "\n\n".join(instructions)
    if tools:
        payload["tools"] = [{"type": "function", **tool.schema} for tool in tools]
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def _usage_from_response(raw: Any) -> TokenUsage | None:
    if raw is None:
        return None
    prompt = int(_field(raw, "input_tokens", 0) or 0)
    completion = int(_field(raw, "output_tokens", 0) or 0)
    total = int(_field(raw, "total_tokens", 0) or 0)
    if not (prompt or completion or total):
        return None
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total or prompt + completion,
    )


def _tool_call_from_item(item: Any, index: int) -> ToolCall:
    raw_arguments = str(_field(item, "arguments", "") or "{}")
    arguments, error = _parse_arguments(raw_arguments)
    call_id = str(
        _field(item, "call_id", "") or _field(item, "id", "") or f"call_{index}"
    )
    return ToolCall(
        id=call_id,
        name=str(_field(item, "name", "") or ""),
        arguments=arguments,
        raw_arguments=raw_arguments,
        error=error,
    )


def _response_error(response: Any) -> ProviderResponseError | None:
    error = _field(response, "error", None)
    if not error:
        return None
    message = _field(error, "message", None) or str(error)
    code = _field(error, "code", "") or ""
    suffix = f" ({code})" if code else ""
    return ProviderResponseError(f"Responses API error{suffix}: {message}")


def turn_from_response(response: Any) -> ModelTurn:
    """Convert a completed Responses API response into a :class:`ModelTurn`."""
    error = _response_error(response)
    if error is not None:
        raise error
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    output = _field(response, "output", None) or []
    for index, item in enumerate(output):
        item_type = _field(item, "type", "")
        if item_type == "message":
            content = _field(item, "content", None) or []
            if isinstance(content, str):
                text_parts.append(content)
                continue
            for part in content:
                if _field(part, "type", "") in {"output_text", "text"}:
                    text = _field(part, "text", "")
                    if text:
                        text_parts.append(str(text))
        elif item_type == "function_call":
            tool_calls.append(_tool_call_from_item(item, index))
    return ModelTurn(
        text="".join(text_parts),
        tool_calls=tool_calls,
        usage=_usage_from_response(_field(response, "usage", None)),
    )


def consume_response_stream(
    stream: Any,
    on_delta: Callable[[str], None],
    *,
    should_stop: Callable[[], bool] | None = None,
) -> ModelTurn:
    """Consume a Responses API SSE stream and reassemble text/tool calls."""
    parts: list[str] = []
    done_calls: dict[int, Any] = {}
    final_response: Any = None
    stream_error = ""
    try:
        for event in stream:
            if should_stop is not None and should_stop():
                break
            event_type = str(_field(event, "type", "") or "")
            if event_type == "response.output_text.delta":
                piece = _field(event, "delta", "")
                if piece:
                    text = str(piece)
                    parts.append(text)
                    on_delta(text)
            elif event_type == "response.output_item.done":
                item = _field(event, "item", None)
                if _field(item, "type", "") == "function_call":
                    index = int(_field(event, "output_index", len(done_calls)) or 0)
                    done_calls[index] = item
            elif event_type in {"response.completed", "response.incomplete"}:
                final_response = _field(event, "response", None)
            elif event_type in {"response.failed", "response.error", "error"}:
                response = _field(event, "response", None)
                err = _field(response, "error", None) if response is not None else None
                if err is None:
                    err = _field(event, "error", None) or event
                code = _field(err, "code", "") or ""
                message = _field(err, "message", "") or "response failed"
                stream_error = f"{code}: {message}" if code else str(message)
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()

    if stream_error:
        raise ProviderResponseError(f"Responses API stream error: {stream_error}")

    if final_response is not None:
        turn = turn_from_response(final_response)
        return ModelTurn(
            text="".join(parts) or turn.text,
            tool_calls=turn.tool_calls
            or [
                _tool_call_from_item(item, index)
                for index, item in sorted(done_calls.items())
            ],
            usage=turn.usage,
        )
    return ModelTurn(
        text="".join(parts),
        tool_calls=[
            _tool_call_from_item(item, index)
            for index, item in sorted(done_calls.items())
        ],
        usage=None,
    )


class OpenAIResponsesProvider:
    """Thin wrapper over the OpenAI Responses API (API-key auth).

    Used for catalogue models whose entry sets ``api="responses"``: newer
    GPT-6.x models and the Codex family expose tool calling through the
    Responses API.  Reasoning models do not accept a sampling temperature, so
    it is omitted unless explicitly provided.
    """

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        temperature: float | None = None,
        require_api_key: bool = True,
    ) -> None:
        self.model = model
        self.api_key = (api_key or "").strip()
        if require_api_key and not self.api_key:
            raise ProviderConfigError(
                "an API key is required for OpenAIResponsesProvider"
            )
        _check_base_url(base_url)
        self.base_url = base_url
        self.timeout = timeout
        if temperature is not None and not 0.0 <= float(temperature) <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        self.temperature = None if temperature is None else float(temperature)

    def complete_turn(
        self, messages: list[Message], tools: list[Tool]
    ) -> ModelTurn:
        client = self._client()
        response = client.responses.create(
            **responses_payload(
                self.model,
                messages,
                tools,
                stream=False,
                temperature=self.temperature,
            )
        )
        return turn_from_response(response)

    def stream_turn(
        self,
        messages: list[Message],
        tools: list[Tool],
        on_delta: Callable[[str], None],
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> ModelTurn:
        client = self._client()
        stream = client.responses.create(
            **responses_payload(
                self.model,
                messages,
                tools,
                stream=True,
                temperature=self.temperature,
            )
        )
        return consume_response_stream(
            stream, on_delta, should_stop=should_stop
        )

    def complete(self, messages: list[Message], tools: list[Tool]) -> str:
        return self.complete_turn(messages, tools).text

    def _client(self) -> Any:
        try:
            import openai  # pyright: ignore[reportMissingImports]  # lazy optional dependency
        except ImportError as exc:
            raise ImportError(
                "OpenAIResponsesProvider requires the optional 'openai' package. "
                "Install it with: pip install 'sora-agent[openai]'"
            ) from exc
        return openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )
