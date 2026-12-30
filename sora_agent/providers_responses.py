"""OpenAI Responses API provider and shared wire-format helpers.

Newer OpenAI models expose function and parallel tool calling through the
Responses API, and the Codex OAuth provider speaks the same format.  Keeping
the payload, response, and stream translation here lets both providers reuse
one implementation.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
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
from .session_context import current_session_key

if TYPE_CHECKING:
    from .tools import Tool

log = logging.getLogger(__name__)


class ProviderResponseError(RuntimeError):
    """The Responses API reported a failed response or stream error."""


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def cache_key_for(purpose: str = "chat") -> str:
    """Stable prompt-cache/routing key for the active session and purpose."""
    base = current_session_key()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"sora-agent:{purpose}:{base}"))


def _plain_item(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain_item(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_item(item) for item in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _plain_item(dump(exclude_none=True))
        except Exception:
            log.debug("provider item could not be dumped", exc_info=True)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    data = getattr(value, "__dict__", None)
    if isinstance(data, dict):
        return {
            str(key): _plain_item(item)
            for key, item in data.items()
            if not str(key).startswith("_")
        }
    return str(value)


def _reasoning_items(items: Any) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for item in items or []:
        if _field(item, "type", "") != "reasoning":
            continue
        plain = _plain_item(item)
        if isinstance(plain, dict):
            collected.append(
                {key: value for key, value in plain.items() if value is not None}
            )
    return collected


def responses_payload(
    model: str,
    messages: list[Message],
    tools: list[Tool],
    *,
    stream: bool,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
    include_encrypted_reasoning: bool = False,
) -> dict[str, Any]:
    """Translate SoraAgent messages and tools into a Responses API request.

    Leading system messages become ``instructions``. Any system message after
    the first non-system message (for example the trailing clock section) stays
    in its original position as a developer input item, keeping the cached
    prompt prefix stable across turns and tool steps.
    """
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    leading_system = True
    for message in messages:
        if message.role == "system":
            if message.content:
                if leading_system:
                    instructions.append(message.content)
                else:
                    items.append(
                        {"role": "developer", "content": message.content}
                    )
            continue
        leading_system = False
        if message.role == "user":
            items.append({"role": "user", "content": message.content})
        elif message.role == "assistant":
            for extra in message.provider_items:
                if isinstance(extra, dict):
                    items.append(dict(extra))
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
    if reasoning_effort:
        payload["reasoning"] = {
            "effort": str(reasoning_effort).strip().lower()
        }
    if prompt_cache_key:
        payload["prompt_cache_key"] = prompt_cache_key
    if include_encrypted_reasoning:
        payload["include"] = ["reasoning.encrypted_content"]
    if tools:
        payload["tools"] = [{"type": "function", **tool.schema} for tool in tools]
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def _nested(raw: Any, *names: str) -> int:
    value = raw
    for name in names:
        if value is None:
            return 0
        if isinstance(value, dict):
            value = value.get(name)
        else:
            value = getattr(value, name, None)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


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
        cached_tokens=_nested(raw, "input_tokens_details", "cached_tokens"),
        reasoning_tokens=_nested(
            raw, "output_tokens_details", "reasoning_tokens"
        ),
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
    provider_items = _reasoning_items(output)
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
        provider_items=provider_items,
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
    done_items: list[Any] = []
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
                item_type = _field(item, "type", "")
                if item_type == "function_call":
                    index = int(_field(event, "output_index", len(done_calls)) or 0)
                    done_calls[index] = item
                elif item_type == "reasoning":
                    done_items.append(item)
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
            provider_items=turn.provider_items or _reasoning_items(done_items),
        )
    return ModelTurn(
        text="".join(parts),
        tool_calls=[
            _tool_call_from_item(item, index)
            for index, item in sorted(done_calls.items())
        ],
        usage=None,
        provider_items=_reasoning_items(done_items),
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
        reasoning_effort: str | None = None,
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
        effort = (reasoning_effort or "").strip().lower()
        self.reasoning_effort = effort or None
        self._client_lock = threading.Lock()
        self._client_instance: Any = None
        self._client_key: tuple[Any, ...] | None = None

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
                reasoning_effort=self.reasoning_effort,
                prompt_cache_key=cache_key_for("chat"),
                include_encrypted_reasoning=True,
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
                reasoning_effort=self.reasoning_effort,
                prompt_cache_key=cache_key_for("chat"),
                include_encrypted_reasoning=True,
            )
        )
        return consume_response_stream(
            stream, on_delta, should_stop=should_stop
        )

    def complete(self, messages: list[Message], tools: list[Tool]) -> str:
        return self.complete_turn(messages, tools).text

    def _client(self) -> Any:
        key = (self.api_key, self.base_url, self.timeout)
        with self._client_lock:
            if self._client_instance is not None and self._client_key == key:
                return self._client_instance
        try:
            import openai  # pyright: ignore[reportMissingImports]  # lazy optional dependency
        except ImportError as exc:
            raise ImportError(
                "OpenAIResponsesProvider requires the optional 'openai' package. "
                "Install it with: pip install 'sora-agent[openai]'"
            ) from exc
        client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )
        with self._client_lock:
            self._client_instance = client
            self._client_key = key
        return client
