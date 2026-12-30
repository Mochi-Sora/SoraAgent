"""Tests for the Codex OAuth provider, vision describer, and wake gate."""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import pytest

from sora_agent.codex_auth import CodexAuthError, CodexTokens
from sora_agent.files import FileUnderstandingError
from sora_agent.memory.wake import ProviderWakeGate
from sora_agent.model_catalog import (
    context_window_for,
    is_provider_kind,
    provider_info,
    responses_api_required,
    supports_vision,
)
from sora_agent.providers import (
    Message,
    ModelTurn,
    OpenAIChatProvider,
    ProviderConfigError,
    default_provider,
)
from sora_agent.providers_codex import (
    CODEX_API_BASE_URL,
    CodexOAuthProvider,
    CodexVisionDescriber,
)
from sora_agent.session_context import use_session_key


class _Stream(list):
    def __init__(self, events) -> None:
        super().__init__(events)
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Unauthorized(Exception):
    status_code = 401


def _install_fake_openai(monkeypatch: pytest.MonkeyPatch, outcomes: list):
    clients: list[dict] = []
    requests: list[dict] = []

    class FakeResponses:
        def create(self, **kwargs):
            requests.append(kwargs)
            outcome = outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            clients.append(kwargs)
            self.responses = FakeResponses()

    monkeypatch.setitem(
        sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI)
    )
    return clients, requests


class FakeStore:
    def __init__(self, tokens: CodexTokens | None = None) -> None:
        self.tokens = tokens or CodexTokens(
            access_token="tok-1",
            refresh_token="refresh-1",
            account_id="acct-1",
            expires_at=time.time() + 1000,
        )
        self.force_flags: list[bool] = []

    def ensure_access_token(self, *, force_refresh: bool = False) -> CodexTokens:
        self.force_flags.append(force_refresh)
        if force_refresh:
            self.tokens = CodexTokens(
                access_token="tok-2",
                refresh_token="refresh-2",
                account_id="acct-1",
                expires_at=time.time() + 1000,
            )
        return self.tokens


def _completed(
    text: str = "ok",
    *,
    tool_calls: list[dict] | None = None,
    usage: tuple[int, int, int] = (10, 5, 15),
) -> SimpleNamespace:
    output: list[SimpleNamespace] = []
    if text:
        output.append(
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        )
    for call in tool_calls or []:
        output.append(SimpleNamespace(type="function_call", **call))
    return SimpleNamespace(
        type="response.completed",
        response=SimpleNamespace(
            output=output,
            usage=SimpleNamespace(
                input_tokens=usage[0],
                output_tokens=usage[1],
                total_tokens=usage[2],
            ),
            error=None,
        ),
    )


def test_codex_provider_complete_turn_headers_and_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _Stream([_completed("ok")])
    clients, requests = _install_fake_openai(monkeypatch, [stream])
    store = FakeStore()
    provider = CodexOAuthProvider(
        model="gpt-6.3-astra", token_store=store, timeout=15.0
    )

    turn = provider.complete_turn([Message("user", "hi")], [])

    assert turn.text == "ok"
    assert store.force_flags == [False]
    assert clients[0]["api_key"] == "tok-1"
    assert clients[0]["base_url"] == CODEX_API_BASE_URL
    assert clients[0]["timeout"] == 15.0
    headers = clients[0]["default_headers"]
    assert headers["chatgpt-account-id"] == "acct-1"
    assert headers["originator"] == "codex_cli_rs"
    assert headers["User-Agent"].startswith("codex_cli_rs/")
    assert requests[0]["model"] == "gpt-6.3-astra"
    assert requests[0]["stream"] is True
    assert requests[0]["store"] is False
    assert requests[0]["input"] == [{"role": "user", "content": "hi"}]
    assert stream.closed


def test_codex_provider_stream_turn_assembles_text_and_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _Stream(
        [
            SimpleNamespace(type="response.output_text.delta", delta="Hel"),
            SimpleNamespace(type="response.output_text.delta", delta="lo"),
            _completed(
                "Hello",
                tool_calls=[
                    {
                        "call_id": "call_1",
                        "name": "add",
                        "arguments": '{"a": 2, "b": 3}',
                    }
                ],
            ),
        ]
    )
    _clients, _requests = _install_fake_openai(monkeypatch, [stream])
    provider = CodexOAuthProvider(
        model="gpt-6.3-astra", token_store=FakeStore()
    )
    deltas: list[str] = []

    turn = provider.stream_turn(
        [Message("user", "hi")], [], deltas.append
    )

    assert deltas == ["Hel", "lo"]
    assert turn.text == "Hello"
    assert [call.name for call in turn.tool_calls] == ["add"]
    assert turn.tool_calls[0].arguments == {"a": 2, "b": 3}
    assert turn.usage is not None and turn.usage.total_tokens == 15


def test_codex_provider_retries_401_with_forced_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients, requests = _install_fake_openai(
        monkeypatch, [_Unauthorized("expired"), _Stream([_completed("ok")])]
    )
    store = FakeStore()
    provider = CodexOAuthProvider(
        model="gpt-6.3-astra", token_store=store
    )

    turn = provider.complete_turn([Message("user", "hi")], [])

    assert turn.text == "ok"
    assert store.force_flags == [False, True]
    assert [client["api_key"] for client in clients] == ["tok-1", "tok-2"]
    assert len(requests) == 2


def test_codex_provider_sends_cache_key_reasoning_and_session_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _Stream([_completed("ok")])
    clients, requests = _install_fake_openai(monkeypatch, [stream])
    provider = CodexOAuthProvider(
        model="gpt-6.3-astra",
        token_store=FakeStore(),
        reasoning_effort="high",
    )

    with use_session_key("desktop:main"):
        provider.complete_turn([Message("user", "hi")], [])

    request = requests[0]
    assert request["reasoning"] == {"effort": "high"}
    assert request["include"] == ["reasoning.encrypted_content"]
    assert request["prompt_cache_key"]
    assert request["store"] is False
    headers = clients[0]["default_headers"]
    assert headers["session-id"] == request["prompt_cache_key"]
    assert headers["thread-id"] == request["prompt_cache_key"]


def test_codex_provider_omits_reasoning_when_effort_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _Stream([_completed("ok")])
    _clients, requests = _install_fake_openai(monkeypatch, [stream])
    provider = CodexOAuthProvider(model="gpt-6.3-astra", token_store=FakeStore())

    provider.complete_turn([Message("user", "hi")], [])

    assert "reasoning" not in requests[0]
    assert provider.reasoning_effort is None


def test_codex_provider_reuses_client_across_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients, _requests = _install_fake_openai(
        monkeypatch,
        [_Stream([_completed("ok")]), _Stream([_completed("ok")])],
    )
    provider = CodexOAuthProvider(model="gpt-6.3-astra", token_store=FakeStore())

    provider.complete_turn([Message("user", "hi")], [])
    provider.complete_turn([Message("user", "again")], [])

    assert len(clients) == 1


def test_codex_complete_payload_adds_vision_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _Stream([_completed("ok")])
    _clients, requests = _install_fake_openai(monkeypatch, [stream])
    provider = CodexOAuthProvider(model="gpt-6.3-astra", token_store=FakeStore())

    provider.complete_payload({"model": "gpt-6.3-astra", "input": []})

    assert requests[0]["prompt_cache_key"]


def test_default_provider_passes_reasoning_effort_to_codex() -> None:
    provider = default_provider("codex", reasoning_effort="low")

    assert isinstance(provider, CodexOAuthProvider)
    assert provider.reasoning_effort == "low"


def test_codex_provider_requires_account_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients, _requests = _install_fake_openai(monkeypatch, [])
    store = FakeStore(
        tokens=CodexTokens(
            access_token="tok-1", refresh_token="r", account_id=""
        )
    )
    provider = CodexOAuthProvider(
        model="gpt-6.3-astra", token_store=store
    )

    with pytest.raises(CodexAuthError, match="account id"):
        provider.complete_turn([Message("user", "hi")], [])
    assert clients == []


def test_codex_provider_honours_base_url_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SORA_CODEX_BASE_URL", "https://example.test/codex")
    provider = CodexOAuthProvider(token_store=FakeStore())

    assert provider.base_url == "https://example.test/codex"

    with pytest.raises(ProviderConfigError, match="plain HTTP"):
        CodexOAuthProvider(
            token_store=FakeStore(), base_url="http://example.test/codex"
        )


def test_default_provider_returns_codex_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SORA_CODEX_MODEL", raising=False)
    monkeypatch.delenv("SORA_CODEX_BASE_URL", raising=False)

    provider = default_provider("codex")
    named = default_provider("codex-oauth", model="gpt-6.2-sol")
    chat = default_provider("openai", api_key="k")

    assert isinstance(provider, CodexOAuthProvider)
    assert provider.model == "gpt-6.3-astra"
    assert isinstance(named, CodexOAuthProvider)
    assert named.model == "gpt-6.2-sol"
    assert isinstance(chat, OpenAIChatProvider)


def test_codex_catalog_entry() -> None:
    info = provider_info("codex")
    alias = provider_info("codex-oauth")

    assert info is not None
    assert alias is info
    assert info.oauth is True
    assert info.key_env == ""
    assert info.default_model == "gpt-6.3-astra"
    assert info.label == "Codex (ChatGPT sign-in)"
    assert is_provider_kind("codex")
    assert is_provider_kind("codex-oauth")
    assert context_window_for("codex", "gpt-6.3-astra") == 272_000
    assert context_window_for("codex", "gpt-6.2-sol") == 500_000
    assert supports_vision("codex", "gpt-6.3-astra") is True
    assert responses_api_required("codex", "gpt-6.3-astra") is True


def test_codex_vision_describer_sends_image_input() -> None:
    captured: list[dict] = []

    class FakeProvider:
        def complete_payload(self, payload):
            captured.append(payload)
            return ModelTurn(text="A cat on a mat")

    describer = CodexVisionDescriber("gpt-6.3-astra", FakeProvider())
    attachment = SimpleNamespace(data=b"\x89PNGdata", mime_type="image/png")

    description = describer.describe(attachment)

    assert description == "A cat on a mat"
    payload = captured[0]
    assert payload["model"] == "gpt-6.3-astra"
    content = payload["input"][0]["content"]
    assert content[0]["type"] == "input_text"
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"].startswith("data:image/png;base64,")


def test_codex_vision_describer_wraps_failures() -> None:
    class FailingProvider:
        def complete_payload(self, payload):
            raise RuntimeError("backend down")

    describer = CodexVisionDescriber("gpt-6.3-astra", FailingProvider())
    attachment = SimpleNamespace(data=b"img", mime_type="image/jpeg")

    with pytest.raises(FileUnderstandingError, match="vision request failed"):
        describer.describe(attachment)

    class EmptyProvider:
        def complete_payload(self, payload):
            return ModelTurn(text="  ")

    with pytest.raises(FileUnderstandingError, match="empty description"):
        CodexVisionDescriber("gpt-6.3-astra", EmptyProvider()).describe(
            attachment
        )


def test_provider_wake_gate_uses_provider_turn() -> None:
    captured: list[list[Message]] = []

    class FakeProvider:
        def complete_turn(self, messages, tools):
            captured.append(list(messages))
            assert tools == []
            return ModelTurn(text="no action")

    gate = ProviderWakeGate(FakeProvider())
    result = gate(
        {
            "run_id": "run-1",
            "transferred_days": ["2026-12-27"],
            "conflicts": [],
            "inferences": [],
            "actions": [],
        }
    )

    assert result == "no action"
    assert [message.role for message in captured[0]] == ["system", "user"]
    assert "Dream report:" in captured[0][1].content
