"""Tests for live provider resolution and the /reasoning command."""

from __future__ import annotations

import pytest

from sora_agent.channels.chat import ChatHandler
from sora_agent.channels.types import InboundMessage
from sora_agent.provider_resolver import ProviderControlError, ProviderResolver
from sora_agent.providers import ModelTurn, OpenAIChatProvider
from sora_agent.providers_responses import OpenAIResponsesProvider
from sora_agent.settings import (
    load_settings,
    recommended_settings,
    save_settings,
)


@pytest.fixture(autouse=True)
def _clean_effort_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SORA_REASONING_EFFORT", raising=False)


class PlainProvider:
    def complete_turn(self, messages, tools) -> ModelTurn:
        return ModelTurn(text="ok")


def _settings(
    model: str = "gpt-5.4-mini",
    *,
    kind: str = "openai",
    effort: str | None = None,
):
    settings = recommended_settings()
    settings.provider.kind = kind
    settings.provider.model = model
    settings.provider.reasoning_effort = effort
    return settings


def _inbound(text: str) -> InboundMessage:
    return InboundMessage("cli", "local", "unified", text)


def _loaded():
    loaded = load_settings()
    assert loaded is not None
    return loaded


def test_resolver_caches_provider_and_rebuilds_when_config_changes() -> None:
    settings = _settings("gpt-5.4-mini", effort="low")
    save_settings(settings)
    resolver = ProviderResolver(settings, {"OPENAI_API_KEY": "sk-test"})

    first = resolver.provider()
    assert resolver.provider() is first
    assert isinstance(first, OpenAIChatProvider)
    assert first.reasoning_effort == "low"

    updated = load_settings()
    assert updated is not None
    updated.provider.reasoning_effort = "high"
    save_settings(updated)

    second = resolver.provider()
    assert second is not first
    assert second.reasoning_effort == "high"


def test_resolver_reloads_secrets_when_the_file_changes(tmp_path) -> None:
    settings = _settings("gpt-5.4-mini")
    save_settings(settings)
    resolver = ProviderResolver(settings, {"OPENAI_API_KEY": "sk-old"})

    first = resolver.provider()
    assert first.api_key == "sk-old"

    (tmp_path / "secrets.env").write_text(
        "OPENAI_API_KEY=sk-new-rotated\n", encoding="utf-8"
    )
    second = resolver.provider()

    assert second is not first
    assert second.api_key == "sk-new-rotated"


def test_resolver_set_reasoning_effort_persists_and_validates() -> None:
    settings = _settings("gpt-5.4-mini")
    save_settings(settings)
    resolver = ProviderResolver(settings, {"OPENAI_API_KEY": "sk-test"})

    assert resolver.provider().reasoning_effort is None

    state = resolver.set_reasoning_effort("high")
    assert state.reasoning_effort == "high"
    assert _loaded().provider.reasoning_effort == "high"
    assert resolver.provider().reasoning_effort == "high"

    with pytest.raises(ProviderControlError, match="does not support"):
        resolver.set_reasoning_effort("xhigh")
    assert _loaded().provider.reasoning_effort == "high"

    state = resolver.set_reasoning_effort("default")
    assert state.reasoning_effort is None
    assert _loaded().provider.reasoning_effort is None


def test_resolver_set_options_changes_model_and_effort() -> None:
    settings = _settings("gpt-5.4-mini")
    save_settings(settings)
    resolver = ProviderResolver(settings, {"OPENAI_API_KEY": "sk-test"})

    state = resolver.set_options(
        model="gpt-6.3-astra", reasoning_effort="high"
    )

    assert state.model == "gpt-6.3-astra"
    assert state.reasoning_effort == "high"
    assert state.supported_efforts == ("low", "medium", "high", "xhigh", "max")
    saved = _loaded()
    assert saved.provider.model == "gpt-6.3-astra"
    assert saved.provider.reasoning_effort == "high"
    assert isinstance(resolver.provider(), OpenAIResponsesProvider)


def test_resolver_set_options_resets_model_and_validates() -> None:
    settings = _settings("gpt-6.3-astra", effort="high")
    save_settings(settings)
    resolver = ProviderResolver(settings, {"OPENAI_API_KEY": "sk-test"})

    assert resolver.set_options(model=None).model == "gpt-5.4-mini"

    with pytest.raises(ProviderControlError, match="nothing to update"):
        resolver.set_options()
    with pytest.raises(ProviderControlError, match="non-empty string"):
        resolver.set_options(model="   ")
    with pytest.raises(ProviderControlError, match="does not accept"):
        resolver.set_options(model="gpt-4o")

    state = resolver.set_options(
        model="gpt-6.3-astra", reasoning_effort="xhigh"
    )
    assert state.model == "gpt-6.3-astra"
    assert state.reasoning_effort == "xhigh"


def test_resolver_rejects_effort_for_model_without_support() -> None:
    settings = _settings("gpt-4o")
    save_settings(settings)
    resolver = ProviderResolver(settings, {"OPENAI_API_KEY": "sk-test"})

    with pytest.raises(ProviderControlError, match="does not accept"):
        resolver.set_reasoning_effort("high")


def test_resolver_rejects_setting_when_env_override_is_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings("gpt-5.4-mini")
    save_settings(settings)
    monkeypatch.setenv("SORA_REASONING_EFFORT", "medium")
    resolver = ProviderResolver(settings, {"OPENAI_API_KEY": "sk-test"})

    assert resolver.state().reasoning_effort == "medium"
    with pytest.raises(ProviderControlError, match="SORA_REASONING_EFFORT"):
        resolver.set_reasoning_effort("high")


def test_resolver_reports_codex_model_default_effort() -> None:
    settings = _settings("gpt-6.3-astra", kind="codex")
    save_settings(settings)
    resolver = ProviderResolver(settings, {})

    state = resolver.state()

    assert state.model == "gpt-6.3-astra"
    assert state.default_effort == "low"
    assert state.effective_effort == "low"
    assert state.supported_efforts == ("low", "medium", "high", "xhigh", "max")


def test_reasoning_command_sets_clears_and_reports_effort() -> None:
    settings = _settings("gpt-5.4-mini")
    save_settings(settings)
    resolver = ProviderResolver(settings, {"OPENAI_API_KEY": "sk-test"})
    handler = ChatHandler(
        resolver.provider(),
        clock=False,
        quality=False,
        delegate=False,
        provider_resolver=resolver,
    )

    status = handler.handle_command(_inbound("/reasoning"))
    assert status is not None
    assert "gpt-5.4-mini" in status
    assert "low, medium, high" in status

    reply = handler.handle_command(_inbound("/reasoning high"))
    assert reply == "Reasoning effort set to high for gpt-5.4-mini."
    assert _loaded().provider.reasoning_effort == "high"
    # The handler swapped in the rebuilt provider.
    assert handler._base_provider.reasoning_effort == "high"

    invalid = handler.handle_command(_inbound("/reasoning xhigh"))
    assert invalid is not None and "does not support" in invalid
    assert _loaded().provider.reasoning_effort == "high"

    reset = handler.handle_command(_inbound("/reasoning default"))
    assert reset == "Reasoning effort reset to the model default."
    assert _loaded().provider.reasoning_effort is None
    assert handler._base_provider.reasoning_effort is None


def test_reasoning_command_without_resolver_reports_unavailable() -> None:
    handler = ChatHandler(PlainProvider(), clock=False, quality=False)

    reply = handler.handle_command(_inbound("/reasoning low"))

    assert reply is not None and "not available" in reply


def test_handler_refreshes_provider_after_external_config_edit() -> None:
    settings = _settings("gpt-5.4-mini", effort="low")
    save_settings(settings)
    resolver = ProviderResolver(settings, {"OPENAI_API_KEY": "sk-test"})
    handler = ChatHandler(
        resolver.provider(),
        clock=False,
        quality=False,
        delegate=False,
        provider_resolver=resolver,
    )

    updated = load_settings()
    assert updated is not None
    updated.provider.reasoning_effort = "high"
    save_settings(updated)

    handler._refresh_provider()

    assert handler._base_provider.reasoning_effort == "high"
