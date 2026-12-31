"""Tests for settings-driven runtime construction and precedence."""

from __future__ import annotations

import pytest

from sora_agent.memory.config import MemoryConfig
from sora_agent.memory.wake import ProviderWakeGate
from sora_agent.providers import MockProvider, ProviderConfigError
from sora_agent.providers_codex import CodexOAuthProvider, CodexVisionDescriber
from sora_agent.runtime_setup import (
    approval_mode,
    build_calendar,
    build_file_understander,
    build_identity,
    build_memory,
    build_provider,
    build_registry,
    build_scheduled_runner,
    build_sessions,
    clock_enabled,
    context_window,
    desktop_settings,
    feature_enabled,
    load_runtime,
    memory_enabled,
    provider_kind,
    quality_enabled,
    resolve_api_key,
    scheduled_enabled,
    scheduled_interval_hours,
)
from sora_agent.settings import (
    MemorySettings,
    advanced_settings,
    recommended_settings,
    save_settings,
)

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_build_file_understander_respects_disabled_and_env(monkeypatch):
    monkeypatch.delenv("SORA_FILES", raising=False)
    settings = advanced_settings()

    assert build_file_understander(settings) is None

    monkeypatch.setenv("SORA_FILES", "1")
    assert build_file_understander(settings) is not None


def test_build_file_understander_auto_selects_a_vision_model():
    understander = build_file_understander(
        recommended_settings(), {"OPENAI_API_KEY": "sk-test"}
    )

    assert understander is not None
    assert understander.vision is not None
    assert understander.vision.config.model == "gpt-5.4-mini"


def test_build_file_understander_uses_an_explicit_vision_model(monkeypatch):
    monkeypatch.setenv("SORA_VISION_MODEL", "vision-x")

    understander = build_file_understander(recommended_settings())

    assert understander is not None
    assert understander.vision is not None
    assert understander.vision.config.model == "vision-x"


def test_build_file_understander_reads_limits_from_environment(monkeypatch):
    monkeypatch.setenv("SORA_FILES_MAX_BYTES", "1234")
    monkeypatch.setenv("SORA_FILES_MAX_CHARS", "600")
    monkeypatch.setenv("SORA_FILES_TOTAL_MAX_CHARS", "1200")

    understander = build_file_understander(recommended_settings())

    assert understander is not None
    assert understander.max_file_bytes == 1234
    assert understander.max_chars == 600
    assert understander.total_max_chars == 1200


def test_build_file_understander_skips_auto_vision_for_a_text_model():
    settings = recommended_settings()
    settings.provider.kind = "deepseek"
    settings.provider.model = "deepseek-v4-pro"

    understander = build_file_understander(
        settings, secrets={"DEEPSEEK_API_KEY": "sk-test"}
    )

    assert understander is not None
    assert understander.vision is None


def test_build_file_understander_selects_deepseek_flash_vision():
    settings = recommended_settings()
    settings.provider.kind = "deepseek"
    settings.provider.model = "deepseek-flash"

    understander = build_file_understander(
        settings, secrets={"DEEPSEEK_API_KEY": "sk-test"}
    )

    assert understander is not None
    assert understander.vision is not None
    assert understander.vision.config.model == "deepseek-flash"


def test_build_file_understander_selects_qwen4_max_vision():
    settings = recommended_settings()
    settings.provider.kind = "qwen"
    settings.provider.model = "qwen4-max"

    understander = build_file_understander(
        settings, secrets={"DASHSCOPE_API_KEY": "sk-test"}
    )

    assert understander is not None
    assert understander.vision is not None
    assert understander.vision.config.model == "qwen4-max"


def test_build_file_understander_selects_codex_vision_describer():
    settings = recommended_settings()
    settings.provider.kind = "codex"
    settings.provider.model = "gpt-6.3-astra"

    understander = build_file_understander(settings, secrets={})

    assert understander is not None
    assert isinstance(understander.vision, CodexVisionDescriber)
    assert understander.vision.model == "gpt-6.3-astra"


def test_build_provider_supports_codex_without_an_api_key():
    settings = recommended_settings()
    settings.provider.kind = "codex"
    settings.provider.model = "gpt-6.3-astra"

    provider = build_provider(settings, {})

    assert isinstance(provider, CodexOAuthProvider)
    assert provider.model == "gpt-6.3-astra"


def test_build_file_understander_skips_auto_vision_for_responses_only_model():
    settings = recommended_settings()
    settings.provider.kind = "openai"
    settings.provider.model = "gpt-6.3-astra"

    understander = build_file_understander(
        settings, secrets={"OPENAI_API_KEY": "sk-test"}
    )

    assert understander is not None
    assert understander.vision is None


def test_build_file_understander_honours_provider_overrides():
    settings = recommended_settings()
    settings.provider.kind = "mock"
    settings.provider.model = "mock"

    understander = build_file_understander(
        settings, kind="openai", model="gpt-5.4-mini"
    )

    assert understander is not None
    assert understander.vision is not None
    assert understander.vision.config.base_url == "https://api.openai.com/v1"


def test_load_runtime_without_a_config_uses_legacy_defaults(tmp_path):
    settings, secrets, configured = load_runtime(
        tmp_path / "missing.json", tmp_path / "missing.env"
    )

    assert configured is False
    assert settings.setup.mode == "legacy"
    assert settings.provider.kind == "mock"
    assert settings.features.memory.enabled is False
    assert secrets == {}


def test_load_runtime_accepts_caller_fallback(tmp_path):
    settings, secrets, configured = load_runtime(
        tmp_path / "missing.json",
        tmp_path / "missing.env",
        fallback=desktop_settings,
    )

    assert configured is False
    assert settings.provider.kind == "mock"
    assert settings.features.memory.enabled is True
    assert settings.features.identity is True
    assert secrets == {}


def test_desktop_settings_enable_local_features_only():
    settings = desktop_settings()

    assert settings.features.memory.enabled is True
    assert settings.features.files.enabled is True
    assert settings.features.identity is True
    assert settings.features.sessions is True
    assert settings.features.clock is True
    assert settings.features.calendar is True
    assert settings.features.streaming is True
    assert settings.features.quality is True
    assert settings.provider.kind == "mock"


def test_load_runtime_reads_a_saved_config_and_secrets(tmp_path):
    config = tmp_path / "config.json"
    secrets_path = tmp_path / "secrets.env"
    settings = recommended_settings()
    settings.agent.name = "Nimbus"
    save_settings(settings, config)
    secrets_path.write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")

    loaded, secrets, configured = load_runtime(config, secrets_path)

    assert configured is True
    assert loaded.agent.name == "Nimbus"
    assert secrets == {"OPENAI_API_KEY": "sk-test"}


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


def test_provider_kind_uses_environment_then_settings(monkeypatch):
    settings = recommended_settings()
    settings.provider.kind = "deepseek"

    monkeypatch.delenv("SORA_PROVIDER", raising=False)
    assert provider_kind(settings) == "deepseek"

    monkeypatch.setenv("SORA_PROVIDER", "qwen")
    assert provider_kind(settings) == "qwen"


def test_build_provider_honours_explicit_values_environment_and_settings(
    monkeypatch,
):
    settings = recommended_settings()
    settings.provider.kind = "openai"
    settings.provider.model = "config-model"
    settings.provider.temperature = 0.4

    monkeypatch.delenv("SORA_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("SORA_TEMPERATURE", raising=False)

    configured = build_provider(settings, api_key="key")
    assert configured.model == "config-model"
    assert configured.temperature == 0.4

    monkeypatch.setenv("OPENAI_MODEL", "env-model")
    monkeypatch.setenv("SORA_TEMPERATURE", "1.2")
    from_env = build_provider(settings, api_key="key")
    assert from_env.model == "env-model"
    assert from_env.temperature == 1.2

    explicit = build_provider(
        settings, api_key="key", model="cli-model", temperature=0.0
    )
    assert explicit.model == "cli-model"
    assert explicit.temperature == 0.0


def test_build_provider_resolves_reasoning_effort(monkeypatch):
    settings = recommended_settings()
    settings.provider.kind = "openai"
    settings.provider.model = "gpt-5.4-mini"
    settings.provider.reasoning_effort = "low"

    monkeypatch.delenv("SORA_PROVIDER", raising=False)
    monkeypatch.delenv("SORA_REASONING_EFFORT", raising=False)

    assert build_provider(settings, api_key="key").reasoning_effort == "low"

    monkeypatch.setenv("SORA_REASONING_EFFORT", "high")
    assert build_provider(settings, api_key="key").reasoning_effort == "high"

    explicit = build_provider(settings, api_key="key", reasoning_effort="max")
    assert explicit.reasoning_effort == "max"


def test_build_provider_reads_a_key_from_secrets(monkeypatch):
    settings = recommended_settings()
    settings.provider.kind = "openai"

    monkeypatch.delenv("SORA_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    provider = build_provider(settings, {"OPENAI_API_KEY": "sk-from-file"})

    assert provider.api_key == "sk-from-file"


def test_build_provider_environment_key_wins_over_secrets(monkeypatch):
    settings = recommended_settings()
    settings.provider.kind = "openai"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")

    provider = build_provider(settings, {"OPENAI_API_KEY": "sk-from-file"})

    assert provider.api_key == "sk-from-env"


def test_build_provider_supports_mock_and_custom(monkeypatch):
    mock_settings = advanced_settings()
    mock_settings.provider.kind = "mock"
    monkeypatch.delenv("SORA_PROVIDER", raising=False)
    assert isinstance(build_provider(mock_settings), MockProvider)

    custom = advanced_settings()
    custom.provider.kind = "custom"
    custom.provider.base_url = "https://example.test/v1"
    provider = build_provider(custom, api_key="key")
    assert provider.base_url == "https://example.test/v1"

    custom.provider.base_url = None
    with pytest.raises(ProviderConfigError, match="base_url"):
        build_provider(custom, api_key="key")


def test_scheduled_settings_helpers_and_runner(monkeypatch):
    settings = recommended_settings()
    monkeypatch.delenv("SORA_SCHEDULED", raising=False)
    monkeypatch.delenv("SORA_SCHEDULED_INTERVAL_HOURS", raising=False)

    assert scheduled_enabled(settings) is False
    settings.features.scheduled.enabled = True
    settings.features.scheduled.interval_hours = 2
    assert scheduled_enabled(settings) is True
    assert scheduled_interval_hours(settings) == 2.0

    monkeypatch.setenv("SORA_SCHEDULED_INTERVAL_HOURS", "0.25")
    assert scheduled_interval_hours(settings) == 1.0
    monkeypatch.setenv("SORA_SCHEDULED", "0")
    assert scheduled_enabled(settings) is False

    runner = build_scheduled_runner(settings, provider=MockProvider())
    assert runner.interval_hours == 1.0
    # Recommended settings enable the calendar, so calendar_list is allowed;
    # no memory hook was passed, so memory_recall is simply absent.
    assert [tool.name for tool in runner.registry.all()] == ["calendar_list"]


def test_resolve_api_key_uses_environment_before_secrets(monkeypatch):
    settings = recommended_settings()
    settings.provider.kind = "deepseek"

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert resolve_api_key(settings, {"DEEPSEEK_API_KEY": "file"}) == "file"

    monkeypatch.setenv("DEEPSEEK_API_KEY", "env")
    assert resolve_api_key(settings, {"DEEPSEEK_API_KEY": "file"}) == "env"


# ---------------------------------------------------------------------------
# Feature switches and limits
# ---------------------------------------------------------------------------


def test_feature_switch_uses_environment_before_settings(monkeypatch):
    settings = advanced_settings()
    settings.features.quality = True

    monkeypatch.delenv("SORA_QUALITY", raising=False)
    assert feature_enabled(settings, "quality", "SORA_QUALITY") is True

    monkeypatch.setenv("SORA_QUALITY", "0")
    assert feature_enabled(settings, "quality", "SORA_QUALITY") is False


def test_switching_settings_does_not_override_the_environment(monkeypatch):
    settings = recommended_settings()

    monkeypatch.setenv("SORA_MEMORY", "0")
    assert memory_enabled(settings) is False
    monkeypatch.setenv("SORA_MEMORY", "1")
    assert memory_enabled(settings) is True

    monkeypatch.setenv("SORA_QUALITY", "off")
    assert quality_enabled(settings) is False
    monkeypatch.setenv("SORA_CLOCK", "off")
    assert clock_enabled(settings) is False


def test_approval_mode_is_env_overridable(monkeypatch):
    settings = recommended_settings()

    monkeypatch.delenv("SORA_APPROVAL", raising=False)
    assert approval_mode(settings) == "ask"

    monkeypatch.setenv("SORA_APPROVAL", "off")
    assert approval_mode(settings) == "off"

    settings.features.approval = "off"
    monkeypatch.delenv("SORA_APPROVAL", raising=False)
    assert approval_mode(settings) == "off"


def test_context_window_uses_environment_override_and_a_minimum(monkeypatch):
    settings = recommended_settings()
    settings.provider.context_window = 32_000

    monkeypatch.delenv("SORA_CONTEXT_WINDOW", raising=False)
    assert context_window(settings) == 32_000

    monkeypatch.setenv("SORA_CONTEXT_WINDOW", "500")
    assert context_window(settings) == 1_000


# ---------------------------------------------------------------------------
# Subsystems
# ---------------------------------------------------------------------------


def test_identity_respects_settings_and_environment(monkeypatch, tmp_path):
    settings = recommended_settings()
    settings.features.identity = False
    monkeypatch.delenv("SORA_IDENTITY", raising=False)
    assert build_identity(settings) is None

    settings.features.identity = True
    monkeypatch.setenv("SORA_IDENTITY", "0")
    assert build_identity(settings) is None

    monkeypatch.delenv("SORA_IDENTITY", raising=False)
    settings.paths.identity_root = str(tmp_path / "identity")
    store = build_identity(settings)
    assert store is not None
    assert store.config.root == tmp_path / "identity"


def test_registry_starts_empty():
    settings = advanced_settings()
    assert build_registry(settings).all() == []


def test_sessions_can_be_disabled_or_pointed_at_a_directory(monkeypatch, tmp_path):
    settings = recommended_settings()
    monkeypatch.delenv("SORA_SESSIONS", raising=False)
    monkeypatch.delenv("SORA_SESSIONS_ROOT", raising=False)

    settings.features.sessions = False
    assert build_sessions(settings) is None

    settings.features.sessions = True
    settings.paths.session_root = str(tmp_path / "session")
    store = build_sessions(settings)
    assert store is not None
    assert store.root == tmp_path / "session"


def test_calendar_can_be_disabled(monkeypatch):
    settings = advanced_settings()
    monkeypatch.delenv("SORA_CALENDAR", raising=False)
    assert build_calendar(settings) is False

    settings.features.calendar = True
    store = build_calendar(settings)
    assert store is not None


def test_memory_settings_reach_the_memory_config(monkeypatch, tmp_path):
    monkeypatch.delenv("SORA_MEMORY", raising=False)
    monkeypatch.delenv("SORA_MEMORY_RECALL_TOP_K", raising=False)
    monkeypatch.delenv("SORA_MEMORY_RECALL_MAX_CHARS", raising=False)
    monkeypatch.delenv("SORA_MEMORY_DREAM_AUTO", raising=False)

    config = MemoryConfig.from_settings(
        {
            "enabled": True,
            "recall_top_k": 4,
            "recall_max_chars": 900,
            "retrieval_mode": "lexical",
            "dream": False,
        },
        root=tmp_path / "memory",
    )

    assert config.enabled is True
    assert config.root == tmp_path / "memory"
    assert config.recall_top_k == 4
    assert config.recall_max_chars == 900
    assert config.recall_retrieval_mode == "lexical"
    assert config.dream_auto is False


def test_memory_environment_wins_over_saved_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("SORA_MEMORY", "1")
    monkeypatch.setenv("SORA_MEMORY_RECALL_TOP_K", "2")
    monkeypatch.delenv("SORA_MEMORY_DREAM_AUTO", raising=False)

    config = MemoryConfig.from_settings(
        {"enabled": True, "recall_top_k": 9, "dream": False},
        root=tmp_path / "memory",
    )

    assert config.enabled is True
    assert config.recall_top_k == 2


def test_disabled_memory_builds_no_hook(monkeypatch, tmp_path):
    settings = advanced_settings()
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.setenv("SORA_MEMORY", "0")

    assert build_memory(settings, identity=None, secrets={}) is None


def test_memory_hook_uses_the_configured_root(monkeypatch, tmp_path):
    settings = recommended_settings()
    settings.features.memory = MemorySettings(
        enabled=True,
        sidecar=False,
        auto_download=False,
        dream=False,
        backup=False,
        wake=False,
    )
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.setenv("SORA_MEMORY", "1")
    monkeypatch.delenv("SORA_MEMORY_DREAM_AUTO", raising=False)

    hook = build_memory(settings, identity=None, secrets={})

    assert hook is not None
    try:
        assert hook.config.root == tmp_path / "memory"
        assert hook.config.enabled is True
        assert hook.config.wake_model == ""
    finally:
        hook.close()


def test_memory_wake_uses_provider_gate_for_codex(monkeypatch, tmp_path):
    settings = recommended_settings()
    settings.provider.kind = "codex"
    settings.provider.model = "gpt-6.3-astra"
    settings.features.memory = MemorySettings(
        enabled=True,
        sidecar=False,
        auto_download=False,
        dream=False,
        backup=False,
        wake=True,
    )
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.setenv("SORA_MEMORY", "1")
    monkeypatch.delenv("SORA_MEMORY_WAKE_MODEL", raising=False)

    hook = build_memory(settings, identity=None, secrets={})

    assert hook is not None
    try:
        assert isinstance(hook._wake, ProviderWakeGate)
        provider = hook._wake.provider
        assert isinstance(provider, CodexOAuthProvider)
        assert provider.model == "gpt-6.3-astra"
    finally:
        hook.close()


def test_memory_wake_codex_honours_wake_model_override(monkeypatch, tmp_path):
    settings = recommended_settings()
    settings.provider.kind = "codex"
    settings.provider.model = "gpt-6.3-astra"
    settings.features.memory = MemorySettings(
        enabled=True,
        sidecar=False,
        auto_download=False,
        dream=False,
        backup=False,
        wake=True,
    )
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.setenv("SORA_MEMORY", "1")
    monkeypatch.setenv("SORA_MEMORY_WAKE_MODEL", "gpt-6.2-sol")

    hook = build_memory(settings, identity=None, secrets={})

    assert hook is not None
    try:
        assert isinstance(hook._wake, ProviderWakeGate)
        assert hook._wake.provider.model == "gpt-6.2-sol"
    finally:
        hook.close()


def test_memory_wake_is_disabled_for_a_responses_only_model(monkeypatch, tmp_path):
    settings = recommended_settings()
    settings.provider.kind = "openai"
    settings.provider.model = "gpt-6.3-astra"
    settings.features.memory = MemorySettings(
        enabled=True,
        sidecar=False,
        auto_download=False,
        dream=False,
        backup=False,
        wake=True,
    )
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.setenv("SORA_MEMORY", "1")
    monkeypatch.delenv("SORA_MEMORY_WAKE_MODEL", raising=False)

    hook = build_memory(
        settings,
        identity=None,
        secrets={"OPENAI_API_KEY": "sk-test"},
    )

    assert hook is not None
    try:
        assert hook.config.wake_model == ""
    finally:
        hook.close()


def test_memory_wake_uses_an_explicit_chat_model_for_responses_provider(
    monkeypatch, tmp_path
):
    settings = recommended_settings()
    settings.provider.kind = "openai"
    settings.provider.model = "gpt-6.3-astra"
    settings.features.memory = MemorySettings(
        enabled=True,
        sidecar=False,
        auto_download=False,
        dream=False,
        backup=False,
        wake=True,
    )
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.setenv("SORA_MEMORY", "1")
    monkeypatch.setenv("SORA_MEMORY_WAKE_MODEL", "gpt-5.4-mini")

    hook = build_memory(
        settings,
        identity=None,
        secrets={"OPENAI_API_KEY": "sk-test"},
    )

    assert hook is not None
    try:
        assert hook.config.wake_model == "gpt-5.4-mini"
        assert hook.config.wake_api_key == "sk-test"
    finally:
        hook.close()


def test_disabled_memory_falls_back_to_daily_only(monkeypatch, tmp_path):
    settings = advanced_settings()
    settings.features.memory.enabled = False
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.delenv("SORA_MEMORY", raising=False)

    hook = build_memory(settings, identity=None, secrets={}, auto_dream=False)
    assert hook is not None
    try:
        assert hook.config.daily_only is True
        assert hook.config.enabled is True
    finally:
        hook.close()


def test_memory_consolidator_uses_main_provider_model(monkeypatch, tmp_path):
    from sora_agent.memory.consolidate_llm import ProviderConsolidator

    settings = recommended_settings()
    settings.provider.kind = "openai"
    settings.provider.model = "gpt-6.3-astra"
    settings.features.memory = MemorySettings(
        enabled=True,
        sidecar=False,
        auto_download=False,
        dream=False,
        backup=False,
        wake=False,
    )
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.setenv("SORA_MEMORY", "1")

    hook = build_memory(
        settings, identity=None, secrets={"OPENAI_API_KEY": "sk-test"}
    )
    assert hook is not None
    try:
        assert isinstance(hook._consolidator, ProviderConsolidator)
        assert hook._consolidator.provider.model == "gpt-6.3-astra"
    finally:
        hook.close()


def test_memory_consolidator_honours_dream_model_override(monkeypatch, tmp_path):
    from sora_agent.memory.consolidate_llm import ProviderConsolidator

    settings = recommended_settings()
    settings.provider.kind = "openai"
    settings.provider.model = "gpt-6.3-astra"
    settings.features.memory = MemorySettings(
        enabled=True,
        sidecar=False,
        auto_download=False,
        dream=False,
        backup=False,
        wake=False,
        dream_model="gpt-5.6-luna",
    )
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.setenv("SORA_MEMORY", "1")

    hook = build_memory(
        settings, identity=None, secrets={"OPENAI_API_KEY": "sk-test"}
    )
    assert hook is not None
    try:
        assert isinstance(hook._consolidator, ProviderConsolidator)
        assert hook._consolidator.provider.model == "gpt-5.6-luna"
        assert hook.config.dream_model == "gpt-5.6-luna"
    finally:
        hook.close()


def test_memory_consolidator_uses_heuristic_for_mock_and_explicit_mode(
    monkeypatch, tmp_path
):
    from sora_agent.memory.consolidate_llm import HeuristicConsolidator

    settings = recommended_settings()
    settings.features.memory = MemorySettings(
        enabled=True,
        sidecar=False,
        auto_download=False,
        dream=False,
        backup=False,
        wake=False,
    )
    settings.paths.memory_root = str(tmp_path / "memory")
    monkeypatch.setenv("SORA_MEMORY", "1")
    monkeypatch.delenv("SORA_PROVIDER", raising=False)
    monkeypatch.delenv("SORA_MEMORY_CONSOLIDATION_MODE", raising=False)

    hook = build_memory(settings, identity=None, secrets={})
    assert hook is not None
    try:
        assert isinstance(hook._consolidator, HeuristicConsolidator)
    finally:
        hook.close()

    settings.provider.kind = "openai"
    settings.provider.model = "gpt-6.3-astra"
    settings.features.memory.consolidation_mode = "heuristic"
    hook2 = build_memory(
        settings, identity=None, secrets={"OPENAI_API_KEY": "sk-test"}
    )
    assert hook2 is not None
    try:
        assert isinstance(hook2._consolidator, HeuristicConsolidator)
    finally:
        hook2.close()
