"""Build runtime objects from settings, preserving environment precedence.

Both ``sora-gateway`` and the new ``sora`` CLI use this module, so a saved
configuration means the same thing everywhere.  Keep it standard-library-only
and import optional subsystems lazily.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from .model_catalog import (
    FALLBACK_CONTEXT_WINDOW,
    base_env,
    canonical_kind,
    default_base_url,
    default_model,
    is_provider_kind,
    key_env,
    model_env,
    model_info,
    provider_info,
    responses_api_required,
)
from .providers import ProviderConfigError, default_provider
from .settings import (
    FileSettings,
    MemorySettings,
    Settings,
    env_flag,
    env_float,
    env_int,
    legacy_settings,
    load_secrets,
    load_settings,
)

_OPENAI_COMPATIBLE = frozenset(
    {"openai", "azure", "deepseek", "ds", "qwen", "dashscope", "custom"}
)


def load_runtime(
    path: str | Path | None = None,
    secrets_path: str | Path | None = None,
    *,
    fallback: Callable[[], Settings] | None = None,
) -> tuple[Settings, dict[str, str], bool]:
    """Return ``(settings, secrets, configured)``.

    With no config file the legacy gateway defaults are returned and
    ``configured`` is ``False``.  That is what keeps an environment-only
    install behaving exactly as before.  A caller that needs different
    first-run defaults (the desktop bridge) can pass a ``fallback`` factory.
    """
    settings = load_settings(path)
    configured = settings is not None
    if settings is None:
        settings = fallback() if fallback is not None else legacy_settings()
    return settings, load_secrets(secrets_path), configured


def desktop_settings() -> Settings:
    """First-run defaults for the SoraDesk bridge.

    The desktop app should feel like an assistant even before ``sora setup``:
    memory, identity, files, sessions, the clock/calendar, and streaming are on,
    while the provider stays offline (``mock``) until the user configures a real
    model.  The core tool pack is enabled; the desktop may register more.
    """
    settings = legacy_settings()
    settings.features.memory = MemorySettings()
    settings.features.files = FileSettings()
    settings.features.tools = True
    settings.features.identity = True
    settings.features.clock = True
    settings.features.calendar = True
    settings.features.sessions = True
    settings.features.streaming = True
    settings.features.approval = "ask"
    settings.features.quality = True
    return settings


def provider_kind(settings: Settings) -> str:
    explicit = os.getenv("SORA_PROVIDER", "").strip()
    if explicit:
        return explicit.lower()
    return (settings.provider.kind or "mock").lower()


def _catalog_kind(kind: str) -> str:
    return canonical_kind(kind)


def effective_model(settings: Settings) -> str:
    """Return the model id after environment/provider overrides."""
    resolved_kind = provider_kind(settings)
    catalog_kind = _catalog_kind(resolved_kind)
    same_as_config = resolved_kind == (settings.provider.kind or "").lower()
    return (
        os.getenv(model_env(catalog_kind), "").strip()
        or (settings.provider.model if same_as_config else "")
        or default_model(catalog_kind)
    )


def clean_reasoning_effort(value: Any) -> str | None:
    """Normalize a reasoning effort value; ``None`` means model default."""
    if value is None:
        return None
    folded = str(value).strip().lower()
    if not folded or folded in {"default", "auto", "none", "off"}:
        return None
    return folded


def effective_reasoning_effort(
    settings: Settings,
    *,
    reasoning_effort: str | None = None,
    kind: str | None = None,
) -> str | None:
    """Resolve the active effort override (explicit > env > config)."""
    if reasoning_effort is not None:
        return clean_reasoning_effort(reasoning_effort)
    env_value = clean_reasoning_effort(os.getenv("SORA_REASONING_EFFORT", ""))
    if env_value:
        return env_value
    resolved_kind = (kind or provider_kind(settings)).lower()
    if resolved_kind != (settings.provider.kind or "").lower():
        return None
    return settings.provider.reasoning_effort


def build_provider(
    settings: Settings,
    secrets: Mapping[str, str] | None = None,
    *,
    kind: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    reasoning_effort: str | None = None,
) -> Any:
    """Build the configured provider with env overrides applied."""
    secrets = secrets or {}
    env_kind = os.getenv("SORA_PROVIDER", "").strip().lower()
    resolved_kind = (kind or env_kind or settings.provider.kind or "mock").lower()
    same_as_config = resolved_kind == (settings.provider.kind or "").lower()

    catalog_kind = _catalog_kind(resolved_kind)

    resolved_model = (
        model
        or os.getenv(model_env(catalog_kind), "").strip()
        or (settings.provider.model if same_as_config else "")
        or default_model(catalog_kind)
    )
    resolved_base = (
        base_url
        or os.getenv(base_env(catalog_kind), "").strip()
        or (settings.provider.base_url if same_as_config else None)
        or default_base_url(catalog_kind)
    )
    resolved_key = (
        api_key
        or os.getenv(key_env(catalog_kind), "").strip()
        or secrets.get(key_env(catalog_kind), "").strip()
        or None
    )
    env_temperature = env_float("SORA_TEMPERATURE")
    resolved_temperature = (
        temperature
        if temperature is not None
        else (
            env_temperature
            if env_temperature is not None
            else settings.provider.temperature
        )
    )
    env_timeout = env_float("SORA_PROVIDER_TIMEOUT")
    resolved_timeout = (
        timeout
        if timeout is not None
        else (
            env_timeout if env_timeout is not None else settings.limits.provider_timeout
        )
    )
    resolved_effort = effective_reasoning_effort(
        settings, reasoning_effort=reasoning_effort, kind=resolved_kind
    )

    if resolved_kind in {"mock", "demo"}:
        return default_provider("mock", timeout=resolved_timeout)
    if not is_provider_kind(resolved_kind):
        raise ProviderConfigError(
            f"unknown provider kind: {resolved_kind!r} "
            "(set provider.kind or SORA_PROVIDER to a supported provider)"
        )
    return default_provider(
        resolved_kind,
        timeout=resolved_timeout,
        model=resolved_model or None,
        api_key=resolved_key,
        base_url=resolved_base or None,
        temperature=resolved_temperature,
        reasoning_effort=resolved_effort,
    )


def context_window(settings: Settings) -> int:
    override = env_int("SORA_CONTEXT_WINDOW")
    value = override if override is not None else settings.provider.context_window
    return max(1_000, int(value or FALLBACK_CONTEXT_WINDOW))


def provider_label(settings: Settings) -> str:
    kind = provider_kind(settings)
    info = provider_info(kind)
    return info.label if info is not None else kind


def openai_compatible_base(settings: Settings) -> str | None:
    """Return the base URL the wake reviewer should call, if any."""
    kind = provider_kind(settings)
    if kind not in _OPENAI_COMPATIBLE:
        return None
    catalog_kind = _catalog_kind(kind)
    return (
        os.getenv(base_env(catalog_kind), "").strip()
        or settings.provider.base_url
        or default_base_url(catalog_kind)
    )


def resolve_api_key(
    settings: Settings, secrets: Mapping[str, str] | None = None
) -> str:
    secrets = secrets or {}
    kind = provider_kind(settings)
    catalog_kind = _catalog_kind(kind)
    env_name = key_env(catalog_kind)
    return os.getenv(env_name, "").strip() or secrets.get(env_name, "").strip() or ""


def build_identity(settings: Settings, *, enabled: bool | None = None) -> Any:
    """Build the identity store, or return ``None`` when disabled."""
    from .identity import default_identity

    return default_identity(
        enabled=(bool(settings.features.identity) if enabled is None else enabled),
        root=settings.paths.identity_root,
    )


def state_root_path(settings: Settings) -> Path:
    """Return the configured session-state root."""
    configured = os.getenv("SORA_STATE_ROOT", "").strip()
    root = configured or settings.paths.state_root
    return Path(root).expanduser() if root else Path.home() / ".sora_agent" / "state"


def memory_daily_dir(settings: Settings) -> Path:
    """Return the daily-memory directory used by the memory subsystem."""
    configured = os.getenv("SORA_MEMORY_ROOT", "").strip()
    root = configured or settings.paths.memory_root
    base = Path(root).expanduser() if root else Path.home() / ".sora_agent"
    return base / "memory" / "daily"


def build_state(settings: Settings, session_key: str) -> Any:
    """Build a session-state manager, or return ``None`` when disabled."""
    if not feature_enabled(settings, "state", "SORA_STATE"):
        return None
    from .state import StateConfig, StateManager, state_session_id

    return StateManager(
        state_session_id(session_key),
        StateConfig(root=state_root_path(settings)),
    )


def build_calendar(settings: Settings) -> Any:
    if not feature_enabled(settings, "calendar", "SORA_CALENDAR"):
        return False
    from .calendar import default_calendar

    path = os.getenv("SORA_CALENDAR_DB", "").strip() or settings.paths.calendar_db
    return default_calendar(path)


def build_sessions(settings: Settings) -> Any:
    if not feature_enabled(settings, "sessions", "SORA_SESSIONS"):
        return None
    from .channels.sessions import UnifiedSessionStore, migrate_session_history

    configured = (
        os.getenv("SORA_SESSION_ROOT", "").strip()
        or os.getenv("SORA_SESSIONS_ROOT", "").strip()
    )
    root = configured or settings.paths.session_root
    store = UnifiedSessionStore(
        Path(root).expanduser() if root else None,
        max_messages=settings.limits.max_history_messages,
    )
    try:
        migrate_session_history(
            store,
            daily_dir=memory_daily_dir(settings),
            state_root=state_root_path(settings),
        )
    except Exception:
        import logging

        logging.getLogger(__name__).exception("session history migration failed")
    return store


def resolve_web_search(settings: Settings, secrets: Mapping[str, str] | None) -> Any:
    from .toolpack.config import WebSearchConfig

    secrets = secrets or {}
    configured = settings.features.web_search
    provider = (
        os.getenv("SORA_WEB_SEARCH_PROVIDER", "").strip()
        or configured.provider
        or "auto"
    )
    url = os.getenv("SORA_WEB_SEARCH_URL", "").strip() or (configured.url or "")
    searxng_url = os.getenv("SORA_SEARXNG_URL", "").strip() or (
        configured.searxng_url or ""
    )
    tavily = (
        os.getenv("TAVILY_API_KEY", "").strip()
        or secrets.get("TAVILY_API_KEY", "").strip()
    )
    brave = (
        os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
        or secrets.get("BRAVE_SEARCH_API_KEY", "").strip()
    )
    api_key = (
        os.getenv("SORA_WEB_SEARCH_API_KEY", "").strip()
        or secrets.get("SORA_WEB_SEARCH_API_KEY", "").strip()
    )
    return WebSearchConfig(
        provider=provider,
        url=url,
        searxng_url=searxng_url,
        tavily_api_key=tavily,
        brave_api_key=brave,
        api_key=api_key,
    )


def build_registry(
    settings: Settings,
    *,
    secrets: Mapping[str, str] | None = None,
    clarify_gate: Any = None,
    delegate_runner: Any = None,
    delegation_store: Any = None,
    specialist_runner: Any = None,
    allow_create: bool | None = None,
    pack: Any = None,
) -> Any:
    """Return the runtime tool registry.

    The built-in Hermes-style core pack is registered when the ``tools``
    feature is enabled (``SORA_TOOLPACK=0`` overrides it).  Every pack tool is
    a hidden registry entry: ``AgentRuntime`` still exposes only
    ``find_tools`` first, so the model reaches them through tool search.
    Calendar tools are added later by ``Agent`` when calendar is enabled.
    """
    from .tools import ToolRegistry

    registry = ToolRegistry()
    if not feature_enabled(settings, "tools", "SORA_TOOLPACK"):
        return registry
    from .toolpack import ToolPackConfig, register_core_tools

    if clarify_gate is None:
        import sys

        stdin = getattr(sys, "stdin", None)
        if stdin is not None and stdin.isatty():
            from .toolpack.planning import ConsoleClarificationGate

            clarify_gate = ConsoleClarificationGate()
    pack = pack or ToolPackConfig.from_env()
    pack.web_search = resolve_web_search(settings, secrets)
    delegation = settings.features.delegation
    if allow_create is None:
        allow_create = bool(
            delegation.enabled and delegation.create_mode == "auto"
        )
    register_core_tools(
        registry,
        pack,
        clarify_gate=clarify_gate,
        delegate_runner=delegate_runner,
        delegation_store=delegation_store,
        specialist_runner=specialist_runner,
        allow_create=allow_create and delegation.enabled,
        max_agents=delegation.max_agents,
        max_per_day=delegation.max_per_day,
        enable_specialists=delegation.enabled,
        # Concurrent subagents share the approval gate; only run them in
        # parallel when no human prompt can be triggered.
        delegation_parallel=delegation.parallel
        and approval_mode(settings) == "off",
        delegation_max_parallel=delegation.max_parallel,
    )
    return registry


def build_memory(
    settings: Settings,
    identity: Any,
    secrets: Mapping[str, str] | None = None,
    *,
    auto_dream: bool | None = None,
) -> Any:
    """Build the memory hook from settings, or return ``None``."""
    from .memory.config import MemoryConfig
    from .memory.hook import MemoryHook

    secrets = secrets or {}
    memory = settings.features.memory
    root = os.getenv("SORA_MEMORY_ROOT", "").strip() or settings.paths.memory_root

    provider = provider_kind(settings)
    wake_model = ""
    wake_base_url = ""
    wake_api_key = ""
    wake_gate = None
    if memory.wake and provider in _OPENAI_COMPATIBLE:
        candidate = (
            os.getenv("SORA_MEMORY_WAKE_MODEL", "").strip()
            or effective_model(settings)
        )
        # The wake reviewer calls /chat/completions; Responses-only models
        # cannot serve it, so leave wake disabled rather than failing later.
        if not responses_api_required(_catalog_kind(provider), candidate):
            wake_model = candidate
            wake_base_url = openai_compatible_base(settings) or ""
            wake_api_key = resolve_api_key(settings, secrets)
    if memory.wake and _catalog_kind(provider) == "codex":
        from .memory.wake import ProviderWakeGate

        wake_model_name = (
            os.getenv("SORA_MEMORY_WAKE_MODEL", "").strip()
            or effective_model(settings)
        )
        wake_gate = ProviderWakeGate(
            build_provider(
                settings, secrets, kind="codex", model=wake_model_name
            )
        )

    config = MemoryConfig.from_settings(
        memory.__dict__,
        root=root,
        wake_model=wake_model,
        wake_base_url=wake_base_url,
        wake_api_key=wake_api_key,
    )
    env_memory = os.getenv("SORA_MEMORY", "")
    if env_memory.strip() and env_memory.strip().lower() not in {
        "1", "true", "yes", "on"
    }:
        return None
    if not config.enabled:
        config = replace(
            config,
            enabled=True,
            daily_only=True,
            auto_download=False,
        )
    return MemoryHook(
        config,
        identity=identity,
        auto_dream=config.dream_auto if auto_dream is None else auto_dream,
        tool_result_budget=settings.limits.max_tool_result_chars,
        wake=wake_gate,
        consolidator=build_consolidator(settings, secrets, config),
    )


def build_consolidator(
    settings: Settings,
    secrets: Mapping[str, str],
    config: Any,
) -> Any:
    """Build the dream consolidator: the main provider or the heuristic."""
    from .memory.consolidate_llm import (
        HeuristicConsolidator,
        ProviderConsolidator,
    )

    if str(getattr(config, "consolidation_mode", "llm")).lower() != "llm":
        return HeuristicConsolidator(config)
    kind = provider_kind(settings)
    if kind in {"mock", "demo"}:
        return HeuristicConsolidator(config)
    try:
        provider = build_provider(
            settings,
            secrets,
            model=getattr(config, "dream_model", "") or None,
        )
    except Exception:  # noqa: BLE001 - heuristic fallback keeps dream working
        return HeuristicConsolidator(config)
    if provider is None:
        return HeuristicConsolidator(config)
    return ProviderConsolidator(provider, config)


def build_file_understander(
    settings: Settings,
    secrets: Mapping[str, str] | None = None,
    *,
    kind: str | None = None,
    model: str | None = None,
) -> Any:
    """Build the attachment-to-markdown converter, or return ``None``."""
    from .files import FileUnderstander, VisionConfig, VisionDescriber

    secrets = secrets or {}
    files = settings.features.files
    if not files_enabled(settings):
        return None

    effective_kind = (kind or provider_kind(settings)).lower()
    effective_model = (model or settings.provider.model).strip()
    max_bytes = env_int("SORA_FILES_MAX_BYTES")
    max_chars = env_int("SORA_FILES_MAX_CHARS")
    total_max_chars = env_int("SORA_FILES_TOTAL_MAX_CHARS")

    vision_model = (
        os.getenv("SORA_VISION_MODEL", "").strip()
        or files.vision_model
        or _default_vision_model(effective_kind, effective_model)
    )
    vision: Any = None
    if vision_model:
        if _catalog_kind(effective_kind) == "codex" and not os.getenv(
            "SORA_VISION_BASE_URL", ""
        ).strip():
            from .providers_codex import CodexVisionDescriber

            vision = CodexVisionDescriber(model=vision_model)
        else:
            base_url = _vision_base_url(settings, effective_kind)
            if base_url:
                vision = VisionDescriber(
                    VisionConfig(
                        model=vision_model,
                        base_url=base_url,
                        api_key=_vision_api_key(settings, secrets, effective_kind),
                    )
                )

    return FileUnderstander(
        enabled=True,
        max_file_bytes=(files.max_file_bytes if max_bytes is None else max_bytes),
        max_chars=files.max_chars if max_chars is None else max_chars,
        total_max_chars=(
            files.total_max_chars if total_max_chars is None else total_max_chars
        ),
        vision=vision,
    )


def _default_vision_model(kind: str, model: str) -> str | None:
    """Use the selected model when it is known to accept image input.

    The image describer calls ``/chat/completions``, so catalogue models that
    require the Responses API are skipped here; an explicit
    ``SORA_VISION_MODEL`` can still point at any image-capable chat model.
    Unlisted/openAI-family manual model ids keep the historical prefix check.
    """
    catalog_kind = _catalog_kind(kind)
    item = model_info(catalog_kind, model)
    if item is not None:
        if not item.vision:
            return None
        if item.api == "chat" or catalog_kind == "codex":
            return model
        return None
    if catalog_kind == "openai":
        folded = model.lower()
        if folded.startswith(("gpt-4o", "gpt-4.1", "gpt-5", "gpt-6")):
            return model
        if folded in {"o3", "o4-mini"}:
            return model
    return None


def _vision_base_url(settings: Settings, kind: str) -> str | None:
    explicit = os.getenv("SORA_VISION_BASE_URL", "").strip()
    if explicit:
        return explicit
    env_name = base_env(kind)
    if env_name:
        configured = os.getenv(env_name, "").strip()
        if configured:
            return configured
    if kind == (settings.provider.kind or "").lower() and settings.provider.base_url:
        return settings.provider.base_url
    base = default_base_url(kind)
    if base:
        return base
    if kind in {"openai", "azure"}:
        return "https://api.openai.com/v1"
    return None


def _vision_api_key(settings: Settings, secrets: Mapping[str, str], kind: str) -> str:
    explicit = os.getenv("SORA_VISION_API_KEY", "").strip()
    if explicit:
        return explicit
    env_name = key_env(kind)
    if not env_name:
        return ""
    return os.getenv(env_name, "").strip() or secrets.get(env_name, "").strip()


def approval_mode(settings: Settings) -> str:
    override = os.getenv("SORA_APPROVAL", "").strip().lower()
    if override in {"off", "ask"}:
        return override
    mode = str(settings.features.approval or "ask").lower()
    return mode if mode in {"off", "ask"} else "ask"


def quality_enabled(settings: Settings) -> bool:
    return feature_enabled(settings, "quality", "SORA_QUALITY")


def streaming_enabled(settings: Settings) -> bool:
    return feature_enabled(settings, "streaming", "SORA_STREAMING")


def clock_enabled(settings: Settings) -> bool:
    return feature_enabled(settings, "clock", "SORA_CLOCK")


def files_enabled(settings: Settings) -> bool:
    override = env_flag("SORA_FILES")
    if override is not None:
        return override
    return bool(settings.features.files.enabled)


def feature_enabled(settings: Settings, name: str, env_name: str) -> bool:
    override = env_flag(env_name)
    if override is not None:
        return override
    return bool(getattr(settings.features, name))


def memory_enabled(settings: Settings) -> bool:
    override = env_flag("SORA_MEMORY")
    if override is not None:
        return override
    return bool(settings.features.memory.enabled)


log = logging.getLogger(__name__)


def scheduled_enabled(settings: Settings) -> bool:
    override = env_flag("SORA_SCHEDULED")
    if override is not None:
        return override
    return bool(settings.features.scheduled.enabled)


def scheduled_interval_hours(settings: Settings) -> float:
    override = env_float("SORA_SCHEDULED_INTERVAL_HOURS")
    value = (
        override
        if override is not None
        else settings.features.scheduled.interval_hours
    )
    return max(1.0, float(value))


def build_scheduled_runner(
    settings: Settings,
    provider: Any = None,
    *,
    provider_resolver: Any = None,
    memory: Any = None,
    sessions: Any = None,
    deliver: Callable[[str], None] | None = None,
    state_root: str | Path | None = None,
) -> Any:
    """Build the hidden Scheduled check-in runner from settings."""
    from .calendar import register_calendar_tools
    from .scheduled import ScheduledRunner, ScheduledStateStore
    from .tools import ToolRegistry

    registry = ToolRegistry()
    calendar = build_calendar(settings)
    if calendar:
        try:
            register_calendar_tools(registry, calendar)
        except Exception as exc:  # noqa: BLE001 - calendar is optional
            log.warning("scheduled calendar tools unavailable: %s", exc)
    if memory is not None:
        try:
            registry.add(memory.tool())
        except Exception as exc:  # noqa: BLE001 - memory is optional
            log.warning("scheduled memory tool unavailable: %s", exc)
    owner_id = str(
        getattr(getattr(memory, "config", None), "owner_id", "") or ""
    )
    return ScheduledRunner(
        provider,
        registry,
        provider_resolver=provider_resolver,
        sessions=sessions,
        memory=memory,
        config=settings.features.scheduled,
        interval_hours=scheduled_interval_hours(settings),
        state_store=ScheduledStateStore(state_root),
        deliver=deliver,
        provider_retries=settings.limits.provider_retries,
        tool_timeout=settings.limits.tool_timeout,
        user_id=owner_id,
    )
