"""Settings summaries and display labels for the review screens."""

from __future__ import annotations

import os

from ...model_catalog import (
    format_tokens,
    provider_info,
)
from ...settings import (
    Settings,
)
from .. import ui
from .bridge import _bridge_status_label
from .channels import (
    _channel_credentials_status,
    _channel_label,
)
from .constants import (
    _APPROVAL_LABELS,
    _PERSONALITY_LABELS,
    _WARMTH_LABELS,
    _WEB_SEARCH_LABELS,
)
from .validation import _mask


def _show_recommended_settings(
    settings: Settings, secrets: dict[str, str]
) -> None:
    agent = settings.agent
    ui.kv_table(
        "Agent",
        [
            ("Name", agent.name),
            ("Icon", agent.icon or "(none)"),
            ("Personality", _personality_label(agent.personality.base)),
            ("Warmth", _WARMTH_LABELS.get(agent.personality.warmth, agent.personality.warmth)),
            ("Temperature", f"{settings.provider.temperature:g}"),
        ],
    )
    ui.kv_table(
        "Main model",
        [
            ("Provider", _provider_label(settings.provider.kind)),
            ("Model", settings.provider.model),
            (
                "Context window",
                format_tokens(settings.provider.context_window),
            ),
            ("Base URL", settings.provider.base_url or "(provider default)"),
            (
                "API key",
                _key_status(settings.provider.kind, secrets),
            ),
        ],
    )
    ui.kv_table(
        "Channel",
        [
            ("Kind", _channel_label(settings.channel.kind)),
            (
                "Credentials",
                _channel_credentials_status(settings, secrets),
            ),
            (
                "Allowed users",
                ", ".join(settings.channel.allow_from) or "(none)",
            ),
        ],
    )
    ui.kv_table("SoraDesk", [("Bridge", _bridge_status_label())])
    ui.kv_table(
        "Applied automatically",
        [
            ("Memory", "Full architecture, including CortexDB sidecar"),
            ("Files", "On — attachments become markdown (20 MB max)"),
            ("Core tools", "On — file, shell, web, planning, code, delegation"),
            ("Web search", "DuckDuckGo (no key)"),
            ("Identity", "On"),
            ("Clock", "On"),
            ("Calendar", "On"),
            ("Conversation history", "On"),
            (
                "Scheduled check-ins",
                (
                    f"On (every {settings.features.scheduled.interval_hours:g}h)"
                    if settings.features.scheduled.enabled
                    else "Off"
                ),
            ),
            ("Streaming", "On"),
            ("Approvals", "Ask before consequential tools"),
            ("Quality gate", "On"),
            ("Limits", "12 steps / 80 turns / 60 s / 3 retries"),
        ],
        footer="Use Advanced Setup when you want to change these individually.",
    )


def _show_advanced_settings(
    settings: Settings, secrets: dict[str, str]
) -> None:
    agent = settings.agent
    ui.kv_table(
        "Agent",
        [
            ("Name", agent.name),
            ("Icon", agent.icon or "(none)"),
            (
                "Personality",
                (
                    f"{_personality_label(agent.personality.base)} · "
                    f"{_WARMTH_LABELS.get(agent.personality.warmth, agent.personality.warmth)}"
                ),
            ),
            ("Temperature", f"{settings.provider.temperature:g}"),
        ],
    )
    ui.kv_table(
        "Model",
        [
            ("Provider", _provider_label(settings.provider.kind)),
            ("Model", settings.provider.model),
            ("Context window", format_tokens(settings.provider.context_window)),
            ("Base URL", settings.provider.base_url or "(provider default)"),
            ("API key", _key_status(settings.provider.kind, secrets)),
            ("Provider timeout", f"{settings.limits.provider_timeout:g}s"),
            ("Provider retries", str(settings.limits.provider_retries)),
        ],
    )
    channel_rows = [
        ("Kind", _channel_label(settings.channel.kind)),
        ("Credentials", _channel_credentials_status(settings, secrets)),
        (
            "Allowed users",
            ", ".join(settings.channel.allow_from) or "(none)",
        ),
    ]
    if str(settings.channel.kind).strip().lower() == "telegram":
        channel_rows.extend(
            [
                ("Parse mode", settings.channel.parse_mode or "plain text"),
                ("API base", settings.channel.api_base),
                ("Poll timeout", f"{settings.channel.poll_timeout}s"),
                ("Request timeout", f"{settings.channel.request_timeout:g}s"),
                ("Max message chars", str(settings.channel.max_message_chars)),
            ]
        )
    ui.kv_table("Channel", channel_rows)
    ui.kv_table("SoraDesk", [("Bridge", _bridge_status_label())])
    memory = settings.features.memory
    memory_rows = [("Enabled", "On" if memory.enabled else "Off")]
    if memory.enabled:
        memory_rows.extend(
            [
                ("Sidecar", "On" if memory.sidecar else "Off"),
                (
                    "Auto-download",
                    "On" if memory.auto_download else "Off",
                ),
                ("Dream", "On" if memory.dream else "Off"),
                (
                    "Dream hour",
                    f"{memory.dream_hour_utc:02d}:00 UTC",
                ),
                ("Wake review", "On" if memory.wake else "Off"),
                ("Recall mode", memory.retrieval_mode),
                ("Recall top k", str(memory.recall_top_k)),
                ("Recall max chars", str(memory.recall_max_chars)),
            ]
        )
    ui.kv_table("Memory", memory_rows)
    ui.kv_table(
        "Subsystems",
        [
            ("Core tools", "On" if settings.features.tools else "Off"),
            (
                "Web search",
                _WEB_SEARCH_LABELS.get(
                    settings.features.web_search.provider,
                    settings.features.web_search.provider,
                ),
            ),
            (
                "Specialist creation",
                "On demand" if settings.features.delegation.create_mode == "auto" else "User only",
            ),
            ("Identity", "On" if settings.features.identity else "Off"),
            ("Clock", "On" if settings.features.clock else "Off"),
            ("Calendar", "On" if settings.features.calendar else "Off"),
            ("Conversation history", "On" if settings.features.sessions else "In-memory only"),
            (
                "Scheduled check-ins",
                (
                    f"On (every {settings.features.scheduled.interval_hours:g}h)"
                    if settings.features.scheduled.enabled
                    else "Off"
                ),
            ),
            ("Streaming", "On" if settings.features.streaming else "Off"),
            (
                "Approval",
                _APPROVAL_LABELS.get(settings.features.approval, settings.features.approval),
            ),
            ("Quality gate", "On" if settings.features.quality else "Off"),
        ],
    )
    file_settings = settings.features.files
    ui.kv_table(
        "Files and images",
        [
            ("Enabled", "On" if file_settings.enabled else "Off"),
            (
                "Max size",
                f"{max(1, file_settings.max_file_bytes // (1024 * 1024))} MB",
            ),
            ("Per-file chars", str(file_settings.max_chars)),
            ("Total chars", str(file_settings.total_max_chars)),
            (
                "Vision model",
                file_settings.vision_model or "auto / OCR fallback",
            ),
        ],
    )
    ui.kv_table(
        "Limits",
        [
            ("Max steps", str(settings.limits.max_steps)),
            ("Max turns", str(settings.limits.max_turns)),
            ("Tool timeout", f"{settings.limits.tool_timeout:g}s"),
            (
                "Approval timeout",
                f"{settings.limits.approval_timeout:g}s",
            ),
            (
                "Max tool result chars",
                str(settings.limits.max_tool_result_chars),
            ),
        ],
    )


def _personality_label(base: str) -> str:
    return _PERSONALITY_LABELS.get(base, base)


def _provider_label(kind: str) -> str:
    info = provider_info(kind)
    return info.label if info is not None else kind


def _key_status(kind: str, secrets: dict[str, str]) -> str:
    info = provider_info(kind)
    if info is None or kind == "mock":
        return "(not required)"
    if info.oauth:
        from ...codex_auth import CodexAuthError, CodexTokenStore

        try:
            tokens = CodexTokenStore().load()
        except CodexAuthError:
            return f"not signed in — run `sora login {info.id}`"
        if tokens is None:
            return f"not signed in — run `sora login {info.id}`"
        identity = tokens.email or (
            f"{tokens.account_id[:8]}…" if tokens.account_id else "signed in"
        )
        return f"ChatGPT sign-in ({identity})"
    env_key = os.getenv(info.key_env, "").strip()
    stored = secrets.get(info.key_env, "").strip()
    if env_key:
        return f"{info.key_env} (environment, {_mask(env_key)})"
    if stored:
        return f"{info.key_env} (saved, {_mask(stored)})"
    return "not configured"
