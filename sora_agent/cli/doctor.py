"""Read-only health check for the saved settings and runtime paths."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from ..agent import SYSTEM_PROMPT, prompt_sections, static_prompt
from ..delegation import DelegationStore
from ..documents import default_registry
from ..model_catalog import (
    canonical_kind,
    default_reasoning_effort_for,
    format_tokens,
    provider_info,
    reasoning_efforts_for,
)
from ..runtime_setup import (
    approval_mode,
    build_registry,
    effective_reasoning_effort,
    feature_enabled,
    files_enabled,
    provider_kind,
    provider_label,
    quality_enabled,
    resolve_web_search,
    scheduled_enabled,
    scheduled_interval_hours,
    state_root_path,
    streaming_enabled,
)
from ..settings import Settings, config_path, secrets_path
from ..toolpack.config import ToolPackConfig
from . import ui

_CHANNEL_CREDENTIAL_KEYS: dict[str, tuple[str, ...]] = {
    "discord": ("SORA_DISCORD_TOKEN",),
    "slack": ("SORA_SLACK_BOT_TOKEN", "SORA_SLACK_APP_TOKEN"),
    "whatsapp": (
        "SORA_WHATSAPP_PHONE_NUMBER_ID",
        "SORA_WHATSAPP_ACCESS_TOKEN",
        "SORA_WHATSAPP_VERIFY_TOKEN",
        "SORA_WHATSAPP_APP_SECRET",
    ),
    "teams": ("SORA_TEAMS_APP_ID", "SORA_TEAMS_APP_PASSWORD"),
    "signal": ("SORA_SIGNAL_HTTP_URL", "SORA_SIGNAL_ACCOUNT"),
    "googlechat": (
        "SORA_GOOGLE_CHAT_WEBHOOK_URL",
        "SORA_GOOGLE_CHAT_AUDIENCE",
    ),
    "matrix": ("SORA_MATRIX_HOMESERVER", "SORA_MATRIX_ACCESS_TOKEN"),
    "feishu": (
        "SORA_FEISHU_APP_ID",
        "SORA_FEISHU_APP_SECRET",
        "SORA_FEISHU_VERIFICATION_TOKEN",
    ),
    "imessage": (
        "SORA_IMESSAGE_SERVER_URL",
        "SORA_IMESSAGE_PASSWORD",
        "SORA_IMESSAGE_WEBHOOK_SECRET",
    ),
}


def _reasoning_status(settings: Settings, kind: str, model: str) -> str:
    catalog_kind = canonical_kind(kind)
    effort = effective_reasoning_effort(settings, kind=kind)
    default = default_reasoning_effort_for(catalog_kind, model)
    supported = reasoning_efforts_for(catalog_kind, model)
    if effort:
        label = f"{effort} (configured)"
    elif default:
        label = f"{default} (model default)"
    else:
        label = "model default"
    if supported:
        label += f" · supported: {', '.join(supported)}"
    return label


def _oauth_status(kind: str) -> str:
    from ..codex_auth import CodexAuthError, CodexTokenStore

    try:
        tokens = CodexTokenStore().load()
    except CodexAuthError as exc:
        return f"unreadable — {exc}"
    if tokens is None:
        return f"not signed in — run `sora login {kind}`"
    identity = tokens.email or (
        f"{tokens.account_id[:8]}…" if tokens.account_id else "signed in"
    )
    plan = f", {tokens.plan_type}" if tokens.plan_type else ""
    expired = tokens.is_expired()
    if not expired:
        state = "active"
    elif tokens.refresh_token:
        state = "refresh due"
    else:
        state = "expired — run `sora login codex`"
    return f"{identity}{plan} ({state})"


def run_doctor(settings: Settings | None, secrets: dict[str, str]) -> int:
    ui.banner("Sora", "☁️", _version(), "Health check")
    if settings is None:
        ui.warning(f"No configuration found at {config_path()}.")
        ui.info("Run `sora setup` to create one.")
        return 1

    kind = provider_kind(settings)
    info = provider_info(kind)
    env_key = os.getenv(info.key_env, "").strip() if info and info.key_env else ""
    saved_key = secrets.get(info.key_env, "").strip() if info and info.key_env else ""
    token_env = os.getenv("SORA_TELEGRAM_TOKEN", "").strip()
    token_saved = secrets.get("SORA_TELEGRAM_TOKEN", "").strip()

    ui.kv_table(
        "Configuration",
        [
            ("Path", str(config_path())),
            ("Mode", settings.setup.mode),
            ("Completed", settings.setup.completed_at or "unknown"),
            ("Secrets", str(secrets_path())),
        ],
    )
    model_rows = [
        ("Provider", provider_label(settings)),
        ("Model", settings.provider.model),
        ("Temperature", f"{settings.provider.temperature:g}"),
        (
            "Context window",
            format_tokens(settings.provider.context_window),
        ),
        ("Base URL", settings.provider.base_url or "(provider default)"),
        (
            "Reasoning effort",
            _reasoning_status(settings, kind, settings.provider.model),
        ),
    ]
    if info is not None and info.oauth:
        model_rows.append(("Sign-in", _oauth_status(info.id)))
    else:
        model_rows.append(
            (
                "API key",
                "(not required)"
                if kind in {"mock", "demo"}
                else (
                    "environment"
                    if env_key
                    else ("saved" if saved_key else "MISSING")
                ),
            )
        )
    ui.kv_table("Model", model_rows)
    memory_on = feature_enabled(settings, "memory", "SORA_MEMORY")
    sections = prompt_sections(memory=memory_on)
    prompt_rows = [("base", f"{len(SYSTEM_PROMPT)} chars")]
    prompt_rows.extend((name, f"{len(text)} chars") for name, text in sections)
    prompt_rows.append(
        ("total", f"{len(static_prompt(SYSTEM_PROMPT, memory=memory_on))} chars")
    )
    ui.kv_table("Prompt", prompt_rows)
    channel_kind = str(settings.channel.kind or "telegram").strip().lower()
    channel_names = {
        "desktop": "SoraDesk desktop app",
        "telegram": "Telegram",
        "discord": "Discord",
        "slack": "Slack",
        "whatsapp": "WhatsApp Cloud API",
        "teams": "Microsoft Teams",
        "signal": "Signal",
        "googlechat": "Google Chat",
        "matrix": "Matrix",
        "feishu": "Feishu / Lark",
        "imessage": "iMessage",
    }
    channel_keys = _CHANNEL_CREDENTIAL_KEYS
    channel_rows = [
        ("Kind", channel_names.get(channel_kind, channel_kind)),
        (
            "Allowed users",
            ", ".join(settings.channel.allow_from) or "none (denies all)",
        ),
    ]
    if channel_kind == "desktop":
        channel_rows.append(("Bridge", "ws://127.0.0.1:18791"))
    elif channel_kind == "telegram":
        channel_rows.extend(
            [
                (
                    "Telegram token",
                    "environment"
                    if token_env
                    else ("saved" if token_saved else "MISSING"),
                ),
                ("Parse mode", settings.channel.parse_mode or "plain text"),
            ]
        )
    else:
        missing = [
            key
            for key in channel_keys.get(channel_kind, ())
            if not (os.getenv(key, "").strip() or secrets.get(key, "").strip())
        ]
        channel_rows.append(
            ("Credentials", "MISSING: " + ", ".join(missing) if missing else "configured")
        )
    ui.kv_table("Channel", channel_rows)
    memory = settings.features.memory
    memory_status = _memory_status(settings, secrets)
    ui.kv_table(
        "Features",
        [
            ("Memory", memory_status),
            ("Files", "On" if files_enabled(settings) else "Off"),
            (
                "Core tools",
                "On" if feature_enabled(settings, "tools", "SORA_TOOLPACK") else "Off",
            ),
            (
                "Vision",
                settings.features.files.vision_model or "auto / OCR fallback",
            ),
            (
                "CortexDB sidecar",
                ("configured" if memory.enabled and memory.sidecar else "off"),
            ),
            ("Identity", "On" if settings.features.identity else "Off"),
            (
                "Session state",
                (
                    f"On ({state_root_path(settings)})"
                    if feature_enabled(settings, "state", "SORA_STATE")
                    else "Off"
                ),
            ),
            ("Clock", "On" if settings.features.clock else "Off"),
            ("Calendar", "On" if settings.features.calendar else "Off"),
            (
                "Conversation history",
                (
                    f"On (unified; {_session_root(settings)})"
                    if settings.features.sessions
                    else "In-memory only"
                ),
            ),
            ("Streaming", "On" if streaming_enabled(settings) else "Off"),
            ("Approval", approval_mode(settings)),
            ("Quality", "On" if quality_enabled(settings) else "Off"),
            (
                "Scheduled",
                (
                    f"On (every {scheduled_interval_hours(settings):g}h, "
                    f"{len(settings.features.scheduled.tools)} tools)"
                    if scheduled_enabled(settings)
                    else "Off"
                ),
            ),
        ],
    )
    _tools_table(settings, secrets)
    _files_table()
    _delegation_table()
    _warnings(settings, secrets, memory_status)
    return 0


def _tools_table(settings: Settings, secrets: dict[str, str]) -> None:
    pack = ToolPackConfig.from_env()
    web = resolve_web_search(settings, secrets)
    provider = web.resolved_provider()
    if provider == "tavily":
        key_state = "saved" if web.tavily_api_key else "MISSING"
        search_label = f"Tavily ({key_state} key)"
    elif provider == "brave":
        key_state = "saved" if web.brave_api_key else "MISSING"
        search_label = f"Brave ({key_state} key)"
    elif provider == "searxng":
        search_label = f"SearXNG ({web.effective_searxng_url() or 'no URL'})"
    elif provider == "custom":
        search_label = f"Custom ({web.url or 'no URL'})"
    else:
        search_label = "DuckDuckGo (no key)" if provider == "duckduckgo" else "Off"

    roots = ", ".join(str(item) for item in pack.allowed_roots())
    try:
        registry = build_registry(settings, secrets=secrets)
        names = sorted(tool.name for tool in registry.all())
        tools_state = f"{len(names)} registered"
    except Exception as exc:  # noqa: BLE001 - doctor must not crash
        names = []
        tools_state = f"error: {exc}"

    packages = [
        package
        for package in ("requests", "numpy")
        if importlib.util.find_spec(package) is not None
    ]

    ui.kv_table(
        "Tools",
        [
            ("Core pack", "On" if settings.features.tools else "Off"),
            ("Workspace", str(pack.root)),
            ("Allowed roots", roots),
            ("Confined", "Yes" if pack.restrict_to_root else "No"),
            ("Web search", search_label),
            ("Python", sys.version.split()[0]),
            ("Code extras", ", ".join(packages) or "stdlib only"),
            ("Registered", tools_state),
            (
                "File tools",
                ", ".join(
                    name
                    for name in ("read_file", "write_file", "patch", "search_files")
                    if name in names
                )
                or "none",
            ),
        ],
    )


def _files_table() -> None:
    converters = ", ".join(default_registry().capabilities())
    pdf = (
        "available (pypdf)"
        if importlib.util.find_spec("pypdf") is not None
        else "text layer needs the files extra (pypdf)"
    )
    ocr = (
        "available (pytesseract + Pillow)"
        if importlib.util.find_spec("pytesseract") is not None
        and importlib.util.find_spec("PIL") is not None
        else "not installed (vision model may be used for images)"
    )
    ui.kv_table(
        "File understanding",
        [
            ("Converters", converters),
            ("PDF text", pdf),
            ("Image OCR", ocr),
            ("Scanned PDFs", "text layer only; OCR/raster fallback not wired"),
            ("Legacy Office", ".doc/.xls/.ppt are not converted"),
        ],
    )


def _delegation_table() -> None:
    store = DelegationStore()
    agents = store.list(include_paused=True)
    active = sum(1 for agent in agents if agent.status == "active")
    ui.kv_table(
        "Specialists",
        [
            ("Store", str(store.root)),
            ("Agents", f"{active} active / {len(agents)} total"),
        ],
    )


def _session_root(settings: Settings) -> str:
    configured = (
        os.getenv("SORA_SESSION_ROOT", "").strip()
        or os.getenv("SORA_SESSIONS_ROOT", "").strip()
        or settings.paths.session_root
    )
    if configured:
        return str(Path(configured).expanduser())
    return str(Path.home() / ".sora_agent" / "session")


def _memory_status(settings: Settings, secrets: dict[str, str]) -> str:
    env_memory = os.getenv("SORA_MEMORY", "").strip().lower()
    if env_memory and env_memory not in {"1", "true", "yes", "on"}:
        return "Off (SORA_MEMORY=0)"
    try:
        from ..memory.config import MemoryConfig

        root = os.getenv("SORA_MEMORY_ROOT", "").strip() or settings.paths.memory_root
        config = MemoryConfig.from_settings(
            settings.features.memory.__dict__,
            root=root,
        )
    except Exception as exc:  # noqa: BLE001 - doctor must still render
        return f"Unavailable ({type(exc).__name__})"
    if not config.enabled or config.daily_only:
        return "Daily-only (long-term off)"
    mode = f"consolidation {config.consolidation_mode}"
    if config.dream_model:
        mode += f" / {config.dream_model}"
    if config.sidecar_path.exists():
        status = f"Long-term ({mode}; configured; not probed)"
    elif config.auto_download:
        status = f"Long-term ({mode}; sidecar not downloaded; auto-download enabled)"
    else:
        status = "Unavailable (sidecar not downloaded)"
    legacy = _legacy_verbatim_count(config.db_path)
    if legacy:
        status += f"; {legacy} legacy verbatim rows — run sora-memory rebuild"
    return status


def _legacy_verbatim_count(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        import json
        import sqlite3

        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except Exception:  # noqa: BLE001 - doctor must still render
        return 0
    try:
        legacy = 0
        for (metadata,) in conn.execute("SELECT metadata FROM messages"):
            if isinstance(metadata, bytes):
                metadata = metadata.decode("utf-8", "replace")
            try:
                data = json.loads(metadata or "{}")
            except (TypeError, ValueError):
                continue
            if isinstance(data, dict) and data.get("sora_kind") in {
                "verbatim",
                "merged",
            }:
                legacy += 1
        return legacy
    except Exception:  # noqa: BLE001 - doctor must still render
        return 0
    finally:
        conn.close()


def _warnings(
    settings: Settings,
    secrets: dict[str, str],
    memory_status: str = "",
) -> None:
    problems: list[str] = []
    kind = provider_kind(settings)
    if kind not in {"mock", "demo"}:
        info = provider_info(kind)
        if info is None:
            problems.append(f"Provider kind {kind!r} is not supported.")
        elif info.oauth:
            from ..codex_auth import CodexAuthError, CodexTokenStore

            try:
                tokens = CodexTokenStore().load()
            except CodexAuthError:
                tokens = None
            if tokens is None or (
                tokens.is_expired() and not tokens.refresh_token
            ):
                problems.append(
                    f"Codex OAuth sign-in is not configured (run `sora login {info.id}`)."
                )
        elif (
            info.key_env
            and not os.getenv(info.key_env, "").strip()
            and not secrets.get(info.key_env, "").strip()
        ):
            problems.append(f"{info.key_env} is not configured.")
    if scheduled_enabled(settings) and kind in {"mock", "demo"}:
        problems.append(
            "Scheduled check-in is enabled but the provider is the offline mock."
        )
    channel_kind = str(settings.channel.kind or "telegram").strip().lower()
    if channel_kind == "telegram":
        if (
            not os.getenv("SORA_TELEGRAM_TOKEN", "").strip()
            and not secrets.get("SORA_TELEGRAM_TOKEN", "").strip()
        ):
            problems.append("Telegram bot token is not configured.")
    elif channel_kind != "desktop":
        keys = _CHANNEL_CREDENTIAL_KEYS.get(channel_kind, ())
        missing = [
            key
            for key in keys
            if not os.getenv(key, "").strip()
            and not secrets.get(key, "").strip()
        ]
        if missing:
            problems.append(
                f"{channel_kind} credentials are not configured: "
                + ", ".join(missing)
                + "."
            )
    if channel_kind != "desktop" and not settings.channel.allow_from:
        if channel_kind == "telegram":
            problems.append(
                "Telegram allow list is empty; the gateway will ignore everyone."
            )
        else:
            problems.append(
                f"{channel_kind} allow list is empty; the gateway will ignore everyone."
            )
    web = resolve_web_search(settings, secrets)
    provider = web.resolved_provider()
    if feature_enabled(settings, "tools", "SORA_TOOLPACK"):
        if provider == "off":
            problems.append("Web search is off (web_search returns an error).")
        elif provider == "tavily" and not web.tavily_api_key:
            problems.append("Web search uses Tavily but TAVILY_API_KEY is missing.")
        elif provider == "brave" and not web.brave_api_key:
            problems.append("Web search uses Brave but BRAVE_SEARCH_API_KEY is missing.")
        elif provider == "searxng" and not web.effective_searxng_url():
            problems.append("Web search uses SearXNG but no SearXNG URL is set.")
        elif provider == "custom" and not web.url:
            problems.append("Web search is set to custom but has no endpoint URL.")
    if settings.features.memory.enabled and "unavailable" in memory_status.lower():
        problems.append(
            "Long-term memory is enabled but unavailable; daily-only consolidation "
            "will run until the CortexDB sidecar is healthy."
        )
    if approval_mode(settings) == "off":
        problems.append("Approval is OFF: consequential tools execute without asking.")
    if not quality_enabled(settings):
        problems.append("Quality evaluation is OFF: /eval has no report.")
    if not problems:
        ui.success("No problems found.")
        return
    ui.blank()
    for problem in problems:
        ui.warning(problem)


def _version() -> str:
    from .. import __version__

    return __version__
