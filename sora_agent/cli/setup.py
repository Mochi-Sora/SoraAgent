"""The two-path setup wizard.

Recommended Setup is deliberately short: channel, main model, and a few agent
settings, then a compact review.  Advanced Setup walks through every subsystem,
starts with all optional features off, and requires explicit acknowledgement of
the safety implications.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .. import __version__
from ..channel_kinds import CHANNEL_CHOICES as _CHANNEL_CHOICES
from ..channel_kinds import CHANNEL_LABELS as _CHANNEL_LABELS
from ..model_catalog import (
    FALLBACK_CONTEXT_WINDOW,
    format_tokens,
    provider_info,
    providers,
)
from ..settings import (
    MODES,
    MemorySettings,
    Settings,
    SettingsError,
    advanced_settings,
    config_path,
    load_secrets,
    load_settings,
    recommended_settings,
    save_secrets,
    save_settings,
    secrets_path,
    update_secrets,
)
from . import prompts, ui
from .prompts import WizardCancelled

_PERSONALITY_LABELS = {
    "professional": "Professional",
    "friendly": "Friendly",
    "candid": "Candid",
    "efficient": "Efficient",
    "neutral": "Neutral / off",
}
_WARMTH_LABELS = {
    "very_cold": "Very cold",
    "cold": "Cold",
    "neutral": "Neutral",
    "warm": "Warm",
    "very_warm": "Very warm",
}
_APPROVAL_LABELS = {
    "off": "Off — consequential tools execute without asking",
    "ask": "Ask — prompt before consequential tools",
}
# (environment/secrets key, prompt label, secret?)
_CHANNEL_CREDENTIALS: dict[str, tuple[tuple[str, str, bool], ...]] = {
    "discord": (("SORA_DISCORD_TOKEN", "Discord bot token", True),),
    "slack": (
        ("SORA_SLACK_BOT_TOKEN", "Slack bot token", True),
        ("SORA_SLACK_APP_TOKEN", "Slack app-level token", True),
    ),
    "whatsapp": (
        ("SORA_WHATSAPP_PHONE_NUMBER_ID", "WhatsApp phone number ID", False),
        ("SORA_WHATSAPP_ACCESS_TOKEN", "WhatsApp access token", True),
        ("SORA_WHATSAPP_VERIFY_TOKEN", "WhatsApp webhook verify token", True),
        ("SORA_WHATSAPP_APP_SECRET", "WhatsApp app secret", True),
    ),
    "teams": (
        ("SORA_TEAMS_APP_ID", "Microsoft Teams app ID", False),
        ("SORA_TEAMS_APP_PASSWORD", "Microsoft Teams app password", True),
    ),
    "signal": (
        ("SORA_SIGNAL_HTTP_URL", "Signal daemon HTTP URL", False),
        ("SORA_SIGNAL_ACCOUNT", "Signal account (E.164)", False),
    ),
    "googlechat": (
        ("SORA_GOOGLE_CHAT_WEBHOOK_URL", "Google Chat webhook URL", False),
        ("SORA_GOOGLE_CHAT_AUDIENCE", "Google Chat audience / project number", False),
    ),
    "matrix": (
        ("SORA_MATRIX_HOMESERVER", "Matrix homeserver URL", False),
        ("SORA_MATRIX_ACCESS_TOKEN", "Matrix access token", True),
    ),
    "feishu": (
        ("SORA_FEISHU_APP_ID", "Feishu / Lark app ID", False),
        ("SORA_FEISHU_APP_SECRET", "Feishu / Lark app secret", True),
        ("SORA_FEISHU_VERIFICATION_TOKEN", "Feishu / Lark verification token", True),
    ),
    "imessage": (
        ("SORA_IMESSAGE_SERVER_URL", "BlueBubbles server URL", False),
        ("SORA_IMESSAGE_PASSWORD", "BlueBubbles password", True),
        ("SORA_IMESSAGE_WEBHOOK_SECRET", "iMessage webhook secret", True),
    ),
}

_WEB_SEARCH_LABELS = {
    "auto": "Auto (DuckDuckGo fallback)",
    "duckduckgo": "DuckDuckGo (no key)",
    "tavily": "Tavily",
    "brave": "Brave",
    "custom": "Custom endpoint / SearXNG",
    "off": "Off",
}


def run_wizard(mode: str | None = None) -> bool:
    """Run setup and return whether a configuration was saved."""
    if mode is not None:
        mode = mode.lower()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
    try:
        ui.clear()
        existing = load_settings()
        secrets = load_secrets()
        _main_banner()
        if mode is None:
            mode = _choose_mode(existing)
        if mode == "exit" or mode is None:
            ui.info("Nothing changed.")
            return False
        if mode == "edit" and existing is not None:
            _edit_existing(existing, secrets)
            return True
        if mode == "recommended":
            settings = _recommended_start(existing)
            _recommended_flow(settings, secrets)
        else:
            settings = _advanced_start(existing)
            _advanced_flow(settings, secrets)
        return True
    except WizardCancelled:
        ui.blank()
        ui.warning("Setup cancelled. Nothing was saved.")
        return False
    except SettingsError as exc:
        ui.error(str(exc))
        return False


# ---------------------------------------------------------------------------
# Entry screens
# ---------------------------------------------------------------------------


def _main_banner() -> None:
    ui.banner(
        "Sora",
        "☁️",
        __version__,
        "A model-agnostic agent with real approval and quality gates.",
    )


def _choose_mode(existing: Settings | None) -> str:
    choices: list[tuple[str, str]] = [
        (
            "[R] Recommended Setup — everything on, tuned for daily use",
            "recommended",
        ),
        (
            "[A] Advanced Setup (tinker with caution) — everything off",
            "advanced",
        ),
    ]
    if existing is not None:
        choices.append(("[E] Edit current configuration", "edit"))
    choices.append(("[X] Exit", "exit"))
    return prompts.select(
        "How would you like to configure Sora?",
        choices,
        default="recommended",
    )


def _recommended_start(existing: Settings | None) -> Settings:
    settings = recommended_settings()
    if existing is not None and existing.setup.mode == "recommended":
        # Keep the personal choices; restore the recommended feature set.
        settings.agent = copy.deepcopy(existing.agent)
        settings.provider = copy.deepcopy(existing.provider)
        settings.channel = copy.deepcopy(existing.channel)
        settings.paths = copy.deepcopy(existing.paths)
        if existing.setup.completed_at:
            settings.setup.completed_at = existing.setup.completed_at
    settings.setup.mode = "recommended"
    return settings


def _advanced_start(existing: Settings | None) -> Settings:
    settings = advanced_settings()
    if existing is not None and existing.setup.mode == "advanced":
        settings.agent = copy.deepcopy(existing.agent)
        settings.provider = copy.deepcopy(existing.provider)
        settings.channel = copy.deepcopy(existing.channel)
        settings.paths = copy.deepcopy(existing.paths)
    settings.setup.mode = "advanced"
    return settings


# The bridge released alongside this agent. Keep this in step with SoraDesk.
SORADESK_BRIDGE_VERSION = "0.3.2"
_SORADESK_GIT = (
    "git+https://github.com/Mochi-Sora/SoraDesk@v{version}#subdirectory=bridge"
)
_SORADESK_ARCHIVE = (
    "https://github.com/Mochi-Sora/SoraDesk/archive/refs/tags/v{version}.tar.gz"
)


# ---------------------------------------------------------------------------
# Recommended flow
# ---------------------------------------------------------------------------


def _recommended_flow(settings: Settings, secrets: dict[str, str]) -> None:
    ui.section(
        "Recommended Setup",
        "Everything is enabled and tuned for daily use. Only the channel, "
        "main model, and a few agent details are asked here.",
    )
    _configure_channel(settings, secrets, advanced=False)
    _configure_provider(settings, secrets, advanced=False)
    _configure_agent(settings, minimal=True)
    _configure_desktop_bridge()
    _recommended_review(settings, secrets)
    _finish(settings, secrets, start_bridge=False)


def _recommended_review(
    settings: Settings, secrets: dict[str, str]
) -> None:
    while True:
        ui.clear()
        _main_banner()
        ui.section("Review", "These are the settings that will be saved.")
        _show_recommended_settings(settings, secrets)
        choice = prompts.select(
            "What would you like to do?",
            [
                ("[C] Save and finish", "save"),
                ("[N] Edit agent name, icon, temperature, or personality", "agent"),
                ("[T] Edit channel", "channel"),
                ("[M] Edit main model", "model"),
                ("[D] Set up the SoraDesk bridge", "desktop"),
                ("[X] Cancel", "cancel"),
            ],
            default="save",
        )
        if choice == "save":
            return
        if choice == "cancel":
            raise WizardCancelled()
        if choice == "agent":
            _configure_agent(settings, minimal=True)
        elif choice == "channel":
            _configure_channel(settings, secrets, advanced=False)
        elif choice == "model":
            _configure_provider(settings, secrets, advanced=False)
        elif choice == "desktop":
            _configure_desktop_bridge()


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
            ("Streaming", "On"),
            ("Approvals", "Ask before consequential tools"),
            ("Quality gate", "On"),
            ("Limits", "12 steps / 80 turns / 60 s / 3 retries"),
        ],
        footer="Use Advanced Setup when you want to change these individually.",
    )


# ---------------------------------------------------------------------------
# Advanced flow
# ---------------------------------------------------------------------------


def _advanced_flow(settings: Settings, secrets: dict[str, str]) -> None:
    _advanced_warning()
    ui.section(
        "Advanced Setup",
        "Every optional subsystem starts off. Each section explains what it "
        "changes before you decide.",
    )
    _configure_channel(settings, secrets, advanced=True)
    _configure_provider(settings, secrets, advanced=True)
    _configure_agent(settings, minimal=False)
    _configure_memory(settings)
    _configure_files(settings)
    _configure_tools(settings)
    _configure_web_search(settings, secrets)
    _configure_code_packages(settings)
    _configure_identity(settings)
    _configure_clock_calendar(settings)
    _configure_sessions(settings)
    _configure_limits(settings)
    _configure_streaming(settings)
    _configure_approval(settings)
    _configure_delegation(settings)
    _configure_quality(settings)
    _configure_desktop_bridge()
    _advanced_review(settings, secrets)
    _advanced_final_confirmation(settings)
    _finish(settings, secrets, start_bridge=False)


def _advanced_warning() -> None:
    ui.clear()
    _main_banner()
    ui.warning_panel(
        "Advanced Setup (tinker with caution)",
        [
            "This path turns off every optional subsystem by default:",
            "  • memory (including the CortexDB sidecar)",
            "  • identity (USER.md / SOUL.md)",
            "  • file understanding, clock, calendar, and conversation history",
            "  • streaming, approval prompts, and quality evaluation",
            "",
            "Consequential tools can execute without confirmation.",
            "Runs will produce no quality report.",
            "",
            "Every setting can be enabled individually later, but you are",
            "responsible for understanding the consequences.",
        ],
    )
    typed = prompts.text(
        "Type `I understand` to continue",
        "",
        validate=lambda value: (
            True
            if value.strip().lower() == "i understand"
            else "type `I understand` exactly"
        ),
    )
    if typed.strip().lower() != "i understand":
        raise WizardCancelled()


def _advanced_review(settings: Settings, secrets: dict[str, str]) -> None:
    while True:
        ui.clear()
        _main_banner()
        ui.section("Full review", "Every section is editable before saving.")
        _show_advanced_settings(settings, secrets)
        choice = prompts.select(
            "What would you like to do?",
            [
                ("[C] Save and finish", "save"),
                ("[E] Edit a section", "edit"),
                ("[R] Reset optional features to Advanced defaults", "reset"),
                ("[X] Cancel", "cancel"),
            ],
            default="save",
        )
        if choice == "save":
            return
        if choice == "cancel":
            raise WizardCancelled()
        if choice == "reset":
            _reset_advanced_features(settings)
            continue
        section = prompts.select(
            "Which section?",
            [
                ("Channel", "channel"),
                ("Provider and credentials", "provider"),
                ("Agent name, icon, personality, temperature", "agent"),
                ("Memory", "memory"),
                ("Files and images", "files"),
                ("Core tool pack", "tools"),
                ("Web search", "web_search"),
                ("Optional Python packages", "code_packages"),
                ("Identity", "identity"),
                ("Clock and calendar", "clock"),
                ("Conversation history", "sessions"),
                ("Limits", "limits"),
                ("Streaming", "streaming"),
                ("Approval", "approval"),
                ("Specialists", "delegation"),
                ("Quality evaluation", "quality"),
                ("SoraDesk bridge", "desktop"),
                ("<- Back", "back"),
            ],
            default="back",
        )
        if section == "back":
            continue
        dispatch: dict[str, Callable[[], None]] = {
            "channel": lambda: _configure_channel(
                settings, secrets, advanced=True
            ),
            "provider": lambda: _configure_provider(
                settings, secrets, advanced=True
            ),
            "agent": lambda: _configure_agent(settings, minimal=False),
            "memory": lambda: _configure_memory(settings),
            "files": lambda: _configure_files(settings),
            "tools": lambda: _configure_tools(settings),
            "web_search": lambda: _configure_web_search(settings, secrets),
            "code_packages": lambda: _configure_code_packages(settings),
            "identity": lambda: _configure_identity(settings),
            "clock": lambda: _configure_clock_calendar(settings),
            "sessions": lambda: _configure_sessions(settings),
            "limits": lambda: _configure_limits(settings),
            "streaming": lambda: _configure_streaming(settings),
            "approval": lambda: _configure_approval(settings),
            "delegation": lambda: _configure_delegation(settings),
            "quality": lambda: _configure_quality(settings),
            "desktop": _configure_desktop_bridge,
        }
        dispatch[section]()


def _configure_delegation(settings: Settings) -> None:
    ui.section(
        "Specialists",
        "The main agent can always use specialists you create. This setting "
        "only controls whether it may create new ones on demand.",
    )
    allow = prompts.confirm(
        "Allow the main agent to create provisional specialists on demand?",
        default=False,
    )
    settings.features.delegation.create_mode = "auto" if allow else "user"
    if allow:
        ui.warning(
            "Auto-created specialists are restricted to research/file/web/"
            "planning tools, and are limited to "
            f"{settings.features.delegation.max_agents} total and "
            f"{settings.features.delegation.max_per_day} per day."
        )
    else:
        ui.info("Only you can create specialists (`sora delegate create`).")


def _advanced_final_confirmation(settings: Settings) -> None:
    ui.blank()
    ui.warning_panel(
        "Final safety status",
        [
            f"Approval: {'OFF' if settings.features.approval == 'off' else 'ASK'}",
            f"Quality:  {'OFF' if not settings.features.quality else 'ON'}",
            f"Memory:   {'ON' if settings.features.memory.enabled else 'OFF'}",
            f"Files:    {'ON' if settings.features.files.enabled else 'OFF'}",
            f"Tools:    {'ON' if settings.features.tools else 'OFF'}",
            f"Identity: {'ON' if settings.features.identity else 'OFF'}",
            "",
            "This is the configuration that will be written to disk.",
        ],
    )
    typed = prompts.text(
        "Type `save` to write this configuration (or press Ctrl-C to cancel)",
        default="save",
        validate=lambda value: (
            True if value.strip().lower() == "save" else "type `save`"
        ),
    )
    if typed.strip().lower() != "save":
        raise WizardCancelled()


def _reset_advanced_features(settings: Settings) -> None:
    preset = advanced_settings()
    settings.features = copy.deepcopy(preset.features)
    settings.limits = copy.deepcopy(preset.limits)
    settings.agent.personality = copy.deepcopy(preset.agent.personality)
    settings.provider.temperature = preset.provider.temperature
    ui.success(
        "Optional features, limits, personality, and temperature reset to the "
        "Advanced defaults. Channel and model were kept."
    )
    prompts.pause()


# ---------------------------------------------------------------------------
# Shared configuration steps
# ---------------------------------------------------------------------------


def _channel_label(kind: str) -> str:
    return _CHANNEL_LABELS.get(str(kind or "").strip().lower(), str(kind or "unknown"))


def _channel_credentials_status(settings: Settings, secrets: dict[str, str]) -> str:
    kind = str(settings.channel.kind or "").strip().lower()
    if kind == "desktop":
        return "SoraDesk bridge · ws://127.0.0.1:18791"
    if kind == "telegram":
        return _token_status(secrets)
    fields = _CHANNEL_CREDENTIALS.get(kind, ())
    if not fields:
        return "configured outside setup"
    missing = []
    for key, label, _secret in fields:
        if not (os.getenv(key, "").strip() or secrets.get(key, "").strip()):
            missing.append(label)
    if missing:
        return "MISSING: " + ", ".join(missing)
    return "configured"


def _configure_channel(
    settings: Settings, secrets: dict[str, str], *, advanced: bool
) -> None:
    """Choose one chat channel, or the SoraDesk desktop bridge."""
    current = str(settings.channel.kind or "telegram").strip().lower()
    if current not in _CHANNEL_LABELS:
        current = "telegram"
    ui.section(
        "Channel",
        "Choose where Sora should run first. You can add more channels later "
        "with `sora setup`.",
    )
    kind = prompts.select(
        "Where should Sora run?",
        # prompts.select expects (title, value); _CHANNEL_CHOICES is
        # (kind, label), so swap them or the display label is stored as the
        # channel kind and the gateway tries to import a module named after it.
        [(label, key) for key, label in _CHANNEL_CHOICES],
        default=current,
        instruction="Telegram is the default, but any channel works.",
    )
    settings.channel.kind = str(kind)
    if kind == "desktop":
        settings.channel.allow_from = ()
        ui.info(
            "SoraDesk will use the local bridge at ws://127.0.0.1:18791. "
            "The bridge setup step will offer to install or start it."
        )
        return
    if kind == "telegram":
        _configure_telegram(settings, secrets, advanced=advanced)
        return

    label = _channel_label(kind)
    ui.section(
        f"Channel · {label}",
        "Paste the credentials for this channel. They are stored in "
        "secrets.env, not config.json.",
    )
    for key, field_label, secret in _CHANNEL_CREDENTIALS.get(kind, ()):
        env_value = os.getenv(key, "").strip()
        saved = str(secrets.get(key, "")).strip()
        current_value = env_value or saved
        if current_value:
            status = "environment" if env_value else "saved"
            ui.info(f"{field_label}: {status}")
            if not prompts.confirm(f"Replace the {field_label}?", default=False):
                continue
        if secret:
            value = prompts.password(field_label)
        else:
            value = prompts.text(field_label, current_value)
        value = str(value or "").strip()
        if value:
            secrets[key] = value
        elif not current_value:
            ui.warning(f"No {field_label} set; this channel will not start yet.")

    default_allow = ", ".join(settings.channel.allow_from)
    raw_allow = prompts.text(
        "Allowed sender IDs (comma separated, * for everyone)",
        default=default_allow,
        instruction="Leave blank to deny everyone until you configure access.",
    )
    settings.channel.allow_from = tuple(
        part.strip() for part in raw_allow.split(",") if part.strip()
    )
    if not settings.channel.allow_from:
        ui.warning(
            f"The allow list is empty. {label} messages will be ignored until "
            "you add sender IDs."
        )


def _desktop_bridge_command() -> list[str] | None:
    """Find an installed SoraDesk bridge command, if there is one."""
    name = "sora-desktop.exe" if os.name == "nt" else "sora-desktop"
    candidates: list[str] = []
    configured_bin = os.getenv("SORA_BIN_DIR", "").strip()
    if configured_bin:
        candidates.append(str(Path(configured_bin) / name))
    found = shutil.which(name)
    if found:
        candidates.append(found)
    local = Path(sys.executable).with_name(name)
    if local.exists():
        candidates.append(str(local))
    home = Path.home()
    candidates.extend(
        [
            str(home / ".local" / "bin" / name),
            str(home / ".local" / "share" / "sora-agent" / "venv" / "bin" / name),
            str(home / ".sora_agent" / "venv" / "bin" / name),
        ]
    )
    for candidate in dict.fromkeys(candidates):
        if Path(candidate).exists():
            return [candidate]
    try:
        importlib.import_module("sora_desktop")
    except ImportError:
        return None
    return [sys.executable, "-m", "sora_desktop"]


def _bridge_version() -> str | None:
    """Return the version of the bridge command that will actually run."""
    command = _desktop_bridge_command()
    if command is not None:
        try:
            result = subprocess.run(
                [*command, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            result = None
        if result is not None and result.returncode == 0:
            output = (result.stdout or result.stderr or "").strip()
            for token in reversed(output.split()):
                candidate = token.strip().lstrip("vV")
                parts = candidate.split(".")
                if (
                    len(parts) >= 2
                    and parts[0].isdigit()
                    and parts[1].isdigit()
                ):
                    return candidate
    return _bridge_module_version() or _bridge_metadata_version()


def _bridge_metadata_version() -> str | None:
    try:
        from importlib.metadata import version as dist_version

        return dist_version("sora-desktop")
    except Exception:  # noqa: BLE001 - metadata may be missing or stale
        return None


def _bridge_module_version() -> str | None:
    try:
        module = importlib.import_module("sora_desktop")
    except ImportError:
        return None
    return str(getattr(module, "__version__", "")) or None


def _bridge_running() -> bool:
    if os.name == "nt":
        # os.kill(pid, 0) terminates processes on Windows; skip the probe there.
        return False
    state = Path.home() / ".sora_agent" / "run" / "desktop.json"
    try:
        data = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    pid = data.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _bridge_status_label() -> str:
    version = _bridge_version()
    if version is None or _desktop_bridge_command() is None:
        return "not installed"
    return f"{version} · running" if _bridge_running() else f"{version} · stopped"


def _pip_install(specs: list[str], *, timeout: int = 600) -> bool:
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--quiet",
        "--disable-pip-version-check",
        "--upgrade",
        *specs,
    ]
    try:
        with ui.console.status("Installing the SoraDesk bridge..."):
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        ui.warning(f"pip could not run: {exc}")
        return False
    if result.returncode == 0:
        return True
    lines = (result.stderr or result.stdout or "").strip().splitlines()
    ui.warning("The SoraDesk bridge install failed.")
    for line in lines[-6:]:
        ui.info(line)
    return False


def _install_bridge_archive(version: str) -> bool:
    import tarfile
    import tempfile

    url = _SORADESK_ARCHIVE.format(version=version)
    try:
        with tempfile.TemporaryDirectory(prefix="sora-bridge-") as tmp:
            archive = Path(tmp) / "soradesk.tar.gz"
            with ui.console.status("Downloading the SoraDesk bridge archive..."):
                urllib.request.urlretrieve(url, archive)
            with tarfile.open(archive, "r:gz") as tar:
                try:
                    tar.extractall(tmp, filter="data")
                except TypeError:  # Python < 3.12
                    tar.extractall(tmp)
            bridge = Path(tmp) / f"SoraDesk-{version}" / "bridge"
            if not bridge.is_dir():
                ui.warning(f"The archive did not contain {bridge}.")
                return False
            return _pip_install([str(bridge)])
    except (OSError, urllib.error.URLError, tarfile.TarError) as exc:
        ui.warning(f"Could not download the SoraDesk bridge archive: {exc}")
        return False


def _link_desktop_command() -> None:
    name = "sora-desktop.exe" if os.name == "nt" else "sora-desktop"
    script = Path(sys.executable).with_name(name)
    if not script.exists():
        return
    configured_bin = os.getenv("SORA_BIN_DIR", "").strip()
    bin_dir = Path(configured_bin) if configured_bin else Path.home() / ".local" / "bin"
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            wrapper = bin_dir / "sora-desktop.cmd"
            wrapper.write_text(
                f'@echo off\r\nrem managed by sora-agent installer\r\n"{script}" %*\r\n',
                encoding="utf-8",
            )
        else:
            wrapper = bin_dir / "sora-desktop"
            wrapper.write_text(
                f'#!/usr/bin/env sh\n# managed by sora-agent installer\nexec "{script}" "$@"\n',
                encoding="utf-8",
            )
            wrapper.chmod(0o755)
    except OSError as exc:
        ui.info(f"Could not link sora-desktop into {bin_dir}: {exc}")


def _stop_desktop_bridge(command: list[str]) -> None:
    try:
        subprocess.run(
            [*command, "stop"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        ui.info(f"Could not stop the running bridge first: {exc}")


def _install_desktop_bridge(version: str = SORADESK_BRIDGE_VERSION) -> bool:
    ui.info(f"Installing sora-desktop {version} into this environment...")
    if _pip_install([_SORADESK_GIT.format(version=version)]):
        _link_desktop_command()
        return True
    ui.info("Git install failed; trying the release archive instead.")
    if _install_bridge_archive(version):
        _link_desktop_command()
        return True
    return False


def _configure_desktop_bridge() -> None:
    """Offer the SoraDesk bridge in both setup paths."""
    ui.section(
        "SoraDesk bridge",
        "The desktop client needs a local bridge. It runs beside SoraAgent and is "
        "independent of the chat channel you chose.",
    )
    command = _desktop_bridge_command()
    version = _bridge_version()
    ui.info(f"Current bridge: {_bridge_status_label()}")
    override = os.getenv("SORA_BRIDGE", "").strip().lower()
    if override in {"skip", "none", "no", "off"}:
        ui.info("SoraDesk bridge setup skipped (SORA_BRIDGE).")
        return
    if override in {"start", "run"}:
        _start_desktop_bridge()
        return
    if override in {"install", "yes", "on", "true"}:
        if command is not None and _bridge_running():
            _stop_desktop_bridge(command)
        if _install_desktop_bridge():
            _start_desktop_bridge()
        return
    choices: list[tuple[str, str]]
    if command is not None and version == SORADESK_BRIDGE_VERSION:
        choices = [
            ("[S] Start the installed bridge", "start"),
            (f"[U] Reinstall bridge {SORADESK_BRIDGE_VERSION}", "install"),
            ("[K] Skip for now", "skip"),
        ]
        default = "start"
    elif command is not None:
        choices = [
            (
                f"[U] Upgrade the bridge to {SORADESK_BRIDGE_VERSION} and start it",
                "install",
            ),
            ("[S] Start the installed bridge anyway", "start"),
            ("[K] Skip for now", "skip"),
        ]
        default = "install"
    else:
        choices = [
            (
                f"[I] Install bridge {SORADESK_BRIDGE_VERSION} and start it",
                "install",
            ),
            ("[K] Skip for now", "skip"),
        ]
        default = "install"
    choice = prompts.select(
        "Set up the SoraDesk desktop bridge?", choices, default=default
    )
    if choice == "skip":
        return
    if choice == "install":
        if command is not None and _bridge_running():
            _stop_desktop_bridge(command)
        if not _install_desktop_bridge():
            return
    _start_desktop_bridge()


def _start_desktop_bridge() -> None:
    """Start the local SoraDesk bridge and explain how to connect."""
    command = _desktop_bridge_command()
    if command is None:
        ui.warning("The SoraDesk bridge is not installed, so it could not be started.")
        ui.info(
            "Install it from the setup wizard, or run: "
            f"pip install \"{_SORADESK_GIT.format(version=SORADESK_BRIDGE_VERSION)}\""
        )
        return
    ui.section("SoraDesk bridge", "Starting the local bridge for the desktop app...")
    try:
        result = subprocess.run(
            [*command, "start"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        ui.warning(f"Could not start the SoraDesk bridge: {exc}")
        return
    output = (result.stdout or result.stderr or "").strip()
    if output:
        ui.info(output)
    if result.returncode != 0:
        ui.warning(
            "The bridge did not start. Run `sora-desktop logs` for details."
        )
        return
    ui.success("SoraDesk bridge is running at ws://127.0.0.1:18791")
    ui.info(
        "Open SoraDesk → Settings → Connections, add a Local or SSH profile, "
        "and connect to ws://127.0.0.1:18791."
    )


def _configure_telegram(
    settings: Settings, secrets: dict[str, str], *, advanced: bool
) -> None:
    ui.section(
        "Channel · Telegram",
        "Create a bot with @BotFather, then paste its token here. The token is "
        "stored in secrets.env, never in config.json.",
    )
    env_token = os.getenv("SORA_TELEGRAM_TOKEN", "").strip()
    current = secrets.get("SORA_TELEGRAM_TOKEN", "").strip()
    token = current or env_token
    if env_token:
        ui.info(
            "SORA_TELEGRAM_TOKEN is set in the environment. Environment "
            "variables override the saved value at runtime."
        )
    if current and not env_token:
        ui.info(f"Current token: {_mask(current)}")
        if prompts.confirm("Replace the Telegram bot token?", default=False):
            typed = prompts.password(
                "Telegram bot token", allow_blank=True
            )
            if typed:
                token = typed
    elif not env_token:
        token = prompts.password("Telegram bot token", allow_blank=False)
    if token and token != env_token:
        secrets["SORA_TELEGRAM_TOKEN"] = token

    default_allow = ", ".join(settings.channel.allow_from)
    raw_allow = prompts.text(
        "Allowed numeric Telegram user IDs (comma separated, * for everyone)",
        default=default_allow,
        validate=_validate_allow,
        instruction="Use @userinfobot to find your numeric id.",
    )
    settings.channel.allow_from = tuple(
        part.strip() for part in raw_allow.split(",") if part.strip()
    )
    settings.channel.kind = "telegram"
    if not settings.channel.allow_from:
        ui.warning(
            "The allow list is empty. Telegram messages will be ignored until "
            "you add your numeric user id."
        )

    if advanced:
        parse_value = prompts.select(
            "Parse mode",
            [
                ("None (plain text)", None),
                ("HTML", "HTML"),
                ("Markdown", "Markdown"),
                ("MarkdownV2", "MarkdownV2"),
            ],
            default=settings.channel.parse_mode,
        )
        settings.channel.parse_mode = parse_value
        settings.channel.api_base = prompts.text(
            "Telegram API base URL", settings.channel.api_base
        )
        settings.channel.poll_timeout = _ask_int(
            "Long-poll timeout (seconds)", settings.channel.poll_timeout, 0
        )
        settings.channel.request_timeout = _ask_float(
            "HTTP request timeout (seconds)",
            settings.channel.request_timeout,
            1.0,
        )
        settings.channel.max_message_chars = _ask_int(
            "Maximum characters per message",
            settings.channel.max_message_chars,
            1,
        )

    if token and prompts.confirm(
        "Verify the token with Telegram getMe?", default=True
    ):
        try:
            username = _fetch_bot_username(
                token, settings.channel.api_base
            )
            ui.success(f"Telegram bot verified: @{username}")
            ui.info(
                "Telegram display name and photo are managed with @BotFather; "
                "the ☁️ icon is used by Sora's own terminal UI."
            )
        except Exception as exc:  # noqa: BLE001 - network is optional
            ui.warning(f"Could not verify the token now: {exc}")
            ui.info("You can continue; the gateway will report auth errors.")


def _configure_provider(
    settings: Settings, secrets: dict[str, str], *, advanced: bool
) -> None:
    ui.section(
        "Main model",
        "Choose the provider and model that will answer and call tools.",
    )
    choices = [
        (f"{provider.label}", provider.id) for provider in providers()
    ]
    choices.append(("Mock (offline demo)", "mock"))
    previous_kind = settings.provider.kind
    kind = prompts.select(
        "Provider", choices, default=previous_kind
    )
    provider_changed = kind != previous_kind
    settings.provider.kind = kind
    if provider_changed:
        settings.provider.base_url = None
        settings.provider.context_window = FALLBACK_CONTEXT_WINDOW

    if kind == "mock":
        settings.provider.model = "mock"
        settings.provider.base_url = None
        settings.provider.context_window = FALLBACK_CONTEXT_WINDOW
        # Keep the preset temperature: 0.7 Recommended, 0.1 Advanced.
        ui.info("Mock mode needs no API key and never calls the network.")
        return

    info = provider_info(kind)
    if info is None:
        raise SettingsError(f"unknown provider kind: {kind}")
    if provider_changed:
        settings.provider.model = info.default_model
        if info.models:
            settings.provider.context_window = info.models[0].context_window

    if kind == "custom":
        settings.provider.base_url = prompts.text(
            "OpenAI-compatible base URL (for example https://host/v1)",
            settings.provider.base_url or "",
            validate=lambda value: (
                True
                if value.strip().startswith(("http://", "https://"))
                else "enter an http:// or https:// URL"
            ),
        )
    elif advanced:
        default_base = (
            settings.provider.base_url
            or os.getenv(info.base_env, "").strip()
            or info.default_base_url
            or ""
        )
        base = prompts.text(
            "Base URL (blank = provider default)",
            default_base,
        )
        settings.provider.base_url = base.strip() or None

    model_choices = [(item.display, item.id) for item in info.models]
    known_models = {value for _, value in model_choices}
    if (
        not provider_changed
        and settings.provider.model
        and settings.provider.model not in known_models
        and settings.provider.model != "mock"
    ):
        model_choices.insert(
            0,
            (
                f"{settings.provider.model} (current, not in catalog)",
                settings.provider.model,
            ),
        )
        known_models.add(settings.provider.model)
    if model_choices and not advanced:
        model_choices.append(("Other (type a model id)", "__other__"))
        selected = prompts.select(
            "Model",
            model_choices,
            default=settings.provider.model,
        )
        if selected == "__other__":
            settings.provider.model = prompts.text(
                "Model ID",
                settings.provider.model or info.default_model,
                validate=_validate_nonempty,
            )
        else:
            settings.provider.model = selected
    else:
        settings.provider.model = prompts.text(
            "Model ID",
            default=(
                settings.provider.model
                if settings.provider.model not in {"", "mock"}
                else info.default_model
            ),
            validate=_validate_nonempty,
        )

    detected = None
    if info.models:
        from ..model_catalog import context_window_for

        detected = context_window_for(kind, settings.provider.model)
    if detected is not None and not advanced:
        settings.provider.context_window = detected
    else:
        default_window = (
            detected
            or (
                settings.provider.context_window
                if settings.provider.model in {
                    item.id for item in info.models
                }
                else None
            )
            or FALLBACK_CONTEXT_WINDOW
        )
        settings.provider.context_window = _ask_int(
            "Context window in tokens",
            default_window,
            1_000,
        )

    _configure_key(settings, secrets, kind, advanced=advanced)

    if advanced:
        settings.limits.provider_timeout = _ask_float(
            "Provider request timeout (seconds)",
            settings.limits.provider_timeout,
            1.0,
        )
        settings.limits.provider_retries = _ask_int(
            "Provider retries for transient failures",
            settings.limits.provider_retries,
            0,
            20,
        )
        if prompts.confirm(
            "Send one tiny test request to verify the connection?",
            default=False,
        ):
            _test_provider(settings, secrets)


def _configure_key(
    settings: Settings,
    secrets: dict[str, str],
    kind: str,
    *,
    advanced: bool,
) -> None:
    info = provider_info(kind)
    if info is None:
        return
    env_key = os.getenv(info.key_env, "").strip()
    stored = secrets.get(info.key_env, "").strip()
    if env_key:
        ui.info(
            f"{info.key_env} is set in the environment; it will override any "
            "saved key at runtime."
        )
        if not advanced:
            return
        if not prompts.confirm(
            "Save a different key anyway (the environment still wins)?",
            default=False,
        ):
            return
    elif stored:
        ui.info(f"Current {info.key_env}: {_mask(stored)}")
        if not prompts.confirm("Replace the API key?", default=False):
            return
    typed = prompts.password(
        f"{info.key_env} (leave blank to configure later)",
        allow_blank=True,
    )
    if typed:
        secrets[info.key_env] = typed
        ui.success(f"API key saved to {secrets_path()}.")
    else:
        ui.warning(
            "No API key provided. The provider will fail until you set "
            f"{info.key_env} or run `sora set-key`."
        )


def _test_provider(settings: Settings, secrets: dict[str, str]) -> None:
    try:
        from ..providers import Message
        from ..runtime_setup import build_provider

        provider = build_provider(settings, secrets)
        with ui.console.status("Testing provider connection..."):
            turn = provider.complete_turn(
                [Message("user", "Reply with the single word: ok")], []
            )
        text = (turn.text or "").strip()
        ui.success(f"Provider responded: {text[:60] or '(empty response)'}")
    except Exception as exc:  # noqa: BLE001 - a failed test is not fatal
        ui.warning(f"Connection test failed: {exc}")
        ui.info("You can still save and fix the credential later.")


def _configure_agent(settings: Settings, *, minimal: bool) -> None:
    ui.section(
        "Agent",
        "The name and icon are display-only. Personality is prompt guidance, "
        "not an automatic rewrite of SOUL.md.",
    )
    settings.agent.name = prompts.text(
        "Agent name", settings.agent.name
    )
    settings.agent.icon = prompts.text(
        "Display icon (emoji or short text, blank to hide)",
        settings.agent.icon,
    )
    if not minimal:
        enable = prompts.confirm(
            "Enable a personality prompt layer?",
            default=settings.agent.personality.enabled,
        )
        if not enable:
            settings.agent.personality.base = "neutral"
            settings.agent.personality.warmth = "neutral"
        else:
            _ask_personality(settings)
    else:
        _ask_personality(settings)

    settings.provider.temperature = _ask_float(
        "Temperature (0.0–2.0)",
        settings.provider.temperature,
        0.0,
        maximum=2.0,
    )


def _ask_personality(settings: Settings) -> None:
    base_choices = [
        ("Professional", "professional"),
        ("Friendly", "friendly"),
        ("Candid", "candid"),
        ("Efficient", "efficient"),
    ]
    settings.agent.personality.base = prompts.select(
        "Personality",
        base_choices,
        default=(
            settings.agent.personality.base
            if settings.agent.personality.base in dict(base_choices).values()
            else "friendly"
        ),
    )
    settings.agent.personality.warmth = prompts.select(
        "Warmth",
        [
            ("Very cold", "very_cold"),
            ("Cold", "cold"),
            ("Neutral", "neutral"),
            ("Warm", "warm"),
            ("Very warm", "very_warm"),
        ],
        default=settings.agent.personality.warmth,
    )


def _configure_memory(settings: Settings) -> None:
    memory = settings.features.memory
    ui.section(
        "Memory",
        "Long-term memory is entirely optional. When it is off, no daily "
        "transcript and no CortexDB database are written.",
    )
    enabled = prompts.confirm(
        "Enable the memory architecture?",
        default=memory.enabled,
    )
    if not enabled:
        settings.features.memory = MemorySettings(enabled=False)
        ui.info("Memory is off. The agent still has the current conversation.")
        return

    memory.enabled = True
    memory.sidecar = prompts.confirm(
        "Use the CortexDB sidecar for long-term memory?",
        default=memory.sidecar,
    )
    memory.auto_download = prompts.confirm(
        "Download the CortexDB sidecar automatically when it is missing?",
        default=memory.auto_download,
    )
    memory.dream = prompts.confirm(
        "Run nightly dream consolidation?",
        default=memory.dream,
    )
    memory.backup = prompts.confirm(
        "Keep backups before each dream run?",
        default=memory.backup,
    )
    memory.wake = prompts.confirm(
        "Ask the main model to review dream reports?",
        default=memory.wake,
    )
    memory.retrieval_mode = prompts.select(
        "Recall retrieval mode",
        [
            ("Auto", "auto"),
            ("Lexical", "lexical"),
            ("Graph", "graph"),
            ("Personalized PageRank", "ppr"),
        ],
        default=memory.retrieval_mode,
    )
    memory.recall_top_k = _ask_int(
        "Recall results (top k)", memory.recall_top_k, 1, 50
    )
    memory.recall_max_chars = _ask_int(
        "Maximum characters in a recall result",
        memory.recall_max_chars,
        200,
    )
    if memory.dream:
        memory.dream_hour_utc = _ask_int(
            "Dream hour (UTC, 0–23)", memory.dream_hour_utc, 0, 23
        )
        memory.dream_rounds = _ask_int(
            "Dream rounds", memory.dream_rounds, 1, 20
        )
    if memory.sidecar:
        binary = prompts.text(
            "Sidecar binary path (blank = managed install under ~/.sora_agent/bin)",
            memory.sidecar_binary or "",
        )
        memory.sidecar_binary = binary.strip() or None
        memory.sidecar_start_timeout = _ask_float(
            "Sidecar startup timeout (seconds)",
            memory.sidecar_start_timeout,
            1.0,
        )


def _configure_files(settings: Settings) -> None:
    files = settings.features.files
    ui.section(
        "Files and images",
        "Download attachments and turn them into untrusted markdown in a user "
        "turn. This works even when the main model cannot see images.",
    )
    files.enabled = prompts.confirm(
        "Understand incoming files and images?", default=files.enabled
    )
    if not files.enabled:
        ui.info(
            "Attachments are ignored and the model only receives a note that "
            "they were sent."
        )
        return
    max_mb = _ask_int(
        "Maximum attachment size (MB)",
        max(1, files.max_file_bytes // (1024 * 1024)),
        1,
    )
    files.max_file_bytes = max_mb * 1024 * 1024
    files.max_chars = _ask_int(
        "Maximum characters per attachment", files.max_chars, 500
    )
    files.total_max_chars = _ask_int(
        "Maximum characters for all attachments",
        files.total_max_chars,
        files.max_chars,
    )
    model = prompts.text(
        "Vision model (blank = auto-select or use OCR/metadata)",
        files.vision_model or "",
    )
    files.vision_model = model.strip() or None


def _configure_tools(settings: Settings) -> None:
    ui.section(
        "Core tool pack",
        "File, shell, web, planning, code-execution, and delegation tools. "
        "Every tool is hidden behind find_tools. Writes, shell commands, and "
        "code execution still require approval.",
    )
    settings.features.tools = prompts.confirm(
        "Enable the built-in core tool pack?", default=settings.features.tools
    )
    if not settings.features.tools:
        ui.warning(
            "Core tools are off. The agent will only have tools that your "
            "deployment registers itself."
        )


def _configure_web_search(settings: Settings, secrets: dict[str, str]) -> None:
    search = settings.features.web_search
    ui.section(
        "Web search",
        "DuckDuckGo works without a key and is the default. Tavily and Brave "
        "use a saved API key; Custom points at a SearXNG or compatible JSON "
        "endpoint. Keys are written to secrets.env, never config.json.",
    )
    current = search.provider if search.provider != "auto" else "duckduckgo"
    provider = prompts.select(
        "Search provider",
        [
            ("DuckDuckGo (no key)", "duckduckgo"),
            ("Auto (custom > Tavily > Brave > DuckDuckGo)", "auto"),
            ("Tavily", "tavily"),
            ("Brave", "brave"),
            ("Custom endpoint / SearXNG", "custom"),
            ("Off", "off"),
        ],
        default=current,
    )
    search.provider = provider
    if provider in {"tavily", "brave"}:
        env_name = (
            "TAVILY_API_KEY" if provider == "tavily" else "BRAVE_SEARCH_API_KEY"
        )
        value = prompts.password(
            f"{env_name} (blank = keep the saved key)", allow_blank=True
        )
        if value.strip():
            update_secrets({env_name: value.strip()})
            secrets[env_name] = value.strip()
            ui.success(f"Saved {env_name} to {secrets_path()}")
    elif provider == "custom":
        url = prompts.text(
            "Search endpoint URL",
            search.url or "",
            validate=lambda value: (
                True
                if value.strip().startswith(("http://", "https://"))
                else "enter an http:// or https:// URL"
            ),
        )
        search.url = url.strip() or None
        token = prompts.password(
            "Bearer token for the endpoint (blank = keep the saved token/none)",
            allow_blank=True,
        )
        if token.strip():
            update_secrets({"SORA_WEB_SEARCH_API_KEY": token.strip()})
            secrets["SORA_WEB_SEARCH_API_KEY"] = token.strip()
            ui.success("Saved SORA_WEB_SEARCH_API_KEY to secrets.env")
    elif provider in {"duckduckgo", "off"}:
        ui.info(
            "DuckDuckGo needs no key."
            if provider == "duckduckgo"
            else "Web search is off; the web_search tool will return an error."
        )


def _code_package_state() -> list[str]:
    installed = []
    for package in ("requests", "numpy"):
        try:
            found = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            found = False
        if found:
            installed.append(package)
    return installed


def _configure_code_packages(settings: Settings) -> None:
    ui.section(
        "Python packages for execute_code",
        "The core environment is standard-library-only. Installing optional "
        "packages is never done by Recommended Setup; this opt-in only runs "
        "here in Advanced Setup.",
    )
    installed = _code_package_state()
    if installed:
        ui.info("Already importable: " + ", ".join(installed))
    choice = prompts.select(
        "Install optional code packages?",
        [
            ("Keep standard-library-only", "none"),
            ("requests (HTTP client)", "http"),
            ("numpy (numeric)", "scientific"),
            ("Both requests and numpy", "both"),
        ],
        default="none",
    )
    packages = {
        "http": ["requests"],
        "scientific": ["numpy"],
        "both": ["requests", "numpy"],
    }.get(choice, [])
    missing = [item for item in packages if item not in installed]
    if not missing:
        return
    command = f"{sys.executable} -m pip install " + " ".join(missing)
    ui.info("This will run: " + command)
    if not prompts.confirm(
        "Install these packages into the SoraAgent environment now?", default=False
    ):
        ui.info("Skipped. You can install them later with pip or `sora update --extras`.")
        return
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", *missing],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        ui.warning(f"Package installation failed: {exc}")
        return
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        ui.warning(
            "Package installation failed"
            + (": " + detail[-1] if detail else ".")
        )
        return
    ui.success("Installed: " + ", ".join(missing))


def _configure_identity(settings: Settings) -> None:
    ui.section(
        "Identity",
        "Identity stores USER.md and SOUL.md, injects them into the prompt, "
        "and redacts those details from memory writes.",
    )
    enabled = prompts.confirm(
        "Enable persistent identity?", default=settings.features.identity
    )
    settings.features.identity = enabled
    if not enabled:
        ui.warning(
            "Identity is off. Memory redaction against USER.md is unavailable."
        )
        return
    root = prompts.text(
        "Identity directory (blank = ~/.sora_agent/identity)",
        settings.paths.identity_root or "",
    )
    settings.paths.identity_root = root.strip() or None


def _configure_clock_calendar(settings: Settings) -> None:
    ui.section(
        "Clock and calendar",
        "The clock adds the current time to the prompt. The calendar exposes "
        "native event and to-do tools.",
    )
    settings.features.clock = prompts.confirm(
        "Inject the current time into the system prompt?",
        default=settings.features.clock,
    )
    settings.features.calendar = prompts.confirm(
        "Enable the native calendar tools?",
        default=settings.features.calendar,
    )
    if settings.features.calendar:
        db = prompts.text(
            "Calendar database path (blank = ~/.sora_agent/calendar.db)",
            settings.paths.calendar_db or "",
        )
        settings.paths.calendar_db = db.strip() or None


def _configure_sessions(settings: Settings) -> None:
    ui.section(
        "Conversation history",
        "Conversation history saves the unified conversation to disk. With it "
        "off, history stays in memory only for the current process; it does not "
        "remove context from the current conversation.",
    )
    enabled = prompts.confirm(
        "Persist the conversation across restarts?", default=settings.features.sessions
    )
    settings.features.sessions = enabled
    if enabled:
        root = prompts.text(
            "Conversation directory (blank = ~/.sora_agent/sessions)",
            settings.paths.sessions_root or "",
        )
        settings.paths.sessions_root = root.strip() or None


def _configure_limits(settings: Settings) -> None:
    ui.section(
        "Limits",
        "Bound tool steps, conversation history, and tool execution time.",
    )
    settings.limits.max_steps = _ask_int(
        "Maximum tool steps per turn", settings.limits.max_steps, 1
    )
    settings.limits.max_turns = _ask_int(
        "Conversation turns kept", settings.limits.max_turns, 0
    )
    settings.limits.tool_timeout = _ask_float(
        "Tool timeout (seconds)", settings.limits.tool_timeout, 0.1
    )
    settings.limits.max_tool_result_chars = _ask_int(
        "Maximum tool result characters",
        settings.limits.max_tool_result_chars,
        0,
    )


def _configure_streaming(settings: Settings) -> None:
    ui.section(
        "Streaming",
        "With streaming off, the provider returns one completed message "
        "instead of live token updates.",
    )
    settings.features.streaming = prompts.confirm(
        "Stream responses live?", default=settings.features.streaming
    )


def _configure_approval(settings: Settings) -> None:
    ui.section(
        "Approval",
        "Approval is a policy gate, not a convenience. Turning it off lets "
        "tools marked consequential execute without asking.",
    )
    if settings.features.approval == "off":
        ui.warning_panel(
            "Approval is OFF",
            [
                "Tools marked as requiring approval will execute immediately.",
                "Every call is still recorded in the audit trail, but nothing",
                "stops it before the side effect happens.",
            ],
        )
    settings.features.approval = prompts.select(
        "Approval policy",
        [
            ("Off — execute without asking", "off"),
            ("Ask — require a human decision", "ask"),
        ],
        default=settings.features.approval,
    )
    if settings.features.approval == "ask":
        settings.limits.approval_timeout = _ask_float(
            "Approval timeout (seconds)",
            settings.limits.approval_timeout,
            1.0,
        )


def _configure_quality(settings: Settings) -> None:
    ui.section(
        "Quality evaluation",
        "The structural quality gate runs after a turn and never changes "
        "execution. With it off, /eval reports that evaluation is disabled.",
    )
    settings.features.quality = prompts.confirm(
        "Enable post-run quality evaluation?", default=settings.features.quality
    )


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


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
    env_key = os.getenv(info.key_env, "").strip()
    stored = secrets.get(info.key_env, "").strip()
    if env_key:
        return f"{info.key_env} (environment, {_mask(env_key)})"
    if stored:
        return f"{info.key_env} (saved, {_mask(stored)})"
    return "not configured"


def _token_status(secrets: dict[str, str]) -> str:
    env_token = os.getenv("SORA_TELEGRAM_TOKEN", "").strip()
    stored = secrets.get("SORA_TELEGRAM_TOKEN", "").strip()
    if env_token:
        return f"environment ({_mask(env_token)})"
    if stored:
        return f"saved ({_mask(stored)})"
    return "not configured"


def _mask(secret: str) -> str:
    text = str(secret)
    if len(text) <= 8:
        return "•" * max(4, len(text))
    return f"{text[:4]}…{text[-4:]}"


# ---------------------------------------------------------------------------
# Validation and numeric prompts
# ---------------------------------------------------------------------------


def _validate_nonempty(value: str) -> bool | str:
    return True if value.strip() else "a value is required"


def _validate_allow(value: str) -> bool | str:
    text = value.strip()
    if not text:
        return True
    if text == "*":
        return True
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if not item.lstrip("-").isdigit():
            return "use numeric user ids, or * for everyone"
    return True


def _ask_int(
    message: str, default: int, minimum: int, maximum: int | None = None
) -> int:
    while True:
        raw = prompts.text(
            message,
            str(default),
            validate=lambda value: _validate_int(
                value, minimum, maximum
            ),
        )
        try:
            return int(raw)
        except ValueError:
            ui.warning("Enter a whole number.")


def _ask_float(
    message: str,
    default: float,
    minimum: float,
    maximum: float | None = None,
) -> float:
    while True:
        raw = prompts.text(
            message,
            f"{default:g}",
            validate=lambda value: _validate_float(
                value, minimum, maximum
            ),
        )
        try:
            return float(raw)
        except ValueError:
            ui.warning("Enter a number.")


def _validate_int(
    value: str, minimum: int, maximum: int | None
) -> bool | str:
    try:
        number = int(value)
    except ValueError:
        return "enter a whole number"
    if number < minimum:
        return f"must be at least {minimum}"
    if maximum is not None and number > maximum:
        return f"must be at most {maximum}"
    return True


def _validate_float(
    value: str, minimum: float, maximum: float | None
) -> bool | str:
    try:
        number = float(value)
    except ValueError:
        return "enter a number"
    if number < minimum:
        return f"must be at least {minimum:g}"
    if maximum is not None and number > maximum:
        return f"must be at most {maximum:g}"
    return True


# ---------------------------------------------------------------------------
# Network, finish, and edit-existing
# ---------------------------------------------------------------------------


def _fetch_bot_username(
    token: str, api_base: str = "https://api.telegram.org"
) -> str:
    url = f"{api_base.rstrip('/')}/bot{token}/getMe"
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"Telegram rejected the token ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"could not reach Telegram: {exc.reason}") from exc
    if not payload.get("ok"):
        raise RuntimeError(str(payload.get("description") or "getMe failed"))
    result = payload.get("result") or {}
    username = str(result.get("username") or "").strip()
    if not username:
        raise RuntimeError("Telegram returned no bot username")
    return username


def _finish(
    settings: Settings, secrets: dict[str, str], *, start_bridge: bool = True
) -> None:
    settings.setup.completed_at = datetime.now(UTC).isoformat(
        timespec="seconds"
    )
    ui.blank()
    config_file = save_settings(settings)
    secrets_file = save_secrets(secrets)
    ui.success(f"Configuration saved to {config_file}")
    ui.success(f"Secrets saved to {secrets_file} (mode 0600)")
    if start_bridge and str(settings.channel.kind).strip().lower() == "desktop":
        _start_desktop_bridge()
    if (
        settings.features.memory.enabled
        and settings.features.memory.sidecar
        and prompts.confirm(
            "Download and verify the CortexDB sidecar now?", default=True
        )
    ):
        _prepare_sidecar(settings, secrets)
    ui.blank()
    ui.section("Post-setup health check", "Verifying the features you selected.")
    from . import doctor as doctor_module

    doctor_module.run_doctor(settings, secrets)
    _next_steps(settings)


def _prepare_sidecar(settings: Settings, secrets: dict[str, str]) -> None:
    try:
        from ..memory.config import MemoryConfig
        from ..memory.sidecar import SidecarManager
        from ..runtime_setup import (
            effective_model,
            openai_compatible_base,
            resolve_api_key,
        )

        memory = settings.features.memory
        config = MemoryConfig.from_settings(
            memory.__dict__,
            root=settings.paths.memory_root,
            wake_model=effective_model(settings) if memory.wake else "",
            wake_base_url=(
                openai_compatible_base(settings) or ""
                if memory.wake
                else ""
            ),
            wake_api_key=resolve_api_key(settings, secrets) if memory.wake else "",
        )
        manager = SidecarManager(config)
        try:
            with ui.console.status("Preparing CortexDB sidecar..."):
                client = manager.ensure_running()
                healthy = client.health()
        finally:
            manager.stop()
        if healthy:
            ui.success("CortexDB sidecar is ready.")
        else:
            ui.warning("CortexDB started but its health check failed.")
    except Exception as exc:  # noqa: BLE001 - setup must not fail here
        ui.warning(f"CortexDB sidecar is not ready yet: {exc}")
        ui.info(
            "The gateway will retry on first use. You can also run "
            "`sora-memory doctor` later."
        )


def _next_steps(settings: Settings) -> None:
    ui.blank()
    ui.section("Ready")
    desktop_channel = str(settings.channel.kind).strip().lower() == "desktop"
    bridge_ready = _desktop_bridge_command() is not None
    start_rows = [
        ("Terminal chat", "sora chat"),
        ("One-shot task", 'sora run "check the status of PO-1234"'),
    ]
    if not desktop_channel:
        start_rows.append(
            (
                "Chat gateway",
                f"sora-gateway --channel {settings.channel.kind}",
            )
        )
    if desktop_channel or bridge_ready:
        start_rows.extend(
            [
                ("SoraDesk", "connect to ws://127.0.0.1:18791"),
                ("Bridge status", "sora-desktop status"),
            ]
        )
    start_rows.extend(
        [
            ("Health check", "sora doctor"),
            ("Edit settings", "sora setup"),
        ]
    )
    ui.kv_table("Start using Sora", start_rows)
    ui.info(
        f"Configuration: {config_path()}   Secrets: {secrets_path()}"
    )


def _edit_existing(settings: Settings, secrets: dict[str, str]) -> None:
    ui.info(
        f"Editing {config_path()} (mode: {settings.setup.mode}). "
        "Values are saved only when you confirm."
    )
    if settings.setup.mode == "advanced":
        _advanced_review(settings, secrets)
        _advanced_final_confirmation(settings)
    else:
        _recommended_review(settings, secrets)
    _finish(settings, secrets)
