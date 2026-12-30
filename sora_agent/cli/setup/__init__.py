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
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime

from ... import __version__
from ...channel_kinds import CHANNEL_CHOICES as _CHANNEL_CHOICES  # noqa: F401
from ...channel_kinds import CHANNEL_LABELS as _CHANNEL_LABELS  # noqa: F401
from ...model_catalog import (
    FALLBACK_CONTEXT_WINDOW as FALLBACK_CONTEXT_WINDOW,
)
from ...model_catalog import (
    format_tokens as format_tokens,
)
from ...model_catalog import (
    provider_info as provider_info,
)
from ...model_catalog import (
    providers as providers,
)
from ...settings import (
    MODES,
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
)
from ...settings import (
    MemorySettings as MemorySettings,
)
from ...settings import (
    update_secrets as update_secrets,
)
from .. import prompts, ui
from ..prompts import WizardCancelled
from .bridge import _SORADESK_ARCHIVE as _SORADESK_ARCHIVE
from .bridge import _SORADESK_GIT as _SORADESK_GIT
from .bridge import SORADESK_BRIDGE_VERSION as SORADESK_BRIDGE_VERSION
from .bridge import _bridge_metadata_version as _bridge_metadata_version
from .bridge import _bridge_module_version as _bridge_module_version
from .bridge import _bridge_running as _bridge_running
from .bridge import _bridge_status_label as _bridge_status_label
from .bridge import _bridge_version as _bridge_version
from .bridge import _configure_desktop_bridge as _configure_desktop_bridge
from .bridge import _desktop_bridge_command as _desktop_bridge_command
from .bridge import _install_bridge_archive as _install_bridge_archive
from .bridge import _install_desktop_bridge as _install_desktop_bridge
from .bridge import _link_desktop_command as _link_desktop_command
from .bridge import _pip_install as _pip_install
from .bridge import _stop_desktop_bridge as _stop_desktop_bridge
from .channels import _channel_credentials_status as _channel_credentials_status
from .channels import _channel_label as _channel_label
from .channels import _configure_channel as _configure_channel
from .channels import _configure_telegram as _configure_telegram
from .channels import _fetch_bot_username as _fetch_bot_username
from .channels import _token_status as _token_status
from .constants import _APPROVAL_LABELS as _APPROVAL_LABELS
from .constants import _CHANNEL_CREDENTIALS as _CHANNEL_CREDENTIALS
from .constants import _PERSONALITY_LABELS as _PERSONALITY_LABELS
from .constants import _WARMTH_LABELS as _WARMTH_LABELS
from .constants import _WEB_SEARCH_LABELS as _WEB_SEARCH_LABELS
from .providers import _configure_key as _configure_key
from .providers import _configure_provider as _configure_provider
from .providers import _test_provider as _test_provider
from .review import _key_status as _key_status
from .review import _personality_label as _personality_label
from .review import _provider_label as _provider_label
from .review import _show_advanced_settings as _show_advanced_settings
from .review import _show_recommended_settings as _show_recommended_settings
from .sections import _ask_personality as _ask_personality
from .sections import _configure_agent as _configure_agent
from .sections import _configure_approval as _configure_approval
from .sections import _configure_clock_calendar as _configure_clock_calendar
from .sections import _configure_delegation as _configure_delegation
from .sections import _configure_files as _configure_files
from .sections import _configure_identity as _configure_identity
from .sections import _configure_limits as _configure_limits
from .sections import _configure_memory as _configure_memory
from .sections import _configure_quality as _configure_quality
from .sections import _configure_scheduled as _configure_scheduled
from .sections import _configure_sessions as _configure_sessions
from .sections import _configure_streaming as _configure_streaming
from .sections import _configure_tools as _configure_tools
from .sections import _configure_web_search as _configure_web_search
from .validation import _ask_float as _ask_float
from .validation import _ask_int as _ask_int
from .validation import _mask as _mask
from .validation import _validate_allow as _validate_allow
from .validation import _validate_float as _validate_float
from .validation import _validate_int as _validate_int
from .validation import _validate_nonempty as _validate_nonempty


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


def _recommended_flow(settings: Settings, secrets: dict[str, str]) -> None:
    ui.section(
        "Recommended Setup",
        "Everything is enabled and tuned for daily use. Only the channel, "
        "main model, and a few agent details are asked here.",
    )
    _configure_channel(settings, secrets, advanced=False)
    _configure_provider(settings, secrets, advanced=False)
    _configure_agent(settings, minimal=True)
    _configure_scheduled(settings, default=True)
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
                ("[S] Edit scheduled check-ins", "scheduled"),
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
        elif choice == "scheduled":
            _configure_scheduled(settings)
        elif choice == "desktop":
            _configure_desktop_bridge()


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
    _configure_scheduled(settings)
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
                ("Scheduled check-ins", "scheduled"),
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
            "scheduled": lambda: _configure_scheduled(settings),
            "limits": lambda: _configure_limits(settings),
            "streaming": lambda: _configure_streaming(settings),
            "approval": lambda: _configure_approval(settings),
            "delegation": lambda: _configure_delegation(settings),
            "quality": lambda: _configure_quality(settings),
            "desktop": _configure_desktop_bridge,
        }
        dispatch[section]()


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
    from .. import doctor as doctor_module

    doctor_module.run_doctor(settings, secrets)
    _next_steps(settings)


def _prepare_sidecar(settings: Settings, secrets: dict[str, str]) -> None:
    try:
        from ...memory.config import MemoryConfig
        from ...memory.sidecar import SidecarManager
        from ...runtime_setup import (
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
