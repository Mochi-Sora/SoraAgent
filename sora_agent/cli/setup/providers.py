"""Model provider, key, and connectivity configuration."""

from __future__ import annotations

import os

from ...model_catalog import (
    FALLBACK_CONTEXT_WINDOW,
    provider_info,
    providers,
)
from ...settings import (
    Settings,
    SettingsError,
    secrets_path,
)
from .. import prompts, ui
from ._compat import package as _pkg
from .validation import _mask, _validate_nonempty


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
        from ...model_catalog import context_window_for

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
        settings.provider.context_window = _pkg()._ask_int(
            "Context window in tokens",
            default_window,
            1_000,
        )

    _configure_key(settings, secrets, kind, advanced=advanced)

    if advanced:
        settings.limits.provider_timeout = _pkg()._ask_float(
            "Provider request timeout (seconds)",
            settings.limits.provider_timeout,
            1.0,
        )
        settings.limits.provider_retries = _pkg()._ask_int(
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
    if info.oauth:
        _configure_oauth(info.id, advanced=advanced)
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


def _configure_oauth(kind: str, *, advanced: bool) -> None:
    from ...codex_auth import (
        CodexAuthError,
        CodexTokenStore,
        prefer_device_login,
        run_device_login,
        run_login,
    )

    store = CodexTokenStore()
    try:
        tokens = store.load()
    except CodexAuthError as exc:
        ui.warning(str(exc))
        tokens = None
    if tokens is not None:
        identity = tokens.email or (
            f"{tokens.account_id[:8]}…" if tokens.account_id else "signed in"
        )
        ui.info(f"Signed in to Codex as {identity}.")
        if not advanced:
            return
        if not prompts.confirm(
            "Sign in again and replace the saved Codex sign-in?",
            default=False,
        ):
            return
    if not prompts.confirm("Sign in with ChatGPT/Codex now?", default=True):
        ui.warning(
            f"{kind} will fail until you run `sora login {kind}`."
        )
        return
    method = prompts.select(
        "How should the browser callback reach SoraAgent?",
        [
            ("Device code (open a URL and enter a one-time code)", "device"),
            ("Browser on this machine (localhost callback)", "browser"),
            ("Remote host (paste the callback URL)", "paste"),
        ],
        default="device" if prefer_device_login() else "browser",
    )
    try:
        if method == "device":
            tokens = run_device_login(notify=ui.info)
        else:
            tokens = run_login(
                notify=ui.info,
                open_browser=(method == "browser"),
                manual=(method == "paste"),
            )
    except (CodexAuthError, KeyboardInterrupt) as exc:
        ui.warning(f"Codex sign-in failed: {exc}")
        ui.info(
            f"You can retry later with `sora login {kind}` (add `--device` or "
            "`--paste` on a remote or headless host)."
        )
        return
    identity = tokens.email or (
        f"{tokens.account_id[:8]}…" if tokens.account_id else "signed in"
    )
    ui.success(f"Signed in to Codex as {identity}.")


def _test_provider(settings: Settings, secrets: dict[str, str]) -> None:
    try:
        from ...providers import Message
        from ...runtime_setup import build_provider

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
