"""Chat-channel selection and credential prompts."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from ...channel_kinds import CHANNEL_CHOICES as _CHANNEL_CHOICES
from ...channel_kinds import CHANNEL_LABELS as _CHANNEL_LABELS
from ...settings import (
    Settings,
)
from .. import prompts, ui
from ._compat import package as _pkg
from .constants import _CHANNEL_CREDENTIALS
from .validation import _mask, _validate_allow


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
        settings.channel.poll_timeout = _pkg()._ask_int(
            "Long-poll timeout (seconds)", settings.channel.poll_timeout, 0
        )
        settings.channel.request_timeout = _pkg()._ask_float(
            "HTTP request timeout (seconds)",
            settings.channel.request_timeout,
            1.0,
        )
        settings.channel.max_message_chars = _pkg()._ask_int(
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


def _token_status(secrets: dict[str, str]) -> str:
    env_token = os.getenv("SORA_TELEGRAM_TOKEN", "").strip()
    stored = secrets.get("SORA_TELEGRAM_TOKEN", "").strip()
    if env_token:
        return f"environment ({_mask(env_token)})"
    if stored:
        return f"saved ({_mask(stored)})"
    return "not configured"
