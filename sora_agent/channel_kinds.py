"""Canonical chat-channel identifiers shared by setup, settings, and the gateway.

The wizard shows human-friendly labels, while the gateway imports
``sora_agent.channels.<kind>``. Keeping the mapping in one place prevents a
label such as ``Desktop app (SoraDesk)`` from being stored as the channel kind.

Stdlib-only so core modules can import it without pulling in the CLI stack.
"""

from __future__ import annotations

CHANNEL_CHOICES: tuple[tuple[str, str], ...] = (
    ("desktop", "Desktop app (SoraDesk)"),
    ("telegram", "Telegram"),
    ("discord", "Discord"),
    ("slack", "Slack"),
    ("whatsapp", "WhatsApp Cloud API"),
    ("teams", "Microsoft Teams"),
    ("signal", "Signal"),
    ("googlechat", "Google Chat"),
    ("matrix", "Matrix"),
    ("feishu", "Feishu / Lark"),
    ("imessage", "iMessage"),
)

CHANNEL_LABELS: dict[str, str] = dict(CHANNEL_CHOICES)

_LABEL_TO_KIND = {label.lower(): kind for kind, label in CHANNEL_CHOICES}


def normalize_channel_kind(value: str | None) -> str:
    """Return the canonical channel kind for a kind or a display label.

    Unknown values are returned stripped and lowercased so callers still get a
    stable string for error messages.
    """
    lowered = str(value or "").strip().lower()
    if lowered in CHANNEL_LABELS:
        return lowered
    return _LABEL_TO_KIND.get(lowered, lowered)
