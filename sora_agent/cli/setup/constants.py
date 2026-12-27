"""Shared wizard labels and channel credential metadata."""

from __future__ import annotations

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
