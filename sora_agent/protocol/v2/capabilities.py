"""Capability names and negotiation for Sora Protocol v2."""

from __future__ import annotations

from collections.abc import Iterable

CAP_CORE_HELLO = "core.hello"
CAP_CORE_PING = "core.ping"
CAP_CORE_CANCEL = "core.cancel"
CAP_CORE_RESUME = "core.resume"
CAP_CORE_UPDATE = "core.update"

CAP_CHAT_SEND = "chat.send"
CAP_CHAT_STREAMING = "chat.streaming"
CAP_CHAT_APPROVALS = "chat.approvals"
CAP_CHAT_HISTORY = "chat.history"
CAP_CHAT_OPTIONS = "chat.options"
CAP_CHAT_EDIT = "chat.edit"
CAP_MEMORY_STATS = "memory.stats"
CAP_MEMORY_SEARCH = "memory.search"
CAP_CALENDAR_LIST = "calendar.list"
CAP_MEDIA_UPLOAD = "media.upload"
CAP_MEDIA_FETCH = "media.fetch"
CAP_SPECIALISTS_LIST = "specialists.list"
CAP_EVENTS_SUBSCRIBE = "events.subscribe"
CAP_EVENTS_REPLAY = "events.replay"
CAP_PLUGINS_MANIFEST = "plugins.manifest"

CORE_CAPABILITIES = frozenset(
    {
        CAP_CORE_HELLO,
        CAP_CORE_PING,
        CAP_CORE_CANCEL,
        CAP_CORE_RESUME,
        CAP_CORE_UPDATE,
    }
)


def normalize(values: Iterable[object] | None) -> tuple[str, ...]:
    """Return sorted, de-duplicated capability strings."""
    if values is None:
        return ()
    seen: set[str] = set()
    for value in values:
        if isinstance(value, str) and value.strip():
            seen.add(value.strip())
    return tuple(sorted(seen))


def negotiate(
    offered: Iterable[object] | None, supported: Iterable[object] | None
) -> tuple[str, ...]:
    """Return the intersection of client and server capabilities."""
    return tuple(sorted(set(normalize(offered)) & set(normalize(supported))))


def supports(capabilities: Iterable[str], capability: str) -> bool:
    """True when ``capability`` is present."""
    return capability in set(capabilities)


__all__ = [
    "CAP_CALENDAR_LIST",
    "CAP_CHAT_APPROVALS",
    "CAP_CHAT_EDIT",
    "CAP_CHAT_HISTORY",
    "CAP_CHAT_OPTIONS",
    "CAP_CHAT_SEND",
    "CAP_CHAT_STREAMING",
    "CAP_CORE_CANCEL",
    "CAP_CORE_HELLO",
    "CAP_CORE_PING",
    "CAP_CORE_RESUME",
    "CAP_CORE_UPDATE",
    "CAP_EVENTS_REPLAY",
    "CAP_EVENTS_SUBSCRIBE",
    "CAP_MEDIA_FETCH",
    "CAP_MEDIA_UPLOAD",
    "CAP_MEMORY_SEARCH",
    "CAP_MEMORY_STATS",
    "CAP_PLUGINS_MANIFEST",
    "CAP_SPECIALISTS_LIST",
    "CORE_CAPABILITIES",
    "negotiate",
    "normalize",
    "supports",
]
