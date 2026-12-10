"""Sora protocol core.

Sora Protocol v2 lives in :mod:`sora_agent.protocol.v2` and is specified in
``docs/protocol/v2.md``. The v1 wire protocol was removed in SoraAgent 0.4.4;
this package keeps the shared registry, value helpers, and version constants
used by v2 adapters.
"""

from __future__ import annotations

from .registry import Registry
from .values import (
    ARGS_PREVIEW_MAX_CHARS,
    PREVIEW_MAX_CHARS,
    clamp_int,
    diff_preview,
    epoch_ms,
    optional_text,
    preview_text,
    tool_summary,
    truncate_text,
)
from .version import (
    LATEST_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_V2,
    SUPPORTED_VERSIONS,
)

__all__ = [
    "ARGS_PREVIEW_MAX_CHARS",
    "LATEST_PROTOCOL_VERSION",
    "PREVIEW_MAX_CHARS",
    "PROTOCOL_VERSION",
    "PROTOCOL_VERSION_V2",
    "SUPPORTED_VERSIONS",
    "Registry",
    "clamp_int",
    "diff_preview",
    "epoch_ms",
    "optional_text",
    "preview_text",
    "tool_summary",
    "truncate_text",
]
