"""Sora protocol core.

This package contains the frozen v1 framing, parsing, errors, value helpers,
and the handler registry. v1 is deprecated as of SoraAgent 0.4.3 and is removed
in 0.5.0; new integrations use :mod:`sora_agent.protocol.v2`, specified in
``docs/protocol/v2.md``.
"""

from __future__ import annotations

from .auth import TRUSTED_LOOPBACK_DEVICE
from .errors import (
    CLOSE_HELLO_TIMEOUT,
    CLOSE_PROTOCOL_ERROR,
    CLOSE_UNAUTHORIZED,
    ERROR_BAD_REQUEST,
    ERROR_BUSY,
    ERROR_INTERNAL,
    ERROR_MEDIA_GONE,
    ERROR_NO_APPROVAL,
    ERROR_NO_ATTACHMENT,
    ERROR_NO_SESSION,
    ERROR_NO_TURN,
    ERROR_NOT_PAIRED,
    ERROR_PROTOCOL_MISMATCH,
    ERROR_RATE_LIMITED,
    ERROR_TOO_LARGE,
    ERROR_UNAUTHORIZED,
    ERROR_UNSUPPORTED,
)
from .frames import (
    FRAME_MAX_BYTES,
    RequestFrame,
    encode_frame,
    error_response,
    event_frame,
    ok_response,
    parse_request,
)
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
    PROTOCOL_VERSION_V1,
    PROTOCOL_VERSION_V2,
    SUPPORTED_VERSIONS,
)

__all__ = [
    "ARGS_PREVIEW_MAX_CHARS",
    "CLOSE_HELLO_TIMEOUT",
    "CLOSE_PROTOCOL_ERROR",
    "CLOSE_UNAUTHORIZED",
    "ERROR_BAD_REQUEST",
    "ERROR_BUSY",
    "ERROR_INTERNAL",
    "ERROR_MEDIA_GONE",
    "ERROR_NOT_PAIRED",
    "ERROR_NO_APPROVAL",
    "ERROR_NO_ATTACHMENT",
    "ERROR_NO_SESSION",
    "ERROR_NO_TURN",
    "ERROR_PROTOCOL_MISMATCH",
    "ERROR_RATE_LIMITED",
    "ERROR_TOO_LARGE",
    "ERROR_UNAUTHORIZED",
    "ERROR_UNSUPPORTED",
    "FRAME_MAX_BYTES",
    "LATEST_PROTOCOL_VERSION",
    "PREVIEW_MAX_CHARS",
    "PROTOCOL_VERSION",
    "PROTOCOL_VERSION_V1",
    "PROTOCOL_VERSION_V2",
    "SUPPORTED_VERSIONS",
    "TRUSTED_LOOPBACK_DEVICE",
    "Registry",
    "RequestFrame",
    "clamp_int",
    "diff_preview",
    "encode_frame",
    "epoch_ms",
    "error_response",
    "event_frame",
    "ok_response",
    "optional_text",
    "parse_request",
    "preview_text",
    "tool_summary",
    "truncate_text",
]
