"""Stable error and close-code constants for the Sora protocol."""

from __future__ import annotations

ERROR_PROTOCOL_MISMATCH = "protocol_mismatch"
ERROR_UNAUTHORIZED = "unauthorized"
ERROR_NOT_PAIRED = "not_paired"
ERROR_BAD_REQUEST = "bad_request"
ERROR_UNSUPPORTED = "unsupported"
ERROR_BUSY = "busy"
ERROR_NO_SESSION = "no_session"
ERROR_NO_TURN = "no_turn"
ERROR_NO_APPROVAL = "no_approval"
ERROR_NO_ATTACHMENT = "no_attachment"
ERROR_MEDIA_GONE = "media_gone"
ERROR_TOO_LARGE = "too_large"
ERROR_RATE_LIMITED = "rate_limited"
ERROR_INTERNAL = "internal"

CLOSE_PROTOCOL_ERROR = 4400
CLOSE_UNAUTHORIZED = 4401
CLOSE_HELLO_TIMEOUT = 4408

__all__ = [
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
]
