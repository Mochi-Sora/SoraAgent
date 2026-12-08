"""Dotted error codes and close codes for Sora Protocol v2."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

ERROR_PROTOCOL_MISMATCH = "core.protocol_mismatch"
ERROR_UNAUTHORIZED = "core.unauthorized"
ERROR_NOT_PAIRED = "core.not_paired"
ERROR_BAD_REQUEST = "core.bad_request"
ERROR_UNSUPPORTED = "core.unsupported"
ERROR_RATE_LIMITED = "core.rate_limited"
ERROR_INTERNAL = "core.internal"

ERROR_BUSY = "chat.busy"
ERROR_NO_TURN = "chat.no_turn"
ERROR_NO_APPROVAL = "chat.no_approval"
ERROR_NO_SESSION = "sessions.not_found"
ERROR_NO_ATTACHMENT = "media.not_found"
ERROR_MEDIA_GONE = "media.gone"
ERROR_TOO_LARGE = "media.too_large"

CLOSE_PROTOCOL_ERROR = 4400
CLOSE_UNAUTHORIZED = 4401
CLOSE_HELLO_TIMEOUT = 4408
CLOSE_TOO_LARGE = 1009
CLOSE_INTERNAL = 1011


class ProtocolError(Exception):
    """A structured protocol failure that maps to an error response frame."""

    def __init__(
        self,
        code: str,
        message: str,
        details: Mapping[str, Any] | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details) if details else {}
        self.retryable = retryable

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.details:
            error["details"] = dict(self.details)
        return error


__all__ = [
    "CLOSE_HELLO_TIMEOUT",
    "CLOSE_INTERNAL",
    "CLOSE_PROTOCOL_ERROR",
    "CLOSE_TOO_LARGE",
    "CLOSE_UNAUTHORIZED",
    "ERROR_BAD_REQUEST",
    "ERROR_BUSY",
    "ERROR_INTERNAL",
    "ERROR_MEDIA_GONE",
    "ERROR_NO_APPROVAL",
    "ERROR_NO_ATTACHMENT",
    "ERROR_NO_SESSION",
    "ERROR_NO_TURN",
    "ERROR_NOT_PAIRED",
    "ERROR_PROTOCOL_MISMATCH",
    "ERROR_RATE_LIMITED",
    "ERROR_TOO_LARGE",
    "ERROR_UNAUTHORIZED",
    "ERROR_UNSUPPORTED",
    "ProtocolError",
]
