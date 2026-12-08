"""Frame construction and parsing for protocol v1.

This module is dependency-free: it uses only the Python standard library.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from .version import PROTOCOL_VERSION

FRAME_MAX_BYTES = 1024 * 1024


@dataclass(frozen=True)
class RequestFrame:
    """One parsed client request; ``body`` is the raw frame object."""

    id: str
    type: str
    version: object
    body: dict[str, Any]


def parse_request(text: str) -> RequestFrame | None:
    """Parse a text frame; ``None`` when it is not a usable request."""
    try:
        raw: object = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    body = cast(dict[str, Any], raw)
    frame_id = body.get("id")
    frame_type = body.get("type")
    if isinstance(frame_id, bool) or not isinstance(frame_id, (str, int)):
        return None
    if not isinstance(frame_type, str) or not frame_type:
        return None
    return RequestFrame(id=str(frame_id), type=frame_type, version=body.get("v"), body=body)


def encode_frame(frame: Mapping[str, Any]) -> str:
    """Serialize a frame exactly as the v1 bridge writes it to the wire."""
    return json.dumps(frame, ensure_ascii=False, separators=(",", ":"))


def ok_response(request_id: str, result: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build a success response frame."""
    return {
        "v": PROTOCOL_VERSION,
        "id": request_id,
        "ok": True,
        "result": dict(result) if result is not None else {},
    }


def error_response(
    request_id: str,
    code: str,
    message: str,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an error response frame."""
    error: dict[str, Any] = {"code": code, "message": message}
    if details:
        error["details"] = dict(details)
    return {"v": PROTOCOL_VERSION, "id": request_id, "ok": False, "error": error}


def event_frame(event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build a server push event frame."""
    return {"v": PROTOCOL_VERSION, "type": event_type, "event": dict(payload)}


__all__ = [
    "FRAME_MAX_BYTES",
    "RequestFrame",
    "encode_frame",
    "error_response",
    "event_frame",
    "ok_response",
    "parse_request",
]
