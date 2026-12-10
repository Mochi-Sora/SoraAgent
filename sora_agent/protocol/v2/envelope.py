"""JSON envelope for Sora Protocol v2.

Envelopes are dependency-free and deliberately strict about the version and
request shape, while tolerating unknown fields inside params and results.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Union, cast

from ..version import PROTOCOL_VERSION_V2
from .errors import ERROR_BAD_REQUEST, ERROR_PROTOCOL_MISMATCH, ProtocolError

PROTOCOL_VERSION = PROTOCOL_VERSION_V2
FRAME_MAX_BYTES = 1024 * 1024

_TYPE_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")


@dataclass(frozen=True)
class RequestFrame:
    """One parsed v2 request."""

    id: str
    type: str
    params: dict[str, Any]
    version: int
    body: dict[str, Any]


@dataclass(frozen=True)
class ResponseFrame:
    """One parsed v2 response."""

    id: str
    ok: bool
    result: dict[str, Any] | None
    error: dict[str, Any] | None
    version: int
    body: dict[str, Any]


@dataclass(frozen=True)
class EventFrame:
    """One parsed v2 event."""

    type: str
    event: dict[str, Any]
    seq: int | None
    version: int
    body: dict[str, Any]


Frame = Union[RequestFrame, ResponseFrame, EventFrame]


def _loads(text: str) -> dict[str, Any]:
    try:
        raw: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(ERROR_BAD_REQUEST, "frame is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise ProtocolError(ERROR_BAD_REQUEST, "frame must be a JSON object")
    return cast(dict[str, Any], raw)


def _frame_id(raw: Mapping[str, Any]) -> str:
    value = raw.get("id")
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ProtocolError(ERROR_BAD_REQUEST, "frame id must be a string or integer")
    return str(value)


def _frame_type(raw: Mapping[str, Any]) -> str:
    value = raw.get("type")
    if not isinstance(value, str) or not _TYPE_RE.match(value):
        raise ProtocolError(
            ERROR_BAD_REQUEST,
            "frame type must be a dotted name such as core.ping",
        )
    return value


def _check_version(raw: Mapping[str, Any]) -> int:
    version = raw.get("v")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(
            ERROR_PROTOCOL_MISMATCH,
            f"this endpoint speaks protocol v{PROTOCOL_VERSION}",
        )
    return PROTOCOL_VERSION


def peek_request_id(text: str) -> str:
    """Best-effort id extraction for malformed frames."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return ""
    if not isinstance(raw, dict):
        return ""
    value = raw.get("id")
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return ""
    return str(value)


def parse_request(text: str) -> RequestFrame:
    """Parse a v2 request, raising ``ProtocolError`` for invalid frames."""
    raw = _loads(text)
    version = _check_version(raw)
    frame_id = _frame_id(raw)
    frame_type = _frame_type(raw)
    params = raw.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ProtocolError(ERROR_BAD_REQUEST, "params must be a JSON object")
    return RequestFrame(
        id=frame_id,
        type=frame_type,
        params=dict(cast(dict[str, Any], params)),
        version=version,
        body=raw,
    )


def parse_response(text: str) -> ResponseFrame:
    """Parse a v2 response."""
    raw = _loads(text)
    version = _check_version(raw)
    frame_id = _frame_id(raw)
    ok = raw.get("ok")
    if not isinstance(ok, bool):
        raise ProtocolError(ERROR_BAD_REQUEST, "response ok must be a boolean")
    result = raw.get("result")
    error = raw.get("error")
    if ok and error is not None:
        raise ProtocolError(ERROR_BAD_REQUEST, "a successful response cannot carry error")
    if not ok and not isinstance(error, dict):
        raise ProtocolError(ERROR_BAD_REQUEST, "a failed response must carry error")
    return ResponseFrame(
        id=frame_id,
        ok=ok,
        result=dict(cast(dict[str, Any], result)) if isinstance(result, dict) else None,
        error=dict(cast(dict[str, Any], error)) if isinstance(error, dict) else None,
        version=version,
        body=raw,
    )


def parse_event(text: str) -> EventFrame:
    """Parse a v2 event."""
    raw = _loads(text)
    version = _check_version(raw)
    frame_type = _frame_type(raw)
    event = raw.get("event")
    if not isinstance(event, dict):
        raise ProtocolError(ERROR_BAD_REQUEST, "event must be a JSON object")
    seq = raw.get("seq")
    if seq is not None and (isinstance(seq, bool) or not isinstance(seq, int)):
        raise ProtocolError(ERROR_BAD_REQUEST, "seq must be an integer")
    return EventFrame(
        type=frame_type,
        event=dict(cast(dict[str, Any], event)),
        seq=seq,
        version=version,
        body=raw,
    )


def parse_frame(text: str) -> Frame:
    """Parse any v2 frame."""
    raw = _loads(text)
    if "ok" in raw:
        return parse_response(text)
    if "event" in raw:
        return parse_event(text)
    return parse_request(text)


def request_frame(
    request_id: str, request_type: str, params: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Build a request frame."""
    frame: dict[str, Any] = {"v": PROTOCOL_VERSION, "id": request_id, "type": request_type}
    if params is not None:
        frame["params"] = dict(params)
    return frame


def success_response(request_id: str, result: Mapping[str, Any] | None = None) -> dict[str, Any]:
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
    retryable: bool = False,
) -> dict[str, Any]:
    """Build an error response frame."""
    error: dict[str, Any] = {
        "code": code,
        "message": message,
        "retryable": retryable,
    }
    if details:
        error["details"] = dict(details)
    return {"v": PROTOCOL_VERSION, "id": request_id, "ok": False, "error": error}


def error_response_from(request_id: str, error: ProtocolError) -> dict[str, Any]:
    """Build an error response from a ``ProtocolError``."""
    return {
        "v": PROTOCOL_VERSION,
        "id": request_id,
        "ok": False,
        "error": error.to_dict(),
    }


def event_frame(
    event_type: str,
    event: Mapping[str, Any],
    seq: int | None = None,
    *,
    topic: str | None = None,
    event_seq: int | None = None,
) -> dict[str, Any]:
    """Build an event frame.

    ``topic`` and ``event_seq`` are set on events fanned out through
    ``events.subscribe``. The session ``seq`` stays the per-connection resume
    marker; ``event_seq`` is the server-wide subscription sequence.
    """
    frame: dict[str, Any] = {
        "v": PROTOCOL_VERSION,
        "type": event_type,
        "event": dict(event),
    }
    if seq is not None:
        frame["seq"] = seq
    if topic is not None:
        frame["topic"] = topic
    if event_seq is not None:
        frame["event_seq"] = event_seq
    return frame


def encode_frame(frame: Mapping[str, Any]) -> str:
    """Serialize a frame to compact UTF-8 JSON."""
    return json.dumps(frame, ensure_ascii=False, separators=(",", ":"))


__all__ = [
    "FRAME_MAX_BYTES",
    "PROTOCOL_VERSION",
    "EventFrame",
    "Frame",
    "RequestFrame",
    "ResponseFrame",
    "encode_frame",
    "error_response",
    "error_response_from",
    "event_frame",
    "parse_event",
    "parse_frame",
    "parse_request",
    "parse_response",
    "peek_request_id",
    "request_frame",
    "success_response",
]
