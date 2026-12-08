from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

import pytest

import sora_agent.protocol as protocol
from sora_agent.protocol import (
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
    PROTOCOL_VERSION,
    RequestFrame,
    clamp_int,
    diff_preview,
    encode_frame,
    epoch_ms,
    error_response,
    event_frame,
    ok_response,
    optional_text,
    parse_request,
    preview_text,
    tool_summary,
    truncate_text,
)
from sora_agent.protocol.registry import Registry


def test_encode_frame_matches_v1_wire_bytes() -> None:
    frame = ok_response("r-1", {"session_id": "s-1", "turn_id": "t-1"})
    assert encode_frame(frame) == (
        '{"v":1,"id":"r-1","ok":true,"result":{"session_id":"s-1","turn_id":"t-1"}}'
    )


def test_encode_frame_keeps_unicode_and_compact_separators() -> None:
    assert encode_frame({"text": "hé…"}) == '{"text":"hé…"}'


def test_parse_request_reads_top_level_params() -> None:
    text = '{"v":1,"id":"r-1","type":"chat.send","session_id":null,"text":"hello"}'
    frame = parse_request(text)
    assert isinstance(frame, RequestFrame)
    assert frame.id == "r-1"
    assert frame.type == "chat.send"
    assert frame.version == 1
    assert frame.body == {
        "v": 1,
        "id": "r-1",
        "type": "chat.send",
        "session_id": None,
        "text": "hello",
    }
    assert encode_frame(frame.body) == text


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"type":"ping"}',
        '{"id":"r"}',
        '{"id":true,"type":"ping"}',
        '{"id":"r","type":""}',
        '{"id":["r"],"type":"ping"}',
    ],
)
def test_parse_request_rejects_malformed_frames(text: str) -> None:
    assert parse_request(text) is None


def test_parse_request_accepts_integer_ids() -> None:
    frame = parse_request('{"v":1,"id":7,"type":"ping","ts":1}')
    assert frame is not None
    assert frame.id == "7"


def test_ok_response_shape() -> None:
    assert ok_response("r-1") == {"v": 1, "id": "r-1", "ok": True, "result": {}}
    assert ok_response("r-1", {"a": 1}) == {
        "v": 1,
        "id": "r-1",
        "ok": True,
        "result": {"a": 1},
    }


def test_error_response_includes_details_only_when_present() -> None:
    assert error_response("r-1", ERROR_BAD_REQUEST, "nope") == {
        "v": 1,
        "id": "r-1",
        "ok": False,
        "error": {"code": "bad_request", "message": "nope"},
    }
    assert error_response("r-1", ERROR_TOO_LARGE, "too big", {"limit_bytes": 10}) == {
        "v": 1,
        "id": "r-1",
        "ok": False,
        "error": {
            "code": "too_large",
            "message": "too big",
            "details": {"limit_bytes": 10},
        },
    }
    assert "details" not in error_response("r-1", ERROR_BAD_REQUEST, "nope", {})["error"]


def test_event_frame_shape() -> None:
    assert event_frame("message", {"text": "hi"}) == {
        "v": 1,
        "type": "message",
        "event": {"text": "hi"},
    }


def test_error_and_close_constants_are_stable() -> None:
    assert {
        ERROR_PROTOCOL_MISMATCH,
        ERROR_UNAUTHORIZED,
        ERROR_NOT_PAIRED,
        ERROR_BAD_REQUEST,
        ERROR_UNSUPPORTED,
        ERROR_BUSY,
        ERROR_NO_SESSION,
        ERROR_NO_TURN,
        ERROR_NO_APPROVAL,
        ERROR_NO_ATTACHMENT,
        ERROR_MEDIA_GONE,
        ERROR_TOO_LARGE,
        ERROR_RATE_LIMITED,
        ERROR_INTERNAL,
    } == {
        "protocol_mismatch",
        "unauthorized",
        "not_paired",
        "bad_request",
        "unsupported",
        "busy",
        "no_session",
        "no_turn",
        "no_approval",
        "no_attachment",
        "media_gone",
        "too_large",
        "rate_limited",
        "internal",
    }
    assert (CLOSE_PROTOCOL_ERROR, CLOSE_UNAUTHORIZED, CLOSE_HELLO_TIMEOUT) == (
        4400,
        4401,
        4408,
    )


def test_epoch_ms() -> None:
    assert epoch_ms(1760000000) == 1760000000000
    assert epoch_ms(1760000000000) == 1760000000000
    assert epoch_ms(1.5) == 1500
    assert epoch_ms(True, 7) == 7
    assert epoch_ms(float("inf"), 7) == 7
    assert epoch_ms(datetime(2026, 1, 1, tzinfo=timezone.utc)) == 1767225600000
    assert epoch_ms("2026-01-01T00:00:00+00:00") == 1767225600000
    assert epoch_ms("not a date", 5) == 5
    assert epoch_ms(None, 5) == 5


def test_optional_text_and_truncate_text() -> None:
    assert optional_text("  hello  ") == "hello"
    assert optional_text("   ") is None
    assert optional_text(1) is None
    assert truncate_text("abc", 4) == "abc"
    assert truncate_text("abcd", 4) == "abcd"
    assert truncate_text("abcde", 4) == "abc…"


def test_preview_text() -> None:
    assert preview_text(None) is None
    assert preview_text("  hello  ") == "hello"
    assert preview_text("   ") is None
    assert preview_text({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'


def test_tool_summary() -> None:
    assert tool_summary({"error": "  boom  "}) == "boom"
    assert tool_summary({"detail": "  detail  "}) == "detail"
    assert tool_summary({"files": [1, 2, 3]}) == "3 file(s)"
    assert tool_summary({}) is None


def test_diff_preview() -> None:
    assert diff_preview({"diff": {"text": "abc"}}) == "abc"
    assert diff_preview({"diff": {"lines": ["a", "b"]}}) == "a\nb"
    assert diff_preview({"diff": {"text": "   "}}) is None
    assert diff_preview({"diff": {"lines": ["   "]}}) is None
    assert diff_preview({"diff": "not a dict"}) is None
    assert diff_preview({}) is None


def test_clamp_int() -> None:
    assert clamp_int(3.9, 5, 1, 10) == 3
    assert clamp_int(0, 5, 1, 10) == 1
    assert clamp_int(11, 5, 1, 10) == 10
    assert clamp_int(True, 5, 1, 10) == 5
    assert clamp_int("3", 5, 1, 10) == 5


def test_registry() -> None:
    registry: Registry[Callable[..., str]] = Registry("request")
    assert len(registry) == 0
    registry.register("ping", lambda ts: f"pong:{ts}")
    assert "ping" in registry
    assert registry.get("ping") is not None
    assert registry.dispatch("ping", 7) == "pong:7"
    assert registry.types() == ("ping",)
    assert len(registry) == 1

    with pytest.raises(ValueError):
        registry.register("ping", lambda: "")
    with pytest.raises(ValueError):
        registry.register("", lambda: "")
    with pytest.raises(KeyError):
        registry.require("missing")
    assert registry.get("missing") is None


def test_public_exports_resolve() -> None:
    assert protocol.PROTOCOL_VERSION == PROTOCOL_VERSION == 1
    assert len(protocol.__all__) == len(set(protocol.__all__))
    for name in protocol.__all__:
        assert hasattr(protocol, name), name
