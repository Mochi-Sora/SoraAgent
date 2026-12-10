from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

import pytest

from sora_agent import protocol
from sora_agent.protocol import (
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_V2,
    SUPPORTED_VERSIONS,
    Registry,
    clamp_int,
    diff_preview,
    epoch_ms,
    optional_text,
    preview_text,
    tool_summary,
    truncate_text,
)


def test_version_constants() -> None:
    assert PROTOCOL_VERSION == PROTOCOL_VERSION_V2 == 2
    assert SUPPORTED_VERSIONS == (2,)
    assert protocol.LATEST_PROTOCOL_VERSION == 2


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
    assert registry.unregister("ping") is not None
    assert len(registry) == 0

    with pytest.raises(ValueError):
        registry.register("", lambda: "")
    with pytest.raises(KeyError):
        registry.require("missing")
    assert registry.get("missing") is None


def test_public_exports_resolve() -> None:
    assert len(protocol.__all__) == len(set(protocol.__all__))
    for name in protocol.__all__:
        assert hasattr(protocol, name), name
