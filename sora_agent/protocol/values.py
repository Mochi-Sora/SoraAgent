"""Small dependency-free value helpers shared by protocol adapters."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime
from typing import Any, cast

PREVIEW_MAX_CHARS = 4096
ARGS_PREVIEW_MAX_CHARS = 512


def epoch_ms(value: object, fallback: int = 0) -> int:
    """Best-effort conversion of a timestamp to epoch milliseconds."""
    if isinstance(value, bool):
        return fallback
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return fallback
        return int(number * 1000) if abs(number) < 1e12 else int(number)
    if isinstance(value, datetime):
        return int(value.timestamp() * 1000)
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError:
            return fallback
        return int(parsed.timestamp() * 1000)
    return fallback


def optional_text(value: object) -> str | None:
    """Return a stripped string, or ``None`` for blank/non-string values."""
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return None


def truncate_text(text: str, limit: int) -> str:
    """Truncate to ``limit`` characters with a trailing ellipsis."""
    return text if len(text) <= limit else text[: limit - 1] + "…"


def preview_text(value: object, limit: int = ARGS_PREVIEW_MAX_CHARS) -> str | None:
    """A compact preview of arbitrary JSON-able data."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if not text:
        return None
    return truncate_text(text, limit)


def tool_summary(payload: Mapping[str, Any]) -> str | None:
    """A one-line summary for a tool progress-event payload."""
    error = optional_text(payload.get("error"))
    if error:
        return truncate_text(error, 240)
    detail = optional_text(payload.get("detail"))
    if detail:
        return truncate_text(detail, 240)
    files = payload.get("files")
    if isinstance(files, list) and files:
        return f"{len(cast(list[object], files))} file(s)"
    return None


def diff_preview(edit: Mapping[str, Any]) -> str | None:
    """Extract a truncated unified diff from a file-edit event payload."""
    diff = edit.get("diff")
    if not isinstance(diff, dict):
        return None
    diff_map = cast(dict[str, Any], diff)
    text = diff_map.get("text")
    if isinstance(text, str) and text.strip():
        return truncate_text(text, PREVIEW_MAX_CHARS)
    lines = diff_map.get("lines")
    if isinstance(lines, list) and lines:
        joined = "\n".join(str(line) for line in cast(list[object], lines))
        if joined.strip():
            return truncate_text(joined, PREVIEW_MAX_CHARS)
    return None


def clamp_int(value: object, default: int, low: int, high: int) -> int:
    """Clamp a numeric value to ``[low, high]``, or return ``default``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return max(low, min(high, int(value)))


__all__ = [
    "ARGS_PREVIEW_MAX_CHARS",
    "PREVIEW_MAX_CHARS",
    "clamp_int",
    "diff_preview",
    "epoch_ms",
    "optional_text",
    "preview_text",
    "tool_summary",
    "truncate_text",
]
