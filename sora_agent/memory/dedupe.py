"""Write-time dedupe and conflict detection for consolidated memory."""

from __future__ import annotations

import re

DURABLE_KINDS = frozenset({"preference", "decision", "fact"})
CONTAINMENT_THRESHOLD = 0.85
MIN_CONTAINMENT_TOKENS = 3

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_WEEKDAY_RE = re.compile(r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b")


def is_durable_kind(kind: str) -> bool:
    return str(kind or "").strip().lower() in DURABLE_KINDS


def token_set(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(str(text or "").lower()))


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / float(len(left | right))


def containment(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / float(min(len(left), len(right)))


def markers(text: str) -> set[str]:
    """Numbers and named weekdays: the parts a stale fact can get wrong."""

    lowered = str(text or "").lower()
    found = set(_NUMBER_RE.findall(lowered))
    found.update(_WEEKDAY_RE.findall(lowered))
    return found


def classify_match(
    existing: str, candidate: str, threshold: float = 0.65
) -> str | None:
    """Classify a near match as ``"duplicate"``, ``"conflict"``, or ``None``."""

    left = token_set(existing)
    right = token_set(candidate)
    if not left or not right:
        return None
    near = jaccard(left, right) >= threshold or (
        min(len(left), len(right)) >= MIN_CONTAINMENT_TOKENS
        and containment(left, right) >= CONTAINMENT_THRESHOLD
    )
    if not near:
        return None
    old_markers = markers(existing)
    new_markers = markers(candidate)
    if old_markers and new_markers and old_markers != new_markers:
        return "conflict"
    return "duplicate"


def more_informative(existing: str, candidate: str) -> str:
    """Keep the richer wording; ties stay with the existing memory."""

    old_tokens = token_set(existing)
    new_tokens = token_set(candidate)
    if len(new_tokens) != len(old_tokens):
        return candidate if len(new_tokens) > len(old_tokens) else existing
    return candidate if len(candidate.strip()) > len(existing.strip()) else existing
