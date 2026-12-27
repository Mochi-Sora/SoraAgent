"""Identity configuration, validation helpers, and shared constants."""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

USER_LIMIT = 1000


SOUL_LIMIT = 1500


DEFAULT_RETENTION = 3


DEFAULT_MAX_REPAIRS = 2


PROFILE_MARKER = "[profile]"


PROFILE_WITHHELD = "[profile details withheld]"


SECRET_MARKER = "[secret]"


IDENTITY_HEADING = "## PERSISTENT USER PROFILE"


STATE_HEADING = "## SESSION STATE PROTOCOL"


_KIND_LIMITS = {"user": USER_LIMIT, "soul": SOUL_LIMIT}


_KIND_LABELS = {"user": "USER", "soul": "SOUL"}


_BACKUP_PREFIX = {"user": "USER_BACKUP", "soul": "SOUL_BACKUP"}


_PLACEHOLDERS = {
    "todo",
    "tbd",
    "fixme",
    "n/a",
    "na",
    "null",
    "none",
    "unknown",
    "not recorded yet",
    "...",
    "…",
}


_SECRET_KEY_PARTS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api key",
    "api_key",
    "apikey",
    "credential",
    "private key",
    "private_key",
    "seed phrase",
    "recovery code",
)


_SECRET_VALUE_PATTERNS = (
    re.compile(r"^sk-[A-Za-z0-9_-]{16,}$"),
    re.compile(r"^gh[pousr]_[A-Za-z0-9]{20,}$"),
    re.compile(r"^AKIA[0-9A-Z]{16}$"),
    re.compile(r"^-----BEGIN [A-Z ]+PRIVATE KEY-----"),
)


_SENTINEL_RE = re.compile(
    r"</?(?:user_edit|soul_edit)\b|<<<USER|USER>>>|<<<SOUL|SOUL>>>",
    re.IGNORECASE,
)


_USER_EDIT_RE = re.compile(
    r"<user_edit\s*>\s*(.*?)\s*</user_edit\s*>",
    re.DOTALL | re.IGNORECASE,
)


_SOUL_EDIT_RE = re.compile(
    r"<soul_edit\s*>\s*(.*?)\s*</soul_edit\s*>",
    re.DOTALL | re.IGNORECASE,
)


_USER_EDIT_OPEN_RE = re.compile(r"<user_edit\s*>", re.IGNORECASE)


_USER_EDIT_CLOSE_RE = re.compile(r"</user_edit\s*>", re.IGNORECASE)


_SOUL_EDIT_OPEN_RE = re.compile(r"<soul_edit\s*>", re.IGNORECASE)


_SOUL_EDIT_CLOSE_RE = re.compile(r"</soul_edit\s*>", re.IGNORECASE)


_ANY_EDIT_RE = re.compile(
    r"<user_edit\s*>.*?</user_edit\s*>|<soul_edit\s*>.*?</soul_edit\s*>",
    re.DOTALL | re.IGNORECASE,
)


_ANY_EDIT_OPEN_RE = re.compile(r"</?(?:user_edit|soul_edit)\b", re.IGNORECASE)


_PHONE_RE = re.compile(
    r"(?<![\d-])"
    r"(?!(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2})(?!\d))"
    r"(?:\+?\d[\d ()-]{7,}\d)"
    r"(?![\d-])"
)


_PROFILE_PATTERNS = (
    re.compile(r"(?i)\bmy name is\s+[^.!?\n]{1,80}"),
    re.compile(r"(?i)\bcall me\s+[^.!?\n]{1,40}"),
    re.compile(r"(?i)\bi(?:'m| am)\s+\d{1,3}\s*(?:years?\s*old|yo)\b"),
    re.compile(r"(?i)\bi live in\s+[^.!?\n]{1,80}"),
    re.compile(r"(?i)\bi work (?:as|at)\s+[^.!?\n]{1,80}"),
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    _PHONE_RE,
)


_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?"
                   r"-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        SECRET_MARKER,
    ),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), SECRET_MARKER),
    (re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}\b"), SECRET_MARKER),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,})\b"), SECRET_MARKER),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), SECRET_MARKER),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), SECRET_MARKER),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), SECRET_MARKER),
    (
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"),
        SECRET_MARKER,
    ),
    (
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}"
        ),
        SECRET_MARKER,
    ),
    (
        re.compile(
            r"(?i)\b(?:my\s+)?(?:password|passwd|pwd|passcode|pin|secret|"
            r"api[ _-]?key|access[ _-]?key|client[ _-]?secret)\s+"
            r"(?:is|was)\s+[^\s,;.!?]{3,}"
        ),
        SECRET_MARKER,
    ),
    (
        re.compile(
            r"(?i)\b(password|passwd|pwd|secret|token|api[ _-]?key|"
            r"access[ _-]?key|client[ _-]?secret)\s*[:=]\s*\"?[^\s\"']{4,}"
        ),
        r"\1: " + SECRET_MARKER,
    ),
)


log = logging.getLogger(__name__)


class IdentityError(RuntimeError):
    """Base error for identity storage failures."""


class IdentityBackupError(IdentityError):
    """A backup is missing, corrupt, or does not match its manifest."""


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _clamp_int(value: int, low: int, high: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return max(low, min(high, value))


def _now() -> datetime:
    return datetime.now(UTC)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


@dataclass(frozen=True)
class IdentityConfig:
    root: Path = field(
        default_factory=lambda: Path.home() / ".sora_agent" / "identity"
    )
    retention: int = DEFAULT_RETENTION
    max_repairs: int = DEFAULT_MAX_REPAIRS

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).expanduser())
        object.__setattr__(
            self,
            "retention",
            _clamp_int(self.retention, 1, 20, "retention"),
        )
        object.__setattr__(
            self,
            "max_repairs",
            _clamp_int(self.max_repairs, 0, 5, "max_repairs"),
        )


@dataclass(frozen=True)
class IdentityIssue:
    code: str
    message: str
    document: str = ""
    line: int = 0


@dataclass(frozen=True)
class IdentityValidation:
    ok: bool
    unchanged: bool
    chars: int
    issues: tuple[IdentityIssue, ...]
    warnings: tuple[str, ...] = ()
    text: str = ""
    bullets: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class IdentityLoad:
    content: str | None
    source: str  # "primary", "backup", "missing", or "corrupt"
    validation: IdentityValidation | None = None
    issues: tuple[IdentityIssue, ...] = ()


@dataclass(frozen=True)
class IdentityApply:
    status: str  # "accepted", "unchanged", or "rejected"
    validation: IdentityValidation
    path: Path | None


@dataclass(frozen=True)
class BackupInfo:
    path: Path
    created_at: str
    chars: int
    active: bool
    valid: bool
    sha256: str


@dataclass(frozen=True)
class ExtractedIdentityEdits:
    text: str
    user_edit: str | None
    soul_edit: str | None
    issues: tuple[IdentityIssue, ...]


def canonicalize(text: str) -> str:
    """Return the canonical on-disk representation of an identity document."""
    if not isinstance(text, str):
        raise TypeError("identity document must be text")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    lines: list[str] = []
    for raw in text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            continue
        lines.append(line)
    return ("\n".join(lines) + "\n") if lines else ""


def _is_placeholder(value: str) -> bool:
    return value.strip().casefold() in _PLACEHOLDERS


def _has_control_chars(text: str) -> bool:
    for char in text:
        if char == "\n":
            continue
        if char == "\ufffd" or unicodedata.category(char) in {"Cc", "Cf"}:
            return True
    return False


def _secret_key(key: str) -> bool:
    folded = key.casefold()
    return any(part in folded for part in _SECRET_KEY_PARTS)


def _secret_value(value: str) -> bool:
    if any(pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS):
        return True
    # Embedded credentials ("my api key is sk-...", "password is hunter2")
    # must not pass just because they are not the whole bullet value.
    return any(pattern.search(value) for pattern, _ in _SECRET_PATTERNS)


def _parse_bullets(
    text: str, document: str
) -> tuple[list[tuple[str, str]], list[IdentityIssue]]:
    issues: list[IdentityIssue] = []
    bullets: list[tuple[str, str]] = []
    seen: dict[str, int] = {}
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = unicodedata.normalize("NFC", normalized)

    for number, raw in enumerate(normalized.split("\n"), 1):
        line = raw.rstrip()
        if not line.strip():
            continue
        if not line.startswith("- "):
            issues.append(
                IdentityIssue(
                    "E_FORMAT",
                    "Each non-empty line must be a bullet of the form '- Key: Value'.",
                    document,
                    number,
                )
            )
            continue
        body = line[2:]
        if ": " not in body:
            issues.append(
                IdentityIssue(
                    "E_FORMAT",
                    "Bullet is missing the ': ' between key and value.",
                    document,
                    number,
                )
            )
            continue
        key, value = body.split(": ", 1)
        key = key.strip()
        value = value.strip()
        if not key or len(key) > 40:
            issues.append(
                IdentityIssue(
                    "E_KEY",
                    "Bullet key must be 1-40 characters.",
                    document,
                    number,
                )
            )
            continue
        if not key[0].isalpha() or any(
            not (char.isalnum() or char in " _-") for char in key
        ):
            issues.append(
                IdentityIssue(
                    "E_KEY",
                    "Bullet key must start with a letter and contain only letters, "
                    "digits, spaces, '_' or '-'.",
                    document,
                    number,
                )
            )
            continue
        if not value or len(value) > 200:
            issues.append(
                IdentityIssue(
                    "E_VALUE",
                    "Bullet value must be 1-200 characters.",
                    document,
                    number,
                )
            )
            continue
        if _is_placeholder(value):
            issues.append(
                IdentityIssue(
                    "E_PLACEHOLDER",
                    "Bullet value must not be a placeholder.",
                    document,
                    number,
                )
            )
            continue
        if _secret_key(key) or _secret_value(value):
            issues.append(
                IdentityIssue(
                    "E_SECRET",
                    "Do not store credentials, tokens, or other secrets in identity files.",
                    document,
                    number,
                )
            )
            continue
        folded = key.casefold()
        if folded in seen:
            issues.append(
                IdentityIssue(
                    "E_DUPLICATE",
                    f"Duplicate key: {key} (first used on line {seen[folded]}).",
                    document,
                    number,
                )
            )
            continue
        seen[folded] = number
        bullets.append((key, value))

    return bullets, issues
