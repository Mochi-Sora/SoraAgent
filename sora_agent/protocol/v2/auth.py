"""Scoped device tokens and pairing for Sora Protocol v2.

The store is in-memory by default. Product adapters may supply a persistent
implementation with the same methods.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .errors import ERROR_UNAUTHORIZED, ProtocolError

SCOPE_CHAT = "chat"
SCOPE_CHAT_READ = "chat:read"
#: Deprecated alias kept for older clients and the 0.3.1 SoraDesk bridge.
SCOPE_SESSIONS_READ = "sessions:read"
SCOPE_MEMORY_READ = "memory:read"
SCOPE_OBSERVE = "observe"
SCOPE_OFFICE = "office"
SCOPE_PLUGINS = "plugins"
SCOPE_UPDATE = "update"
SCOPE_ADMIN = "admin"

LEGACY_SCOPE_ALIASES = {SCOPE_SESSIONS_READ: SCOPE_CHAT_READ}


def normalize_scopes(scopes: Iterable[str]) -> frozenset[str]:
    """Map deprecated scope names to their current equivalents."""
    result: set[str] = set()
    for scope in scopes:
        if not isinstance(scope, str) or not scope.strip():
            continue
        cleaned = scope.strip()
        result.add(LEGACY_SCOPE_ALIASES.get(cleaned, cleaned))
    return frozenset(result)


ALL_SCOPES = frozenset(
    {
        SCOPE_CHAT,
        SCOPE_CHAT_READ,
        SCOPE_MEMORY_READ,
        SCOPE_OBSERVE,
        SCOPE_OFFICE,
        SCOPE_PLUGINS,
        SCOPE_UPDATE,
        SCOPE_ADMIN,
    }
)
DEFAULT_PAIRING_SCOPES = frozenset({SCOPE_CHAT, SCOPE_CHAT_READ, SCOPE_MEMORY_READ})

PAIRING_TTL_MS = 5 * 60 * 1000


def now_ms() -> int:
    """Current Unix epoch milliseconds."""
    return int(time.time() * 1000)


@dataclass(frozen=True)
class DeviceToken:
    """A scoped device token."""

    token: str
    device: str
    scopes: frozenset[str]
    expires_at: int | None = None
    revoked: bool = False


@dataclass(frozen=True)
class PairingChallenge:
    """A pending pairing request."""

    code: str
    expires_at: int
    token: str
    device: str
    scopes: frozenset[str]


def allows(record: DeviceToken | None, required: frozenset[str] | set[str]) -> bool:
    """True when the token grants every required scope."""
    if not required:
        return True
    if record is None or record.revoked:
        return False
    scopes = normalize_scopes(record.scopes)
    if SCOPE_ADMIN in scopes:
        return True
    return normalize_scopes(required) <= scopes


class TokenStore:
    """In-memory pairing ledger and token store."""

    def __init__(
        self,
        now: Callable[[], int] = now_ms,
        *,
        max_pending: int = 64,
    ) -> None:
        self._now = now
        self._max_pending = max(1, int(max_pending))
        self._tokens: dict[str, DeviceToken] = {}
        self._pending: dict[str, PairingChallenge] = {}

    def issue(
        self,
        device: str,
        scopes: frozenset[str] | set[str],
        *,
        token: str | None = None,
        ttl_ms: int | None = None,
    ) -> DeviceToken:
        value = token or f"dev-{secrets.token_urlsafe(24)}"
        expires_at = self._now() + ttl_ms if ttl_ms is not None else None
        record = DeviceToken(
            token=value,
            device=device,
            scopes=normalize_scopes(scopes),
            expires_at=expires_at,
        )
        self._tokens[value] = record
        return record

    def register(self, record: DeviceToken) -> None:
        scopes = normalize_scopes(record.scopes)
        if scopes != record.scopes:
            record = DeviceToken(
                token=record.token,
                device=record.device,
                scopes=scopes,
                expires_at=record.expires_at,
                revoked=record.revoked,
            )
        self._tokens[record.token] = record

    def authenticate(self, token: str) -> DeviceToken | None:
        record = self._tokens.get(token)
        if record is None or record.revoked:
            return None
        if record.expires_at is not None and record.expires_at <= self._now():
            return None
        scopes = normalize_scopes(record.scopes)
        if scopes != record.scopes:
            record = DeviceToken(
                token=record.token,
                device=record.device,
                scopes=scopes,
                expires_at=record.expires_at,
                revoked=record.revoked,
            )
            self._tokens[token] = record
        return record

    def revoke(self, token: str) -> bool:
        record = self._tokens.get(token)
        if record is None:
            return False
        self._tokens[token] = DeviceToken(
            token=record.token,
            device=record.device,
            scopes=record.scopes,
            expires_at=record.expires_at,
            revoked=True,
        )
        return True

    def prune_expired(self) -> int:
        """Remove expired pairing challenges and return how many were dropped."""
        now = self._now()
        expired = [
            code
            for code, challenge in self._pending.items()
            if challenge.expires_at <= now
        ]
        for code in expired:
            del self._pending[code]
        return len(expired)

    def pending_count(self) -> int:
        """Return the number of live pending pairing challenges."""
        self.prune_expired()
        return len(self._pending)

    def request_pairing(
        self,
        device: str,
        scopes: frozenset[str] | set[str] = DEFAULT_PAIRING_SCOPES,
        *,
        ttl_ms: int = PAIRING_TTL_MS,
    ) -> PairingChallenge:
        self.prune_expired()
        # Bound the pending table: evict the oldest challenge when full so an
        # unauthenticated client cannot grow memory with repeated hellos.
        while len(self._pending) >= self._max_pending:
            oldest = next(iter(self._pending), None)
            if oldest is None:
                break
            del self._pending[oldest]
        code = self._new_code()
        challenge = PairingChallenge(
            code=code,
            expires_at=self._now() + ttl_ms,
            token=f"dev-{secrets.token_urlsafe(24)}",
            device=device,
            scopes=normalize_scopes(scopes),
        )
        self._pending[code] = challenge
        return challenge

    def pending(self, code: str) -> PairingChallenge | None:
        challenge = self._pending.get(code)
        if challenge is None:
            return None
        if challenge.expires_at <= self._now():
            self._pending.pop(code, None)
            return None
        return challenge

    def approve(self, code: str) -> DeviceToken:
        self.prune_expired()
        challenge = self.pending(code)
        if challenge is None:
            raise ProtocolError(ERROR_UNAUTHORIZED, "pairing code is unknown or expired")
        self._pending.pop(code, None)
        return self.issue(
            challenge.device,
            challenge.scopes,
            token=challenge.token,
        )

    def deny(self, code: str) -> bool:
        return self._pending.pop(code, None) is not None

    def _new_code(self) -> str:
        while True:
            code = f"{secrets.randbelow(1_000_000):06d}"
            if code not in self._pending:
                return code


__all__ = [
    "ALL_SCOPES",
    "DEFAULT_PAIRING_SCOPES",
    "LEGACY_SCOPE_ALIASES",
    "PAIRING_TTL_MS",
    "SCOPE_ADMIN",
    "SCOPE_CHAT",
    "SCOPE_CHAT_READ",
    "SCOPE_MEMORY_READ",
    "SCOPE_OBSERVE",
    "SCOPE_OFFICE",
    "SCOPE_PLUGINS",
    "SCOPE_SESSIONS_READ",
    "SCOPE_UPDATE",
    "DeviceToken",
    "PairingChallenge",
    "TokenStore",
    "allows",
    "normalize_scopes",
    "now_ms",
]
