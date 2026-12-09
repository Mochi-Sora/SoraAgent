"""Transport-agnostic server for Sora Protocol v2."""

from __future__ import annotations

import inspect
import logging
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ... import __version__ as SORA_AGENT_VERSION
from ..registry import Registry
from .auth import (
    ALL_SCOPES,
    DEFAULT_PAIRING_SCOPES,
    SCOPE_ADMIN,
    SCOPE_CHAT,
    SCOPE_MEMORY_READ,
    SCOPE_OBSERVE,
    SCOPE_OFFICE,
    SCOPE_PLUGINS,
    SCOPE_SESSIONS_READ,
    SCOPE_UPDATE,
    DeviceToken,
    TokenStore,
    allows,
    now_ms,
)
from .capabilities import CORE_CAPABILITIES, negotiate
from .envelope import (
    PROTOCOL_VERSION,
    error_response,
    error_response_from,
    event_frame,
    parse_request,
    peek_request_id,
    success_response,
)
from .errors import (
    CLOSE_PROTOCOL_ERROR,
    CLOSE_UNAUTHORIZED,
    ERROR_BAD_REQUEST,
    ERROR_INTERNAL,
    ERROR_NOT_PAIRED,
    ERROR_PROTOCOL_MISMATCH,
    ERROR_UNAUTHORIZED,
    ERROR_UNSUPPORTED,
    ProtocolError,
)

log = logging.getLogger("sora_agent.protocol.v2")

Handler = Callable[["Session", Mapping[str, Any]], Any]


@dataclass(frozen=True)
class Limits:
    """Advertised protocol limits."""

    max_frame_bytes: int = 1024 * 1024
    max_upload_bytes: int = 25 * 1024 * 1024
    max_fetch_bytes: int | None = None
    max_inflight: int = 8
    replay_window: int = 256
    hello_timeout_ms: int = 10_000

    def to_dict(self) -> dict[str, int]:
        data = {
            "max_frame_bytes": self.max_frame_bytes,
            "max_upload_bytes": self.max_upload_bytes,
            "max_inflight": self.max_inflight,
            "replay_window": self.replay_window,
            "hello_timeout_ms": self.hello_timeout_ms,
        }
        if self.max_fetch_bytes is not None:
            data["max_fetch_bytes"] = self.max_fetch_bytes
        return data


@dataclass(frozen=True)
class ServerInfo:
    """Identity reported by ``core.hello``."""

    name: str = "SoraAgent"
    version: str = SORA_AGENT_VERSION
    adapter: str | None = None
    adapter_version: str | None = None

    def to_dict(self) -> dict[str, str]:
        data = {"name": self.name, "version": self.version}
        if self.adapter is not None:
            data["adapter"] = self.adapter
        if self.adapter_version is not None:
            data["adapter_version"] = self.adapter_version
        return data


class ReplayBuffer:
    """Bounded event replay buffer."""

    def __init__(self, maxlen: int = 256) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=max(1, maxlen))

    def append(self, frame: Mapping[str, Any]) -> None:
        self._events.append(dict(frame))

    def since(self, last_seq: int) -> tuple[list[dict[str, Any]], bool]:
        events = [
            event
            for event in self._events
            if int(event.get("seq", 0)) > last_seq
        ]
        truncated = bool(
            self._events
            and events
            and int(self._events[0].get("seq", 0)) > last_seq + 1
        )
        return events, truncated

    @property
    def last_seq(self) -> int:
        if not self._events:
            return 0
        return int(self._events[-1].get("seq", 0))


@dataclass(eq=False)
class Session:
    """Per-connection protocol state."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    remote: str = "local"
    loopback: bool = False
    replay_window: int = 256
    hello_received: bool = False
    authenticated: bool = False
    token: DeviceToken | None = None
    scopes: frozenset[str] = frozenset()
    client: dict[str, Any] = field(default_factory=dict)
    pending_code: str | None = None
    close_code: int | None = None
    outbox: list[dict[str, Any]] = field(default_factory=list)
    replay: ReplayBuffer = field(init=False)
    _seq: int = 0

    def __post_init__(self) -> None:
        self.replay = ReplayBuffer(self.replay_window)

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def send(self, frame: Mapping[str, Any]) -> None:
        self.outbox.append(dict(frame))

    def send_event(self, event_type: str, event: Mapping[str, Any]) -> dict[str, Any]:
        frame = event_frame(event_type, event, self.next_seq())
        self.outbox.append(frame)
        self.replay.append(frame)
        return frame

    def drain(self) -> list[dict[str, Any]]:
        frames = self.outbox
        self.outbox = []
        return frames


class ProtocolServer:
    """Dispatch v2 frames for a product adapter.

    The server owns lifecycle, capabilities, scopes, pairing, replay, and
    error mapping. Product adapters register request handlers backed by their
    runtime.
    """

    def __init__(
        self,
        *,
        info: ServerInfo | None = None,
        limits: Limits | None = None,
        token_store: TokenStore | None = None,
        trust_loopback: bool = True,
        capabilities: Iterable[str] | None = None,
        update_handler: Callable[[], Any] | None = None,
        now: Callable[[], int] = now_ms,
    ) -> None:
        self.info = info or ServerInfo()
        self.limits = limits or Limits()
        self.tokens = token_store or TokenStore(now=now)
        self.trust_loopback = trust_loopback
        self.update_handler = update_handler
        self._now = now
        self._requests: Registry[Handler] = Registry("request")
        self._scopes: dict[str, frozenset[str]] = {}
        self._cancellers: dict[str, Callable[[], bool]] = {}
        self._sessions: set[Session] = set()
        self._capabilities: set[str] = set(
            CORE_CAPABILITIES if capabilities is None else capabilities
        )
        if update_handler is None:
            self._capabilities.discard("core.update")
        self._register_core()

    # -- registration ---------------------------------------------------------

    def register(
        self,
        request_type: str,
        handler: Handler,
        *,
        scopes: Iterable[str] | None = None,
        capability: str | None = None,
    ) -> None:
        """Register a product request handler."""
        self._requests.register(request_type, handler)
        if scopes is None:
            scopes = self._default_scopes(request_type)
        self._scopes[request_type] = frozenset(scopes)
        self._capabilities.add(capability or request_type)

    def register_canceller(self, request_id: str, canceller: Callable[[], bool]) -> None:
        """Register a callback that cancels an in-flight request or turn."""
        self._cancellers[request_id] = canceller

    def cancel(self, request_id: str) -> bool:
        """Cancel a registered request or turn."""
        canceller = self._cancellers.pop(request_id, None)
        if canceller is None:
            return False
        try:
            return bool(canceller())
        except Exception:
            log.exception("canceller %s failed", request_id)
            return False

    @property
    def capabilities(self) -> tuple[str, ...]:
        return tuple(sorted(self._capabilities))

    @property
    def namespaces(self) -> tuple[str, ...]:
        return tuple(sorted({name.split(".", 1)[0] for name in self._requests.types()}))

    def _register_core(self) -> None:
        self.register("core.hello", self._hello, scopes=())
        self.register("core.ping", self._ping, scopes=())
        self.register("core.cancel", self._cancel, scopes=())
        self.register("core.resume", self._resume, scopes=())
        if self.update_handler is not None:
            self.register("core.update", self._update, scopes={SCOPE_UPDATE})

    @staticmethod
    def _default_scopes(request_type: str) -> frozenset[str]:
        namespace = request_type.split(".", 1)[0]
        return frozenset(
            {
                "chat": {SCOPE_CHAT},
                "sessions": {SCOPE_SESSIONS_READ},
                "memory": {SCOPE_MEMORY_READ},
                "events": {SCOPE_OBSERVE},
                "plugins": {SCOPE_PLUGINS},
                "office": {SCOPE_OFFICE},
                "diagnostics": {SCOPE_ADMIN},
            }.get(namespace, set())
        )

    # -- sessions -------------------------------------------------------------

    def new_session(
        self,
        *,
        remote: str = "local",
        loopback: bool = False,
        session_id: str | None = None,
    ) -> Session:
        session = Session(
            id=session_id or uuid.uuid4().hex,
            remote=remote,
            loopback=loopback,
            replay_window=self.limits.replay_window,
        )
        self._sessions.add(session)
        return session

    def close_session(self, session: Session) -> None:
        self._sessions.discard(session)

    # -- pairing --------------------------------------------------------------

    def approve_pairing(self, code: str) -> DeviceToken:
        """Approve a pairing code and notify waiting sessions."""
        record = self.tokens.approve(code)
        for session in list(self._sessions):
            if session.pending_code != code:
                continue
            session.pending_code = None
            session.authenticated = True
            session.token = record
            session.scopes = record.scopes
            session.send_event("core.pairing.approved", {"device_token": record.token})
        return record

    def deny_pairing(self, code: str) -> bool:
        """Deny a pairing code and notify waiting sessions."""
        denied = self.tokens.deny(code)
        for session in list(self._sessions):
            if session.pending_code != code:
                continue
            session.pending_code = None
            session.send_event("core.pairing.denied", {"reason": "denied or expired"})
        return denied

    def revoke_token(self, token: str) -> bool:
        """Revoke a token and close authenticated sessions that use it."""
        revoked = self.tokens.revoke(token)
        if not revoked:
            return False
        for session in list(self._sessions):
            if session.token is None or session.token.token != token:
                continue
            session.authenticated = False
            session.token = None
            session.scopes = frozenset()
            session.send_event(
                "core.error",
                {
                    "code": ERROR_UNAUTHORIZED,
                    "message": "this device token was revoked",
                },
            )
            session.close_code = CLOSE_UNAUTHORIZED
        return True

    # -- dispatch -------------------------------------------------------------

    async def process(self, session: Session, text: str) -> list[dict[str, Any]]:
        """Process one request frame and return frames to send."""
        try:
            frame = parse_request(text)
        except ProtocolError as exc:
            request_id = peek_request_id(text)
            if exc.code == ERROR_PROTOCOL_MISMATCH:
                session.close_code = CLOSE_PROTOCOL_ERROR
            session.send(error_response_from(request_id, exc))
            return session.drain()

        if frame.type == "core.ping":
            session.send(success_response(frame.id, self._ping(session, frame.params)))
            return session.drain()

        if frame.type == "core.hello":
            try:
                result = self._hello(session, frame.params)
            except ProtocolError as exc:
                if exc.code == ERROR_PROTOCOL_MISMATCH:
                    session.close_code = CLOSE_PROTOCOL_ERROR
                session.send(error_response_from(frame.id, exc))
                return session.drain()
            session.send(success_response(frame.id, result))
            return session.drain()

        if not session.hello_received or not session.authenticated:
            session.send(
                error_response(frame.id, ERROR_NOT_PAIRED, "pair this device first")
            )
            return session.drain()

        required = self._scopes.get(frame.type, frozenset())
        if not allows(session.token, required):
            session.send(
                error_response(
                    frame.id,
                    ERROR_UNAUTHORIZED,
                    "token lacks the required scope",
                    {"required": sorted(required)},
                )
            )
            return session.drain()

        handler = self._requests.get(frame.type)
        if handler is None:
            session.send(
                error_response(
                    frame.id,
                    ERROR_UNSUPPORTED,
                    f"unknown request type: {frame.type}",
                )
            )
            return session.drain()

        try:
            result = handler(session, frame.params)
            if inspect.isawaitable(result):
                result = await result
        except ProtocolError as exc:
            session.send(error_response_from(frame.id, exc))
            return session.drain()
        except Exception as exc:
            log.exception("request %s failed", frame.type)
            session.send(
                error_response(
                    frame.id,
                    ERROR_INTERNAL,
                    f"{type(exc).__name__}: {exc}",
                )
            )
            return session.drain()

        if result is None:
            result = {}
        if not isinstance(result, Mapping):
            session.send(
                error_response(
                    frame.id,
                    ERROR_INTERNAL,
                    "handler returned a non-object result",
                )
            )
            return session.drain()

        session.send(success_response(frame.id, result))
        return session.drain()

    # -- core handlers --------------------------------------------------------

    def _hello(self, session: Session, params: Mapping[str, Any]) -> dict[str, Any]:
        protocol = params.get("protocol", {})
        if not isinstance(protocol, Mapping):
            raise ProtocolError(ERROR_BAD_REQUEST, "protocol must be an object")
        min_version = protocol.get("min", PROTOCOL_VERSION)
        max_version = protocol.get("max", PROTOCOL_VERSION)
        for name, value in (("min", min_version), ("max", max_version)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ProtocolError(
                    ERROR_BAD_REQUEST, f"protocol.{name} must be an integer"
                )
        if not (min_version <= PROTOCOL_VERSION <= max_version):
            raise ProtocolError(
                ERROR_PROTOCOL_MISMATCH,
                f"this endpoint speaks protocol v{PROTOCOL_VERSION}",
            )

        client = params.get("client", {})
        if not isinstance(client, Mapping):
            raise ProtocolError(ERROR_BAD_REQUEST, "client must be an object")
        session.client = dict(client)

        offered = params.get("capabilities", params.get("features", []))
        if not isinstance(offered, list):
            raise ProtocolError(ERROR_BAD_REQUEST, "capabilities must be an array")

        auth = params.get("auth", {})
        if not isinstance(auth, Mapping):
            raise ProtocolError(ERROR_BAD_REQUEST, "auth must be an object")
        raw_token = auth.get("token")
        if raw_token is not None and not isinstance(raw_token, str):
            raise ProtocolError(ERROR_BAD_REQUEST, "auth.token must be a string or null")

        record: DeviceToken | None = None
        reason: str | None = None
        pairing: dict[str, Any] | None = None

        if raw_token:
            record = self.tokens.authenticate(raw_token.strip())
            if record is None:
                reason = "unknown"

        if record is None and session.loopback and self.trust_loopback:
            if session.token is not None and self.tokens.authenticate(
                session.token.token
            ):
                record = session.token
            else:
                record = self.tokens.issue(f"loopback:{session.remote}", ALL_SCOPES)

        if record is None:
            challenge = self.tokens.request_pairing(
                str(session.client.get("name") or "unknown"),
                DEFAULT_PAIRING_SCOPES,
            )
            session.pending_code = challenge.code
            session.authenticated = False
            session.token = None
            session.scopes = frozenset()
            pairing = {"code": challenge.code, "expires_at": challenge.expires_at}
            reason = reason or "missing"
        else:
            session.pending_code = None
            session.authenticated = True
            session.token = record
            session.scopes = record.scopes
            reason = None

        session.hello_received = True

        auth_info: dict[str, Any] = {
            "paired": session.authenticated,
            "scopes": sorted(session.scopes),
        }
        if record is not None and record.expires_at is not None:
            auth_info["expires_at"] = record.expires_at
        if pairing is not None:
            auth_info["pairing"] = pairing
        if reason is not None:
            auth_info["reason"] = reason

        return {
            "server": self.info.to_dict(),
            "protocol": PROTOCOL_VERSION,
            "namespaces": list(self.namespaces),
            "capabilities": list(negotiate(offered, self.capabilities)),
            "limits": self.limits.to_dict(),
            "auth": auth_info,
            "resume": {
                "supported": True,
                "replay_window": self.limits.replay_window,
            },
        }

    def _ping(self, _session: Session, params: Mapping[str, Any]) -> dict[str, int]:
        ts = params.get("ts")
        if isinstance(ts, bool) or not isinstance(ts, int):
            ts = self._now()
        return {"ts": ts, "server_time": self._now()}

    def _cancel(self, _session: Session, params: Mapping[str, Any]) -> dict[str, bool]:
        request_id = params.get("request_id") or params.get("turn_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise ProtocolError(
                ERROR_BAD_REQUEST, "request_id or turn_id is required"
            )
        return {"cancelled": self.cancel(request_id.strip())}

    def _resume(self, session: Session, params: Mapping[str, Any]) -> dict[str, Any]:
        session_id = params.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ProtocolError(ERROR_BAD_REQUEST, "session_id is required")
        last_seq = params.get("last_seq", 0)
        if isinstance(last_seq, bool) or not isinstance(last_seq, int) or last_seq < 0:
            raise ProtocolError(ERROR_BAD_REQUEST, "last_seq must be a non-negative integer")
        events, truncated = session.replay.since(last_seq)
        for event in events:
            session.send(event)
        return {
            "replayed": len(events),
            "last_seq": session.replay.last_seq,
            "truncated": truncated,
        }

    async def _update(
        self, _session: Session, _params: Mapping[str, Any]
    ) -> dict[str, Any]:
        if self.update_handler is None:
            raise ProtocolError(ERROR_UNSUPPORTED, "core.update is not configured")
        result = self.update_handler()
        if inspect.isawaitable(result):
            result = await result
        if result is None:
            return {"started": True, "restart": True}
        if not isinstance(result, Mapping):
            raise ProtocolError(ERROR_INTERNAL, "update handler returned a non-object")
        return dict(result)


__all__ = [
    "Handler",
    "Limits",
    "ProtocolServer",
    "ReplayBuffer",
    "ServerInfo",
    "Session",
]
