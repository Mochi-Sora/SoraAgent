"""Transport-agnostic server for Sora Protocol v2."""

from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from ... import __version__ as SORA_AGENT_VERSION
from ..registry import Registry
from .auth import (
    ALL_SCOPES,
    DEFAULT_PAIRING_SCOPES,
    SCOPE_ADMIN,
    SCOPE_CHAT,
    SCOPE_CHAT_READ,
    SCOPE_MEMORY_READ,
    SCOPE_OBSERVE,
    SCOPE_OFFICE,
    SCOPE_PLUGINS,
    SCOPE_UPDATE,
    DeviceToken,
    TokenStore,
    normalize_scopes,
    now_ms,
)
from .capabilities import (
    CAP_EVENTS_REPLAY,
    CAP_EVENTS_SUBSCRIBE,
    CORE_CAPABILITIES,
    negotiate,
)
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
    CLOSE_HELLO_TIMEOUT,
    CLOSE_PROTOCOL_ERROR,
    CLOSE_TOO_LARGE,
    CLOSE_UNAUTHORIZED,
    ERROR_BAD_REQUEST,
    ERROR_INTERNAL,
    ERROR_NOT_PAIRED,
    ERROR_PROTOCOL_MISMATCH,
    ERROR_RATE_LIMITED,
    ERROR_UNAUTHORIZED,
    ERROR_UNSUPPORTED,
    ProtocolError,
)
from .events import EventHub
from .plugins import (
    PluginError,
    PluginManifest,
    PluginRegistry,
    PluginTransport,
    PluginTransportError,
    transport_for_manifest,
)

log = logging.getLogger("sora_agent.protocol.v2")

Handler = Callable[["Session", Mapping[str, Any]], Any]

_CURRENT_SESSION: ContextVar[Session | None] = ContextVar(
    "sora_v2_current_session", default=None
)


@dataclass(frozen=True)
class Limits:
    """Advertised protocol limits."""

    max_frame_bytes: int = 1024 * 1024
    max_upload_bytes: int = 25 * 1024 * 1024
    max_fetch_bytes: int | None = None
    max_inflight: int = 8
    replay_window: int = 256
    hello_timeout_ms: int = 10_000
    max_outbox: int = 1024

    def to_dict(self) -> dict[str, int]:
        data = {
            "max_frame_bytes": self.max_frame_bytes,
            "max_upload_bytes": self.max_upload_bytes,
            "max_inflight": self.max_inflight,
            "replay_window": self.replay_window,
            "hello_timeout_ms": self.hello_timeout_ms,
            "max_outbox": self.max_outbox,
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


@dataclass(frozen=True)
class ProductProfile:
    """Per-product overrides applied at ``core.hello``.

    ``scopes`` caps what a token may exercise for this product (loopback trust
    issues a token with the cap; authenticated tokens are intersected with it).
    ``limits`` overrides the server-wide limits in the hello response.
    """

    limits: Limits | None = None
    scopes: frozenset[str] | None = None


class ReplayBuffer:
    """Bounded event replay buffer."""

    def __init__(self, maxlen: int = 256) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=max(1, maxlen))

    @property
    def maxlen(self) -> int:
        return self._events.maxlen or 0

    def resize(self, maxlen: int) -> None:
        maxlen = max(1, maxlen)
        if self._events.maxlen != maxlen:
            self._events = deque(self._events, maxlen=maxlen)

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


@dataclass
class ReplayEntry:
    """Server-side replay state for one resumable session id."""

    session_id: str
    buffer: ReplayBuffer
    owner: str | None
    created_at: int
    updated_at: int


class SessionReplayStore:
    """Bounded, expiring replay buffers keyed by session id.

    Buffers survive connection closure so a new transport can resume the same
    session after reconnecting. Ownership is recorded as a principal string and
    checked before replay; entries expire after ``ttl_ms`` of inactivity and the
    number of retained sessions is capped.
    """

    def __init__(
        self,
        *,
        replay_window: int = 256,
        ttl_ms: int = 5 * 60 * 1000,
        max_sessions: int = 1024,
        now: Callable[[], int] = now_ms,
    ) -> None:
        self._replay_window = max(1, replay_window)
        self._ttl_ms = max(0, ttl_ms)
        self._max_sessions = max(1, max_sessions)
        self._now = now
        self._entries: OrderedDict[str, ReplayEntry] = OrderedDict()

    def __len__(self) -> int:
        self._prune()
        return len(self._entries)

    def _prune(self) -> None:
        if self._ttl_ms <= 0:
            return
        cutoff = self._now() - self._ttl_ms
        expired = [
            session_id
            for session_id, entry in self._entries.items()
            if entry.updated_at <= cutoff
        ]
        for session_id in expired:
            del self._entries[session_id]

    def _add(
        self, session_id: str, owner: str | None, replay_window: int | None
    ) -> ReplayEntry:
        timestamp = self._now()
        entry = ReplayEntry(
            session_id=session_id,
            buffer=ReplayBuffer(replay_window or self._replay_window),
            owner=owner,
            created_at=timestamp,
            updated_at=timestamp,
        )
        self._entries[session_id] = entry
        while len(self._entries) > self._max_sessions:
            self._entries.popitem(last=False)
        return entry

    def _entry(
        self,
        session_id: str,
        *,
        replay_window: int | None = None,
        owner: str | None = None,
    ) -> ReplayEntry:
        self._prune()
        entry = self._entries.get(session_id)
        if entry is None:
            return self._add(session_id, owner, replay_window)
        if replay_window is not None:
            entry.buffer.resize(replay_window)
        if entry.owner is None and owner is not None:
            entry.owner = owner
        self._entries.move_to_end(session_id)
        return entry

    def get(self, session_id: str) -> ReplayEntry | None:
        """Return a live entry and refresh its access order/activity time."""
        self._prune()
        entry = self._entries.get(session_id)
        if entry is None:
            return None
        entry.updated_at = self._now()
        self._entries.move_to_end(session_id)
        return entry

    def buffer(
        self,
        session_id: str,
        *,
        replay_window: int | None = None,
        owner: str | None = None,
    ) -> ReplayBuffer:
        return self._entry(
            session_id, replay_window=replay_window, owner=owner
        ).buffer

    def record(
        self,
        session_id: str,
        frame: Mapping[str, Any],
        *,
        replay_window: int | None = None,
        owner: str | None = None,
    ) -> None:
        entry = self._entry(
            session_id, replay_window=replay_window, owner=owner
        )
        entry.buffer.append(frame)
        entry.updated_at = self._now()

    def bind(
        self,
        session_id: str,
        owner: str | None,
        *,
        replay_window: int | None = None,
    ) -> bool:
        """Bind an entry to an owning principal without overwriting another."""
        if owner is None:
            return True
        entry = self._entry(session_id, replay_window=replay_window)
        if entry.owner is None:
            entry.owner = owner
            entry.updated_at = self._now()
            return True
        if entry.owner == owner:
            entry.updated_at = self._now()
            return True
        return False

    def discard(self, session_id: str) -> None:
        self._entries.pop(session_id, None)


@dataclass(eq=False)
class Session:
    """Per-connection protocol state."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    remote: str = "local"
    loopback: bool = False
    replay_window: int = 256
    hello_received: bool = False
    hello_deadline_ms: int | None = None
    authenticated: bool = False
    token: DeviceToken | None = None
    scopes: frozenset[str] = frozenset()
    principal: str | None = None
    client: dict[str, Any] = field(default_factory=dict)
    pending_code: str | None = None
    close_code: int | None = None
    inflight: int = 0
    outbox: list[dict[str, Any]] = field(default_factory=list)
    dropped_frames: int = 0
    limits: Limits = field(default_factory=lambda: Limits())
    wakeup: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    flush_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _replay_store: SessionReplayStore | None = field(
        default=None, repr=False, compare=False
    )
    _local_replay: ReplayBuffer = field(init=False, repr=False, compare=False)
    _seq: int = 0

    def __post_init__(self) -> None:
        self._local_replay = ReplayBuffer(self.replay_window)

    @property
    def replay(self) -> ReplayBuffer:
        if self._replay_store is not None:
            return self._replay_store.buffer(
                self.id,
                replay_window=self.replay_window,
                owner=self.principal,
            )
        return self._local_replay

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def send(self, frame: Mapping[str, Any]) -> None:
        self._enqueue(dict(frame))

    def _enqueue(self, frame: dict[str, Any]) -> None:
        limit = int(self.limits.max_outbox)
        if limit > 0 and len(self.outbox) >= limit:
            # Prefer dropping the oldest queued event; response frames are
            # drained synchronously by ``process`` and should not be lost.
            self.dropped_frames += 1
            for index, queued in enumerate(self.outbox):
                if "ok" not in queued:
                    del self.outbox[index]
                    break
            else:
                del self.outbox[0]
        self.outbox.append(frame)

    def send_event(
        self,
        event_type: str,
        event: Mapping[str, Any],
        *,
        topic: str | None = None,
        event_seq: int | None = None,
    ) -> dict[str, Any]:
        frame = event_frame(
            event_type,
            event,
            self.next_seq(),
            topic=topic,
            event_seq=event_seq,
        )
        self._enqueue(frame)
        if self._replay_store is not None:
            self._replay_store.record(
                self.id,
                frame,
                replay_window=self.replay_window,
                owner=self.principal,
            )
        else:
            self._local_replay.append(frame)
        self.wakeup.set()
        return frame

    def drain(self) -> list[dict[str, Any]]:
        frames = self.outbox
        self.outbox = []
        return frames


@dataclass
class _Canceller:
    callback: Callable[[], bool]
    session_id: str | None = None
    principal: str | None = None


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
        event_topics: Iterable[str] = (),
        products: Mapping[str, ProductProfile] | None = None,
        plugins: PluginRegistry | None = None,
        plugin_transports: Mapping[str, PluginTransport] | None = None,
        now: Callable[[], int] = now_ms,
        replay_ttl_ms: int = 5 * 60 * 1000,
        max_replay_sessions: int = 1024,
    ) -> None:
        self.info = info or ServerInfo()
        self.limits = limits or Limits()
        self.tokens = token_store or TokenStore(now=now)
        self.trust_loopback = trust_loopback
        self.update_handler = update_handler
        self._now = now
        self._requests: Registry[Handler] = Registry("request")
        self._scopes: dict[str, frozenset[str]] = {}
        self._cancellers: dict[str, _Canceller] = {}
        self._sessions: set[Session] = set()
        self._replays = SessionReplayStore(
            replay_window=self.limits.replay_window,
            ttl_ms=replay_ttl_ms,
            max_sessions=max_replay_sessions,
            now=now,
        )
        self._events = EventHub(replay_window=self.limits.replay_window)
        self._events.declare(*event_topics)
        self.products = dict(products or {})
        self.plugins = plugins
        self._plugin_transports = dict(plugin_transports or {})
        self._activated: set[str] = set()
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

    def register_canceller(
        self,
        request_id: str,
        canceller: Callable[[], bool],
        session: Session | None = None,
        *,
        principal: str | None = None,
    ) -> None:
        """Register a callback that cancels an in-flight request or turn.

        The canceller is bound to ``session`` (defaulting to the session whose
        handler is currently running, when available) and its principal. A
        caller must match that owner, or hold the admin scope, to cancel it.
        """
        if session is None:
            session = _CURRENT_SESSION.get()
        owner_session = session.id if session is not None else None
        owner_principal = principal
        if owner_principal is None and session is not None:
            owner_principal = session.principal
        self._cancellers[request_id] = _Canceller(
            callback=canceller,
            session_id=owner_session,
            principal=owner_principal,
        )

    def unregister_canceller(self, request_id: str) -> bool:
        """Remove a canceller once its request or turn has finished."""
        return self._cancellers.pop(request_id, None) is not None

    def cancel(self, request_id: str, session: Session | None = None) -> bool:
        """Cancel a registered request or turn.

        When ``session`` is provided, the caller must own the canceller or hold
        the admin scope. Server-internal callers may pass ``None``.
        """
        entry = self._cancellers.get(request_id)
        if entry is None:
            return False
        if session is not None and not self._may_cancel(entry, session):
            return False
        self._cancellers.pop(request_id, None)
        try:
            return bool(entry.callback())
        except Exception:
            log.exception("canceller %s failed", request_id)
            return False

    # -- events ---------------------------------------------------------------

    def declare_event_topics(self, *topics: str) -> None:
        """Declare topics that clients may subscribe to."""
        self._events.declare(*topics)

    @property
    def event_topics(self) -> tuple[str, ...]:
        return self._events.topics()

    def publish(
        self,
        topic: str,
        event_type: str,
        event: Mapping[str, Any],
        *,
        exclude: Session | None = None,
    ) -> list[Session]:
        """Fan an event out to subscribers and return the receiving sessions."""
        return self._events.publish(topic, event_type, event, exclude=exclude)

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
        self.register(
            "events.subscribe",
            self._events_subscribe,
            capability=CAP_EVENTS_SUBSCRIBE,
            scopes={SCOPE_OBSERVE},
        )
        self.register(
            "events.unsubscribe",
            self._events_unsubscribe,
            scopes={SCOPE_OBSERVE},
        )
        self.register(
            "events.replay",
            self._events_replay,
            capability=CAP_EVENTS_REPLAY,
            scopes={SCOPE_OBSERVE},
        )
        if self.update_handler is not None:
            self.register("core.update", self._update, scopes={SCOPE_UPDATE})
        if self.plugins is not None:
            self.register("plugins.list", self._plugins_list, scopes={SCOPE_PLUGINS})
            self.register("plugins.health", self._plugins_health, scopes={SCOPE_PLUGINS})
            self.register("plugins.enable", self._plugins_enable, scopes={SCOPE_ADMIN})
            self.register(
                "plugins.disable", self._plugins_disable, scopes={SCOPE_ADMIN}
            )

    @staticmethod
    def _default_scopes(request_type: str) -> frozenset[str]:
        namespace = request_type.split(".", 1)[0]
        return frozenset(
            {
                "chat": {SCOPE_CHAT},
                "specialists": {SCOPE_CHAT},
                "calendar": {SCOPE_CHAT_READ},
                "media": {SCOPE_CHAT},
                "memory": {SCOPE_MEMORY_READ},
                "events": {SCOPE_OBSERVE},
                "plugins": {SCOPE_PLUGINS},
                "office": {SCOPE_OFFICE},
                "diagnostics": {SCOPE_ADMIN},
            }.get(namespace, set())
        )

    def _may_cancel(self, entry: _Canceller, session: Session) -> bool:
        if entry.session_id is not None and session.id == entry.session_id:
            return True
        if entry.session_id is None and entry.principal is None:
            return SCOPE_ADMIN in session.scopes
        if entry.principal is not None and session.principal == entry.principal:
            owner_active = entry.session_id is not None and any(
                other.id == entry.session_id for other in self._sessions
            )
            if not owner_active:
                return True
        if SCOPE_ADMIN in session.scopes:
            loopback_trusted = (
                session.loopback
                and session.token is not None
                and session.token.device == f"loopback:{session.remote}"
            )
            if not loopback_trusted:
                return True
        return False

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
        session._replay_store = self._replays
        if self.limits.hello_timeout_ms > 0:
            session.hello_deadline_ms = self._now() + self.limits.hello_timeout_ms
        existing = self._replays.get(session.id)
        if existing is not None:
            session._seq = existing.buffer.last_seq
        self._sessions.add(session)
        return session

    def close_session(self, session: Session) -> None:
        self._sessions.discard(session)
        self._events.drop_session(session)
        pending_code = session.pending_code
        if pending_code:
            session.pending_code = None
            self.tokens.deny(pending_code)
        stale = [
            request_id
            for request_id, entry in self._cancellers.items()
            if entry.session_id == session.id
        ]
        for request_id in stale:
            self._cancellers.pop(request_id, None)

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
            session.principal = self._principal_for(session, record)
            self._replays.bind(
                session.id,
                session.principal,
                replay_window=session.replay_window,
            )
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
            session.principal = None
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
        limit = session.limits.max_frame_bytes
        if limit > 0 and len(text.rstrip("\r\n").encode("utf-8")) > limit:
            session.close_code = CLOSE_TOO_LARGE
            return session.drain()
        if (
            not session.hello_received
            and session.hello_deadline_ms is not None
            and self._now() >= session.hello_deadline_ms
        ):
            session.close_code = CLOSE_HELLO_TIMEOUT
            return session.drain()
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
        if not _session_allows(session, required):
            session.send(
                error_response(
                    frame.id,
                    ERROR_UNAUTHORIZED,
                    "token lacks the required scope",
                    {"required": sorted(required)},
                )
            )
            return session.drain()

        limit = session.limits.max_inflight
        if limit > 0 and session.inflight >= limit:
            session.send(
                error_response(
                    frame.id,
                    ERROR_RATE_LIMITED,
                    "too many in-flight requests",
                    {"max_inflight": limit},
                    retryable=True,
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

        session.inflight += 1
        token = _CURRENT_SESSION.set(session)
        try:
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
        finally:
            session.inflight -= 1
            _CURRENT_SESSION.reset(token)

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

        profile = self._profile(session)
        cap = (
            frozenset(profile.scopes)
            if profile is not None and profile.scopes is not None
            else ALL_SCOPES
        )
        limits = (
            profile.limits
            if profile is not None and profile.limits is not None
            else self.limits
        )
        session.limits = limits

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
            else:
                record = _clamp_token(record, cap)

        if record is None and session.loopback and self.trust_loopback:
            if session.token is not None and self.tokens.authenticate(
                session.token.token
            ):
                record = session.token
            else:
                record = self.tokens.issue(f"loopback:{session.remote}", cap)

        if record is None:
            existing = (
                self.tokens.pending(session.pending_code)
                if session.pending_code
                else None
            )
            if existing is not None:
                # Reuse the live challenge so repeated hellos do not orphan
                # pending pairing codes in the token store.
                challenge = existing
            else:
                challenge = self.tokens.request_pairing(
                    str(session.client.get("name") or "unknown"),
                    (DEFAULT_PAIRING_SCOPES & cap) or cap,
                )
                session.pending_code = challenge.code
            session.authenticated = False
            session.token = None
            session.principal = None
            session.scopes = frozenset()
            pairing = {"code": challenge.code, "expires_at": challenge.expires_at}
            reason = reason or "missing"
        else:
            if session.pending_code:
                self.tokens.deny(session.pending_code)
                session.pending_code = None
            session.authenticated = True
            session.token = record
            session.scopes = record.scopes
            session.principal = self._principal_for(session, record)
            session.replay_window = limits.replay_window
            self._replays.bind(
                session.id,
                session.principal,
                replay_window=session.replay_window,
            )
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
            "limits": limits.to_dict(),
            "auth": auth_info,
            "resume": {
                "supported": True,
                "replay_window": limits.replay_window,
            },
        }

    def _profile(self, session: Session) -> ProductProfile | None:
        product = session.client.get("product")
        if isinstance(product, str):
            return self.products.get(product) or self.products.get("*")
        return self.products.get("*")

    @staticmethod
    def _principal_for(session: Session, record: DeviceToken) -> str:
        if session.loopback and record.device == f"loopback:{session.remote}":
            return f"loopback:{session.remote}"
        return f"token:{record.token}"

    def _ping(self, _session: Session, params: Mapping[str, Any]) -> dict[str, int]:
        ts = params.get("ts")
        if isinstance(ts, bool) or not isinstance(ts, int):
            ts = self._now()
        return {"ts": ts, "server_time": self._now()}

    def _cancel(self, session: Session, params: Mapping[str, Any]) -> dict[str, bool]:
        request_id = params.get("request_id") or params.get("turn_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise ProtocolError(
                ERROR_BAD_REQUEST, "request_id or turn_id is required"
            )
        return {"cancelled": self.cancel(request_id.strip(), session=session)}

    def _resume(self, session: Session, params: Mapping[str, Any]) -> dict[str, Any]:
        raw_session_id = params.get("session_id")
        if not isinstance(raw_session_id, str) or not raw_session_id.strip():
            raise ProtocolError(ERROR_BAD_REQUEST, "session_id is required")
        session_id = raw_session_id.strip()
        last_seq = params.get("last_seq", 0)
        if isinstance(last_seq, bool) or not isinstance(last_seq, int) or last_seq < 0:
            raise ProtocolError(ERROR_BAD_REQUEST, "last_seq must be a non-negative integer")

        if session_id == session.id:
            entry = self._replays.get(session_id)
            if entry is None:
                self._replays.bind(
                    session_id,
                    session.principal,
                    replay_window=session.replay_window,
                )
                entry = self._replays.get(session_id)
            if (
                entry is not None
                and entry.owner is not None
                and entry.owner != session.principal
            ):
                raise ProtocolError(
                    ERROR_UNAUTHORIZED, "session belongs to another client"
                )
            if entry is not None and entry.owner is None:
                self._replays.bind(
                    session_id,
                    session.principal,
                    replay_window=session.replay_window,
                )
        else:
            entry = self._replays.get(session_id)
            if entry is None:
                return {"replayed": 0, "last_seq": 0, "truncated": True}
            if entry.owner != session.principal:
                if entry.owner is not None or session.principal is None:
                    raise ProtocolError(
                        ERROR_UNAUTHORIZED, "session belongs to another client"
                    )
                if not self._replays.bind(
                    session_id,
                    session.principal,
                    replay_window=session.replay_window,
                ):
                    raise ProtocolError(
                        ERROR_UNAUTHORIZED, "session belongs to another client"
                    )
            for other in list(self._sessions):
                if other is session or other.id != session_id:
                    continue
                if other.principal != session.principal:
                    raise ProtocolError(
                        ERROR_UNAUTHORIZED, "session belongs to another client"
                    )
                self._events.drop_session(other)
                other.id = uuid.uuid4().hex
                other._seq = 0
            previous_id = session.id
            session.id = session_id
            session._seq = max(session._seq, entry.buffer.last_seq)
            self._replays.discard(previous_id)

        assert entry is not None
        events, truncated = entry.buffer.since(last_seq)
        session._seq = max(session._seq, entry.buffer.last_seq)
        for event in events:
            session.send(event)
        return {
            "replayed": len(events),
            "last_seq": entry.buffer.last_seq,
            "truncated": truncated,
        }

    # -- events ---------------------------------------------------------------

    def _events_subscribe(
        self, session: Session, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        topics = params.get("topics")
        if isinstance(topics, str):
            topics = [topics]
        if not isinstance(topics, list) or not topics:
            raise ProtocolError(ERROR_BAD_REQUEST, "topics must be a non-empty array")
        result = self._events.subscribe(
            session,
            topics,
            params.get("filter"),
            since=params.get("since"),
        )
        return {
            "subscription_id": result.subscription_id,
            "topics": list(result.topics),
            "last_seq": result.last_seq,
            "replayed": result.replayed,
            "truncated": result.truncated,
        }

    def _events_unsubscribe(
        self, session: Session, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        subscription_id = params.get("subscription_id")
        if not isinstance(subscription_id, str) or not subscription_id.strip():
            raise ProtocolError(ERROR_BAD_REQUEST, "subscription_id is required")
        subscription_id = subscription_id.strip()
        return {
            "subscription_id": subscription_id,
            "unsubscribed": self._events.unsubscribe(session, subscription_id),
        }

    def _events_replay(
        self, session: Session, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        since = params.get("since")
        if isinstance(since, bool) or not isinstance(since, int) or since < 0:
            raise ProtocolError(
                ERROR_BAD_REQUEST, "since must be a non-negative integer"
            )
        topics = params.get("topics")
        if topics is None:
            topics = list(self._events.topics())
        if isinstance(topics, str):
            topics = [topics]
        if not isinstance(topics, list):
            raise ProtocolError(ERROR_BAD_REQUEST, "topics must be an array")
        if not topics:
            return {
                "replayed": 0,
                "last_seq": self._events.last_seq,
                "truncated": False,
            }
        replayed, truncated = self._events.replay(session, topics, since=since)
        return {
            "replayed": replayed,
            "last_seq": self._events.last_seq,
            "truncated": truncated,
        }

    # -- plugins --------------------------------------------------------------

    def _require_plugin_name(self, params: Mapping[str, Any]) -> str:
        name = params.get("plugin")
        if not isinstance(name, str) or not name.strip():
            raise ProtocolError(ERROR_BAD_REQUEST, "plugin is required")
        return name.strip()

    def _plugins_list(
        self, _session: Session, _params: Mapping[str, Any]
    ) -> dict[str, Any]:
        assert self.plugins is not None
        return {"plugins": self.plugins.list()}

    def _plugins_health(
        self, _session: Session, _params: Mapping[str, Any]
    ) -> dict[str, Any]:
        assert self.plugins is not None
        items = self.plugins.health()
        for item in items:
            manifest = self.plugins.get(str(item["plugin"]))
            item["transport"] = manifest.transport.get("kind")
            item["healthy"] = bool(item["enabled"]) and (
                str(item["plugin"]) in self._plugin_transports
            )
        return {"plugins": items}

    def _plugins_enable(
        self, _session: Session, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        name = self._require_plugin_name(params)
        manifest = self._activate_plugin(name)
        return {"plugin": name, "enabled": True, "namespace": manifest.namespace}

    def _plugins_disable(
        self, _session: Session, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        name = self._require_plugin_name(params)
        assert self.plugins is not None
        try:
            manifest = self.plugins.disable(name)
        except PluginError as exc:
            raise ProtocolError(ERROR_BAD_REQUEST, str(exc)) from exc
        self._deactivate_plugin(manifest)
        return {"plugin": name, "enabled": False}

    def _activate_plugin(self, name: str) -> PluginManifest:
        assert self.plugins is not None
        try:
            manifest = self.plugins.get(name)
        except PluginError as exc:
            raise ProtocolError(ERROR_BAD_REQUEST, str(exc)) from exc
        if name in self._activated:
            return manifest
        existing = set(self._requests.types())
        collisions = sorted(method for method in manifest.methods if method in existing)
        if collisions:
            raise ProtocolError(
                ERROR_BAD_REQUEST,
                f"method collision: {', '.join(collisions)}",
            )
        if name not in self._plugin_transports:
            transport = transport_for_manifest(manifest)
            if transport is not None:
                self._plugin_transports[name] = transport
        for method in manifest.methods:
            self.register(
                method,
                _plugin_handler(self, manifest, method),
                scopes=manifest.scopes or None,
            )
        self.plugins.enable(name)
        self._activated.add(name)
        return manifest

    def _deactivate_plugin(self, manifest: PluginManifest) -> None:
        for method in manifest.methods:
            self._requests.unregister(method)
            self._scopes.pop(method, None)
            self._capabilities.discard(method)
        self._activated.discard(manifest.plugin)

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


def _session_allows(session: Session, required: frozenset[str] | set[str]) -> bool:
    if not required:
        return True
    scopes = normalize_scopes(session.scopes)
    if SCOPE_ADMIN in scopes:
        return True
    return normalize_scopes(required) <= scopes


def _clamp_token(record: DeviceToken, cap: frozenset[str]) -> DeviceToken:
    """Intersect a stored token with a product's scope cap."""
    scopes = normalize_scopes(record.scopes)
    if cap != ALL_SCOPES:
        scopes = scopes & cap
    if scopes == record.scopes:
        return record
    return DeviceToken(
        token=record.token,
        device=record.device,
        scopes=scopes,
        expires_at=record.expires_at,
        revoked=record.revoked,
    )


def _plugin_handler(
    server: ProtocolServer, manifest: PluginManifest, method: str
) -> Handler:
    async def handler(
        _session: Session, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        registry = server.plugins
        if registry is None or not registry.enabled(manifest.plugin):
            raise ProtocolError(
                ERROR_UNSUPPORTED, f"plugin {manifest.plugin} is disabled"
            )
        transport = server._plugin_transports.get(manifest.plugin)
        if transport is None:
            raise ProtocolError(
                ERROR_INTERNAL, f"plugin {manifest.plugin} has no transport"
            )
        try:
            result = await transport.request(method, dict(params))
        except PluginTransportError as exc:
            raise ProtocolError(ERROR_INTERNAL, str(exc)) from exc
        if not isinstance(result, Mapping):
            raise ProtocolError(ERROR_INTERNAL, "plugin returned a non-object result")
        return dict(result)

    return handler


__all__ = [
    "Handler",
    "Limits",
    "ProductProfile",
    "ProtocolServer",
    "ReplayBuffer",
    "ServerInfo",
    "Session",
    "SessionReplayStore",
]
