"""Transport-agnostic server for Sora Protocol v2."""

from __future__ import annotations

import asyncio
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
    limits: Limits = field(default_factory=lambda: Limits())
    wakeup: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    flush_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _seq: int = 0

    def __post_init__(self) -> None:
        self.replay = ReplayBuffer(self.replay_window)

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def send(self, frame: Mapping[str, Any]) -> None:
        self.outbox.append(dict(frame))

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
        self.outbox.append(frame)
        self.replay.append(frame)
        self.wakeup.set()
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
        event_topics: Iterable[str] = (),
        products: Mapping[str, ProductProfile] | None = None,
        plugins: PluginRegistry | None = None,
        plugin_transports: Mapping[str, PluginTransport] | None = None,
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
        self._events.drop_session(session)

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
            challenge = self.tokens.request_pairing(
                str(session.client.get("name") or "unknown"),
                (DEFAULT_PAIRING_SCOPES & cap) or cap,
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
    if SCOPE_ADMIN in session.scopes:
        return True
    return frozenset(required) <= session.scopes


def _clamp_token(record: DeviceToken, cap: frozenset[str]) -> DeviceToken:
    """Intersect a stored token with a product's scope cap."""
    if cap == ALL_SCOPES or record.scopes <= cap:
        return record
    return DeviceToken(
        token=record.token,
        device=record.device,
        scopes=record.scopes & cap,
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
]
