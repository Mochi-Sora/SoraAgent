"""Event topics and subscriptions for Sora Protocol v2.

Topics are dotted routing labels. A subscriber to ``chat`` receives events
published under ``chat`` and any ``chat.*`` topic. Events are delivered as
ordinary v2 event frames with two extra fields:

``topic``
    The routing label the event was published under.
``event_seq``
    A server-wide, monotonically increasing sequence used by
    ``events.subscribe(since=...)`` and ``events.replay``. It is independent of
    the per-connection ``seq`` used by ``core.resume``.

The hub is deliberately in-memory and transport-agnostic. Adapters publish into
it; transports deliver the frames.
"""

from __future__ import annotations

import re
import uuid
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .errors import ERROR_BAD_REQUEST, ProtocolError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .server import Session

_TOPIC_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")


def validate_topic(value: object) -> str:
    """Return ``value`` when it is a valid topic, otherwise raise."""
    if not isinstance(value, str) or not _TOPIC_RE.match(value):
        raise ProtocolError(ERROR_BAD_REQUEST, f"invalid topic: {value!r}")
    return value


@dataclass(eq=False)
class Subscription:
    """One live subscription owned by a session."""

    id: str
    session: Session
    topics: frozenset[str]
    filters: Mapping[str, Any] = field(default_factory=dict)

    def matches(self, topic: str, event: Mapping[str, Any]) -> bool:
        if not any(
            topic == wanted or topic.startswith(f"{wanted}.")
            for wanted in self.topics
        ):
            return False
        return all(event.get(key) == value for key, value in self.filters.items())


@dataclass(frozen=True)
class SubscribeResult:
    """Outcome of ``events.subscribe``."""

    subscription_id: str
    topics: tuple[str, ...]
    last_seq: int
    replayed: int
    truncated: bool


class EventHub:
    """Declared topics, subscriptions, live delivery, and bounded replay."""

    def __init__(self, *, replay_window: int = 256) -> None:
        self._replay_window = max(1, replay_window)
        self._topics: set[str] = set()
        self._subscriptions: dict[str, Subscription] = {}
        self._log: deque[tuple[int, str, str, dict[str, Any]]] = deque(
            maxlen=self._replay_window
        )
        self._seq = 0

    # -- topics ---------------------------------------------------------------

    def declare(self, *topics: str) -> None:
        for topic in topics:
            self._topics.add(validate_topic(topic))

    def topics(self) -> tuple[str, ...]:
        return tuple(sorted(self._topics))

    def knows(self, topic: str) -> bool:
        return any(
            declared == topic
            or declared.startswith(f"{topic}.")
            or topic.startswith(f"{declared}.")
            for declared in self._topics
        )

    def _require_known(self, topics: Iterable[str]) -> frozenset[str]:
        wanted = frozenset(validate_topic(topic) for topic in topics)
        unknown = sorted(topic for topic in wanted if not self.knows(topic))
        if unknown:
            raise ProtocolError(
                ERROR_BAD_REQUEST,
                f"unknown topic(s): {', '.join(unknown)}",
                {"topics": sorted(self._topics)},
            )
        return wanted

    # -- subscriptions --------------------------------------------------------

    def subscribe(
        self,
        session: Session,
        topics: Iterable[str],
        filters: Mapping[str, Any] | None = None,
        *,
        since: int | None = None,
    ) -> SubscribeResult:
        wanted = self._require_known(topics)
        if filters is not None and not isinstance(filters, Mapping):
            raise ProtocolError(ERROR_BAD_REQUEST, "filter must be an object")
        clean_filters: dict[str, Any] = {}
        for key, value in (filters or {}).items():
            if not isinstance(key, str) or not key:
                raise ProtocolError(ERROR_BAD_REQUEST, "filter keys must be strings")
            clean_filters[key] = value
        if since is not None and (
            isinstance(since, bool) or not isinstance(since, int) or since < 0
        ):
            raise ProtocolError(ERROR_BAD_REQUEST, "since must be a non-negative integer")

        subscription = Subscription(
            id=f"sub-{uuid.uuid4().hex[:16]}",
            session=session,
            topics=wanted,
            filters=clean_filters,
        )
        self._subscriptions[subscription.id] = subscription

        replayed = 0
        truncated = False
        if since is not None:
            replayed, truncated = self._replay_into(subscription, since)

        return SubscribeResult(
            subscription_id=subscription.id,
            topics=tuple(sorted(wanted)),
            last_seq=self._seq,
            replayed=replayed,
            truncated=truncated,
        )

    def unsubscribe(self, session: Session, subscription_id: str) -> bool:
        subscription = self._subscriptions.get(subscription_id)
        if subscription is None or subscription.session is not session:
            return False
        del self._subscriptions[subscription_id]
        return True

    def drop_session(self, session: Session) -> int:
        doomed = [
            key
            for key, subscription in self._subscriptions.items()
            if subscription.session is session
        ]
        for key in doomed:
            del self._subscriptions[key]
        return len(doomed)

    def subscription_count(self) -> int:
        return len(self._subscriptions)

    # -- publishing -----------------------------------------------------------

    def publish(
        self,
        topic: str,
        event_type: str,
        event: Mapping[str, Any],
        *,
        exclude: Session | None = None,
    ) -> list[Session]:
        """Fan an event out to matching subscribers.

        Returns the sessions that received the event so a transport can wake
        them. The publisher is responsible for excluding the originating
        session when it already receives the event through its own channel.
        """
        topic = validate_topic(topic)
        if not self.knows(topic):
            raise ProtocolError(
                ERROR_BAD_REQUEST,
                f"topic is not declared: {topic}",
                {"topics": sorted(self._topics)},
            )
        self._seq += 1
        payload = dict(event)
        self._log.append((self._seq, topic, event_type, payload))

        delivered: list[Session] = []
        for subscription in list(self._subscriptions.values()):
            if subscription.session is exclude:
                continue
            if not subscription.matches(topic, payload):
                continue
            subscription.session.send_event(
                event_type,
                payload,
                topic=topic,
                event_seq=self._seq,
            )
            delivered.append(subscription.session)
        return delivered

    @property
    def last_seq(self) -> int:
        return self._seq

    # -- replay ---------------------------------------------------------------

    def replay(
        self,
        session: Session,
        topics: Iterable[str],
        *,
        since: int,
    ) -> tuple[int, bool]:
        wanted = self._require_known(topics)
        if isinstance(since, bool) or not isinstance(since, int) or since < 0:
            raise ProtocolError(ERROR_BAD_REQUEST, "since must be a non-negative integer")
        subscription = Subscription(
            id="replay",
            session=session,
            topics=wanted,
        )
        return self._replay_into(subscription, since)

    def _replay_into(self, subscription: Subscription, since: int) -> tuple[int, bool]:
        matched = [
            entry
            for entry in self._log
            if entry[0] > since and subscription.matches(entry[1], entry[3])
        ]
        for seq, topic, event_type, payload in matched:
            subscription.session.send_event(
                event_type,
                payload,
                topic=topic,
                event_seq=seq,
            )
        truncated = bool(
            self._log
            and matched
            and self._log[0][0] > since + 1
        )
        return len(matched), truncated


__all__ = [
    "EventHub",
    "SubscribeResult",
    "Subscription",
    "validate_topic",
]
