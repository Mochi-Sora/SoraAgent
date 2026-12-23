"""Chat-driven human approval for consequential tool calls.

``ApprovalGate.request`` is synchronous and blocking, which is correct for a CLI
but wrong for a chat: the agent runs in a worker thread while the answer arrives
asynchronously on the bus.  The broker bridges the two — it publishes the prompt,
the manager intercepts the reply, and the worker thread wakes with a decision.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..approval import ApprovalGate, AuditEntry
from .bus import MessageBus
from .types import InboundMessage, OutboundMessage

APPROVAL_KIND = "approval"
APPROVAL_CALLBACK_KIND = "approval_callback"
_PROMPT_PUBLISH_TIMEOUT = 10.0

_YES = frozenset({"approve", "approved"})
_NO = frozenset({"reject", "rejected", "deny", "denied"})


def parse_decision(text: str) -> bool | None:
    """Return a decision for exact approval words, ``None`` for ambiguity."""
    cleaned = str(text or "").strip().lower().strip(".!?")
    if not cleaned:
        return None
    if cleaned in _YES:
        return True
    if cleaned in _NO:
        return False
    return None


def render_request(action: str, detail: str) -> str:
    return (
        "Approval required.\n"
        f"Action: {action}\n"
        f"Detail: {detail}\n"
        "Reply 'approve' or 'reject'."
    )


@dataclass
class PendingApproval:
    """One request waiting for a human reply."""

    session_key: str
    action: str
    detail: str
    channel: str
    chat_id: str
    actor: str
    reply_to: str | None = None
    thread_id: Any = None
    approval_id: str = ""
    event: threading.Event = field(default_factory=threading.Event)
    decision: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ApprovalBroker:
    """Owns pending approvals and the loop that publishes their prompts."""

    def __init__(
        self,
        bus: MessageBus,
        *,
        timeout: float = 300.0,
        logger: logging.Logger | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("approval timeout must be > 0")
        self.bus = bus
        self.timeout = float(timeout)
        self.log = logger or logging.getLogger("sora_agent.channels.approval")
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: dict[str, PendingApproval] = {}
        self._lock = threading.Lock()

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """Remember the gateway loop; called by ``ChannelManager.serve``."""
        self._loop = loop

    def consume(self, inbound: InboundMessage) -> bool:
        """Resolve a pending approval from a reply.  True means it was consumed.

        A message that is not an exact approval word is left for the agent, so
        a conversational reply cannot accidentally approve a pending action.
        """
        with self._lock:
            pending = self._pending.get(inbound.session_key)
            supplied = str(inbound.metadata.get("approval_id") or "")
            if supplied:
                # Buttons may arrive without a topic session key; the token is
                # global to the pending prompt, so find it by id.
                pending = next(
                    (
                        item
                        for item in self._pending.values()
                        if item.approval_id == supplied
                    ),
                    None,
                )
            if pending is None:
                return False
            if inbound.sender_id != pending.actor:
                self.log.warning(
                    "ignored approval reply from %s; request belongs to %s",
                    inbound.sender_id,
                    pending.actor,
                )
                return False
            if (
                inbound.channel != pending.channel
                or str(inbound.chat_id) != str(pending.chat_id)
            ):
                return False
            if supplied and supplied != pending.approval_id:
                # A button from an older prompt must not decide this request.
                return False
            decision = parse_decision(inbound.content)
            if decision is None:
                return False
            if self._pending.get(pending.session_key) is not pending:
                return False
            pending.decision = decision
            del self._pending[pending.session_key]
        pending.event.set()
        return True

    def cancel(self, session_key: str) -> bool:
        """Deny one session's pending approval.  True if one was waiting.

        ``/cancel`` must release the worker thread, or the session stays locked
        until the approval times out.
        """
        with self._lock:
            pending = self._pending.pop(session_key, None)
        if pending is None:
            return False
        pending.decision = False
        pending.event.set()
        return True

    def cancel_all(self) -> None:
        """Deny everything still waiting, so shutdown never hangs on a thread."""
        with self._lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for item in pending:
            item.decision = False
            item.event.set()

    def gate(self, inbound: InboundMessage) -> ChannelApprovalGate:
        """Build the gate for one conversation turn."""
        message_id = inbound.metadata.get("message_id")
        thread_id = inbound.metadata.get("message_thread_id")
        return ChannelApprovalGate(
            self,
            session_key=inbound.session_key,
            channel=inbound.channel,
            chat_id=inbound.chat_id,
            actor=inbound.sender_id,
            reply_to=None if message_id is None else str(message_id),
            thread_id=thread_id,
            metadata=dict(inbound.metadata),
        )

    def request(self, pending: PendingApproval) -> bool:
        """Publish the prompt and block until a decision or timeout."""
        if not pending.approval_id:
            pending.approval_id = uuid.uuid4().hex[:12]
        with self._lock:
            if pending.session_key in self._pending:
                self.log.warning(
                    "approval already pending for %s", pending.session_key
                )
                return False
            self._pending[pending.session_key] = pending
        try:
            self._publish(pending)
            decided = pending.event.wait(self.timeout)
        finally:
            with self._lock:
                if self._pending.get(pending.session_key) is pending:
                    del self._pending[pending.session_key]
        if not decided:
            self.log.warning("approval for %s timed out", pending.action)
            return False
        return bool(pending.decision)

    def _publish(self, pending: PendingApproval) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            raise RuntimeError("approval broker is not bound to a running loop")
        metadata = dict(pending.metadata)
        metadata.update(
            {
                "kind": APPROVAL_KIND,
                "action": pending.action,
                "approval_id": pending.approval_id,
            }
        )
        if pending.thread_id is not None:
            metadata["message_thread_id"] = pending.thread_id
        message = OutboundMessage(
            channel=pending.channel,
            chat_id=pending.chat_id,
            content=render_request(pending.action, pending.detail),
            reply_to=pending.reply_to,
            metadata=metadata,
            buttons=[["Approve", "Reject"]],
        )
        # The caller is a worker thread, so hop back onto the event loop.
        asyncio.run_coroutine_threadsafe(
            self.bus.publish_outbound(message), loop
        ).result(timeout=_PROMPT_PUBLISH_TIMEOUT)


class ChannelApprovalGate(ApprovalGate):
    """An ``ApprovalGate`` whose question goes to the chat, not stdin."""

    def __init__(
        self,
        broker: ApprovalBroker,
        *,
        session_key: str,
        channel: str,
        chat_id: str,
        actor: str,
        reply_to: str | None = None,
        thread_id: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.broker = broker
        self.session_key = session_key
        self.channel = channel
        self.chat_id = chat_id
        self.actor = actor
        self.reply_to = reply_to
        self.thread_id = thread_id
        self.metadata = dict(metadata or {})

    def request(self, action: str, detail: str) -> bool:
        approved = self.broker.request(
            PendingApproval(
                session_key=self.session_key,
                action=action,
                detail=detail,
                channel=self.channel,
                chat_id=self.chat_id,
                actor=self.actor,
                reply_to=self.reply_to,
                thread_id=self.thread_id,
                metadata=dict(self.metadata),
            )
        )
        self.audit.append(
            AuditEntry(
                time.time(),
                action,
                self.actor,
                "approved" if approved else "rejected",
                detail,
            )
        )
        return approved
