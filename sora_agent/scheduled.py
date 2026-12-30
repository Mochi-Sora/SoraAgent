"""Hidden periodic check-in ("Scheduled") that may write one message.

Every interval the runner asks the active model one yes/no question in a
private context: "Are there anything you should ask or tell or remind the user
about?"  It may consult a small read-only tool allowlist (``calendar_list`` and
``memory_recall`` by default).  Only on a clear YES does a second hidden call
compose the single message to deliver.

Privacy/visibility rules:

- Hidden prompts, YES/NO answers, tool results, and drafts never enter the
  unified session history, daily memory, dream input, run events, or logs.
- Only the final delivered message is appended to the unified session history
  (assistant-only) and recorded once in daily memory through
  ``MemoryHook.remember_delivered``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .channels.sessions import UNIFIED_SESSION_KEY
from .clock import with_clock
from .providers import Message
from .runner import RunResult
from .runtime import AgentRuntime, RunRequest
from .session_context import use_session_key
from .settings import ScheduledSettings
from .tools import ToolRegistry

log = logging.getLogger("sora_agent.scheduled")

SCHEDULED_SYSTEM_PROMPT = (
    "You are a quiet background check-in for an assistant. You are not talking "
    "to the user yet. Use the available read-only tools to check only what you "
    "need (calendar, memory). Decide whether the assistant should ask, tell, "
    "or remind the user about something right now. Respond with a single word: "
    "YES or NO. Never write the message to the user yet."
)
SCHEDULED_QUESTION = (
    "Are there anything you should ask or tell or remind the user about?"
)
SCHEDULED_CONFIRM_PROMPT = (
    "YES. Write the single message to send to the user now."
)
SCHEDULED_SESSION_KEY = "scheduled:checkin"
MAX_STEPS = 4
RECENT_LIMIT = 5
MAX_MESSAGE_CHARS = 2000
STATE_VERSION = 1

_YES_RE = re.compile(r"^\s*yes\b", re.IGNORECASE)
_NO_RE = re.compile(r"^\s*no\b", re.IGNORECASE)
_ISO_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)


def parse_decision(text: str) -> str:
    """Classify a hidden answer: only a clear YES opens phase two."""
    cleaned = str(text or "")
    if _YES_RE.match(cleaned):
        return "yes"
    if _NO_RE.match(cleaned):
        return "no"
    return "unclear"


@dataclass
class TickOutcome:
    """Result of one scheduled tick (metadata only, never hidden content)."""

    ran: bool = False
    decision: str = "skipped"
    message: str = ""
    delivered: bool = False
    error: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    duration: float = 0.0


@dataclass
class ScheduledState:
    """Persistent schedule state; contains delivered messages only."""

    last_attempt_at: str = ""
    last_decision: str = ""
    last_message: str = ""
    recent_notifications: list[str] = field(default_factory=list)
    last_error: str = ""
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "last_attempt_at": self.last_attempt_at,
            "last_decision": self.last_decision,
            "last_message": self.last_message,
            "recent_notifications": list(self.recent_notifications),
            "last_error": self.last_error,
            "usage": dict(self.usage),
        }


def default_scheduled_root() -> Path:
    configured = os.getenv("SORA_SCHEDULED_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".sora_agent" / "scheduled"


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _iso(moment: datetime) -> str:
    return _as_utc(moment).isoformat()


def _parse_iso(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text or not _ISO_RE.match(text):
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _as_utc(parsed)


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def restricted_registry(
    source: ToolRegistry | Sequence[Any] | None,
    allowlist: Sequence[str],
) -> ToolRegistry:
    """Keep only allowlisted tools that are read-only and need no approval."""
    allowed = {str(name).strip() for name in allowlist if str(name).strip()}
    registry = ToolRegistry()
    if isinstance(source, ToolRegistry):
        candidates = source.all()
    else:
        candidates = list(source or ())
    for tool in candidates:
        name = str(getattr(tool, "name", "") or "")
        if name not in allowed:
            continue
        if not bool(getattr(tool, "read_only", False)):
            continue
        if bool(getattr(tool, "needs_approval", False)):
            continue
        registry.add(tool)
    return registry


class ScheduledStateStore:
    """Atomic JSON state plus a cross-process tick lock."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = (
            Path(root).expanduser() if root is not None else default_scheduled_root()
        )
        self.state_path = self.root / "state.json"
        self.lock_path = self.root / "tick.lock"

    def _prepare_root(self) -> None:
        existed = self.root.exists()
        self.root.mkdir(parents=True, exist_ok=True)
        if not existed:
            try:
                os.chmod(self.root, 0o700)
            except OSError:
                pass

    def load(self) -> ScheduledState:
        try:
            raw = self.state_path.read_text(encoding="utf-8")
        except OSError:
            return ScheduledState()
        try:
            data = json.loads(raw)
        except ValueError:
            log.warning("scheduled state is corrupt; starting fresh")
            return ScheduledState()
        if not isinstance(data, dict):
            return ScheduledState()
        recent_raw = data.get("recent_notifications")
        recent = (
            [str(item) for item in recent_raw if str(item).strip()]
            if isinstance(recent_raw, list)
            else []
        )
        usage_raw = data.get("usage")
        usage: dict[str, int] = {}
        if isinstance(usage_raw, dict):
            for key, value in usage_raw.items():
                try:
                    usage[str(key)] = int(value or 0)
                except (TypeError, ValueError):
                    continue
        return ScheduledState(
            last_attempt_at=str(data.get("last_attempt_at") or ""),
            last_decision=str(data.get("last_decision") or ""),
            last_message=str(data.get("last_message") or ""),
            recent_notifications=recent[-RECENT_LIMIT:],
            last_error=str(data.get("last_error") or ""),
            usage=usage,
        )

    def save(self, state: ScheduledState) -> None:
        self._prepare_root()
        text = json.dumps(state.to_dict(), ensure_ascii=False, indent=2) + "\n"
        descriptor, temporary = tempfile.mkstemp(
            prefix=".state.", suffix=".tmp", dir=str(self.root)
        )
        temporary_path = Path(temporary)
        try:
            with os.fdopen(
                descriptor, "w", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temporary_path, 0o600)
            except OSError:
                pass
            os.replace(temporary_path, self.state_path)
        finally:
            if temporary_path.exists():
                try:
                    temporary_path.unlink()
                except OSError:
                    pass

    @contextmanager
    def tick_lock(self) -> Iterator[bool]:
        """Try to take the tick lock without waiting; yields success."""
        self._prepare_root()
        with open(self.lock_path, "a+") as handle:
            acquired = False
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        acquired = True
                    except OSError:
                        acquired = False
                else:
                    import fcntl

                    try:
                        fcntl.flock(
                            handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                        )
                        acquired = True
                    except OSError:
                        acquired = False
                yield acquired
            finally:
                if acquired:
                    try:
                        if os.name == "nt":
                            import msvcrt

                            handle.seek(0)
                            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass


class ScheduledRunner:
    """Run one hidden check-in and deliver at most one assistant message."""

    def __init__(
        self,
        provider: Any = None,
        tools: ToolRegistry | Sequence[Any] | None = None,
        *,
        provider_resolver: Any = None,
        sessions: Any = None,
        memory: Any = None,
        config: ScheduledSettings | None = None,
        interval_hours: float | None = None,
        state_store: ScheduledStateStore | None = None,
        clock: Callable[[], datetime] | None = None,
        deliver: Callable[[str], None] | None = None,
        max_steps: int = MAX_STEPS,
        provider_retries: int = 1,
        tool_timeout: float = 30.0,
        session_id: str = UNIFIED_SESSION_KEY,
        user_id: str = "",
    ) -> None:
        self.provider = provider
        self.provider_resolver = provider_resolver
        self.config = config or ScheduledSettings()
        self.interval_hours = max(
            1.0,
            float(
                interval_hours
                if interval_hours is not None
                else self.config.interval_hours
            ),
        )
        self.registry = restricted_registry(tools, self.config.tools)
        self.sessions = sessions
        self.memory = memory
        self.state_store = state_store or ScheduledStateStore()
        self.clock = clock or (lambda: datetime.now(UTC))
        self.deliver = deliver
        self.max_steps = max(1, min(int(max_steps), MAX_STEPS))
        self.provider_retries = max(0, int(provider_retries))
        self.tool_timeout = max(0.1, float(tool_timeout))
        self.session_id = session_id
        self.user_id = user_id

    # -- scheduling ------------------------------------------------------------

    def next_due(self, now: datetime | None = None) -> datetime:
        """Return when the next check-in is due."""
        moment = _as_utc(now or self.clock())
        state = self.state_store.load()
        last = _parse_iso(state.last_attempt_at)
        if last is None:
            return moment + timedelta(hours=self.interval_hours)
        return last + timedelta(hours=self.interval_hours)

    def tick(self, *, force: bool = False, dry_run: bool = False) -> TickOutcome:
        """Run a check-in if the schedule is due (or ``force`` is set)."""
        started = time.monotonic()
        with self.state_store.tick_lock() as acquired:
            if not acquired:
                return TickOutcome(ran=False, decision="skipped")
            state = self.state_store.load()
            now = _as_utc(self.clock())
            if not force and not self._is_due(state, now):
                return TickOutcome(ran=False, decision="not_due")
            try:
                outcome = self._run_tick(state, now, dry_run=dry_run)
            except Exception as exc:  # noqa: BLE001 - keep the schedule alive
                log.warning("scheduled check-in failed: %s", exc)
                outcome = TickOutcome(
                    ran=True, decision="error", error=f"{type(exc).__name__}: {exc}"
                )
            outcome.duration = time.monotonic() - started
            if not dry_run:
                self.state_store.save(_merge_state(state, outcome, now))
            log.info(
                "scheduled check-in: decision=%s delivered=%s duration=%.2fs "
                "tokens=%s",
                outcome.decision,
                outcome.delivered,
                outcome.duration,
                outcome.usage.get("total_tokens", 0),
            )
            return outcome

    def _is_due(self, state: ScheduledState, now: datetime) -> bool:
        last = _parse_iso(state.last_attempt_at)
        if last is None:
            # First run waits one full interval after the feature is enabled.
            return False
        return now >= last + timedelta(hours=self.interval_hours)

    # -- one tick --------------------------------------------------------------

    def _run_tick(
        self, state: ScheduledState, now: datetime, *, dry_run: bool
    ) -> TickOutcome:
        recent = tuple(state.recent_notifications[-RECENT_LIMIT:])
        messages = self._decide_messages(recent, now)
        with use_session_key(SCHEDULED_SESSION_KEY):
            first = self._run_agent(messages, tools_on=True)
            decision_text = _final_text(first)
            decision = parse_decision(decision_text)
            usage = _usage_dict(first.metrics)
            if first.error or first.stop_reason == "provider_error":
                return TickOutcome(
                    ran=True,
                    decision="error",
                    error=first.error or "provider error",
                    usage=usage,
                )
            if decision != "yes":
                return TickOutcome(ran=True, decision=decision, usage=usage)
            confirm_messages = [
                *messages,
                Message("assistant", decision_text.strip() or "YES"),
                Message("user", SCHEDULED_CONFIRM_PROMPT),
            ]
            second = self._run_agent(confirm_messages, tools_on=False)
        total_usage = _merge_usage(usage, _usage_dict(second.metrics))
        if second.error or second.stop_reason == "provider_error":
            return TickOutcome(
                ran=True,
                decision="error",
                error=second.error or "provider error",
                usage=total_usage,
            )
        message = _clean_message(_final_text(second))
        if not message:
            return TickOutcome(ran=True, decision="silent", usage=total_usage)
        if dry_run:
            return TickOutcome(
                ran=True,
                decision="yes",
                message=message,
                delivered=False,
                usage=total_usage,
            )
        self._deliver(message)
        return TickOutcome(
            ran=True,
            decision="yes",
            message=message,
            delivered=True,
            usage=total_usage,
        )

    def _decide_messages(
        self, recent: Sequence[str], now: datetime
    ) -> list[Message]:
        parts = [SCHEDULED_QUESTION]
        lines = [
            f"- {_one_line(item)}" for item in recent if str(item).strip()
        ]
        if lines:
            parts.append(
                "Recent check-ins already sent to the user (do not repeat):\n"
                + "\n".join(lines)
            )
        return with_clock(
            [
                Message("system", SCHEDULED_SYSTEM_PROMPT),
                Message("user", "\n\n".join(parts)),
            ],
            now,
        )

    def _active_provider(self) -> Any:
        if self.provider_resolver is not None:
            return self.provider_resolver.provider()
        return self.provider

    def _run_agent(self, messages: list[Message], *, tools_on: bool) -> RunResult:
        registry = self.registry if tools_on else ToolRegistry()
        always_visible = (
            tuple(tool.name for tool in registry.all()) if tools_on else ()
        )
        return AgentRuntime.run(
            RunRequest(
                provider=self._active_provider(),
                registry=registry,
                messages=messages,
                approval=None,
                max_steps=self.max_steps if tools_on else 1,
                tool_timeout=self.tool_timeout,
                provider_retries=self.provider_retries,
                context="scheduled",
                always_visible=always_visible,
            )
        )

    def _deliver(self, message: str) -> None:
        if self.sessions is not None:
            self.sessions.append([Message("assistant", message)])
        if self.memory is not None:
            remember = getattr(self.memory, "remember_delivered", None)
            if callable(remember):
                remember(
                    message,
                    session_id=self.session_id,
                    user_id=self.user_id or None,
                )
        if self.deliver is not None:
            try:
                self.deliver(message)
            except Exception as exc:  # noqa: BLE001 - channel delivery is best effort
                log.warning("scheduled delivery hook failed: %s", exc)


class ScheduledScheduler:
    """Daemon thread that runs the check-in whenever it becomes due."""

    def __init__(
        self,
        runner: ScheduledRunner,
        *,
        poll_interval: float = 300.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.runner = runner
        self.poll_interval = max(1.0, float(poll_interval))
        self.log = logger or log
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="sora-scheduled",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=5.0)
        self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                now = _as_utc(self.runner.clock())
                due = self.runner.next_due(now)
                delay = max(0.0, (due - now).total_seconds())
                if delay <= 0:
                    outcome = self.runner.tick()
                    # Another process may hold the lock or just ran; retry after
                    # a while instead of spinning.
                    if not outcome.ran and self._stop.wait(
                        min(self.poll_interval, 60.0)
                    ):
                        return
                    continue
                if self._stop.wait(min(delay, self.poll_interval)):
                    return
            except Exception as exc:  # noqa: BLE001 - keep the scheduler alive
                self.log.warning("scheduled scheduler error: %s", exc)
                if self._stop.wait(self.poll_interval):
                    return


def _final_text(result: RunResult) -> str:
    text = str(getattr(result, "final_answer", "") or "").strip()
    if text:
        return text
    for step in reversed(getattr(result, "steps", None) or []):
        candidate = str(getattr(getattr(step, "turn", None), "text", "") or "")
        if candidate.strip():
            return candidate.strip()
    return ""


def _clean_message(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    lines = [
        line
        for line in cleaned.splitlines()
        if not line.lstrip().upper().startswith("ACTION:")
    ]
    cleaned = "\n".join(lines).strip()
    if len(cleaned) > MAX_MESSAGE_CHARS:
        cleaned = cleaned[:MAX_MESSAGE_CHARS].rstrip() + "…"
    return cleaned


def _usage_dict(metrics: Any) -> dict[str, int]:
    return {
        "prompt_tokens": int(getattr(metrics, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(metrics, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(metrics, "total_tokens", 0) or 0),
        "cached_tokens": int(getattr(metrics, "cached_tokens", 0) or 0),
        "reasoning_tokens": int(getattr(metrics, "reasoning_tokens", 0) or 0),
        "provider_calls": int(getattr(metrics, "provider_calls", 0) or 0),
    }


def _merge_usage(first: dict[str, int], second: dict[str, int]) -> dict[str, int]:
    keys = set(first) | set(second)
    return {key: int(first.get(key, 0)) + int(second.get(key, 0)) for key in keys}


def _merge_state(
    previous: ScheduledState, outcome: TickOutcome, now: datetime
) -> ScheduledState:
    recent = list(previous.recent_notifications)
    last_message = previous.last_message
    if outcome.delivered and outcome.message:
        recent.append(outcome.message)
        recent = recent[-RECENT_LIMIT:]
        last_message = outcome.message
    return ScheduledState(
        last_attempt_at=_iso(now),
        last_decision=outcome.decision,
        last_message=last_message,
        recent_notifications=recent,
        last_error=outcome.error,
        usage=dict(outcome.usage or previous.usage),
    )
