"""Tests for the hidden Scheduled check-in feature."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sora_agent.channels.sessions import UnifiedSessionStore
from sora_agent.memory.config import MemoryConfig
from sora_agent.memory.hook import MemoryHook
from sora_agent.providers import Message, ModelTurn
from sora_agent.scheduled import (
    SCHEDULED_QUESTION,
    ScheduledRunner,
    ScheduledScheduler,
    ScheduledSettings,
    ScheduledState,
    ScheduledStateStore,
    parse_decision,
    restricted_registry,
)
from sora_agent.tools import Tool, ToolRegistry

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)


class MutableClock:
    def __init__(self, moment: datetime = NOW) -> None:
        self.now = moment

    def __call__(self) -> datetime:
        return self.now


class ScriptedProvider:
    def __init__(self, turns: list[ModelTurn]) -> None:
        self.turns = list(turns)
        self.calls: list[tuple[list[Message], list[str]]] = []

    def complete_turn(self, messages, tools) -> ModelTurn:
        self.calls.append(
            (list(messages), [str(getattr(tool, "name", "")) for tool in tools])
        )
        return self.turns.pop(0)


class BoomProvider:
    def complete_turn(self, messages, tools) -> ModelTurn:
        raise RuntimeError("model exploded")


class FakeMemory:
    def __init__(self) -> None:
        self.delivered: list[dict[str, Any]] = []

    def remember_delivered(
        self, text, *, session_id=None, user_id=None
    ) -> None:
        self.delivered.append(
            {"text": text, "session_id": session_id, "user_id": user_id}
        )


def _tool(
    name: str, *, read_only: bool = True, needs_approval: bool = False
) -> Tool:
    def fn(query: str = "") -> str:
        return f"{name}:{query or 'ok'}"

    return Tool(
        fn,
        name,
        f"{name} tool",
        read_only=read_only,
        needs_approval=needs_approval,
    )


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.add(_tool("calendar_list"))
    registry.add(_tool("memory_recall"))
    registry.add(_tool("calendar_add_event", needs_approval=True))
    registry.add(_tool("write_file", needs_approval=True))
    return registry


def _runner(
    tmp_path: Path,
    provider: Any,
    *,
    tools: Any = None,
    sessions: Any = None,
    memory: Any = None,
    deliver: Any = None,
    clock: Any = None,
    allowlist: tuple[str, ...] = ("calendar_list", "memory_recall"),
    interval_hours: float = 3.0,
    state_root: Path | None = None,
) -> tuple[ScheduledRunner, ScheduledStateStore]:
    store = ScheduledStateStore(state_root or tmp_path / "scheduled")
    runner = ScheduledRunner(
        provider,
        tools if tools is not None else _registry(),
        sessions=sessions,
        memory=memory,
        config=ScheduledSettings(
            enabled=True, interval_hours=interval_hours, tools=allowlist
        ),
        interval_hours=interval_hours,
        state_store=store,
        clock=clock or MutableClock(),
        deliver=deliver,
        provider_retries=0,
    )
    return runner, store


def test_parse_decision_is_strict() -> None:
    assert parse_decision("YES") == "yes"
    assert parse_decision("  yes.") == "yes"
    assert parse_decision("Yes, there is something.") == "yes"
    assert parse_decision("no") == "no"
    assert parse_decision("NO WAY") == "no"
    assert parse_decision("yesterday") == "unclear"
    assert parse_decision("maybe later") == "unclear"
    assert parse_decision("") == "unclear"


def test_restricted_registry_keeps_only_allowlisted_read_only_tools() -> None:
    registry = restricted_registry(_registry(), ("calendar_list", "write_file"))

    names = [tool.name for tool in registry.all()]
    assert names == ["calendar_list"]


def test_no_decision_is_completely_silent(tmp_path: Path) -> None:
    sessions = UnifiedSessionStore(tmp_path / "session")
    memory = FakeMemory()
    delivered: list[str] = []
    provider = ScriptedProvider([ModelTurn(text="NO")])
    runner, store = _runner(
        tmp_path,
        provider,
        sessions=sessions,
        memory=memory,
        deliver=delivered.append,
    )

    outcome = runner.tick(force=True)

    assert outcome.ran is True
    assert outcome.decision == "no"
    assert outcome.delivered is False
    assert outcome.message == ""
    assert not sessions.path().exists()
    assert memory.delivered == []
    assert delivered == []
    state = store.load()
    assert state.last_decision == "no"
    assert state.last_attempt_at
    assert state.recent_notifications == []


def test_yes_delivers_only_the_final_message(tmp_path: Path) -> None:
    sessions = UnifiedSessionStore(tmp_path / "session")
    memory = FakeMemory()
    delivered: list[str] = []
    provider = ScriptedProvider(
        [
            ModelTurn(text="YES"),
            ModelTurn(text="Your dentist appointment is in two hours."),
        ]
    )
    runner, store = _runner(
        tmp_path,
        provider,
        sessions=sessions,
        memory=memory,
        deliver=delivered.append,
    )

    outcome = runner.tick(force=True)

    assert outcome.decision == "yes"
    assert outcome.delivered is True
    message = "Your dentist appointment is in two hours."
    assert outcome.message == message
    loaded = sessions.load()
    assert [(item.role, item.content) for item in loaded] == [
        ("assistant", message)
    ]
    assert memory.delivered == [
        {
            "text": message,
            "session_id": "desktop:main",
            "user_id": None,
        }
    ]
    assert delivered == [message]
    state = store.load()
    assert state.last_decision == "yes"
    assert state.last_message == message
    assert state.recent_notifications == [message]
    assert state.usage.get("provider_calls", 0) == 2


def test_phase_two_reuses_phase_one_prefix_and_hides_tools(
    tmp_path: Path,
) -> None:
    provider = ScriptedProvider(
        [ModelTurn(text="YES"), ModelTurn(text="Ping.")]
    )
    runner, _store = _runner(tmp_path, provider)

    runner.tick(force=True)

    first_messages, first_tools = provider.calls[0]
    second_messages, second_tools = provider.calls[1]
    assert "calendar_list" in first_tools
    assert "memory_recall" in first_tools
    assert "calendar_add_event" not in first_tools
    assert "write_file" not in first_tools
    assert second_tools == ["find_tools"]
    assert second_messages[: len(first_messages)] == first_messages
    assert second_messages[-1].content.startswith("YES.")
    # The hidden question itself never contains the assistant's draft.
    assert any(
        SCHEDULED_QUESTION in message.content for message in first_messages
    )


def test_phase_two_empty_output_stays_silent(tmp_path: Path) -> None:
    sessions = UnifiedSessionStore(tmp_path / "session")
    memory = FakeMemory()
    delivered: list[str] = []
    provider = ScriptedProvider([ModelTurn(text="YES"), ModelTurn(text="   ")])
    runner, store = _runner(
        tmp_path,
        provider,
        sessions=sessions,
        memory=memory,
        deliver=delivered.append,
    )

    outcome = runner.tick(force=True)

    assert outcome.decision == "silent"
    assert outcome.delivered is False
    assert not sessions.path().exists()
    assert memory.delivered == []
    assert delivered == []
    assert store.load().last_decision == "silent"


def test_unclear_answer_stays_silent(tmp_path: Path) -> None:
    provider = ScriptedProvider([ModelTurn(text="Maybe?")])
    runner, store = _runner(tmp_path, provider)

    outcome = runner.tick(force=True)

    assert outcome.decision == "unclear"
    assert outcome.delivered is False
    assert store.load().recent_notifications == []


def test_schedule_waits_for_interval_and_catches_up_once(tmp_path: Path) -> None:
    clock = MutableClock(NOW)
    provider = ScriptedProvider(
        [ModelTurn(text="NO"), ModelTurn(text="NO"), ModelTurn(text="NO")]
    )
    runner, store = _runner(tmp_path, provider, clock=clock)

    # No previous attempt: the first run waits one full interval.
    assert runner.next_due(NOW) == NOW + timedelta(hours=3)
    first = runner.tick()
    assert first.ran is False
    assert first.decision == "not_due"

    # Downtime: one catch-up run happens, then the next window is a full interval.
    store.save(
        ScheduledState(
            last_attempt_at=(NOW - timedelta(hours=4)).isoformat()
        )
    )
    catch_up = runner.tick()
    assert catch_up.ran is True
    assert catch_up.decision == "no"
    assert store.load().last_attempt_at == NOW.isoformat()
    assert runner.tick().decision == "not_due"
    assert runner.next_due(NOW) == NOW + timedelta(hours=3)


def test_tick_lock_prevents_concurrent_runs(tmp_path: Path) -> None:
    provider = ScriptedProvider([ModelTurn(text="NO")])
    runner, store = _runner(tmp_path, provider)

    with store.tick_lock() as acquired:
        assert acquired is True
        outcome = runner.tick(force=True)

    assert outcome.ran is False
    assert outcome.decision == "skipped"
    assert provider.calls == []


def test_dry_run_has_no_side_effects(tmp_path: Path) -> None:
    sessions = UnifiedSessionStore(tmp_path / "session")
    memory = FakeMemory()
    delivered: list[str] = []
    provider = ScriptedProvider(
        [ModelTurn(text="YES"), ModelTurn(text="Draft message.")]
    )
    runner, store = _runner(
        tmp_path,
        provider,
        sessions=sessions,
        memory=memory,
        deliver=delivered.append,
    )

    outcome = runner.tick(force=True, dry_run=True)

    assert outcome.decision == "yes"
    assert outcome.message == "Draft message."
    assert outcome.delivered is False
    assert not store.state_path.exists()
    assert not sessions.path().exists()
    assert memory.delivered == []
    assert delivered == []


def test_provider_error_is_recorded_without_side_effects(tmp_path: Path) -> None:
    sessions = UnifiedSessionStore(tmp_path / "session")
    memory = FakeMemory()
    runner, store = _runner(
        tmp_path, BoomProvider(), sessions=sessions, memory=memory
    )

    outcome = runner.tick(force=True)

    assert outcome.decision == "error"
    assert "model exploded" in outcome.error
    state = store.load()
    assert state.last_decision == "error"
    assert "model exploded" in state.last_error
    assert state.last_attempt_at
    assert not sessions.path().exists()
    assert memory.delivered == []


def test_hidden_prompts_never_reach_daily_memory(tmp_path: Path) -> None:
    config = MemoryConfig(
        root=tmp_path / "memory-root", auto_download=False, dream_auto=False
    )
    hook = MemoryHook(
        config,
        wake=lambda _report: "no action",
        auto_dream=False,
    )
    try:
        no_provider = ScriptedProvider([ModelTurn(text="NO")])
        runner, _store = _runner(tmp_path, no_provider, memory=hook)
        runner.tick(force=True)
        assert hook.daily.count() == 0

        sessions = UnifiedSessionStore(tmp_path / "session")
        yes_provider = ScriptedProvider(
            [ModelTurn(text="YES"), ModelTurn(text="Time to drink water.")]
        )
        runner, _store = _runner(
            tmp_path,
            yes_provider,
            memory=hook,
            sessions=sessions,
            state_root=tmp_path / "scheduled-2",
        )
        outcome = runner.tick(force=True)
        assert outcome.delivered is True
        day = hook.daily.day_for()
        entries = hook.daily.read_day(day)
    finally:
        hook.close()

    assert len(entries) == 1
    assert entries[0]["role"] == "assistant"
    assert entries[0]["content"] == "Time to drink water."
    assert all(SCHEDULED_QUESTION not in entry["content"] for entry in entries)
    assert all("YES" != entry["content"].strip() for entry in entries)


def test_scheduler_thread_runs_a_due_check_in(tmp_path: Path) -> None:
    clock = MutableClock(NOW)
    provider = ScriptedProvider([ModelTurn(text="NO")])
    runner, store = _runner(tmp_path, provider, clock=clock)
    store.save(
        ScheduledState(
            last_attempt_at=(NOW - timedelta(hours=4)).isoformat()
        )
    )
    scheduler = ScheduledScheduler(runner, poll_interval=1.0)
    scheduler.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if store.load().last_attempt_at == NOW.isoformat():
                break
            time.sleep(0.02)
        assert scheduler.running is True
    finally:
        scheduler.close()
    assert scheduler.running is False
    assert store.load().last_decision == "no"
    assert len(provider.calls) == 1


def test_remember_delivered_records_only_the_message(tmp_path: Path) -> None:
    class RedactingIdentity:
        def redact_for_memory(self, text: str, source: str = "user") -> str:
            return str(text).replace("SECRET", "[redacted]")

    config = MemoryConfig(
        root=tmp_path / "memory-root", auto_download=False, dream_auto=False
    )
    hook = MemoryHook(
        config,
        wake=lambda _report: "no action",
        auto_dream=False,
    )
    try:
        hook.set_identity(RedactingIdentity())
        hook.remember_delivered(
            "Reminder: SECRET appointment at 3pm",
            session_id="desktop:main",
            user_id="alice",
        )
        day = hook.daily.day_for()
        entries = hook.daily.read_day(day)
    finally:
        hook.close()

    assert len(entries) == 1
    assert entries[0]["role"] == "assistant"
    assert entries[0]["content"] == "Reminder: [redacted] appointment at 3pm"
    assert entries[0]["session_id"] == "desktop:main"
    assert entries[0]["user_id"] == "alice"


def test_remember_delivered_ignores_disabled_memory(tmp_path: Path) -> None:
    config = MemoryConfig(
        root=tmp_path / "memory-root",
        enabled=False,
        auto_download=False,
        dream_auto=False,
    )
    hook = MemoryHook(
        config,
        wake=lambda _report: "no action",
        auto_dream=False,
    )
    try:
        hook.remember_delivered("hello")
        day = hook.daily.day_for()
        entries = hook.daily.read_day(day)
    finally:
        hook.close()

    assert entries == []
