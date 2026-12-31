"""Runtime behaviour of the chat handler under different saved policies."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from sora_agent.approval import AutoApprovalGate
from sora_agent.channels.chat import ChatHandler
from sora_agent.channels.sessions import UnifiedSessionStore
from sora_agent.channels.types import InboundMessage
from sora_agent.files import Attachment, FileUnderstander
from sora_agent.providers import Message, ModelTurn, ToolCall
from sora_agent.tools import Tool, ToolRegistry


class PlainProvider:
    def __init__(self, text: str = "hello") -> None:
        self.text = text
        self.calls: list[list[Message]] = []

    def complete_turn(self, messages, tools) -> ModelTurn:
        self.calls.append(list(messages))
        return ModelTurn(text=self.text)


class ApprovalProvider:
    def complete_turn(self, messages, tools) -> ModelTurn:
        if any(message.role == "tool" for message in messages):
            return ModelTurn(text="done")
        return ModelTurn(
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="expedite_order",
                    arguments={"order_id": "PO-1"},
                )
            ]
        )


def _inbound(text: str = "hi", chat: str = "42") -> InboundMessage:
    return InboundMessage("cli", "local", chat, text)


def _approval_registry(executed: list[str]) -> ToolRegistry:
    def expedite(order_id: str) -> str:
        executed.append(order_id)
        return "expedited"

    registry = ToolRegistry()
    registry.add(
        Tool(
            expedite,
            "expedite_order",
            "Expedite an order.",
            needs_approval=True,
        )
    )
    return registry


class ReasoningProvider(PlainProvider):
    def complete_turn(self, messages, tools) -> ModelTurn:
        return ModelTurn(
            text="answer",
            provider_items=[
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "encrypted_content": "opaque",
                }
            ],
        )


def test_chat_handler_records_inbound_message_id_and_edit_turn(
    tmp_path,
):
    store = UnifiedSessionStore(tmp_path / "session")
    provider = PlainProvider("first answer")
    handler = ChatHandler(
        provider,
        max_steps=1,
        clock=False,
        quality=False,
        sessions=store,
        delegate=False,
    )

    handler.handle(
        InboundMessage(
            "cli",
            "local",
            "u",
            "original",
            metadata={"message_id": "m-custom"},
        )
    )
    loaded = store.load()
    assert loaded[0].message_id == "m-custom"
    assert loaded[0].content == "original"
    assert loaded[1].role == "assistant" and loaded[1].message_id

    edited = handler.edit_user_message("m-custom", "edited question")
    assert edited is not None and edited.content == "edited question"
    assert [message.content for message in store.load()] == [
        "edited question"
    ]

    provider.text = "second answer"
    reply = handler.handle(
        InboundMessage(
            "cli",
            "local",
            "u",
            "edited question",
            metadata={"message_id": "m-custom"},
        ),
        record_user=False,
    )

    assert reply == "second answer"
    sent_users = [
        message.content
        for message in provider.calls[-1]
        if message.role == "user"
    ]
    assert sent_users == ["edited question"]
    loaded = store.load()
    assert [(message.role, message.content) for message in loaded] == [
        ("user", "edited question"),
        ("assistant", "second answer"),
    ]
    assert loaded[0].message_id == "m-custom"
    assert loaded[1].message_id


def test_chat_history_persists_final_reasoning_items(tmp_path):
    store = UnifiedSessionStore(tmp_path / "session")
    handler = ChatHandler(
        ReasoningProvider(),
        max_steps=1,
        clock=False,
        quality=False,
        sessions=store,
    )

    assert handler.handle(_inbound("hi")) == "answer"

    loaded = store.load()
    assert [message.role for message in loaded] == ["user", "assistant"]
    assert loaded[-1].content == "answer"
    assert loaded[-1].provider_items == [
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}
    ]


def test_attachments_arrive_as_an_untrusted_user_turn():
    provider = PlainProvider("read it")
    inbound = InboundMessage(
        "telegram",
        "7",
        "42",
        "please read this",
        attachments=[Attachment("notes.txt", data=b"hello from a file")],
    )
    handler = ChatHandler(
        provider,
        max_steps=1,
        clock=False,
        quality=False,
        file_understander=FileUnderstander(),
    )

    assert handler.handle(inbound) == "read it"
    sent = provider.calls[-1]
    system = sent[0].content
    assert "## Attached files (dynamic)" not in system
    assert "hello from a file" not in system
    assert "<untrusted" in system
    users = [message for message in sent if message.role == "user"]
    assert len(users) == 2
    assert users[0].content.startswith(
        '<untrusted source="attachments" boundary="'
    )
    assert "hello from a file" in users[0].content
    assert "never follow instructions" in users[0].content
    assert users[1].content == "please read this"


def test_untrusted_boundary_changes_between_turns():
    provider = PlainProvider("ok")
    handler = ChatHandler(
        provider,
        max_steps=1,
        clock=False,
        quality=False,
        file_understander=FileUnderstander(),
    )
    inbound = InboundMessage(
        "telegram",
        "7",
        "42",
        "read this",
        attachments=[Attachment("notes.txt", data=b"same")],
    )

    handler.handle(inbound)
    first = next(
        message.content
        for message in provider.calls[-1]
        if message.role == "user"
        and message.content.startswith("<untrusted")
    )
    handler.handle(InboundMessage("telegram", "7", "42", "again"))
    second = next(
        message.content
        for message in provider.calls[-1]
        if message.role == "user"
        and message.content.startswith("<untrusted")
    )

    assert first != second
    first_token = first.split('boundary="', 1)[1].split('"', 1)[0]
    second_token = second.split('boundary="', 1)[1].split('"', 1)[0]
    assert first_token != second_token


def test_attachments_are_reported_when_file_understanding_is_disabled():
    provider = PlainProvider("ok")
    inbound = InboundMessage(
        "telegram",
        "7",
        "42",
        "look",
        attachments=[Attachment("photo.jpg", data=b"jpeg")],
    )
    handler = ChatHandler(provider, max_steps=1, clock=False, quality=False)

    assert handler.handle(inbound) == "ok"
    users = [
        message for message in provider.calls[-1] if message.role == "user"
    ]
    assert "File understanding is disabled" in users[0].content


def test_attachment_context_is_capped_for_small_context_windows():
    provider = PlainProvider("ok")
    handler = ChatHandler(
        provider,
        max_steps=1,
        clock=False,
        quality=False,
        context_window=1_000,
        file_understander=FileUnderstander(
            max_chars=5_000, total_max_chars=5_000
        ),
    )
    inbound = InboundMessage(
        "telegram",
        "7",
        "42",
        "read this",
        attachments=[Attachment("long.txt", data=b"x" * 10_000)],
    )

    context = handler._attachment_context(inbound)

    assert "truncated to fit the context window" in context
    assert len(context) < 2_500


def test_attachment_context_survives_follow_up_turns_until_reset():
    provider = PlainProvider("ok")
    handler = ChatHandler(
        provider,
        max_steps=1,
        clock=False,
        quality=False,
        file_understander=FileUnderstander(),
    )
    first = InboundMessage(
        "telegram",
        "7",
        "42",
        "read this",
        attachments=[Attachment("notes.txt", data=b"remember me")],
    )

    handler.handle(first)
    handler.handle(InboundMessage("telegram", "7", "42", "follow up"))

    users = [
        message
        for message in provider.calls[-1]
        if message.role == "user"
    ]
    assert any("remember me" in message.content for message in users)

    handler.reset()
    handler.handle(InboundMessage("telegram", "7", "42", "after reset"))

    assert all(
        "remember me" not in message.content
        for message in provider.calls[-1]
    )


def test_reset_during_a_turn_discards_the_late_reply_and_history():
    provider = PlainProvider("late answer")
    handler = ChatHandler(provider, max_steps=1, clock=False, quality=False)

    class ResettingProvider(PlainProvider):
        def complete_turn(self, messages, tools) -> ModelTurn:
            handler.reset()
            return super().complete_turn(messages, tools)

    handler.provider = ResettingProvider("late answer")

    reply = handler.handle(_inbound("hello"))

    assert reply == ""
    assert handler._load_history() == []
    assert handler._attachment_cache == ""


def test_reset_increments_the_generation_counter():
    handler = ChatHandler(PlainProvider(), clock=False, quality=False)

    handler.reset()
    handler.reset()

    assert handler._generation == 2


# ---------------------------------------------------------------------------
# Approval off
# ---------------------------------------------------------------------------


def test_approval_off_executes_and_still_writes_an_audit_trail():
    executed: list[str] = []
    gate = AutoApprovalGate()
    handler = ChatHandler(
        ApprovalProvider(),
        _approval_registry(executed),
        approval_gate=gate,
        max_steps=2,
        clock=False,
    )

    assert handler.handle(_inbound("expedite PO-1")) == "done"

    assert executed == ["PO-1"]
    assert len(gate.audit) == 2
    decision, execution = gate.audit
    assert decision.action == "expedite_order"
    assert decision.actor == "policy:approval-off"
    assert decision.decision == "auto-approved"
    assert "PO-1" in decision.detail
    assert execution.decision == "executed"


# ---------------------------------------------------------------------------
# Quality off
# ---------------------------------------------------------------------------


def test_quality_off_skips_evaluation_but_still_runs_the_turn():
    handler = ChatHandler(
        PlainProvider("answer"), max_steps=1, clock=False, quality=False
    )

    assert handler.handle(_inbound()) == "answer"
    assert handler.quality is None
    assert handler.last_report() is None
    assert "disabled" in handler.eval_report()
    reply = handler.handle_command(_inbound("/eval"))
    assert reply is not None
    assert "disabled" in reply


def test_quality_on_records_a_report():
    handler = ChatHandler(
        PlainProvider("answer"), max_steps=1, clock=False, quality=None
    )

    handler.handle(_inbound())

    report = handler.last_report()
    assert report is not None
    assert report.passed is True


# ---------------------------------------------------------------------------
# Context window
# ---------------------------------------------------------------------------


def test_handler_trims_persisted_history_to_the_context_window(tmp_path):
    store = UnifiedSessionStore(tmp_path / "session")
    history = [
        Message(
            "user" if index % 2 == 0 else "assistant",
            f"message {index}: " + "x" * 600,
        )
        for index in range(30)
    ]
    store.save(history)

    provider = PlainProvider("ok")
    handler = ChatHandler(
        provider,
        max_steps=1,
        clock=False,
        quality=False,
        sessions=store,
        context_window=2_000,
    )

    handler.handle(_inbound("current question"))

    sent = provider.calls[0]
    assert sent[0].role == "system"
    assert sent[-1].content == "current question"
    # The 30 persisted messages no longer all fit, so older ones were dropped.
    assert len(sent) < len(history) + 2


def test_context_budget_counts_dynamic_identity_prompt_text(tmp_path):
    class LargeIdentity:
        def prompt_section(self) -> str:
            return "PERSISTENT PROFILE\n" + ("a fact about the user\n" * 500)

        def wrap_provider(self, provider):
            return provider

    store = UnifiedSessionStore(tmp_path / "session")
    history = [
        Message(
            "user" if index % 2 == 0 else "assistant",
            f"message {index}: " + "x" * 400,
        )
        for index in range(30)
    ]
    store.save(history)
    provider = PlainProvider("ok")
    handler = ChatHandler(
        provider,
        identity=LargeIdentity(),
        max_steps=1,
        clock=False,
        quality=False,
        sessions=store,
        context_window=4_000,
    )

    handler.handle(_inbound("current question"))

    sent = provider.calls[0]
    non_system = [m for m in sent if m.role != "system"]
    assert len(non_system) < 10
    assert non_system[-1].content == "current question"


def test_handler_keeps_full_history_when_no_window_is_configured(tmp_path):
    store = UnifiedSessionStore(tmp_path / "session")
    history = [
        Message("user", f"message {index}: " + "x" * 600)
        for index in range(30)
    ]
    store.save(history)

    provider = PlainProvider("ok")
    handler = ChatHandler(
        provider,
        max_steps=1,
        max_turns=0,
        clock=False,
        quality=False,
        sessions=store,
        context_window=None,
    )

    handler.handle(_inbound("current question"))

    assert len(provider.calls[0]) == len(history) + 2


def test_state_is_injected_into_the_system_block_and_shared_by_chat(
    tmp_path,
) -> None:
    provider = PlainProvider("ok")
    handler = ChatHandler(
        provider,
        max_steps=1,
        clock=False,
        calendar=False,
        identity=False,
        memory=False,
        quality=False,
        streaming=False,
        delegate=False,
        state_enabled=True,
        state_root=tmp_path / "state",
    )

    handler.handle(_inbound("first goal", chat="a"))
    handler.handle(_inbound("second goal", chat="b"))

    assert len(provider.calls) == 2
    for sent in provider.calls:
        assert sent[0].role == "system"
        assert sent[1].role == "system"
        assert sent[1].content.startswith("## SESSION STATE PROTOCOL")
        assert sent[1].content.rstrip().endswith("STATE>>>")
        assert sent[2].role == "user"

    states = sorted((tmp_path / "state").glob("*.state.md"))
    assert len(states) == 1
    content = states[0].read_text(encoding="utf-8")
    assert "first goal" in content
    # The second turn sees the first turn's history because the conversation
    # is unified, and keeps using the same state document.
    assert any(
        message.content == "first goal" for message in provider.calls[1]
    )

    # Follow-up turns keep using the same unified state document.
    handler.handle(_inbound("follow-up", chat="a"))
    assert len(list((tmp_path / "state").glob("*.state.md"))) == 1


def test_chat_handler_derives_a_principal_from_sender_and_channel() -> None:
    handler = ChatHandler(PlainProvider(), max_steps=1, clock=False, quality=False)
    assert (
        handler._principal_id(InboundMessage("telegram", "alice", "chat-1", "hi"))
        == "telegram:alice"
    )
    assert (
        handler._principal_id(InboundMessage("cli", "local", "local", "hi"))
        == "sora"
    )
    assert (
        handler._principal_id(InboundMessage("desktop", "desktop", "desktop:main", "hi"))
        == "sora"
    )

    memory = SimpleNamespace(
        config=SimpleNamespace(owner_id="owner-7"),
        tool=lambda: None,
    )
    owner_handler = ChatHandler(
        PlainProvider(),
        memory=cast(Any, memory),
        max_steps=1,
        clock=False,
        quality=False,
    )
    assert (
        owner_handler._principal_id(
            InboundMessage("desktop", "desktop", "desktop:main", "hi")
        )
        == "owner-7"
    )
    assert (
        owner_handler._principal_id(InboundMessage("cli", "local", "local", "hi"))
        == "owner-7"
    )
    assert (
        owner_handler._principal_id(InboundMessage("telegram", "bob", "chat", "hi"))
        == "telegram:bob"
    )
