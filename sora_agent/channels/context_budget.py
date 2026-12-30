"""Context-window and attachment budgeting for channel chat handlers.

Kept separate from :class:`ChatHandler` so the budget rules are easy to read
and test: what counts as fixed prompt text, how history is trimmed, and how
attachment context is capped.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from ..clock import clock_section
from ..context import trim_messages
from ..providers import Message

log = logging.getLogger(__name__)

ATTACHMENT_DISABLED_TEXT = (
    "## Attached files (dynamic)\n\n"
    "File understanding is disabled in this deployment, so the "
    "attachments are not available."
)


def dynamic_prompt_texts(
    identity: Any,
    state_manager: Callable[[], Any] | None,
    goal: str,
    *,
    clock_enabled: bool,
) -> tuple[str, ...]:
    """Prompt text injected by the identity/state/clock wrappers.

    The context budget has to count these fixed additions too; otherwise a
    large USER.md/SOUL.md or state document can push the request past the
    model's context window even after history has been trimmed.
    """
    extras: list[str] = []
    if identity is not None:
        try:
            section = str(identity.prompt_section() or "")
        except Exception as exc:  # noqa: BLE001 - identity fails open
            log.debug("identity prompt section unavailable: %s", exc)
            section = ""
        if section:
            extras.append(section)
    if state_manager is not None:
        manager = state_manager()
        if manager is not None:
            try:
                current = manager.ensure(goal)
                extras.append(manager.prompt_section(current))
            except Exception as exc:  # noqa: BLE001 - state is optional
                log.debug("state prompt section unavailable: %s", exc)
    if clock_enabled:
        try:
            extras.append(clock_section())
        except Exception as exc:  # noqa: BLE001 - clock fails open
            log.debug("clock section unavailable: %s", exc)
    return tuple(extras)


def fit_context(
    history: list[Message],
    inbound_content: str,
    system_prompt: str,
    *,
    context_window: int | None,
    max_turns: int,
    extra_fixed: tuple[str, ...] = (),
) -> list[Message]:
    """Trim persisted history to the configured turn and token budgets."""
    limit = max_turns * 2
    if limit and len(history) > limit:
        history = history[-limit:]
    if context_window is None:
        return list(history)
    return trim_messages(
        history,
        context_window,
        fixed_texts=(system_prompt, inbound_content, *extra_fixed),
    )


def build_attachment_context(
    attachments: Any,
    understander: Any,
    context_window: int | None,
) -> str:
    """Understand attachments and cap the result for the context window."""
    if understander is None:
        return ATTACHMENT_DISABLED_TEXT
    try:
        context = str(understander.understand(attachments))
    except Exception as exc:  # noqa: BLE001 - never fail a chat turn
        log.warning("attachment understanding failed: %s", exc)
        context = (
            "## Attached files (dynamic)\n\n"
            f"The attachments could not be read: {exc}"
        )
    return fit_attachment_context(context, context_window)


def fit_attachment_context(context: str, context_window: int | None) -> str:
    if context_window is None or not context:
        return context
    limit = max(1_000, int(context_window * 0.5 * 4))
    if len(context) <= limit:
        return context
    return (
        context[:limit]
        + "\n\n[... attachment context truncated to fit the context window ...]"
    )
