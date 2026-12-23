"""Context-local session key shared by tools and channel handlers.

Tools such as ``todo_list`` and ``process_manage`` are registered once on a
shared registry.  They read the active session key from this context variable so
one gateway process does not mix state between conversations.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token

_SESSION_KEY: ContextVar[str] = ContextVar("sora_agent_session_key", default="default")


def current_session_key() -> str:
    return _SESSION_KEY.get() or "default"


@contextmanager
def use_session_key(key: str | None) -> Iterator[None]:
    token: Token[str] = _SESSION_KEY.set(str(key or "default"))
    try:
        yield
    finally:
        _SESSION_KEY.reset(token)
