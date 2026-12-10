"""A small request/event registry shared by product adapters.

Phase 1 scaffolds the registry so the v2 server can dispatch through it. The
v1 bridge keeps its existing dispatch until the v2 core lands.
"""

from __future__ import annotations

from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Map a dotted request or event type to a handler."""

    def __init__(self, kind: str = "request") -> None:
        self._kind = kind
        self._handlers: dict[str, T] = {}

    def register(self, key: str, handler: T) -> None:
        """Register a handler, rejecting duplicates and blank keys."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{self._kind} type must be a non-empty string")
        if key in self._handlers:
            raise ValueError(f"duplicate {self._kind} handler: {key}")
        self._handlers[key] = handler

    def get(self, key: str) -> T | None:
        """Return the handler for ``key``, or ``None``."""
        return self._handlers.get(key)

    def require(self, key: str) -> T:
        """Return the handler for ``key`` or raise ``KeyError``."""
        try:
            return self._handlers[key]
        except KeyError:
            raise KeyError(f"unknown {self._kind} type: {key}") from None

    def dispatch(self, key: str, *args: Any, **kwargs: Any) -> Any:
        """Call the handler registered for ``key``."""
        return self.require(key)(*args, **kwargs)  # type: ignore[operator]

    def types(self) -> tuple[str, ...]:
        """Return the registered keys in insertion order."""
        return tuple(self._handlers)

    def unregister(self, key: str) -> T | None:
        """Remove and return the handler for ``key``, if any."""
        return self._handlers.pop(key, None)

    def __contains__(self, key: object) -> bool:
        return key in self._handlers

    def __len__(self) -> int:
        return len(self._handlers)


__all__ = ["Registry"]
