"""Shared transport limit helpers for Sora Protocol v2."""

from __future__ import annotations

from ..server import ProtocolServer


def max_frame_bytes(server: ProtocolServer) -> int:
    """Largest configured frame size, including product profile overrides."""
    limits = [max(1, int(server.limits.max_frame_bytes))]
    for profile in server.products.values():
        if profile.limits is not None:
            limits.append(max(1, int(profile.limits.max_frame_bytes)))
    return max(limits)


def hello_timeout_seconds(server: ProtocolServer) -> float | None:
    """Handshake timeout before the product profile is known."""
    timeout_ms = server.limits.hello_timeout_ms
    if timeout_ms <= 0:
        return None
    return timeout_ms / 1000.0


__all__ = ["hello_timeout_seconds", "max_frame_bytes"]
