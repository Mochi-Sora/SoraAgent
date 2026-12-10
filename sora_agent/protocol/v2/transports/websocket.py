"""WebSocket transport for Sora Protocol v2.

This module imports ``websockets`` lazily so the protocol core and the local
transports stay dependency-free.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
from typing import Any

from ..envelope import encode_frame
from ..server import ProtocolServer


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in {"localhost", "ip6-localhost"}


def _remote(websocket: Any) -> str:
    address = getattr(websocket, "remote_address", None)
    if isinstance(address, tuple) and address:
        return str(address[0])
    return "websocket"


async def serve_websocket(
    server: ProtocolServer,
    host: str = "127.0.0.1",
    port: int = 18791,
) -> None:
    """Serve v2 frames over WebSocket until cancelled."""
    try:
        from websockets.asyncio.server import serve
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "WebSocket transport requires the 'protocol-websocket' extra"
        ) from exc

    loopback = _is_loopback(host)

    async def handle(websocket: Any) -> None:
        session = server.new_session(remote=_remote(websocket), loopback=loopback)

        async def send_frames(frames: list[dict[str, Any]]) -> None:
            async with session.flush_lock:
                for frame in frames:
                    await websocket.send(encode_frame(frame))

        async def pump() -> None:
            while True:
                await session.wakeup.wait()
                session.wakeup.clear()
                await send_frames(session.drain())

        pump_task = asyncio.create_task(pump())
        try:
            async for message in websocket:
                if not isinstance(message, str):
                    continue
                frames = await server.process(session, message)
                await send_frames(frames)
                if session.close_code is not None:
                    await websocket.close(session.close_code, "closed")
                    break
        finally:
            pump_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pump_task
            server.close_session(session)

    async with serve(handle, host, port):
        await asyncio.Future()


__all__ = ["serve_websocket"]
