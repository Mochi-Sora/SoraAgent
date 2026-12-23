"""Newline-delimited JSON over stdio."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from typing import IO, Any

from ..envelope import encode_frame
from ..errors import CLOSE_TOO_LARGE
from ..server import ProtocolServer, Session


async def serve_stdio(
    server: ProtocolServer,
    *,
    session: Session | None = None,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
) -> Session:
    """Serve one stdio session.

    Frames are newline-delimited JSON on stdout; logs stay on stderr.
    """
    reader = stdin if stdin is not None else sys.stdin
    writer = stdout if stdout is not None else sys.stdout
    if session is None:
        session = server.new_session(remote="stdio", loopback=True)

    async def send_frames(frames: list[dict[str, Any]]) -> None:
        async with session.flush_lock:
            for frame in frames:
                writer.write(encode_frame(frame) + "\n")
            writer.flush()

    async def pump() -> None:
        while True:
            await session.wakeup.wait()
            session.wakeup.clear()
            await send_frames(session.drain())

    pump_task = asyncio.create_task(pump())
    try:
        while session.close_code is None:
            line = await asyncio.to_thread(reader.readline)
            if not line:
                break
            if not line.strip():
                continue
            payload = line.rstrip("\r\n")
            limit = session.limits.max_frame_bytes
            if limit > 0 and len(payload.encode("utf-8")) > limit:
                session.close_code = CLOSE_TOO_LARGE
                break
            frames = await server.process(session, payload)
            await send_frames(frames)
            if session.close_code is not None:
                break
    finally:
        pump_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pump_task
        server.close_session(session)
    return session


__all__ = ["serve_stdio"]
