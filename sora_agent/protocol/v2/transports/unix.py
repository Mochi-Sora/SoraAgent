"""Newline-delimited JSON over a Unix-domain socket."""

from __future__ import annotations

import asyncio
import contextlib
import os
from typing import Any

from ..envelope import encode_frame
from ..errors import CLOSE_HELLO_TIMEOUT, CLOSE_TOO_LARGE
from ..server import ProtocolServer
from ._common import hello_timeout_seconds, max_frame_bytes


async def serve_unix(
    server: ProtocolServer,
    path: str,
    *,
    loopback: bool = False,
) -> None:
    """Serve v2 frames on a Unix-domain socket until cancelled."""
    if os.path.exists(path):
        os.unlink(path)

    frame_limit = max_frame_bytes(server)
    timeout = hello_timeout_seconds(server)

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        session = server.new_session(remote=path, loopback=loopback)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None

        async def send_frames(frames: list[dict[str, Any]]) -> None:
            async with session.flush_lock:
                for frame in frames:
                    writer.write((encode_frame(frame) + "\n").encode("utf-8"))
                await writer.drain()

        async def pump() -> None:
            while True:
                await session.wakeup.wait()
                session.wakeup.clear()
                await send_frames(session.drain())

        pump_task = asyncio.create_task(pump())
        try:
            while session.close_code is None:
                try:
                    if not session.hello_received and deadline is not None:
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            session.close_code = CLOSE_HELLO_TIMEOUT
                            break
                        line = await asyncio.wait_for(
                            reader.readline(), timeout=remaining
                        )
                    else:
                        line = await reader.readline()
                except TimeoutError:
                    session.close_code = CLOSE_HELLO_TIMEOUT
                    break
                except (ValueError, asyncio.LimitOverrunError):
                    session.close_code = CLOSE_TOO_LARGE
                    break
                if not line:
                    break
                payload = line.rstrip(b"\r\n")
                limit = session.limits.max_frame_bytes
                if limit > 0 and len(payload) > limit:
                    session.close_code = CLOSE_TOO_LARGE
                    break
                frames = await server.process(session, payload.decode("utf-8"))
                await send_frames(frames)
                if session.close_code is not None:
                    break
        finally:
            pump_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pump_task
            server.close_session(session)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    server_obj = await asyncio.start_unix_server(
        handle, path=path, limit=frame_limit + 2
    )
    os.chmod(path, 0o600)
    try:
        async with server_obj:
            await server_obj.serve_forever()
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


__all__ = ["serve_unix"]
