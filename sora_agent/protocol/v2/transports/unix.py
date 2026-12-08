"""Newline-delimited JSON over a Unix-domain socket."""

from __future__ import annotations

import asyncio
import contextlib
import os

from ..envelope import encode_frame
from ..server import ProtocolServer


async def serve_unix(
    server: ProtocolServer,
    path: str,
    *,
    loopback: bool = False,
) -> None:
    """Serve v2 frames on a Unix-domain socket until cancelled."""
    if os.path.exists(path):
        os.unlink(path)

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        session = server.new_session(remote=path, loopback=loopback)
        try:
            while session.close_code is None:
                line = await reader.readline()
                if not line:
                    break
                frames = await server.process(session, line.decode("utf-8"))
                for frame in frames:
                    writer.write((encode_frame(frame) + "\n").encode("utf-8"))
                await writer.drain()
        finally:
            server.close_session(session)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    server_obj = await asyncio.start_unix_server(handle, path=path)
    os.chmod(path, 0o600)
    try:
        async with server_obj:
            await server_obj.serve_forever()
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


__all__ = ["serve_unix"]
