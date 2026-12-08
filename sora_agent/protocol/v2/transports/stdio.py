"""Newline-delimited JSON over stdio."""

from __future__ import annotations

import asyncio
import sys
from typing import IO

from ..envelope import encode_frame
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
    try:
        while session.close_code is None:
            line = await asyncio.to_thread(reader.readline)
            if not line:
                break
            if not line.strip():
                continue
            frames = await server.process(session, line)
            for frame in frames:
                writer.write(encode_frame(frame) + "\n")
            writer.flush()
    finally:
        server.close_session(session)
    return session


__all__ = ["serve_stdio"]
