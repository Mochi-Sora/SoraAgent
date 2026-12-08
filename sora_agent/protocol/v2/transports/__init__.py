"""Transports for Sora Protocol v2.

Import the concrete transport modules directly so the WebSocket transport
remains optional:

    from sora_agent.protocol.v2.transports.stdio import serve_stdio
    from sora_agent.protocol.v2.transports.unix import serve_unix
    from sora_agent.protocol.v2.transports.websocket import serve_websocket
"""

__all__: list[str] = []
