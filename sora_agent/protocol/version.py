"""Protocol version constants.

Sora Protocol v2 is the only supported protocol. v1 was removed in SoraAgent
0.4.4 after its deprecation window.
"""

from __future__ import annotations

PROTOCOL_VERSION = 2
PROTOCOL_VERSION_V2 = 2
LATEST_PROTOCOL_VERSION = PROTOCOL_VERSION_V2
SUPPORTED_VERSIONS = (PROTOCOL_VERSION_V2,)

__all__ = [
    "LATEST_PROTOCOL_VERSION",
    "PROTOCOL_VERSION",
    "PROTOCOL_VERSION_V2",
    "SUPPORTED_VERSIONS",
]
