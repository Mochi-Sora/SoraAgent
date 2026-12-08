"""Protocol version constants.

Phase 1 keeps the core speaking v1. Phase 2 adds v2 negotiation and the
version range machinery.
"""

from __future__ import annotations

PROTOCOL_VERSION = 1
PROTOCOL_VERSION_V1 = 1
PROTOCOL_VERSION_V2 = 2
LATEST_PROTOCOL_VERSION = PROTOCOL_VERSION_V2
SUPPORTED_VERSIONS = (PROTOCOL_VERSION_V1, PROTOCOL_VERSION_V2)

__all__ = [
    "LATEST_PROTOCOL_VERSION",
    "PROTOCOL_VERSION",
    "PROTOCOL_VERSION_V1",
    "PROTOCOL_VERSION_V2",
    "SUPPORTED_VERSIONS",
]
