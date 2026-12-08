"""Protocol version constants.

Phase 1 keeps the core speaking v1. Phase 2 adds v2 negotiation and the
version range machinery.
"""

from __future__ import annotations

PROTOCOL_VERSION = 1
SUPPORTED_VERSIONS = (PROTOCOL_VERSION,)

__all__ = ["PROTOCOL_VERSION", "SUPPORTED_VERSIONS"]
