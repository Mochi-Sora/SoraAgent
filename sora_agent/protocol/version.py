"""Protocol version constants.

v2 is the canonical protocol. The v1 frames remain for compatibility; they are
deprecated as of SoraAgent 0.4.3 and scheduled for removal in 0.5.0.
"""

from __future__ import annotations

PROTOCOL_VERSION = 1
PROTOCOL_VERSION_V1 = 1
PROTOCOL_VERSION_V2 = 2
LATEST_PROTOCOL_VERSION = PROTOCOL_VERSION_V2
SUPPORTED_VERSIONS = (PROTOCOL_VERSION_V1, PROTOCOL_VERSION_V2)

V1_DEPRECATED_SINCE = "0.4.3"
V1_REMOVAL_VERSION = "0.5.0"

__all__ = [
    "LATEST_PROTOCOL_VERSION",
    "PROTOCOL_VERSION",
    "PROTOCOL_VERSION_V1",
    "PROTOCOL_VERSION_V2",
    "SUPPORTED_VERSIONS",
    "V1_DEPRECATED_SINCE",
    "V1_REMOVAL_VERSION",
]
