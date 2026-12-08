"""Authentication constants.

Scoped device tokens arrive in Phase 2. Phase 1 keeps the v1 loopback marker
so the bridge can continue to identify trusted local connections.
"""

from __future__ import annotations

TRUSTED_LOOPBACK_DEVICE = "loopback"

__all__ = ["TRUSTED_LOOPBACK_DEVICE"]
