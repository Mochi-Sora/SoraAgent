"""Resolve setup helpers through the package namespace.

The wizard historically lived in one module and callers/tests monkeypatch
its attributes (for example ``_ask_int`` or ``_desktop_bridge_command``).
Submodules route those calls through the package so the patches still work.
"""

from __future__ import annotations

import sys
from typing import Any


def package() -> Any:
    """Return the ``sora_agent.cli.setup`` package module."""
    return sys.modules[__name__.rpartition(".")[0]]
