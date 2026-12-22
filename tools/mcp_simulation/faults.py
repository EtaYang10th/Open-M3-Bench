"""Opt-in deterministic fault injection used by tests and recovery studies."""

from __future__ import annotations

import os
from typing import Optional


def injected_failure_mode(qualified_name: str) -> Optional[str]:
    """Return the requested injected failure mode for a qualified tool.

    ``M3_MCP_INJECT_FAILURE`` accepts ``server/tool`` names separated by
    commas, or ``all``.  ``M3_MCP_INJECT_FAILURE_MODE`` is currently used for
    diagnostics and defaults to ``exception``.  Injection is disabled unless a
    name is explicitly configured.
    """

    selected = os.environ.get("M3_MCP_INJECT_FAILURE", "").strip()
    if not selected:
        return None
    names = {item.strip() for item in selected.split(",") if item.strip()}
    if "all" not in names and qualified_name not in names:
        return None
    return os.environ.get("M3_MCP_INJECT_FAILURE_MODE", "exception").strip().lower() or "exception"
