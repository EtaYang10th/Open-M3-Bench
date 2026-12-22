"""Backward-compatible import path for the MCP simulation runtime.

New code belongs under :mod:`tools.mcp_simulation`.  This module intentionally
keeps the old public names because benchmark scripts and recorded experiments
import them directly.
"""

from tools.mcp_simulation import (  # noqa: F401
    cache_store,
    get_fallback_tools,
    looks_like_error,
    mark_inline,
    mcp_result_is_error,
    mock_enabled,
    sim_enabled,
    try_fallback,
)

__all__ = [
    "cache_store",
    "get_fallback_tools",
    "looks_like_error",
    "mark_inline",
    "mcp_result_is_error",
    "mock_enabled",
    "sim_enabled",
    "try_fallback",
]
