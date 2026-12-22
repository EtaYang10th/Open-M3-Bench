"""Shared runtime for simulated and replayed MCP tool responses.

The package keeps all simulation policy in one place.  The historical modules
``tools.mock_fallback`` and ``tools.llm_simulator`` remain as compatibility
shims for scripts and saved experiments that import those paths.
"""

from .errors import looks_like_error, mcp_result_is_error
from .faults import injected_failure_mode
from .runtime import (
    cache_store,
    get_fallback_tools,
    mark_inline,
    mock_enabled,
    sim_enabled,
    try_fallback,
)
from .simulator import simulate

__all__ = [
    "cache_store",
    "get_fallback_tools",
    "injected_failure_mode",
    "looks_like_error",
    "mark_inline",
    "mcp_result_is_error",
    "mock_enabled",
    "sim_enabled",
    "simulate",
    "try_fallback",
]
