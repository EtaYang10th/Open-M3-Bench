"""Backward-compatible import path for the MCP LLM simulator."""

from tools.mcp_simulation.simulator import (  # noqa: F401
    build_prompt,
    openai_compatible_call,
    openai_compatible_call_diagnostics,
    simulate,
    simulate_with_diagnostics,
    simulator_model,
    simulator_endpoint_source,
    simulator_timeout,
    strip_fences,
    tool_metadata,
)

__all__ = [
    "build_prompt",
    "openai_compatible_call",
    "openai_compatible_call_diagnostics",
    "simulate",
    "simulate_with_diagnostics",
    "simulator_model",
    "simulator_endpoint_source",
    "simulator_timeout",
    "strip_fences",
    "tool_metadata",
]
