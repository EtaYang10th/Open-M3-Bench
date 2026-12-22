"""LLM-backed MCP response simulator."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional


def simulator_model() -> str:
    return os.environ.get("M3_MOCK_LLM_MODEL", "GPT-6.2-SOL").strip() or "GPT-6.2-SOL"


def simulator_timeout(default: float = 60.0) -> float:
    try:
        return max(1.0, float(os.environ.get("M3_MOCK_LLM_TIMEOUT", default)))
    except (TypeError, ValueError):
        return default


def simulator_max_retries(default: int = 0) -> int:
    try:
        return max(0, int(os.environ.get("M3_MOCK_LLM_MAX_RETRIES", default)))
    except (TypeError, ValueError):
        return default


def _dotenv_values() -> Dict[str, str]:
    """Read local project env files without overwriting the process env."""

    try:
        from dotenv import dotenv_values
    except Exception:
        return {}
    values: Dict[str, str] = {}
    paths = (
        Path(__file__).resolve().parents[4] / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    )
    for path in paths:
        try:
            for key, value in dotenv_values(path).items():
                if value is not None:
                    values.setdefault(str(key), str(value))
        except Exception:
            continue
    return values


def _endpoint_credentials() -> tuple[Optional[str], Optional[str], str]:
    """Resolve explicit simulator credentials, then project-local providers.

    The requested GPT-6.2-SOL model is published by the root project's
    ``hihiamu_gpt_*`` provider.  Other models retain the historical CURSOR
    endpoint unless an explicit simulator endpoint is supplied.
    """

    explicit_base = os.environ.get("M3_MOCK_LLM_API_BASE_URL")
    explicit_key = os.environ.get("M3_MOCK_LLM_API_KEY")
    if explicit_base and explicit_key:
        return explicit_base, explicit_key, "M3_MOCK_LLM_API_*"

    model = simulator_model().lower()
    if model in {"gpt-6.2-sol", "gpt-6.2-sol-thinking"}:
        values = _dotenv_values()
        base = values.get("hihiamu_gpt_url")
        key = values.get("hihiamu_gpt_key")
        if base and key:
            return base, key, "hihiamu_gpt"

    base = os.environ.get("CURSOR_API_BASE_URL")
    key = os.environ.get("CURSOR_API_KEY")
    if base and key:
        return base, key, "CURSOR_API_*"

    values = _dotenv_values()
    prefixes = ("hihiamu_gpt", "tokken_openai") if model.startswith("gpt") else (
        "hihiamu_claude",
        "tokken_openai",
    )
    for prefix in prefixes:
        base = values.get(f"{prefix}_url")
        key = values.get(f"{prefix}_key")
        if base and key:
            return base, key, prefix
    return None, None, "unconfigured"


def simulator_endpoint_source() -> str:
    return _endpoint_credentials()[2]


def tool_metadata(server: str, tool: str) -> Dict[str, Any]:
    path = Path(_tools_dump_path())
    try:
        dump = json.loads(path.read_text(encoding="utf-8"))
        for item in dump.get(server, {}).get("tools", []):
            if item.get("name") == tool:
                return {
                    "description": item.get("description", ""),
                    "schema": item.get("schema", {}),
                }
    except Exception:
        pass
    return {"description": "", "schema": {}}


def _tools_dump_path() -> str:
    raw = os.environ.get("M3_MCP_TOOLS_DUMP")
    if raw:
        return raw
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "mcp_tools_dump.json")


def _metadata_with_override(server: str, tool: str, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(metadata, dict):
        return {
            "description": metadata.get("description", ""),
            "schema": metadata.get("schema", metadata.get("inputSchema", {})) or {},
        }
    return tool_metadata(server, tool)


def build_prompt(
    server: str,
    tool: str,
    arguments: Dict[str, Any],
    contract_hint: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    meta = _metadata_with_override(server, tool, metadata)
    schema = meta.get("schema") or {}
    return (
        "You are a high-fidelity simulator of a real external API used by an MCP tool.\n"
        "Produce only the tool return payload. Do not add explanations or markdown fences.\n\n"
        f"Tool: {server}/{tool}\n"
        f"Description:\n{meta.get('description', '')}\n\n"
        f"Input JSON schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
        f"Output contract:\n{contract_hint}\n\n"
        f"Call arguments:\n{json.dumps(arguments, ensure_ascii=False)}\n\n"
        "Rules:\n"
        "- Behave like the real API and keep the result plausible for the arguments.\n"
        "- Return structurally valid data even for unrelated or nonsensical queries.\n"
        "- Respect count and filter arguments whenever they are present.\n"
        "- Return only the payload in the same type and style as the output contract."
    )


def openai_compatible_call_diagnostics(prompt: str) -> tuple[Optional[str], Optional[str]]:
    base_url, api_key, _source = _endpoint_credentials()
    if not base_url or not api_key:
        return None, "no simulator API endpoint is configured"
    try:
        from openai import OpenAI  # type: ignore
    except Exception:
        return None, "openai package is not installed"

    timeout = simulator_timeout()
    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=simulator_max_retries(),
        )
        stream = client.chat.completions.create(
            model=simulator_model(),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            stream=True,
            timeout=timeout,
        )
        deadline = time.monotonic() + timeout
        parts = []
        for chunk in stream:
            if time.monotonic() > deadline:
                raise TimeoutError(f"simulator stream timed out > {timeout}s")
            try:
                content = chunk.choices[0].delta.content
            except Exception:
                content = None
            if content:
                parts.append(str(content))
        text = "".join(parts).strip()
        return (text, None) if text else (None, "empty response stream")
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:240]}"


def openai_compatible_call(prompt: str) -> Optional[str]:
    output, _error = openai_compatible_call_diagnostics(prompt)
    return output


def strip_fences(text: str) -> str:
    value = (text or "").strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[-1] if "\n" in value else value
        if value.endswith("```"):
            value = value[: value.rfind("```")]
    return value.strip()


def simulate(
    server: str,
    tool: str,
    arguments: Dict[str, Any],
    contract_hint: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    prompt = build_prompt(server, tool, arguments, contract_hint, metadata)
    output = openai_compatible_call(prompt)
    return strip_fences(output) if output else None


def simulate_with_diagnostics(
    server: str,
    tool: str,
    arguments: Dict[str, Any],
    contract_hint: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Return a simulated payload plus a redacted diagnostic string."""

    prompt = build_prompt(server, tool, arguments, contract_hint, metadata)
    output, error = openai_compatible_call_diagnostics(prompt)
    return (strip_fences(output) if output else None), error
