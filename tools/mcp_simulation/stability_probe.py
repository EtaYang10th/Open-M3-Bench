"""Small bounded probe for comparing MCP response simulation models.

This intentionally exercises the simulator directly rather than running the
full benchmark.  It reports request success, non-empty output, latency, and
whether repeated calls produced identical normalized payloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

try:
    from .config import CONTRACT_HINTS
    from .errors import looks_like_error
    from .simulator import simulate_with_diagnostics, simulator_endpoint_source
except ImportError:  # Support ``python tools/mcp_simulation/stability_probe.py``.
    from tools.mcp_simulation.config import CONTRACT_HINTS
    from tools.mcp_simulation.errors import looks_like_error
    from tools.mcp_simulation.simulator import (
        simulate_with_diagnostics,
        simulator_endpoint_source,
    )


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        project_root = Path(__file__).resolve().parents[4]
        code_dir = Path(__file__).resolve().parents[2]
        load_dotenv(project_root / ".env", override=False)
        load_dotenv(code_dir / ".env", override=False)
    except Exception:
        return


def _fingerprint(value: str) -> str:
    normalized = " ".join((value or "").split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


def probe_model(model: str, repeats: int, timeout: float) -> Dict[str, Any]:
    os.environ["M3_MOCK_LLM_MODEL"] = model
    os.environ["M3_MOCK_LLM_TIMEOUT"] = str(timeout)
    server = "amazon"
    tool = "search_products"
    arguments = {"search_term": "wireless headphones", "n": 2}
    hint = CONTRACT_HINTS[f"{server}/{tool}"]
    latencies: List[float] = []
    outputs: List[str] = []
    errors: List[str] = []
    for _ in range(max(1, repeats)):
        started = time.monotonic()
        try:
            output, error = simulate_with_diagnostics(server, tool, arguments, hint)
            if output:
                outputs.append(output)
            else:
                errors.append(error or "empty response or request failure")
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {str(exc)[:160]}")
        latencies.append(time.monotonic() - started)

    fingerprints = [_fingerprint(output) for output in outputs]
    return {
        "model": model,
        "repeats": max(1, repeats),
        "successes": len(outputs),
        "success_rate": round(len(outputs) / max(1, repeats), 3),
        "non_error_outputs": sum(not looks_like_error(output) for output in outputs),
        "unique_outputs": len(set(fingerprints)),
        "fingerprints": fingerprints,
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else None,
        "max_latency_s": round(max(latencies), 3) if latencies else None,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        default="GPT-6.2-SOL,claude-opus-4.5,gpt-6.3-astra",
        help="Comma-separated model IDs routed through the configured OpenAI-compatible endpoints",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=45.0)
    args = parser.parse_args()
    _load_env()
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    sources = {model: _source_for_model(model) for model in models}
    result = {
        "endpoint_configured": any(source != "unconfigured" for source in sources.values()),
        "endpoint_sources": sources,
        "models": [probe_model(model, args.repeats, args.timeout) for model in models],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _source_for_model(model: str) -> str:
    previous = os.environ.get("M3_MOCK_LLM_MODEL")
    try:
        os.environ["M3_MOCK_LLM_MODEL"] = model
        return simulator_endpoint_source()
    finally:
        if previous is None:
            os.environ.pop("M3_MOCK_LLM_MODEL", None)
        else:
            os.environ["M3_MOCK_LLM_MODEL"] = previous


if __name__ == "__main__":
    raise SystemExit(main())
