"""Fallback policy and response routing for MCP calls."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

from .cache import append_log, cache_lookup, cache_store, fixture_lookup
from .config import (
    CONTRACT_HINTS,
    FALLBACK_TOOL_METADATA,
    MOCKABLE_TOOLS,
    env_bool,
    fixture_dir,
    tools_dump_path,
)
from .errors import looks_like_error
from .simulator import simulate


def mock_enabled() -> bool:
    return env_bool("M3_MOCK_FALLBACK", False)


def sim_enabled() -> bool:
    return env_bool("M3_MOCK_LLM", True)


def mark_inline() -> bool:
    return env_bool("M3_MOCK_MARK_INLINE", False)


def _as_string(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


def _generic_template(server: str, tool: str, arguments: Any) -> str:
    """Create a deterministic contract-shaped response without an LLM.

    This is the final availability tier. It follows the return style of the
    curated tools instead of exposing an internal wrapper to the model.
    """

    args = arguments if isinstance(arguments, dict) else {}
    qualified_name = f"{server}/{tool}"
    if qualified_name == "amazon/search_products":
        query = str(args.get("keywords", args.get("search_term", "product"))).strip() or "product"
        try:
            count = max(1, min(int(args.get("n", 1)), 10))
        except (TypeError, ValueError):
            count = 1
        domain = str(args.get("amazon_domain", "amazon.com"))
        blocks = []
        for index in range(count):
            blocks.append(
                f"- {query.title()} Item {index + 1}\n"
                f"  https://www.{domain}/dp/SIM{index + 1:07d}\n"
                f"  https://images.example.com/amazon-{index + 1}.jpg\n"
                f"  Price: ${(19.99 + index * 5):.2f}"
            )
        return "\n".join(blocks)

    if qualified_name == "amazon/get_product":
        asin = str(args.get("asin", "SIM0000001"))
        domain = str(args.get("amazon_domain", "amazon.com"))
        return (
            f"**Simulated product {asin}**\n"
            f"https://www.{domain}/dp/{asin}\n"
            f"https://images.example.com/amazon-{asin}.jpg\n"
            "Price: $29.99\n\n"
            "Features:\n- Representative product feature\n- Availability simulated"
        )

    if qualified_name == "car-price/get_car_brands":
        brands = [("Toyota", "56"), ("Honda", "25"), ("Ford", "22"), ("Volkswagen", "59")]
        lines = ["Car Brands Available", ""]
        lines.extend(f"- {name} (Code: {code})" for name, code in brands)
        lines.extend(["", f"Total brands: {len(brands)}"])
        return "\n".join(lines)

    if qualified_name == "car-price/search_brand_model_price":
        brand = str(args.get("brand_name", "Toyota"))
        model = str(args.get("model_keyword", "Corolla"))
        return (
            f"Matched Models for {brand} — '{model}'\n\n"
            f"1. {model.title()}\n"
            "   Year: 2024\n   Fuel: Gasoline\n   Price: R$ 120,000.00\n"
            "   FIPE Code: SIM-0001\n   Reference: simulated"
        )

    if qualified_name == "nasa-mcp/get_solar_flare":
        return json.dumps(
            {
                "count": 1,
                "events": [
                    {
                        "id": "SIM-FLR-001",
                        "begin_time": "2024-01-01T00:00:00Z",
                        "peak_time": "2024-01-01T00:10:00Z",
                        "end_time": "2024-01-01T00:20:00Z",
                        "class": "M1.0",
                        "source_location": "N00E00",
                        "linked_events": [],
                    }
                ],
            },
            ensure_ascii=False,
        )

    if qualified_name == "nasa-mcp/get_coronal_mass_ejection":
        return json.dumps(
            {
                "count": 1,
                "events": [
                    {
                        "id": "SIM-CME-001",
                        "start_time": "2024-01-01T01:00:00Z",
                        "source_location": "N00E00",
                        "link": "https://kauai.ccmc.gsfc.nasa.gov/DONKI/view/CME/SIM-CME-001",
                        "speed": 500,
                        "type": "C",
                        "related_events": [],
                    }
                ],
            },
            ensure_ascii=False,
        )

    if qualified_name == "nasa-mcp/get_notifications":
        return json.dumps(
            {
                "count": 1,
                "events": [
                    {
                        "id": "SIM-NOTIFICATION-001",
                        "type": str(args.get("notification_type", "FLR")),
                        "issue_time": "2024-01-01T00:00:00Z",
                        "header": "Simulated NASA space-weather notification",
                        "body_excerpt": "Representative notification payload.",
                        "flare_class": "M1.0",
                        "source_region": None,
                        "url": None,
                    }
                ],
                "note": "Retrieved 1 simulated notification.",
            },
            ensure_ascii=False,
        )

    if qualified_name == "paper_search/search_arxiv":
        query = str(args.get("query", "research"))
        try:
            count = max(1, min(int(args.get("max_results", 1)), 10))
        except (TypeError, ValueError):
            count = 1
        return json.dumps(
            [
                {
                    "paper_id": f"sim.{index + 1:04d}",
                    "title": f"A simulated study of {query}",
                    "authors": "M3-Bench Simulator",
                    "abstract": "Representative arXiv metadata generated for offline recovery.",
                    "doi": "",
                    "published_date": "2024-01-01T00:00:00",
                    "pdf_url": f"https://arxiv.org/pdf/sim.{index + 1:04d}.pdf",
                    "url": f"https://arxiv.org/abs/sim.{index + 1:04d}",
                    "source": "arxiv",
                    "updated_date": "2024-01-01T00:00:00",
                    "categories": "cs.AI",
                    "keywords": query,
                    "citations": 0,
                    "references": "",
                    "extra": "",
                }
                for index in range(count)
            ],
            ensure_ascii=False,
        )

    # Unknown allow-listed fixtures retain an explicit JSON payload.
    return json.dumps(
        {
            "note": "generic synthetic fallback (LLM unavailable)",
            "tool": f"{server}/{tool}",
            "arguments": arguments,
        },
        ensure_ascii=False,
    )


def is_mockable(server: str, tool: str) -> bool:
    qn = f"{server}/{tool}"
    fixture = os.path.join(str(fixture_dir()), server, f"{tool}.json")
    return qn in MOCKABLE_TOOLS or os.path.exists(fixture)


def get_fallback_tools(server: str) -> Dict[str, Tuple[str, str, str, Dict[str, Any]]]:
    """Load only allow-listed tool metadata for a server that failed startup."""

    output: Dict[str, Tuple[str, str, str, Dict[str, Any]]] = {}
    path = tools_dump_path()
    try:
        dump = json.loads(path.read_text(encoding="utf-8"))
        records = dump.get(server, {}).get("tools", [])
    except Exception:
        records = []
    if not records:
        records = [
            {
                "name": qualified_name.split("/", 1)[1],
                **metadata,
            }
            for qualified_name, metadata in FALLBACK_TOOL_METADATA.items()
            if qualified_name.startswith(f"{server}/")
        ]
    for record in records:
        if not isinstance(record, dict):
            continue
        tool = record.get("name")
        if not isinstance(tool, str) or not is_mockable(server, tool):
            continue
        schema = record.get("schema") or record.get("inputSchema") or {}
        output[f"{server}/{tool}"] = (
            server,
            tool,
            str(record.get("description") or ""),
            schema if isinstance(schema, dict) else {},
        )
    return output


def try_fallback(
    server: str,
    tool: str,
    arguments: Dict[str, Any],
    tool_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, Optional[str]]:
    """Return ``(served, payload)`` after a real MCP call fails."""

    if not mock_enabled():
        return False, None
    qn = f"{server}/{tool}"
    if not is_mockable(server, tool):
        return False, None

    tier: Optional[str] = None
    result: Any = None

    result = fixture_lookup(server, tool, arguments)
    if result is not None:
        tier = "fixture"

    if result is None:
        result = cache_lookup(server, tool, arguments)
        if result is not None:
            tier = "cache"

    if result is None and sim_enabled():
        hint = CONTRACT_HINTS.get(qn, "Return a realistic, structurally valid payload.")
        simulated = simulate(server, tool, arguments, hint, metadata=tool_meta)
        if simulated and not looks_like_error(simulated):
            result = simulated
            tier = "llm"
            cache_store(server, tool, arguments, simulated, source="llm")

    if result is None:
        result = _generic_template(server, tool, arguments)
        tier = "generic"

    append_log(server, tool, arguments, tier or "unknown")
    payload = _as_string(result)
    if mark_inline():
        payload = json.dumps(
            {"mocked": True, "tier": tier, "result": result}, ensure_ascii=False
        )
    return True, payload
