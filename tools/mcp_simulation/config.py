"""Configuration and static policy for the MCP simulation runtime."""

from __future__ import annotations

import os
from pathlib import Path
from typing import FrozenSet


PACKAGE_DIR = Path(__file__).resolve().parent
TOOLS_DIR = PACKAGE_DIR.parent


def runtime_dir() -> Path:
    raw = os.environ.get("M3_MOCK_RUNTIME_DIR")
    return Path(raw).expanduser() if raw else TOOLS_DIR / "mock_runtime"


def fixture_dir() -> Path:
    return runtime_dir() / "fixtures"


def cache_dir() -> Path:
    return runtime_dir() / "cache"


def log_path() -> Path:
    return runtime_dir() / "logs" / "_mock_calls.log"


def tools_dump_path() -> Path:
    raw = os.environ.get("M3_MCP_TOOLS_DUMP")
    return Path(raw).expanduser() if raw else TOOLS_DIR / "mcp_tools_dump.json"


MOCKABLE_TOOLS: FrozenSet[str] = frozenset(
    {
        "amazon/search_products",
        "amazon/get_product",
        "car-price/get_car_brands",
        "car-price/search_brand_model_price",
        "nasa-mcp/get_solar_flare",
        "nasa-mcp/get_coronal_mass_ejection",
        "nasa-mcp/get_notifications",
        "paper_search/search_arxiv",
    }
)


# Minimal request metadata used when the regenerable ``mcp_tools_dump.json``
# is absent.  Live discovery still wins whenever a server starts normally.
FALLBACK_TOOL_METADATA = {
    "amazon/search_products": {
        "description": "Search Amazon products by keywords.",
        "schema": {
            "type": "object",
            "properties": {
                "keywords": {"type": "string"},
                "n": {"type": "integer", "minimum": 1, "maximum": 10},
                "page": {"type": "integer", "minimum": 1},
                "amazon_domain": {"type": "string"},
            },
            "required": ["keywords"],
        },
    },
    "amazon/get_product": {
        "description": "Retrieve an Amazon product by ASIN.",
        "schema": {
            "type": "object",
            "properties": {
                "asin": {"type": "string"},
                "amazon_domain": {"type": "string"},
            },
            "required": ["asin"],
        },
    },
    "car-price/get_car_brands": {
        "description": "List available car brands.",
        "schema": {"type": "object", "properties": {}},
    },
    "car-price/search_brand_model_price": {
        "description": "Find car models and current FIPE prices for a brand.",
        "schema": {
            "type": "object",
            "properties": {
                "brand_name": {"type": "string"},
                "model_keyword": {"type": "string"},
            },
            "required": ["brand_name", "model_keyword"],
        },
    },
    "nasa-mcp/get_solar_flare": {
        "description": "Retrieve NASA solar flare events.",
        "schema": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
            },
        },
    },
    "nasa-mcp/get_coronal_mass_ejection": {
        "description": "Retrieve NASA coronal mass ejection events.",
        "schema": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
            },
        },
    },
    "nasa-mcp/get_notifications": {
        "description": "Retrieve NASA DONKI space-weather notifications.",
        "schema": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string"},
                "end_date": {"type": "string"},
                "notification_type": {"type": "string"},
            },
        },
    },
    "paper_search/search_arxiv": {
        "description": "Search arXiv for academic papers.",
        "schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
        },
    },
}


# These hints describe the response shape, while the live tool metadata
# describes the request shape.  Keeping them separate avoids pretending that
# MCP input schemas are output schemas.
CONTRACT_HINTS = {
    "amazon/search_products": (
        "Plain text. One block per product, up to n products:\n"
        "- <title>\n  <product url>\n  <image url>\n  Price: <$X.XX>\n"
        "Return only the list, no header."
    ),
    "amazon/get_product": (
        "Plain text block:\n**<title>**\n<url>\n<image url>\nPrice: <$X.XX>\n\n"
        "Features:\n- <feature 1>\n- <feature 2>"
    ),
    "car-price/get_car_brands": (
        "Return a JSON array or a plain-text list of real-looking car brands."
    ),
    "car-price/search_brand_model_price": (
        "Return a structured JSON object or plain text containing matching car "
        "models and prices. Keep the requested brand and model filters visible."
    ),
    "nasa-mcp/get_solar_flare": (
        "Return a JSON object or array with realistic NASA solar-flare records "
        "and ISO timestamps."
    ),
    "nasa-mcp/get_coronal_mass_ejection": (
        "Return a JSON object or array with realistic coronal-mass-ejection "
        "records and ISO timestamps."
    ),
    "nasa-mcp/get_notifications": (
        "Return a JSON array of realistic NASA notification records with titles "
        "and dates."
    ),
    "paper_search/search_arxiv": (
        "Return a JSON array or plain-text list of realistic arXiv papers with "
        "titles, authors, abstracts, and URLs."
    ),
}


ERROR_MARKERS = (
    "rainforest api key",
    "key is deactivated",
    "[tool error]",
    "error: 4",
    "status: 4",
    "status 4",
    "not configured",
    "rate-limited or empty",
    "could not fetch",
    "too many requests",
    "over_rate_limit",
    "unauthorized",
    "forbidden",
    "service unavailable",
    "internal server error",
)


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def cache_sources() -> FrozenSet[str]:
    """Return permitted cache provenance values.

    The default excludes ``recorded`` values because that cache is populated by
    a utility that reads GT calls.  Set ``M3_MOCK_CACHE_SOURCES=all`` to restore
    the historical replay behavior deliberately.
    """

    raw = os.environ.get("M3_MOCK_CACHE_SOURCES", "fixture,llm")
    values = {item.strip().lower() for item in raw.split(",") if item.strip()}
    return frozenset(values or {"all"})


def cache_source_allowed(source: object) -> bool:
    allowed = cache_sources()
    return "all" in allowed or str(source or "").strip().lower() in allowed
