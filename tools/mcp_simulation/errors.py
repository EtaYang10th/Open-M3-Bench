"""Error classification for MCP call results and fallback decisions."""

from __future__ import annotations

import json
import re
from typing import Any

from .config import ERROR_MARKERS


_STATUS_RE = re.compile(
    r"\b(?:http\s*(?:status|code)?\s*[:/-]?\s*|status\s*[:=]?\s*|error\s*[:=]?\s*)[45]\d{2}\b",
    re.IGNORECASE,
)


def _mapping_is_error(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for key in ("isError", "is_error", "error", "errors"):
        candidate = value.get(key)
        if key in ("isError", "is_error") and bool(candidate):
            return True
        if key in ("error", "errors") and candidate not in (None, False, "", [], {}):
            return True
    return False


def mcp_result_is_error(result: Any) -> bool:
    """Detect the MCP protocol's structured ``isError`` flag.

    The SDK uses camelCase, while light-weight test doubles often use snake
    case.  Both forms are accepted here.
    """

    if result is None:
        return True
    for attr in ("isError", "is_error"):
        try:
            if bool(getattr(result, attr)):
                return True
        except Exception:
            pass
    if _mapping_is_error(result):
        return True
    return False


def looks_like_error(result: Any) -> bool:
    """Classify common textual and JSON-encoded upstream error responses."""

    if result is None:
        return True
    if mcp_result_is_error(result):
        return True
    if isinstance(result, (dict, list)):
        if _mapping_is_error(result):
            return True
        try:
            result = json.dumps(result, ensure_ascii=False)
        except Exception:
            return False
    if not isinstance(result, str):
        return False
    text = result.strip()
    if not text or text == "[no textual content]":
        return True
    try:
        parsed = json.loads(text)
        if _mapping_is_error(parsed):
            return True
    except Exception:
        pass
    lowered = text.lower()
    if any(marker in lowered for marker in ERROR_MARKERS):
        return True
    return bool(_STATUS_RE.search(text))
