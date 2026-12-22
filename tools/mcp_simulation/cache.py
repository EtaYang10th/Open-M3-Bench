"""Fixture and record-replay storage for simulated MCP responses."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .config import cache_dir, cache_source_allowed, fixture_dir, log_path


_FILE_LOCK = threading.RLock()


def normalize_arguments(arguments: Any) -> str:
    try:
        return json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(arguments)


def arguments_key(arguments: Any) -> str:
    return hashlib.sha1(normalize_arguments(arguments).encode("utf-8")).hexdigest()[:16]


def fixture_lookup(server: str, tool: str, arguments: Any) -> Optional[Any]:
    path = fixture_dir() / server / f"{tool}.json"
    if not path.exists():
        return None
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(records, list):
        return None
    target = normalize_arguments(arguments)
    default = None
    for record in records:
        if not isinstance(record, dict):
            continue
        record_arguments = record.get("arguments")
        if record_arguments == "*":
            default = record.get("result")
        elif normalize_arguments(record_arguments) == target:
            return record.get("result")
    return default


def cache_path(server: str, tool: str) -> Path:
    return cache_dir() / server / f"{tool}.jsonl"


def cache_lookup(server: str, tool: str, arguments: Any) -> Optional[Any]:
    path = cache_path(server, tool)
    if not path.exists():
        return None
    key = arguments_key(arguments)
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("key") == key and cache_source_allowed(record.get("source")):
                return record.get("result")
    except Exception:
        return None
    return None


def cache_store(
    server: str,
    tool: str,
    arguments: Any,
    result: Any,
    source: str = "recorded",
) -> None:
    path = cache_path(server, tool)
    record = {
        "key": arguments_key(arguments),
        "arguments": arguments,
        "result": result,
        "source": source,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        with _FILE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        # A cache is an optimization and must never turn a successful fallback
        # into a failed benchmark task.
        return


def append_log(server: str, tool: str, arguments: Any, tier: str) -> None:
    try:
        with _FILE_LOCK:
            path = log_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "server": server,
                "tool": tool,
                "arguments": arguments,
                "tier": tier,
                "mocked": True,
            }
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        return
