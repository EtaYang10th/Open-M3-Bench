#!/usr/bin/env python3
"""Build a public, anonymized release of M3-Bench trajectories.

The release contains only locally available runs with at most nine missing task
IDs. Source files are never modified. Credentials, local paths, private
network addresses, email addresses, and phone numbers are redacted in the
release copy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "public_trajectories_release"
EXPECTED_GT = ROOT / "json" / "test_mcp_GT.json"

# The internal filenames are used only as local inputs. Their labels below are
# public-facing names and do not expose the internal routing/provider prefix.
SOURCE_RUNS = [
    {
        "model": "gemini-3.1-pro-preview",
        "run_variant": "full",
        "path": ROOT / "results" / "gemini31_full2" / "oai:[L]gemini-3.1-pro-preview_20260725_154519.json",
    },
    {
        "model": "deepseek-v4.1-flash",
        "run_variant": "full",
        "path": ROOT / "results" / "hihiamu_deepseekv41flash_full211.json",
    },
    {
        "model": "gpt-6.3-astra",
        "run_variant": "full",
        "path": ROOT / "results" / "hihiamu_gpt63astra_full211_merged.json",
    },
    {
        "model": "claude-opus-4.8",
        "run_variant": "full",
        "path": ROOT / "results" / "opus48_full" / "cursor:claude-opus-4.8_20260725_133420.json",
    },
    {
        "model": "gpt-5.5",
        "run_variant": "near_complete",
        "path": ROOT / "results" / "gpt55_full" / "oai:gpt-5.5_20260725_191457.json",
    },
    {
        "model": "qwen-3.7-plus",
        "run_variant": "resume",
        "path": ROOT / "results" / "qwen37plus_resume.json",
    },
    {
        "model": "deepseek-v4.1-flash",
        "run_variant": "initial",
        "path": ROOT / "results" / "hihiamu_deepseekv41flash_full211_initial.json",
        "file_stem": "deepseek-v4.1-flash_initial",
    },
]

TOKEN_PATTERNS = [
    re.compile(r"(?i)\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"(?i)\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"(?i)\b(?:xox[baprs]-)[A-Za-z0-9-]{16,}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{12,}"),
]
QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api[_-]?key|access[_-]?token|client[_-]?secret|secret|password|authorization|token|key)=)[^&\s\"'<>]+"
)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", re.I)
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\d)"
)
PRIVATE_IP_RE = re.compile(
    r"\b(?:10|127|169\.254|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2,3}\b"
)
ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9:])/(?:home|Users|tmp|research)/[^\s\"'<>\]\[\}\)]+")


def parse_env_values(paths: Iterable[Path]) -> list[str]:
    values: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            _, value = line.split("=", 1)
            value = value.strip().strip('"\'')
            if len(value) >= 8 and value not in values:
                values.append(value)
    return sorted(values, key=len, reverse=True)


def normalize_local_path(match: re.Match[str]) -> str:
    raw = match.group(0).rstrip(".,;:)")
    name = Path(raw).name
    return f"./{name}" if name else "[LOCAL_PATH]"


def sanitize_string(value: str, secrets: list[str], root_text: str) -> str:
    text = value
    for secret in secrets:
        text = text.replace(secret, "[REDACTED]")
        encoded = quote(secret, safe="")
        if encoded != secret:
            text = text.replace(encoded, "[REDACTED]")

    # Remove common credential formats even when a source value was not loaded
    # from an env file (for example a stale key in an archived run).
    for pattern in TOKEN_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    text = QUERY_SECRET_RE.sub(r"\1[REDACTED]", text)

    # Replace repository-local paths while retaining a useful relative name.
    text = text.replace(root_text, ".")
    text = text.replace(root_text.replace("/", "\\"), ".")
    text = ABS_PATH_RE.sub(normalize_local_path, text)

    # Keep public benchmark content readable while removing direct contact and
    # private-network identifiers that are irrelevant to trajectory scoring.
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    text = PRIVATE_IP_RE.sub("[REDACTED_PRIVATE_IP]", text)
    text = re.sub(r"(?i)\bhihiamu(?:[_:/-][A-Za-z0-9._-]+)?", "provider-route", text)
    text = re.sub(r"(?i)\bEtaYang10th\b", "[REDACTED_AUTHOR]", text)
    text = re.sub(r"(?i)anonymous\.4open\.science", "[REDACTED_ANONYMOUS_HOST]", text)
    return text


def sanitize_tree(value: Any, secrets: list[str], root_text: str) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            clean_key = sanitize_string(str(key), secrets, root_text)
            out[clean_key] = sanitize_tree(item, secrets, root_text)
        return out
    if isinstance(value, list):
        return [sanitize_tree(item, secrets, root_text) for item in value]
    if isinstance(value, str):
        return sanitize_string(value, secrets, root_text)
    return value


def normalize_tasks(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        tasks: list[dict[str, Any]] = []
        for key, value in payload.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("id", str(key))
                tasks.append(item)
        return tasks
    raise ValueError("trajectory root must be a list or mapping")


def call_count(task: dict[str, Any]) -> int:
    steps = task.get("steps") or []
    return sum(
        len(step.get("calls") or [])
        for step in steps
        if isinstance(step, dict) and isinstance(step.get("calls") or [], list)
    )


def tool_error_count(task: dict[str, Any]) -> int:
    count = 0
    for step in task.get("steps") or []:
        if not isinstance(step, dict):
            continue
        for call in step.get("calls") or []:
            if not isinstance(call, dict):
                continue
            result = str(call.get("result", ""))
            if re.search(r"(?i)\[tool error\]|error executing tool|timed out|api key .*error", result):
                count += 1
    return count


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_release(output: Path) -> dict[str, Any]:
    expected = {str(item["id"]) for item in json.loads(EXPECTED_GT.read_text(encoding="utf-8"))}
    root_text = str(ROOT)
    secrets = parse_env_values([ROOT.parent.parent / ".env", ROOT / ".env"])
    output.mkdir(parents=True, exist_ok=True)
    trajectory_dir = output / "trajectories"
    trajectory_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "dataset": "M3-Bench public trajectories",
        "schema_version": "1.0",
        "expected_task_count": len(expected),
        "selection_rule": "Include runs with at most nine missing task IDs and retain only tasks with at least one recorded tool call.",
        "anonymization": [
            "Exact values loaded from local .env files are replaced with [REDACTED].",
            "Common token formats and credential query parameters are replaced.",
            "Repository-local and absolute temporary paths are normalized.",
            "Private IP addresses, email addresses, and phone numbers are replaced.",
            "Internal provider and author markers are removed from text fields.",
        ],
        "files": [],
    }

    # Duplicate labels are disambiguated by run variant in their filename.
    used_stems: set[str] = set()
    for spec in SOURCE_RUNS:
        model = spec["model"]
        source = Path(spec["path"])
        if not source.exists():
            raise FileNotFoundError(source)
        tasks = normalize_tasks(json.loads(source.read_text(encoding="utf-8")))
        seen: set[str] = set()
        selected: list[dict[str, Any]] = []
        for task in tasks:
            task_id = str(task.get("id", ""))
            if task_id in seen:
                raise ValueError(f"duplicate task ID {task_id} in {source}")
            seen.add(task_id)
            if task_id in expected and call_count(task) > 0:
                clean = sanitize_tree(task, secrets, root_text)
                image_ref = clean.get("image")
                if isinstance(image_ref, str) and image_ref.replace("\\", "/").startswith(("images/", "./images/")):
                    clean["image"] = "./media/" + Path(image_ref.replace("\\", "/")).name
                clean["model"] = model
                clean["run_variant"] = spec["run_variant"]
                selected.append(clean)

        missing = sorted(expected - {str(item.get("id")) for item in selected})
        if len(missing) >= 10:
            raise ValueError(f"{source} has {len(missing)} missing tasks, exceeding release threshold")
        selected.sort(key=lambda item: str(item.get("id", "")))
        stem = spec.get("file_stem") or model
        if stem in used_stems:
            stem = f"{stem}_{spec['run_variant']}"
        used_stems.add(stem)
        out_file = trajectory_dir / f"{stem}.json"
        write_json(out_file, selected)
        calls = sum(call_count(item) for item in selected)
        errors = sum(tool_error_count(item) for item in selected)
        manifest["files"].append(
            {
                "file": f"trajectories/{out_file.name}",
                "model": model,
                "run_variant": spec["run_variant"],
                "task_count": len(selected),
                "missing_task_ids": missing,
                "step_count": sum(len(item.get("steps") or []) for item in selected),
                "tool_call_count": calls,
                "tool_error_call_count": errors,
                "sha256": sha256_file(out_file),
            }
        )

    manifest["total_records"] = sum(item["task_count"] for item in manifest["files"])
    manifest["total_tool_calls"] = sum(item["tool_call_count"] for item in manifest["files"])
    write_json(output / "manifest.json", manifest)
    (output / "README.md").write_text(
        """# M3-Bench public trajectories

This release contains locally available M3-Bench agent trajectories. Each JSON file contains one model run as a list of task records. A record keeps the benchmark task ID, image reference, question, multi-step tool calls, tool results, final reply, and dialogue metadata.

The benchmark has 211 task IDs. Runs with fewer than ten missing IDs are included so that near-complete local runs remain usable. Empty task records are omitted and the missing IDs are listed in `manifest.json`. A tool error is retained when it was part of the recorded trajectory.

The release was anonymized before publication. Local absolute paths, credentials, common token patterns, private-network addresses, email addresses, phone numbers, and internal provider or author markers were redacted. The source run files were not modified.

The image references are relative paths such as `./media/00000000.png`. This trajectory release does not duplicate the benchmark media files.

See `manifest.json` for per-file coverage, call counts, missing task IDs, and SHA-256 checksums.
""",
        encoding="utf-8",
    )
    return manifest


def validate_release(output: Path) -> None:
    secrets = parse_env_values([ROOT.parent.parent / ".env", ROOT / ".env"])
    root_text = str(ROOT)
    checks = [root_text, "hihiamu", "EtaYang10th", "anonymous.4open.science"]
    for path in sorted((output / "trajectories").glob("*.json")):
        text = path.read_text(encoding="utf-8")
        for secret in secrets:
            if secret and secret in text:
                raise ValueError(f"env value remains in {path.name}")
        for marker in checks:
            if marker.lower() in text.lower():
                raise ValueError(f"identity/path marker remains in {path.name}: {marker}")
        for pattern in TOKEN_PATTERNS:
            if pattern.search(text):
                raise ValueError(f"token pattern remains in {path.name}")
        tasks = normalize_tasks(json.loads(text))
        if any(call_count(task) == 0 for task in tasks):
            raise ValueError(f"empty trajectory remains in {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    manifest = build_release(output)
    validate_release(output)
    print(json.dumps({"output": str(output), "files": len(manifest["files"]), "records": manifest["total_records"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
