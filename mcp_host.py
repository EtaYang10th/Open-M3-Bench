# mcp_host.py
import json, asyncio, re, os
from pathlib import Path
from typing import Dict, Any, List, Tuple
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

try:
    # Optional, default-OFF local fallback (enable via env M3_MOCK_FALLBACK=1).
    # The compatibility module delegates to tools.mcp_simulation.
    from tools.mcp_simulation import (
        get_fallback_tools,
        injected_failure_mode,
        looks_like_error,
        mcp_result_is_error,
        mock_enabled,
        try_fallback,
    )
except ImportError:  # keep host usable when the optional package is absent
    def mock_enabled():
        return False

    def looks_like_error(_r):
        return False

    def mcp_result_is_error(_r):
        return False

    def injected_failure_mode(_qn):
        return None

    def get_fallback_tools(_server):
        return {}

    def try_fallback(_s, _t, _a, **_kwargs):
        return False, None

class MCPHost:
    """Manage multiple MCP server sessions via stdio; cache tool schemas; route calls."""
    def __init__(self, config_path: Path, call_timeout: float = 60.0):
        self.config_path = Path(config_path)
        self.cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        # Per-tool-call timeout (seconds). Env M3_TOOL_CALL_TIMEOUT overrides the
        # default so a non-returning MCP tool cannot hang the whole batch.
        try:
            self.call_timeout = float(os.environ.get("M3_TOOL_CALL_TIMEOUT", call_timeout))
        except (TypeError, ValueError):
            self.call_timeout = call_timeout
        self.exit_stack = AsyncExitStack()
        self.sessions: Dict[str, ClientSession] = {}
        # qualified tool name -> (server, tool_name, description, inputSchema)
        self.tools: Dict[str, Tuple[str, str, str, Dict[str, Any]]] = {}
        # Startup errors are retained for diagnostics and for a useful error if
        # a non-mockable tool is called after its server failed to initialize.
        self.startup_errors: Dict[str, str] = {}

    async def start(self):
        servers = self.cfg.get("servers", {})
        for name, scfg in servers.items():
            # Skip servers explicitly disabled in configuration
            if isinstance(scfg, dict) and scfg.get("disabled", False):
                continue
            try:
                merged_env = None
                if "env" in scfg and isinstance(scfg.get("env"), dict):
                    merged_env = dict(os.environ)
                    merged_env.update(scfg.get("env") or {})
                params = StdioServerParameters(
                    command=scfg["command"],
                    args=scfg.get("args", []),
                    env=merged_env,
                )
                stdio = await self.exit_stack.enter_async_context(stdio_client(params))
                read, write = stdio
                session = await self.exit_stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self.sessions[name] = session

                # Discover tools.  A single broken server must not hide tools
                # from every healthy server in the same benchmark run.
                resp = await session.list_tools()
                for tool in resp.tools:
                    qn = f"{name}/{tool.name}"
                    self.tools[qn] = (
                        name,
                        tool.name,
                        tool.description or "",
                        tool.inputSchema,
                    )
            except Exception as exc:
                self.startup_errors[name] = f"{type(exc).__name__}: {exc}"
                # If fallback is explicitly enabled, expose only the audited
                # allow-list from the static dump.  This lets a failed server be
                # simulated while keeping unrelated tools unavailable.
                if mock_enabled():
                    self.tools.update(get_fallback_tools(name))

    async def stop(self):
        await self.exit_stack.aclose()

    async def call(self, qualified_name: str, arguments: Dict[str, Any]) -> str:
        if qualified_name not in self.tools:
            raise ValueError(f"Unknown tool: {qualified_name}")
        server, tool, description, schema = self.tools[qualified_name]
        session = self.sessions.get(server)
        tool_meta = {"description": description, "schema": schema}

        async def fallback_after_failure() -> Tuple[bool, Any]:
            if not mock_enabled():
                return False, None
            return await asyncio.to_thread(
                try_fallback,
                server,
                tool,
                arguments or {},
                tool_meta=tool_meta,
            )

        # A server that failed during startup has no session to call.  It can
        # still be served by the explicitly enabled simulation policy.
        if session is None:
            served, payload = await fallback_after_failure()
            if served:
                return payload
            detail = self.startup_errors.get(server, "session unavailable")
            raise RuntimeError(f"MCP server unavailable: {server} ({detail})")

        injected = injected_failure_mode(qualified_name)
        try:
            if injected:
                if injected == "timeout":
                    raise asyncio.TimeoutError(
                        f"Injected MCP timeout for {qualified_name}"
                    )
                raise RuntimeError(f"Injected MCP failure ({injected}) for {qualified_name}")
            result = await asyncio.wait_for(
                session.call_tool(tool, arguments), timeout=self.call_timeout
            )
        except asyncio.TimeoutError as exc:
            # Timeouts are failures too.  The previous implementation raised
            # before reaching fallback, which made the timeout setting defeat
            # the recovery path it was meant to protect.
            served, payload = await fallback_after_failure()
            if served:
                return payload
            raise TimeoutError(
                f"Tool call timed out: {qualified_name} > {self.call_timeout}s"
            ) from exc
        except Exception as e:
            # Real call raised: try local fallback before propagating.
            served, payload = await fallback_after_failure()
            if served:
                return payload
            raise e

        bundle = {"text_parts": [], "json_parts": [], "images": []}
        for c in (result.content or []):
            t = getattr(c, "type", None)
            if t == "text":
                bundle["text_parts"].append(c.text)
            elif t == "json":
                bundle["json_parts"].append(c.data)  # preserve raw structure
            elif t == "image":
                if hasattr(c, "data") and isinstance(c.data, str):
                    bundle["images"].append(c.data)

        # Some MCP servers return only structuredContent.  Preserve the old
        # plain-text behavior when content is present, while avoiding the
        # misleading "no textual content" result for a valid structured reply.
        structured = getattr(result, "structuredContent", None)
        if structured is not None and not bundle["text_parts"] and not bundle["json_parts"]:
            bundle["json_parts"].append(structured)

        # If there is only text, return plain text for compatibility; otherwise return JSON string
        if bundle["json_parts"] or bundle["images"]:
            out = json.dumps(bundle, ensure_ascii=False)
        else:
            out = "\n".join(bundle["text_parts"]) if bundle["text_parts"] else "[no textual content]"

        # Real call "succeeded" but returned an error-shaped payload -> try fallback.
        if mock_enabled() and (mcp_result_is_error(result) or looks_like_error(out)):
            served, payload = await fallback_after_failure()
            if served:
                return payload
        return out

    def select_tools_for(self, user_query: str, k: int = 6) -> List[str]:
        """Very simple lexical selection: choose top-K tools by name/desc token overlap."""
        uq = user_query.lower()
        scored = []
        for qn, (_, tname, desc, schema) in self.tools.items():
            hay = f"{qn} {tname} {desc} {json.dumps(schema, ensure_ascii=False)}".lower()
            # naive overlap score
            score = sum(1 for w in set(re.findall(r"[a-z0-9_]+", uq)) if w in hay)
            scored.append((score, qn))
        scored.sort(reverse=True)
        return [qn for s, qn in scored[:k] if s > 0] or list(self.tools.keys())[:min(k, len(self.tools))]

    def render_tool_specs(self, tool_names: List[str]) -> str:
        """Render compact specs for prompt injection when using local HF models."""
        lines = []
        for qn in tool_names:
            server, tname, desc, schema = self.tools[qn]
            lines.append(
                f"- name: {server}/{tname}\n  desc: {desc}\n  schema: {json.dumps(schema, ensure_ascii=False)}"
            )
        return "Available tools (select one if useful):\n" + "\n".join(lines)
