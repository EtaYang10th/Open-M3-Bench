"""Regression tests for the consolidated MCP simulation runtime."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from mcp.types import CallToolResult

from mcp_host import MCPHost
from tools.mcp_simulation import cache_store, looks_like_error, try_fallback


class SimulationRuntimeTests(unittest.TestCase):
    def test_structured_error_detection(self):
        self.assertTrue(looks_like_error({"isError": True, "message": "HTTP 503"}))
        self.assertTrue(looks_like_error('{"isError": true, "message": "failed"}'))
        self.assertTrue(looks_like_error("HTTP 429 Too Many Requests"))
        self.assertFalse(looks_like_error("Price: $500"))

    def test_fallback_allowlist_and_generic_tier(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {
                "M3_MOCK_FALLBACK": "1",
                "M3_MOCK_LLM": "0",
                "M3_MOCK_RUNTIME_DIR": directory,
            },
            clear=False,
        ):
            served, payload = try_fallback("amazon", "search_products", {"n": 1})
            self.assertTrue(served)
            self.assertIn("Price:", payload or "")
            denied, denied_payload = try_fallback("weather", "get_weather", {})
            self.assertFalse(denied)
            self.assertIsNone(denied_payload)

    def test_recorded_cache_can_be_excluded(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {
                "M3_MOCK_FALLBACK": "1",
                "M3_MOCK_LLM": "0",
                "M3_MOCK_RUNTIME_DIR": directory,
                "M3_MOCK_CACHE_SOURCES": "fixture,llm",
            },
            clear=False,
        ):
            arguments = {"search_term": "cache provenance", "n": 1}
            cache_store("amazon", "search_products", arguments, "recorded-value", source="recorded")
            served, payload = try_fallback("amazon", "search_products", arguments)
            self.assertTrue(served)
            self.assertNotEqual(payload, "recorded-value")
            self.assertIn("Price:", payload or "")

    def test_timeout_uses_fallback(self):
        class SlowSession:
            async def call_tool(self, _tool, _arguments):
                await asyncio.sleep(0.05)

        async def run():
            with tempfile.TemporaryDirectory() as directory, patch.dict(
                os.environ,
                {
                    "M3_MOCK_FALLBACK": "1",
                    "M3_MOCK_LLM": "0",
                    "M3_MOCK_RUNTIME_DIR": directory,
                    "M3_TOOL_CALL_TIMEOUT": "0.001",
                },
                clear=False,
            ):
                host = object.__new__(MCPHost)
                host.call_timeout = 0.001
                host.sessions = {"amazon": SlowSession()}
                host.tools = {
                    "amazon/search_products": (
                        "amazon",
                        "search_products",
                        "search",
                        {"type": "object"},
                    )
                }
                host.startup_errors = {}
                output = await host.call("amazon/search_products", {"n": 1})
                self.assertIn("Price:", output)

        asyncio.run(run())

    def test_structured_content_is_rendered(self):
        class FastSession:
            async def call_tool(self, _tool, _arguments):
                return CallToolResult(content=[], structuredContent={"ok": True})

        async def run():
            host = object.__new__(MCPHost)
            host.call_timeout = 1
            host.sessions = {"server": FastSession()}
            host.tools = {"server/tool": ("server", "tool", "", {})}
            host.startup_errors = {}
            output = await host.call("server/tool", {})
            bundle = json.loads(output)
            self.assertEqual(bundle["json_parts"], [{"ok": True}])

        asyncio.run(run())

    def test_protocol_error_flag_uses_fallback(self):
        class ErrorSession:
            async def call_tool(self, _tool, _arguments):
                return CallToolResult(
                    content=[{"type": "text", "text": "upstream failed"}],
                    isError=True,
                )

        async def run():
            with tempfile.TemporaryDirectory() as directory, patch.dict(
                os.environ,
                {
                    "M3_MOCK_FALLBACK": "1",
                    "M3_MOCK_LLM": "0",
                    "M3_MOCK_RUNTIME_DIR": directory,
                },
                clear=False,
            ):
                host = object.__new__(MCPHost)
                host.call_timeout = 1
                host.sessions = {"amazon": ErrorSession()}
                host.tools = {"amazon/search_products": ("amazon", "search_products", "", {})}
                host.startup_errors = {}
                output = await host.call("amazon/search_products", {"n": 1})
                self.assertIn("Price:", output)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
