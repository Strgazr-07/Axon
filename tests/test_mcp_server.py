"""Tests for the axon MCP server.

These tests skip cleanly if the optional ``mcp`` package is not installed, so
the suite stays green for users who haven't installed the ``[mcp]`` extra.
"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

try:
    import mcp  # noqa: F401 — availability probe
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False


@unittest.skipUnless(MCP_AVAILABLE, "mcp package not installed")
class MCPServerTests(unittest.TestCase):
    def setUp(self) -> None:
        from axon.mcp.server import build_server

        self.server = build_server()

    def test_build_server_returns_fastmcp(self) -> None:
        from mcp.server.fastmcp import FastMCP

        self.assertIsInstance(self.server, FastMCP)
        self.assertEqual(self.server.name, "axon")

    def test_expected_tools_are_registered(self) -> None:
        tools = asyncio.run(self.server.list_tools())
        names = {tool.name for tool in tools}
        expected = {
            "set_workspace",
            "ask",
            "plan",
            "agent",
            "diff",
            "safety_review",
            "approve",
            "apply",
            "reject",
            "status",
            "memory_list",
            "memory_add",
        }
        missing = expected - names
        self.assertFalse(missing, f"Missing MCP tools: {missing}")

    def test_set_workspace_binds_to_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = asyncio.run(
                self.server.call_tool(
                    "set_workspace",
                    {"path": tmp, "provider": "ollama"},
                )
            )
            # FastMCP returns (content, structured) — structured is the dict.
            structured = result[1] if isinstance(result, tuple) else result
            self.assertEqual(Path(structured["workspace"]).resolve(), Path(tmp).resolve())
            self.assertTrue(structured["session_id"].startswith("session-"))

    def test_tools_require_workspace(self) -> None:
        # status() before any set_workspace must raise via the MCP error path.
        with self.assertRaises(Exception):
            asyncio.run(self.server.call_tool("status", {}))


if __name__ == "__main__":
    unittest.main()
