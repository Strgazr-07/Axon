"""MCP (Model Context Protocol) server for axon.

Exposes axon's workspace coding capabilities as MCP tools so the agent
can be driven from any MCP-compatible host (Claude Code, Cursor, etc.).

Public entry point: :func:`build_server` returns a configured ``FastMCP``
instance. The CLI subcommand ``axon mcp`` calls
:func:`run_stdio` which starts the server on stdio transport.
"""

from axon.mcp.server import build_server, run_stdio

__all__ = ["build_server", "run_stdio"]
