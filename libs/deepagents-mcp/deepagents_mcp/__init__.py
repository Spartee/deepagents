"""DeepAgents MCP - MCP client for Arcade tools integration.

Supports both stdio and HTTP transports for connecting to MCP servers.

Example usage:
    >>> import asyncio
    >>> from deepagents_mcp import MCPClient, StdioTransport, HTTPTransport
    >>>
    >>> async def main():
    ...     # Stdio transport (for local servers)
    ...     transport = StdioTransport(["python", "-m", "my_server", "stdio"])
    ...     client = MCPClient(transport)
    ...     result = await client.call_tool("my_tool", {"arg": "value"})
    ...     await client.close()
    ...
    ...     # HTTP transport (for remote servers)
    ...     transport = HTTPTransport("http://localhost:9099")
    ...     client = MCPClient(transport)
    ...     result = await client.call_tool("my_tool", {"arg": "value"})
    ...     await client.close()
    ...
    >>> asyncio.run(main())
"""

from deepagents_mcp.client import (
    HTTPTransport,
    MCPClient,
    MCPClientError,
    MCPExecutionError,
    StdioTransport,
)

__all__ = [
    "MCPClient",
    "HTTPTransport",
    "StdioTransport",
    "MCPClientError",
    "MCPExecutionError",
]

__version__ = "0.1.0"
