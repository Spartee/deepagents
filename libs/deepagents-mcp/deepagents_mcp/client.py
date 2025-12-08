"""MCP client for communicating with MCP servers.

Provides async clients for both stdio and HTTP transports:
- HTTPTransport: For remote MCP servers over HTTP
- StdioTransport: For local MCP servers via subprocess stdin/stdout

Example:
    >>> from deepagents_mcp import MCPClient, StdioTransport, HTTPTransport
    >>>
    >>> # Stdio transport for local server
    >>> transport = StdioTransport(["python", "-m", "my_server"])
    >>> client = MCPClient(transport)
    >>> result = await client.call_tool("my_tool", {"arg": "value"})
    >>> await client.close()
    >>>
    >>> # HTTP transport for remote server
    >>> transport = HTTPTransport("http://localhost:9099", api_key="...")
    >>> client = MCPClient(transport)
    >>> result = await client.call_tool("my_tool", {"arg": "value"})
    >>> await client.close()
"""

import asyncio
import contextlib
import json
import os
import sys
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx


class MCPClientError(Exception):
    """Base exception for MCP client errors."""


class MCPExecutionError(MCPClientError):
    """Raised when tool execution fails."""


class MCPTransport(ABC):
    """Abstract base class for MCP transports.

    All transport implementations must provide call_tool, list_tools, and close.
    """

    @abstractmethod
    async def call_tool(self, tool_name: str, arguments: dict) -> dict:
        """Call a tool on the MCP server.

        Args:
            tool_name: Name of the tool to call.
            arguments: Arguments to pass to the tool.

        Returns:
            Tool execution result as a dictionary.
        """

    @abstractmethod
    async def list_tools(self) -> list[dict]:
        """List available tools on the MCP server.

        Uses MCP protocol discovery to get tool information.

        Returns:
            List of tool info dicts with 'name' and 'description' keys.
        """

    @abstractmethod
    async def close(self) -> None:
        """Close the transport and release resources."""


class HTTPTransport(MCPTransport):
    """HTTP transport for remote MCP servers using MCP Streamable HTTP protocol.

    Uses the official MCP SDK's streamablehttp_client for proper session
    management and SSE handling. Creates a fresh session for each call
    to avoid async context issues.

    Attributes:
        _url: Base URL of the MCP server.
        _api_key: Optional API key for authentication.
        _timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        url: str,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        """Initialize HTTP transport.

        Args:
            url: Base URL of the MCP server (e.g., "http://localhost:9099").
            api_key: Optional API key for Bearer token authentication.
            timeout: Request timeout in seconds (default: 30.0).
        """
        self._url = url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    async def call_tool(self, tool_name: str, arguments: dict) -> dict:
        """Call a tool via MCP Streamable HTTP protocol.

        Creates a fresh MCP session for each call to handle the stateful
        HTTP transport properly.

        Args:
            tool_name: Name of the tool to call.
            arguments: Arguments to pass to the tool.

        Returns:
            Tool execution result as a dictionary.

        Raises:
            MCPExecutionError: If the tool call fails.
        """
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            async with streamablehttp_client(
                url=self._url,
                headers=headers if headers else None,
                timeout=self._timeout,
            ) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments)

                    # Convert MCP result to dictionary format
                    content_list = []
                    for item in result.content:
                        if hasattr(item, "text"):
                            content_list.append({"type": "text", "text": item.text})
                        elif hasattr(item, "data"):
                            content_list.append({"type": "blob", "data": item.data})

                    return {"content": content_list, "isError": result.isError}

        except Exception as e:
            msg = f"HTTP tool call failed: {e}"
            raise MCPExecutionError(msg) from e

    async def list_tools(self) -> list[dict]:
        """List available tools via MCP Streamable HTTP protocol.

        Returns:
            List of tool info dicts with 'name' and 'description' keys.

        Raises:
            MCPExecutionError: If the list operation fails.
        """
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            async with streamablehttp_client(
                url=self._url,
                headers=headers if headers else None,
                timeout=self._timeout,
            ) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.list_tools()

                    return [
                        {
                            "name": tool.name,
                            "description": getattr(tool, "description", "") or "",
                        }
                        for tool in result.tools
                    ]

        except Exception as e:
            msg = f"HTTP list tools failed: {e}"
            raise MCPExecutionError(msg) from e

    async def close(self) -> None:
        """Close the HTTP transport (no-op, connections are per-call)."""
        pass


class StdioTransport(MCPTransport):
    """Stdio transport for local MCP servers.

    Spawns an MCP server as a subprocess and communicates using
    the MCP protocol via stdin/stdout streams.

    Attributes:
        _server_command: Command to start the MCP server.
        _env: Environment variables for the server process.
    """

    def __init__(
        self,
        server_command: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        """Initialize stdio transport.

        Args:
            server_command: Command to start the MCP server. Defaults to
                running deepagents_mcp.server in stdio mode.
            env: Additional environment variables to pass to the server.
                These are merged with the current environment.
        """
        self._server_command = server_command or [
            sys.executable,
            "-m",
            "deepagents_mcp.server",
            "stdio",
        ]
        self._env = {**os.environ, **(env or {})}
        self._stdio_ctx = None
        self._session = None
        self._lock = asyncio.Lock()
        self._connected = False

    async def _ensure_connected(self):
        """Ensure we have an active MCP session.

        Lazily imports MCP SDK and establishes connection on first call.

        Returns:
            Active mcp.ClientSession instance.
        """
        if self._connected and self._session is not None:
            return self._session

        # Lazy import to avoid requiring mcp package for HTTP-only usage
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        server_params = StdioServerParameters(
            command=self._server_command[0],
            args=self._server_command[1:] if len(self._server_command) > 1 else [],
            env=self._env,
        )

        self._stdio_ctx = stdio_client(server_params)
        read_stream, write_stream = await self._stdio_ctx.__aenter__()

        self._session = ClientSession(read_stream, write_stream)
        await self._session.__aenter__()
        await self._session.initialize()

        self._connected = True
        return self._session

    async def call_tool(self, tool_name: str, arguments: dict) -> dict:
        """Call a tool via the MCP protocol.

        Args:
            tool_name: Name of the tool to call.
            arguments: Arguments to pass to the tool.

        Returns:
            Tool execution result with content list and error flag.

        Raises:
            MCPExecutionError: If the tool call fails.
        """
        async with self._lock:
            session = await self._ensure_connected()

            try:
                result = await session.call_tool(tool_name, arguments)

                # Convert MCP result to dictionary format
                content_list = []
                for item in result.content:
                    if hasattr(item, "text"):
                        content_list.append({"type": "text", "text": item.text})
                    elif hasattr(item, "data"):
                        content_list.append({"type": "blob", "data": item.data})

                return {"content": content_list, "isError": result.isError}

            except Exception as e:
                msg = f"Tool call failed: {e}"
                raise MCPExecutionError(msg) from e

    async def list_tools(self) -> list[dict]:
        """List available tools via the MCP protocol.

        Uses the MCP session's list_tools() method for discovery.

        Returns:
            List of tool info dicts with 'name' and 'description' keys.

        Raises:
            MCPExecutionError: If the list operation fails.
        """
        async with self._lock:
            session = await self._ensure_connected()

            try:
                result = await session.list_tools()
                return [
                    {
                        "name": tool.name,
                        "description": getattr(tool, "description", "") or "",
                    }
                    for tool in result.tools
                ]
            except Exception as e:
                msg = f"List tools failed: {e}"
                raise MCPExecutionError(msg) from e

    async def close(self) -> None:
        """Close the MCP session and streams."""
        self._connected = False

        if self._session is not None:
            with contextlib.suppress(Exception):
                await self._session.__aexit__(None, None, None)
            self._session = None

        if self._stdio_ctx is not None:
            with contextlib.suppress(Exception):
                await self._stdio_ctx.__aexit__(None, None, None)
            self._stdio_ctx = None


@dataclass
class MCPClient:
    """MCP client for tool execution.

    Provides a simple interface for calling tools on an MCP server
    through any transport implementation.

    Attributes:
        transport: The transport to use for communication.

    Example:
        >>> transport = StdioTransport(["python", "-m", "my_server"])
        >>> client = MCPClient(transport)
        >>> result = await client.call_tool("my_tool", {"arg": "value"})
        >>> await client.close()
    """

    transport: MCPTransport

    async def call_tool(self, name: str, args: dict | None = None) -> dict:
        """Call a tool and parse the result.

        Args:
            name: Tool name to call.
            args: Arguments to pass to the tool.

        Returns:
            Parsed result dictionary. If the response contains JSON text,
            it is automatically parsed.
        """
        result = await self.transport.call_tool(name, args or {})
        return self._parse_result(result)

    async def list_tools(self) -> list[dict]:
        """List available tools on the MCP server.

        Uses MCP protocol discovery to get tool information.
        Works with any MCP server, not just Arcade.

        Returns:
            List of tool info dicts with 'name' and 'description' keys.

        Example:
            >>> tools = await client.list_tools()
            >>> for tool in tools:
            ...     print(f"{tool['name']}: {tool['description']}")
        """
        return await self.transport.list_tools()

    def _parse_result(self, result: dict) -> dict:
        """Parse JSON from MCP response content.

        Extracts and parses JSON from text content items in the response.

        Args:
            result: Raw MCP response dictionary.

        Returns:
            Parsed JSON if found, otherwise the original result.
        """
        content = result.get("content", [])
        if content and isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    try:
                        return json.loads(item.get("text", "{}"))
                    except json.JSONDecodeError:
                        pass
        return result

    async def close(self) -> None:
        """Close the client connection."""
        await self.transport.close()

    @classmethod
    @asynccontextmanager
    async def create(
        cls,
        server_command: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> AsyncIterator["MCPClient"]:
        """Create an MCP client as an async context manager.

        Convenience method for creating a stdio-based client with
        automatic cleanup.

        Args:
            server_command: Command to start the server.
            env: Environment variables for the server.

        Yields:
            MCPClient instance that is automatically closed on exit.

        Example:
            >>> async with MCPClient.create(["python", "-m", "server"]) as client:
            ...     result = await client.call_tool("my_tool", {})
        """
        transport = StdioTransport(server_command, env)
        client = cls(transport=transport)
        try:
            yield client
        finally:
            await client.close()
