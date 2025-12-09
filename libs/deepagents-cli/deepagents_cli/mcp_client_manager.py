"""Persistent MCP client manager with background event loop.

This module provides a singleton MCPClientManager that maintains
persistent MCP connections in a background thread. This eliminates
the ~3 second startup overhead for each tool call by keeping the
MCP server process alive across multiple invocations.

Architecture:
    Main Thread                    Background Thread
        |                               |
        |  submit_task(coro) ------>    |  event_loop.run_forever()
        |                               |     - MCP clients connected
        |  <------ Future.result()      |     - handles tool calls
        |                               |

Example:
    >>> from deepagents_cli.mcp_client_manager import MCPClientManager
    >>>
    >>> manager = MCPClientManager.get_instance()
    >>> result = manager.call_tool("arcade", "discover_tools", {"server": "Google"})
    >>> tools = manager.list_tools("arcade")
    >>> manager.shutdown()
"""

import asyncio
import atexit
import threading
from typing import Any


class MCPClientManager:
    """Manages persistent MCP clients in a background thread.

    Uses a dedicated thread with its own event loop to maintain
    persistent connections to MCP servers. Tool calls from the
    main thread are submitted to this event loop and executed
    without crossing async boundaries.

    This singleton pattern ensures only one background thread
    exists for the entire CLI session.

    Attributes:
        _instance: Singleton instance.
        _thread: Background thread running the event loop.
        _loop: Event loop running in the background thread.
        _clients: Map of server name to connected MCPClient.
        _lock: Threading lock for client initialization.
    """

    _instance: "MCPClientManager | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        """Initialize the client manager.

        Creates a background thread with a new event loop.
        The event loop starts running immediately.
        """
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: dict[str, Any] = {}  # server_name -> MCPClient
        self._client_lock = asyncio.Lock()
        self._started = False
        self._shutting_down = False

    @classmethod
    def get_instance(cls) -> "MCPClientManager":
        """Get or create the singleton instance.

        Returns:
            The singleton MCPClientManager instance with
            the background thread started.
        """
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
                cls._instance._start()
            return cls._instance

    def _start(self) -> None:
        """Start the background thread and event loop.

        Creates a new thread and event loop if not already started.
        Registers shutdown on interpreter exit.
        """
        if self._started:
            return

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="mcp-client-manager",
            daemon=True,  # Don't block interpreter exit
        )
        self._thread.start()
        self._started = True

        # Register cleanup on exit
        atexit.register(self.shutdown)

    def _run_loop(self) -> None:
        """Run the event loop in the background thread.

        This method blocks until the loop is stopped.
        """
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coro) -> Any:
        """Submit a coroutine to the background loop and wait for result.

        Args:
            coro: Coroutine to execute in the background thread.

        Returns:
            The result of the coroutine.

        Raises:
            RuntimeError: If the manager is shutting down.
            Exception: Any exception raised by the coroutine.
        """
        if self._shutting_down or self._loop is None:
            msg = "MCPClientManager is shutting down"
            raise RuntimeError(msg)

        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()  # Blocks until complete

    async def _get_client(self, server_name: str) -> Any:
        """Get or create an MCPClient for a server.

        Uses lazy initialization - clients are created on first use
        and cached for subsequent calls.

        Args:
            server_name: Name of the MCP server.

        Returns:
            Connected MCPClient instance.

        Raises:
            ValueError: If the server is not configured.
        """
        from deepagents_cli.mcp_config import get_config
        from deepagents_mcp import HTTPTransport, MCPClient, StdioTransport

        async with self._client_lock:
            if server_name in self._clients:
                return self._clients[server_name]

            config = get_config()
            server = config.get(server_name)
            if not server:
                # Try default server
                server = config.get("arcade") or (
                    config.all()[0] if config.all() else None
                )
                if not server:
                    msg = f"MCP server '{server_name}' not found"
                    raise ValueError(msg)
                server_name = server.name

            # Create transport based on server type
            if server.server_type == "http":
                transport = HTTPTransport(
                    url=server.url,
                    api_key=server.api_key,
                )
            else:
                transport = StdioTransport(
                    server_command=server.command,
                    env=server.env,
                )

            client = MCPClient(transport=transport)
            self._clients[server_name] = client
            return client

    def call_tool(
        self,
        server_name: str | None,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict:
        """Call a tool on an MCP server.

        Executes the tool call in the background thread where
        the MCP client connection is maintained.

        Args:
            server_name: Name of the MCP server. If None, uses default.
            tool_name: Name of the tool to call.
            arguments: Arguments to pass to the tool.

        Returns:
            Tool execution result as a dictionary.
        """
        server = server_name or "arcade"

        async def _call() -> dict:
            client = await self._get_client(server)
            return await client.call_tool(tool_name, arguments or {})

        return self._submit(_call())

    def list_tools(self, server_name: str | None = None) -> list[dict]:
        """List tools available on an MCP server.

        Args:
            server_name: Name of the MCP server. If None, uses default.

        Returns:
            List of tool info dicts with 'name' and 'description' keys.
        """
        server = server_name or "arcade"

        async def _list() -> list[dict]:
            client = await self._get_client(server)
            return await client.list_tools()

        return self._submit(_list())

    def shutdown(self) -> None:
        """Shutdown the manager and close all connections.

        Closes all MCP clients and stops the background thread.
        Safe to call multiple times.
        """
        if self._shutting_down:
            return
        self._shutting_down = True

        if self._loop is not None and self._loop.is_running():
            # Close all clients in the background loop
            async def _close_all():
                for client in self._clients.values():
                    try:
                        await client.close()
                    except Exception:
                        pass  # Ignore errors during shutdown
                self._clients.clear()

            try:
                future = asyncio.run_coroutine_threadsafe(_close_all(), self._loop)
                future.result(timeout=5.0)  # Wait up to 5 seconds
            except Exception:
                pass  # Ignore errors during shutdown

            # Stop the event loop
            self._loop.call_soon_threadsafe(self._loop.stop)

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        self._started = False
        MCPClientManager._instance = None

    def clear_cache(self) -> None:
        """Clear cached clients and force reconnection.

        Useful after configuration changes.
        """
        if self._loop is not None and self._loop.is_running():
            async def _clear():
                async with self._client_lock:
                    for client in self._clients.values():
                        try:
                            await client.close()
                        except Exception:
                            pass
                    self._clients.clear()

            try:
                future = asyncio.run_coroutine_threadsafe(_clear(), self._loop)
                future.result(timeout=5.0)
            except Exception:
                pass

