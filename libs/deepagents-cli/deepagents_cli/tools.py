"""CLI agent tools: HTTP, web search, and MCP external tools.

This module provides the tool functions available to the deepagents CLI agent:
- MCP tools: Connect to MCP servers (Arcade, custom) for external integrations
- Web tools: Search and fetch web content
- HTTP tools: Make HTTP requests

The MCP server (deepagents-mcp) handles tool discovery, selection,
and execution. This module provides a generic mcp_call interface
that works with any configured MCP server.

MCP Connection Management:
    Uses MCPClientManager to maintain persistent connections in a
    background thread. This eliminates the ~3s startup overhead
    for each tool call by keeping the server process alive.
"""

import json
import sys
from typing import Any

import requests
from markdownify import markdownify

from deepagents_cli.config import console

# HTTP status code threshold for success (< 400 is success)
HTTP_ERROR_THRESHOLD = 400


# =============================================================================
# MCP Tools
# =============================================================================


def _get_manager() -> "MCPClientManager":
    """Get the singleton MCPClientManager instance.

    Returns:
        MCPClientManager: The manager with persistent connections.
    """
    from deepagents_cli.mcp_client_manager import MCPClientManager

    return MCPClientManager.get_instance()


def list_mcp_servers() -> str:
    """List all configured MCP servers.

    Returns:
        JSON string with server list: {"servers": [...], "count": N}
    """
    from deepagents_cli.mcp_config import get_config

    servers = [
        {"name": s.name, "type": s.server_type, "description": s.description}
        for s in get_config().all()
    ]
    return json.dumps({"servers": servers, "count": len(servers)})


def list_server_tools(server: str | None = None) -> str:
    """List tools available on an MCP server using MCP protocol discovery.

    Works with ANY MCP server, not just Arcade. Uses the MCP protocol's
    built-in tool discovery mechanism.

    Uses persistent connection via MCPClientManager for performance.

    Args:
        server: MCP server name. Defaults to "arcade" or first configured.

    Returns:
        JSON string with tool list: {"tools": [...], "server": "name", "count": N}

    Examples:
        >>> # List tools on default (arcade) server
        >>> list_server_tools()

        >>> # List tools on a custom server
        >>> list_server_tools(server="my-custom-server")
    """
    try:
        manager = _get_manager()
        tools = manager.list_tools(server)

        # Get the actual server name for response
        from deepagents_cli.mcp_config import get_config

        config = get_config()
        srv = config.get(server) if server else None
        if not srv:
            srv = config.get("arcade") or (config.all()[0] if config.all() else None)
        server_name = srv.name if srv else (server or "arcade")

        return json.dumps({
            "tools": tools,
            "server": server_name,
            "count": len(tools),
        })
    except (RuntimeError, ConnectionError, TimeoutError, ValueError) as e:
        return json.dumps({"error": str(e), "tools": []})


def mcp_call(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    server: str | None = None,
) -> str:
    """Call any tool on an MCP server.

    This is the primary interface for external tool execution. It can call
    any tool on any configured MCP server.

    Uses persistent connection via MCPClientManager for performance.
    First call: ~3s (connection setup)
    Subsequent calls: ~0.5s (reuses connection)

    Args:
        tool_name: MCP tool to call. For the arcade server, common tools are:
            - "discover_tools": List available tools
            - "select_tools": LLM-based server selection
            - "get_tool_schemas": Get tool input schemas
            - "execute_tool": Execute an Arcade tool
        arguments: Arguments to pass to the tool.
        server: MCP server name. Defaults to "arcade" or first configured.

    Returns:
        JSON string with the tool result.

    Examples:
        >>> # Discover tools on arcade server
        >>> mcp_call("discover_tools", {"server": "GoogleCalendar"})

        >>> # Execute a tool
        >>> mcp_call("execute_tool", {
        ...     "tool_name": "GoogleCalendar.CreateEvent",
        ...     "inputs": {"summary": "Meeting", "start": "..."}
        ... })

        >>> # Call a custom MCP server
        >>> mcp_call("my_tool", {"input": "data"}, server="my-server")
    """
    import time

    arguments = arguments or {}

    try:
        manager = _get_manager()
        result = manager.call_tool(server, tool_name, arguments)

        # Handle OAuth for execute_tool (Arcade-specific)
        # Tool name can be "execute_tool" or "DeepagentsArcade_ExecuteTool"
        is_execute = "execute" in tool_name.lower() and isinstance(result, dict)
        has_auth = result.get("auth_required") and result.get("auth_url")

        if is_execute and has_auth:
            arcade_tool = arguments.get("tool_name", "tool")
            if _prompt_auth(arcade_tool, result["auth_url"]):
                time.sleep(2)  # Wait for user to complete OAuth
                # Retry after OAuth
                result = manager.call_tool(server, tool_name, arguments)

        return json.dumps(result)
    except (RuntimeError, ConnectionError, TimeoutError, ValueError) as e:
        return json.dumps({"error": str(e)})


def _prompt_auth(tool_name: str, auth_url: str) -> bool:
    """Prompt user for OAuth authorization.

    Displays a panel asking the user to complete OAuth in their browser.

    Args:
        tool_name: Name of the tool requiring authorization.
        auth_url: OAuth URL to display to the user.

    Returns:
        True if the user pressed Enter to continue, False otherwise.
    """
    from rich import box
    from rich.panel import Panel

    console.print(
        Panel(
            f"[bold yellow]Authorization Required[/bold yellow]\n\n"
            f"Tool: [cyan]{tool_name}[/cyan]\n\n"
            f"Visit: [blue underline]{auth_url}[/blue underline]\n\n"
            "[dim]Complete auth in browser, then press Enter.[/dim]",
            border_style="yellow",
            box=box.ROUNDED,
        )
    )

    try:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            char = sys.stdin.read(1)
            return char in {"\r", "\n"}
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except (ImportError, AttributeError):
        # Fallback for non-Unix systems
        input()
        return True


def has_external_tools() -> bool:
    """Check if any MCP servers are configured.

    Returns:
        True if at least one MCP server is available.
    """
    from deepagents_cli.mcp_config import get_config

    return len(get_config().all()) > 0


def clear_mcp_cache() -> None:
    """Clear cached MCP clients and reload configuration.

    Call this after modifying ~/.deepagents/mcp_servers.json to
    pick up the new configuration.
    """
    from deepagents_cli.mcp_client_manager import MCPClientManager
    from deepagents_cli.mcp_config import reload_config

    # Clear the manager's client cache
    if MCPClientManager._instance is not None:
        MCPClientManager._instance.clear_cache()

    reload_config()


# =============================================================================
# Web Search
# =============================================================================


def web_search(query: str, max_results: int = 5) -> dict:
    """Search the web via Google using the Arcade GoogleSearch tool.

    Args:
        query: Search query string.
        max_results: Maximum number of results to return (default: 5).

    Returns:
        Dictionary with "results" list or "error" message.
        Each result has "title", "url", and "content" fields.
    """
    try:
        result = json.loads(
            mcp_call("execute_tool", {
                "tool_name": "GoogleSearch.Search",
                "inputs": {"query": query, "n_results": max_results},
            })
        )

        if not result.get("success"):
            return {"error": result.get("error", "Search failed"), "query": query}

        raw = result.get("result", [])
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                raw = []

        if isinstance(raw, dict) and "organic_results" in raw:
            raw = raw["organic_results"]

        results = [
            {
                "title": r.get("title", ""),
                "url": r.get("link", r.get("url", "")),
                "content": r.get("snippet", r.get("description", "")),
            }
            for r in (raw if isinstance(raw, list) else [])
        ]
        return {"results": results, "query": query}

    except (json.JSONDecodeError, RuntimeError) as e:
        return {"error": str(e), "query": query}


# =============================================================================
# HTTP Tools
# =============================================================================


def http_request(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: str | dict | None = None,
    params: dict[str, str] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Make an HTTP request.

    Args:
        url: The URL to request.
        method: HTTP method (GET, POST, PUT, DELETE, etc.).
        headers: Optional request headers.
        data: Request body - string for raw data, dict for JSON.
        params: URL query parameters.
        timeout: Request timeout in seconds.

    Returns:
        Dictionary with:
        - success: True if status < 400
        - status_code: HTTP status code
        - headers: Response headers
        - content: Response body (parsed JSON or text)
        - url: Final URL after redirects
    """
    try:
        resp = requests.request(
            method=method.upper(),
            url=url,
            headers=headers or {},
            params=params or {},
            data=data if isinstance(data, str) else None,
            json=data if isinstance(data, dict) else None,
            timeout=timeout,
        )

        try:
            content = resp.json()
        except (json.JSONDecodeError, ValueError):
            content = resp.text

        return {
            "success": resp.status_code < HTTP_ERROR_THRESHOLD,
            "status_code": resp.status_code,
            "headers": dict(resp.headers),
            "content": content,
            "url": str(resp.url),
        }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "status_code": 0,
            "content": f"Timeout ({timeout}s)",
            "url": url,
        }
    except requests.exceptions.RequestException as e:
        return {"success": False, "status_code": 0, "content": str(e), "url": url}


def fetch_url(url: str, timeout: int = 30) -> dict[str, Any]:
    """Fetch a URL and convert HTML content to markdown.

    Useful for extracting readable content from web pages.

    Args:
        url: The URL to fetch.
        timeout: Request timeout in seconds.

    Returns:
        Dictionary with:
        - url: Final URL after redirects
        - markdown_content: HTML converted to markdown
        - status_code: HTTP status code
        - content_length: Length of markdown content

        On error, returns {"error": "...", "url": "..."}
    """
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (compatible; DeepAgents/1.0)"},
        )
        resp.raise_for_status()
        md = markdownify(resp.text)
        return {
            "url": str(resp.url),
            "markdown_content": md,
            "status_code": resp.status_code,
            "content_length": len(md),
        }
    except requests.exceptions.RequestException as e:
        return {"error": str(e), "url": url}
