"""Custom tools for the CLI agent.

Includes:
- Web search (Tavily)
- HTTP requests
- URL fetching
- Arcade tools (Google Calendar, Gmail, Slack, etc.)
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import requests
from markdownify import markdownify
from tavily import TavilyClient

from deepagents_cli.config import console, settings

if TYPE_CHECKING:
    from arcadepy import Arcade

# =============================================================================
# Tavily Web Search
# =============================================================================

# Initialize Tavily client if API key is available
tavily_client = TavilyClient(api_key=settings.tavily_api_key) if settings.has_tavily else None


def web_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """Search the web using Tavily for current information and documentation.

    This tool searches the web and returns relevant results. After receiving results,
    you MUST synthesize the information into a natural, helpful response for the user.

    Args:
        query: The search query (be specific and detailed)
        max_results: Number of results to return (default: 5)
        topic: Search topic type - "general" for most queries, "news" for current events
        include_raw_content: Include full page content (warning: uses more tokens)

    Returns:
        Dictionary containing:
        - results: List of search results, each with:
            - title: Page title
            - url: Page URL
            - content: Relevant excerpt from the page
            - score: Relevance score (0-1)
        - query: The original search query

    IMPORTANT: After using this tool:
    1. Read through the 'content' field of each result
    2. Extract relevant information that answers the user's question
    3. Synthesize this into a clear, natural language response
    4. Cite sources by mentioning the page titles or URLs
    5. NEVER show the raw JSON to the user - always provide a formatted response
    """
    if tavily_client is None:
        return {
            "error": "Tavily API key not configured. Please set TAVILY_API_KEY environment variable.",
            "query": query,
        }

    try:
        return tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )
    except Exception as e:
        return {"error": f"Web search error: {e!s}", "query": query}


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
    """Make HTTP requests to APIs and web services.

    Args:
        url: Target URL
        method: HTTP method (GET, POST, PUT, DELETE, etc.)
        headers: HTTP headers to include
        data: Request body data (string or dict)
        params: URL query parameters
        timeout: Request timeout in seconds

    Returns:
        Dictionary with response data including status, headers, and content
    """
    try:
        kwargs: dict[str, Any] = {"url": url, "method": method.upper(), "timeout": timeout}

        if headers:
            kwargs["headers"] = headers
        if params:
            kwargs["params"] = params
        if data:
            if isinstance(data, dict):
                kwargs["json"] = data
            else:
                kwargs["data"] = data

        response = requests.request(**kwargs)

        try:
            content = response.json()
        except Exception:
            content = response.text

        return {
            "success": response.status_code < 400,
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "content": content,
            "url": response.url,
        }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "status_code": 0,
            "headers": {},
            "content": f"Request timed out after {timeout} seconds",
            "url": url,
        }
    except requests.exceptions.RequestException as e:
        return {
            "success": False,
            "status_code": 0,
            "headers": {},
            "content": f"Request error: {e!s}",
            "url": url,
        }
    except Exception as e:
        return {
            "success": False,
            "status_code": 0,
            "headers": {},
            "content": f"Error making request: {e!s}",
            "url": url,
        }


def fetch_url(url: str, timeout: int = 30) -> dict[str, Any]:
    """Fetch content from a URL and convert HTML to markdown format.

    This tool fetches web page content and converts it to clean markdown text,
    making it easy to read and process HTML content. After receiving the markdown,
    you MUST synthesize the information into a natural, helpful response for the user.

    Args:
        url: The URL to fetch (must be a valid HTTP/HTTPS URL)
        timeout: Request timeout in seconds (default: 30)

    Returns:
        Dictionary containing:
        - success: Whether the request succeeded
        - url: The final URL after redirects
        - markdown_content: The page content converted to markdown
        - status_code: HTTP status code
        - content_length: Length of the markdown content in characters

    IMPORTANT: After using this tool:
    1. Read through the markdown content
    2. Extract relevant information that answers the user's question
    3. Synthesize this into a clear, natural language response
    4. NEVER show the raw markdown to the user unless specifically requested
    """
    try:
        response = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (compatible; DeepAgents/1.0)"},
        )
        response.raise_for_status()

        # Convert HTML content to markdown
        markdown_content = markdownify(response.text)

        return {
            "url": str(response.url),
            "markdown_content": markdown_content,
            "status_code": response.status_code,
            "content_length": len(markdown_content),
        }
    except Exception as e:
        return {"error": f"Fetch URL error: {e!s}", "url": url}


# =============================================================================
# Arcade Tools (Google Calendar, Gmail, Slack, etc.)
# =============================================================================

# Lazy client and credentials initialization
_arcade_client: "Arcade | None" = None
_arcade_credentials: dict[str, str] | None = None


def _load_arcade_credentials_from_file() -> dict[str, str]:
    """Load credentials from ~/.arcade/credentials.yaml.

    Returns:
        Dictionary with 'api_key' and 'user_id' (email).

    Raises:
        FileNotFoundError: If credentials file doesn't exist.
        ValueError: If credentials file is malformed.
    """
    credentials_path = Path.home() / ".arcade" / "credentials.yaml"

    if not credentials_path.exists():
        msg = f"Credentials file not found: {credentials_path}"
        raise FileNotFoundError(msg)

    try:
        import yaml
    except ImportError as err:
        msg = "PyYAML is required to read credentials file. Install with: pip install pyyaml"
        raise ImportError(msg) from err

    with open(credentials_path) as f:
        data = yaml.safe_load(f)

    # Extract credentials from YAML structure
    try:
        api_key = data["cloud"]["api"]["key"]
        user_email = data["cloud"]["user"]["email"]
    except (KeyError, TypeError) as err:
        msg = f"Malformed credentials file: {credentials_path}"
        raise ValueError(msg) from err

    return {"api_key": api_key, "user_id": user_email}


def _get_arcade_credentials() -> dict[str, str]:
    """Get Arcade credentials from environment or credentials file.

    Priority:
    1. ARCADE_API_KEY and ARCADE_USER_ID environment variables
    2. ~/.arcade/credentials.yaml file

    Returns:
        Dictionary with 'api_key' and 'user_id'.

    Raises:
        RuntimeError: If no credentials found.
    """
    global _arcade_credentials

    if _arcade_credentials is not None:
        return _arcade_credentials

    # Try environment variables first
    api_key = os.environ.get("ARCADE_API_KEY")
    user_id = os.environ.get("ARCADE_USER_ID", "default")

    if api_key:
        _arcade_credentials = {"api_key": api_key, "user_id": user_id}
        return _arcade_credentials

    # Fall back to credentials file
    try:
        _arcade_credentials = _load_arcade_credentials_from_file()
        return _arcade_credentials
    except FileNotFoundError:
        msg = (
            "ARCADE_API_KEY not set and ~/.arcade/credentials.yaml not found. "
            "Either set ARCADE_API_KEY or run `arcade login`."
        )
        raise RuntimeError(msg) from None
    except (ImportError, ValueError) as e:
        raise RuntimeError(str(e)) from None


def _get_arcade_client() -> "Arcade":
    """Get or create the Arcade client (lazy initialization)."""
    global _arcade_client

    if _arcade_client is None:
        try:
            from arcadepy import Arcade
        except ImportError as err:
            msg = "arcadepy is required. Install with: pip install arcadepy"
            raise RuntimeError(msg) from err

        credentials = _get_arcade_credentials()
        _arcade_client = Arcade(api_key=credentials["api_key"])

    return _arcade_client


def _get_arcade_user_id() -> str:
    """Get the default user ID from credentials.

    Returns:
        User ID (email from credentials file or ARCADE_USER_ID env var).
    """
    try:
        credentials = _get_arcade_credentials()
        return credentials["user_id"]
    except RuntimeError:
        return "default"


def _prompt_for_arcade_authorization(tool_name: str, auth_url: str) -> bool:
    """Prompt user to complete OAuth authorization in browser.

    Works on both Unix and Windows terminals.

    Args:
        tool_name: Name of the tool requiring authorization
        auth_url: URL for user to complete OAuth flow

    Returns:
        True if user confirms authorization was completed, False otherwise
    """
    from rich import box
    from rich.panel import Panel

    # Display authorization info
    console.print(
        Panel(
            f"[bold yellow]Authorization Required[/bold yellow]\n\n"
            f"Tool: [cyan]{tool_name}[/cyan]\n\n"
            f"Please visit this URL to authorize:\n"
            f"[blue underline]{auth_url}[/blue underline]\n\n"
            f"[dim]Complete the authorization in your browser, then confirm below.[/dim]",
            border_style="yellow",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )

    # Try Unix-style raw input first, fall back to simple input
    try:
        import termios
        import tty  # noqa: F401

        return _unix_prompt_selection()
    except ImportError:
        # Windows or non-TTY environment
        return _simple_prompt()
    except (termios.error, AttributeError):
        # Non-TTY environment
        return _simple_prompt()


def _unix_prompt_selection() -> bool:
    """Unix-style arrow key selection prompt."""
    import termios
    import tty

    options = ["I completed authorization", "Cancel"]
    selected = 0

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setraw(fd)
        sys.stdout.write("\033[?25l")  # Hide cursor
        sys.stdout.flush()

        first_render = True

        while True:
            if not first_render:
                sys.stdout.write("\033[2A\r")  # Move up 2 lines

            first_render = False

            for i, option in enumerate(options):
                sys.stdout.write("\r\033[K")  # Clear line

                if i == selected:
                    color = "\033[1;32m" if option == "I completed authorization" else "\033[1;31m"
                    sys.stdout.write(f"{color}> {option}\033[0m\n")
                else:
                    sys.stdout.write(f"\033[2m  {option}\033[0m\n")

            sys.stdout.flush()

            char = sys.stdin.read(1)

            if char == "\x1b":  # ESC sequence
                next1 = sys.stdin.read(1)
                next2 = sys.stdin.read(1)
                if next1 == "[":
                    if next2 == "B":  # Down
                        selected = (selected + 1) % len(options)
                    elif next2 == "A":  # Up
                        selected = (selected - 1) % len(options)
            elif char in {"\r", "\n"}:  # Enter
                sys.stdout.write("\r\n")
                break
            elif char == "\x03":  # Ctrl+C
                sys.stdout.write("\r\n")
                raise KeyboardInterrupt

    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        sys.stdout.write("\033[?25h")  # Show cursor
        sys.stdout.flush()

    return selected == 0


def _simple_prompt() -> bool:
    """Simple fallback prompt for Windows/non-TTY environments."""
    console.print("\n[dim]Press Enter after completing authorization, or 'c' to cancel:[/dim]")
    response = input().strip().lower()
    return response != "c"


def _extract_arcade_tool_info(tool: Any) -> dict[str, Any]:
    """Extract tool information into a serializable dict.

    Args:
        tool: Arcade tool object from API.

    Returns:
        Dictionary with name, description, and inputs.
    """
    # Use qualified_name for full name (e.g., "GoogleCalendar.ListEvents")
    tool_name = getattr(tool, "qualified_name", "") or getattr(tool, "name", "") or ""
    tool_info: dict[str, Any] = {
        "name": tool_name,
        "description": getattr(tool, "description", "") or "",
    }

    # Include input parameters if available
    if hasattr(tool, "input") and tool.input:
        input_schema = tool.input
        if hasattr(input_schema, "parameters") and input_schema.parameters:
            params = []
            for param in input_schema.parameters:
                param_info: dict[str, Any] = {
                    "name": getattr(param, "name", ""),
                    "required": getattr(param, "required", False),
                }
                if hasattr(param, "description") and param.description:
                    param_info["description"] = param.description
                if hasattr(param, "value_schema") and param.value_schema:
                    param_info["type"] = getattr(param.value_schema, "val_type", "string")
                params.append(param_info)
            tool_info["inputs"] = params

    return tool_info


def list_external_tools(toolkit_filter: str | None = None) -> str:
    """List available external Arcade tools.

    Use this to discover what Arcade tools are available before calling use_external_tool.
    Returns tool names, descriptions, and required inputs.

    Args:
        toolkit_filter: Optional toolkit name to filter (e.g., "GoogleCalendar", "Gmail", "Slack")

    Returns:
        JSON string with list of available tools, each containing:
        - name: Full tool name (e.g., "GoogleCalendar.ListEvents")
        - description: What the tool does
        - inputs: List of input parameters with name, required, description, type

    Common toolkits:
        - GoogleCalendar: ListEvents, CreateEvent, UpdateEvent, DeleteEvent
        - Gmail: SendEmail, ListEmails, WriteDraftEmail
        - Slack: PostMessage, ListChannels
    """
    try:
        client = _get_arcade_client()
    except RuntimeError as e:
        return json.dumps({"error": str(e), "tools": [], "count": 0})

    tools_list = []

    try:
        # Paginate through all tools
        offset = 0
        limit = 100

        while True:
            if toolkit_filter:
                page = client.tools.list(toolkit=toolkit_filter, limit=limit, offset=offset)
            else:
                page = client.tools.list(limit=limit, offset=offset)

            items = list(page)
            if not items:
                break

            for tool in items:
                tools_list.append(_extract_arcade_tool_info(tool))

            # If fewer than limit, we've reached the end
            if len(items) < limit:
                break

            offset += limit

    except Exception as e:
        return json.dumps({"error": f"Failed to list tools: {e}", "tools": [], "count": 0})

    return json.dumps({
        "tools": sorted(tools_list, key=lambda x: x["name"]),
        "count": len(tools_list),
    })


def use_external_tool(
    tool_name: str,
    inputs: dict[str, Any] | str,
    user_id: str | None = None,
) -> str:
    """Execute an external Arcade tool by name.

    Use `list_external_tools` first to discover available tools and their inputs.
    When authorization is required, you'll be prompted to complete OAuth in your browser.

    Args:
        tool_name: Full tool name (e.g., "GoogleCalendar.ListEvents", "Gmail.SendEmail")
        inputs: Dictionary of inputs, or JSON string. Check list_external_tools for required inputs.
        user_id: User ID for authorization tracking. Defaults to email from credentials.

    Returns:
        JSON string with:
        - success: bool - Whether execution succeeded
        - result: Any - The tool's output (if successful)
        - error: str - Error message (if failed)
        - auth_required: bool - True if OAuth needed
        - auth_url: str - URL to authorize (if auth_required)

    Examples:
        >>> use_external_tool("GoogleCalendar.ListEvents", {
        ...     "min_end_datetime": "2025-01-01T00:00:00Z",
        ...     "max_start_datetime": "2025-01-07T23:59:59Z",
        ... })

        >>> use_external_tool("Gmail.SendEmail", {
        ...     "to": "user@example.com",
        ...     "subject": "Hello",
        ...     "body": "Hi there!"
        ... })
    """
    # Parse inputs if JSON string
    if isinstance(inputs, str):
        try:
            inputs = json.loads(inputs)
        except json.JSONDecodeError:
            return json.dumps({"success": False, "error": f"Invalid JSON: {inputs}", "result": None})

    try:
        client = _get_arcade_client()
    except RuntimeError as e:
        return json.dumps({"success": False, "error": str(e), "result": None})

    # Use default user_id from credentials if not provided
    if user_id is None:
        user_id = _get_arcade_user_id()

    import arcadepy

    try:
        result = client.tools.execute(
            tool_name=tool_name,
            input=inputs,
            user_id=user_id,
        )
    except arcadepy.PermissionDeniedError:
        # Need authorization
        try:
            auth_response = client.tools.authorize(tool_name=tool_name, user_id=user_id)
            auth_url = getattr(auth_response, "url", str(auth_response))

            # Prompt user with interactive UI
            if not _prompt_for_arcade_authorization(tool_name, auth_url):
                return json.dumps({
                    "success": False,
                    "auth_required": True,
                    "auth_url": auth_url,
                    "error": "Authorization cancelled",
                    "result": None,
                })

            # Wait briefly for auth to propagate
            console.print("[dim]Verifying authorization...[/dim]")
            time.sleep(2)

            # Retry execution
            try:
                result = client.tools.execute(
                    tool_name=tool_name,
                    input=inputs,
                    user_id=user_id,
                )
            except arcadepy.PermissionDeniedError:
                return json.dumps({
                    "success": False,
                    "auth_required": True,
                    "auth_url": auth_url,
                    "error": "Authorization not completed. Please try again.",
                    "result": None,
                })

        except arcadepy.PermissionDeniedError:
            # Already have a pending auth request
            return json.dumps({
                "success": False,
                "auth_required": True,
                "error": "Authorization pending. Complete the OAuth flow and retry.",
                "result": None,
            })
        except Exception as e:
            return json.dumps({"success": False, "error": f"Failed to get auth URL: {e}", "result": None})

    except Exception as e:
        return json.dumps({"success": False, "error": f"Execution error: {e}", "result": None})

    # Process result
    if hasattr(result, "success") and result.success is False:
        error_msg = "Unknown error"
        if hasattr(result, "output") and hasattr(result.output, "error"):
            error_msg = result.output.error
        return json.dumps({"success": False, "error": error_msg, "result": None})

    # Extract value
    output_value = None
    if hasattr(result, "output") and hasattr(result.output, "value"):
        output_value = result.output.value

    return json.dumps({"success": True, "result": output_value, "error": None}, default=str)


def has_arcade_credentials() -> bool:
    """Check if Arcade credentials are available.

    Returns:
        True if credentials are available (env var or credentials file), False otherwise.
    """
    try:
        _get_arcade_credentials()
        return True
    except RuntimeError:
        return False
