"""Arcade.dev tool integration for deepagents.

Simple Tavily-style integration - just two functions that work directly.

Example:
    >>> from deepagents import create_deep_agent, use_arcade_tool, list_arcade_tools
    >>>
    >>> agent = create_deep_agent(
    ...     tools=[use_arcade_tool, list_arcade_tools],
    ...     system_prompt="Help users manage their calendar.",
    ... )

Credentials:
    Set ARCADE_API_KEY environment variable, or the library will look for
    credentials in ~/.arcade/credentials.yaml (created by `arcade login`).
"""

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arcadepy import Arcade

# Lazy client and credentials initialization
_arcade_client: "Arcade | None" = None
_arcade_credentials: dict[str, str] | None = None


def _load_credentials_from_file() -> dict[str, str]:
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


def _get_credentials() -> dict[str, str]:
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
        _arcade_credentials = _load_credentials_from_file()
        return _arcade_credentials
    except FileNotFoundError:
        msg = (
            "ARCADE_API_KEY not set and ~/.arcade/credentials.yaml not found. "
            "Either set ARCADE_API_KEY or run `arcade login`."
        )
        raise RuntimeError(msg) from None
    except (ImportError, ValueError) as e:
        raise RuntimeError(str(e)) from None


def _get_client() -> "Arcade":
    """Get or create the Arcade client (lazy initialization).

    Returns:
        Arcade client instance.

    Raises:
        RuntimeError: If credentials not available or arcadepy not installed.
    """
    global _arcade_client

    if _arcade_client is None:
        try:
            from arcadepy import Arcade
        except ImportError as err:
            msg = "arcadepy is required. Install with: pip install arcadepy"
            raise RuntimeError(msg) from err

        credentials = _get_credentials()
        _arcade_client = Arcade(api_key=credentials["api_key"])

    return _arcade_client


def _get_default_user_id() -> str:
    """Get the default user ID from credentials.

    Returns:
        User ID (email from credentials file or ARCADE_USER_ID env var).
    """
    try:
        credentials = _get_credentials()
        return credentials["user_id"]
    except RuntimeError:
        return "default"


def _extract_tool_info(tool: Any) -> dict[str, Any]:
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


def list_arcade_tools(toolkit: str | None = None) -> dict[str, Any]:
    """List available Arcade tools.

    Use this to discover tools before calling `use_arcade_tool`.
    Returns tool names, descriptions, and required inputs.

    Args:
        toolkit: Optional toolkit name to filter (e.g., "GoogleCalendar", "Gmail", "Slack").
                 If not provided, lists all tools (may be slow).

    Returns:
        Dictionary with:
        - tools: List of tool info dicts with name, description, inputs
        - count: Number of tools found
        - error: Error message if failed

    Common toolkits:
        - GoogleCalendar: ListEvents, CreateEvent, UpdateEvent, DeleteEvent
        - Gmail: SendEmail, ListEmails, WriteDraftEmail
        - Slack: PostMessage, ListChannels

    Example:
        >>> list_arcade_tools("GoogleCalendar")
        {"tools": [{"name": "GoogleCalendar.ListEvents", ...}], "count": 7}
    """
    try:
        client = _get_client()
    except RuntimeError as e:
        return {"error": str(e), "tools": [], "count": 0}

    tools_list = []

    try:
        # Paginate through all tools
        offset = 0
        limit = 100

        while True:
            if toolkit:
                page = client.tools.list(toolkit=toolkit, limit=limit, offset=offset)
            else:
                page = client.tools.list(limit=limit, offset=offset)

            items = list(page)
            if not items:
                break

            for tool in items:
                tools_list.append(_extract_tool_info(tool))

            # If fewer than limit, we've reached the end
            if len(items) < limit:
                break

            offset += limit

    except Exception as e:
        return {"error": f"Failed to list tools: {e}", "tools": [], "count": 0}

    return {
        "tools": sorted(tools_list, key=lambda x: x["name"]),
        "count": len(tools_list),
    }


def use_arcade_tool(
    tool_name: str,
    inputs: dict[str, Any] | str,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Execute an Arcade tool by name.

    Use `list_arcade_tools` first to discover available tools and their inputs.
    When authorization is required, returns auth_url - user must visit it and retry.

    Args:
        tool_name: Full tool name (e.g., "GoogleCalendar.ListEvents", "Gmail.SendEmail")
        inputs: Dictionary of inputs, or JSON string. Check list_arcade_tools for required inputs.
        user_id: User ID for authorization tracking. Defaults to email from credentials.

    Returns:
        Dictionary with:
        - success: bool - Whether execution succeeded
        - result: Any - The tool's output (if successful)
        - error: str - Error message (if failed)
        - auth_required: bool - True if OAuth needed
        - auth_url: str - URL to authorize (if auth_required)

    Examples:
        >>> use_arcade_tool("GoogleCalendar.ListEvents", {
        ...     "min_end_datetime": "2025-01-01T00:00:00Z",
        ...     "max_start_datetime": "2025-01-07T23:59:59Z",
        ... })

        >>> use_arcade_tool("Gmail.SendEmail", {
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
            return {"success": False, "error": f"Invalid JSON: {inputs}", "result": None}

    try:
        client = _get_client()
    except RuntimeError as e:
        return {"success": False, "error": str(e), "result": None}

    # Use default user_id from credentials if not provided
    if user_id is None:
        user_id = _get_default_user_id()

    # Import here to avoid issues when arcadepy not installed
    import arcadepy

    try:
        result = client.tools.execute(
            tool_name=tool_name,
            input=inputs,
            user_id=user_id,
        )
    except arcadepy.PermissionDeniedError:
        # Need authorization - get auth URL
        try:
            auth_response = client.tools.authorize(tool_name=tool_name, user_id=user_id)
            auth_url = getattr(auth_response, "url", str(auth_response))

            # Print auth URL so user sees it
            print("\n" + "=" * 60)
            print("AUTHORIZATION REQUIRED")
            print("=" * 60)
            print(f"\nTo use {tool_name}, visit:")
            print(f"\n  {auth_url}\n")
            print("Complete authorization, then retry.")
            print("=" * 60 + "\n")

            return {
                "success": False,
                "auth_required": True,
                "auth_url": auth_url,
                "error": f"Authorization required. Visit: {auth_url}",
                "result": None,
            }
        except arcadepy.PermissionDeniedError:
            # Already have a pending auth request
            return {
                "success": False,
                "auth_required": True,
                "error": "Authorization pending. Complete the OAuth flow and retry.",
                "result": None,
            }
        except Exception as e:
            return {"success": False, "error": f"Failed to get auth URL: {e}", "result": None}

    except Exception as e:
        return {"success": False, "error": f"Execution error: {e}", "result": None}

    # Process result
    if hasattr(result, "success") and result.success is False:
        error_msg = "Unknown error"
        if hasattr(result, "output") and hasattr(result.output, "error"):
            error_msg = result.output.error
        return {"success": False, "error": error_msg, "result": None}

    # Extract value
    output_value = None
    if hasattr(result, "output") and hasattr(result.output, "value"):
        output_value = result.output.value

    return {"success": True, "result": output_value, "error": None}


__all__ = ["list_arcade_tools", "use_arcade_tool"]
