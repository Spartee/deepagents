"""MCP server for Arcade tools using arcade-mcp-server MCPApp.

This module exposes Arcade tools via the MCP protocol, providing
tool discovery, schema retrieval, and execution endpoints.
"""

import json
import logging
import os
import sys
from typing import Annotated

# Suppress all logging BEFORE importing arcade packages
# MCPApp checks for handlers in __init__ and adds its own if none exist
_log_level = os.environ.get("LOGURU_LEVEL", "CRITICAL")
os.environ["LOGURU_LEVEL"] = _log_level

# Configure loguru before arcade_mcp_server imports it
from loguru import logger

# Remove default handler and add a null handler
# This prevents MCPApp from adding its own handler
logger.remove()
# Add a sink that discards all messages but exists so MCPApp sees handlers
logger.add(lambda _: None, level="CRITICAL")

# Also suppress standard logging
logging.getLogger("arcade_mcp_server").setLevel(logging.CRITICAL)
logging.getLogger("arcadepy").setLevel(logging.CRITICAL)

# Now import arcade packages (MCPApp will see our handler and not add its own)
import arcadepy
from arcade_mcp_server import Context, MCPApp
from arcadepy import AsyncArcade

from deepagents_mcp.cache import get_cache
from deepagents_mcp.models import (
    DiscoverToolsResponse,
    GetToolSchemasResponse,
    ToolExecutionResult,
    ToolInfo,
    ToolSchema,
)

# Create the MCP application with logging suppressed
# log_level="CRITICAL" prevents INFO messages during run()
app = MCPApp(name="deepagents_arcade", version="0.1.0", log_level="CRITICAL")


def _get_arcade_servers() -> list[str]:
    """Get configured Arcade MCP servers from environment."""
    servers_env = os.environ.get("ARCADE_TOOLKITS", "")
    return [s.strip() for s in servers_env.split(",") if s.strip()]


def _extract_tool_info(tool_obj: object) -> ToolInfo:
    """Extract tool information from Arcade tool object.

    Args:
        tool_obj: Arcade tool object from API.

    Returns:
        ToolInfo with name, description, and server.
    """
    name = getattr(tool_obj, "qualified_name", "") or getattr(tool_obj, "name", "") or ""
    description = getattr(tool_obj, "description", "") or ""

    # Extract server from name (e.g., "GoogleCalendar.CreateEvent" -> "GoogleCalendar")
    server = name.split(".")[0] if "." in name else ""

    return ToolInfo(name=name, description=description, server=server)


def _extract_tool_schema(tool_obj: object) -> ToolSchema:
    """Extract full tool schema in Anthropic format.

    Args:
        tool_obj: Arcade tool object from API.

    Returns:
        ToolSchema formatted for Anthropic's Claude API.
    """
    qualified_name = getattr(tool_obj, "qualified_name", "") or getattr(tool_obj, "name", "") or ""
    description = getattr(tool_obj, "description", "") or ""

    # Build JSON schema from input parameters
    input_schema: dict = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    if hasattr(tool_obj, "input") and tool_obj.input:
        input_def = tool_obj.input
        if hasattr(input_def, "parameters") and input_def.parameters:
            for param in input_def.parameters:
                param_name = getattr(param, "name", "")
                if not param_name:
                    continue

                param_schema: dict = {}

                # Get type from value_schema
                if hasattr(param, "value_schema") and param.value_schema:
                    val_type = getattr(param.value_schema, "val_type", "string")
                    param_schema["type"] = val_type

                # Add description
                if hasattr(param, "description") and param.description:
                    param_schema["description"] = param.description

                input_schema["properties"][param_name] = param_schema

                # Track required parameters
                if getattr(param, "required", False):
                    input_schema["required"].append(param_name)

    return ToolSchema(name=qualified_name, description=description, input_schema=input_schema)


@app.tool(requires_secrets=["ARCADE_API_KEY"])
async def discover_tools(
    context: Context,
    server: Annotated[
        str | None,
        "Optional MCP server name (e.g., 'GoogleCalendar')",
    ] = None,
) -> Annotated[str, "JSON response with list of tool names"]:
    """Discover available tools from MCP servers.

    Lists all tool names from configured servers or a specific server.

    Returns a list of tool names like:
    - GoogleCalendar.CreateEvent
    - Gmail.SendEmail
    - Slack.PostMessage
    """
    user_id = context.user_id or "default"
    cache = get_cache()

    # Check cache first
    cached_tools = cache.get_tools(user_id, server)
    if cached_tools is not None:
        tool_names = [t.name for t in cached_tools]
        return DiscoverToolsResponse(
            tools=tool_names,
            servers_queried=[server] if server else _get_arcade_servers(),
            count=len(tool_names),
        ).model_dump_json()

    # Determine servers to query
    servers_to_query = [server] if server else _get_arcade_servers()

    if not servers_to_query:
        return DiscoverToolsResponse(
            tools=[],
            servers_queried=[],
            count=0,
        ).model_dump_json()

    # Query Arcade API (uses "toolkit" internally)
    arcade_client = AsyncArcade()
    tools_list: list[ToolInfo] = []

    for srv in servers_to_query:
        offset = 0
        limit = 100

        while True:
            page = await arcade_client.tools.list(toolkit=srv, limit=limit, offset=offset)
            # AsyncArcade returns a paged response - tools are in page.items
            items = page.items if hasattr(page, "items") else []

            if not items:
                break

            tools_list.extend(_extract_tool_info(t) for t in items)

            if len(items) < limit:
                break

            offset += limit

    # Cache the results
    cache.set_tools(user_id, tools_list, server)

    tool_names = [t.name for t in tools_list]
    return DiscoverToolsResponse(
        tools=sorted(tool_names),
        servers_queried=servers_to_query,
        count=len(tool_names),
    ).model_dump_json()


@app.tool(requires_secrets=["ARCADE_API_KEY"])
async def select_tools(
    context: Context,
    task_description: Annotated[str, "What you want to accomplish"],
) -> Annotated[str, "JSON with selected server and all its tools"]:
    """Select relevant MCP server for a task using LLM.

    Uses LLM to pick the best server (e.g., GoogleCalendar, Gmail, Slack)
    for the task, then returns ALL tools from that server.
    """
    servers = _get_arcade_servers()
    if not servers:
        return json.dumps({"server": None, "tools": [], "count": 0})

    # LLM selects which server to use
    selected = await _select_server_with_llm(servers, task_description)

    if not selected:
        return json.dumps({"server": None, "tools": [], "count": 0})

    # Get all tools from that server
    discover_resp = await discover_tools(context, server=selected)
    discover_data = json.loads(discover_resp)
    tools = discover_data.get("tools", [])

    return json.dumps({
        "server": selected,
        "tools": tools,
        "count": len(tools),
    })


async def _select_server_with_llm(
    servers: list[str],
    task_description: str,
) -> str | None:
    """Use LLM to select the most relevant MCP server."""
    from langchain_anthropic import ChatAnthropic

    server_list = ", ".join(servers)
    prompt = f"""Which ONE MCP server is most relevant for this task?

Task: {task_description}

Available servers: {server_list}

Reply with ONLY the server name, nothing else."""

    model = ChatAnthropic(model="claude-sonnet-4-20250514")
    response = await model.ainvoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)

    # Find matching server
    content = content.strip()
    for server in servers:
        if server.lower() == content.lower():
            return server
        if server.lower() in content.lower():
            return server

    return None


@app.tool(requires_secrets=["ARCADE_API_KEY"])
async def get_tool_schemas(
    context: Context,
    tool_names: Annotated[
        list[str],
        "List of tool names to get schemas for (e.g., ['GoogleCalendar.CreateEvent'])",
    ],
) -> Annotated[str, "JSON response with Anthropic-formatted tool schemas"]:
    """Get full tool schemas in Anthropic format for specific tools.

    Given a list of tool names, returns their complete schemas
    formatted for use with Anthropic's Claude API.

    First call discover_tools to get available tool names,
    then call this to get the schemas you need.
    """
    user_id = context.user_id or "default"
    cache = get_cache()

    # Check cache for schemas
    cached_schemas, missing_names = cache.get_schemas_batch(user_id, tool_names)

    if not missing_names:
        # All schemas were cached
        return GetToolSchemasResponse(
            schemas=cached_schemas,
            count=len(cached_schemas),
        ).model_dump_json()

    # Fetch missing schemas from Arcade
    arcade_client = AsyncArcade()
    new_schemas: list[ToolSchema] = []

    for tool_name in missing_names:
        # Parse toolkit from tool name
        if "." not in tool_name:
            continue

        toolkit = tool_name.split(".")[0]

        # List tools for this toolkit to find the specific tool
        page = await arcade_client.tools.list(toolkit=toolkit, limit=100)
        # AsyncArcade returns a paged response - tools are in page.items
        for tool_obj in (page.items if hasattr(page, "items") else []):
            qualified_name = (
                getattr(tool_obj, "qualified_name", "") or getattr(tool_obj, "name", "") or ""
            )
            if qualified_name == tool_name:
                schema = _extract_tool_schema(tool_obj)
                new_schemas.append(schema)
                cache.set_schema(user_id, tool_name, schema)
                break

    all_schemas = cached_schemas + new_schemas
    return GetToolSchemasResponse(
        schemas=all_schemas,
        count=len(all_schemas),
    ).model_dump_json()


@app.tool(requires_secrets=["ARCADE_API_KEY"])
async def execute_tool(
    context: Context,
    tool_name: Annotated[str, "The fully qualified tool name (e.g., 'GoogleCalendar.CreateEvent')"],
    inputs: Annotated[dict, "The input parameters for the tool"],
) -> Annotated[str, "JSON response with execution result"]:
    """Execute an Arcade tool with the given inputs.

    Handles OAuth authorization flow if required.

    Returns the tool execution result or an error with auth URL
    if authorization is needed.
    """
    user_id = context.user_id or "default"
    arcade_client = AsyncArcade()

    try:
        result = await arcade_client.tools.execute(
            tool_name=tool_name,
            input=inputs,
            user_id=user_id,
        )

        if result.success is False:
            error_msg = "Unknown error"
            if hasattr(result, "output") and hasattr(result.output, "error"):
                error_msg = result.output.error
            return ToolExecutionResult(
                success=False,
                error=error_msg,
            ).model_dump_json()

        # Extract output value
        output_value = None
        if hasattr(result, "output") and hasattr(result.output, "value"):
            output_value = result.output.value

        return ToolExecutionResult(
            success=True,
            result=output_value,
        ).model_dump_json()

    except arcadepy.PermissionDeniedError:
        # Handle OAuth authorization
        try:
            auth_response = await arcade_client.tools.authorize(
                tool_name=tool_name, user_id=user_id
            )
            auth_url = getattr(auth_response, "url", str(auth_response))

            return ToolExecutionResult(
                success=False,
                error="Authorization required",
                auth_required=True,
                auth_url=auth_url,
            ).model_dump_json()
        except Exception as auth_error:
            return ToolExecutionResult(
                success=False,
                error=f"Authorization failed: {auth_error}",
                auth_required=True,
            ).model_dump_json()

    except Exception as e:
        return ToolExecutionResult(
            success=False,
            error=f"Execution error: {e}",
        ).model_dump_json()


def main() -> None:
    """Entry point for the MCP server.

    Supports both HTTP and stdio transport modes:
    - `deepagents-mcp-server http [--port PORT]`
    - `deepagents-mcp-server stdio`
    """
    import argparse

    parser = argparse.ArgumentParser(description="DeepAgents MCP Server for Arcade Tools")
    subparsers = parser.add_subparsers(dest="transport", help="Transport mode")

    # HTTP transport
    http_parser = subparsers.add_parser("http", help="Run with HTTP transport")
    http_parser.add_argument("--port", type=int, default=9099, help="Port to listen on")
    http_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")  # noqa: S104

    # Stdio transport
    subparsers.add_parser("stdio", help="Run with stdio transport")

    args = parser.parse_args()

    if args.transport == "http":
        # Run HTTP server
        print(f"Starting MCP server on http://{args.host}:{args.port}", file=sys.stderr)
        app.run(transport="http", host=args.host, port=args.port)
    elif args.transport == "stdio":
        # Run stdio transport (logging already suppressed at module level)
        app.run(transport="stdio")
    else:
        # Default to stdio
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

