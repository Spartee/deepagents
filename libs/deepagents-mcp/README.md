# deepagents-mcp

MCP (Model Context Protocol) server and client for Arcade tools integration with DeepAgents.

## Overview

This package provides an MCP-based architecture for integrating Arcade tools with DeepAgents, replacing direct Arcade client calls with a more efficient MCP server/client approach.

## Features

- **MCP Server**: Exposes Arcade tools via `arcade-mcp-server` MCPApp
- **MCP Client**: Supports both HTTP and stdio transport modes
- **Tool Schema Caching**: LRU cache for efficient tool schema retrieval
- **LLM-based Tool Selection**: Intelligent tool selection based on task descriptions

## Installation

```bash
pip install deepagents-mcp
```

## Usage

### Starting the MCP Server

```bash
# HTTP transport (default port 9099)
deepagents-mcp-server http --port 9099

# Stdio transport
deepagents-mcp-server stdio
```

### Using the Client

```python
import asyncio
from deepagents_mcp import MCPClient, discover_external_tools, get_tools_schemas, use_external_tool

async def main():
    # Connect via HTTP
    async with MCPClient.http("http://localhost:9099", api_key="your-key") as client:
        # Discover available tools
        tools = await discover_external_tools(client, user_id="user@example.com")
        print(f"Available tools: {tools}")

        # Get tool schemas for a task
        schemas = await get_tools_schemas(
            client,
            user_id="user@example.com",
            task_description="Schedule a meeting for tomorrow",
            top_k=5,
        )

        # Execute a tool
        result = await use_external_tool(
            client,
            user_id="user@example.com",
            tool_name="GoogleCalendar.CreateEvent",
            inputs={"title": "Team Meeting", "start_time": "..."},
        )

asyncio.run(main())
```

### Stdio Mode (subprocess)

```python
async with MCPClient.stdio() as client:
    tools = await discover_external_tools(client, user_id="user@example.com")
```

## API Reference

### `discover_external_tools(client, user_id, toolkit_filter=None)`

Lists all available tool names from configured Arcade toolkits.

**Returns**: `list[str]` - List of tool names (e.g., `["GoogleCalendar.CreateEvent", "Gmail.SendEmail"]`)

### `get_tools_schemas(client, user_id, task_description, top_k=5)`

Uses LLM to select relevant tools for a task and returns their schemas in Anthropic format.

**Returns**: `list[dict]` - List of tool schemas formatted for Anthropic's Claude API

### `use_external_tool(client, user_id, tool_name, inputs)`

Executes an Arcade tool by name with the provided inputs.

**Returns**: `str` - JSON string with execution result

## Environment Variables

- `ARCADE_API_KEY`: Arcade API key for authentication
- `ARCADE_USER_ID`: Default user ID for tool execution
- `ARCADE_TOOLKITS`: Comma-separated list of enabled toolkits (e.g., `GoogleCalendar,Gmail,Slack`)

## License

MIT
