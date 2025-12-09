# DeepAgents CLI Architecture

## Overview

DeepAgents CLI is an AI coding assistant that integrates with external tools via the Model Context Protocol (MCP). The architecture enables persistent connections to MCP servers, eliminating per-call startup overhead.

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER TERMINAL                                   │
│                                                                              │
│   $ deepagents                                                               │
│   > "Search for flights to Bangkok"                                          │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DEEPAGENTS CLI (main.py)                           │
│  ┌───────────────┐  ┌──────────────┐  ┌─────────────────┐  ┌──────────────┐ │
│  │  Input Loop   │──│    Agent     │──│   Tool Router   │──│  UI/Console  │ │
│  │ (prompt_async)│  │ (LangGraph)  │  │  (tools.py)     │  │   (rich)     │ │
│  └───────────────┘  └──────────────┘  └─────────────────┘  └──────────────┘ │
│                                              │                               │
│                                              ▼                               │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │                     MCP CLIENT MANAGER (Background Thread)               ││
│  │  ┌─────────────────────────────────────────────────────────────────────┐││
│  │  │  Event Loop (run_forever)                                           │││
│  │  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐               │││
│  │  │  │ MCPClient    │  │ MCPClient    │  │ MCPClient    │   ...         │││
│  │  │  │ (arcade)     │  │ (custom-1)   │  │ (custom-2)   │               │││
│  │  │  └──────────────┘  └──────────────┘  └──────────────┘               │││
│  │  └─────────────────────────────────────────────────────────────────────┘││
│  └─────────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────────┘
         │                           │                          │
         ▼                           ▼                          ▼
┌─────────────────┐     ┌─────────────────┐        ┌─────────────────┐
│  ARCADE SERVER  │     │  CUSTOM HTTP    │        │  CUSTOM STDIO   │
│  (stdio)        │     │  MCP SERVER     │        │  MCP SERVER     │
│                 │     │                 │        │                 │
│  ┌───────────┐  │     │  ┌───────────┐  │        │  ┌───────────┐  │
│  │ Google    │  │     │  │ Custom    │  │        │  │ Custom    │  │
│  │ GitHub    │  │     │  │ Tools     │  │        │  │ Tools     │  │
│  │ Slack     │  │     │  └───────────┘  │        │  └───────────┘  │
│  │ ...       │  │     └─────────────────┘        └─────────────────┘
│  └───────────┘  │
└─────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            ARCADE CLOUD API                                  │
│                                                                              │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│   │ Google       │  │ GitHub       │  │ Slack        │  │ Jira         │    │
│   │ Calendar     │  │ Issues       │  │ Messages     │  │ Tickets      │    │
│   │ Gmail        │  │ PRs          │  │ Channels     │  │ Projects     │    │
│   │ Drive        │  │ Repos        │  │              │  │              │    │
│   └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## MCP Integration Architecture

### Component Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            deepagents-cli                                    │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                              tools.py                                   │ │
│  │                                                                         │ │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐  │ │
│  │  │ mcp_call()   │  │list_server_  │  │ list_mcp_    │  │ web_search │  │ │
│  │  │              │  │tools()       │  │ servers()    │  │    ()      │  │ │
│  │  └──────────────┘  └──────────────┘  └──────────────┘  └────────────┘  │ │
│  │         │                 │                                    │        │ │
│  │         └────────────────┬┴────────────────────────────────────┘        │ │
│  │                          ▼                                              │ │
│  │                  _get_manager()                                         │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                             │                                                │
│                             ▼                                                │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                      mcp_client_manager.py                              │ │
│  │                                                                         │ │
│  │  ┌─────────────────────────────────────────────────────────────────┐   │ │
│  │  │                    MCPClientManager (Singleton)                  │   │ │
│  │  │                                                                  │   │ │
│  │  │  Main Thread API:        Background Thread:                      │   │ │
│  │  │  ┌──────────────────┐    ┌──────────────────────────────────┐   │   │ │
│  │  │  │ get_instance()   │    │  asyncio.EventLoop               │   │   │ │
│  │  │  │ call_tool()      │───▶│    └─ run_forever()              │   │   │ │
│  │  │  │ list_tools()     │    │       └─ _get_client()           │   │   │ │
│  │  │  │ shutdown()       │    │           └─ MCPClient cache     │   │   │ │
│  │  │  │ clear_cache()    │    └──────────────────────────────────┘   │   │ │
│  │  │  └──────────────────┘                                           │   │ │
│  │  └─────────────────────────────────────────────────────────────────┘   │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                             │                                                │
│                             ▼                                                │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                         mcp_config.py                                   │ │
│  │                                                                         │ │
│  │  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────────────┐   │ │
│  │  │ MCPServer    │  │ MCPConfig    │  │ Config Sources:             │   │ │
│  │  │ (dataclass)  │  │              │  │  • Environment (ARCADE_*)   │   │ │
│  │  │  - name      │  │  - servers   │  │  • ~/.deepagents/mcp.json   │   │ │
│  │  │  - type      │  │  - get()     │  │  • Project .deepagents/     │   │ │
│  │  │  - command   │  │  - all()     │  └─────────────────────────────┘   │ │
│  │  │  - url       │  └──────────────┘                                    │ │
│  │  │  - env       │                                                      │ │
│  │  └──────────────┘                                                      │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            deepagents-mcp                                    │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                            client.py                                    │ │
│  │                                                                         │ │
│  │  ┌──────────────────────────────────────────────────────────────────┐  │ │
│  │  │                         MCPClient                                │  │ │
│  │  │  ┌──────────────┐  ┌──────────────┐                              │  │ │
│  │  │  │ call_tool()  │  │ list_tools() │                              │  │ │
│  │  │  └──────────────┘  └──────────────┘                              │  │ │
│  │  └──────────────────────────────────────────────────────────────────┘  │ │
│  │                              │                                          │ │
│  │              ┌───────────────┴───────────────┐                          │ │
│  │              ▼                               ▼                          │ │
│  │  ┌──────────────────────┐      ┌──────────────────────┐                │ │
│  │  │    StdioTransport    │      │    HTTPTransport     │                │ │
│  │  │                      │      │                      │                │ │
│  │  │  - Subprocess mgmt   │      │  - MCP Streamable    │                │ │
│  │  │  - MCP SDK stdio     │      │    HTTP protocol     │                │ │
│  │  │  - Persistent conn   │      │  - Per-call session  │                │ │
│  │  └──────────────────────┘      └──────────────────────┘                │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                            server.py                                    │ │
│  │                                                                         │ │
│  │  ┌─────────────────────────────────────────────────────────────────┐   │ │
│  │  │                    MCPApp (deepagents_arcade)                    │   │ │
│  │  │                                                                  │   │ │
│  │  │  @app.tool discover_tools(server) -> list[ToolInfo]             │   │ │
│  │  │  @app.tool select_tools(query) -> list[str]                     │   │ │
│  │  │  @app.tool get_tool_schemas(tools) -> list[Schema]              │   │ │
│  │  │  @app.tool execute_tool(tool_name, inputs) -> Result            │   │ │
│  │  └─────────────────────────────────────────────────────────────────┘   │ │
│  │                              │                                          │ │
│  │                              ▼                                          │ │
│  │                  ┌──────────────────────┐                               │ │
│  │                  │  arcadepy.AsyncArcade │                               │ │
│  │                  │  (Arcade Cloud API)   │                               │ │
│  │                  └──────────────────────┘                               │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Persistent Connection Flow

### Sequence Diagram: First Tool Call

```
┌──────────┐  ┌──────────┐  ┌────────────────┐  ┌──────────┐  ┌─────────────┐  ┌───────────┐
│   User   │  │  Agent   │  │  tools.py      │  │ Manager  │  │ Background  │  │  Arcade   │
│          │  │          │  │  mcp_call()    │  │          │  │   Thread    │  │  Server   │
└────┬─────┘  └────┬─────┘  └───────┬────────┘  └────┬─────┘  └──────┬──────┘  └─────┬─────┘
     │             │                │                │               │               │
     │  "Search    │                │                │               │               │
     │   flights"  │                │                │               │               │
     │────────────▶│                │                │               │               │
     │             │                │                │               │               │
     │             │  mcp_call(     │                │               │               │
     │             │  "execute_tool"│                │               │               │
     │             │  {...}         │                │               │               │
     │             │───────────────▶│                │               │               │
     │             │                │                │               │               │
     │             │                │ _get_manager() │               │               │
     │             │                │───────────────▶│               │               │
     │             │                │                │               │               │
     │             │                │                │  [FIRST CALL] │               │
     │             │                │                │  Start thread │               │
     │             │                │                │──────────────▶│               │
     │             │                │                │               │               │
     │             │                │                │               │ run_forever() │
     │             │                │                │               │───────┐       │
     │             │                │                │               │       │       │
     │             │                │  call_tool()   │               │◀──────┘       │
     │             │                │◀───────────────│               │               │
     │             │                │                │               │               │
     │             │                │                │  submit_task  │               │
     │             │                │                │──────────────▶│               │
     │             │                │                │               │               │
     │             │                │                │               │ Spawn server  │
     │             │                │                │               │ subprocess    │
     │             │                │                │               │──────────────▶│
     │             │                │                │               │               │
     │             │                │                │               │  Initialize   │
     │             │                │                │               │◀─────────────▶│
     │             │                │                │               │               │
     │             │                │                │               │  call_tool    │
     │             │                │                │               │──────────────▶│
     │             │                │                │               │               │
     │             │                │                │               │    Result     │
     │             │                │                │               │◀──────────────│
     │             │                │                │               │               │
     │             │                │                │  Future.result│               │
     │             │                │◀───────────────│◀──────────────│               │
     │             │                │                │               │               │
     │             │    Result      │                │               │  [Connection  │
     │             │◀───────────────│                │               │   stays open] │
     │             │                │                │               │       ▼       │
     │   Result    │                │                │               │ ┌───────────┐ │
     │◀────────────│                │                │               │ │ MCPClient │ │
     │             │                │                │               │ │ (cached)  │ │
     │             │                │                │               │ └───────────┘ │
     ▼             ▼                ▼                ▼               ▼               ▼
                              ~3.2 seconds (first call)
```

### Sequence Diagram: Subsequent Tool Calls

```
┌──────────┐  ┌──────────┐  ┌────────────────┐  ┌──────────┐  ┌─────────────┐  ┌───────────┐
│   User   │  │  Agent   │  │  tools.py      │  │ Manager  │  │ Background  │  │  Arcade   │
│          │  │          │  │  mcp_call()    │  │          │  │   Thread    │  │  Server   │
└────┬─────┘  └────┬─────┘  └───────┬────────┘  └────┬─────┘  └──────┬──────┘  └─────┬─────┘
     │             │                │                │               │               │
     │             │                │                │               │ ┌───────────┐ │
     │             │                │                │               │ │ MCPClient │ │
     │             │                │                │               │ │ (cached)  │ │
     │             │                │                │               │ └───────────┘ │
     │             │                │                │               │               │
     │  "Book the  │                │                │               │               │
     │   flight"   │                │                │               │               │
     │────────────▶│                │                │               │               │
     │             │                │                │               │               │
     │             │  mcp_call(     │                │               │               │
     │             │  "execute_tool"│                │               │               │
     │             │  {...}         │                │               │               │
     │             │───────────────▶│                │               │               │
     │             │                │                │               │               │
     │             │                │ _get_manager() │               │               │
     │             │                │───────────────▶│               │               │
     │             │                │                │               │               │
     │             │                │                │  [EXISTS]     │               │
     │             │                │  call_tool()   │  Return       │               │
     │             │                │◀───────────────│  instance     │               │
     │             │                │                │               │               │
     │             │                │                │  submit_task  │               │
     │             │                │                │──────────────▶│               │
     │             │                │                │               │               │
     │             │                │                │               │  [Reuse       │
     │             │                │                │               │   connection] │
     │             │                │                │               │               │
     │             │                │                │               │  call_tool    │
     │             │                │                │               │──────────────▶│
     │             │                │                │               │               │
     │             │                │                │               │    Result     │
     │             │                │                │               │◀──────────────│
     │             │                │                │               │               │
     │             │                │                │  Future.result│               │
     │             │                │◀───────────────│◀──────────────│               │
     │             │                │                │               │               │
     │             │    Result      │                │               │               │
     │             │◀───────────────│                │               │               │
     │   Result    │                │                │               │               │
     │◀────────────│                │                │               │               │
     ▼             ▼                ▼                ▼               ▼               ▼
                              ~0.5 seconds (subsequent calls)
```

---

## OAuth Authorization Flow

```
┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
│   User   │  │  Agent   │  │ tools.py │  │ Manager  │  │  Arcade  │  │  Google  │
│          │  │          │  │          │  │          │  │  Server  │  │  OAuth   │
└────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘
     │             │             │             │             │             │
     │ "Check my   │             │             │             │             │
     │  calendar"  │             │             │             │             │
     │────────────▶│             │             │             │             │
     │             │             │             │             │             │
     │             │ mcp_call(   │             │             │             │
     │             │ execute_tool│             │             │             │
     │             │ Calendar..) │             │             │             │
     │             │────────────▶│             │             │             │
     │             │             │             │             │             │
     │             │             │ call_tool() │             │             │
     │             │             │────────────▶│             │             │
     │             │             │             │             │             │
     │             │             │             │────────────▶│             │
     │             │             │             │             │             │
     │             │             │             │   {         │             │
     │             │             │             │    auth_required: true    │
     │             │             │             │    auth_url: "https://..."│
     │             │             │             │   }         │             │
     │             │             │             │◀────────────│             │
     │             │             │             │             │             │
     │             │             │◀────────────│             │             │
     │             │             │             │             │             │
     │             │             │ _prompt_auth()            │             │
     │             │             │             │             │             │
     │  ┌─────────────────────────────────────────────────────┐            │
     │  │        AUTHORIZATION REQUIRED                       │            │
     │  │                                                     │            │
     │  │  Tool: GoogleCalendar.ListEvents                    │            │
     │  │                                                     │            │
     │  │  Visit: https://arcade.ai/auth/xxx                  │            │
     │  │                                                     │            │
     │  │  Complete auth in browser, then press Enter.        │            │
     │  └─────────────────────────────────────────────────────┘            │
     │             │             │             │             │             │
     │ [Opens URL] │             │             │             │             │
     │─────────────────────────────────────────────────────────────────────▶│
     │             │             │             │             │             │
     │             │             │             │             │   OAuth     │
     │             │             │             │             │◀───────────▶│
     │             │             │             │             │   Complete  │
     │             │             │             │             │             │
     │ [Press      │             │             │             │             │
     │  Enter]     │             │             │             │             │
     │────────────▶│             │             │             │             │
     │             │             │             │             │             │
     │             │             │ Retry       │             │             │
     │             │             │ call_tool() │             │             │
     │             │             │────────────▶│             │             │
     │             │             │             │────────────▶│             │
     │             │             │             │             │             │
     │             │             │             │  {success:  │             │
     │             │             │             │   true,     │             │
     │             │             │             │   result:.. │             │
     │             │             │             │  }          │             │
     │             │             │             │◀────────────│             │
     │             │             │◀────────────│             │             │
     │             │◀────────────│             │             │             │
     │◀────────────│             │             │             │             │
     ▼             ▼             ▼             ▼             ▼             ▼
```

---

## File Structure

```
deepagents/libs/
├── deepagents/                      # Core agent framework
│   └── deepagents/
│       ├── graph.py                 # LangGraph agent creation
│       ├── backends/                # File/sandbox backends
│       │   ├── composite.py         # Multi-backend router
│       │   ├── filesystem.py        # Local filesystem
│       │   └── sandbox.py           # Remote sandboxes
│       └── middleware/              # Tool call interceptors
│           ├── filesystem.py        # Path validation
│           └── subagents.py         # Sub-agent spawning
│
├── deepagents-cli/                  # CLI application
│   └── deepagents_cli/
│       ├── main.py                  # Entry point & CLI loop
│       ├── agent.py                 # Agent creation & prompts
│       ├── tools.py                 # Tool definitions (mcp_call, etc.)
│       ├── mcp_client_manager.py    # Persistent MCP connections ★ NEW
│       ├── mcp_config.py            # MCP server configuration
│       ├── mcp_commands.py          # CLI mcp subcommands
│       ├── config.py                # Settings & theming
│       ├── execution.py             # Task execution
│       ├── input.py                 # Prompt session
│       └── integrations/            # Sandbox providers
│           ├── modal.py
│           ├── daytona.py
│           └── runloop.py
│
└── deepagents-mcp/                  # MCP protocol implementation
    └── deepagents_mcp/
        ├── client.py                # MCPClient, transports
        ├── server.py                # Arcade MCP server
        ├── models.py                # Data models
        └── cache.py                 # Schema caching
```

---

## Configuration

### Environment Variables

```bash
# Required for Arcade
export ARCADE_API_KEY="arc_proj1..."
export ARCADE_USER_ID="user@example.com"

# Optional: Specify toolkits
export ARCADE_TOOLKITS="Google,GitHub,Slack"
```

### MCP Server Configuration (~/.deepagents/mcp_servers.json)

```json
{
  "arcade": {
    "name": "arcade",
    "server_type": "stdio",
    "description": "Arcade AI tools for Google, GitHub",
    "command": ["python", "-m", "deepagents_mcp.server", "stdio"],
    "env": {
      "ARCADE_API_KEY": "...",
      "ARCADE_USER_ID": "..."
    }
  },
  "custom-server": {
    "name": "custom-server",
    "server_type": "http",
    "description": "My custom MCP server",
    "url": "http://localhost:9099",
    "api_key": "optional-key"
  }
}
```

---

## CLI Commands

```bash
# Start interactive session
deepagents

# Start with auto-approve
deepagents --auto-approve

# Use with remote sandbox
deepagents --sandbox modal

# MCP server management
deepagents mcp list                        # List servers
deepagents mcp add my-server --url http://localhost:9099
deepagents mcp remove my-server

# Skills management
deepagents skills list
deepagents skills add ./my-skill
```

---

## Performance Metrics

| Metric | Before (per-call spawn) | After (persistent) | Improvement |
|--------|------------------------|--------------------| ------------|
| First call | ~3.2s | ~3.2s | Same |
| Subsequent calls | ~3.2s | ~0.5s | **6.4x faster** |
| Memory per session | N/A | +~50MB | One server process |
| Connection reuse | ❌ | ✅ | Persistent |

---

## Error Handling

```
┌─────────────────────────────────────────────────────────────────┐
│                      Error Handling Flow                         │
│                                                                  │
│  ┌──────────────┐                                                │
│  │  mcp_call()  │                                                │
│  └──────────────┘                                                │
│         │                                                        │
│         ▼                                                        │
│  ┌─────────────────────────────────────────────────────────┐     │
│  │              try:                                        │     │
│  │                manager.call_tool(...)                    │     │
│  │              except:                                     │     │
│  │                • RuntimeError → Connection failed        │     │
│  │                • ConnectionError → Server unreachable    │     │
│  │                • TimeoutError → Request timed out        │     │
│  │                • ValueError → Invalid config             │     │
│  └─────────────────────────────────────────────────────────┘     │
│         │                                                        │
│         ▼                                                        │
│  ┌─────────────────────────────────────────────────────────┐     │
│  │              return json.dumps({                         │     │
│  │                "error": str(e)                           │     │
│  │              })                                          │     │
│  └─────────────────────────────────────────────────────────┘     │
│                                                                  │
│  OAuth errors return:                                            │
│  {                                                               │
│    "auth_required": true,                                        │
│    "auth_url": "https://arcade.ai/auth/..."                      │
│  }                                                               │
│  → Prompts user, retries after authorization                     │
└─────────────────────────────────────────────────────────────────┘
```

---

## Summary

The MCP integration is **complete** with these key features:

1. **Persistent Connections** - Background thread maintains connections
2. **Multi-Server Support** - Stdio (Arcade) and HTTP servers
3. **OAuth Flow** - Automatic detection and user prompts
4. **CLI Management** - `mcp add/list/remove` commands
5. **Clean Shutdown** - Automatic cleanup on exit
6. **6x Performance Improvement** - After first call

