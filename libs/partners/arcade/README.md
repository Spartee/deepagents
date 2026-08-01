# deepagents-arcade

Semantic access to the [Arcade](https://arcade.dev) tool catalog for Deep Agents.

Instead of binding hundreds of integration tools up front, the agent gets four
meta-tools. It describes a task in plain English, and the tools it needs become
ordinary callable tools with their real schemas.

```python
from deepagents import create_deep_agent
from deepagents_arcade import ArcadeMiddleware, EngineProvider

agent = create_deep_agent(
    model="claude-sonnet-5",
    middleware=[ArcadeMiddleware(provider=EngineProvider())],
)

agent.invoke({"messages": [{"role": "user", "content": "post a deploy update in #eng"}]})
```

## How it works

**Turn 1** — the model sees only the meta-tools:

```
arcade_select_tools  arcade_search_tools  arcade_tool_schema  arcade_use_tool
```

It calls `arcade_select_tools(tasks=["find the eng channel id and post a status update"])`.
Arcade's selector (Condex, behind `POST /v1/tools/select`) returns ranked tools
with full JSON schemas. The middleware writes them to agent state and returns a
one-line digest per tool — not the schemas.

**Turn 2** — the schemas arrive as real tool definitions:

```
arcade_select_tools  …  Slack_ListChannels  Slack_SendMessage
```

The model calls `Slack_SendMessage(channel="C123", text="…")` directly. That
step is *promotion*, and it is the point of the package: the schema travels
through the tool-definition channel, where models are trained to read schemas,
rather than as prose inside a tool result.

Because promoted tools aren't registered with the agent's `ToolNode`, the
middleware executes them in `wrap_tool_call` — the pattern LangChain documents
for middleware-supplied dynamic tools.

See it for yourself, no credentials needed:

```bash
uv run python examples/promotion_demo.py
```

## What this buys you over an execution envelope

The usual shape for this pattern is `SelectTools` → `UseTool(tool_name, inputs, query_id)`.
Promotion removes the envelope, and with it a set of recurring model errors:

| Envelope approach | With promotion |
|---|---|
| Thread `query_id` from select through to execute | No `query_id` in the model's hands |
| Pass `Slack.SendMessage@2.3.0` verbatim, never strip `@version` | Model calls `Slack_SendMessage`; the FQN stays server-side |
| "Never invoke a discovered tool by name" | Calling by name is the only path |
| Schema read out of a tool result | Schema arrives as a tool definition |

`arcade_use_tool` still exists, as a fallback for tools that have aged out of
the promotion window or that the model names from memory.

## Configuration

```python
ArcadeMiddleware(
    provider=EngineProvider(),
    max_promoted=16,  # promotion budget; oldest fall out of the tool list
    select_limit=5,  # top_k per task
    search_limit=10,
    user_id=None,  # Arcade identity to execute as
    system_prompt=None,  # skip the built-in discovery guidance
)
```

`max_promoted` bounds how much schema the model carries per call. Tools past the
window stay in `arcade_catalog` and come back via `arcade_tool_schema(names=[…])`
or another selection.

### Providers

| Provider | Use for |
|---|---|
| `EngineProvider` | Arcade Cloud or a self-hosted Engine. Reads `ARCADE_API_KEY`, `ARCADE_BASE_URL`, `ARCADE_USER_ID`, `ARCADE_GATEWAY_ID`. |
| `StaticProvider` | Tests and offline demos. In-memory catalog, keyword scoring, no network. |

A hub-backed provider (`hub.arcade.dev/mcp` over MCP, reusing the OAuth and
session machinery in `deepagents-code`) fits behind the same protocol and is the
natural next implementation.

## Authorization

Most toolkits need a one-time user grant. When Arcade returns a sign-in URL, the
middleware hands it to the model with instructions to give it to the user and
wait rather than retry. Arcade remembers the grant per `user_id`.

## State

`ArcadeMiddleware` adds two keys:

- `arcade_catalog` — discovered schemas keyed by advertised name. Reducer-merged,
  so parallel selections in one turn accumulate instead of clobbering.
- `arcade_promoted` — promotion order, oldest first. Re-selecting a tool moves it
  to the end rather than duplicating it.

Both live in LangGraph state, so they checkpoint with the thread and are visible
to `wrap_model_call` without scanning message history.

## Development

```bash
make test          # unit tests
make lint          # ruff check + format --diff + ty
make format
```
