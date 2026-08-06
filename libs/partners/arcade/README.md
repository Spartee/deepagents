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

## No prompts or tool definitions in the code

Every model-facing string — the system prompt, all four meta-tool names,
descriptions and argument schemas, and each runtime message — lives in
[`resources/profile.yaml`](deepagents_arcade/resources/profile.yaml), not in
Python. The middleware binds to **roles** (`select`, `search`, `schema`,
`execute`), so a profile may rename or reword anything without a code change.

Override by layering. Overlays deep-merge, so a fragment that sets one key
inherits everything else:

```python
from deepagents_arcade import load_profile

profile = load_profile({
    "tools": {"select": {"name": "find_capability"}},
    "defaults": {"max_promoted": 4},
})
ArcadeMiddleware(provider=EngineProvider(), profile=profile)
```

Layers resolve lowest priority first:

1. `resources/profile.yaml`, bundled with the package
2. `~/.config/arcade/deepagents-profile.yaml`
3. the file named by `$ARCADE_DISCOVERY_PROFILE`
4. mappings or paths passed to `load_profile()`

So a deployment can reword the prompt with an env var and no redeploy. A
server-fetched profile slots in as another layer between 3 and 4 once the Engine
serves one.

See it happen — the same agent code run twice, once with an overlay that renames
every tool:

```bash
uv run python examples/profile_override.py
```

## Examples

| Example | Needs credentials | Shows |
|---|---|---|
| `examples/promotion_demo.py` | no | The two-turn loop, printed turn by turn |
| `examples/profile_override.py` | no | Renaming every tool via a YAML overlay |
| `examples/multi_user_server.py` | no | One agent, many users: per-request identity and parallel tool calls, both asserted |
| `examples/live_agent.py` | yes | Smallest real-model, real-Engine run — start here |
| `examples/personal_assistant/` | yes | A full assistant: skills, memory, auth interrupts, REPL |

The three that need no credentials run in a few seconds and assert what they
demonstrate, so they double as executable documentation:

```bash
uv run python examples/promotion_demo.py
uv run python examples/profile_override.py
uv run python examples/multi_user_server.py
```

[`examples/personal_assistant/`](examples/personal_assistant/) is the one to read
if you want to see the integration used in anger — a skill that names no tools,
`AGENTS.md` as standing memory, and a REPL that owns the sign-in pause.

A profile declares the execution model it was written for. Loading one marked
`mode: envelope` raises rather than silently instructing the model to thread
`query_id` through a tool that no longer takes it.

## Configuration

```python
ArcadeMiddleware(
    provider=EngineProvider(),
    profile=None,  # defaults to load_profile()
    max_promoted=None,  # promotion budget; defaults to the profile's value
    select_limit=None,  # top_k per task
    search_limit=None,
    user_id=None,  # Arcade identity to execute as
    include_system_prompt=True,
)
```

Constructor arguments win over the profile. `max_promoted` bounds how much
schema the model carries per call; tools past the window stay in
`arcade_catalog` and come back via the schema tool or another selection.

## Providers

| Provider | Use for |
|---|---|
| `EngineProvider` | Arcade Cloud or a self-hosted Engine over REST. Reads `ARCADE_API_KEY`, `ARCADE_BASE_URL`, `ARCADE_USER_ID`, `ARCADE_GATEWAY_ID`. |
| `HubProvider` | Arcade's hub MCP server. OAuth, gateway scoping, and per-user auth are handled server-side. |
| `StaticProvider` | Tests and offline demos. In-memory catalog, keyword scoring, no network. |

### Using the hub

`HubProvider` does not open the MCP connection. Session lifecycle, reconnection,
and the OAuth handshake already exist in `deepagents-code`, so it takes a
`ToolCaller` — anything that invokes a named MCP tool — and the host supplies
whichever client it already runs:

```python
from deepagents_arcade import ArcadeMiddleware, HubProvider

provider = HubProvider(caller=session.call_tool)
ArcadeMiddleware(provider=provider)
```

Add the hub to your own `.mcp.json` and `deepagents-code` handles sign-in, via
the `ArcadeProvider` entry in `mcp_providers/_registry.py`:

```json
{
  "mcpServers": {
    "arcade": { "type": "http", "url": "https://hub.arcade.dev/mcp" }
  }
}
```

That provider matches `arcade.dev`, `arcadestaging.dev`, and `bosslevel.dev`
hosts, pins the loopback port Arcade's OAuth app registers, and names the agent
on the consent screen. Suffix matching is anchored on a dot boundary, so a
lookalike host like `arcade.dev.example.com` falls through to the generic policy.

The hub speaks the envelope model, so `HubProvider.execute` sends `query_id`.
Promotion keeps that out of the model's hands, but the client still carries it,
so Condex selection logs correlate discovery with execution.

## Identity: who the agent acts as

Arcade authorizes tools **per user**, so nearly every call needs to know whose
account it is touching. Two shapes of application want opposite things, so
identity resolves per invocation — highest priority first:

| Source | For |
|---|---|
| `runtime.context.arcade_user_id` | A server. Recommended. |
| `config["configurable"]["arcade_user_id"]` | Hosts already threading a config dict per request. |
| `ArcadeMiddleware(user_id=...)` | One identity for this agent instance. |
| `EngineProvider(user_id=...)` or `$ARCADE_USER_ID` | Transport default. |

**One user, one process** — pass it once:

```python
ArcadeMiddleware(provider=EngineProvider(), user_id="sam@example.com")
```

**One agent, many users** — construction time is far too early, so pass it per
request:

```python
from deepagents_arcade import ArcadeContext

agent = create_deep_agent(
    middleware=[ArcadeMiddleware(provider=EngineProvider())],
    context_schema=ArcadeContext,
)

agent.invoke(payload, context=ArcadeContext(arcade_user_id=request.user.email))
```

Any object exposing an `arcade_user_id` attribute works, so a host with its own
context schema doesn't have to adopt `ArcadeContext`:

```python
@dataclass
class MyContext:
    arcade_user_id: str
    tenant_id: str
```

Identity scopes **discovery as well as execution** — Arcade filters the catalog
per user, so `select` and `search` take it too.

When nothing resolves and the provider needs one, the call is refused before it
is made, with a message written at the model telling it not to ask the user for
an email and not to retry. `EngineProvider.requires_user_id` is `True`;
`HubProvider` and `StaticProvider` return `False`, because the hub scopes by its
authenticated session and static handlers have no notion of a user.

`describe_sources()` reports what each source currently yields, for a
`doctor`-style command — "identity isn't resolving" otherwise has four possible
causes.

## Authorization

Most toolkits need a one-time user grant. Two ways to surface it:

```python
ArcadeMiddleware(provider=..., auth_mode="message")    # default
ArcadeMiddleware(provider=..., auth_mode="interrupt")  # host-owned pause
```

`message` returns the sign-in URL to the model as a tool error, with instructions
to relay it and wait. It works anywhere, but depends on the model behaving.

`interrupt` raises a LangGraph `interrupt` so a CLI or UI renders sign-in and
resumes — the host owns the pause. **Requires a checkpointer.** The payload is:

```python
{
    "type": "arcade_authorization_required",  # AUTH_INTERRUPT_TYPE
    "tool": "GoogleCalendar_ListEvents",
    "toolkit": "GoogleCalendar",
    "auth_url": "https://arcade.dev/auth/...",
    "message": "<rendered auth_required template>",
}
```

Resume with `Command(resume=...)`. LangGraph re-executes the tool node on resume,
so the retry is automatic; if the tool is still unauthorized it degrades to the
message path rather than pausing again.

## State

`ArcadeMiddleware` adds two keys:

- `arcade_catalog` — discovered schemas keyed by advertised name. Reducer-merged,
  so parallel selections in one turn accumulate instead of clobbering.
- `arcade_promoted` — promotion order, oldest first. Re-selecting a tool moves it
  to the end rather than duplicating it.

Both live in LangGraph state, so they checkpoint with the thread and are visible
to `wrap_model_call` without scanning message history.

## API reference

Everything below is exported from `deepagents_arcade`. Nothing else is public.

### Middleware

| Name | Purpose |
|---|---|
| `ArcadeMiddleware(*, provider, profile=None, max_promoted=None, select_limit=None, search_limit=None, user_id=None, include_system_prompt=True, auth_mode="message")` | The integration. Only `provider` is required; the `None` defaults fall through to the profile's `defaults`, so a YAML overlay can set them instead. |
| `ArcadeState` | `TypedDict` of the two state keys above. Extend your own state schema with it if you read them directly. |

### Providers

A provider is where tools come from. The protocol is three methods — `select`,
`search`, `execute` — plus a `requires_user_id` property, so a custom backend
does not need to subclass anything.

| Name | Purpose |
|---|---|
| `ArcadeProvider` | The `Protocol`. Implement it for a backend that is neither the Engine nor the hub. |
| `EngineProvider(*, api_key=None, base_url=None, user_id=None, gateway_id=None, client=None)` | Arcade Engine over REST. Reads `ARCADE_API_KEY`, `ARCADE_BASE_URL`, `ARCADE_USER_ID`, `ARCADE_GATEWAY_ID` when an argument is omitted. |
| `HubProvider(*, caller, names=None, user_id=None)` | The Arcade Agent Hub over MCP. Takes a `ToolCaller` rather than owning the session, so it works with whatever MCP client you already have. |
| `StaticProvider(tools, handlers=None, *, query_id=...)` | A fixed catalog. What the offline examples and most of the test suite use. |
| `ToolCaller` | Callable protocol for the one thing `HubProvider` needs: `(name: str, arguments: dict) -> Any`. |
| `HubToolNames(select=..., search=..., execute=...)` | The hub's tool names, if yours differ from the defaults. |
| `SelectedTool(fqn, name, description, input_schema={}, toolkit="", requires_auth=False, query_id="")` | One discovered tool. `fqn` is Arcade's versioned identifier; `name` is what the model calls. |
| `ToolExecution(success, value=None, error="", auth_required=False, auth_url="")` | One execution result. Set `auth_required` and `auth_url` to trigger the sign-in path. |
| `SelectedToolDict` | `TypedDict` form of `SelectedTool`, for JSON payloads. |
| `parse_tools(payload) -> (tools, query_id)` | Parse an Arcade select/search response. Tolerates the several shapes the Engine and hub return. |

### Profiles

| Name | Purpose |
|---|---|
| `load_profile(*overrides, env_var=PROFILE_ENV_VAR, include_default_layers=True)` | Resolve the profile. Overrides are mappings or paths, deep-merged left to right over the bundled default. Pass `include_default_layers=False` to ignore user config and the environment — what the tests do for isolation. |
| `DiscoveryProfile(version, mode, system_prompt, tools, templates={}, defaults=...)` | A resolved profile. `name_of(role)`, `role_of(name)`, `tool(role)`, `render(template, **vars)`. |
| `MetaTool(role, name, description, input_schema)` | One meta-tool as declared in YAML. |
| `Defaults(max_promoted=16, select_limit=5, search_limit=10, digest_description_limit=160, max_candidate_hints=5)` | The numeric knobs, overridable per profile or per `ArcadeMiddleware`. |
| `ToolRole` / `TOOL_ROLES` | `"select" \| "search" \| "schema" \| "execute"`. Bind to these, never to names. |
| `ProfileError` | Raised for a malformed profile, a missing role, or a `mode` this package does not implement. |
| `PROFILE_ENV_VAR` | `"ARCADE_DISCOVERY_PROFILE"` — a path to a YAML overlay. |
| `REQUIRED_TEMPLATES` | The 13 template keys the middleware renders. `missing_templates` checks a profile against them. |
| `describe_layers(env_var=...)` | Which layers would be loaded, in order. For diagnostics. |
| `missing_templates(profile, required)` | Template keys `required` but absent. |

### Identity

| Name | Purpose |
|---|---|
| `ArcadeContext(arcade_user_id=None)` | Pass as `context_schema=ArcadeContext` and then `context=ArcadeContext(arcade_user_id=...)` per `invoke`. The right seam for a server. |
| `resolve_user_id(*, runtime=None, fallback=None)` | The resolution order, if you need it yourself: context → config → fallback → environment. |
| `describe_sources(*, runtime=None, middleware_user_id=None, provider_user_id=None)` | What each source currently holds. For an error message or a health check. |
| `USER_ID_CONTEXT_ATTR`, `USER_ID_CONFIG_KEY`, `USER_ID_ENV_VAR` | `"arcade_user_id"`, `"arcade_user_id"`, `"ARCADE_USER_ID"`. |
| `NO_IDENTITY_ERROR` | What a tool returns when no identity resolved. Written at the *model*, telling it not to retry and not to ask the user — the failure is the host's to fix. |

## Development

```bash
make test          # unit tests
make lint          # ruff check + format --diff + ty
make format

# Integration tests hit a real Engine; skipped without a key.
ARCADE_API_KEY=... make integration_test

# How often does promotion invalidate the cacheable prompt prefix?
uv run python scripts/measure_prefix_stability.py

# What promotion costs, in billed-equivalent tokens, against a real catalog.
uv run python scripts/measure_token_cost.py --refresh
uv run python scripts/measure_token_cost.py --calls 20 --selections 3
```
