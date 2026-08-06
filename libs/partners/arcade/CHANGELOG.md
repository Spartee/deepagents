<!-- markdownlint-disable MD024 -->

# Changelog

## 0.0.1 (unreleased)

First release. Arcade tool discovery for deepagents, by **promotion**: tools the
model discovers at runtime are re-advertised as first-class tool definitions on
the next model call, so it calls them by name with their real schemas instead of
threading arguments through an execution envelope.

### Features

* `ArcadeMiddleware` — four meta-tools (select, search, schema, execute) over
  `wrap_model_call` / `wrap_tool_call`, with a bounded promotion window.
* `EngineProvider` — Arcade Engine `/v1/tools/select`, `/v1/tools/search` and
  tool execution. `HubProvider` — the same roles over an MCP session to the
  Arcade Agent Hub. `StaticProvider` — a fixed catalog, for tests and demos.
* Discovery profiles: every piece of model-facing text (system prompt, tool
  names, descriptions, input schemas, result templates) lives in YAML, layered
  bundled → user config → `$ARCADE_DISCOVERY_PROFILE` → explicit mappings. Code
  binds to *roles*, never tool names, so a profile can rename anything. A profile
  declares its execution model and refuses to load into a mismatched one.
* Per-invocation identity: `ArcadeContext` → `config["configurable"]` →
  `ArcadeMiddleware(user_id=)` → `$ARCADE_USER_ID`, so one agent instance can
  serve many users.
* Authorization: `auth_mode="interrupt"` pauses the graph with a sign-in URL for
  the host to resolve; `auth_mode="message"` returns it to the model instead.
* Async: `awrap_tool_call` offloads the synchronous provider to a worker thread,
  so LangGraph's concurrent tool calls actually run concurrently.

### Notes

* `/v1/tools/select` and `/v1/tools/search` are currently **staging-only**
  (`api.bosslevel.dev`). Point `ARCADE_BASE_URL` there.
* `top_k` on `/v1/tools/select` changes the Engine's *ranking*, not just the
  cutoff, so `EngineProvider` over-fetches to `MIN_SELECT_TOP_K` and trims. A
  small `select_limit` otherwise drops tools that rank first at a larger `top_k`.
* Arcade returns a parameter *list*, not JSON Schema; `parameters_to_json_schema`
  converts it. Without that conversion every promoted tool advertises an empty
  schema and the model guesses argument names.
