# Arcade tool discovery for deepagents

Design for bringing Arcade's `SelectTools` / `UseTool` meta-discovery pattern to
deepagents, modeled on how [Cade](../../apps/cade) does it.

Target: `deepagents` @ `bebafaa0c` (upstream/main, 2026-07-31), `deepagents` 0.7.1 /
`deepagents-code` / `deepagents-cli` 0.2.2.

---

## 1. What Cade actually does

Cade does **not** implement `SelectTools`. `Arcade_SelectTools`,
`Arcade_SearchTools`, and `Arcade_UseTool` arrive as ordinary tools from the
Arcade cloud MCP server (hub/omni). Everything below is the *client-side*
scaffolding Cade wraps around them, and it is the part worth porting.

| Piece | Location | Job |
|---|---|---|
| `ToolSchemaCache` | `execution/tool_schema_cache.py` | Per-thread on-disk cache (`cache/tool_schemas/{thread_id}.json`) of schemas returned by `SelectTools`, keyed by FQN, carrying `query_id`. Shape-tolerant parser handles `tools`/`results`/`definitions` and both `{function:{…}}` and flat shapes. |
| `discovered.py` | `tools/search/discovered.py` | Scans message history for successful `SelectTools` / `Local_ToolSchema` results → set of tool names the model already holds full schemas for. Handles OpenAI `tool_calls` and Anthropic `tool_use`/`tool_result` shapes. |
| Deferral | `tools/manager/composite.py` | `get_tools()` advertises non-builtin tools as **stubs** — real description, `{"type":"object","properties":{}}` params, plus a suffix telling the model to fetch the schema first. Modes `off`/`on`/`auto` (auto = defer once summed schema bytes > 10KB). `Local_*`/`Memory_*` never deferred; `_meta: cade/alwaysLoad` opts out; anything in `discovered` stays full. |
| Unified search | `tools/search/service.py` | `Local_ToolSchema` searches the MCP schema index **and** the Arcade cache as one surface. Query grammar: `select:A,B` exact, `+term` required, else keyword rank. |
| Name repair | `ToolSchemaCache.find_candidates()` | Fixes the #1 model error — `UseTool(tool_name="GetUserInfo")` with no toolkit prefix → FQN candidates. Tolerant of `.` vs `_` and `@version`. |
| Prompt contract | `ai/prompts.py` `_TOOL_DISCOVERY` | Routing rules, `query_id` threading, "pass `@version` verbatim", explicit anti-pattern list. |
| Result offload | `execution/tool_result_store.py` | Large results → `[EXTERNALIZED_RESULT id=… ]` + summary; fetched via `Local_RetrieveToolResult`. |

The load-bearing insight: **the model should see a small, stable tool surface,
and schemas should arrive only when a task needs them.** Cade gets there by
stubbing a known catalog downward. deepagents has no static catalog to stub, so
the same idea inverts — see §3.

## 2. deepagents extension points (verified on main)

- **`AgentMiddleware.wrap_model_call(request, handler)` / `awrap_model_call`**, with
  `request.override(tools=[...])`. Precedent: `middleware/_tool_exclusion.py`
  filters the advertised tool list this exact way; `FilesystemMiddleware` does the
  same at `filesystem.py:2328`/`2391`. **This is the hook the whole design rests on.**
- **`AgentMiddleware.tools = [...]`** injects tools (`SubAgentMiddleware.tools = [task_tool]`
  at `subagents.py:704`, `FilesystemMiddleware` at `filesystem.py:1487`).
- **`state_schema = MyState(AgentState)` + `before_agent` → state update.** Precedent:
  `SkillsMiddleware`/`SkillsState`, `MemoryMiddleware`/`MemoryState`.
- **`SkillsMiddleware` is the closest conceptual precedent in-tree** — progressive
  disclosure, metadata in the prompt, full body on demand. Deferred tool schemas are
  the same pattern applied to the tool channel instead of the prompt channel.
- **`libs/code` already has the MCP substrate**: `langchain-mcp-adapters>=0.3.0`,
  `MCPSessionManager` with persistent sessions and reconnect, per-server
  `allowedTools`/`disabledTools` filtering, OAuth via the `mcp_providers/` registry
  (`base.py` + `github.py` + `slack.py` + `_registry.py`), OAuth UI
  (`mcp_oauth_ui.py`, `tui/widgets/mcp_login.py`), and a `/mcp` client command.

One structural difference from Cade that simplifies things: deepagents state is
**LangGraph state — thread-scoped and checkpointed**. The schema cache belongs in
agent state, not on disk. That deletes the need for `discovered.py` entirely — Cade
only scans message history because its cache lives out-of-band from the conversation.

## 3. Design

New package `libs/partners/arcade` → `deepagents-arcade`, matching the existing
`libs/partners/{daytona,modal,quickjs,runloop,vercel}` convention.

### Layer 1 — `ArcadeToolProvider` (transport)

One protocol, two backends:

- **`EngineBackend`** — direct REST via `arcadepy`: `POST /v1/tools/select`,
  `POST /v1/tools/execute`, `GET /v1/tools/{name}`. For programmatic
  `create_deep_agent` use and for self-hosted Engines.
- **`HubBackend`** — connects to `hub.arcade.dev/mcp` as an ordinary MCP server
  through the existing `MCPSessionManager` and calls `Arcade_SelectTools` /
  `Arcade_UseTool`. For the CLI path: inherits OAuth, gateway scoping, and
  per-user auth for free.

Both normalize to one dataclass:

```python
@dataclass(frozen=True)
class SelectedTool:
    fqn: str                      # "Slack.SendMessage@2.3.0"
    name: str                     # "Slack_SendMessage" (advertised form)
    description: str
    input_schema: dict[str, Any]
    toolkit: str
    requires_auth: bool
    query_id: str
```

Cade's shape-tolerant parsing (`_parse_select_tools_data`, `_extract_tool_name`,
`_extract_tool_description`, `_extract_tool_parameters`, `_strip_version_suffix`,
`_method_portion`) ports directly here. It is battle-tested against real
`SelectTools` payload variation; do not rewrite it.

### Layer 2 — `ArcadeMiddleware` (the core)

```python
class ArcadeState(AgentState):
    arcade_catalog: NotRequired[Annotated[dict[str, SelectedToolDict], _merge_catalog]]
    arcade_promoted: NotRequired[Annotated[list[str], _append_promoted]]
```

Both keys carry reducers. `_merge_catalog` lets two selections in one turn
accumulate instead of clobbering; `_append_promoted` moves a re-selected tool to
the end of the window rather than duplicating it.

The two extra keys this design originally proposed were dropped during
implementation. `arcade_query_ids` became a field on the cached schema, since
`query_id` is per-schema, not per-name. `arcade_auth_pending` turned out to be
dead weight: execute is authoritative about authorization, so caching a prior
prompt only risks showing the model a stale URL.

Injected tools:

| Tool | Behavior |
|---|---|
| `arcade_select_tools(tasks: list[str], limit=5)` | Semantic selection. Writes schemas into `arcade_catalog`, appends names to `arcade_promoted`, returns a **compact digest** — name, one-line description, required params — *not* the full schema. |
| `arcade_search_tools(query, limit)` | Names + descriptions only, for browsing a domain. Does not promote. |
| `arcade_use_tool(tool_name, inputs, query_id=None)` | Executes by name. Fallback path, not the primary one. |
| `arcade_tool_schema(names)` | Re-fetch a schema for something in the catalog that aged out of the promoted window. |

**Promotion** is the mechanism, and the one real departure from Cade:

```python
def wrap_model_call(self, request, handler):
    catalog = request.state.get("arcade_catalog", {})
    promoted = request.state.get("arcade_promoted", [])[-self.max_promoted:]
    extra = [_as_tool_def(catalog[n]) for n in promoted if n in catalog]
    return handler(request.override(tools=[*request.tools, *extra]))
```

After `arcade_select_tools(["post a status update in #eng"])`, the **next** model
call sees `Slack_SendMessage` as a first-class tool with its real JSON schema. The
model then calls it directly.

Why this beats routing everything through `UseTool`: the schema is delivered
through the tool-definition channel, where the model is trained to read schemas,
instead of as prose inside a tool result. It also deletes four of Cade's five
documented anti-patterns by construction — no `query_id` threading, no
"pass `@version` verbatim", no "never invoke a discovered tool by name" (which
tops Cade's anti-pattern list precisely because the envelope is unnatural), no
stub-then-fetch round trip.

`arcade_use_tool` stays for three real cases: a tool the model names from memory
across a summarization boundary, tools evicted from the promoted window, and
parity when running against `HubBackend`.

**Bounding.** `max_promoted` (default ~16) as an LRU window over `arcade_promoted`.
Past that, tools remain in `arcade_catalog` and stay reachable via
`arcade_use_tool` or re-selection. This is the dual of Cade's byte-threshold
deferral — a promotion budget rather than a stub-everything default.

### Layer 2b — execution (`wrap_tool_call`)

Folded into `ArcadeMiddleware` rather than split into a second middleware. The
split would have bought nothing: LangChain skips its unknown-tool validation
only when `wrap_tool_call` is defined on the *same* middleware that adds the
tools, so separating them would have required both halves to know about each
other's state anyway.

- **Name repair** — `find_candidates()`, ported from Cade. Bare method name →
  FQN candidates, `.`/`_` separator tolerance, `@version` stripping. One
  unambiguous candidate is repaired silently; several produce a "did you mean"
  error the model can act on. Never a hard failure.
- **Auth prompts** — Arcade returns `auth_required` + `auth_url`, which reaches
  the model as an error carrying the URL and an instruction to wait. Raising a
  LangGraph `interrupt` instead — so the CLI renders sign-in and resumes — is
  the better end state and is **not implemented**; it needs the host to own the
  resume, so it belongs with the `libs/code` wiring in Layer 3.
- **Result size** — delegated to upstream's existing `_overflow_clip.py` and
  `_message_eviction.py`. Cade's externalized-result store is not reimplemented.

### Layer 3 — wiring

- **Programmatic**: `create_deep_agent(middleware=[ArcadeMiddleware(provider=…)])`.
- **Skills interop**: `SkillsMiddleware` already parses `allowed-tools` frontmatter
  (`skills.py:353`). Let a skill name Arcade FQNs there and pre-seed
  `arcade_promoted` on activation. This is what makes the `arcade-scheduling/SKILL.md`
  from `sam/external-tools` actually functional.
- **`libs/code` CLI**: an `arcade` entry in `.mcp.json` via `HubBackend`, plus an
  `ArcadeProvider(OAuthProvider)` in `mcp_providers/_registry.py` matching
  `hub.arcade.dev` / `api.arcade.dev`.
- **Deploy**: `libs/cli/deepagents_cli/deploy/mcp_resolver.py` already resolves MCP
  servers for deployed agents — hub is just another entry.

### Prompt contract

Port Cade's `_TOOL_DISCOVERY` block minus what promotion makes obsolete. Keep:
one task per workflow (don't fragment); don't chain Search → Select reflexively;
re-select when the domain shifts; always check the catalog before claiming a
capability is unavailable. Drop: `query_id` threading, `@version` verbatim,
"never invoke by name".

## 3a. Diagrams

### The promotion loop

The model's tool list changes between turns. That is the mechanism.

```mermaid
sequenceDiagram
    participant M as model
    participant MW as ArcadeMiddleware
    participant S as ArcadeState
    participant A as Arcade

    Note over M: turn 1 — sees 4 meta-tools
    M->>MW: arcade_select_tools(tasks=[...])
    MW->>A: POST /v1/tools/select
    A-->>MW: ranked tools + parameter schemas
    MW->>S: write catalog + promotion order
    MW-->>M: one-line digest per tool (no schema)

    Note over M: turn 2 — wrap_model_call appends<br/>the promoted tools as real definitions
    M->>MW: Slack_SendMessage(channel, text)
    MW->>A: POST /v1/tools/execute
    A-->>MW: result
    MW-->>M: tool result
```

The digest and the schema travel by different routes on purpose. The digest is
prose in a tool result; the schema is a tool definition. Models read schemas
reliably in the second channel and unreliably in the first.

### Layers

```mermaid
flowchart TB
    subgraph host["deepagents"]
        AG["create_deep_agent"]
        WMC["wrap_model_call<br/><i>advertises promoted tools</i>"]
        WTC["wrap_tool_call<br/><i>executes them</i>"]
    end

    subgraph pkg["deepagents-arcade"]
        PROF["profile.yaml<br/><i>every model-facing string</i>"]
        MW["ArcadeMiddleware<br/><i>binds to roles, not names</i>"]
        ST["ArcadeState<br/><i>catalog + promotion window</i>"]
        PROTO["ArcadeProvider<br/><i>select · search · execute</i>"]
        EP["EngineProvider"]
        HP["HubProvider"]
        SP["StaticProvider"]
        CONV["parameters_to_json_schema"]
    end

    subgraph arcade["Arcade"]
        ENG["Engine REST<br/><i>/v1/tools/select</i>"]
        HUB["hub MCP<br/><i>Arcade_SelectTools</i>"]
    end

    AG --> MW
    PROF -.-> MW
    MW --- WMC
    MW --- WTC
    MW <--> ST
    MW --> PROTO
    PROTO --> EP
    PROTO --> HP
    PROTO --> SP
    EP --> CONV
    CONV --> ENG
    HP --> HUB
    SP --> MEM["in-memory catalog"]
```

`parameters_to_json_schema` sits only on the Engine path. The hub returns real
JSON Schema; the Engine returns an Arcade parameter list, and conflating the two
is what shipped broken.

### Authorization

Two modes, because a CLI and a server want opposite things.

```mermaid
flowchart TB
    EX["execute"] --> Q{"auth required?"}
    Q -->|no| OK["return result"]
    Q -->|yes| MODE{"auth_mode"}

    MODE -->|message<br/><i>default</i>| MSG["tool error carrying the URL<br/><i>model relays it and waits</i>"]

    MODE -->|interrupt| INT["raise LangGraph interrupt<br/><i>host renders sign-in</i>"]
    INT --> RES["Command(resume=...)"]
    RES --> RERUN["node re-executes from the top<br/><i>the retry is implicit</i>"]
    RERUN --> Q2{"still unauthorized?"}
    Q2 -->|no| OK
    Q2 -->|yes| MSG
```

Parallel tool calls make this plural. A model asking two services the same
question in one turn produces one interrupt per unauthorized tool, and LangGraph
then refuses a bare `Command(resume=value)` — the resume must be a map keyed by
interrupt id. A host that renders only `__interrupt__[0]` and resumes with a
single value crashes, which is exactly what the first version of
`examples/personal_assistant` did.

The subtlety worth writing down: LangGraph re-runs the whole tool node on resume,
so the provider call at the top of the node *is* the retry. An explicit retry
after `interrupt()` returns produces a third call. On the second pass
`interrupt()` returns rather than raising, so a still-unauthorized tool falls
through to the message path instead of pausing forever.

## 4. Migration from the three `sam/*` branches

| Branch | Disposition |
|---|---|
| `sam/deepagents` (`deepagents/arcade.py`) | **Becomes Layer 1 `EngineBackend`.** Credential loading, client construction, `_extract_tool_info`, and `auth_url` handling all reuse directly. `list_arcade_tools`' toolkit-listing is replaced by semantic select. |
| `sam/da-mcp` (`libs/deepagents-mcp`) | **Drop.** Upstream `MCPSessionManager` supersedes it. Salvage only the persistent-connection/background-thread lesson if `MCPSessionManager` turns out to lack it. |
| `sam/external-tools` (CLI wiring) | **Becomes Layer 3** against `libs/code`. `arcade-scheduling/SKILL.md` carries over unchanged. |

## 5. Risks

1. **Prompt-cache invalidation.** Anthropic caches on a prefix that includes tool
   definitions; changing the promoted set busts it. Mitigate with append-only
   ordering inside the window and coordination with `middleware/_prompt_caching.py`.
   Measure before enabling by default.
2. **Mid-conversation tool-list churn.** `wrap_model_call` runs per model call so
   this is supported, but strict-schema providers may object to history referencing
   a tool no longer advertised. The `arcade_use_tool` fallback covers it.
3. **Added latency.** Select costs a round trip before the first real action. Cade
   accepts this. Caching selections in thread state keeps repeat tasks cheap.
4. **Subagents.** `SubAgentMiddleware` / `AsyncSubAgentMiddleware` spawn children with
   their own state. Decide whether `arcade_catalog` propagates — probably yes, the
   parent already paid for discovery. Needs a read of state passing in
   `middleware/async_subagents.py`.

## 6. Build status

Implemented in `libs/partners/arcade` (`deepagents-arcade`), plus an OAuth
provider in `libs/code`. `make lint`, `make test` (116 unit tests), and `ty` all
pass in both packages.

| Step | Status |
|---|---|
| Profile: all model-facing text as layered YAML data | **Done.** See §7. |
| `EngineProvider` + `SelectedTool` normalization | **Done.** Wire contract pinned by stub-client tests. |
| `StaticProvider` (offline catalog) | **Done.** Not in the original design; added so the loop is testable and demoable without network. |
| `ArcadeMiddleware` + promotion | **Done.** Verified end-to-end against a real `create_deep_agent` graph. |
| Name repair and error shaping | **Done.** |
| Subagent state propagation | **Done — verified, no defect.** Catalog reaches children and their discoveries merge back. Pinned by `test_subagents.py`. |
| Prompt-prefix stability measurement | **Done (structural).** `scripts/measure_prefix_stability.py`. See below. |
| `HubProvider` | **Done.** Adapts the hub's three MCP meta-tools; takes a `ToolCaller` rather than owning the session. |
| `libs/code` OAuth provider | **Done.** `mcp_providers/arcade.py`, registered ahead of `GenericProvider`. |
| Auth as a LangGraph `interrupt` | **Done.** Opt-in `auth_mode="interrupt"`; requires a checkpointer. |
| Live Engine integration run | **Done — found and fixed a shipped defect.** See below. |
| Hand-driven session against staging | **Done — found three defects.** See below. |
| A/B against the envelope model | **Not started.** Model access is no longer the blocker; it needs an envelope-mode harness to compare against, which this package deliberately refuses to load. |
| Skills `allowed-tools` pre-seeding | **Not started.** |
| Engine-served profile endpoint | **Not started.** Gated on the A/B above. |

### Found by the live run: the Engine does not return JSON Schema

Running the integration tests against the staging Engine (`api.bosslevel.dev`)
exposed a defect that had already shipped, and that the unit tests could not
have caught: **every Engine-selected tool was advertised to the model with zero
parameters.**

`/v1/tools/select` returns `input_schema` as a *list* of Arcade parameter
descriptors, not as JSON Schema:

```json
"input_schema": [
  {"name": "target_channel_id_or_name", "required": true,
   "inferrable": true, "value_schema": {"val_type": "string"}},
  {"name": "attachments", "required": false,
   "value_schema": {"val_type": "array", "inner_val_type": "json",
                    "inner_properties": {...}, "inner_required_keys": ["source"]}}
]
```

`_extract_schema` accepted only a mapping, so a list fell through to the empty
default. Promotion then advertised `SlackApi_SendSlackMessage` with
`{"type": "object", "properties": {}}` — structurally valid, completely useless.
The whole design failing silently.

Two reasons it survived to a commit. The stub-client tests used the *hub's* MCP
shape, which really is JSON Schema, so the Engine path was never exercised with
a realistic payload. And the integration test asserted
`input_schema["type"] == "object"`, which an empty schema satisfies.

Fixed by `parameters_to_json_schema` in `_schema.py`. The type vocabulary was
taken from the live catalog rather than guessed — 419 parameters across 80 tools
use only `string`, `integer`, `number`, `boolean`, and `array`, with
`inner_val_type` of `string` or `json`, plus `enum`, `inner_properties`, and
`inner_required_keys`. `inferrable` is dropped deliberately: it tells the Engine
it may fill a value itself, and surfacing it would invite the model to omit
required arguments.

The integration test now asserts on content — at least one selected tool must
carry parameters, every property must have a type, every `required` name must
exist in `properties`, and a real selection must survive conversion into a
bindable tool definition.

Verified end-to-end afterwards with `claude-sonnet-5` against staging: the model
selected, then read the promoted schemas and reported the required parameters
correctly, including noticing that Slack's message body is optional per schema
but functionally necessary. It is reading the schema, not the prose.

One prompt-adherence note worth following up: the model chained
`arcade_search_tools` into `arcade_select_tools`, which the profile explicitly
tells it not to do reflexively.

### Found by a real session: three gaps live tests missed

Driving the personal-assistant example by hand exposed three defects that both
the unit suite and the integration suite were blind to, because all three are
about what the *model* does with a bad reply rather than whether a call succeeds.

**No identity, so every execute 400s.** `ARCADE_USER_ID` was unset, so `execute`
omitted `user_id` and the Engine answered `user_required: a user ID must be
provided`. That reads like a question the user can answer, so the model asked for
an email address, passed it as a tool argument, failed identically, called
`WhoAmI`, failed again, and re-selected — four turns chasing a setup problem.
`execute` now refuses without an identity and says so in terms aimed at the
model, including "do not retry", because without that a model tries to repair
configuration conversationally.

**A 403 with no URL, so the interrupt never fired.** The Engine reports a missing
grant as `403 tool_authorization_required` carrying no sign-in link.
`auth_mode="interrupt"` only recognized an `authorization_url` in the response, so
this fell through to a generic error and the model correctly complained that it
had no link to offer. `tools.authorize` is the call that produces the URL — it was
imported and never used. `EngineProvider` now calls it when a failure looks like a
missing grant, so the interrupt fires with a real provider consent URL.

**The assistant did not know the date.** Asked about "the rest of my day", it
asked what today was; told "August 3", it used **2025**. A silently wrong window
looks like an empty calendar, not an error. The example now puts the current local
time and timezone in the system prompt and forbids asking.

The pattern worth noting: the integration tests assert that discovery *works*.
None of them asserted anything about how an *error* reads to a model, which is
where all three of these lived.

### Found by a real session: top_k changes the ranking

An assistant asked to find house cleaners reported that it had no web search
tool. `GoogleSearch.Search` was in the catalog the whole time.

The cause is not ranking quality and not a missing capability. `POST
/v1/tools/select` treats `top_k` as more than a cutoff — it changes the ordering.
Measured against staging, for "search the web for reputable house cleaning
services in San Francisco near Rincon Hill that can be scheduled by tomorrow":

| `top_k` | Result |
|---|---|
| 10 | `GoogleSearch_Search` at **rank 1** |
| 6 | absent — Freshdesk, Insightly, Apollo, AshbyApi, SquareupApi |
| 4 | absent — same CRM tools |

It is not a prefix relationship. `top_k=4` is not the first four of `top_k=10`;
the whole ordering differs. The same holds on unrelated tasks — at `top_k=3` a
Slack request returns `SlackApi_SendSlackMessage` where `top_k=10` correctly
prefers `Slack_SendMessage`, and a calendar request reorders too.

So the personal-assistant profile setting `select_limit: 4` to save tokens was
silently buying worse selection, to the point where the agent told a user a
capability did not exist.

Fixed client-side: `EngineProvider.select` now requests at least
`MIN_SELECT_TOP_K` (10) regardless of the caller's limit, then trims locally. The
model still sees a small set, but it is the top of a well-ranked list rather than
the whole of a badly ranked one. `GoogleSearch_Search` returns at rank 1 with
`limit=4` after the change.

Worth raising with the Engine team: a caller cannot reasonably be expected to
know that asking for fewer results yields different ones. Either `top_k` should
be a pure cutoff applied after ranking, or the retrieval depth should be a
separate parameter from the return count.

### Found by measuring a latency claim: async serialized every tool call

A 151-second assistant turn made seven sequential web searches. I said the lever
was parallelism rather than tokens, and that LangGraph runs parallel tool calls
concurrently. The first half was right and the second was worth checking, because
if it were false the lever moved.

It is true — and it exposed the opposite defect. Eight parallel calls of 0.5s each:

| Entry point | Wall clock | Verdict |
|---|---|---|
| `invoke` | 0.55s | concurrent (LangGraph threads sync tools) |
| `ainvoke` | **4.09s** | **fully serial** |

`ArcadeProvider` is a synchronous protocol and `awrap_tool_call` called it
straight from the event loop, blocking it. So the host most likely to use
`ainvoke` — a server — got the serial path, while the CLI got concurrency. Exactly
backwards.

Fixed by offloading interception to a worker thread with `asyncio.to_thread`.
Async now matches sync at 0.56s. The risk worth checking before trusting a
one-line fix was `interrupt()`: LangGraph's pause uses task-local state, and
raising it from a thread could plausibly have broken. It does not — the interrupt
escapes the thread, carries its id, resumes, and the retry succeeds. Verified,
and pinned by `tests/unit_tests/test_concurrency.py`, which uses a real clock and
fails if the async path returns to serial.

The other half of the latency is the model's choice: seven searches arrived one
per turn, and only a single message carrying several tool calls runs concurrently.
The assistant profile now asks for independent reads to be batched and writes to
stay sequential. In two live runs the model did batch three searches into one
turn, including without the word "parallel" in the request — but Sonnet batches
independent reads reasonably well unprompted, so that observation does not isolate
the guidance's contribution. Treat the prompt half as plausible and unmeasured;
the `to_thread` half is measured.

### Note on environments

Engine tool select/search are **staging-only** — `api.bosslevel.dev`, not
`api.arcade.dev` (`mono/docs/docs/notes/gateway-discovery-reliability.md`). A
production key against the default base URL will not find these endpoints.
Credentials live in a gitignored `libs/partners/arcade/.env`; see `.env.example`.

### Measured: prompt-prefix stability

`scripts/measure_prefix_stability.py`, 60-tool synthetic catalog. Structural
only — it records the exact `(system_message, tools)` pair per model call and
reports when it changed. Live cache-hit rates still need a real API run.

| configuration | calls | busts | reusable | first B | peak B |
|---|---|---|---|---|---|
| promotion, 1 selection + 8 calls | 10 | 1 | 89% | 13,288 | 15,491 |
| promotion, 3 selections + 3 calls | 13 | 3 | 75% | 13,288 | 17,725 |
| promotion, 3 selections, window=2 | 13 | 3 | 75% | 13,288 | 14,205 |
| promotion, 6 selections + 1 call | 13 | 6 | 50% | 13,288 | 20,367 |
| all 60 tools bound up front | 10 | 0 | 100% | 35,975 | 35,975 |

Reading it: the prefix changes only when a selection promotes something new, so
one selection in a ten-call conversation leaves 89% of transitions cacheable.
Binding the catalog up front never busts but carries a 2.7x larger prefix on
every call, cached or not. The pathological case is many selections in
succession — and a tight window makes it worse, because eviction rewrites the
tool list even when nothing new was found. Keep `max_promoted` comfortably above
the number of tools one task needs.

### Verified vs. assumed

Worth being precise, since two claims in this doc rest on different evidence.

**Verified by running it:** promotion (a tool discovered at turn 1 is advertised
with its real JSON Schema at turn 2 and executes when called by name), the
promotion window's eviction and recency ordering, name repair, auth-prompt
surfacing, and the four parse shapes in §1.

**Pinned by tests but not exercised against a live Engine:** `EngineProvider`'s
request bodies and response normalization. The shapes come from reading
`mono/apps/engine/internal/api/condex_handlers.go`, and the integration tests in
`tests/integration_tests/` will confirm them the first time they run with
`ARCADE_API_KEY` set.

**Still assumed:** everything in §5. In particular risk 4 — whether
`arcade_catalog` propagates into subagents — is untested; I did not read
`async_subagents.py`'s state passing.


## 7. Externalizing the content

Follow-up to the original design, which hardcoded the prompt in `prompts.py` and
the meta-tool definitions in `@tool` docstrings — about 4.8 KB of model-facing
text compiled into Python.

### What prompted it

Arcade already authors and serves this content. `mono/apps/engine/internal/mcp/
discovery_skill.go` defines `discoverySkillInstruction`, injected into the MCP
session's `instructions`, and `BuildInstructions` composes it with
`gateway.Instructions` — a per-gateway `*string` in the database. The builtin
tool definitions ship through `tools/list`.

So the package had a second, hand-written copy. And it had already drifted: the
Engine's text says *"Always pass the query_id from SelectTools to UseTool"*,
while this package's says to call tools directly by name. Both are right for
their own execution model, which is exactly why two hand-written sources is a
bug.

### What changed

**Role indirection.** Code binds to `select` / `search` / `schema` / `execute`,
never to a tool name. `ArcadeMiddleware` builds each meta-tool from profile data
via `StructuredTool(args_schema=<dict>)` — the same machinery promotion already
used for discovered tools — and `_intercept` dispatches on
`profile.role_of(name)`. Meta-tools and promoted tools now execute through one
path.

**`DiscoveryProfile`** (`profile.py`) carries the system prompt, the four tool
definitions, every runtime message template, and the tuning defaults.
`resources/profile.yaml` is the bundled instance. Templates use
`string.Template` (`$name`) so JSON braces in prompt text need no escaping.

**Layered loading**, lowest priority first: bundled → `~/.config/arcade/
deepagents-profile.yaml` → `$ARCADE_DISCOVERY_PROFILE` → arguments to
`load_profile()`. Layers deep-merge. A server-fetched profile becomes another
layer with no structural change.

**Mode negotiation.** A profile declares `mode: promotion | envelope`, and the
loader refuses a mismatch. This is the guard against the drift above: an
envelope-mode profile served to a promotion-mode client would instruct the model
to thread `query_id` through a tool that no longer accepts it.

### What deliberately stayed in code

- Endpoint paths and the field-alias lists in `_schema.py` — wire contracts that
  move with the client version, not the deployment. In config they can silently
  desync from the parsing code that reads them.
- `_MAX_TOOL_NAME_LEN`, `_ILLEGAL_CHARS` — provider constraints, not tuning.
- The bundled profile itself, for cold start and offline use. The honest target
  was never zero static content; it was one fallback copy that is no longer the
  source of truth.

### Verification

`tests/unit_tests/test_profile.py` renames all four tools via an overlay and
replays the full loop — selection, promotion, execution by name, and dispatch
through the renamed execute tool. A guard test walks the middleware AST and
fails on any string literal over 60 characters that is not a docstring or an
exception message.

### Still to do — the server layer

`GET`-ing a profile from the Engine is the remaining half, and it is mostly
server-side work:

1. Author a **promotion-mode** discovery instruction in the Engine. The existing
   `discoverySkillInstruction` teaches the envelope model and cannot be reused
   as-is.
2. Serve `{version, mode, system_prompt, tools, templates, defaults}`, composed
   with `gateway.Instructions` the way `BuildInstructions` already does.
3. Client: fetch once per thread, pin the version for that thread's lifetime —
   a profile that changes mid-conversation busts the prompt cache — and cache by
   etag.

**Trust boundary.** Server-supplied prompt text lands in the system message and
in tool descriptions, and `gateway.Instructions` is user-authored: a gateway
admin can already inject instructions into every agent using that gateway.
Consuming it programmatically makes that boundary load-bearing. Pin the origin,
TLS only, no redirects, and treat the response as configuration rather than
content.
