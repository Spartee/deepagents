"""Arcade tool discovery middleware.

The model sees a small, fixed set of meta-tools instead of a large catalog.
`arcade_select_tools` maps a plain-English task onto real tools, and those tools
then appear as first-class tool definitions on the next model call — the
*promotion* step.

Promotion is the whole point. A discovery tool that returned a JSON schema in
its result would make the model read a schema out of prose. Instead the schema
is delivered through the tool-definition channel, where models are trained to
read schemas, and the model calls `Slack_SendMessage(channel=…, text=…)`
directly. No execution envelope, no query-id threading, no version-string
handling in the model's head.

Promoted tools are not registered with the agent's `ToolNode`, so `wrap_tool_call`
executes them — the pattern LangChain documents for middleware-supplied dynamic
tools. `arcade_use_tool` remains as an escape hatch for tools that have aged out
of the promotion window or that the model names from memory.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any, NotRequired

from langchain.agents.middleware.types import AgentMiddleware, AgentState
from langchain.tools import ToolRuntime  # noqa: TC002  # resolved at runtime by @tool
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langgraph.types import Command

from deepagents_arcade._names import find_candidates
from deepagents_arcade._schema import SelectedTool, SelectedToolDict
from deepagents_arcade.prompts import ARCADE_DISCOVERY_PROMPT
from deepagents_arcade.provider import (
    DEFAULT_SEARCH_LIMIT,
    DEFAULT_SELECT_LIMIT,
    ArcadeProvider,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from langchain.agents.middleware.types import (
        ModelRequest,
        ModelResponse,
        ToolCallRequest,
    )
    from langchain_core.tools import BaseTool

DEFAULT_MAX_PROMOTED = 16
"""Promoted-tool budget. Bounds how much schema the model carries per call."""

_MAX_CANDIDATE_HINTS = 5


def _merge_catalog(
    left: dict[str, SelectedToolDict] | None,
    right: dict[str, SelectedToolDict] | None,
) -> dict[str, SelectedToolDict]:
    """Merge catalog updates, newer entries winning.

    A reducer rather than plain replacement so two `arcade_select_tools` calls
    issued in the same turn accumulate instead of clobbering each other.

    Args:
        left: Existing catalog, if any.
        right: Incoming catalog fragment, if any.

    Returns:
        The merged catalog.
    """
    return {**(left or {}), **(right or {})}


def _append_promoted(left: list[str] | None, right: list[str] | None) -> list[str]:
    """Append promotions, de-duplicating on most-recent position.

    Recency decides which tools survive the promotion budget, so a re-selected
    tool must move to the end of the list rather than keep its old position.

    Args:
        left: Existing promotion order, if any.
        right: Names to promote, if any.

    Returns:
        The updated promotion order, oldest first.
    """
    combined = [*(left or []), *(right or [])]
    seen: set[str] = set()
    out: list[str] = []
    for name in reversed(combined):
        if name not in seen:
            seen.add(name)
            out.append(name)
    out.reverse()
    return out


class ArcadeState(AgentState):
    """Agent state added by `ArcadeMiddleware`.

    Held in agent state rather than an external cache so it checkpoints with
    the thread and is visible to `wrap_model_call` without scanning message
    history for prior discovery results.
    """

    arcade_catalog: NotRequired[Annotated[dict[str, SelectedToolDict], _merge_catalog]]
    """Discovered tool schemas, keyed by advertised name."""

    arcade_promoted: NotRequired[Annotated[list[str], _append_promoted]]
    """Advertised names to expose as real tools, oldest first."""


def _to_structured_tool(
    selected: SelectedTool,
    executor: Callable[[str, dict[str, Any]], str],
) -> StructuredTool:
    """Build a promoted tool definition from a cached Arcade schema.

    `StructuredTool` accepts a raw JSON Schema for `args_schema`, so the
    schema Arcade returned reaches the model unmodified.

    Args:
        selected: The cached schema to advertise.
        executor: Fallback callable, used only if this instance is ever
            invoked directly rather than through `wrap_tool_call`.

    Returns:
        A tool advertising `selected`'s real input schema.
    """
    fqn = selected.fqn

    def _run(**inputs: Any) -> str:
        return executor(fqn, inputs)

    description = selected.description or f"Arcade tool {fqn}."
    if selected.requires_auth:
        description += (
            "\n\nRequires user authorization. If the call returns a sign-in URL, "
            "give the URL to the user and wait — do not retry until they confirm."
        )
    return StructuredTool(
        name=selected.name,
        description=description,
        args_schema=selected.input_schema or {"type": "object", "properties": {}},
        func=_run,
    )


class ArcadeMiddleware(AgentMiddleware[ArcadeState, Any, Any]):
    """Give an agent semantic access to the Arcade tool catalog.

    Injects `arcade_select_tools`, `arcade_search_tools`, `arcade_use_tool`, and
    `arcade_tool_schema`. Selection writes schemas into agent state and promotes
    them, so the following model call sees the concrete tools directly.

    Example:
        ```python
        from deepagents import create_deep_agent
        from deepagents_arcade import ArcadeMiddleware, EngineProvider

        agent = create_deep_agent(
            model="claude-sonnet-5",
            middleware=[ArcadeMiddleware(provider=EngineProvider())],
        )
        agent.invoke(
            {"messages": [{"role": "user", "content": "what's on my calendar?"}]}
        )
        ```
    """

    state_schema = ArcadeState

    def __init__(  # noqa: PLR0913  # keyword-only configuration surface
        self,
        *,
        provider: ArcadeProvider,
        max_promoted: int = DEFAULT_MAX_PROMOTED,
        select_limit: int = DEFAULT_SELECT_LIMIT,
        search_limit: int = DEFAULT_SEARCH_LIMIT,
        user_id: str | None = None,
        system_prompt: str | None = ARCADE_DISCOVERY_PROMPT,
    ) -> None:
        """Initialize the middleware.

        Args:
            provider: Transport for discovery and execution.
            max_promoted: How many discovered tools stay advertised at full
                fidelity. Beyond this the oldest drop out of the tool list but
                stay in the catalog, reachable via `arcade_use_tool`.
            select_limit: Default `top_k` for `arcade_select_tools`.
            search_limit: Default limit for `arcade_search_tools`.
            user_id: Arcade user identity to execute as. Falls back to the
                provider's own default.
            system_prompt: Guidance appended to the system message. Pass `None`
                to skip — discovery still works, less reliably.

        Raises:
            ValueError: If `max_promoted` is not positive.
        """
        if max_promoted < 1:
            msg = f"max_promoted must be >= 1, got {max_promoted}"
            raise ValueError(msg)
        self._provider = provider
        self._max_promoted = max_promoted
        self._select_limit = select_limit
        self._search_limit = search_limit
        self._user_id = user_id
        self._system_prompt = system_prompt
        self.tools = self._build_tools()

    # ------------------------------------------------------------------
    # Meta-tools
    # ------------------------------------------------------------------

    def _build_tools(self) -> list[BaseTool]:
        """Construct the four meta-tools exposed to the model."""

        @tool
        def arcade_select_tools(
            tasks: list[str],
            runtime: ToolRuntime[Any, ArcadeState],
            limit: int | None = None,
        ) -> Command:
            """Find the external tools needed for a task, and make them callable.

            The selected tools become available as regular tools on your next
            turn — call them directly by name. Do not route them through
            `arcade_use_tool`.

            Write one task per workflow, in plain English, combining its steps
            ("find the #eng channel id and post a status update"). Use several
            tasks only when they are genuinely unrelated. Re-select when the
            domain shifts or the first result missed.

            Args:
                tasks: Plain-English task descriptions, one per workflow.
                runtime: Injected tool runtime.
                limit: Maximum tools per task. Defaults to the configured limit.

            Returns:
                A digest of the selected tools, which are now callable by name.
            """
            found = self._provider.select(tasks, limit or self._select_limit)
            return self._promote(found, runtime, note=_no_match_hint(tasks))

        @tool
        def arcade_search_tools(
            query: str,
            runtime: ToolRuntime[Any, ArcadeState],
            limit: int | None = None,
        ) -> ToolMessage:
            """Browse the catalog by keyword. Returns names and descriptions only.

            Use this to survey what exists in a domain. It does not make tools
            callable — `arcade_select_tools` does that. Prefer selecting
            directly when you already know the task; do not chain search into
            select reflexively.

            Args:
                query: Free-form query.
                runtime: Injected tool runtime.
                limit: Maximum results. Defaults to the configured limit.

            Returns:
                Matching tool names with descriptions.
            """
            found = self._provider.search(query, limit or self._search_limit)
            if not found:
                content = f"No tools matched {query!r}."
            else:
                lines = "\n".join(f"- {t.digest()}" for t in found)
                content = (
                    f"{len(found)} tool(s) matching {query!r}:\n{lines}\n\n"
                    "Call arcade_select_tools with a task description "
                    "to make one callable."
                )
            return ToolMessage(
                content=content,
                name="arcade_search_tools",
                tool_call_id=runtime.tool_call_id,
            )

        @tool
        def arcade_tool_schema(
            names: list[str],
            runtime: ToolRuntime[Any, ArcadeState],
        ) -> Command:
            """Re-expose already-discovered tools that are no longer callable.

            Only needed when a tool you discovered earlier has dropped off your
            tool list because newer selections displaced it.

            Args:
                names: Advertised tool names, as previously reported.
                runtime: Injected tool runtime.

            Returns:
                A digest of the re-promoted tools.
            """
            catalog = _catalog(runtime.state)
            found: list[SelectedTool] = []
            missing: list[str] = []
            for name in names:
                entry = catalog.get(name)
                if entry is None:
                    missing.append(name)
                else:
                    found.append(SelectedTool.from_dict(entry))
            hint = ""
            if missing:
                hint = _missing_hint(missing, list(catalog))
            return self._promote(found, runtime, note=hint)

        @tool
        def arcade_use_tool(
            tool_name: str,
            inputs: dict[str, Any],
            runtime: ToolRuntime[Any, ArcadeState],
        ) -> ToolMessage:
            """Execute a discovered tool by name. Fallback path.

            Prefer calling discovered tools directly by name. Use this only when
            the tool is not in your current tool list.

            Args:
                tool_name: The tool's advertised name.
                inputs: Inputs matching the tool's schema.
                runtime: Injected tool runtime.

            Returns:
                The tool's result, or a corrective error.
            """
            catalog = _catalog(runtime.state)
            resolved = _resolve(tool_name, catalog)
            if resolved is None:
                return ToolMessage(
                    content=_missing_hint([tool_name], list(catalog)),
                    name="arcade_use_tool",
                    tool_call_id=runtime.tool_call_id,
                    status="error",
                )
            content, ok = self._execute(resolved, inputs)
            return ToolMessage(
                content=content,
                name="arcade_use_tool",
                tool_call_id=runtime.tool_call_id,
                status="success" if ok else "error",
            )

        return [
            arcade_select_tools,
            arcade_search_tools,
            arcade_tool_schema,
            arcade_use_tool,
        ]

    # ------------------------------------------------------------------
    # Promotion
    # ------------------------------------------------------------------

    def _promote(
        self,
        found: Sequence[SelectedTool],
        runtime: ToolRuntime[Any, ArcadeState],
        *,
        note: str,
    ) -> Command:
        """Write schemas to the catalog and mark them for promotion.

        Args:
            found: Newly discovered tools.
            runtime: Injected tool runtime, for the tool-call id.
            note: Guidance for the model. Stands alone when `found` is empty,
                otherwise trails the digest.

        Returns:
            A `Command` carrying both the tool result and the state update.
        """
        tool_call_id = runtime.tool_call_id
        if not found:
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=note,
                            name="arcade_select_tools",
                            tool_call_id=tool_call_id,
                        )
                    ]
                }
            )

        lines = "\n".join(f"- {t.digest()}" for t in found)
        trailer = f"\n\n{note}" if note else ""
        content = (
            f"{len(found)} tool(s) are now callable directly by name:\n{lines}\n"
            f"Call them as ordinary tools — do not use arcade_use_tool.{trailer}"
        )
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=content,
                        name="arcade_select_tools",
                        tool_call_id=tool_call_id,
                    )
                ],
                "arcade_catalog": {t.name: t.to_dict() for t in found},
                "arcade_promoted": [t.name for t in found],
            }
        )

    def _promoted_tools(self, state: Mapping[str, Any]) -> list[StructuredTool]:
        """Build tool definitions for the current promotion window."""
        catalog = _catalog(state)
        promoted = state.get("arcade_promoted") or []
        window = promoted[-self._max_promoted :]
        out: list[StructuredTool] = []
        for name in window:
            entry = catalog.get(name)
            if entry is not None:
                out.append(
                    _to_structured_tool(
                        SelectedTool.from_dict(entry), self._execute_raw
                    )
                )
        return out

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Advertise promoted Arcade tools and append discovery guidance.

        Args:
            request: The outgoing model request.
            handler: Downstream handler.

        Returns:
            The model response.
        """
        return handler(self._augment(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Async variant of `wrap_model_call`.

        Args:
            request: The outgoing model request.
            handler: Downstream async handler.

        Returns:
            The model response.
        """
        return await handler(self._augment(request))

    def _augment(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        """Apply promotion and prompt guidance to a model request."""
        overrides: dict[str, Any] = {}
        promoted = self._promoted_tools(request.state)
        if promoted:
            # Append rather than insert: a stable prefix keeps the cacheable
            # portion of the tool list intact as the window grows.
            overrides["tools"] = [*request.tools, *promoted]
        if self._system_prompt:
            overrides["system_message"] = _append_system_text(
                request, self._system_prompt
            )
        return request.override(**overrides) if overrides else request

    # ------------------------------------------------------------------
    # Execution of promoted tools
    # ------------------------------------------------------------------

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """Execute promoted Arcade tools, which the `ToolNode` does not know.

        Args:
            request: The tool call to run.
            handler: Downstream handler for registered tools.

        Returns:
            The tool result.
        """
        intercepted = self._intercept(request)
        return intercepted if intercepted is not None else handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Async variant of `wrap_tool_call`.

        Args:
            request: The tool call to run.
            handler: Downstream async handler.

        Returns:
            The tool result.
        """
        intercepted = self._intercept(request)
        return intercepted if intercepted is not None else await handler(request)

    def _intercept(self, request: ToolCallRequest) -> ToolMessage | None:
        """Return a result for an Arcade tool call, or `None` to pass through."""
        # A resolved tool is one the ToolNode owns, including our own
        # meta-tools. Only unresolved names can be promoted Arcade tools.
        if request.tool is not None:
            return None

        call = request.tool_call
        name = call.get("name", "")
        tool_call_id = call.get("id", "")
        catalog = _catalog(request.state)

        resolved = _resolve(name, catalog)
        if resolved is None:
            # Not ours either — let the normal unknown-tool path report it.
            if not catalog:
                return None
            return ToolMessage(
                content=_missing_hint([name], list(catalog)),
                name=name,
                tool_call_id=tool_call_id,
                status="error",
            )

        raw_args = call.get("args") or {}
        inputs = raw_args if isinstance(raw_args, dict) else {}
        content, ok = self._execute(resolved, inputs)
        return ToolMessage(
            content=content,
            name=name,
            tool_call_id=tool_call_id,
            status="success" if ok else "error",
        )

    def _execute(
        self, selected: SelectedTool, inputs: dict[str, Any]
    ) -> tuple[str, bool]:
        """Run one tool and render its outcome for the model.

        Returns:
            `(content, ok)` where `ok` is `False` for errors and auth prompts.
        """
        result = self._provider.execute(selected.fqn, inputs, user_id=self._user_id)
        if result.auth_required:
            return (
                f"Authorization required for {selected.toolkit or selected.name}. "
                f"Give this URL to the user and wait for them to confirm before "
                f"retrying:\n{result.auth_url}",
                False,
            )
        if not result.success:
            return f"Error from {selected.name}: {result.error}", False
        return _render(result.value), True

    def _execute_raw(self, fqn: str, inputs: dict[str, Any]) -> str:
        """Execute by FQN. Only reached if a promoted tool is invoked directly."""
        result = self._provider.execute(fqn, inputs, user_id=self._user_id)
        if result.auth_required:
            return f"Authorization required. Visit:\n{result.auth_url}"
        if not result.success:
            return f"Error: {result.error}"
        return _render(result.value)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _catalog(state: Mapping[str, Any]) -> dict[str, SelectedToolDict]:
    """Read the catalog out of agent state, tolerating absence."""
    value = state.get("arcade_catalog")
    return value if isinstance(value, dict) else {}


def _resolve(name: str, catalog: dict[str, SelectedToolDict]) -> SelectedTool | None:
    """Resolve a model-supplied name against the catalog, repairing near-misses."""
    entry = catalog.get(name)
    if entry is not None:
        return SelectedTool.from_dict(entry)
    # Models routinely drop the toolkit prefix or swap the separator. One
    # unambiguous candidate is a safe repair; several is not.
    candidates = find_candidates(list(catalog), name, limit=2)
    if len(candidates) == 1:
        return SelectedTool.from_dict(catalog[candidates[0]])
    return None


def _missing_hint(missing: Sequence[str], known: Sequence[str]) -> str:
    """Build a corrective error naming close matches from the catalog."""
    names = ", ".join(repr(m) for m in missing)
    parts = [f"Not in the discovered catalog: {names}."]
    suggestions: list[str] = []
    for name in missing:
        suggestions.extend(
            find_candidates(list(known), name, limit=_MAX_CANDIDATE_HINTS)
        )
    if suggestions:
        unique = list(dict.fromkeys(suggestions))[:_MAX_CANDIDATE_HINTS]
        parts.append("Did you mean: " + ", ".join(unique) + "?")
    else:
        parts.append("Call arcade_select_tools with a task description to discover it.")
    return " ".join(parts)


def _no_match_hint(tasks: Sequence[str]) -> str:
    """Build the message returned when selection finds nothing."""
    joined = "; ".join(tasks)
    return (
        f"No tools matched: {joined}. Try one plain-English task describing the "
        "whole workflow, or arcade_search_tools to browse the domain."
    )


def _render(value: Any) -> str:
    """Render a tool result as text the model can read."""
    if value is None:
        return "Done. The tool returned no output."
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, indent=2, default=str)
    except (TypeError, ValueError):
        return str(value)


def _append_system_text(request: ModelRequest[Any], text: str) -> Any:
    """Return a system message with `text` appended."""
    existing = request.system_message
    if existing is None:
        return SystemMessage(content=text)
    content = existing.content
    if isinstance(content, str):
        return existing.model_copy(update={"content": f"{content}\n\n{text}"})
    # Structured content (content blocks): append a trailing text block so
    # prompt-cache breakpoints earlier in the list stay put.
    if isinstance(content, list):
        return existing.model_copy(
            update={"content": [*content, {"type": "text", "text": text}]}
        )
    return existing


__all__ = ["ArcadeMiddleware", "ArcadeState"]
