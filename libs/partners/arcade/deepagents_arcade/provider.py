"""Transport layer: how tool schemas and executions reach Arcade.

`ArcadeProvider` is the seam the middleware talks to. Two implementations ship
here:

* `EngineProvider` — talks to an Arcade Engine (cloud or self-hosted). Semantic
  selection goes to `POST /v1/tools/select`, which is Condex-backed and is the
  same path the `Arcade.SelectTools` builtin uses.
* `StaticProvider` — an in-memory catalog with keyword scoring. Runs the whole
  discovery loop with no network, which is what the tests and the offline
  example use.

A hub-backed provider (`hub.arcade.dev/mcp` over MCP, reusing the OAuth and
session machinery in `deepagents-code`) is the natural third implementation and
slots in behind the same protocol.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from arcadepy import Arcade

from deepagents_arcade._schema import SelectedTool, parse_tools

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_SELECT_LIMIT = 5
DEFAULT_SEARCH_LIMIT = 10


@dataclass(frozen=True)
class ToolExecution:
    """Outcome of executing one Arcade tool.

    Attributes:
        success: Whether the tool ran and returned a value.
        value: The tool's output when `success` is `True`.
        error: Error text when `success` is `False`.
        auth_required: `True` when the call needs user authorization first.
        auth_url: Sign-in URL to visit when `auth_required` is `True`.
    """

    success: bool
    value: Any = None
    error: str = ""
    auth_required: bool = False
    auth_url: str = ""


@runtime_checkable
class ArcadeProvider(Protocol):
    """Transport for Arcade tool discovery and execution."""

    def select(
        self, tasks: Sequence[str], limit: int = DEFAULT_SELECT_LIMIT
    ) -> list[SelectedTool]:
        """Select tools semantically for one or more plain-English tasks.

        Args:
            tasks: Plain-English task descriptions, one per workflow.
            limit: Maximum tools to return per task.

        Returns:
            Selected tools in rank order, each carrying a full input schema.
        """
        ...

    def search(
        self, query: str, limit: int = DEFAULT_SEARCH_LIMIT
    ) -> list[SelectedTool]:
        """Keyword-search the catalog for browsing a domain.

        Args:
            query: Free-form query.
            limit: Maximum tools to return.

        Returns:
            Matching tools in rank order.
        """
        ...

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        """Execute a tool by fully-qualified name.

        Args:
            fqn: Fully-qualified Arcade tool name, version included.
            inputs: Tool inputs matching the tool's input schema.
            user_id: Arcade user identity to execute as.
            query_id: Selection that surfaced this tool. Promotion keeps this
                out of the model's hands, but passing it through preserves the
                discovery-to-execution correlation Condex logs.

        Returns:
            The execution outcome, including any authorization prompt.
        """
        ...


class EngineProvider:
    """Provider backed by an Arcade Engine over REST.

    Selection uses `POST /v1/tools/select`, which `arcadepy` does not expose as
    a typed method, so it goes out through the client's raw `post`. Execution
    and authorization use the typed `tools.execute` / `tools.authorize`
    resources.

    Example:
        ```python
        provider = EngineProvider()  # reads ARCADE_API_KEY / ARCADE_BASE_URL
        tools = provider.select(["post a status update in the #eng channel"])
        ```
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        user_id: str | None = None,
        gateway_id: str | None = None,
        client: Any = None,
    ) -> None:
        """Initialize the provider.

        Args:
            api_key: Arcade API key. Defaults to `$ARCADE_API_KEY`.
            base_url: Engine base URL. Defaults to `$ARCADE_BASE_URL`, then to
                the `arcadepy` default (`https://api.arcade.dev`).
            user_id: Default Arcade user identity for execution. Defaults to
                `$ARCADE_USER_ID`.
            gateway_id: Restrict selection to one gateway's tool set. Defaults
                to `$ARCADE_GATEWAY_ID`.
            client: Pre-built `arcadepy.Arcade` client. Supplying this ignores
                `api_key` and `base_url` and is the injection point for tests.

        """
        if client is None:
            kwargs: dict[str, Any] = {}
            resolved_key = api_key or os.environ.get("ARCADE_API_KEY")
            if resolved_key:
                kwargs["api_key"] = resolved_key
            resolved_url = base_url or os.environ.get("ARCADE_BASE_URL")
            if resolved_url:
                kwargs["base_url"] = resolved_url
            client = Arcade(**kwargs)
        self._client = client
        self._user_id = user_id or os.environ.get("ARCADE_USER_ID") or None
        self._gateway_id = gateway_id or os.environ.get("ARCADE_GATEWAY_ID") or None

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        """POST to the Engine and return the decoded body."""
        return self._client.post(path, body=body, cast_to=object)

    def select(
        self, tasks: Sequence[str], limit: int = DEFAULT_SELECT_LIMIT
    ) -> list[SelectedTool]:
        """Select tools for `tasks` via the Engine's Condex-backed selector.

        Args:
            tasks: Plain-English task descriptions.
            limit: Maximum tools per task (`top_k`).

        Returns:
            Selected tools in rank order.
        """
        body: dict[str, Any] = {"tasks": list(tasks), "top_k": limit}
        if self._user_id:
            body["user_id"] = self._user_id
        if self._gateway_id:
            body["gateway_id"] = self._gateway_id
        tools, _ = parse_tools(self._post("/v1/tools/select", body))
        return tools

    def search(
        self, query: str, limit: int = DEFAULT_SEARCH_LIMIT
    ) -> list[SelectedTool]:
        """Keyword-search the Engine catalog.

        Args:
            query: Free-form query.
            limit: Maximum tools to return (`top_k`).

        Returns:
            Matching tools in rank order.
        """
        body: dict[str, Any] = {"query": query, "top_k": limit}
        if self._user_id:
            body["user_id"] = self._user_id
        if self._gateway_id:
            body["gateway_id"] = self._gateway_id
        tools, _ = parse_tools(self._post("/v1/tools/search", body))
        return tools

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        """Execute a tool, surfacing an authorization prompt when required.

        Args:
            fqn: Fully-qualified tool name, version included.
            inputs: Tool inputs.
            user_id: Override the provider's default user identity.
            query_id: Ignored — `tools.execute` has no correlation field. The
                Engine correlates by tool name and user instead.

        Returns:
            The execution outcome.
        """
        del query_id
        effective_user = user_id or self._user_id
        kwargs: dict[str, Any] = {"tool_name": fqn, "input": inputs}
        if effective_user:
            kwargs["user_id"] = effective_user
        try:
            response = self._client.tools.execute(**kwargs)
        except Exception as exc:  # noqa: BLE001 - surface transport errors to the model
            auth_url = _auth_url_from_exception(exc)
            if auth_url:
                return ToolExecution(
                    success=False,
                    auth_required=True,
                    auth_url=auth_url,
                    error="Authorization required.",
                )
            return ToolExecution(success=False, error=f"{type(exc).__name__}: {exc}")
        return _execution_from_response(response)


def _get(source: Any, key: str) -> Any:
    """Read `key` from a mapping or an attribute-style response object."""
    if isinstance(source, dict):
        return source.get(key)
    return getattr(source, key, None)


def _auth_url_from_exception(exc: Exception) -> str:
    """Extract an authorization URL from an SDK exception, if it carries one."""
    body = getattr(exc, "body", None)
    if body is None:
        return ""
    url = _get(body, "authorization_url") or _get(body, "auth_url")
    return url if isinstance(url, str) else ""


def _execution_from_response(response: Any) -> ToolExecution:
    """Normalize an `ExecuteToolResponse` into a `ToolExecution`."""
    output = _get(response, "output")
    error = _get(output, "error") if output is not None else None
    authorization = _get(response, "authorization")

    if authorization is not None:
        status = _get(authorization, "status")
        url = _get(authorization, "url") or _get(authorization, "authorization_url")
        # `completed` means the user already authorized; anything else is a
        # prompt the model has to surface before the call can succeed.
        if status != "completed" and isinstance(url, str) and url:
            return ToolExecution(
                success=False,
                auth_required=True,
                auth_url=url,
                error="Authorization required.",
            )

    if error is not None:
        message = _get(error, "message") or str(error)
        return ToolExecution(success=False, error=str(message))

    if _get(response, "success") is False:
        return ToolExecution(success=False, error="Tool execution failed.")

    value = _get(output, "value") if output is not None else None
    return ToolExecution(success=True, value=value)


class StaticProvider:
    """Provider over an in-memory catalog, with keyword scoring for selection.

    Runs the full discovery → promotion → execution loop with no network. Used
    by the unit tests and by the offline example.

    Example:
        ```python
        provider = StaticProvider(
            tools=[
                SelectedTool(
                    fqn="Slack.SendMessage@2.3.0",
                    name="Slack_SendMessage",
                    description="Post a message to a Slack channel.",
                    input_schema={
                        "type": "object",
                        "properties": {"channel": {"type": "string"}},
                        "required": ["channel"],
                    },
                    toolkit="Slack",
                )
            ],
            handlers={"Slack.SendMessage@2.3.0": lambda inputs: {"ok": True}},
        )
        ```
    """

    def __init__(
        self,
        tools: Sequence[SelectedTool],
        handlers: dict[str, Any] | None = None,
        *,
        query_id: str = "static-query",
    ) -> None:
        """Initialize the provider.

        Args:
            tools: The catalog to select and search over.
            handlers: Maps FQN to a callable taking the input dict and
                returning the tool's output. Unmapped tools return an error.
            query_id: Query id stamped onto every selected tool.
        """
        self._tools = [replace(tool, query_id=query_id) for tool in tools]
        self._handlers = handlers or {}

    def _rank(self, text: str, limit: int) -> list[SelectedTool]:
        """Score the catalog against whitespace-split terms in `text`."""
        terms = [t for t in text.lower().split() if len(t) > 2]  # noqa: PLR2004
        scored: list[tuple[int, int, SelectedTool]] = []
        for index, tool in enumerate(self._tools):
            haystack = f"{tool.name} {tool.toolkit} {tool.description}".lower()
            score = sum(1 for term in terms if term in haystack)
            if score:
                # Index breaks ties so ordering stays deterministic.
                scored.append((-score, index, tool))
        scored.sort()
        return [tool for _, _, tool in scored[:limit]]

    def select(
        self, tasks: Sequence[str], limit: int = DEFAULT_SELECT_LIMIT
    ) -> list[SelectedTool]:
        """Select tools for `tasks` by keyword overlap.

        Args:
            tasks: Plain-English task descriptions.
            limit: Maximum tools per task.

        Returns:
            Selected tools, de-duplicated across tasks.
        """
        seen: dict[str, SelectedTool] = {}
        for task in tasks:
            for tool in self._rank(task, limit):
                seen.setdefault(tool.name, tool)
        return list(seen.values())

    def search(
        self, query: str, limit: int = DEFAULT_SEARCH_LIMIT
    ) -> list[SelectedTool]:
        """Keyword-search the catalog.

        Args:
            query: Free-form query.
            limit: Maximum tools to return.

        Returns:
            Matching tools in rank order.
        """
        return self._rank(query, limit)

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        """Execute via the configured handler for `fqn`.

        Args:
            fqn: Fully-qualified tool name.
            inputs: Tool inputs.
            user_id: Ignored; present for protocol conformance.
            query_id: Ignored; present for protocol conformance.

        Returns:
            The handler's result, or an error when no handler is registered.
        """
        del user_id, query_id
        handler = self._handlers.get(fqn)
        if handler is None:
            return ToolExecution(
                success=False, error=f"No handler registered for {fqn!r}."
            )
        try:
            return ToolExecution(success=True, value=handler(inputs))
        except Exception as exc:  # noqa: BLE001 - mirror EngineProvider behavior
            return ToolExecution(success=False, error=f"{type(exc).__name__}: {exc}")


__all__ = [
    "ArcadeProvider",
    "EngineProvider",
    "StaticProvider",
    "ToolExecution",
]
