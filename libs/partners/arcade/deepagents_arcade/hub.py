"""Provider backed by Arcade's hub MCP server.

The hub (`hub.arcade.dev/mcp`) already exposes `Arcade_SelectTools`,
`Arcade_SearchTools`, and `Arcade_UseTool` as ordinary MCP tools, with OAuth,
gateway scoping, and per-user authorization handled server-side. `HubProvider`
adapts those three calls to `ArcadeProvider`.

It deliberately does **not** open the MCP connection itself. Session lifecycle,
reconnection, and the OAuth handshake are solved in `deepagents-code`
(`MCPSessionManager`, `mcp_auth`, `mcp_providers/`); duplicating them here would
be a second implementation to keep correct. Instead `HubProvider` takes a
`ToolCaller` — anything that can invoke a named MCP tool and hand back the
decoded result — so the host supplies whichever client it already runs.

    from deepagents_arcade import ArcadeMiddleware, HubProvider

    provider = HubProvider(caller=my_session.call_tool)
    ArcadeMiddleware(provider=provider)

Because the hub speaks the envelope model, `execute` sends `query_id` — which
promotion keeps out of the model's hands but the client still carries, so
Condex selection logs correlate discovery with execution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from deepagents_arcade._schema import parse_tools
from deepagents_arcade.provider import (
    DEFAULT_SEARCH_LIMIT,
    DEFAULT_SELECT_LIMIT,
    ToolExecution,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepagents_arcade._schema import SelectedTool

_AUTH_URL_KEYS = ("authorization_url", "auth_url", "url")
_AUTH_MARKERS = ("authorization_required", "auth_required", "requires_authorization")


@runtime_checkable
class ToolCaller(Protocol):
    """Invokes a named MCP tool and returns its decoded result."""

    def __call__(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call `name` with `arguments`.

        Args:
            name: MCP tool name as advertised by the server.
            arguments: JSON-serializable arguments.

        Returns:
            The decoded tool result: a mapping, a list, or text.
        """
        ...


@dataclass(frozen=True)
class HubToolNames:
    """The hub's meta-tool names.

    Separate from `DiscoveryProfile.tools` — those are what *this* agent
    advertises to its model; these are what the *hub* advertises to us. The two
    are independent and both renameable.
    """

    select: str = "Arcade_SelectTools"
    search: str = "Arcade_SearchTools"
    execute: str = "Arcade_UseTool"


class HubProvider:
    """Discovery and execution through the hub's MCP meta-tools.

    Example:
        ```python
        # `call_tool` is whatever your MCP client exposes.
        provider = HubProvider(caller=session.call_tool)
        tools = provider.select(["post a status update in #eng"])
        ```
    """

    def __init__(
        self,
        *,
        caller: ToolCaller,
        names: HubToolNames | None = None,
        user_id: str | None = None,
    ) -> None:
        """Initialize the provider.

        Args:
            caller: Invokes a hub MCP tool and returns the decoded result.
            names: Override the hub's meta-tool names if the server renames them.
            user_id: Advisory only. The hub derives identity from the
                authenticated session, so this is sent as a hint and ignored by
                servers that scope by session.
        """
        self._call = caller
        self._names = names or HubToolNames()
        self._user_id = user_id

    @property
    def user_id(self) -> str | None:
        """Identity hint this provider was built with, if any."""
        return self._user_id

    @property
    def requires_user_id(self) -> bool:
        """The hub derives identity from the authenticated MCP session."""
        return False

    def select(
        self,
        tasks: Sequence[str],
        limit: int = DEFAULT_SELECT_LIMIT,
        *,
        user_id: str | None = None,
    ) -> list[SelectedTool]:
        """Select tools for `tasks` via the hub's semantic selector.

        Args:
            tasks: Plain-English task descriptions.
            limit: Maximum tools per task.
            user_id: Identity hint. The hub normally scopes by the authenticated
                session, so this is advisory.

        Returns:
            Selected tools in rank order. Empty when the call fails — the
            middleware turns that into the profile's no-match guidance rather
            than an exception.
        """
        arguments: dict[str, Any] = {"tasks": list(tasks), "limit": limit}
        effective_user = user_id or self._user_id
        if effective_user:
            arguments["user_id"] = effective_user
        payload = self._safe_call(self._names.select, arguments)
        tools, _ = parse_tools(payload)
        return tools

    def search(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
        *,
        user_id: str | None = None,
    ) -> list[SelectedTool]:
        """Keyword-search the hub catalog.

        Args:
            query: Free-form query.
            limit: Maximum results.
            user_id: Identity hint; advisory, as with `select`.

        Returns:
            Matching tools in rank order.
        """
        arguments: dict[str, Any] = {"query": query, "limit": limit}
        effective_user = user_id or self._user_id
        if effective_user:
            arguments["user_id"] = effective_user
        payload = self._safe_call(self._names.search, arguments)
        tools, _ = parse_tools(payload)
        return tools

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        """Execute a tool through the hub's envelope tool.

        Args:
            fqn: Fully-qualified Arcade tool name, version included.
            inputs: Tool inputs.
            user_id: Identity hint; the hub normally uses the session's.
            query_id: Selection correlation id, passed through when present.

        Returns:
            The execution outcome, including any authorization prompt.
        """
        arguments: dict[str, Any] = {"tool_name": fqn, "inputs": inputs}
        if query_id:
            arguments["query_id"] = query_id
        effective_user = user_id or self._user_id
        if effective_user:
            arguments["user_id"] = effective_user
        try:
            payload = self._call(self._names.execute, arguments)
        except Exception as exc:  # noqa: BLE001 - surface transport errors to the model
            return ToolExecution(success=False, error=f"{type(exc).__name__}: {exc}")
        return _to_execution(payload)

    def _safe_call(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call a discovery tool, returning `None` instead of raising.

        A failed *discovery* call should degrade to "found nothing", which the
        model can act on. A failed *execution* is different and stays an error.

        Decoding happens here so both discovery paths hand `parse_tools` plain
        data rather than an MCP content block or a JSON string.
        """
        try:
            return _decode(self._call(name, arguments))
        except Exception:  # noqa: BLE001 - discovery failure is not fatal
            return None


def _texts_from_blocks(blocks: list[Any]) -> str:
    """Join the text of any MCP content blocks in `blocks`."""
    return "\n".join(
        block["text"]
        for block in blocks
        if isinstance(block, dict)
        and isinstance(block.get("text"), str)
        and block["text"]
    )


def _decode(payload: Any) -> Any:
    """Unwrap the MCP content shapes into plain data.

    Servers return a mapping, a list of content blocks, a bare string of JSON,
    or `{"content": [{"type": "text", "text": "<json>"}]}`. All of them have to
    reach `parse_tools` as the same thing.
    """
    if isinstance(payload, str):
        try:
            return json.loads(payload)
        except (TypeError, ValueError):
            return payload
    if isinstance(payload, dict):
        content = payload.get("content")
        joined = _texts_from_blocks(content) if isinstance(content, list) else ""
        return _decode(joined) if joined else payload
    if isinstance(payload, list):
        joined = _texts_from_blocks(payload)
        return _decode(joined) if joined else payload
    return payload


def _find_auth_url(data: Any) -> str:
    """Search a decoded payload for an authorization URL."""
    if isinstance(data, dict):
        for key in _AUTH_URL_KEYS:
            value = data.get(key)
            if isinstance(value, str) and value.startswith("http"):
                return value
        for value in data.values():
            found = _find_auth_url(value)
            if found:
                return found
    elif isinstance(data, list):
        for item in data:
            found = _find_auth_url(item)
            if found:
                return found
    return ""


def _needs_auth(data: Any) -> bool:
    """Detect an authorization requirement in a decoded payload."""
    if isinstance(data, dict):
        for marker in _AUTH_MARKERS:
            if data.get(marker):
                return True
        status = data.get("status")
        if isinstance(status, str) and status.lower() in {"pending", "requires_auth"}:
            return True
    return False


def _auth_url_for(data: Any) -> str:
    """Return an authorization URL when the payload is asking for a grant.

    Some hub builds set an explicit marker; others only include the URL, so a
    URL plus any mention of authorization counts.
    """
    if _needs_auth(data):
        return _find_auth_url(data)
    if isinstance(data, dict):
        candidate = _find_auth_url(data)
        if candidate and "author" in json.dumps(data, default=str).lower():
            return candidate
    return ""


def _to_execution(payload: Any) -> ToolExecution:
    """Normalize a hub `UseTool` result into a `ToolExecution`."""
    data = _decode(payload)

    auth_url = _auth_url_for(data)
    if auth_url:
        return ToolExecution(
            success=False,
            auth_required=True,
            auth_url=auth_url,
            error="Authorization required.",
        )

    if isinstance(data, dict):
        if data.get("isError") or data.get("is_error"):
            return ToolExecution(success=False, error=_error_text(data))
        error = data.get("error")
        if error:
            return ToolExecution(success=False, error=_error_text(data))
        for key in ("value", "result", "output"):
            if key in data:
                inner = data[key]
                if isinstance(inner, dict) and "value" in inner:
                    return ToolExecution(success=True, value=inner["value"])
                return ToolExecution(success=True, value=inner)
    return ToolExecution(success=True, value=data)


def _error_text(data: dict[str, Any]) -> str:
    """Extract a readable error message from a hub error payload."""
    error = data.get("error")
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message:
            return message
    if isinstance(error, str) and error:
        return error
    content = data.get("content")
    if isinstance(content, str) and content:
        return content
    return "Tool execution failed."


__all__ = ["HubProvider", "HubToolNames", "ToolCaller"]
