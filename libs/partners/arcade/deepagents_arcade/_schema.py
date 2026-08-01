"""Normalized tool schema and shape-tolerant parsing of Arcade payloads.

Arcade tool schemas reach us through several shapes depending on the transport:

* Engine `POST /v1/tools/select` — `{"query_id", "results": [{"task",
  "suggestions": [{"tool_name", "description", "input_schema", "toolkit",
  "version"}]}]}`
* Engine `POST /v1/tools/search` — `{"results": [<same suggestion shape>]}`
* Hub / Omni MCP `Arcade_SelectTools` — a JSON tool result carrying `tools`
  (or `results`, or `definitions`) of OpenAI-function-shaped dicts
  (`{"function": {"name", "description", "parameters"}}`).

Rather than branching on transport at every call site, every backend funnels
through `parse_tools` and yields `SelectedTool`. The parser is deliberately
lenient: payload shapes drift, and dropping one malformed entry beats failing a
whole selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict, TypeGuard

from deepagents_arcade._names import advertised_name, strip_version, toolkit_portion

_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


class SelectedToolDict(TypedDict):
    """Serialized `SelectedTool`, as stored in agent state.

    Agent state must be JSON-serializable for checkpointing, so the catalog
    holds these rather than dataclass instances.
    """

    fqn: str
    name: str
    description: str
    input_schema: dict[str, Any]
    toolkit: str
    requires_auth: bool
    query_id: str


@dataclass(frozen=True)
class SelectedTool:
    """One Arcade tool, normalized across every payload shape.

    Attributes:
        fqn: Original fully-qualified name including version
            (`Slack.SendMessage@2.3.0`). This is what gets sent back to Arcade
            on execute.
        name: Model-facing advertised name (`Slack_SendMessage`).
        description: Tool description as returned by Arcade.
        input_schema: JSON Schema for the tool's inputs.
        toolkit: Owning toolkit (`Slack`).
        requires_auth: Whether Arcade flagged this tool as needing user
            authorization. Advisory only — execute is authoritative.
        query_id: Correlates this schema with the selection that produced it.
    """

    fqn: str
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=lambda: dict(_EMPTY_SCHEMA))
    toolkit: str = ""
    requires_auth: bool = False
    query_id: str = ""

    def to_dict(self) -> SelectedToolDict:
        """Serialize for storage in agent state.

        Returns:
            A JSON-serializable mapping.
        """
        return {
            "fqn": self.fqn,
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "toolkit": self.toolkit,
            "requires_auth": self.requires_auth,
            "query_id": self.query_id,
        }

    @classmethod
    def from_dict(cls, data: SelectedToolDict | dict[str, Any]) -> SelectedTool:
        """Rebuild from its serialized form.

        Args:
            data: A mapping produced by `to_dict`.

        Returns:
            The reconstructed tool.
        """
        return cls(
            fqn=str(data.get("fqn", "")),
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            input_schema=dict(data.get("input_schema") or _EMPTY_SCHEMA),
            toolkit=str(data.get("toolkit", "")),
            requires_auth=bool(data.get("requires_auth", False)),
            query_id=str(data.get("query_id", "")),
        )

    def digest(self) -> str:
        """Render a one-line summary for a discovery tool result.

        Selection results deliberately return digests rather than full schemas —
        the schema reaches the model through the tool-definition channel via
        promotion, so repeating it here would just burn context twice.

        Returns:
            A single line: name, required params, and a trimmed description.
        """
        required = self.input_schema.get("required")
        params = ""
        if isinstance(required, list) and required:
            params = "(" + ", ".join(str(r) for r in required) + ")"
        summary = " ".join(self.description.split())
        if len(summary) > _DIGEST_DESC_LIMIT:
            summary = summary[: _DIGEST_DESC_LIMIT - 1].rstrip() + "…"
        auth = " [needs authorization]" if self.requires_auth else ""
        return f"{self.name}{params} — {summary}{auth}"


_DIGEST_DESC_LIMIT = 160


def _first_str(source: dict[str, Any], *keys: str) -> str:
    """Return the first key present in `source` whose value is a non-empty str."""
    for key in keys:
        value = source.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _extract_schema(source: dict[str, Any]) -> dict[str, Any]:
    """Pull an input schema out of any of the field names Arcade uses."""
    for key in ("input_schema", "inputSchema", "parameters", "input"):
        value = source.get(key)
        if isinstance(value, dict) and value:
            return value
    return dict(_EMPTY_SCHEMA)


def _requires_auth(source: dict[str, Any]) -> bool:
    """Detect an authorization requirement across the field names in use."""
    for key in ("requires_auth", "requiresAuth", "requires_authorization"):
        if bool(source.get(key)):
            return True
    requirements = source.get("requirements")
    if isinstance(requirements, dict):
        authorization = requirements.get("authorization")
        if isinstance(authorization, dict) and authorization:
            return True
    return False


def _parse_one(entry: Any, query_id: str) -> SelectedTool | None:
    """Normalize a single tool entry, or return `None` if unusable."""
    if not isinstance(entry, dict):
        return None

    # OpenAI function shape nests everything under `function`; Arcade's REST
    # shape is flat. Merge so the flat lookups below cover both, with the
    # nested values winning since they are the more specific source.
    source: dict[str, Any] = dict(entry)
    function = entry.get("function")
    if isinstance(function, dict):
        source.update(function)

    fqn = _first_str(
        source, "tool_name", "qualified_name", "fully_qualified_name", "name"
    )
    if not fqn:
        return None

    version = _first_str(source, "version")
    # Search/select results carry `version` in its own field, so the
    # reconstructed FQN needs it re-attached for execute to pin the version.
    if version and "@" not in fqn:
        fqn = f"{strip_version(fqn)}@{version}"

    toolkit = _first_str(source, "toolkit", "toolkit_name") or toolkit_portion(fqn)

    return SelectedTool(
        fqn=fqn,
        name=advertised_name(fqn),
        description=_first_str(source, "description", "summary"),
        input_schema=_extract_schema(source),
        toolkit=toolkit,
        requires_auth=_requires_auth(source),
        query_id=query_id,
    )


def _flatten_suggestions(results: list[Any]) -> list[Any]:
    """Flatten the per-task suggestion lists returned by select."""
    entries: list[Any] = []
    for task_result in results:
        if isinstance(task_result, dict):
            suggestions = task_result.get("suggestions")
            if isinstance(suggestions, list):
                entries.extend(suggestions)
    return entries


def _is_select_shape(results: Any) -> TypeGuard[list[Any]]:
    """Detect the select shape: a results list whose members hold suggestions."""
    return isinstance(results, list) and any(
        isinstance(r, dict) and "suggestions" in r for r in results
    )


def _entries_from_dict(payload: dict[str, Any]) -> list[Any]:
    """Locate the tool list inside a dict payload of any known shape."""
    results = payload.get("results")
    if _is_select_shape(results):
        return _flatten_suggestions(results)
    for key in ("results", "tools", "definitions", "suggestions"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    # A bare single tool, which `Arcade_UseTool` error paths sometimes return.
    if any(key in payload for key in ("name", "tool_name", "function")):
        return [payload]
    return []


def parse_tools(payload: Any) -> tuple[list[SelectedTool], str]:
    """Extract tools and a query id from any Arcade discovery payload.

    Accepts the Engine select shape (`results[].suggestions[]`), the Engine
    search shape (`results[]`), the MCP tool-result shape (`tools`/`results`/
    `definitions`), a bare list, and a bare single tool. Unusable entries are
    skipped; duplicates collapse on advertised name, first occurrence winning
    (selection returns results in rank order).

    Args:
        payload: Decoded JSON from any Arcade discovery call.

    Returns:
        `(tools, query_id)`. `query_id` is `""` when the payload carries none.
    """
    query_id = ""
    entries: list[Any] = []
    if isinstance(payload, dict):
        query_id = _first_str(payload, "query_id", "queryId", "correlation_id")
        entries = _entries_from_dict(payload)
    elif isinstance(payload, list):
        entries = payload

    tools: dict[str, SelectedTool] = {}
    for entry in entries:
        tool = _parse_one(entry, query_id)
        if tool is not None and tool.name not in tools:
            tools[tool.name] = tool
    return list(tools.values()), query_id
