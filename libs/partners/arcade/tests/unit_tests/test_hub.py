"""Tests for the hub-backed provider.

Exercised against a stub `ToolCaller`, so the MCP content shapes and the
envelope-to-`ToolExecution` normalization are pinned without a live hub.
"""

import json
from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_arcade import ArcadeMiddleware, ArcadeProvider
from deepagents_arcade.hub import HubProvider, HubToolNames
from tests.unit_tests.chat_model import GenericFakeChatModel

SELECT_RESULT = {
    "query_id": "q-hub",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "Slack.SendMessage@2.3.0",
                "description": "Post a message to a channel.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "channel": {"type": "string"},
                        "text": {"type": "string"},
                    },
                    "required": ["channel", "text"],
                },
            },
        }
    ],
}


class _Caller:
    """Records calls and replays canned results keyed by tool name."""

    def __init__(self, results: dict[str, Any] | None = None) -> None:
        self.results = results or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.raises: Exception | None = None

    def __call__(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        if self.raises is not None:
            raise self.raises
        return self.results.get(name)


class TestDiscovery:
    def test_select_calls_the_hub_meta_tool(self) -> None:
        caller = _Caller({"Arcade_SelectTools": SELECT_RESULT})
        provider = HubProvider(caller=caller)

        tools = provider.select(["post a status update"], limit=3)

        assert caller.calls[0] == (
            "Arcade_SelectTools",
            {"tasks": ["post a status update"], "limit": 3},
        )
        assert [t.name for t in tools] == ["Slack_SendMessage"]
        assert tools[0].fqn == "Slack.SendMessage@2.3.0"
        assert tools[0].query_id == "q-hub"

    def test_search_calls_the_hub_search_tool(self) -> None:
        caller = _Caller({"Arcade_SearchTools": SELECT_RESULT})
        provider = HubProvider(caller=caller)

        provider.search("slack", limit=7)

        assert caller.calls[0] == ("Arcade_SearchTools", {"query": "slack", "limit": 7})

    def test_hub_tool_names_are_overridable(self) -> None:
        caller = _Caller({"find": SELECT_RESULT})
        provider = HubProvider(
            caller=caller,
            names=HubToolNames(select="find", search="browse", execute="run"),
        )

        tools = provider.select(["x"])

        assert caller.calls[0][0] == "find"
        assert [t.name for t in tools] == ["Slack_SendMessage"]

    def test_mcp_text_content_block_is_decoded(self) -> None:
        caller = _Caller(
            {
                "Arcade_SelectTools": {
                    "content": [{"type": "text", "text": json.dumps(SELECT_RESULT)}]
                }
            }
        )

        tools = HubProvider(caller=caller).select(["x"])

        assert [t.name for t in tools] == ["Slack_SendMessage"]

    def test_bare_json_string_is_decoded(self) -> None:
        caller = _Caller({"Arcade_SelectTools": json.dumps(SELECT_RESULT)})

        tools = HubProvider(caller=caller).select(["x"])

        assert [t.name for t in tools] == ["Slack_SendMessage"]

    def test_discovery_failure_degrades_to_empty(self) -> None:
        """A failed selection must not raise — the model gets no-match guidance."""
        caller = _Caller()
        caller.raises = RuntimeError("session closed")

        assert HubProvider(caller=caller).select(["x"]) == []
        assert HubProvider(caller=caller).search("x") == []


class TestExecution:
    def test_execute_threads_query_id_the_model_never_sees(self) -> None:
        caller = _Caller({"Arcade_UseTool": {"value": {"ok": True}}})
        provider = HubProvider(caller=caller)

        result = provider.execute(
            "Slack.SendMessage@2.3.0", {"channel": "#eng"}, query_id="q-hub"
        )

        name, args = caller.calls[0]
        assert name == "Arcade_UseTool"
        assert args == {
            "tool_name": "Slack.SendMessage@2.3.0",
            "inputs": {"channel": "#eng"},
            "query_id": "q-hub",
        }
        assert result.success is True
        assert result.value == {"ok": True}

    def test_query_id_is_omitted_when_absent(self) -> None:
        caller = _Caller({"Arcade_UseTool": {"value": 1}})

        HubProvider(caller=caller).execute("A.B", {})

        assert "query_id" not in caller.calls[0][1]

    def test_authorization_payload_becomes_an_auth_prompt(self) -> None:
        caller = _Caller(
            {
                "Arcade_UseTool": {
                    "authorization_required": True,
                    "authorization_url": "https://arcade.dev/auth/z",
                }
            }
        )

        result = HubProvider(caller=caller).execute("A.B", {})

        assert result.auth_required is True
        assert result.auth_url == "https://arcade.dev/auth/z"
        assert result.success is False

    def test_nested_authorization_url_is_found(self) -> None:
        caller = _Caller(
            {
                "Arcade_UseTool": {
                    "status": "pending",
                    "authorization": {"url": "https://arcade.dev/auth/nested"},
                }
            }
        )

        result = HubProvider(caller=caller).execute("A.B", {})

        assert result.auth_required is True
        assert result.auth_url == "https://arcade.dev/auth/nested"

    def test_error_payload_is_reported(self) -> None:
        caller = _Caller({"Arcade_UseTool": {"error": {"message": "bad channel"}}})

        result = HubProvider(caller=caller).execute("A.B", {})

        assert result.success is False
        assert result.error == "bad channel"

    def test_is_error_flag_is_reported(self) -> None:
        caller = _Caller({"Arcade_UseTool": {"isError": True, "content": "boom"}})

        result = HubProvider(caller=caller).execute("A.B", {})

        assert result.success is False
        assert "boom" in result.error

    def test_execution_exception_is_an_error_not_a_crash(self) -> None:
        caller = _Caller()
        caller.raises = RuntimeError("connection reset")

        result = HubProvider(caller=caller).execute("A.B", {})

        assert result.success is False
        assert "connection reset" in result.error

    def test_plain_payload_passes_through_as_the_value(self) -> None:
        caller = _Caller({"Arcade_UseTool": {"messages": ["a", "b"]}})

        result = HubProvider(caller=caller).execute("A.B", {})

        assert result.success is True
        assert result.value == {"messages": ["a", "b"]}


class TestProtocolAndIntegration:
    def test_satisfies_the_provider_protocol(self) -> None:
        assert isinstance(HubProvider(caller=_Caller()), ArcadeProvider)

    def test_full_promotion_loop_over_the_hub(self) -> None:
        """Same middleware, hub transport: discover then call by name."""
        caller = _Caller(
            {
                "Arcade_SelectTools": SELECT_RESULT,
                "Arcade_UseTool": {"value": {"ok": True, "ts": "1"}},
            }
        )
        model = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "arcade_select_tools",
                                "args": {"tasks": ["post to slack"]},
                                "id": "c1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "Slack_SendMessage",
                                "args": {"channel": "#eng", "text": "hi"},
                                "id": "c2",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        model.call_history = []
        agent = create_deep_agent(
            model=model,
            middleware=[ArcadeMiddleware(provider=HubProvider(caller=caller))],
        )

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        executed = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "Slack_SendMessage"
        )
        assert executed.status == "success"
        # The client threaded query_id even though the model never saw it.
        use_call = next(c for c in caller.calls if c[0] == "Arcade_UseTool")
        assert use_call[1]["query_id"] == "q-hub"


@pytest.mark.parametrize("payload", [None, [], "", {}, "not json"])
def test_junk_payloads_do_not_raise(payload: Any) -> None:
    caller = _Caller({"Arcade_SelectTools": payload})
    assert HubProvider(caller=caller).select(["x"]) == []
