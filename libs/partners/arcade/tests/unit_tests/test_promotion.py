"""End-to-end tests for the discovery → promotion → execution loop.

These are the tests that matter: they run a real `create_deep_agent` graph with
a scripted model and assert that a tool discovered at turn 1 is advertised as a
first-class tool definition at turn 2, and executes when called by name.
"""

from typing import Any

from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_arcade import ArcadeMiddleware
from tests.unit_tests.catalog import ALL_TOOLS, make_provider
from tests.unit_tests.chat_model import GenericFakeChatModel


def _tool_names(entry: dict[str, Any]) -> list[str]:
    """Extract advertised tool names from a recorded model call."""
    names = []
    for t in entry["tools"] or []:
        name = t.get("name") if isinstance(t, dict) else getattr(t, "name", None)
        if name:
            names.append(name)
    return names


def _build_agent(model: GenericFakeChatModel, **kwargs: Any) -> Any:
    """Create an agent wired to the fixture provider."""
    middleware = ArcadeMiddleware(provider=make_provider(), **kwargs)
    return create_deep_agent(model=model, middleware=[middleware])


def _select_call(tasks: list[str], call_id: str = "c1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "arcade_select_tools",
                "args": {"tasks": tasks},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


class TestPromotion:
    """A selected tool becomes a real, callable tool on the next turn."""

    def test_selected_tool_is_advertised_on_the_next_call(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["post a status update in the eng slack channel"]),
                    AIMessage(content="Found it."),
                ]
            )
        )
        model.call_history = []
        agent = _build_agent(model)

        agent.invoke({"messages": [HumanMessage(content="post to slack")]})

        first, second = model.call_history[0], model.call_history[1]
        assert "Slack_SendMessage" not in _tool_names(first)
        assert "arcade_select_tools" in _tool_names(first)
        # The whole point: promotion put the concrete tool on the second call.
        assert "Slack_SendMessage" in _tool_names(second)

    def test_promoted_tool_carries_the_real_input_schema(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [_select_call(["send a slack message"]), AIMessage(content="ok")]
            )
        )
        model.call_history = []
        agent = _build_agent(model)

        agent.invoke({"messages": [HumanMessage(content="slack")]})

        promoted = next(
            t
            for t in model.call_history[1]["tools"]
            if getattr(t, "name", None) == "Slack_SendMessage"
        )
        schema = promoted.tool_call_schema
        assert schema["properties"]["channel"]["type"] == "string"
        assert set(schema["required"]) == {"channel", "text"}

    def test_promoted_tool_executes_when_called_by_name(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["send a slack message"]),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "Slack_SendMessage",
                                "args": {"channel": "#eng", "text": "shipping"},
                                "id": "c2",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="Posted."),
                ]
            )
        )
        model.call_history = []
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="post to slack")]})

        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        executed = next(m for m in tool_messages if m.name == "Slack_SendMessage")
        assert executed.status == "success"
        assert "#eng" in executed.content
        assert "shipping" in executed.content

    def test_selection_result_is_a_digest_not_a_schema(self) -> None:
        """Selection must not spend context restating the schema it promotes."""
        model = GenericFakeChatModel(
            messages=iter(
                [_select_call(["send a slack message"]), AIMessage(content="ok")]
            )
        )
        model.call_history = []
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        digest = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_select_tools"
        )
        assert "Slack_SendMessage" in digest.content
        assert "(channel, text)" in digest.content
        # The JSON Schema itself travels via the tool definition, not the result.
        assert '"properties"' not in digest.content
        assert "type" not in digest.content.lower().split("callable")[0]

    def test_catalog_and_promotion_land_in_state(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [_select_call(["send a slack message"]), AIMessage(content="ok")]
            )
        )
        model.call_history = []
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        assert "Slack_SendMessage" in result["arcade_catalog"]
        # Every tool written to the catalog is also promoted.
        assert set(result["arcade_promoted"]) == set(result["arcade_catalog"])
        entry = result["arcade_catalog"]["Slack_SendMessage"]
        # The FQN with version survives for execution even though the
        # advertised name drops it.
        assert entry["fqn"] == "Slack.SendMessage@2.3.0"


class TestPromotionWindow:
    """The promotion budget bounds how much schema the model carries."""

    def test_window_keeps_the_most_recent(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["slack channels message post"], "c1"),
                    _select_call(["calendar events list"], "c2"),
                    AIMessage(content="done"),
                ]
            )
        )
        model.call_history = []
        middleware = ArcadeMiddleware(provider=make_provider(), max_promoted=1)
        agent = create_deep_agent(model=model, middleware=[middleware])

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        # Two selections happened, so the catalog holds more than the window.
        assert len(result["arcade_catalog"]) > 1
        final = _tool_names(model.call_history[-1])
        promoted = [n for n in final if n in result["arcade_catalog"]]
        assert len(promoted) == 1
        assert promoted[0] == result["arcade_promoted"][-1]

    def test_reselecting_moves_a_tool_to_the_front_of_the_window(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["slack message post"], "c1"),
                    _select_call(["calendar events list"], "c2"),
                    _select_call(["slack message post"], "c3"),
                    AIMessage(content="done"),
                ]
            )
        )
        model.call_history = []
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        promoted = result["arcade_promoted"]
        # Re-selection must not duplicate the entry...
        assert promoted.count("Slack_SendMessage") == 1
        # ...and must move it behind the calendar tool selected in between, so
        # a shrinking window evicts the calendar tool first.
        assert promoted.index("Slack_SendMessage") > promoted.index(
            "GoogleCalendar_ListEvents"
        )


class TestNameRepair:
    """A bare method name is a self-correcting error, not a dead end."""

    def test_bare_method_name_resolves_to_the_fqn(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["send a slack message"]),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "SendMessage",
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
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        repaired = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "SendMessage"
        )
        assert repaired.status == "success"
        assert "#eng" in repaired.content

    def test_partial_name_resolves_when_unambiguous(self) -> None:
        """`Slack_Send` can only mean one thing, so repair it rather than error."""
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["slack message post"]),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "arcade_use_tool",
                                "args": {
                                    "tool_name": "Slack_Send",
                                    "inputs": {"channel": "#eng", "text": "hi"},
                                },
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
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        msg = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_use_tool"
        )
        assert msg.status == "success"

    def test_ambiguous_name_lists_candidates_instead_of_guessing(self) -> None:
        """`Send` matches both Slack and Gmail, so the model must choose."""
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["send a slack message", "send an email"]),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "arcade_use_tool",
                                "args": {"tool_name": "Send", "inputs": {}},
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
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        err = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_use_tool"
        )
        assert err.status == "error"
        assert "Did you mean" in err.content
        assert "Slack_SendMessage" in err.content
        assert "Gmail_SendEmail" in err.content

    def test_undiscovered_name_points_back_at_selection(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["slack message post"]),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "arcade_use_tool",
                                "args": {
                                    "tool_name": "Notion_CreatePage",
                                    "inputs": {},
                                },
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
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        err = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_use_tool"
        )
        assert err.status == "error"
        assert "arcade_select_tools" in err.content


class TestAuthAndErrors:
    """Authorization prompts and failures reach the model as guidance."""

    def test_auth_required_surfaces_the_url(self) -> None:
        from deepagents_arcade import StaticProvider, ToolExecution

        class AuthProvider(StaticProvider):
            def execute(
                self,
                fqn: str,
                inputs: dict[str, Any],
                *,
                user_id: str | None = None,
                query_id: str = "",
            ) -> ToolExecution:
                del fqn, inputs, user_id, query_id
                return ToolExecution(
                    success=False,
                    auth_required=True,
                    auth_url="https://arcade.dev/auth/abc",
                )

        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["list calendar events"]),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "GoogleCalendar_ListEvents",
                                "args": {"min_end_datetime": "2026-01-01T00:00:00Z"},
                                "id": "c2",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="Please sign in."),
                ]
            )
        )
        model.call_history = []
        middleware = ArcadeMiddleware(provider=AuthProvider(ALL_TOOLS))
        agent = create_deep_agent(model=model, middleware=[middleware])

        result = agent.invoke({"messages": [HumanMessage(content="calendar")]})

        msg = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "GoogleCalendar_ListEvents"
        )
        assert msg.status == "error"
        assert "https://arcade.dev/auth/abc" in msg.content
        assert "wait" in msg.content.lower()

    def test_no_match_returns_actionable_guidance(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["xyzzy nonexistent capability"]),
                    AIMessage(content="no"),
                ]
            )
        )
        model.call_history = []
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        msg = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_select_tools"
        )
        assert "No tools matched" in msg.content
        assert "arcade_search_tools" in msg.content
        assert "arcade_promoted" not in result or not result.get("arcade_promoted")


class TestPromptGuidance:
    """The discovery contract reaches the model."""

    def test_guidance_is_appended_to_the_system_message(self) -> None:
        model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]))
        model.call_history = []
        agent = _build_agent(model)

        agent.invoke({"messages": [HumanMessage(content="hello")]})

        system = model.call_history[0]["messages"][0]
        assert "arcade_select_tools" in system.content
        assert "One task per workflow" in system.content

    def test_guidance_can_be_disabled(self) -> None:
        model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]))
        model.call_history = []
        agent = _build_agent(model, include_system_prompt=False)

        agent.invoke({"messages": [HumanMessage(content="hello")]})

        system = model.call_history[0]["messages"][0]
        assert "arcade_select_tools" not in system.content


class TestSelectionNotes:
    """A successful selection must not carry miss guidance.

    Regression: `_promote` briefly took one `note` serving both the empty and
    non-empty cases, so every successful selection trailed "No tools matched".
    """

    def test_successful_selection_has_no_no_match_text(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [_select_call(["send a slack message"]), AIMessage(content="ok")]
            )
        )
        model.call_history = []
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        digest = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_select_tools"
        )
        assert "Slack_SendMessage" in digest.content
        assert "No tools matched" not in digest.content

    def test_partial_schema_recall_reports_the_unknown_names(self) -> None:
        """A partial hit must promote what it found *and* flag what it didn't."""
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _select_call(["send a slack message"], "c1"),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "arcade_tool_schema",
                                "args": {
                                    "names": ["Slack_SendMessage", "Notion_CreatePage"]
                                },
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
        agent = _build_agent(model)

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        recalled = [
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_select_tools"
        ][-1]
        assert "Slack_SendMessage" in recalled.content
        assert "Notion_CreatePage" in recalled.content
