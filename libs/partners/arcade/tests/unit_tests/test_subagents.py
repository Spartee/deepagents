"""Does the discovered catalog survive the subagent boundary?

`SubAgentMiddleware` forwards parent state to children minus `_EXCLUDED_STATE_KEYS`
and any key marked `PrivateStateAttr` (`subagents.py:537`), and merges the child's
state back on return (`subagents.py:484`). The Arcade keys are marked neither, so
in principle both directions work. These tests pin that, because the failure mode
is silent: a subagent that cannot see the parent's catalog just reports the
capability as unavailable.
"""

from typing import Any

from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_arcade import ArcadeMiddleware
from tests.unit_tests.catalog import make_provider
from tests.unit_tests.chat_model import GenericFakeChatModel


def _select(tasks: list[str], call_id: str) -> AIMessage:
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


def _call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _tool_names(entry: dict[str, Any]) -> list[str]:
    out = []
    for t in entry["tools"] or []:
        name = t.get("name") if isinstance(t, dict) else getattr(t, "name", None)
        if name:
            out.append(name)
    return out


class TestCatalogCrossesTheSubagentBoundary:
    def test_subagent_inherits_the_parent_catalog_and_can_call_it(self) -> None:
        """Parent discovers; child calls the promoted tool without re-selecting."""
        # The child's script never selects — if promotion did not reach it, the
        # Slack_SendMessage call would fall through as an unknown tool.
        child_model = GenericFakeChatModel(
            messages=iter(
                [
                    _call(
                        "Slack_SendMessage",
                        {"channel": "#eng", "text": "from the child"},
                        "child1",
                    ),
                    AIMessage(content="Child posted."),
                ]
            )
        )
        child_model.call_history = []

        child = create_deep_agent(
            model=child_model,
            middleware=[ArcadeMiddleware(provider=make_provider())],
        )

        parent_model = GenericFakeChatModel(
            messages=iter(
                [
                    _select(["send a slack message"], "p1"),
                    _call(
                        "task",
                        {"description": "post the update", "subagent_type": "poster"},
                        "p2",
                    ),
                    AIMessage(content="Delegated."),
                ]
            )
        )
        parent_model.call_history = []

        parent = create_deep_agent(
            model=parent_model,
            middleware=[ArcadeMiddleware(provider=make_provider())],
            subagents=[
                {
                    "name": "poster",
                    "description": "Posts messages.",
                    "runnable": child,
                }
            ],
        )

        parent.invoke({"messages": [HumanMessage(content="post to slack")]})

        # The child saw the promoted tool in its own tool list.
        assert any(
            "Slack_SendMessage" in _tool_names(entry)
            for entry in child_model.call_history
        ), "parent's catalog did not reach the subagent's advertised tools"

    def test_subagent_discovery_flows_back_to_the_parent(self) -> None:
        """A child that discovers should enrich the parent's catalog."""
        child_model = GenericFakeChatModel(
            messages=iter(
                [
                    _select(["list calendar events"], "child1"),
                    AIMessage(content="Found calendar tools."),
                ]
            )
        )
        child_model.call_history = []
        child = create_deep_agent(
            model=child_model,
            middleware=[ArcadeMiddleware(provider=make_provider())],
        )

        parent_model = GenericFakeChatModel(
            messages=iter(
                [
                    _call(
                        "task",
                        {
                            "description": "find calendar tools",
                            "subagent_type": "scout",
                        },
                        "p1",
                    ),
                    AIMessage(content="Scout reported."),
                ]
            )
        )
        parent_model.call_history = []
        parent = create_deep_agent(
            model=parent_model,
            middleware=[ArcadeMiddleware(provider=make_provider())],
            subagents=[
                {"name": "scout", "description": "Finds tools.", "runnable": child}
            ],
        )

        result = parent.invoke({"messages": [HumanMessage(content="what can you do?")]})

        catalog = result.get("arcade_catalog") or {}
        assert "GoogleCalendar_ListEvents" in catalog, (
            "subagent's discovery did not merge back into the parent catalog"
        )

    def test_subagent_without_the_middleware_does_not_crash(self) -> None:
        """A plain subagent inherits the state keys but ignores them."""
        child_model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]))
        child_model.call_history = []
        child = create_deep_agent(model=child_model)

        parent_model = GenericFakeChatModel(
            messages=iter(
                [
                    _select(["send a slack message"], "p1"),
                    _call(
                        "task",
                        {"description": "do a thing", "subagent_type": "plain"},
                        "p2",
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        parent_model.call_history = []
        parent = create_deep_agent(
            model=parent_model,
            middleware=[ArcadeMiddleware(provider=make_provider())],
            subagents=[
                {"name": "plain", "description": "No arcade.", "runnable": child}
            ],
        )

        result = parent.invoke({"messages": [HumanMessage(content="go")]})

        task_result = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "task"
        )
        assert task_result.status == "success"
        # The parent's catalog is intact after the round trip.
        assert "Slack_SendMessage" in (result.get("arcade_catalog") or {})
