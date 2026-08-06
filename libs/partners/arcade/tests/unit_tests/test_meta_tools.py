"""Every meta-tool role, exercised end-to-end through a real agent graph.

The other suites cover promotion, identity, auth and concurrency — each a
behaviour that cuts across roles. This one covers the four roles themselves, so
none of them is only reachable by accident. `search` in particular had no test
at all until this file existed: it was the one meta-tool the model could call
without any assertion about what came back.
"""

from typing import Any

from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_arcade import ArcadeMiddleware, load_profile
from tests.unit_tests.catalog import ALL_TOOLS, make_provider
from tests.unit_tests.chat_model import GenericFakeChatModel

_ISOLATED_ENV = "ARCADE_DISCOVERY_PROFILE_TEST_ONLY"


def _call(name: str, args: dict[str, Any], call_id: str = "c1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _agent(script: list[AIMessage], **kwargs: Any) -> Any:
    model = GenericFakeChatModel(messages=iter(script))
    model.call_history = []
    return create_deep_agent(
        model=model,
        middleware=[ArcadeMiddleware(provider=make_provider(), **kwargs)],
    )


def _result_for(messages: list[Any], name: str) -> ToolMessage:
    return next(m for m in messages if isinstance(m, ToolMessage) and m.name == name)


def _advertised(entry: dict[str, Any]) -> list[str]:
    out = []
    for tool in entry["tools"] or []:
        got = (
            tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None)
        )
        if got:
            out.append(got)
    return out


class TestSearchRole:
    """Browse the catalog. Names and descriptions only — nothing becomes callable."""

    def test_search_reports_matches(self) -> None:
        agent = _agent(
            [_call("arcade_search_tools", {"query": "slack"}), AIMessage(content="ok")]
        )

        result = agent.invoke({"messages": [HumanMessage(content="browse")]})

        message = _result_for(result["messages"], "arcade_search_tools")
        assert message.status == "success"
        assert "Slack_SendMessage" in message.content

    def test_search_does_not_promote(self) -> None:
        """The distinction that matters: browsing must not make tools callable."""
        model = GenericFakeChatModel(
            messages=iter(
                [
                    _call("arcade_search_tools", {"query": "slack"}),
                    AIMessage(content="ok"),
                ]
            )
        )
        model.call_history = []
        agent = create_deep_agent(
            model=model, middleware=[ArcadeMiddleware(provider=make_provider())]
        )

        result = agent.invoke({"messages": [HumanMessage(content="browse")]})

        assert not result.get("arcade_catalog"), "search wrote to the catalog"
        assert not result.get("arcade_promoted"), "search promoted a tool"
        # And the next model call must not have gained any concrete tool.
        assert "Slack_SendMessage" not in _advertised(model.call_history[-1])

    def test_search_points_at_selection(self) -> None:
        """A browse result has to tell the model how to make something callable."""
        agent = _agent(
            [_call("arcade_search_tools", {"query": "slack"}), AIMessage(content="ok")]
        )

        result = agent.invoke({"messages": [HumanMessage(content="browse")]})

        assert (
            "arcade_select_tools"
            in _result_for(result["messages"], "arcade_search_tools").content
        )

    def test_search_with_no_match_says_so(self) -> None:
        agent = _agent(
            [
                _call("arcade_search_tools", {"query": "xyzzy quuxbar"}),
                AIMessage(content="ok"),
            ]
        )

        result = agent.invoke({"messages": [HumanMessage(content="browse")]})

        message = _result_for(result["messages"], "arcade_search_tools")
        assert "No tools matched" in message.content
        assert "xyzzy quuxbar" in message.content

    def test_search_honours_an_explicit_limit(self) -> None:
        agent = _agent(
            [
                _call("arcade_search_tools", {"query": "slack message", "limit": 1}),
                AIMessage(content="ok"),
            ]
        )

        result = agent.invoke({"messages": [HumanMessage(content="browse")]})

        content = _result_for(result["messages"], "arcade_search_tools").content
        assert content.count("\n- ") == 1

    def test_a_junk_limit_falls_back_to_the_default(self) -> None:
        """Models pass strings and nulls; neither should crash a browse."""
        for junk in ("lots", None, -3, 0):
            agent = _agent(
                [
                    _call("arcade_search_tools", {"query": "slack", "limit": junk}),
                    AIMessage(content="ok"),
                ]
            )
            result = agent.invoke({"messages": [HumanMessage(content="browse")]})
            assert (
                _result_for(result["messages"], "arcade_search_tools").status
                == "success"
            )


class TestSchemaRole:
    """Bring a catalog entry back into the promoted window."""

    def _select_then_recall(self, names: list[str]) -> Any:
        return _agent(
            [
                _call("arcade_select_tools", {"tasks": ["send a slack message"]}, "c1"),
                _call("arcade_tool_schema", {"names": names}, "c2"),
                AIMessage(content="done"),
            ],
            max_promoted=8,
        )

    def test_recall_re_promotes_a_known_tool(self) -> None:
        agent = self._select_then_recall(["Slack_SendMessage"])

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        recalled = [
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_select_tools"
        ][-1]
        assert "Slack_SendMessage" in recalled.content
        assert result["arcade_promoted"][-1] == "Slack_SendMessage"

    def test_recall_of_an_unknown_name_suggests_a_candidate(self) -> None:
        agent = self._select_then_recall(["Slack_Send"])

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        recalled = [
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_select_tools"
        ][-1]
        assert "Slack_SendMessage" in recalled.content

    def test_recall_of_nothing_known_points_back_at_selection(self) -> None:
        agent = self._select_then_recall(["Notion_CreatePage"])

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        recalled = [
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "arcade_select_tools"
        ][-1]
        assert "arcade_select_tools" in recalled.content


class TestSelectRoleArgumentHandling:
    """Models supply loose arguments; none of them should raise."""

    def test_a_bare_string_task_is_accepted(self) -> None:
        agent = _agent(
            [
                _call("arcade_select_tools", {"tasks": "send a slack message"}),
                AIMessage(content="ok"),
            ]
        )

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        assert "Slack_SendMessage" in (result.get("arcade_catalog") or {})

    def test_missing_tasks_is_a_no_match_not_a_crash(self) -> None:
        agent = _agent([_call("arcade_select_tools", {}), AIMessage(content="ok")])

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        assert (
            "No tools matched"
            in _result_for(result["messages"], "arcade_select_tools").content
        )


class TestExecuteRoleArgumentHandling:
    def test_non_dict_inputs_are_treated_as_empty(self) -> None:
        agent = _agent(
            [
                _call("arcade_select_tools", {"tasks": ["send a slack message"]}, "c1"),
                _call(
                    "arcade_use_tool",
                    {"tool_name": "Slack_SendMessage", "inputs": "oops"},
                    "c2",
                ),
                AIMessage(content="done"),
            ]
        )

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        # The fixture handler echoes its inputs, so an empty dict is a success.
        assert _result_for(result["messages"], "arcade_use_tool").status == "success"


class TestAllRolesAreReachable:
    def test_every_role_is_advertised_and_dispatchable(self) -> None:
        """A role with no wiring would silently never be callable."""
        profile = load_profile(env_var=_ISOLATED_ENV)
        middleware = ArcadeMiddleware(provider=make_provider(), profile=profile)
        advertised = {t.name for t in middleware.tools}

        for role in ("select", "search", "schema", "execute"):
            name = profile.name_of(role)
            assert name in advertised, f"{role} is not advertised"
            assert profile.role_of(name) == role, f"{name} does not map back to {role}"

    def test_the_fixture_catalog_covers_more_than_one_toolkit(self) -> None:
        """Guards the tests above: a single-toolkit fixture would hide bugs."""
        assert len({t.toolkit for t in ALL_TOOLS}) >= 3
