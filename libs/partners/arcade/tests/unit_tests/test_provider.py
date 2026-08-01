"""Tests for the transport layer.

`EngineProvider` is exercised against a stub `arcadepy` client so the wire
contract (paths, request bodies, response normalization) is pinned without
touching the network.
"""

from typing import Any

import pytest

from deepagents_arcade import EngineProvider, SelectedTool, StaticProvider
from tests.unit_tests.catalog import ALL_TOOLS, SLACK_SEND
from tests.unit_tests.test_schema import SELECT_PAYLOAD


class _StubTools:
    def __init__(self, response: Any = None, raises: Exception | None = None) -> None:
        self.response = response
        self.raises = raises
        self.calls: list[dict[str, Any]] = []

    def execute(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.raises is not None:
            raise self.raises
        return self.response


class _StubClient:
    """Minimal stand-in for `arcadepy.Arcade`."""

    def __init__(
        self, post_response: Any = None, tools: _StubTools | None = None
    ) -> None:
        self.post_response = post_response
        self.tools = tools or _StubTools()
        self.posts: list[tuple[str, dict[str, Any]]] = []

    def post(self, path: str, *, body: dict[str, Any], cast_to: Any) -> Any:
        del cast_to
        self.posts.append((path, body))
        return self.post_response


class TestEngineProviderDiscovery:
    def test_select_posts_to_the_select_endpoint(self) -> None:
        client = _StubClient(post_response=SELECT_PAYLOAD)
        provider = EngineProvider(
            client=client, user_id="sam@arcade.dev", gateway_id="gw-1"
        )

        tools = provider.select(["post a status update"], limit=3)

        path, body = client.posts[0]
        assert path == "/v1/tools/select"
        assert body == {
            "tasks": ["post a status update"],
            "top_k": 3,
            "user_id": "sam@arcade.dev",
            "gateway_id": "gw-1",
        }
        assert [t.name for t in tools] == ["Slack_SendMessage"]

    def test_search_posts_to_the_search_endpoint(self) -> None:
        client = _StubClient(post_response={"results": []})
        provider = EngineProvider(client=client)

        provider.search("slack", limit=7)

        path, body = client.posts[0]
        assert path == "/v1/tools/search"
        # Optional identity fields are omitted rather than sent as null.
        assert body == {"query": "slack", "top_k": 7}

    def test_identity_comes_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ARCADE_USER_ID", "env@arcade.dev")
        monkeypatch.setenv("ARCADE_GATEWAY_ID", "env-gw")
        client = _StubClient(post_response={"results": []})

        EngineProvider(client=client).select(["x"])

        _, body = client.posts[0]
        assert body["user_id"] == "env@arcade.dev"
        assert body["gateway_id"] == "env-gw"


class _Output:
    def __init__(self, value: Any = None, error: Any = None) -> None:
        self.value = value
        self.error = error


class _Authorization:
    def __init__(self, status: str, url: str = "") -> None:
        self.status = status
        self.url = url


class _Response:
    def __init__(self, output: Any = None, authorization: Any = None) -> None:
        self.output = output
        self.authorization = authorization


class TestEngineProviderExecution:
    def test_success_unwraps_the_output_value(self) -> None:
        tools = _StubTools(response=_Response(output=_Output(value={"ok": True})))
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("Slack.SendMessage@2.3.0", {"channel": "#eng"})

        assert result.success is True
        assert result.value == {"ok": True}
        assert tools.calls[0] == {
            "tool_name": "Slack.SendMessage@2.3.0",
            "input": {"channel": "#eng"},
            "user_id": "sam",
        }

    def test_pending_authorization_becomes_an_auth_prompt(self) -> None:
        tools = _StubTools(
            response=_Response(
                authorization=_Authorization("pending", "https://arcade.dev/auth/x"),
            )
        )
        provider = EngineProvider(client=_StubClient(tools=tools))

        result = provider.execute("Slack.SendMessage@2.3.0", {})

        assert result.auth_required is True
        assert result.auth_url == "https://arcade.dev/auth/x"
        assert result.success is False

    def test_completed_authorization_does_not_block(self) -> None:
        tools = _StubTools(
            response=_Response(
                output=_Output(value="done"),
                authorization=_Authorization("completed", "https://arcade.dev/auth/x"),
            )
        )
        provider = EngineProvider(client=_StubClient(tools=tools))

        result = provider.execute("Slack.SendMessage@2.3.0", {})

        assert result.success is True
        assert result.value == "done"

    def test_tool_error_is_reported(self) -> None:
        tools = _StubTools(
            response=_Response(output=_Output(error={"message": "bad channel"}))
        )
        provider = EngineProvider(client=_StubClient(tools=tools))

        result = provider.execute("Slack.SendMessage@2.3.0", {})

        assert result.success is False
        assert result.error == "bad channel"

    def test_transport_exception_becomes_an_error_not_a_crash(self) -> None:
        tools = _StubTools(raises=RuntimeError("connection reset"))
        provider = EngineProvider(client=_StubClient(tools=tools))

        result = provider.execute("Slack.SendMessage@2.3.0", {})

        assert result.success is False
        assert "connection reset" in result.error

    def test_auth_url_is_recovered_from_an_exception_body(self) -> None:
        exc = RuntimeError("forbidden")
        exc.body = {"authorization_url": "https://arcade.dev/auth/y"}  # ty: ignore[unresolved-attribute]
        provider = EngineProvider(client=_StubClient(tools=_StubTools(raises=exc)))

        result = provider.execute("Slack.SendMessage@2.3.0", {})

        assert result.auth_required is True
        assert result.auth_url == "https://arcade.dev/auth/y"

    def test_user_id_can_be_overridden_per_call(self) -> None:
        tools = _StubTools(response=_Response(output=_Output(value=1)))
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="default")

        provider.execute("A.B", {}, user_id="override")

        assert tools.calls[0]["user_id"] == "override"


class TestStaticProvider:
    def test_select_ranks_by_keyword_overlap(self) -> None:
        provider = StaticProvider(ALL_TOOLS)
        tools = provider.select(["list the slack channels"])
        assert tools[0].name == "Slack_ListChannels"

    def test_select_dedupes_across_tasks(self) -> None:
        provider = StaticProvider(ALL_TOOLS)
        tools = provider.select(["slack message", "slack channel"])
        names = [t.name for t in tools]
        assert len(names) == len(set(names))

    def test_select_respects_the_limit_per_task(self) -> None:
        provider = StaticProvider(ALL_TOOLS)
        assert len(provider.select(["slack message channel"], limit=1)) == 1

    def test_select_stamps_the_query_id(self) -> None:
        provider = StaticProvider(ALL_TOOLS, query_id="q-static")
        assert provider.select(["slack message"])[0].query_id == "q-static"

    def test_execute_uses_the_registered_handler(self) -> None:
        provider = StaticProvider(
            [SLACK_SEND],
            {"Slack.SendMessage@2.3.0": lambda inputs: {"echo": inputs}},
        )
        result = provider.execute("Slack.SendMessage@2.3.0", {"channel": "#eng"})
        assert result.success is True
        assert result.value == {"echo": {"channel": "#eng"}}

    def test_execute_without_a_handler_is_an_error(self) -> None:
        result = StaticProvider([SLACK_SEND]).execute("Slack.SendMessage@2.3.0", {})
        assert result.success is False
        assert "No handler" in result.error

    def test_handler_exception_becomes_an_error(self) -> None:
        def _boom(_: dict[str, Any]) -> Any:
            msg = "nope"
            raise ValueError(msg)

        provider = StaticProvider([SLACK_SEND], {"Slack.SendMessage@2.3.0": _boom})
        result = provider.execute("Slack.SendMessage@2.3.0", {})
        assert result.success is False
        assert "nope" in result.error

    def test_no_match_returns_empty(self) -> None:
        assert StaticProvider(ALL_TOOLS).select(["xyzzy quuxbar"]) == []


class TestProtocolConformance:
    def test_both_providers_satisfy_the_protocol(self) -> None:
        from deepagents_arcade import ArcadeProvider

        assert isinstance(StaticProvider([]), ArcadeProvider)
        assert isinstance(EngineProvider(client=_StubClient()), ArcadeProvider)

    def test_selected_tool_is_hashable_and_frozen(self) -> None:
        tool = SelectedTool(fqn="A.B", name="A_B", description="d")
        with pytest.raises((AttributeError, TypeError)):
            tool.name = "other"  # ty: ignore[invalid-assignment]
