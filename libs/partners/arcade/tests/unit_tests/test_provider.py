"""Tests for the transport layer.

`EngineProvider` is exercised against a stub `arcadepy` client so the wire
contract (paths, request bodies, response normalization) is pinned without
touching the network.
"""

from typing import Any

import pytest

from deepagents_arcade import EngineProvider, SelectedTool, StaticProvider
from deepagents_arcade.provider import MIN_SELECT_TOP_K
from tests.unit_tests.catalog import ALL_TOOLS, SLACK_SEND
from tests.unit_tests.test_schema import SELECT_PAYLOAD


class _StubTools:
    def __init__(
        self,
        response: Any = None,
        raises: Exception | None = None,
        authorization: Any = None,
        authorize_raises: Exception | None = None,
    ) -> None:
        self.response = response
        self.raises = raises
        self.calls: list[dict[str, Any]] = []
        self.authorization = authorization
        self.authorize_raises = authorize_raises
        self.authorize_calls: list[dict[str, Any]] = []

    def execute(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.raises is not None:
            raise self.raises
        return self.response

    def authorize(self, **kwargs: Any) -> Any:
        self.authorize_calls.append(kwargs)
        if self.authorize_raises is not None:
            raise self.authorize_raises
        return self.authorization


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
            # Not 3: a small top_k degrades the Engine's ranking rather than
            # shortening it, so select over-fetches and trims. See
            # TestSelectOverFetches.
            "top_k": MIN_SELECT_TOP_K,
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
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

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
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("Slack.SendMessage@2.3.0", {})

        assert result.success is True
        assert result.value == "done"

    def test_tool_error_is_reported(self) -> None:
        tools = _StubTools(
            response=_Response(output=_Output(error={"message": "bad channel"}))
        )
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("Slack.SendMessage@2.3.0", {})

        assert result.success is False
        assert result.error == "bad channel"

    def test_transport_exception_becomes_an_error_not_a_crash(self) -> None:
        tools = _StubTools(raises=RuntimeError("connection reset"))
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("Slack.SendMessage@2.3.0", {})

        assert result.success is False
        assert "connection reset" in result.error

    def test_auth_url_is_recovered_from_an_exception_body(self) -> None:
        exc = RuntimeError("forbidden")
        exc.body = {"authorization_url": "https://arcade.dev/auth/y"}  # ty: ignore[unresolved-attribute]
        provider = EngineProvider(
            client=_StubClient(tools=_StubTools(raises=exc)), user_id="sam"
        )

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


class TestMissingUserIdentity:
    """Execute without an identity must explain itself, not 400.

    Regression from a real session: with no ARCADE_USER_ID the Engine returned
    `{"name": "user_required", "message": "a user ID must be provided"}`, which
    reads like a question the user could answer. The model asked for an email
    address, passed it as a tool argument, failed again, called WhoAmI, failed
    again, and re-selected — four wasted turns chasing a setup problem.
    """

    def test_execute_without_identity_does_not_call_the_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ARCADE_USER_ID", raising=False)
        tools = _StubTools(response=_Response(output=_Output(value="unreachable")))
        provider = EngineProvider(client=_StubClient(tools=tools))

        result = provider.execute("GoogleCalendar.ListEvents", {})

        assert result.success is False
        assert tools.calls == [], "sent a request that cannot succeed"
        assert "ARCADE_USER_ID" in result.error

    def test_the_error_tells_the_model_not_to_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ARCADE_USER_ID", raising=False)
        provider = EngineProvider(client=_StubClient())

        error = provider.execute("A.B", {}).error

        # Without this the model tries to repair a setup problem in conversation.
        assert "do not retry" in error.lower()
        assert "not something the user can answer" in error.lower()

    def test_identity_from_the_environment_is_used(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ARCADE_USER_ID", "sam@example.com")
        tools = _StubTools(response=_Response(output=_Output(value=1)))
        provider = EngineProvider(client=_StubClient(tools=tools))

        provider.execute("A.B", {})

        assert tools.calls[0]["user_id"] == "sam@example.com"

    def test_engine_user_required_error_is_translated(self) -> None:
        """Even with an identity set, a user_required reply gets the guidance."""
        tools = _StubTools(
            response=_Response(
                output=_Output(
                    error={
                        "name": "user_required",
                        "message": "a user ID must be provided",
                    }
                )
            )
        )
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("A.B", {})

        assert result.success is False
        assert "ARCADE_USER_ID" in result.error

    def test_a_transport_user_required_is_also_translated(self) -> None:
        exc = RuntimeError("Error code: 400 - {'name': 'user_required'}")
        provider = EngineProvider(
            client=_StubClient(tools=_StubTools(raises=exc)), user_id="sam"
        )

        assert "ARCADE_USER_ID" in provider.execute("A.B", {}).error

    def test_unrelated_errors_pass_through_unchanged(self) -> None:
        tools = _StubTools(
            response=_Response(output=_Output(error={"message": "bad channel"}))
        )
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        assert provider.execute("A.B", {}).error == "bad channel"

    def test_discovery_still_works_without_an_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only execute needs a user; selection is identity-optional."""
        monkeypatch.delenv("ARCADE_USER_ID", raising=False)
        client = _StubClient(post_response=SELECT_PAYLOAD)

        tools = EngineProvider(client=client).select(["post a status update"])

        assert [t.name for t in tools] == ["Slack_SendMessage"]
        assert "user_id" not in client.posts[0][1]


class TestAuthorizationWithoutAUrl:
    """A 403 from execute carries no sign-in URL; the provider has to fetch one.

    Regression from a real session. The Engine reports a missing grant as
    `403 {'name': 'tool_authorization_required'}` with nothing actionable
    attached, so the interrupt never fired and the model reported a dead end:
    "I didn't get a sign-in link back." `tools.authorize` is the call that
    produces the URL.
    """

    FORBIDDEN = RuntimeError(
        "PermissionDeniedError: Error code: 403 - "
        "{'name': 'tool_authorization_required', 'message': 'authorization required'}"
    )

    def test_a_403_triggers_an_authorize_call(self) -> None:
        tools = _StubTools(
            raises=self.FORBIDDEN,
            authorization=_Authorization(
                "pending", "https://accounts.google.com/o/oauth2/auth?x=1"
            ),
        )
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("GoogleCalendar.ListEvents", {})

        assert result.auth_required is True
        assert result.auth_url.startswith("https://accounts.google.com/")
        assert tools.authorize_calls[0] == {
            "tool_name": "GoogleCalendar.ListEvents",
            "user_id": "sam",
        }

    def test_a_403_in_the_response_body_also_authorizes(self) -> None:
        tools = _StubTools(
            response=_Response(
                output=_Output(error={"message": "tool_authorization_required"})
            ),
            authorization=_Authorization("pending", "https://arcade.dev/auth/x"),
        )
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("A.B", {})

        assert result.auth_required is True
        assert result.auth_url == "https://arcade.dev/auth/x"

    def test_already_completed_authorization_is_not_a_prompt(self) -> None:
        """A completed grant means the 403 was about something else."""
        tools = _StubTools(
            raises=self.FORBIDDEN,
            authorization=_Authorization("completed", "https://arcade.dev/auth/x"),
        )
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("A.B", {})

        assert result.auth_required is False
        assert "403" in result.error

    def test_a_failing_authorize_falls_back_to_the_plain_error(self) -> None:
        tools = _StubTools(
            raises=self.FORBIDDEN, authorize_raises=RuntimeError("authorize is down")
        )
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("A.B", {})

        assert result.auth_required is False
        assert "403" in result.error

    def test_an_inline_auth_url_skips_the_extra_call(self) -> None:
        """When execute already carries a URL, don't spend a round trip."""
        exc = RuntimeError("forbidden")
        exc.body = {"authorization_url": "https://arcade.dev/auth/inline"}  # ty: ignore[unresolved-attribute]
        tools = _StubTools(raises=exc)
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("A.B", {})

        assert result.auth_url == "https://arcade.dev/auth/inline"
        assert tools.authorize_calls == []

    def test_unrelated_failures_do_not_trigger_authorize(self) -> None:
        tools = _StubTools(raises=RuntimeError("connection reset"))
        provider = EngineProvider(client=_StubClient(tools=tools), user_id="sam")

        result = provider.execute("A.B", {})

        assert result.auth_required is False
        assert tools.authorize_calls == []


class TestSelectOverFetches:
    """`top_k` changes the Engine's ranking, so a small limit must not be sent.

    Measured against a live staging Engine: "search the web for reputable house
    cleaning services in San Francisco near Rincon Hill that can be scheduled by
    tomorrow" puts GoogleSearch_Search at rank 1 with top_k=10 and omits it
    entirely with top_k=4, returning CRM search tools instead. It is not a
    prefix — the whole ordering differs. The same held for unrelated tasks: at
    top_k=3 a Slack request returned SlackApi_SendSlackMessage where top_k=10
    preferred Slack_SendMessage.

    The consequence in a real session was the assistant telling the user it had
    no web search tool while GoogleSearch_Search sat in the catalog.
    """

    def _payload(self, count: int) -> dict[str, Any]:
        return {
            "query_id": "q",
            "results": [
                {
                    "task": "t",
                    "suggestions": [
                        {"tool_name": f"Kit.Tool{i}", "description": "d"}
                        for i in range(count)
                    ],
                }
            ],
        }

    def test_requests_the_floor_even_when_asked_for_fewer(self) -> None:
        client = _StubClient(post_response=self._payload(10))
        provider = EngineProvider(client=client)

        provider.select(["anything"], limit=3)

        _, body = client.posts[0]
        assert body["top_k"] == MIN_SELECT_TOP_K

    def test_a_larger_request_is_passed_through(self) -> None:
        client = _StubClient(post_response=self._payload(40))
        provider = EngineProvider(client=client)

        provider.select(["anything"], limit=25)

        assert client.posts[0][1]["top_k"] == 25

    def test_the_caller_still_gets_only_what_it_asked_for(self) -> None:
        client = _StubClient(post_response=self._payload(10))

        tools = EngineProvider(client=client).select(["anything"], limit=3)

        assert len(tools) == 3

    def test_trimming_keeps_the_best_ranked_not_the_tail(self) -> None:
        """The point of over-fetching: the top of a good ranking survives."""
        client = _StubClient(post_response=self._payload(10))

        tools = EngineProvider(client=client).select(["anything"], limit=2)

        assert [t.name for t in tools] == ["Kit_Tool0", "Kit_Tool1"]

    def test_the_cap_scales_with_the_number_of_tasks(self) -> None:
        client = _StubClient(post_response=self._payload(30))

        tools = EngineProvider(client=client).select(["a", "b", "c"], limit=4)

        assert len(tools) == 12

    def test_search_is_left_alone(self) -> None:
        """Only select showed the ranking sensitivity; search is a plain cutoff."""
        client = _StubClient(post_response={"results": []})

        EngineProvider(client=client).search("q", limit=3)

        assert client.posts[0][1]["top_k"] == 3
