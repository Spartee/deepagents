"""Where the Arcade identity comes from, and that it can vary per request.

The load-bearing case is `TestOneAgentManyUsers`: a single agent instance must be
able to act as different people on different invocations. Identity fixed at
construction is fine for a CLI and wrong for a server, and the original design
only supported construction time.
"""

from dataclasses import dataclass
from typing import Any

import pytest
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_arcade import ArcadeContext, ArcadeMiddleware, StaticProvider
from deepagents_arcade.identity import (
    NO_IDENTITY_ERROR,
    USER_ID_CONFIG_KEY,
    describe_sources,
    resolve_user_id,
)
from deepagents_arcade.provider import ToolExecution
from tests.unit_tests.catalog import ALL_TOOLS
from tests.unit_tests.chat_model import GenericFakeChatModel


def _never_called(name: str, arguments: dict[str, Any]) -> Any:
    """A ToolCaller that must not be invoked by these tests."""
    msg = f"unexpected call to {name} with {arguments}"
    raise AssertionError(msg)


class _Runtime:
    """Stand-in for the ToolRuntime the middleware sees."""

    def __init__(self, context: Any = None, config: Any = None) -> None:
        self.context = context
        self.config = config


class TestResolutionOrder:
    def test_context_wins_over_everything(self) -> None:
        runtime = _Runtime(
            context=ArcadeContext(arcade_user_id="from-context"),
            config={"configurable": {USER_ID_CONFIG_KEY: "from-config"}},
        )

        assert resolve_user_id(runtime=runtime, fallback="from-ctor") == "from-context"

    def test_config_wins_over_the_constructor(self) -> None:
        runtime = _Runtime(config={"configurable": {USER_ID_CONFIG_KEY: "from-config"}})

        assert resolve_user_id(runtime=runtime, fallback="from-ctor") == "from-config"

    def test_constructor_is_the_fallback(self) -> None:
        assert resolve_user_id(runtime=_Runtime(), fallback="from-ctor") == "from-ctor"

    def test_nothing_resolves_to_none(self) -> None:
        assert resolve_user_id(runtime=_Runtime()) is None
        assert resolve_user_id() is None

    def test_any_object_with_the_attribute_works(self) -> None:
        """Hosts with their own context schema should not have to adopt ours."""

        @dataclass
        class MyContext:
            arcade_user_id: str
            tenant: str

        runtime = _Runtime(context=MyContext(arcade_user_id="mine", tenant="acme"))

        assert resolve_user_id(runtime=runtime) == "mine"

    def test_a_mapping_context_works(self) -> None:
        runtime = _Runtime(context={"arcade_user_id": "from-dict"})

        assert resolve_user_id(runtime=runtime) == "from-dict"

    def test_blank_values_do_not_count_as_set(self) -> None:
        runtime = _Runtime(
            context=ArcadeContext(arcade_user_id=""),
            config={"configurable": {USER_ID_CONFIG_KEY: ""}},
        )

        assert resolve_user_id(runtime=runtime, fallback="from-ctor") == "from-ctor"

    def test_malformed_config_is_ignored_rather_than_raising(self) -> None:
        for config in ({"configurable": "nope"}, {"other": {}}, "nope", None):
            assert resolve_user_id(runtime=_Runtime(config=config)) is None


class TestDescribeSources:
    def test_reports_every_source(self) -> None:
        runtime = _Runtime(
            context=ArcadeContext(arcade_user_id="ctx"),
            config={"configurable": {USER_ID_CONFIG_KEY: "cfg"}},
        )

        sources = describe_sources(
            runtime=runtime, middleware_user_id="mw", provider_user_id="env"
        )

        assert sources == {
            "context": "ctx",
            "config": "cfg",
            "middleware": "mw",
            "provider_or_env": "env",
        }

    def test_works_without_a_runtime(self) -> None:
        sources = describe_sources(middleware_user_id="mw")

        assert sources["context"] is None
        assert sources["middleware"] == "mw"


class _RecordingProvider(StaticProvider):
    """Records the identity each call was made with."""

    def __init__(self, tools: Any, *, requires_identity: bool = True) -> None:
        super().__init__(tools, {t.fqn: (lambda _: {"ok": True}) for t in tools})
        self.execute_ids: list[str | None] = []
        self.select_ids: list[str | None] = []
        self._requires = requires_identity

    @property
    def requires_user_id(self) -> bool:
        return self._requires

    def select(
        self,
        tasks: Any,
        limit: int = 5,
        *,
        user_id: str | None = None,
    ) -> Any:
        self.select_ids.append(user_id)
        return super().select(tasks, limit)

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        self.execute_ids.append(user_id)
        return ToolExecution(success=True, value={"ran_as": user_id})


def _script() -> list[AIMessage]:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "arcade_select_tools",
                    "args": {"tasks": ["send a slack message"]},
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


def _agent(provider: Any, **kwargs: Any) -> Any:
    model = GenericFakeChatModel(messages=iter(_script()))
    model.call_history = []
    return create_deep_agent(
        model=model,
        middleware=[ArcadeMiddleware(provider=provider, **kwargs)],
        context_schema=ArcadeContext,
    )


class TestOneAgentManyUsers:
    """The reason this module exists."""

    def test_context_identity_reaches_the_provider(self) -> None:
        provider = _RecordingProvider(ALL_TOOLS)
        agent = _agent(provider)

        agent.invoke(
            {"messages": [HumanMessage(content="slack")]},
            context=ArcadeContext(arcade_user_id="alice@example.com"),
        )

        assert provider.execute_ids == ["alice@example.com"]
        # Discovery is scoped per user too, not just execution.
        assert provider.select_ids == ["alice@example.com"]

    def test_two_invocations_can_be_two_different_people(self) -> None:
        provider = _RecordingProvider(ALL_TOOLS)

        for who in ("alice@example.com", "bob@example.com"):
            _agent(provider).invoke(
                {"messages": [HumanMessage(content="slack")]},
                context=ArcadeContext(arcade_user_id=who),
            )

        assert provider.execute_ids == ["alice@example.com", "bob@example.com"]

    def test_config_identity_reaches_the_provider(self) -> None:
        provider = _RecordingProvider(ALL_TOOLS)
        agent = _agent(provider)

        agent.invoke(
            {"messages": [HumanMessage(content="slack")]},
            {"configurable": {USER_ID_CONFIG_KEY: "carol@example.com"}},
        )

        assert provider.execute_ids == ["carol@example.com"]

    def test_context_overrides_the_middleware_default(self) -> None:
        provider = _RecordingProvider(ALL_TOOLS)
        agent = _agent(provider, user_id="service@example.com")

        agent.invoke(
            {"messages": [HumanMessage(content="slack")]},
            context=ArcadeContext(arcade_user_id="dave@example.com"),
        )

        assert provider.execute_ids == ["dave@example.com"]

    def test_middleware_default_applies_when_the_request_carries_none(self) -> None:
        provider = _RecordingProvider(ALL_TOOLS)
        agent = _agent(provider, user_id="service@example.com")

        agent.invoke({"messages": [HumanMessage(content="slack")]})

        assert provider.execute_ids == ["service@example.com"]


class TestMissingIdentityIsRefusedEarly:
    def test_no_identity_returns_guidance_without_calling_the_provider(self) -> None:
        provider = _RecordingProvider(ALL_TOOLS)
        agent = _agent(provider)

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        executed = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "Slack_SendMessage"
        )
        assert executed.status == "error"
        assert executed.content == NO_IDENTITY_ERROR
        assert provider.execute_ids == [], "called a provider that needs an identity"

    def test_a_provider_that_needs_no_identity_is_not_blocked(self) -> None:
        """The hub scopes by session, so requiring an identity would be wrong."""
        provider = _RecordingProvider(ALL_TOOLS, requires_identity=False)
        agent = _agent(provider)

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        executed = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "Slack_SendMessage"
        )
        assert executed.status == "success"
        assert provider.execute_ids == [None]


@pytest.mark.parametrize(
    "provider_factory",
    [
        lambda: StaticProvider([]),
        lambda: __import__(
            "deepagents_arcade.hub", fromlist=["HubProvider"]
        ).HubProvider(caller=_never_called),
    ],
)
def test_session_scoped_providers_do_not_require_an_identity(
    provider_factory: Any,
) -> None:
    assert provider_factory().requires_user_id is False


def test_engine_provider_requires_an_identity() -> None:
    from deepagents_arcade import EngineProvider

    class _Client:
        tools = None

        def post(self, *_: Any, **__: Any) -> Any:
            return None

    assert EngineProvider(client=_Client()).requires_user_id is True
