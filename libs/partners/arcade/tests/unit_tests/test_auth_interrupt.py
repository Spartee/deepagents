"""Authorization as a host-owned pause rather than a message to the model.

`auth_mode="interrupt"` raises a LangGraph `interrupt` when Arcade asks for a
grant, so a CLI or UI renders sign-in and resumes. It needs a checkpointer,
which is why `"message"` remains the default.
"""

from typing import Any

from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deepagents_arcade import ArcadeMiddleware, StaticProvider, ToolExecution
from deepagents_arcade.middleware import AUTH_INTERRUPT_TYPE
from tests.unit_tests.catalog import ALL_TOOLS
from tests.unit_tests.chat_model import GenericFakeChatModel

AUTH_URL = "https://arcade.dev/auth/abc123"


class _AuthThenSucceed(StaticProvider):
    """Demands authorization on the first execute, succeeds afterwards.

    Models the real flow: the grant lands out of band while the graph is paused,
    so the retry after resume is the call that works.
    """

    def __init__(self, tools: Any, *, fail_times: int = 1) -> None:
        super().__init__(tools)
        self.attempts = 0
        self._fail_times = fail_times

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        del fqn, user_id, query_id
        self.attempts += 1
        if self.attempts <= self._fail_times:
            return ToolExecution(success=False, auth_required=True, auth_url=AUTH_URL)
        return ToolExecution(success=True, value={"ok": True, "sent": inputs})


def _script() -> list[AIMessage]:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "arcade_select_tools",
                    "args": {"tasks": ["list calendar events"]},
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        ),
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
        AIMessage(content="Here are your events."),
    ]


def _agent(provider: Any, **kwargs: Any) -> Any:
    model = GenericFakeChatModel(messages=iter(_script()))
    model.call_history = []
    return create_deep_agent(
        model=model,
        middleware=[ArcadeMiddleware(provider=provider, **kwargs)],
        checkpointer=InMemorySaver(),
    )


class TestInterruptMode:
    def test_pauses_the_graph_with_a_payload_the_host_can_render(self) -> None:
        provider = _AuthThenSucceed(ALL_TOOLS)
        agent = _agent(provider, auth_mode="interrupt")
        config = {"configurable": {"thread_id": "t1"}}

        result = agent.invoke({"messages": [HumanMessage(content="calendar")]}, config)

        interrupts = result.get("__interrupt__") or []
        assert interrupts, "expected the graph to pause for authorization"
        payload = interrupts[0].value
        assert payload["type"] == AUTH_INTERRUPT_TYPE
        assert payload["auth_url"] == AUTH_URL
        assert payload["tool"] == "GoogleCalendar_ListEvents"
        assert payload["toolkit"] == "GoogleCalendar"
        assert AUTH_URL in payload["message"]

    def test_resuming_retries_and_succeeds(self) -> None:
        provider = _AuthThenSucceed(ALL_TOOLS)
        agent = _agent(provider, auth_mode="interrupt")
        config = {"configurable": {"thread_id": "t2"}}

        agent.invoke({"messages": [HumanMessage(content="calendar")]}, config)
        result = agent.invoke(Command(resume="signed in"), config)

        executed = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "GoogleCalendar_ListEvents"
        )
        assert executed.status == "success"
        assert provider.attempts == 2

    def test_still_unauthorized_after_resume_falls_back_to_a_message(self) -> None:
        """It must not interrupt again — that would loop forever."""
        provider = _AuthThenSucceed(ALL_TOOLS, fail_times=99)
        agent = _agent(provider, auth_mode="interrupt")
        config = {"configurable": {"thread_id": "t3"}}

        agent.invoke({"messages": [HumanMessage(content="calendar")]}, config)
        result = agent.invoke(Command(resume="signed in"), config)

        executed = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "GoogleCalendar_ListEvents"
        )
        assert executed.status == "error"
        assert AUTH_URL in executed.content
        assert provider.attempts == 2
        assert not result.get("__interrupt__")


class TestMessageModeIsStillDefault:
    def test_default_does_not_interrupt(self) -> None:
        provider = _AuthThenSucceed(ALL_TOOLS, fail_times=99)
        agent = _agent(provider)
        config = {"configurable": {"thread_id": "t4"}}

        result = agent.invoke({"messages": [HumanMessage(content="calendar")]}, config)

        assert not result.get("__interrupt__")
        executed = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "GoogleCalendar_ListEvents"
        )
        assert executed.status == "error"
        assert AUTH_URL in executed.content
        # One attempt only — message mode never retries.
        assert provider.attempts == 1


class _AuthPerTool(StaticProvider):
    """Requires a grant once per tool, then succeeds for that tool.

    Distinct from `_AuthThenSucceed`, which counts globally — with a shared
    counter the second of two parallel calls succeeds on its first try and only
    one interrupt is ever raised, which is not what a real account boundary does.
    """

    def __init__(self, tools: Any) -> None:
        super().__init__(tools)
        self.granted: set[str] = set()
        self.attempts: list[str] = []

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        del user_id, query_id
        self.attempts.append(fqn)
        if fqn not in self.granted:
            self.granted.add(fqn)
            return ToolExecution(success=False, auth_required=True, auth_url=AUTH_URL)
        return ToolExecution(success=True, value={"ok": True, "sent": inputs})


class TestParallelToolCalls:
    """Two tools needing auth in one turn produce two pending interrupts.

    Regression from a real session: the model asked both Google and Outlook for
    tomorrow's events in a single AIMessage. Both needed a grant, so LangGraph
    held two interrupts, and a bare `Command(resume=value)` raised
    "When there are multiple pending interrupts, you must specify the interrupt
    id when resuming." A host has to handle the plural case.
    """

    def _parallel_script(self) -> list[AIMessage]:
        return [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "arcade_select_tools",
                        # Both tools must be promoted, or the second call falls
                        # through as an unknown tool and never interrupts.
                        "args": {
                            "tasks": [
                                "list calendar events",
                                "send a slack message",
                            ]
                        },
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            # One message, two calls — this is what the model actually did.
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "GoogleCalendar_ListEvents",
                        "args": {"min_end_datetime": "2026-08-04T00:00:00Z"},
                        "id": "c2",
                        "type": "tool_call",
                    },
                    {
                        "name": "Slack_SendMessage",
                        "args": {"channel": "#eng", "text": "hi"},
                        "id": "c3",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="done"),
        ]

    def _agent_with(self, provider: Any) -> Any:
        model = GenericFakeChatModel(messages=iter(self._parallel_script()))
        model.call_history = []
        return create_deep_agent(
            model=model,
            middleware=[ArcadeMiddleware(provider=provider, auth_mode="interrupt")],
            checkpointer=InMemorySaver(),
        )

    def test_both_calls_raise_their_own_interrupt(self) -> None:
        agent = self._agent_with(_AuthPerTool(ALL_TOOLS))
        config = {"configurable": {"thread_id": "p1"}}

        result = agent.invoke({"messages": [HumanMessage(content="go")]}, config)

        interrupts = result.get("__interrupt__") or []
        assert len(interrupts) == 2, "expected one pause per unauthorized tool"
        assert all(i.id for i in interrupts), "each interrupt needs an id to resume"
        tools = {i.value["tool"] for i in interrupts}
        assert tools == {"GoogleCalendar_ListEvents", "Slack_SendMessage"}

    def test_resuming_with_a_map_of_ids_completes_both(self) -> None:
        provider = _AuthPerTool(ALL_TOOLS)
        agent = self._agent_with(provider)
        config = {"configurable": {"thread_id": "p2"}}

        first = agent.invoke({"messages": [HumanMessage(content="go")]}, config)
        resume_map = {i.id: "authorized" for i in first["__interrupt__"]}
        result = agent.invoke(Command(resume=resume_map), config)

        assert not result.get("__interrupt__")
        statuses = {
            m.name: m.status
            for m in result["messages"]
            if isinstance(m, ToolMessage)
            and m.name in {"GoogleCalendar_ListEvents", "Slack_SendMessage"}
        }
        assert statuses == {
            "GoogleCalendar_ListEvents": "success",
            "Slack_SendMessage": "success",
        }
