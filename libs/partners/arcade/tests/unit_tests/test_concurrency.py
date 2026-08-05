"""Parallel tool calls must actually run in parallel, including under `ainvoke`.

`ArcadeProvider` is a synchronous protocol. Calling it straight from the event
loop blocks it, so LangGraph's concurrent tool calls complete one at a time —
and the host most likely to use `ainvoke` is a server, which is exactly where
serialization hurts. Measured before the fix: eight parallel calls of 0.5s each
took 0.55s under `invoke` and 4.09s under `ainvoke`.

These use a real clock. The thresholds are loose enough that a slow machine will
not flake, but tight enough that a return to serial execution fails.
"""

import asyncio
import time
from typing import Any

from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deepagents_arcade import ArcadeMiddleware, StaticProvider, ToolExecution
from deepagents_arcade.middleware import AUTH_INTERRUPT_TYPE
from tests.unit_tests.catalog import ALL_TOOLS
from tests.unit_tests.chat_model import GenericFakeChatModel

DELAY = 0.25
"""Per-call delay. Small enough to keep the suite fast, large enough to measure."""

FANOUT = 6
"""Parallel calls per turn. Serial would cost FANOUT * DELAY."""


class _SlowProvider(StaticProvider):
    """Blocks for `DELAY` on every execute, like a real network call."""

    def __init__(self, tools: Any) -> None:
        super().__init__(tools)
        self.calls = 0

    @property
    def requires_user_id(self) -> bool:
        return False

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        del inputs, user_id, query_id
        self.calls += 1
        time.sleep(DELAY)
        return ToolExecution(success=True, value={"ok": fqn})


def _parallel_script(names: list[str]) -> list[AIMessage]:
    """Select, then call every tool in a single message."""
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "arcade_select_tools",
                    "args": {
                        "tasks": [
                            "slack message",
                            "slack channels",
                            "calendar events",
                            "send email",
                        ]
                    },
                    "id": "s",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                {"name": n, "args": {}, "id": f"c{i}", "type": "tool_call"}
                for i, n in enumerate(names)
            ],
        ),
        AIMessage(content="done"),
    ]


def _agent(provider: Any, names: list[str], **kwargs: Any) -> Any:
    model = GenericFakeChatModel(messages=iter(_parallel_script(names)))
    model.call_history = []
    return create_deep_agent(
        model=model,
        middleware=[ArcadeMiddleware(provider=provider, **kwargs)],
        checkpointer=InMemorySaver(),
    )


def _names(count: int) -> list[str]:
    pool = [t.name for t in ALL_TOOLS] * 4
    return pool[:count]


class TestParallelExecution:
    def test_sync_invoke_runs_calls_concurrently(self) -> None:
        provider = _SlowProvider(ALL_TOOLS)
        agent = _agent(provider, _names(FANOUT))

        started = time.monotonic()
        agent.invoke(
            {"messages": [HumanMessage(content="go")]},
            {"configurable": {"thread_id": "sync"}},
        )
        elapsed = time.monotonic() - started

        assert provider.calls == FANOUT
        assert elapsed < DELAY * FANOUT / 2, (
            f"{elapsed:.2f}s for {FANOUT} calls of {DELAY}s — looks serial"
        )

    def test_async_invoke_runs_calls_concurrently(self) -> None:
        """The regression: a sync provider awaited on the loop serializes."""
        provider = _SlowProvider(ALL_TOOLS)
        agent = _agent(provider, _names(FANOUT))

        async def run() -> float:
            started = time.monotonic()
            await agent.ainvoke(
                {"messages": [HumanMessage(content="go")]},
                {"configurable": {"thread_id": "async"}},
            )
            return time.monotonic() - started

        elapsed = asyncio.run(run())

        assert provider.calls == FANOUT
        assert elapsed < DELAY * FANOUT / 2, (
            f"{elapsed:.2f}s for {FANOUT} calls of {DELAY}s — the async path is "
            f"blocking the event loop again"
        )


class _AuthOnceProvider(StaticProvider):
    """Demands authorization on the first execute, then succeeds."""

    def __init__(self, tools: Any) -> None:
        super().__init__(tools)
        self.calls = 0

    @property
    def requires_user_id(self) -> bool:
        return False

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        del fqn, inputs, user_id, query_id
        self.calls += 1
        if self.calls == 1:
            return ToolExecution(
                success=False, auth_required=True, auth_url="https://arcade.dev/a"
            )
        return ToolExecution(success=True, value={"ok": True})


class TestInterruptSurvivesTheThread:
    """Offloading to a thread must not break LangGraph's interrupt."""

    def test_interrupt_raised_from_a_worker_thread_still_pauses_and_resumes(
        self,
    ) -> None:
        provider = _AuthOnceProvider(ALL_TOOLS)
        agent = _agent(provider, ["Slack_SendMessage"], auth_mode="interrupt")
        config = {"configurable": {"thread_id": "auth"}}

        async def run() -> Any:
            first = await agent.ainvoke(
                {"messages": [HumanMessage(content="go")]}, config
            )
            pending = first.get("__interrupt__") or []
            assert pending, "interrupt did not escape the worker thread"
            assert pending[0].value["type"] == AUTH_INTERRUPT_TYPE
            assert pending[0].id, "an interrupt without an id cannot be resumed"
            return await agent.ainvoke(
                Command(resume={pending[0].id: "authorized"}), config
            )

        result = asyncio.run(run())

        executed = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "Slack_SendMessage"
        )
        assert executed.status == "success"
        assert provider.calls == 2
