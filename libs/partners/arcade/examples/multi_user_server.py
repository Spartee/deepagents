"""One agent, many users, concurrently — the server shape.

The personal assistant is a CLI: one person, one process, identity passed once at
construction. A server is the opposite and gets both of the things that shape
wrong if you copy the CLI:

* **Identity belongs to the request, not the process.** One agent instance serves
  everybody, so `ArcadeMiddleware(user_id=...)` is far too early. Pass
  `ArcadeContext` per `invoke` instead and Arcade executes — and scopes
  discovery — as that person.
* **Use `ainvoke`, and make sure tool calls still run in parallel.**
  `ArcadeProvider` is a synchronous protocol; called straight from the event loop
  it blocks, and LangGraph's concurrent tool calls then finish one at a time.
  The middleware offloads to a worker thread so they do not.

This runs both facts as assertions rather than describing them, so a regression
in either shows up as a failure here and not as a puzzling latency graph.

    uv run python examples/multi_user_server.py

No web framework, no ports, no credentials: `StaticProvider` stands in for the
Engine so the concurrency and identity behaviour is the only thing on display. A
real handler swaps in `EngineProvider()` and reads the identity from its own
session — see `handle_request` for the seam.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from deepagents_arcade import (
    ArcadeContext,
    ArcadeMiddleware,
    SelectedTool,
    StaticProvider,
    ToolExecution,
)

if TYPE_CHECKING:
    from langchain_core.callbacks import CallbackManagerForLLMRun

LATENCY = 0.4
"""Simulated per-call network latency, so serial versus parallel is visible."""

CATALOG = [
    SelectedTool(
        fqn="GoogleCalendar.ListEvents@1.4.0",
        name="GoogleCalendar_ListEvents",
        description="List calendar events in a time range.",
        input_schema={
            "type": "object",
            "properties": {"day": {"type": "string"}},
            "required": ["day"],
        },
        toolkit="GoogleCalendar",
    ),
    SelectedTool(
        fqn="Gmail.ListEmails@3.0.1",
        name="Gmail_ListEmails",
        description="List recent email messages.",
        input_schema={
            "type": "object",
            "properties": {"since": {"type": "string"}},
            "required": ["since"],
        },
        toolkit="Gmail",
    ),
    SelectedTool(
        fqn="Slack.GetMessages@2.3.0",
        name="Slack_GetMessages",
        description="Read recent messages in a Slack channel.",
        input_schema={
            "type": "object",
            "properties": {"channel": {"type": "string"}},
            "required": ["channel"],
        },
        toolkit="Slack",
    ),
]

READS = [t.name for t in CATALOG]


class TenantProvider(StaticProvider):
    """Stands in for the Engine, recording which identity each call ran as.

    A real deployment uses `EngineProvider()` here and does not subclass
    anything — this exists only so the example can assert that Alice's request
    never executed as Bob.
    """

    def __init__(self, tools: Sequence[SelectedTool]) -> None:
        super().__init__(tools)
        self.executed_as: list[tuple[str, str | None]] = []
        self.selected_as: list[str | None] = []

    @property
    def requires_user_id(self) -> bool:
        return True

    @property
    def user_id(self) -> str | None:
        """No process-wide default: every request must carry its own identity."""
        return None

    def select(
        self,
        tasks: Sequence[str],
        limit: int = 5,
        *,
        user_id: str | None = None,
    ) -> list[SelectedTool]:
        self.selected_as.append(user_id)
        return super().select(tasks, limit)

    def execute(
        self,
        fqn: str,
        inputs: dict[str, Any],
        *,
        user_id: str | None = None,
        query_id: str = "",
    ) -> ToolExecution:
        del query_id
        # A blocking call, like the real REST client. If the middleware ran this
        # on the event loop, the requests below would serialize.
        time.sleep(LATENCY)
        self.executed_as.append((fqn, user_id))
        return ToolExecution(success=True, value={"ran_as": user_id, "with": inputs})


class ScriptedModel(BaseChatModel):
    """Replays a fixed plan: select once, then read everything in one turn."""

    script: Iterator[AIMessage]

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedModel:
        del tools, kwargs
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=next(self.script))])

    @property
    def _llm_type(self) -> str:
        return "scripted"


def _plan() -> list[AIMessage]:
    """Select the three tools, then call all three in a single message.

    The single message is the point. LangGraph runs the tool calls in one
    AIMessage concurrently; calls spread across separate turns cannot overlap
    however fast the transport is.
    """
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "arcade_select_tools",
                    "args": {
                        "tasks": [
                            "list my calendar events",
                            "list my recent email",
                            "read a slack channel",
                        ]
                    },
                    "id": "sel",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": name,
                    "args": {"day": "today", "since": "1d", "channel": "#eng"},
                    "id": f"r{i}",
                    "type": "tool_call",
                }
                for i, name in enumerate(READS)
            ],
        ),
        AIMessage(content="Here is your morning brief."),
    ]


@dataclass
class Server:
    """One agent instance, reused across requests, with no baked-in identity."""

    provider: TenantProvider
    agent: Any = field(default=None)

    def __post_init__(self) -> None:
        if self.agent is None:
            self.agent = self._build()

    def _build(self) -> Any:
        return create_deep_agent(
            model=ScriptedModel(script=iter(_plan())),
            middleware=[
                # No user_id. Deliberately: this instance serves everybody, so
                # binding an identity here would be a cross-tenant bug waiting
                # to happen. See deepagents_arcade/identity.py.
                ArcadeMiddleware(provider=self.provider)
            ],
            context_schema=ArcadeContext,
        )

    async def handle_request(self, user_email: str) -> dict[str, Any]:
        """Serve one request as `user_email`.

        In a real handler `user_email` comes from the session or a verified
        token, and this is the only line that changes.
        """
        # A scripted model is a one-shot iterator, so each request gets a fresh
        # graph. A real deployment builds the agent once and only passes context.
        agent = self._build()
        return await agent.ainvoke(
            {"messages": [HumanMessage(content="morning brief please")]},
            context=ArcadeContext(arcade_user_id=user_email),
        )


async def main() -> int:
    users = ["alice@example.com", "bob@example.com", "carol@example.com"]
    provider = TenantProvider(CATALOG)
    server = Server(provider=provider)

    started = time.monotonic()
    results = await asyncio.gather(*(server.handle_request(u) for u in users))
    elapsed = time.monotonic() - started

    calls = len(users) * len(READS)
    serial = calls * LATENCY

    print()
    print(f"{len(users)} concurrent requests, {len(READS)} tool calls each")
    print(f"  {calls} calls of {LATENCY}s")
    print(f"  serial would be {serial:.1f}s")
    print(f"  actual           {elapsed:.1f}s")
    print()

    # Assertion one: nobody's request executed as anybody else.
    by_user: dict[str | None, set[str]] = {}
    for fqn, who in provider.executed_as:
        by_user.setdefault(who, set()).add(fqn)
    for user in users:
        assert by_user.get(user) == {t.fqn for t in CATALOG}, (
            f"{user} did not run every tool as themselves: {by_user.get(user)}"
        )
    assert set(by_user) == set(users), f"unexpected identities: {set(by_user)}"
    print(f"  identity   every call ran as its own requester ({len(by_user)} distinct)")

    # Discovery is scoped per user too, not only execution.
    assert set(provider.selected_as) == set(users)
    print("  discovery  scoped per requester, not to a process default")

    # Assertion two: the sync provider did not serialize the event loop.
    assert elapsed < serial / 2, (
        f"{elapsed:.1f}s against a {serial:.1f}s serial baseline — the async path "
        f"is blocking the event loop"
    )
    print(f"  concurrency {serial / elapsed:.1f}x faster than serial")

    for user, result in zip(users, results, strict=True):
        ran = [
            m.content
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name in READS
        ]
        assert all(user in str(r) for r in ran), f"{user} saw another user's result"
    print("  isolation   no result leaked between requests")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
