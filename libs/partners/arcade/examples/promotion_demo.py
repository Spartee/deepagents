"""Show promotion happening, with no credentials and no network.

Runs a real `create_deep_agent` graph. The model is scripted so the output is
deterministic, and the tool catalog is a `StaticProvider`, so the only thing on
display is the middleware: what the model can see and call on each turn.

    uv run python examples/promotion_demo.py
"""

from collections.abc import Iterator, Sequence
from typing import Any

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from deepagents_arcade import ArcadeMiddleware, SelectedTool, StaticProvider

# --------------------------------------------------------------------------
# A catalog. In production these come from Condex via the Engine.
# --------------------------------------------------------------------------

CATALOG = [
    SelectedTool(
        fqn="Slack.ListChannels@2.3.0",
        name="Slack_ListChannels",
        description="List the Slack channels the user can post to.",
        input_schema={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Max channels."}
            },
        },
        toolkit="Slack",
    ),
    SelectedTool(
        fqn="Slack.SendMessage@2.3.0",
        name="Slack_SendMessage",
        description="Post a message to a Slack channel.",
        input_schema={
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name or id."},
                "text": {"type": "string", "description": "Message body."},
            },
            "required": ["channel", "text"],
        },
        toolkit="Slack",
    ),
    SelectedTool(
        fqn="GoogleCalendar.ListEvents@1.4.0",
        name="GoogleCalendar_ListEvents",
        description="List calendar events in a time range.",
        input_schema={
            "type": "object",
            "properties": {"min_end_datetime": {"type": "string"}},
            "required": ["min_end_datetime"],
        },
        toolkit="GoogleCalendar",
    ),
]

HANDLERS = {
    "Slack.ListChannels@2.3.0": lambda _: [
        {"id": "C123", "name": "eng"},
        {"id": "C456", "name": "general"},
    ],
    "Slack.SendMessage@2.3.0": lambda inputs: {
        "ok": True,
        "channel": inputs["channel"],
        "ts": "1730000000.001",
    },
}

# --------------------------------------------------------------------------
# A scripted model, so the transcript is reproducible.
# --------------------------------------------------------------------------

SCRIPT = [
    AIMessage(
        content="I'll find the tools for this.",
        tool_calls=[
            {
                "name": "arcade_select_tools",
                "args": {
                    "tasks": ["find the eng slack channel id and post a status update"]
                },
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    ),
    AIMessage(
        content="Looking up the channel id.",
        tool_calls=[
            {
                "name": "Slack_ListChannels",
                "args": {"limit": 10},
                "id": "call_2",
                "type": "tool_call",
            }
        ],
    ),
    AIMessage(
        content="Posting.",
        tool_calls=[
            {
                "name": "Slack_SendMessage",
                "args": {"channel": "C123", "text": "Deploy finished, all green."},
                "id": "call_3",
                "type": "tool_call",
            }
        ],
    ),
    AIMessage(content="Posted to #eng."),
]


class ScriptedModel(BaseChatModel):
    """Replays a fixed list of responses and records the tools it was offered."""

    script: Iterator[AIMessage]
    seen_tools: list[list[str]] = []  # noqa: RUF012

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedModel":
        names = []
        for t in tools:
            name = t.get("name") if isinstance(t, dict) else getattr(t, "name", None)
            if name:
                names.append(name)
        self.seen_tools.append(names)
        return self

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        del messages, kwargs
        return ChatResult(generations=[ChatGeneration(message=next(self.script))])

    @property
    def _llm_type(self) -> str:
        return "scripted"


# --------------------------------------------------------------------------


def main() -> None:
    model = ScriptedModel(script=iter(SCRIPT))
    model.seen_tools = []

    agent = create_deep_agent(
        model=model,
        middleware=[
            ArcadeMiddleware(
                provider=StaticProvider(CATALOG, HANDLERS),
                max_promoted=8,
            )
        ],
    )

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(content="Post a deploy status update in the eng channel.")
            ]
        }
    )

    arcade_names = {t.name for t in CATALOG}

    print("=" * 72)
    print("WHAT THE MODEL COULD CALL, TURN BY TURN")
    print("=" * 72)
    for turn, names in enumerate(model.seen_tools, start=1):
        meta = sorted(n for n in names if n.startswith("arcade_"))
        promoted = sorted(n for n in names if n in arcade_names)
        print(f"\nturn {turn}:")
        print(f"  arcade meta-tools ({len(meta)}): {', '.join(meta)}")
        if promoted:
            print(f"  promoted, callable ({len(promoted)}): {', '.join(promoted)}")
        else:
            print("  promoted, callable (0): —  <- nothing discovered yet")

    print()
    print("=" * 72)
    print("TRANSCRIPT")
    print("=" * 72)
    for msg in result["messages"]:
        if isinstance(msg, HumanMessage):
            print(f"\n[user]  {msg.content}")
        elif isinstance(msg, AIMessage):
            if msg.content:
                print(f"\n[model] {msg.content}")
            for call in msg.tool_calls:
                print(f"        -> {call['name']}({call['args']})")
        elif isinstance(msg, ToolMessage):
            body = str(msg.content)
            if len(body) > 300:  # noqa: PLR2004
                body = body[:300] + " …"
            indented = body.replace("\n", "\n        ")
            print(f"\n[{msg.name}] ({msg.status})\n        {indented}")

    print()
    print("=" * 72)
    print("FINAL STATE")
    print("=" * 72)
    print(f"catalog:  {sorted(result.get('arcade_catalog', {}))}")
    print(f"promoted: {result.get('arcade_promoted', [])}")
    print()
    print(
        "Note turn 1 offered only the meta-tools. One arcade_select_tools call later,\n"
        "the concrete Slack tools are ordinary callable tools with their\n"
        "real schemas —\n"
        "no execution envelope, no query-id threading."
    )


if __name__ == "__main__":
    main()
