"""Show promotion happening, with no credentials and no network.

Runs a real `create_deep_agent` graph. The model is scripted so the output is
deterministic, and the tool catalog is a `StaticProvider`, so the only thing on
display is the middleware: what the model can see and call on each turn.

    uv run python examples/promotion_demo.py
"""

from collections.abc import Iterator, Sequence
from typing import Any

from deepagents import create_deep_agent
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from deepagents_arcade import (
    TOOL_ROLES,
    ArcadeMiddleware,
    DiscoveryProfile,
    SelectedTool,
    StaticProvider,
    describe_layers,
    load_profile,
)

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


# --------------------------------------------------------------------------


def _banner(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def _print_profile(profile: DiscoveryProfile) -> None:
    _banner("PROFILE (all model-facing text; no prompt or tool def is in Python)")
    print(f"version {profile.version}, mode {profile.mode}")
    print("layers, lowest priority first:")
    for layer in describe_layers():
        print(f"  - {layer}")
    print("roles -> advertised names:")
    for role in TOOL_ROLES:
        print(f"  {role:8} -> {profile.name_of(role)}")
    print()


def _print_turns(seen: list[list[str]], meta: set[str], arcade: set[str]) -> None:
    _banner("WHAT THE MODEL COULD CALL, TURN BY TURN")
    for turn, names in enumerate(seen, start=1):
        meta_hit = sorted(n for n in names if n in meta)
        promoted = sorted(n for n in names if n in arcade)
        print(f"\nturn {turn}:")
        print(f"  arcade meta-tools ({len(meta_hit)}): {', '.join(meta_hit)}")
        if promoted:
            print(f"  promoted, callable ({len(promoted)}): {', '.join(promoted)}")
        else:
            print("  promoted, callable (0): —  <- nothing discovered yet")
    print()


def _print_message(msg: BaseMessage) -> None:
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


def main() -> None:
    model = ScriptedModel(script=iter(SCRIPT))
    model.seen_tools = []

    profile = load_profile()
    agent = create_deep_agent(
        model=model,
        middleware=[
            ArcadeMiddleware(
                provider=StaticProvider(CATALOG, HANDLERS),
                profile=profile,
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

    _print_profile(profile)
    _print_turns(
        model.seen_tools,
        {profile.name_of(r) for r in TOOL_ROLES},
        {t.name for t in CATALOG},
    )

    _banner("TRANSCRIPT")
    for msg in result["messages"]:
        _print_message(msg)
    print()

    _banner("FINAL STATE")
    print(f"catalog:  {sorted(result.get('arcade_catalog', {}))}")
    print(f"promoted: {result.get('arcade_promoted', [])}")
    print()
    select_name = profile.name_of("select")
    print(
        f"Turn 1 offered only the meta-tools. One {select_name} call later, the\n"
        "concrete Slack tools are ordinary callable tools carrying their real\n"
        "schemas — no execution envelope, no query-id threading.\n\n"
        "Every name and message above came from resources/profile.yaml. Renaming\n"
        f"{select_name} there changes what the model sees, with no code change:\n"
        "the middleware binds to roles, not names."
    )


if __name__ == "__main__":
    main()
