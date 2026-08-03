"""Shared fixture catalog for the unit tests."""

from typing import Any

from deepagents_arcade import SelectedTool, StaticProvider

SLACK_SEND = SelectedTool(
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
)

SLACK_CHANNELS = SelectedTool(
    fqn="Slack.ListChannels@2.3.0",
    name="Slack_ListChannels",
    description="List Slack channels the user can post to.",
    input_schema={"type": "object", "properties": {"limit": {"type": "integer"}}},
    toolkit="Slack",
)

CALENDAR_LIST = SelectedTool(
    fqn="GoogleCalendar.ListEvents@1.4.0",
    name="GoogleCalendar_ListEvents",
    description="List calendar events in a time range.",
    input_schema={
        "type": "object",
        "properties": {
            "min_end_datetime": {"type": "string"},
            "max_start_datetime": {"type": "string"},
        },
        "required": ["min_end_datetime"],
    },
    toolkit="GoogleCalendar",
    requires_auth=True,
)

GMAIL_SEND = SelectedTool(
    fqn="Gmail.SendEmail@3.0.1",
    name="Gmail_SendEmail",
    description="Send an email message.",
    input_schema={
        "type": "object",
        "properties": {"to": {"type": "string"}, "subject": {"type": "string"}},
        "required": ["to"],
    },
    toolkit="Gmail",
)

ALL_TOOLS = [SLACK_SEND, SLACK_CHANNELS, CALENDAR_LIST, GMAIL_SEND]


def make_provider(
    handlers: dict[str, Any] | None = None,
    tools: list[SelectedTool] | None = None,
) -> StaticProvider:
    """Build a `StaticProvider` over the fixture catalog.

    Args:
        handlers: FQN → callable overrides. Defaults to a Slack handler that
            echoes its inputs.
        tools: Catalog override. Defaults to `ALL_TOOLS`.

    Returns:
        A configured provider.
    """
    if handlers is None:
        handlers = {
            "Slack.SendMessage@2.3.0": lambda inputs: {"ok": True, "sent": inputs}
        }
    return StaticProvider(tools if tools is not None else ALL_TOOLS, handlers)
