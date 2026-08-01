"""Tests for shape-tolerant parsing of Arcade discovery payloads."""

from deepagents_arcade import SelectedTool, parse_tools
from deepagents_arcade._names import (
    advertised_name,
    find_candidates,
    method_portion,
    strip_version,
)

# Engine POST /v1/tools/select
SELECT_PAYLOAD = {
    "query_id": "q-123",
    "results": [
        {
            "task": "post a status update in the eng channel",
            "suggestions": [
                {
                    "tool_name": "Slack.SendMessage",
                    "description": "Post a message to a channel.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"channel": {"type": "string"}},
                        "required": ["channel"],
                    },
                    "score": 0.94,
                    "toolkit": "Slack",
                    "version": "2.3.0",
                }
            ],
        }
    ],
    "total_count": 1,
}

# Engine POST /v1/tools/search
SEARCH_PAYLOAD = {
    "results": [
        {
            "tool_name": "Gmail.SendEmail",
            "description": "Send an email.",
            "input_schema": {
                "type": "object",
                "properties": {"to": {"type": "string"}},
            },
            "score": 0.8,
            "toolkit": "Gmail",
            "version": "3.0.1",
        }
    ],
    "total_count": 1,
}

# Hub / Omni MCP Arcade_SelectTools tool result
MCP_PAYLOAD = {
    "query_id": "q-456",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "GoogleCalendar.ListEvents@1.4.0",
                "description": "List events.",
                "parameters": {
                    "type": "object",
                    "properties": {"min_end_datetime": {"type": "string"}},
                },
            },
        }
    ],
}


class TestParseTools:
    def test_engine_select_shape(self) -> None:
        tools, query_id = parse_tools(SELECT_PAYLOAD)
        assert query_id == "q-123"
        assert len(tools) == 1
        tool = tools[0]
        # Version arrives in its own field and must be reattached, since
        # execute pins the version off the FQN.
        assert tool.fqn == "Slack.SendMessage@2.3.0"
        assert tool.name == "Slack_SendMessage"
        assert tool.toolkit == "Slack"
        assert tool.query_id == "q-123"
        assert tool.input_schema["required"] == ["channel"]

    def test_engine_search_shape(self) -> None:
        tools, query_id = parse_tools(SEARCH_PAYLOAD)
        assert query_id == ""
        assert [t.name for t in tools] == ["Gmail_SendEmail"]
        assert tools[0].fqn == "Gmail.SendEmail@3.0.1"

    def test_mcp_function_shape(self) -> None:
        tools, query_id = parse_tools(MCP_PAYLOAD)
        assert query_id == "q-456"
        tool = tools[0]
        assert tool.fqn == "GoogleCalendar.ListEvents@1.4.0"
        assert tool.name == "GoogleCalendar_ListEvents"
        # Toolkit is absent from the MCP shape and must be derived.
        assert tool.toolkit == "GoogleCalendar"
        assert "min_end_datetime" in tool.input_schema["properties"]

    def test_bare_list(self) -> None:
        tools, _ = parse_tools(
            [{"name": "Slack.SendMessage@1.0.0", "description": "d"}]
        )
        assert [t.name for t in tools] == ["Slack_SendMessage"]

    def test_single_tool_object(self) -> None:
        tools, _ = parse_tools({"name": "Slack.SendMessage", "description": "d"})
        assert [t.name for t in tools] == ["Slack_SendMessage"]

    def test_duplicates_collapse_keeping_rank_order(self) -> None:
        payload = {
            "results": [
                {"suggestions": [{"tool_name": "A.One", "description": "first"}]},
                {"suggestions": [{"tool_name": "A.One", "description": "second"}]},
            ]
        }
        tools, _ = parse_tools(payload)
        assert len(tools) == 1
        assert tools[0].description == "first"

    def test_malformed_entries_are_skipped_not_fatal(self) -> None:
        payload = {"tools": ["not a dict", {}, {"tool_name": "A.One"}, None]}
        tools, _ = parse_tools(payload)
        assert [t.name for t in tools] == ["A_One"]

    def test_missing_schema_defaults_to_empty_object(self) -> None:
        tools, _ = parse_tools({"tools": [{"tool_name": "A.One"}]})
        assert tools[0].input_schema == {"type": "object", "properties": {}}

    def test_requires_auth_from_requirements_block(self) -> None:
        payload = {
            "tools": [
                {
                    "tool_name": "Slack.SendMessage",
                    "requirements": {"authorization": {"provider_id": "slack"}},
                }
            ]
        }
        tools, _ = parse_tools(payload)
        assert tools[0].requires_auth is True

    def test_empty_and_junk_payloads(self) -> None:
        assert parse_tools({}) == ([], "")
        assert parse_tools([]) == ([], "")
        assert parse_tools(None) == ([], "")
        assert parse_tools("nonsense") == ([], "")


class TestSelectedTool:
    def test_round_trips_through_state(self) -> None:
        original = SelectedTool(
            fqn="Slack.SendMessage@2.3.0",
            name="Slack_SendMessage",
            description="d",
            input_schema={"type": "object", "properties": {}},
            toolkit="Slack",
            requires_auth=True,
            query_id="q",
        )
        assert SelectedTool.from_dict(original.to_dict()) == original

    def test_digest_names_required_params(self) -> None:
        tool = SelectedTool(
            fqn="Slack.SendMessage@2.3.0",
            name="Slack_SendMessage",
            description="Post a message   to a channel.",
            input_schema={
                "type": "object",
                "properties": {},
                "required": ["channel", "text"],
            },
        )
        digest = tool.digest()
        assert digest.startswith("Slack_SendMessage(channel, text) — ")
        # Whitespace in descriptions is collapsed so digests stay one line.
        assert "message to a channel" in digest

    def test_digest_truncates_long_descriptions(self) -> None:
        tool = SelectedTool(fqn="A.B", name="A_B", description="x" * 500)
        assert len(tool.digest()) < 200
        assert tool.digest().endswith("…")

    def test_digest_flags_authorization(self) -> None:
        tool = SelectedTool(fqn="A.B", name="A_B", description="d", requires_auth=True)
        assert "needs authorization" in tool.digest()


class TestNames:
    def test_strip_version(self) -> None:
        assert strip_version("Slack.SendMessage@2.3.0") == "Slack.SendMessage"
        assert strip_version("Slack.SendMessage") == "Slack.SendMessage"

    def test_advertised_name(self) -> None:
        assert advertised_name("Slack.SendMessage@2.3.0") == "Slack_SendMessage"
        assert advertised_name("Weird Name!@1.0") == "Weird_Name_"

    def test_advertised_name_respects_length_limit(self) -> None:
        assert len(advertised_name("A." + "b" * 200)) == 128

    def test_method_portion_handles_both_separators(self) -> None:
        assert method_portion("Slack.SendMessage@1.0") == "SendMessage"
        assert method_portion("Slack_List_Channels") == "List_Channels"
        assert method_portion("Bare") == "Bare"

    def test_find_candidates_prefers_exact_method_match(self) -> None:
        known = ["Slack_SendMessage", "Gmail_SendEmail", "Slack_ListChannels"]
        assert find_candidates(known, "SendMessage") == ["Slack_SendMessage"]

    def test_find_candidates_is_case_and_separator_insensitive(self) -> None:
        known = ["Slack_SendMessage"]
        assert find_candidates(known, "sendmessage") == ["Slack_SendMessage"]
        assert find_candidates(known, "Slack.SendMessage") == ["Slack_SendMessage"]
        assert find_candidates(known, "Slack.SendMessage@2.3.0") == [
            "Slack_SendMessage"
        ]

    def test_find_candidates_returns_all_ambiguous_matches(self) -> None:
        known = ["Slack_SendMessage", "Gmail_SendEmail"]
        assert find_candidates(known, "Send") == [
            "Gmail_SendEmail",
            "Slack_SendMessage",
        ]

    def test_find_candidates_on_no_match(self) -> None:
        assert find_candidates(["Slack_SendMessage"], "Notion_CreatePage") == []
        assert find_candidates([], "anything") == []
        assert find_candidates(["A_B"], "") == []
