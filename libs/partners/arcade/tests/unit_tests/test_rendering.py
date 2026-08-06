"""What a failing or odd tool result actually reads like to the model.

The model cannot see a stack trace or an exit code — it sees a `ToolMessage`
string, and that string is the whole interface. Several defects in this package
were not wrong logic but wrong *wording*: an error that told the model to retry
something that could never succeed, or a "no tools matched" note trailing a
successful selection. Those slipped through because the suite asserted happy
paths, so this file asserts the unhappy ones.

Also covers `_append_system_text`, which has to preserve earlier prompt-cache
breakpoints when the host uses structured content blocks. Nothing else exercised
that branch, and getting it wrong degrades cost silently rather than failing.
"""

from typing import Any, cast

import pytest
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from deepagents_arcade import (
    ArcadeMiddleware,
    SelectedTool,
    StaticProvider,
    ToolExecution,
    load_profile,
)
from deepagents_arcade.middleware import _append_system_text, _unreachable
from tests.unit_tests.catalog import make_provider
from tests.unit_tests.chat_model import GenericFakeChatModel

TOOL = SelectedTool(
    fqn="Slack.SendMessage@2.0.0",
    name="Slack_SendMessage",
    description="Post a message to a Slack channel.",
    input_schema={
        "type": "object",
        "properties": {"channel": {"type": "string"}},
        "required": ["channel"],
    },
    toolkit="Slack",
)


def _call(name: str, args: dict[str, Any], call_id: str = "c1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _run(provider: Any, script: list[AIMessage]) -> dict[str, Any]:
    model = GenericFakeChatModel(messages=iter(script))
    model.call_history = []
    agent = create_deep_agent(
        model=model, middleware=[ArcadeMiddleware(provider=provider)]
    )
    return agent.invoke({"messages": [HumanMessage(content="go")]})


def _text(message: ToolMessage) -> str:
    """A ToolMessage's content is `str | list`; every assertion here wants str."""
    return message.content if isinstance(message.content, str) else str(message.content)


def _message(result: dict[str, Any], name: str) -> ToolMessage:
    return [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.name == name
    ][-1]


class _Failing(StaticProvider):
    """Returns a failed execution rather than raising, like a real tool error."""

    def __init__(self, error: str) -> None:
        super().__init__([TOOL])
        self._error = error

    def execute(self, fqn: str, inputs: dict[str, Any], **kwargs: Any) -> ToolExecution:
        del fqn, inputs, kwargs
        return ToolExecution(success=False, error=self._error)


class _Returning(StaticProvider):
    """Returns whatever value it was constructed with."""

    def __init__(self, value: Any) -> None:
        super().__init__([TOOL])
        self._value = value

    def execute(self, fqn: str, inputs: dict[str, Any], **kwargs: Any) -> ToolExecution:
        del fqn, inputs, kwargs
        return ToolExecution(success=True, value=self._value)


def _select_then_call() -> list[AIMessage]:
    return [
        _call("arcade_select_tools", {"tasks": ["send a slack message"]}, "c1"),
        _call("Slack_SendMessage", {"channel": "#eng"}, "c2"),
        AIMessage(content="done"),
    ]


class TestFailedExecution:
    def test_a_tool_error_reaches_the_model_with_the_provider_text(self) -> None:
        """The actionable part is the provider's message, not our wrapper."""
        result = _run(
            _Failing("Spreadsheet not found: PLACEHOLDER"), _select_then_call()
        )

        message = _message(result, "Slack_SendMessage")
        assert message.status == "error"
        assert "Spreadsheet not found: PLACEHOLDER" in message.content

    def test_a_tool_error_names_the_tool_that_failed(self) -> None:
        """With several parallel calls, an unattributed error is unusable."""
        result = _run(_Failing("rate limited"), _select_then_call())

        assert "Slack_SendMessage" in _message(result, "Slack_SendMessage").content

    def test_an_empty_error_string_still_produces_a_message(self) -> None:
        result = _run(_Failing(""), _select_then_call())

        assert _message(result, "Slack_SendMessage").status == "error"


class TestResultRendering:
    def test_a_none_result_says_so_rather_than_rendering_null(self) -> None:
        """`None` as literal "null" reads to a model as a returned value."""
        result = _run(_Returning(None), _select_then_call())

        message = _message(result, "Slack_SendMessage")
        assert message.status == "success"
        assert "null" not in _text(message).lower()
        assert "no output" in _text(message).lower()

    def test_a_string_result_passes_through_unquoted(self) -> None:
        result = _run(_Returning("posted to #eng"), _select_then_call())

        assert _message(result, "Slack_SendMessage").content == "posted to #eng"

    def test_a_mapping_result_is_rendered_as_readable_json(self) -> None:
        result = _run(_Returning({"ts": "1.2", "channel": "#eng"}), _select_then_call())

        content = _message(result, "Slack_SendMessage").content
        assert '"channel": "#eng"' in content

    def test_an_unserializable_result_degrades_instead_of_raising(self) -> None:
        """A circular result must not take the turn down.

        Circularity is the case that actually gets here. An exotic *object* does
        not: `json.dumps(..., default=str)` falls back to `str(obj)`, which always
        succeeds. A self-referencing container raises `ValueError` instead, so
        this is the input that reaches the fallback rather than one that looks
        like it should.
        """
        circular: dict[str, Any] = {"channel": "#eng"}
        circular["self"] = circular

        result = _run(_Returning(circular), _select_then_call())

        message = _message(result, "Slack_SendMessage")
        assert message.status == "success"
        assert "#eng" in message.content


class TestUnknownToolName:
    def test_calling_a_name_that_was_never_discovered_is_an_error_not_a_crash(
        self,
    ) -> None:
        result = _run(
            make_provider(),
            [
                _call("arcade_select_tools", {"tasks": ["send a slack message"]}, "c1"),
                _call("Slack_Nonexistent", {}, "c2"),
                AIMessage(content="done"),
            ],
        )

        message = _message(result, "Slack_Nonexistent")
        assert message.status == "error"
        # Point at something recoverable rather than just refusing.
        assert "Slack_SendMessage" in message.content or "select" in message.content


class TestDeclarationOnlyToolBodies:
    def test_a_meta_tool_body_fails_loudly_if_it_is_ever_reached(self) -> None:
        """Meta-tools are executed in `wrap_tool_call`; the body is a tripwire.

        Returning something plausible here would turn "the middleware was
        bypassed" into a silently wrong answer.
        """
        body = _unreachable("arcade_select_tools")

        with pytest.raises(RuntimeError, match="arcade_select_tools"):
            body(tasks=["anything"])


class TestSystemPromptAppending:
    def test_a_plain_string_prompt_is_extended(self) -> None:
        request = _FakeRequest(SystemMessage(content="Base prompt."))

        out = _append_system_text(cast("Any", request), "Discovery instructions.")

        assert out.content == "Base prompt.\n\nDiscovery instructions."

    def test_no_existing_prompt_produces_one(self) -> None:
        out = _append_system_text(
            cast("Any", _FakeRequest(None)), "Discovery instructions."
        )

        assert isinstance(out, SystemMessage)
        assert out.content == "Discovery instructions."

    def test_structured_content_gains_a_trailing_block(self) -> None:
        """Appending, not rewriting: an earlier cache_control block must survive.

        Rebuilding the content as one string would move the host's prompt-cache
        breakpoint and quietly cost money on every call.
        """
        blocks: list[str | dict[str, Any]] = [
            {
                "type": "text",
                "text": "Base prompt.",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        request = _FakeRequest(SystemMessage(content=blocks))

        out = _append_system_text(cast("Any", request), "Discovery instructions.")

        assert isinstance(out.content, list)
        assert len(out.content) == 2
        assert out.content[0] == blocks[0], "the cached block was modified"
        assert out.content[1] == {"type": "text", "text": "Discovery instructions."}

    def test_the_bundled_prompt_is_what_gets_appended(self) -> None:
        """Guards against appending an empty string when a profile omits it."""
        assert load_profile().system_prompt.strip()


class _FakeRequest:
    """Just the one attribute `_append_system_text` reads."""

    def __init__(self, system_message: SystemMessage | None) -> None:
        self.system_message = system_message
