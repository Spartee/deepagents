"""Integration tests against a real Arcade Engine.

Skipped unless `ARCADE_API_KEY` is set. Discovery only — nothing here executes a
tool, so these are safe to run against a live account without side effects.

    export ARCADE_API_KEY=...
    make integration_test
"""

from __future__ import annotations

import os

import pytest

from deepagents_arcade import EngineProvider

pytestmark = pytest.mark.skipif(
    not os.environ.get("ARCADE_API_KEY"),
    reason="ARCADE_API_KEY is not set",
)


@pytest.fixture(scope="module")
def provider() -> EngineProvider:
    return EngineProvider()


class TestEngineDiscovery:
    def test_select_returns_tools_with_schemas(self, provider: EngineProvider) -> None:
        tools = provider.select(["send a message to a slack channel"], limit=5)

        assert tools, "selection returned nothing; is the gateway populated?"
        for tool in tools:
            # Everything promotion needs must survive the round trip.
            assert tool.fqn
            assert tool.name
            assert tool.name.replace("_", "").replace("-", "").isalnum()
            assert isinstance(tool.input_schema, dict)
            assert tool.input_schema.get("type") == "object"

    def test_selected_schemas_actually_carry_parameters(
        self, provider: EngineProvider
    ) -> None:
        """The regression that shipped: schemas arrived structurally valid but empty.

        The Engine returns `input_schema` as a list of Arcade parameter
        descriptors, so it fell through to the empty default. An assertion on
        `type == "object"` passes for `{"type": "object", "properties": {}}`,
        which is why the original test missed it. Promotion advertising a
        parameterless tool is the whole design failing quietly, so assert on
        content.
        """
        tools = provider.select(["send a message to a slack channel"], limit=5)

        assert tools
        with_params = [t for t in tools if t.input_schema.get("properties")]
        assert with_params, (
            "no selected tool carried any parameters — input_schema translation "
            "is broken or the Engine changed shape"
        )

        # At least one messaging tool should name a required argument, and every
        # required name must exist in properties.
        for tool in with_params:
            properties = tool.input_schema["properties"]
            assert isinstance(properties, dict)
            for name, prop in properties.items():
                assert isinstance(name, str)
                assert name
                assert isinstance(prop, dict)
                assert prop.get("type"), f"{tool.name}.{name} has no JSON Schema type"
            for required in tool.input_schema.get("required") or []:
                assert required in properties, (
                    f"{tool.name} marks {required!r} required but does not define it"
                )

    def test_promoted_tool_definition_is_usable_by_a_model(
        self, provider: EngineProvider
    ) -> None:
        """A real selection must survive being turned into a bindable tool."""
        from langchain_core.tools import StructuredTool
        from langchain_core.utils.function_calling import convert_to_openai_tool

        tools = provider.select(["send a message to a slack channel"], limit=3)
        promoted = next((t for t in tools if t.input_schema.get("properties")), None)
        assert promoted is not None

        definition = convert_to_openai_tool(
            StructuredTool(
                name=promoted.name,
                description=promoted.description or promoted.fqn,
                args_schema=promoted.input_schema,
                func=lambda **_: "ok",
            )
        )
        parameters = definition["function"]["parameters"]
        assert parameters["properties"], "promoted definition lost its parameters"

    def test_search_returns_tools(self, provider: EngineProvider) -> None:
        tools = provider.search("calendar", limit=5)

        assert tools
        assert all(t.toolkit for t in tools)

    def test_select_is_stable_across_repeat_calls(
        self, provider: EngineProvider
    ) -> None:
        task = ["list my upcoming calendar events"]
        first = {t.name for t in provider.select(task, limit=3)}
        second = {t.name for t in provider.select(task, limit=3)}

        assert first & second, "identical tasks returned disjoint tool sets"

    def test_nonsense_task_does_not_raise(self, provider: EngineProvider) -> None:
        # Selection is semantic, so a nonsense task may still return low-scoring
        # matches. The contract is only that it returns cleanly.
        assert isinstance(provider.select(["zzzz qqqq vvvv"], limit=3), list)
