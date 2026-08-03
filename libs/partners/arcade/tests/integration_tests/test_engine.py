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
