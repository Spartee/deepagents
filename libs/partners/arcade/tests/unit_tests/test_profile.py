"""Tests for the discovery profile: layering, validation, and role indirection.

The load-bearing test is `TestRoleIndirection` — renaming every tool in the
profile must leave the whole discovery loop working. That is what proves the
code binds to roles rather than to names.
"""

from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_arcade import (
    REQUIRED_TEMPLATES,
    TOOL_ROLES,
    ArcadeMiddleware,
    ProfileError,
    describe_layers,
    load_profile,
    missing_templates,
)
from tests.unit_tests.catalog import make_provider
from tests.unit_tests.chat_model import GenericFakeChatModel

_ISOLATED_ENV = "ARCADE_DISCOVERY_PROFILE_TEST_ONLY"


class TestBundledProfile:
    def test_loads_and_is_complete(self) -> None:
        profile = load_profile(env_var=_ISOLATED_ENV)

        assert profile.mode == "promotion"
        assert profile.version
        assert set(profile.tools) == set(TOOL_ROLES)
        assert missing_templates(profile, REQUIRED_TEMPLATES) == []

    def test_system_prompt_is_substituted_with_its_own_tool_names(self) -> None:
        profile = load_profile(env_var=_ISOLATED_ENV)

        assert "$select_tool" not in profile.system_prompt
        assert profile.name_of("select") in profile.system_prompt

    def test_roles_resolve_both_directions(self) -> None:
        profile = load_profile(env_var=_ISOLATED_ENV)

        for role in TOOL_ROLES:
            assert profile.role_of(profile.name_of(role)) == role
        assert profile.role_of("not_a_tool") is None

    def test_describe_layers_names_the_bundled_file(self) -> None:
        layers = describe_layers(env_var=_ISOLATED_ENV)
        assert any(layer.endswith("resources/profile.yaml") for layer in layers)


class TestLayering:
    def test_override_inherits_everything_it_does_not_set(self) -> None:
        profile = load_profile(
            {"system_prompt": "Custom guidance using $select_tool."},
            env_var=_ISOLATED_ENV,
        )

        assert profile.system_prompt == "Custom guidance using arcade_select_tools."
        # Tools and templates came from the layer underneath.
        assert set(profile.tools) == set(TOOL_ROLES)
        assert missing_templates(profile, REQUIRED_TEMPLATES) == []

    def test_deep_merge_reaches_nested_keys(self) -> None:
        profile = load_profile(
            {"tools": {"select": {"name": "find_tools"}}},
            env_var=_ISOLATED_ENV,
        )

        assert profile.name_of("select") == "find_tools"
        # The description under the renamed role survived the merge.
        assert profile.tool("select").description
        assert profile.tool("select").input_schema["required"] == ["tasks"]

    def test_later_overrides_win(self) -> None:
        profile = load_profile(
            {"defaults": {"max_promoted": 2}},
            {"defaults": {"max_promoted": 7}},
            env_var=_ISOLATED_ENV,
        )

        assert profile.defaults.max_promoted == 7

    def test_lists_replace_rather_than_concatenate(self) -> None:
        profile = load_profile(
            {"tools": {"search": {"input_schema": {"required": ["q"]}}}},
            env_var=_ISOLATED_ENV,
        )

        assert profile.tool("search").input_schema["required"] == ["q"]

    def test_file_layer_from_path(self, tmp_path: Path) -> None:
        path = tmp_path / "override.yaml"
        path.write_text(yaml.safe_dump({"defaults": {"select_limit": 42}}))

        profile = load_profile(path, env_var=_ISOLATED_ENV)

        assert profile.defaults.select_limit == 42

    def test_env_var_layer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "env.yaml"
        path.write_text(yaml.safe_dump({"defaults": {"search_limit": 3}}))
        monkeypatch.setenv(_ISOLATED_ENV, str(path))

        profile = load_profile(env_var=_ISOLATED_ENV)

        assert profile.defaults.search_limit == 3
        assert str(path) in describe_layers(env_var=_ISOLATED_ENV)

    def test_explicit_override_beats_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "env.yaml"
        path.write_text(yaml.safe_dump({"defaults": {"search_limit": 3}}))
        monkeypatch.setenv(_ISOLATED_ENV, str(path))

        profile = load_profile({"defaults": {"search_limit": 9}}, env_var=_ISOLATED_ENV)

        assert profile.defaults.search_limit == 9

    def test_missing_env_file_is_an_error_not_a_silent_skip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(_ISOLATED_ENV, str(tmp_path / "nope.yaml"))

        with pytest.raises(ProfileError, match="does not exist"):
            load_profile(env_var=_ISOLATED_ENV)


class TestValidation:
    def test_rejects_a_profile_for_the_envelope_model(self) -> None:
        # An envelope profile tells the model to route calls through the
        # execute tool and thread query_id, which promotion removes.
        with pytest.raises(ProfileError, match="not interchangeable"):
            load_profile({"mode": "envelope"}, env_var=_ISOLATED_ENV)

    def test_rejects_a_missing_role(self) -> None:
        standalone = {"tools": {"select": {"name": "a"}}}
        with pytest.raises(ProfileError, match="missing tool roles"):
            load_profile(
                standalone, env_var=_ISOLATED_ENV, include_default_layers=False
            )

    def test_rejects_an_unknown_role(self) -> None:
        with pytest.raises(ProfileError, match="unknown tool roles"):
            load_profile({"tools": {"teleport": {"name": "x"}}}, env_var=_ISOLATED_ENV)

    def test_rejects_two_roles_sharing_a_name(self) -> None:
        with pytest.raises(ProfileError, match="same tool name"):
            load_profile(
                {"tools": {"search": {"name": "arcade_select_tools"}}},
                env_var=_ISOLATED_ENV,
            )

    def test_rejects_an_empty_name(self) -> None:
        with pytest.raises(ProfileError, match="non-empty `name`"):
            load_profile({"tools": {"select": {"name": ""}}}, env_var=_ISOLATED_ENV)

    def test_rejects_a_non_mapping_file(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("- just\n- a\n- list\n")

        with pytest.raises(ProfileError, match="must be a mapping"):
            load_profile(path, env_var=_ISOLATED_ENV)

    def test_rejects_unparseable_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("key: [unclosed\n")

        with pytest.raises(ProfileError, match="Cannot read"):
            load_profile(path, env_var=_ISOLATED_ENV)


class TestTemplates:
    def test_tool_names_are_always_available_to_templates(self) -> None:
        profile = load_profile(
            {"templates": {"probe": "use $select_tool then $execute_tool"}},
            env_var=_ISOLATED_ENV,
        )

        assert profile.render("probe") == "use arcade_select_tools then arcade_use_tool"

    def test_unknown_placeholder_degrades_to_text_rather_than_raising(self) -> None:
        profile = load_profile(
            {"templates": {"probe": "value=$nope"}}, env_var=_ISOLATED_ENV
        )

        assert profile.render("probe") == "value=$nope"

    def test_absent_template_renders_empty(self) -> None:
        profile = load_profile(env_var=_ISOLATED_ENV)

        assert profile.render("no_such_template") == ""

    def test_json_braces_in_template_text_survive(self) -> None:
        profile = load_profile(
            {"templates": {"probe": 'example: {"a": 1} for $name'}},
            env_var=_ISOLATED_ENV,
        )

        assert profile.render("probe", name="x") == 'example: {"a": 1} for x'


class TestRoleIndirection:
    """Renaming every tool must not change behavior. This is the point."""

    RENAMES: ClassVar[dict[str, str]] = {
        "select": "find_capability",
        "search": "browse_capability",
        "schema": "recall_capability",
        "execute": "run_capability",
    }

    def _renamed_profile(self) -> Any:
        return load_profile(
            {"tools": {role: {"name": name} for role, name in self.RENAMES.items()}},
            env_var=_ISOLATED_ENV,
        )

    def test_renamed_tools_are_what_gets_advertised(self) -> None:
        middleware = ArcadeMiddleware(
            provider=make_provider(), profile=self._renamed_profile()
        )

        assert sorted(t.name for t in middleware.tools) == sorted(self.RENAMES.values())

    def test_prompt_follows_the_rename(self) -> None:
        profile = self._renamed_profile()

        assert "find_capability" in profile.system_prompt
        assert "arcade_select_tools" not in profile.system_prompt

    def test_full_loop_works_under_renamed_tools(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "find_capability",
                                "args": {"tasks": ["send a slack message"]},
                                "id": "c1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "Slack_SendMessage",
                                "args": {"channel": "#eng", "text": "hi"},
                                "id": "c2",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        model.call_history = []
        agent = create_deep_agent(
            model=model,
            middleware=[
                ArcadeMiddleware(
                    provider=make_provider(), profile=self._renamed_profile()
                )
            ],
        )

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        # Selection answered under its new name...
        digest = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "find_capability"
        )
        assert "Slack_SendMessage" in digest.content
        # ...promotion still happened...
        assert "Slack_SendMessage" in result["arcade_catalog"]
        # ...and the promoted tool still executed.
        executed = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "Slack_SendMessage"
        )
        assert executed.status == "success"

    def test_renamed_execute_tool_still_dispatches(self) -> None:
        model = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "find_capability",
                                "args": {"tasks": ["send a slack message"]},
                                "id": "c1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "run_capability",
                                "args": {
                                    "tool_name": "Slack_SendMessage",
                                    "inputs": {"channel": "#eng", "text": "hi"},
                                },
                                "id": "c2",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            )
        )
        model.call_history = []
        agent = create_deep_agent(
            model=model,
            middleware=[
                ArcadeMiddleware(
                    provider=make_provider(), profile=self._renamed_profile()
                )
            ],
        )

        result = agent.invoke({"messages": [HumanMessage(content="slack")]})

        msg = next(
            m
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.name == "run_capability"
        )
        assert msg.status == "success"


class TestProfileDrivenDefaults:
    def test_defaults_come_from_the_profile(self) -> None:
        middleware = ArcadeMiddleware(
            provider=make_provider(),
            profile=load_profile(
                {"defaults": {"max_promoted": 3, "select_limit": 1}},
                env_var=_ISOLATED_ENV,
            ),
        )

        assert middleware._max_promoted == 3  # noqa: SLF001
        assert middleware._select_limit == 1  # noqa: SLF001

    def test_constructor_still_wins_over_the_profile(self) -> None:
        middleware = ArcadeMiddleware(
            provider=make_provider(),
            profile=load_profile(
                {"defaults": {"max_promoted": 3}}, env_var=_ISOLATED_ENV
            ),
            max_promoted=11,
        )

        assert middleware._max_promoted == 11  # noqa: SLF001

    def test_rejects_a_nonpositive_budget(self) -> None:
        with pytest.raises(ValueError, match="max_promoted must be >= 1"):
            ArcadeMiddleware(provider=make_provider(), max_promoted=0)


class TestNoModelFacingTextInPython:
    """Guard: the content must stay in the profile, not creep back into code."""

    def test_middleware_module_defines_no_prose_constants(self) -> None:
        """No long string literal may survive in the middleware.

        Docstrings and developer-facing exception text are exempt — neither
        reaches the model. Everything else that long is prose, and prose
        belongs in the profile.
        """
        import ast

        from deepagents_arcade import middleware

        tree = ast.parse(Path(middleware.__file__).read_text(encoding="utf-8"))

        exempt: set[int] = set()
        for node in ast.walk(tree):
            # Any bare string expression is a docstring — module, class,
            # function, or the PEP 257 attribute form that follows an assignment.
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                exempt.add(id(node.value))
            # `raise X(...)` and the `msg = ...` idiom that feeds it (ruff EM101).
            is_msg_assign = isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "msg" for t in node.targets
            )
            if isinstance(node, ast.Raise) or is_msg_assign:
                exempt.update(id(n) for n in ast.walk(node))

        offenders = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and len(node.value) > 60
            and id(node) not in exempt
        ]
        assert offenders == []

    def test_every_template_the_code_renders_exists(self) -> None:
        assert (
            missing_templates(load_profile(env_var=_ISOLATED_ENV), REQUIRED_TEMPLATES)
            == []
        )
