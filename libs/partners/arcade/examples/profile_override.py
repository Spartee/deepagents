"""Reshape the agent's entire tool surface without touching Python.

Loads the bundled profile, then overlays a YAML fragment that renames every
meta-tool and rewrites the prompt and one message template. The middleware is
constructed identically in both runs — only the profile differs.

    uv run python examples/profile_override.py
"""

import yaml
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from promotion_demo import CATALOG, HANDLERS, ScriptedModel

from deepagents_arcade import (
    TOOL_ROLES,
    ArcadeMiddleware,
    DiscoveryProfile,
    StaticProvider,
    load_profile,
)

OVERLAY_YAML = """
system_prompt: |
  Tools are not preloaded. Call $select_tool with a plain-English task and the
  tools you need become callable by name on your next turn.

tools:
  select:
    name: find_capability
    description: Describe a task; the tools for it become callable by name.
  search:
    name: browse_capability
  schema:
    name: recall_capability
  execute:
    name: run_capability

defaults:
  max_promoted: 4

templates:
  promotion_result: |-
    Unlocked $count capability(ies) — call them by name now:
    $digest$trailer
"""


def _run(profile: DiscoveryProfile, label: str) -> dict:
    model = ScriptedModel(
        script=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": profile.name_of("select"),
                            "args": {"tasks": ["post a status update in slack"]},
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
                            "args": {"channel": "C123", "text": "shipping"},
                            "id": "c2",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )
    model.seen_tools = []

    agent = create_deep_agent(
        model=model,
        # Identical in both runs. Only `profile` differs.
        middleware=[
            ArcadeMiddleware(
                provider=StaticProvider(CATALOG, HANDLERS), profile=profile
            )
        ],
    )
    result = agent.invoke({"messages": [HumanMessage(content="post to slack")]})

    print("=" * 72)
    print(label)
    print("=" * 72)
    print(
        "roles -> names: " + ", ".join(f"{r}={profile.name_of(r)}" for r in TOOL_ROLES)
    )
    print(f"promotion budget: {profile.defaults.max_promoted}")
    print("\nprompt:\n  " + profile.system_prompt.strip().replace("\n", "\n  ")[:300])

    digest = next(
        m
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.name == profile.name_of("select")
    )
    print(f"\nselection result ({digest.name}):")
    print("  " + str(digest.content).strip().replace("\n", "\n  "))

    executed = next(
        m
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.name == "Slack_SendMessage"
    )
    print(f"\npromoted tool executed: {executed.status}")
    print()
    return result


def main() -> None:
    _run(load_profile(), "DEFAULT PROFILE")
    _run(load_profile(yaml.safe_load(OVERLAY_YAML)), "WITH YAML OVERLAY")

    print("=" * 72)
    print(
        "Same middleware, same provider, same agent code. The overlay renamed\n"
        "every meta-tool, rewrote the prompt, changed the promotion budget, and\n"
        "reworded the selection result — and promotion still worked, because the\n"
        "code binds to roles (select/search/schema/execute), never to names."
    )


if __name__ == "__main__":
    main()
