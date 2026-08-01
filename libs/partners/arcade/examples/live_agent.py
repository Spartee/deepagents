"""Run a deep agent against a real Arcade Engine and a real model.

Prerequisites:

    export ARCADE_API_KEY=...            # or `arcade login`
    export ANTHROPIC_API_KEY=...
    export ARCADE_USER_ID=you@example.com  # identity tools are authorized as

Optional:

    export ARCADE_BASE_URL=http://localhost:9099   # a local Engine
    export ARCADE_GATEWAY_ID=...                   # scope to one gateway

Then:

    uv run python examples/live_agent.py "what's on my calendar tomorrow?"

The first call against a given toolkit usually returns a sign-in URL. Open it,
authorize, then re-run — Arcade remembers the grant for that user id.
"""

import os
import sys

from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_arcade import ArcadeMiddleware, EngineProvider

DEFAULT_PROMPT = "What's on my calendar tomorrow?"


def main() -> int:
    if not os.environ.get("ARCADE_API_KEY"):
        print("ARCADE_API_KEY is not set. Run `arcade login` or export the key.")
        return 1
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set.")
        return 1

    prompt = " ".join(sys.argv[1:]) or DEFAULT_PROMPT

    agent = create_deep_agent(
        model="claude-sonnet-5",
        middleware=[ArcadeMiddleware(provider=EngineProvider())],
    )

    result = agent.invoke({"messages": [HumanMessage(content=prompt)]})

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
            if len(body) > 600:  # noqa: PLR2004
                body = body[:600] + " …"
            print(f"\n[{msg.name}] ({msg.status})\n        {body}")

    print(f"\ndiscovered this run: {sorted(result.get('arcade_catalog', {}))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
