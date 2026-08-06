"""The smallest real thing: one agent, one Engine, one prompt.

Fourteen lines of setup between a bare `create_deep_agent` and an agent that can
reach every tool in the Arcade catalog. Start here, then read
`personal_assistant/` for the same wiring with skills, memory, a checkpointer and
a sign-in pause, or `multi_user_server.py` for the server shape.

Put your keys in `libs/partners/arcade/.env` (see `.env.example`) — this script
loads it — or export them:

    ARCADE_API_KEY=...              # or `arcade login`
    ANTHROPIC_API_KEY=...
    ARCADE_USER_ID=you@example.com  # who tools are authorized as

Optional:

    ARCADE_BASE_URL=https://api.bosslevel.dev   # staging; /tools/select lives here
    ARCADE_GATEWAY_ID=...                       # scope discovery to one gateway

Then:

    uv run python examples/live_agent.py "what's on my calendar tomorrow?"

The first call against a toolkit you have not connected returns a sign-in URL in
the tool result. Open it, authorize, and ask again — Arcade remembers the grant
for that user id. (`auth_mode="interrupt"` turns that into a real pause instead;
`personal_assistant/` does it that way.)
"""

import os
import sys

# `_env` sits beside this file; running the script puts examples/ on sys.path.
from _env import load_env, missing
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_arcade import ArcadeMiddleware, EngineProvider

DEFAULT_PROMPT = "What's on my calendar tomorrow?"
REQUIRED = ("ARCADE_API_KEY", "ANTHROPIC_API_KEY", "ARCADE_USER_ID")
BODY_LIMIT = 600


def main() -> int:
    load_env()

    if absent := missing(*REQUIRED):
        print(f"missing: {', '.join(absent)}")
        print(
            "put them in libs/partners/arcade/.env (see .env.example) or export them."
        )
        # ARCADE_USER_ID is the one people forget. Without it the Engine has no
        # identity to authorize as, every execution fails `user_required`, and
        # the model spends its turns asking you for an email address.
        return 1

    prompt = " ".join(sys.argv[1:]) or DEFAULT_PROMPT

    agent = create_deep_agent(
        model="claude-sonnet-5",
        middleware=[
            ArcadeMiddleware(
                provider=EngineProvider(),
                # Passed explicitly to show the seam. `EngineProvider` would read
                # $ARCADE_USER_ID by itself, but a library caller should know
                # where identity enters: here for one user, or per request via
                # `ArcadeContext` — see multi_user_server.py.
                user_id=os.environ["ARCADE_USER_ID"],
            )
        ],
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
            if len(body) > BODY_LIMIT:
                body = body[:BODY_LIMIT] + " …"
            print(f"\n[{msg.name}] ({msg.status})\n        {body}")

    print(f"\ndiscovered this run: {sorted(result.get('arcade_catalog', {}))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
