"""A personal assistant that starts with no account access and asks for it.

Everything the assistant can do in your calendar, mail, or Slack is discovered at
runtime through Arcade. It boots with four meta-tools plus the deepagents
filesystem, and the concrete tools appear as it needs them.

The pieces this wires together:

* `ArcadeMiddleware` with a profile overlay (`profile.yaml`) that adjusts tone and
  the promotion budget without renaming anything.
* `auth_mode="interrupt"`, so an unconnected account pauses the graph and this
  script renders the sign-in — the model is not asked to babysit a URL.
* A `FilesystemBackend` over `workspace/`, giving `AGENTS.md` as standing memory
  and `skills/` as procedures. The `daily-brief` skill is the interesting one:
  it tells the model how to assemble a brief without naming a single tool.
* A checkpointer, so the discovered catalog and the conversation persist across
  turns of the REPL.

    uv run python examples/personal_assistant/assistant.py
    uv run python examples/personal_assistant/assistant.py "what is on my calendar?"

Requires ARCADE_API_KEY, ARCADE_BASE_URL, and ANTHROPIC_API_KEY. Put them in
libs/partners/arcade/.env (see .env.example) — this script loads it.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deepagents_arcade import (
    ArcadeMiddleware,
    EngineProvider,
    load_profile,
)
from deepagents_arcade.middleware import AUTH_INTERRUPT_TYPE

HERE = Path(__file__).parent
WORKSPACE = HERE / "workspace"
MODEL = "claude-sonnet-5"
THREAD_ID = "personal-assistant"

SYSTEM_PROMPT = """\
You are Sam's personal assistant. You are concise and you never invent facts.

Right now it is {now}.

Never ask what today's date is — it is on the line above. Compute date windows
from it. If a request says "today" or "the rest of today", resolve it yourself
and say which window you used, so a wrong assumption is visible rather than
silent.

You have no access to any of Sam's accounts until you discover the tools for it.
That is normal — describe the task and select. Do not apologize for it and do not
tell Sam you "don't have access to" something you haven't tried selecting for.

Read /AGENTS.md for who Sam is and how he wants things done; it is already in
your context. Skills under /skills describe procedures — follow the matching one
when a request fits.

Use the filesystem for anything worth keeping: drafts, notes, meeting prep. Read
before you write, and never overwrite a file you haven't read.
"""


def _load_env() -> None:
    """Load libs/partners/arcade/.env without overwriting real variables."""
    env_file = HERE.parents[1] / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip("\"'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def _now_line() -> str:
    """Render the current local time with its timezone named.

    An assistant that has to ask the date will get the year wrong when told
    only "August 3", and a wrong window looks like an empty calendar rather
    than an error.
    """
    now = datetime.now().astimezone()
    tz = now.tzname() or now.strftime("%z")
    stamp = now.strftime("%A %d %B %Y, %H:%M")
    return f"{stamp} {tz} (ISO: {now.isoformat(timespec='minutes')})"


def _require(*names: str) -> list[str]:
    """Return whichever of `names` are missing from the environment."""
    return [n for n in names if not os.environ.get(n)]


def build_agent() -> Any:
    """Assemble the assistant.

    Returns:
        A compiled deep agent with Arcade discovery, skills, memory, and a
        checkpointer.
    """
    profile = load_profile(yaml.safe_load((HERE / "profile.yaml").read_text()))

    return create_deep_agent(
        model=MODEL,
        system_prompt=SYSTEM_PROMPT.format(now=_now_line()),
        middleware=[
            ArcadeMiddleware(
                provider=EngineProvider(),
                profile=profile,
                # One person, one process, so identity belongs here. A server
                # would leave this unset and pass ArcadeContext per request
                # instead — see deepagents_arcade/identity.py.
                user_id=os.environ["ARCADE_USER_ID"],
                # Let this script own the sign-in pause rather than the model.
                auth_mode="interrupt",
            )
        ],
        backend=FilesystemBackend(root_dir=str(WORKSPACE)),
        skills=["/skills"],
        memory=["/AGENTS.md"],
        checkpointer=InMemorySaver(),
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def _text_of(message: AIMessage) -> str:
    """Flatten assistant content, dropping thinking blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "".join(parts)
    return ""


def _show_new_messages(messages: list[Any], seen: int) -> int:
    """Print messages added since `seen`, and return the new count."""
    for message in messages[seen:]:
        if isinstance(message, AIMessage):
            text = _text_of(message).strip()
            if text:
                print(f"\n{text}\n")
            for call in message.tool_calls:
                args = str(call["args"])
                if len(args) > 120:  # noqa: PLR2004
                    args = args[:120] + "…"
                print(f"{DIM}  · {call['name']} {args}{RESET}")
        elif isinstance(message, ToolMessage) and message.status == "error":
            body = str(message.content).strip().splitlines()
            head = body[0] if body else ""
            print(f"{DIM}  ! {message.name}: {head[:160]}{RESET}")
    return len(messages)


def _auth_interrupts(result: dict[str, Any]) -> tuple[list[Any], int]:
    """Split pending interrupts into ours and everyone else's.

    Returns:
        The Arcade authorization interrupts, and a count of any others.
    """
    ours: list[Any] = []
    others = 0
    for pending in result.get("__interrupt__") or []:
        value = pending.value
        if isinstance(value, dict) and value.get("type") == AUTH_INTERRUPT_TYPE:
            ours.append(pending)
        else:
            others += 1
    return ours, others


def _handle_interrupts(result: dict[str, Any]) -> dict[str, str] | None:
    """Render every pending authorization pause and collect one resume value each.

    A model routinely asks two services the same question in one turn — "check
    Google and Outlook for tomorrow" — and each unauthorized tool raises its own
    interrupt. LangGraph then refuses a bare `Command(resume=value)`, so the
    resume has to be a map keyed by interrupt id.

    Returns:
        `{interrupt_id: value}` to resume with, or `None` to stop this turn.
    """
    pending, others = _auth_interrupts(result)
    if others:
        print(f"{DIM}  ({others} non-Arcade interrupt(s) left unhandled){RESET}")
    if not pending:
        return None

    # Two tools from the same toolkit share one grant, so prompt once per URL
    # rather than once per tool.
    by_url: dict[str, list[Any]] = {}
    for item in pending:
        by_url.setdefault(str(item.value.get("auth_url") or ""), []).append(item)

    count = len(by_url)
    subject = "account needs" if count == 1 else "accounts need"
    print(f"\n{BOLD}{count} {subject} to be connected.{RESET}")
    for url, group in by_url.items():
        toolkits = sorted(
            {str(i.value.get("toolkit") or i.value.get("tool")) for i in group}
        )
        print(f"  {', '.join(toolkits)}")
        print(f"    {url}")
    try:
        input("  Press enter once you've authorized them (or ctrl-c to skip): ")
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    return {item.id: "authorized" for item in pending}


def _run_turn(agent: Any, payload: Any, config: dict[str, Any], seen: int) -> int:
    """Run one turn, resuming through as many auth pauses as it takes."""
    while True:
        result = agent.invoke(payload, config)
        seen = _show_new_messages(result.get("messages") or [], seen)
        resume = _handle_interrupts(result)
        if resume is None:
            catalog = sorted(result.get("arcade_catalog") or {})
            if catalog:
                print(f"{DIM}  discovered so far: {', '.join(catalog[:8])}{RESET}")
            return seen
        # A map, not a bare value: several tools can be waiting at once.
        payload = Command(resume=resume)


def main() -> int:
    """Run one prompt from argv, or an interactive session."""
    _load_env()
    missing = _require("ARCADE_API_KEY", "ANTHROPIC_API_KEY", "ARCADE_USER_ID")
    if missing:
        print(f"Missing: {', '.join(missing)}. See .env.example.")
        if "ARCADE_USER_ID" in missing:
            print(
                "  ARCADE_USER_ID is the account tools run as. Discovery works "
                "without it, but every execute fails with `user_required`."
            )
        return 1
    if not os.environ.get("ARCADE_BASE_URL"):
        print(
            "ARCADE_BASE_URL is not set. Tool select/search are staging-only, so "
            "a production key will not find them. See .env.example."
        )

    agent = build_agent()
    config = {"configurable": {"thread_id": THREAD_ID}}
    seen = 0

    one_shot = " ".join(sys.argv[1:]).strip()
    if one_shot:
        _run_turn(agent, {"messages": [HumanMessage(content=one_shot)]}, config, seen)
        return 0

    print(
        f"{BOLD}Assistant ready.{RESET} No account tools loaded yet — ask for "
        f"something and it will discover them. Ctrl-c to quit.\n"
    )
    while True:
        try:
            line = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in {"exit", "quit"}:
            return 0
        try:
            seen = _run_turn(
                agent, {"messages": [HumanMessage(content=line)]}, config, seen
            )
        except KeyboardInterrupt:
            print("\n(interrupted)\n")


if __name__ == "__main__":
    raise SystemExit(main())
