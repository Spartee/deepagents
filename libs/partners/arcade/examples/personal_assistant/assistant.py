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

import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml
from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deepagents_arcade import (
    TOOL_ROLES,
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
#
# Terminal output is the whole interface here, so it gets the same care as the
# agent. Three things it has to make legible: which tools are the fixed
# discovery surface versus ones just promoted, what a call was actually given
# without dumping a raw dict, and where one turn ends and the next begins.
# ---------------------------------------------------------------------------

_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
"""Colour only a real terminal. Piped output stays clean for logs and docs."""


def _c(code: str, text: str) -> str:
    """Wrap `text` in an ANSI code, or return it bare when colour is off."""
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def _dim(t: str) -> str:
    return _c("2", t)


def _bold(t: str) -> str:
    return _c("1", t)


def _cyan(t: str) -> str:
    return _c("36", t)


def _green(t: str) -> str:
    return _c("32", t)


def _red(t: str) -> str:
    return _c("31", t)


def _yellow(t: str) -> str:
    return _c("33", t)


try:
    from rich.console import Console
    from rich.markdown import Markdown

    _CONSOLE: Any = Console(highlight=False, soft_wrap=False)
except ImportError:  # pragma: no cover - optional, see the examples group
    _CONSOLE = None

_MD_BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_MD_ITALIC = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
_MD_CODE = re.compile(r"`([^`\n]+?)`")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")

ARROW = "→"
TICK = "✓"
CROSS = "✗"
FLAG = "⚑"
BULLET = "·"
MAX_VALUE = 58
"""Longest argument value shown before eliding. Keeps one call to one line."""

CONTEXT_LIMIT = 200_000
"""Sonnet's context. The whole-catalog comparison has to fit inside it, and does not."""

COUNT_MODEL = "claude-sonnet-4-5-20250929"
"""Model used only for counting tokens. No inference runs against it."""

DEFAULT_API_BASE = "https://api.anthropic.com"
"""Fallback when ANTHROPIC_BASE_URL is unset or empty."""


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


def _short(value: Any) -> str:
    """Render one argument value on a single line."""
    if isinstance(value, str):
        text = " ".join(value.split())
    elif isinstance(value, list):
        inner = ", ".join(_short(v) for v in value[:2])
        text = f"[{inner}{', …' if len(value) > 2 else ''}]"  # noqa: PLR2004
    elif isinstance(value, dict):
        text = (
            "{"
            + ", ".join(f"{k}: {_short(v)}" for k, v in list(value.items())[:2])
            + "}"
        )
    else:
        text = str(value)
    if len(text) > MAX_VALUE:
        text = text[: MAX_VALUE - 1].rstrip() + "…"
    return text


def _fmt_args(args: dict[str, Any]) -> str:
    """Render tool arguments readably rather than as a dict repr."""
    if not args:
        return ""
    return _dim("  ".join(f"{k}={_short(v)}" for k, v in args.items()))


def _tool_colour(name: str, meta: dict[str, str]) -> str:
    """Discovery tools and discovered tools should not look alike."""
    return _cyan(name) if name in meta else _green(name)


def _render_markdown(text: str) -> None:
    """Print the assistant's reply as rendered markdown.

    Replies come back as markdown — bold, inline code, bullet lists, the
    occasional table — and printing the source is the difference between a
    readable answer and a wall of asterisks. `rich` does it properly when the
    `examples` dependency group is installed; the fallback below covers the
    constructs a reply actually uses so the example never depends on it.
    """
    if _CONSOLE is not None:
        _CONSOLE.print(Markdown(text))
        return
    for raw in text.splitlines():
        line = raw
        heading = _MD_HEADING.match(line)
        if heading:
            print(f"  {_bold(heading.group(2))}")
            continue
        line = _MD_CODE.sub(lambda m: _cyan(m.group(1)), line)
        line = _MD_BOLD.sub(lambda m: _bold(m.group(1)), line)
        line = _MD_ITALIC.sub(lambda m: _c("3", m.group(1)), line)
        stripped = line.lstrip()
        if stripped.startswith(("- ", "* ")):
            indent = len(line) - len(stripped)
            print(f"  {' ' * indent}{_dim(BULLET)} {stripped[2:]}")
            continue
        print(f"  {line}" if line else "")


def _show_new_messages(messages: list[Any], seen: int, meta: dict[str, str]) -> int:
    """Print messages added since `seen`, and return the new count."""
    for message in messages[seen:]:
        if isinstance(message, AIMessage):
            text = _text_of(message).strip()
            if text:
                print()
                _render_markdown(text)
                print()
            for call in message.tool_calls:
                name = _tool_colour(call["name"], meta)
                print(f"  {_dim(ARROW)} {name} {_fmt_args(call.get('args') or {})}")
        elif isinstance(message, ToolMessage):
            _show_tool_result(message, meta)
    return len(messages)


def _shape(value: Any, depth: int = 0) -> str:
    """Describe a result's shape rather than printing it.

    A calendar day or an inbox page is thousands of characters of JSON. Truncated
    at 110 characters it shows the reader an opening brace and nothing useful,
    and spraying somebody's actual mail across the terminal is worse. So report
    structure and let the model's own summary carry the content.
    """
    if isinstance(value, dict):
        if depth > 1:
            return "{...}"
        items = list(value.items())[:3]
        inner = ", ".join(f"{k}: {_shape(v, depth + 1)}" for k, v in items)
        more = ", ..." if len(value) > 3 else ""  # noqa: PLR2004
        return "{" + inner + more + "}"
    if isinstance(value, list):
        if not value:
            return "[]"
        return f"[{len(value)} item{'' if len(value) == 1 else 's'}]"
    if isinstance(value, str):
        return f"{len(value)} chars" if len(value) > 40 else repr(value)  # noqa: PLR2004
    return type(value).__name__


def _summarise(content: str) -> str:
    """One-line summary of a tool result, structural where it can be."""
    text = content.strip()
    if text.startswith(("{", "[")):
        try:
            return _shape(json.loads(text))
        except (TypeError, ValueError):
            pass
    flat = " ".join(text.split())
    return flat[:96] + ("..." if len(flat) > 96 else "")  # noqa: PLR2004


def _promoted_names(content: str) -> list[str]:
    """Pull tool names out of a selection digest."""
    return [
        line.strip("- ").split("(")[0].split(" \u2014")[0].strip()
        for line in content.splitlines()
        if line.startswith("- ")
    ]


ERROR_WIDTH = 150
"""Error text shown before eliding. Generous on purpose — see `_error_line`."""

_ERROR_NOISE = re.compile(
    r"^(?:Error from \S+?: )?"  # we already print the tool name
    r"(?:\[[A-Z_]+\]\s*)?"  # [TOOL_RUNTIME_FATAL] and friends
    r"(?:\w*Error during execution of tool '[^']*':\s*)?"  # SDK boilerplate
    r"(?:\w*Error:\s*)?"
)

if TYPE_CHECKING:
    from anthropic.types import MessageParam, ToolParam
"""Prefixes that carry no information a reader of one line needs."""


def _error_line(name: str, content: str) -> str:
    """Reduce an error to the part a human can act on.

    Arcade errors lead with a code and SDK boilerplate and put the useful
    sentence third. Truncating from the front therefore shows only the noise: a
    real session displayed `[TOOL_RUNTIME_FATAL] ToolExecutionError during ` and
    hid `Spreadsheet not found: PLACEHOLDER`, plus a follow-up naming the exact
    tool that would fix it. The model saw all 674 characters and recovered; the
    person watching learned nothing.
    """
    body = content.strip()
    body = body.removeprefix(f"Error from {name}: ")
    first = next((line.strip() for line in body.splitlines() if line.strip()), "")
    first = _ERROR_NOISE.sub("", first, count=1).strip() or body[:ERROR_WIDTH]
    if len(first) > ERROR_WIDTH:
        first = first[: ERROR_WIDTH - 1].rstrip() + "…"
    return first


def _show_tool_result(message: ToolMessage, meta: dict[str, str]) -> None:
    """Summarise a tool result in one line.

    Select and search both answer with a bulleted list of tool names, but only
    select makes them callable. Keying off the *role* rather than "is this a
    meta-tool" keeps the display honest — it was reporting "10 now callable"
    for a browse that promoted nothing.
    """
    name = str(message.name or "")
    content = str(message.content)
    if message.status == "error":
        print(f"  {_red(CROSS)} {_dim(name)}  {_red(_error_line(name, content))}")
        return
    role = meta.get(name)
    if role in {"select", "search", "schema"}:
        names = _promoted_names(content)
        if names:
            shown = ", ".join(names[:3])
            extra = f" +{len(names) - 3}" if len(names) > 3 else ""  # noqa: PLR2004
            browsing = role == "search"
            verb = "found, not callable yet" if browsing else "now callable"
            tick = _dim(TICK) if browsing else _green(TICK)
            print(f"  {tick} {len(names)} {verb}  {_dim(shown + extra)}")
            return
    print(f"  {_green(TICK)} {_dim(name)}  {_dim(_summarise(content))}")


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
        print(_dim(f"  {others} non-Arcade interrupt(s) left unhandled"))
    if not pending:
        return None

    # Two tools from the same toolkit share one grant, so prompt once per URL
    # rather than once per tool.
    by_url: dict[str, list[Any]] = {}
    for item in pending:
        by_url.setdefault(str(item.value.get("auth_url") or ""), []).append(item)

    print()
    for url, group in by_url.items():
        names = sorted(
            {str(i.value.get("toolkit") or i.value.get("tool")) for i in group}
        )
        print(f"  {_yellow(FLAG)} {_bold(', '.join(names))} needs connecting")
        print(f"    {_cyan(url)}")
    try:
        input(_dim(f"    press enter when authorized  {BULLET}  ctrl-c to skip "))
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    return {item.id: "authorized" for item in pending}


SNAPSHOT = HERE.parents[1] / "scripts" / "token_cost_snapshot.json"
"""Measured token costs, written by scripts/measure_token_cost.py."""


def _load_snapshot() -> dict[str, Any] | None:
    """Read the measured token costs, if the snapshot has been generated."""
    if not SNAPSHOT.is_file():
        return None
    try:
        return json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_TOKEN_CACHE: dict[tuple[str, ...], int] = {}
"""Counted advertised-tool tokens, keyed by the exact set advertised."""


def _count_tool_tokens(defs: list[dict[str, Any]]) -> int | None:
    """Count what these tool definitions actually cost, via the token counter.

    `messages.count_tokens` is exact for Claude and runs no inference, so this is
    a measurement rather than an estimate. Cached by the advertised set, since a
    turn that discovers nothing new must not pay for a second identical count.
    """
    if not defs:
        return 0
    key = tuple(sorted(d["name"] for d in defs))
    if key in _TOKEN_CACHE:
        return _TOKEN_CACHE[key]
    try:
        from anthropic import Anthropic

        client = Anthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            # Pass this explicitly. The SDK reads ANTHROPIC_BASE_URL itself, and
            # an empty value — easy to produce with `ANTHROPIC_BASE_URL= cmd` to
            # bypass a proxy — becomes an empty base URL and every call fails.
            base_url=os.environ.get("ANTHROPIC_BASE_URL") or DEFAULT_API_BASE,
        )
        msgs: list[MessageParam] = [{"role": "user", "content": "x"}]
        floor = client.messages.count_tokens(model=COUNT_MODEL, messages=msgs)
        # `defs` are Anthropic-shaped tool dicts already; the cast only tells the
        # type checker that, since they are assembled from JSON rather than typed.
        full = client.messages.count_tokens(
            model=COUNT_MODEL, messages=msgs, tools=cast("list[ToolParam]", defs)
        )
    except Exception as exc:  # noqa: BLE001 - a cost readout must not break a turn
        # Say why. A figure that silently disappears is worse than no figure:
        # this exact path vanished for a whole session behind a bare `return`.
        print(_dim(f"    (token count unavailable: {type(exc).__name__})"))
        return None
    _TOKEN_CACHE[key] = full.input_tokens - floor.input_tokens
    return _TOKEN_CACHE[key]


def _advertised_defs(
    state: dict[str, Any], meta_defs: list[dict[str, Any]], window: int
) -> list[dict[str, Any]]:
    """The exact tool definitions this turn put in front of the model.

    `window` mirrors the middleware's promotion budget: state accumulates the
    whole catalog, but only the tail of `arcade_promoted` is advertised.
    """
    catalog = state.get("arcade_catalog") or {}
    promoted = (state.get("arcade_promoted") or [])[-window:]
    out = list(meta_defs)
    for name in promoted:
        entry = catalog.get(name)
        if not entry:
            continue
        out.append(
            {
                "name": str(entry.get("name") or name),
                "description": str(entry.get("description") or ""),
                "input_schema": entry.get("input_schema")
                or {"type": "object", "properties": {}},
            }
        )
    return out


def _show_savings(
    state: dict[str, Any],
    meta_defs: list[dict[str, Any]],
    snap: dict[str, Any] | None,
    window: int,
) -> None:
    """Report what this turn's tool surface cost against the whole catalog.

    The advertised side is counted, not estimated: the definitions below are the
    ones the middleware actually advertised. Only the whole-catalog side is an
    extrapolation, from the per-tool mean the measurement script sampled, and it
    is labelled as one.

    The comparison needs its caveat attached. Binding the whole catalog is not
    merely expensive — at the measured cost per definition it exceeds the
    model's context, so it cannot run. The saving is against a hypothetical.
    """
    if not snap:
        return
    per_tool = float(snap.get("tokens_per_tool") or 0)
    catalog_size = int(snap.get("catalog_size") or 0)
    if not per_tool or not catalog_size:
        return

    defs = _advertised_defs(state, meta_defs, window)
    sent = _count_tool_tokens(defs)
    if sent is None:
        return
    discovered = len(defs) - len(meta_defs)
    whole = int(catalog_size * per_tool)
    saved = whole - sent
    ratio = whole / sent if sent else 0
    plus = "+" if snap.get("catalog_capped") else ""

    print(
        f"  {_bold('saved')} {_green(_bold(format(saved, ',')))} "
        f"{_bold('tool tokens this call')}  {_dim(f'({ratio:,.0f}x fewer)')}"
    )
    print(
        _dim(
            f"    {sent:,} counted for {len(defs)} advertised tools "
            f"({len(meta_defs)} discovery + {discovered} promoted)"
        )
    )
    print(
        _dim(
            f"    vs ~{whole:,}{plus} for all {catalog_size:,}{plus} tools, which"
            f" exceeds the {CONTEXT_LIMIT:,} context and so was never bindable"
        )
    )


def _show_catalog(result: dict[str, Any], previous: int) -> int:
    """Report the catalog as a count by toolkit, and only when it grew."""
    catalog = result.get("arcade_catalog") or {}
    if len(catalog) <= previous:
        return previous
    toolkits: dict[str, int] = {}
    for entry in catalog.values():
        key = str(entry.get("toolkit") or "other")
        toolkits[key] = toolkits.get(key, 0) + 1
    summary = "  ".join(f"{name} {count}" for name, count in sorted(toolkits.items()))
    # One dim run, no nesting: an inner reset would end the dim early.
    print(_dim(f"\n  {len(catalog)} tools discovered  {BULLET}  {summary}"))
    return len(catalog)


@dataclass
class Session:
    """One REPL session: the agent plus what has already been rendered.

    `printed` and `known` exist so a turn only shows what is new — the message
    list and the catalog both accumulate across a thread.
    """

    agent: Any
    config: dict[str, Any]
    meta: dict[str, str]
    snapshot: dict[str, Any] | None = None
    meta_defs: list[dict[str, Any]] = field(default_factory=list)
    window: int = 16
    printed: int = 0
    known: int = 0
    turns: int = 0

    def turn(self, payload: Any) -> None:
        """Run one turn, resuming through as many auth pauses as it takes."""
        started = time.monotonic()
        while True:
            result = self.agent.invoke(payload, self.config)
            self.printed = _show_new_messages(
                result.get("messages") or [], self.printed, self.meta
            )
            resume = _handle_interrupts(result)
            if resume is None:
                self.known = _show_catalog(result, self.known)
                _show_savings(result, self.meta_defs, self.snapshot, self.window)
                print(_dim(f"  {time.monotonic() - started:.1f}s"))
                return
            # A map, not a bare value: several tools can be waiting at once.
            payload = Command(resume=resume)

    def ask(self, text: str, *, echo: bool = False) -> None:
        """Send one user message.

        `echo` repeats the prompt in the header, which the interactive loop does
        not need — the user just typed it — but a one-shot run does.
        """
        self.turns += 1
        _turn_header(self.turns, text if echo else None)
        self.turn({"messages": [HumanMessage(content=text)]})


def _rule(width: int = 0) -> str:
    """A horizontal rule sized to the terminal."""
    columns = width or min(shutil.get_terminal_size((78, 24)).columns, 78)
    return "─" * max(20, columns - 4)


def _turn_header(number: int, prompt: str | None = None) -> None:
    """Mark where one turn starts, so a long session stays scannable."""
    print()
    print(f"  {_dim(_rule())}")
    label = _bold(f"turn {number}")
    if prompt:
        flat = " ".join(prompt.split())
        shown = flat[:60] + ("…" if len(flat) > 60 else "")  # noqa: PLR2004
        print(f"  {label}  {_dim(BULLET)}  {_bold(shown)}")
    else:
        print(f"  {label}")
    print()


def _banner(meta: dict[str, str]) -> None:
    """Greet, and be explicit that the tool surface starts almost empty."""
    print()
    print(f"  {_bold('Personal assistant')}")
    print(
        _dim(f"  {len(meta)} discovery tools loaded  {BULLET}  no account access yet")
    )
    print(
        _dim(
            f"  ask for something and it finds what it needs  {BULLET}  ctrl-c to quit"
        )
    )
    print()


def main() -> int:
    """Run one prompt from argv, or an interactive session."""
    _load_env()
    missing = _require("ARCADE_API_KEY", "ANTHROPIC_API_KEY", "ARCADE_USER_ID")
    if missing:
        print(_red(f"  missing: {', '.join(missing)}") + _dim("  see .env.example"))
        if "ARCADE_USER_ID" in missing:
            print(
                _dim(
                    "  ARCADE_USER_ID is the account tools run as. Discovery works\n"
                    "  without it; every execute fails with `user_required`."
                )
            )
        return 1
    if not os.environ.get("ARCADE_BASE_URL"):
        print(
            _yellow("  ARCADE_BASE_URL is not set.")
            + _dim(
                " Tool select/search are staging-only, so a\n"
                "  production key will not find them. See .env.example."
            )
        )

    profile = load_profile(yaml.safe_load((HERE / "profile.yaml").read_text()))
    session = Session(
        agent=build_agent(),
        config={"configurable": {"thread_id": THREAD_ID}},
        meta={profile.name_of(role): role for role in TOOL_ROLES},
        meta_defs=[
            {
                "name": profile.tool(role).name,
                "description": profile.tool(role).description,
                "input_schema": profile.tool(role).input_schema,
            }
            for role in TOOL_ROLES
        ],
        window=profile.defaults.max_promoted,
        snapshot=_load_snapshot(),
    )

    one_shot = " ".join(sys.argv[1:]).strip()
    if one_shot:
        session.ask(one_shot, echo=True)
        return 0

    _banner(session.meta)
    while True:
        try:
            line = input(_bold("  you ") + _dim("> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in {"exit", "quit"}:
            return 0
        try:
            session.ask(line)
        except KeyboardInterrupt:
            print(_dim("\n  (interrupted)\n"))


if __name__ == "__main__":
    raise SystemExit(main())
