# Personal assistant

An assistant that boots with **no** access to your calendar, mail, or Slack, and
acquires it as it needs it.

```bash
# from libs/partners/arcade
uv run python examples/personal_assistant/assistant.py
uv run python examples/personal_assistant/assistant.py "what's on my calendar today?"
```

Needs `ARCADE_API_KEY`, `ARCADE_BASE_URL`, and `ANTHROPIC_API_KEY` in
`libs/partners/arcade/.env` — see `.env.example`. Tool select/search are
staging-only, so `ARCADE_BASE_URL` matters.

## What a real run looks like

```
  ──────────────────────────────────────────────────────────────────────
  turn 2  ·  find the slack posting tool, list its required params

  → arcade_select_tools  tasks=[Post a message to a Slack channel]
  ✓ 4 now callable  Slack_SendMessage, SlackApi_SendSlackMessage +2

  Slack_SendMessage

   • message (the content of the message to send)
   • Also requires exactly one of: channel_name, conversation_id, or a
     combination of user_ids/usernames/emails to identify the destination

  Sends a message to a Slack channel, DM, or multi-person conversation.

  4 tools discovered  ·  Slack 1  SlackApi 3
  saved 1,507,455 tool tokens this call  (352x fewer)
    4,294 advertised  vs  1,511,749+ for the whole catalog of 5,000+ tools
    the whole catalog needs 1,511k tokens; the context holds 200k, so it was never bindable
  5.6s
```

Each turn opens with a rule and a bold header, so a long session stays scannable.
One-shot runs echo the prompt in the header; the interactive loop does not, since
you just typed it.

Cyan is the fixed discovery surface, green is a tool that only exists because it
was just selected. That distinction is the point of the integration, so the
output makes it visible at a glance.

### Replies render as markdown

Replies come back as markdown — bold, inline code, bullet lists, sometimes a
table — and printing the source is the difference between a readable answer and a
wall of asterisks. `rich` handles it when the `examples` dependency group is
installed:

```bash
uv sync --group examples
```

Without it the example falls back to a small renderer covering the constructs a
reply actually uses, so nothing is required to run it.

### Errors show the part you can act on

Arcade errors lead with a code and SDK boilerplate and put the useful sentence
third, so truncating from the front shows only noise. A real session displayed

```
✗ GoogleSheets_CreateOrEditSpreadsheet Error from GoogleSheets_CreateOrEditSpread…
```

and hid both `Spreadsheet not found: PLACEHOLDER` and a follow-up naming the exact
tool that would have fixed it. The model saw all 674 characters and recovered on
its third attempt; the person watching learned nothing. Now:

```
✗ GoogleSheets_CreateOrEditSpreadsheet  Spreadsheet not found: PLACEHOLDER
```

### Tool results are summarised structurally

`{events: [3 items], nextPageToken: 'abc'}`, not the first 110 characters of a
JSON blob. A calendar day is thousands of characters; truncating shows an opening
brace and nothing useful, and spraying somebody's actual mail across their
terminal is worse. The model's own reply carries the content.

### The savings line

The saving leads, in bold, because it is the result. The two dim lines under it are
supporting evidence. Figures come from `scripts/measure_token_cost.py`, so they are
measured rather than estimated — only the arithmetic happens in the example. The
line is suppressed on a turn that discovered nothing, since "saved 1,043x" on a
conversational reply is noise dressed as a result.

The caveat matters as much as the number. Binding the whole catalog is not
merely expensive: at 302 tokens per definition it exceeds the model's context, so
it cannot run at all. The "352x saving" is therefore against a hypothetical, and
the output says so rather than implying anyone could have shipped the
alternative. For a comparison against a baseline that *can* run — a curated
subset — see `scripts/measure_token_cost.py --curated 100`, which also shows the
cases where selection **loses**.

Colour applies only to a real tty and honours `NO_COLOR`, so piping to a file or
a log gives clean text.

## The pieces

| File | Role |
|---|---|
| `assistant.py` | Agent assembly, a `Session` REPL, and the sign-in pause |
| `profile.yaml` | Discovery-profile overlay — tone and budget, no renames |
| `workspace/AGENTS.md` | Standing memory: who you are, how you want things done |
| `workspace/skills/daily-brief/SKILL.md` | A procedure that names no tools |
| `workspace/notes/` | Where the assistant writes drafts |

### Discovery is the only way in

`ArcadeMiddleware` gives the model four meta-tools. Concrete tools arrive by
promotion — after `arcade_select_tools`, they are ordinary tools with their real
schemas, called by name. The system prompt leans on this explicitly: *don't tell
Sam you lack access to something you haven't tried selecting for.*

### The skill names no tools

`daily-brief/SKILL.md` says "discover a calendar-listing tool", never
`GoogleCalendar_ListEvents`. So the skill keeps working when the catalog changes,
when a gateway exposes Outlook instead of Google, or when a toolkit is renamed.
That is the payoff of writing procedures against capabilities instead of names.

### The host owns authorization, not the model

`auth_mode="interrupt"` means an unconnected account raises a LangGraph
`interrupt`. `assistant.py` catches it, prints the sign-in URL, waits for you,
and resumes with `Command(resume=...)`:

```
GoogleCalendar needs to be connected.
  Open: https://arcade.dev/auth/…
  Press enter once you've authorized (or ctrl-c to skip):
```

The alternative — `auth_mode="message"`, the default — hands the URL to the model
and trusts it to relay and wait. Fine for a server, worse for a CLI. Interrupt
mode requires a checkpointer, which is why it isn't the default.

`_run_turn` loops on this, so a request needing several grants in sequence
completes after each one.

**Several at once is the normal case.** A model routinely asks two services the
same question in one turn — "check Google and Outlook for tomorrow" — and each
unauthorized tool raises its own interrupt. LangGraph then rejects a bare
`Command(resume=value)`:

```
RuntimeError: When there are multiple pending interrupts, you must specify the
interrupt id when resuming.
```

So `_handle_interrupts` collects every pending pause, groups them by sign-in URL
(two tools from one toolkit share a grant, so they prompt once), and resumes with
a map keyed by interrupt id:

```python
payload = Command(resume={item.id: "authorized" for item in pending})
```

Interrupts that aren't Arcade authorization are reported and left alone rather
than resumed blindly — this example is not a general human-in-the-loop host.

### The profile overlay is small on purpose

It sets `max_promoted: 12` and `select_limit: 4`, because a brief legitimately
needs calendar, mail, and chat schemas at once, and rewrites the prompt to add
one rule the bundled profile has no opinion about: reads are free, writes get
confirmed first. It inherits every tool name, argument schema, and other template
from the bundled profile.

### Memory and the filesystem

`FilesystemBackend(root_dir=workspace/)` means `/AGENTS.md` and `/skills` are
real files you can edit between runs — no rebuild. `AGENTS.md` is loaded into the
system prompt at startup, so standing preferences ("the team channel means #eng")
don't need repeating.

`InMemorySaver` keeps the thread alive across REPL turns, so the discovered
catalog persists — ask about calendar, then about mail, and the calendar tools
are still callable. Swap in a persistent checkpointer to keep it across restarts.

## Adapting it

- **Different persona** — edit `SYSTEM_PROMPT` and `workspace/AGENTS.md`.
- **More procedures** — drop another directory under `workspace/skills/`.
- **Scope the tools** — set `ARCADE_GATEWAY_ID` to restrict selection to one
  gateway's catalog.
- **Run it as a service** — drop `auth_mode="interrupt"` back to the default,
  swap `FilesystemBackend` for `StateBackend`, and use a real checkpointer.
  `FilesystemBackend` gives the agent direct disk access and suits a local CLI,
  not a web server.
