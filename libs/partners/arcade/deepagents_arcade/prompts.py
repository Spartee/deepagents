"""System-prompt guidance for the Arcade discovery loop.

Adapted from Cade's `_TOOL_DISCOVERY` block, minus the rules that promotion
makes unnecessary. Cade must tell the model to route every call through
`UseTool`, to thread `query_id`, and to pass `@version` strings verbatim —
three of its five documented anti-patterns exist because the execution envelope
is unnatural. Promotion removes the envelope, so those rules go away.

What survives is the part that is genuinely about model behavior: how to phrase
a task, when to re-select, and not to claim a capability is missing without
checking.
"""

ARCADE_DISCOVERY_PROMPT = """\
## External tools (Arcade)

You reach external services — Slack, Gmail, GitHub, Google Calendar, Notion, \
Linear, Drive, and more — by discovering tools first. ALWAYS check the catalog \
before saying a capability is unavailable.

- **Have a task** → `arcade_select_tools(tasks=["<plain-English task>"])`. The \
selected tools become ordinary tools on your next turn; call them directly by \
name. This is the default path.
- **Browsing a domain** → `arcade_search_tools(query=...)` for names and \
descriptions only. It does not make tools callable. Do not chain search into \
select reflexively — select directly when you know the task.

Writing the task description:
- One task per workflow. Fold the sub-steps into a single description ("find \
the #eng channel id and post a status update"), don't fragment them.
- Multiple tasks only when they are genuinely unrelated — different service, \
different data, no shared context.

After selecting, call the tools by name like any other tool. `arcade_use_tool` \
is a fallback for when a tool has dropped off your tool list; \
`arcade_tool_schema(names=[...])` brings one back.

Re-select when the domain shifts or the first result missed. Tools discovered \
earlier in the conversation stay available — you don't need to rediscover them.

If a call returns a sign-in URL, give the URL to the user and wait. Do not \
retry until they confirm they've signed in.\
"""

__all__ = ["ARCADE_DISCOVERY_PROMPT"]
