"""Measure how often promotion invalidates the cacheable prompt prefix.

Anthropic's prompt cache keys on a prefix that includes the system message and
the tool definitions. Promotion mutates the tool list mid-conversation, so the
question is not *whether* it busts the cache but *how often*, and whether the
bytes it saves outweigh the busts.

This measures structure, not live cache-hit rates: it records the exact
(system_message, tools) pair sent on every model call and reports the prefix
size and when it changed. No API key required, so the numbers are reproducible.
A live run is still needed to confirm the provider behaves as the shape implies.

    uv run python scripts/measure_prefix_stability.py
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from deepagents_arcade import ArcadeMiddleware, SelectedTool, StaticProvider

if TYPE_CHECKING:
    from langchain_core.callbacks import CallbackManagerForLLMRun

CATALOG_SIZE = 60
TOOLKITS = ("Slack", "Gmail", "GoogleCalendar", "GitHub", "Notion", "Linear")
VERBS = ("Send", "List", "Create", "Update", "Delete", "Search", "Get", "Archive")
NOUNS = ("Message", "Item", "Event", "Record")


def _catalog() -> list[SelectedTool]:
    """Build a synthetic catalog roughly the size of a real gateway."""
    out: list[SelectedTool] = []
    for i in range(CATALOG_SIZE):
        toolkit = TOOLKITS[i % len(TOOLKITS)]
        verb = VERBS[(i // len(TOOLKITS)) % len(VERBS)]
        noun = NOUNS[i % len(NOUNS)]
        method = f"{verb}{noun}{i}"
        out.append(
            SelectedTool(
                fqn=f"{toolkit}.{method}@1.0.0",
                name=f"{toolkit}_{method}",
                description=(
                    f"{verb} a {noun.lower()} in {toolkit}. Operates on the "
                    f"authenticated user's account and returns the affected record."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "Resource id."},
                        "body": {"type": "string", "description": "Payload."},
                        "limit": {"type": "integer", "description": "Max results."},
                    },
                    "required": ["target"],
                },
                toolkit=toolkit,
            )
        )
    return out


CATALOG = _catalog()
HANDLERS = {t.fqn: (lambda _: {"ok": True}) for t in CATALOG}


class RecordingModel(BaseChatModel):
    """Replays a script while recording the cacheable prefix of each call."""

    script: Iterator[AIMessage]
    prefixes: list[dict[str, Any]] = []  # noqa: RUF012
    _bound: list[Any] = []  # noqa: RUF012

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> RecordingModel:
        self._bound = list(tools)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        system = messages[0].content if messages else ""
        tool_defs = []
        for t in self._bound:
            try:
                tool_defs.append(convert_to_openai_tool(t))
            except Exception:  # noqa: BLE001, S112
                continue
        self.prefixes.append(
            {
                "system_bytes": len(str(system)),
                "tools_bytes": len(json.dumps(tool_defs, sort_keys=True)),
                "tool_names": tuple(
                    d.get("function", {}).get("name", "") for d in tool_defs
                ),
                "fingerprint": json.dumps(
                    [str(system), tool_defs], sort_keys=True, default=str
                ),
            }
        )
        return ChatResult(generations=[ChatGeneration(message=next(self.script))])

    @property
    def _llm_type(self) -> str:
        return "recording"


def _select(tasks: list[str], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "arcade_select_tools",
                "args": {"tasks": tasks},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def _use(name: str, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": {"target": "x"},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def _script(selections: int, work_per_selection: int) -> list[AIMessage]:
    """One selection followed by N ordinary tool calls, repeated."""
    out: list[AIMessage] = []
    for s in range(selections):
        toolkit = TOOLKITS[s % len(TOOLKITS)]
        out.append(_select([f"{toolkit.lower()} send a message"], f"s{s}"))
        for w in range(work_per_selection):
            out.append(_use("arcade_search_tools", f"w{s}_{w}"))
    out.append(AIMessage(content="done."))
    return out


def _run(
    label: str, *, selections: int, work: int, max_promoted: int
) -> dict[str, Any]:
    model = RecordingModel(script=iter(_script(selections, work)))
    model.prefixes = []
    agent = create_deep_agent(
        model=model,
        middleware=[
            ArcadeMiddleware(
                provider=StaticProvider(CATALOG, HANDLERS),
                max_promoted=max_promoted,
            )
        ],
    )
    agent.invoke({"messages": [HumanMessage(content="do some work")]})
    return _summarize(label, model.prefixes)


def _run_all_bound(label: str, *, turns: int) -> dict[str, Any]:
    """Baseline: bind the whole catalog up front, no discovery."""
    tools = [
        StructuredTool(
            name=t.name,
            description=t.description,
            args_schema=t.input_schema,
            func=lambda **_: "ok",
        )
        for t in CATALOG
    ]
    script = [_use(CATALOG[i % len(CATALOG)].name, f"b{i}") for i in range(turns)]
    script.append(AIMessage(content="done."))
    model = RecordingModel(script=iter(script))
    model.prefixes = []
    agent = create_deep_agent(model=model, tools=tools)
    agent.invoke({"messages": [HumanMessage(content="do some work")]})
    return _summarize(label, model.prefixes)


def _summarize(label: str, prefixes: list[dict[str, Any]]) -> dict[str, Any]:
    if not prefixes:
        return {"label": label, "calls": 0}
    busts = sum(
        1
        for a, b in zip(prefixes, prefixes[1:], strict=False)
        if a["fingerprint"] != b["fingerprint"]
    )
    sizes = [p["system_bytes"] + p["tools_bytes"] for p in prefixes]
    reusable = len(prefixes) - 1 - busts
    return {
        "label": label,
        "calls": len(prefixes),
        "busts": busts,
        "reusable": reusable,
        "reuse_pct": (100 * reusable / (len(prefixes) - 1))
        if len(prefixes) > 1
        else 0.0,
        "first_bytes": sizes[0],
        "max_bytes": max(sizes),
        "mean_bytes": sum(sizes) // len(sizes),
    }


def _table(rows: list[dict[str, Any]]) -> None:
    head = f"{'configuration':<34}{'calls':>6}{'busts':>7}{'reuse':>8}{'first B':>9}{'peak B':>8}"
    print(head)
    print("-" * len(head))
    for r in rows:
        if not r.get("calls"):
            continue
        print(
            f"{r['label']:<34}{r['calls']:>6}{r['busts']:>7}"
            f"{r['reuse_pct']:>7.0f}%{r['first_bytes']:>9}{r['max_bytes']:>8}"
        )


def main() -> None:
    print(f"synthetic catalog: {CATALOG_SIZE} tools\n")

    rows = [
        _run("promotion, 1 sel + 8 calls", selections=1, work=8, max_promoted=16),
        _run("promotion, 3 sel + 3 calls", selections=3, work=3, max_promoted=16),
        _run("promotion, 3 sel, window=2", selections=3, work=3, max_promoted=2),
        _run("promotion, 6 sel + 1 call", selections=6, work=1, max_promoted=16),
        _run_all_bound("all 60 tools bound up front", turns=9),
    ]
    _table(rows)

    promo = rows[0]
    bound = rows[-1]
    print()
    print("Reading it:")
    print(
        f"  - The prefix changes only when a selection promotes something new.\n"
        f"    One selection in a 10-call conversation costs 1 bust and leaves\n"
        f"    {promo['reuse_pct']:.0f}% of transitions cacheable."
    )
    print(
        f"  - Binding the catalog up front never busts, but starts at\n"
        f"    {bound['first_bytes']} B of prefix versus {promo['first_bytes']} B for promotion\n"
        f"    — a {bound['first_bytes'] / max(promo['first_bytes'], 1):.1f}x larger prefix on every\n"
        f"    call, cached or not."
    )
    print(
        "  - A tight window is the pathological case: eviction rewrites the tool\n"
        "    list even when nothing new was discovered. Keep max_promoted well\n"
        "    above the number of tools a single task needs."
    )
    print(
        "\nStructural only. Live cache-hit rates need a real API run with\n"
        "prompt caching enabled; this bounds how often a bust is even possible."
    )


if __name__ == "__main__":
    main()
