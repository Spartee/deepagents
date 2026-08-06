"""What promotion actually costs, in billed-equivalent input tokens.

Answers "how many tokens does selection save?" without the two mistakes that
make most such answers wrong.

**Mistake one: comparing against a baseline that cannot run.** At the measured
cost per Arcade tool definition, a few hundred tools exhausts the model's whole
context. "Saved versus binding all 3,000" is not a number, it is a category
error, and this script refuses to report one — it prints IMPOSSIBLE instead.

**Mistake two: counting raw tokens.** A static tool list is written to the prompt
cache once and read at a fraction of the price thereafter. Promotion mutates the
tool list, which busts that cache. Counting raw input tokens flatters promotion
and slanders the static approach. So everything here is in *billed-equivalent*
tokens: a cache write costs more than fresh input, a cache read costs far less.

Token counts come from `client.messages.count_tokens`, which is exact for Claude
and does not run inference. Catalog and selection data come from a live Engine
once, then cache to `--snapshot` so later runs are offline and reproducible.

    uv run python scripts/measure_token_cost.py
    uv run python scripts/measure_token_cost.py --calls 20 --selections 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from anthropic.types import MessageParam

HERE = Path(__file__).resolve().parent
_ENV_LOADER = HERE.parent / "tests" / "integration_tests"
sys.path.insert(0, str(_ENV_LOADER))
"""`--refresh` needs the same `.env` the integration tests use. Importing that
conftest is the least-duplicated way to get it; the path insertion above is why
the import inside `measure` resolves at all."""

CACHE_WRITE_MULTIPLIER = 1.25
"""A cache write bills above plain input. Anthropic's published ratio."""

CACHE_READ_MULTIPLIER = 0.10
"""A cache read bills far below plain input."""

CONTEXT_LIMIT = 200_000
"""Sonnet's standard context. The bind-everything baseline has to fit in this."""

SAMPLE_TOOLS = 300
BATCH = 50
DEFAULT_SNAPSHOT = HERE / "token_cost_snapshot.json"


@dataclass(frozen=True)
class Measured:
    """Exact token costs, from the token counter."""

    tokens_per_tool: float
    tokens_per_tool_low: float
    tokens_per_tool_high: float
    catalog_size: int
    meta_tools: int
    discovery_prompt: int
    promoted_sample: int
    promoted_count: int
    digest: int
    catalog_capped: bool = False

    @property
    def fixed_overhead(self) -> int:
        """Tokens promotion adds to every single call, discovered or not."""
        return self.meta_tools + self.discovery_prompt

    @property
    def tokens_per_promoted_tool(self) -> float:
        """Real selections skew larger than the catalog mean, so measure them."""
        if not self.promoted_count:
            return self.tokens_per_tool
        return self.promoted_sample / self.promoted_count


def _billed(*, fresh: int = 0, written: int = 0, read: int = 0) -> float:
    """Convert a token mix into billed-equivalent input tokens."""
    return fresh + written * CACHE_WRITE_MULTIPLIER + read * CACHE_READ_MULTIPLIER


def _static_cost(prefix_tokens: int, calls: int) -> float:
    """Cost of a tool list that never changes: one write, then reads."""
    if calls <= 0:
        return 0.0
    return _billed(written=prefix_tokens, read=prefix_tokens * (calls - 1))


def _promotion_cost(
    m: Measured, calls: int, selections: int, max_promoted: int = 16
) -> float:
    """Cost of a promoted tool list that grows on each selection.

    Each selection rewrites the cacheable prefix, so the conversation splits into
    segments: one write per segment, then reads within it. The `calls` figure
    already includes the selection turns, so the extra round trip a selection
    costs is counted there rather than added again here.

    The promoted set does not grow without bound — `max_promoted` evicts the
    oldest, so the prefix plateaus. An earlier version of this model omitted the
    cap and reported a frequent-selection penalty several times too large.
    """
    if calls <= 0:
        return 0.0
    segments = max(1, selections + 1)
    per_segment = max(1, calls // segments)
    total = 0.0
    promoted = 0
    for segment in range(segments):
        prefix = int(m.fixed_overhead + promoted * m.tokens_per_promoted_tool)
        length = (
            per_segment
            if segment < segments - 1
            else calls - per_segment * (segments - 1)
        )
        total += _billed(written=prefix, read=prefix * max(0, length - 1))
        promoted = min(max_promoted, promoted + m.promoted_count)
    total += _billed(fresh=m.digest * selections)
    return total


def measure(snapshot: Path, *, refresh: bool) -> Measured:
    """Measure token costs, using a cached snapshot when one exists."""
    if snapshot.is_file() and not refresh:
        return Measured(**json.loads(snapshot.read_text()))

    import os

    import conftest  # noqa: F401  # ty: ignore[unresolved-import]  # loads .env
    from anthropic import Anthropic
    from arcadepy import Arcade
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from deepagents_arcade import (
        ArcadeMiddleware,
        EngineProvider,
        StaticProvider,
        load_profile,
    )

    model = os.environ.get("COUNT_TOKENS_MODEL", "claude-sonnet-4-5-20250929")
    an = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    arc = Arcade(
        api_key=os.environ["ARCADE_API_KEY"],
        base_url=os.environ.get("ARCADE_BASE_URL"),
    )
    msgs: list[MessageParam] = [{"role": "user", "content": "hi"}]
    floor = an.messages.count_tokens(model=model, messages=msgs).input_tokens

    def count(tools: Any = None, system: str | None = None) -> int:
        kwargs: dict[str, Any] = {"model": model, "messages": msgs}
        if tools:
            kwargs["tools"] = tools
        if system:
            kwargs["system"] = system
        return an.messages.count_tokens(**kwargs).input_tokens - floor

    def as_anthropic(tool: Any) -> dict[str, Any]:
        fn = convert_to_openai_tool(tool)["function"]
        return {
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        }

    print("fetching catalog…", flush=True)
    defs: list[Any] = []
    for entry in arc.tools.formatted.list(format="anthropic", limit=100):
        defs.append(entry)
        if len(defs) >= SAMPLE_TOOLS:
            break
    catalog_size, catalog_capped = _catalog_size(arc)

    per_tool = [
        count(tools=defs[i : i + BATCH]) / len(defs[i : i + BATCH])
        for i in range(0, len(defs), BATCH)
        if defs[i : i + BATCH]
    ]

    profile = load_profile()
    middleware = ArcadeMiddleware(provider=StaticProvider([]), profile=profile)
    meta = [as_anthropic(t) for t in middleware.tools]

    print("running one real selection…", flush=True)
    selected = EngineProvider().select(
        ["post a status update in the eng slack channel"], limit=5
    )
    state = {
        "arcade_catalog": {t.name: t.to_dict() for t in selected},
        "arcade_promoted": [t.name for t in selected],
    }
    promoted = [as_anthropic(t) for t in middleware._promoted_tools(state)]  # noqa: SLF001

    result = Measured(
        tokens_per_tool=statistics.mean(per_tool),
        tokens_per_tool_low=min(per_tool),
        tokens_per_tool_high=max(per_tool),
        catalog_size=catalog_size,
        catalog_capped=catalog_capped,
        meta_tools=count(tools=meta),
        discovery_prompt=count(system=profile.system_prompt),
        promoted_sample=count(tools=promoted) if promoted else 0,
        promoted_count=len(promoted),
        digest=count(system=middleware._digest(selected)),  # noqa: SLF001
    )
    snapshot.write_text(json.dumps(result.__dict__, indent=2))
    return result


def _catalog_size(arc: Any, cap: int = 5000) -> tuple[int, bool]:
    """Count the catalog, stopping at `cap` so this cannot run away.

    Returns:
        The count, and whether the cap was hit — a capped count is a lower
        bound, and reporting it as exact would understate the catalog.
    """
    seen = 0
    for _ in arc.tools.list(limit=250):
        seen += 1
        if seen >= cap:
            return seen, True
    return seen, False


def _report(
    m: Measured, calls: int, selections: int, curated: int, max_promoted: int
) -> None:
    print()
    print("=" * 74)
    print("MEASURED (exact, via messages.count_tokens)")
    print("=" * 74)
    at_least = "+" if m.catalog_capped else " "
    print(f"  catalog                     {m.catalog_size:>10,}{at_least} tools")
    print(
        f"  per tool definition         {m.tokens_per_tool:>10,.0f} tokens "
        f"({m.tokens_per_tool_low:.0f}-{m.tokens_per_tool_high:.0f})"
    )
    print(f"  4 meta-tools                {m.meta_tools:>10,} tokens")
    print(f"  discovery prompt            {m.discovery_prompt:>10,} tokens")
    print(f"  fixed overhead per call     {m.fixed_overhead:>10,} tokens")
    print(
        f"  {m.promoted_count} promoted (real selection)   "
        f"{m.promoted_sample:>10,} tokens "
        f"({m.tokens_per_promoted_tool:.0f}/tool)"
    )
    print(f"  select digest               {m.digest:>10,} tokens")

    print()
    print("=" * 74)
    print("CAN THE STATIC BASELINE EVEN RUN?")
    print("=" * 74)
    ceiling = int(CONTEXT_LIMIT / m.tokens_per_tool)
    print(f"  context limit               {CONTEXT_LIMIT:>10,} tokens")
    print(
        f"  most tools that fit         {ceiling:>10,}  (leaving nothing for the chat)"
    )
    for n in (curated, 500, 1000, m.catalog_size):  # last is a lower bound if capped
        cost = int(n * m.tokens_per_tool)
        verdict = "ok" if cost < CONTEXT_LIMIT else "IMPOSSIBLE — exceeds context"
        print(f"  bind {n:>5,} tools           {cost:>10,} tokens   {verdict}")

    print()
    print("=" * 74)
    print(f"BILLED-EQUIVALENT COST — {calls} calls, {selections} selection(s)")
    print("=" * 74)
    curated_prefix = int(curated * m.tokens_per_tool)
    curated_cost = _static_cost(curated_prefix, calls)
    promo_cost = _promotion_cost(m, calls, selections, max_promoted)
    full_prefix = int(m.catalog_size * m.tokens_per_tool)

    print(
        f"  bind all {m.catalog_size:,}{at_least}             IMPOSSIBLE "
        f"({full_prefix:,}{at_least} tokens)"
    )
    print(f"  curated {curated} tools           {curated_cost:>12,.0f}")
    print(f"  promotion                   {promo_cost:>12,.0f}")
    delta = curated_cost - promo_cost
    pct = (delta / curated_cost * 100) if curated_cost else 0.0
    verb = "cheaper" if delta > 0 else "more expensive"
    print(
        f"  promotion is                {abs(delta):>12,.0f} tokens {verb} ({abs(pct):.0f}%)"
    )

    print()
    print("  Break-even against the curated baseline:")
    for n in (5, 10, 20, 40, 80):
        c = _static_cost(int(n * m.tokens_per_tool), calls)
        p = promo_cost
        mark = "promotion wins" if p < c else "curated wins"
        print(f"    {n:>3} curated tools -> {mark}")

    print()
    print("What this is not: a claim about task success. Tool-selection accuracy")
    print("degrades as a bound catalog grows, so a large static list is not the")
    print("same agent with more tokens. The only comparison that settles it is")
    print("cost per *successful* task over a fixed task set.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calls", type=int, default=10, help="model calls per conversation"
    )
    parser.add_argument("--selections", type=int, default=1, help="discovery events")
    parser.add_argument(
        "--curated", type=int, default=40, help="hand-picked baseline size"
    )
    parser.add_argument(
        "--max-promoted", type=int, default=16, help="promotion window size"
    )
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument(
        "--refresh", action="store_true", help="re-measure against the Engine"
    )
    args = parser.parse_args()

    try:
        measured = measure(args.snapshot, refresh=args.refresh)
    except KeyError as exc:
        print(f"Missing environment variable: {exc}. See .env.example.")
        return 1
    _report(measured, args.calls, args.selections, args.curated, args.max_promoted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
