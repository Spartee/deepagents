"""Load `libs/partners/arcade/.env` for the examples in this directory.

The live examples need `ARCADE_API_KEY`, `ANTHROPIC_API_KEY`, and
`ARCADE_USER_ID`. Keeping them in one gitignored `.env` beside the package is
friendlier than exporting three variables into every shell — see `.env.example`.

Deliberately hand-rolled rather than pulling in `python-dotenv`: the examples
should not add a dependency the library itself does not have, and the file format
in play here is four `KEY=value` lines.

Two other copies of this exist, both deliberately: `tests/integration_tests/
conftest.py` (the test suite should not import from `examples/`) and
`personal_assistant/assistant.py` (a subdirectory, so importing this would mean
`sys.path` surgery in the one example people are most likely to copy). Twenty
duplicated lines beat either coupling.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
"""`libs/partners/arcade/.env` — gitignored, never committed."""


def load_env(path: Path | None = None) -> bool:
    """Populate `os.environ` from a `.env` file.

    A real environment variable always wins, so `ARCADE_USER_ID=other@example.com
    uv run python examples/live_agent.py` overrides the file rather than being
    silently ignored.

    Args:
        path: File to read. Defaults to `ENV_FILE`.

    Returns:
        Whether the file existed.
    """
    env_file = path or ENV_FILE
    if not env_file.is_file():
        return False
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip("\"'")
        if key and value and key not in os.environ:
            os.environ[key] = value
    return True


def missing(*names: str) -> list[str]:
    """Return whichever of `names` are absent or empty in the environment."""
    return [n for n in names if not os.environ.get(n)]
