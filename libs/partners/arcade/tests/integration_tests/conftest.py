"""Load `.env` for integration tests.

Integration tests need real credentials, and keeping them in a gitignored
`.env` beside the package is friendlier than exporting them into every shell.
Loaded here rather than in the Makefile so a bare
`pytest tests/integration_tests` behaves the same as `make integration_test`.

Real environment variables always win, so `ARCADE_API_KEY=... pytest ...`
overrides the file without editing it.

Deliberately hand-rolled rather than pulling in `python-dotenv`: this is
test-only, the format we need is `KEY=value`, and a dependency that reads
secrets is one worth not adding.
"""

from __future__ import annotations

import os
from pathlib import Path

_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def _parse(text: str) -> dict[str, str]:
    """Parse a minimal `.env`: `KEY=value`, `#` comments, optional quotes.

    Args:
        text: File contents.

    Returns:
        The parsed variables, in file order.
    """
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        out[key] = value
    return out


def _load_env_file() -> None:
    """Populate `os.environ` from `.env`, never overwriting a real variable."""
    if not _ENV_FILE.is_file():
        return
    try:
        parsed = _parse(_ENV_FILE.read_text(encoding="utf-8"))
    except OSError:
        return
    for key, value in parsed.items():
        if value and key not in os.environ:
            os.environ[key] = value


_load_env_file()
