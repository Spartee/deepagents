"""Arcade tool discovery for Deep Agents.

Exposes the Arcade catalog to an agent through a small set of meta-tools rather
than a large static tool list. `arcade_select_tools` turns a plain-English task
into concrete tools, which then appear as first-class tool definitions on the
next model call.

Example:
    ```python
    from deepagents import create_deep_agent
    from deepagents_arcade import ArcadeMiddleware, EngineProvider

    agent = create_deep_agent(
        model="claude-sonnet-5",
        middleware=[ArcadeMiddleware(provider=EngineProvider())],
    )
    ```
"""

from deepagents_arcade._schema import SelectedTool, SelectedToolDict, parse_tools
from deepagents_arcade._version import __version__
from deepagents_arcade.middleware import ArcadeMiddleware, ArcadeState
from deepagents_arcade.prompts import ARCADE_DISCOVERY_PROMPT
from deepagents_arcade.provider import (
    ArcadeProvider,
    EngineProvider,
    StaticProvider,
    ToolExecution,
)

__all__ = [
    "ARCADE_DISCOVERY_PROMPT",
    "ArcadeMiddleware",
    "ArcadeProvider",
    "ArcadeState",
    "EngineProvider",
    "SelectedTool",
    "SelectedToolDict",
    "StaticProvider",
    "ToolExecution",
    "__version__",
    "parse_tools",
]
