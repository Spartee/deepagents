"""MCP server configuration for deepagents-cli.

Manages MCP servers from two sources:
1. Built-in "arcade" server (when ARCADE_API_KEY is set)
2. Custom servers from ~/.deepagents/mcp_servers.json

Config file format:
    {
        "servers": [
            {
                "name": "my-api",
                "type": "http",
                "url": "http://localhost:9099",
                "description": "My custom API",
                "api_key": "optional-key"
            },
            {
                "name": "local-tools",
                "type": "stdio",
                "command": ["python", "-m", "my_server"],
                "description": "Local tool server",
                "env": {"MY_VAR": "value"}
            }
        ]
    }

Server types:
- http: Remote server accessed via HTTP requests
- stdio: Local server spawned as subprocess, communicates via stdin/stdout
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from deepagents_cli.config import settings

# Name of the built-in arcade server
ARCADE_SERVER_NAME = "arcade"

# Path to user's MCP server configuration file
CONFIG_PATH = Path.home() / ".deepagents" / "mcp_servers.json"


@dataclass
class MCPServer:
    """Configuration for a single MCP server.

    Attributes:
        name: Unique identifier for the server.
        server_type: Either "http" for remote or "stdio" for local subprocess.
        description: Human-readable description of the server's purpose.
        url: Base URL for HTTP servers (required if type is "http").
        command: Command to start stdio servers (required if type is "stdio").
        env: Environment variables to pass to stdio servers.
        api_key: Optional API key for HTTP server authentication.
    """

    name: str
    server_type: Literal["http", "stdio"]
    description: str = ""
    url: str | None = None
    command: list[str] | None = None
    env: dict[str, str] | None = None
    api_key: str | None = None

    def __post_init__(self) -> None:
        """Validate server configuration after initialization."""
        if self.server_type == "http" and not self.url:
            msg = f"HTTP server '{self.name}' requires url"
            raise ValueError(msg)
        if self.server_type == "stdio" and not self.command:
            msg = f"Stdio server '{self.name}' requires command"
            raise ValueError(msg)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation suitable for saving to config file.
        """
        data: dict = {"name": self.name, "type": self.server_type}
        if self.description:
            data["description"] = self.description
        if self.url:
            data["url"] = self.url
        if self.command:
            data["command"] = self.command
        if self.env:
            data["env"] = self.env
        if self.api_key:
            data["api_key"] = self.api_key
        return data


@dataclass
class MCPConfig:
    """MCP server configuration manager.

    Manages a collection of MCP servers, distinguishing between
    built-in servers (like arcade) and user-configured custom servers.

    Attributes:
        servers: List of configured MCP servers.
    """

    servers: list[MCPServer] = field(default_factory=list)
    _builtin_names: set = field(default_factory=set)

    def get(self, name: str) -> MCPServer | None:
        """Get a server by name.

        Args:
            name: Server name to look up.

        Returns:
            MCPServer if found, None otherwise.
        """
        return next((s for s in self.servers if s.name == name), None)

    def all(self) -> list[MCPServer]:
        """Get all configured servers.

        Returns:
            List of all MCPServer instances.
        """
        return self.servers

    def add(self, server: MCPServer, *, builtin: bool = False) -> None:
        """Add or replace a server.

        If a server with the same name exists, it is replaced.

        Args:
            server: Server configuration to add.
            builtin: If True, marks server as built-in (cannot be removed).
        """
        self.servers = [s for s in self.servers if s.name != server.name]
        self.servers.append(server)
        if builtin:
            self._builtin_names.add(server.name)

    def remove(self, name: str) -> bool:
        """Remove a server by name.

        Built-in servers cannot be removed.

        Args:
            name: Server name to remove.

        Returns:
            True if the server was removed, False otherwise.
        """
        if name in self._builtin_names:
            return False
        original_count = len(self.servers)
        self.servers = [s for s in self.servers if s.name != name]
        return len(self.servers) < original_count

    def save(self) -> None:
        """Save custom servers to the config file.

        Only saves non-builtin servers. Creates the config directory
        if it doesn't exist.
        """
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)

        custom_servers = [
            s.to_dict() for s in self.servers if s.name not in self._builtin_names
        ]

        with CONFIG_PATH.open("w") as f:
            json.dump({"servers": custom_servers}, f, indent=2)

    def names(self) -> list[str]:
        """Get list of all server names.

        Returns:
            List of server name strings.
        """
        return [s.name for s in self.servers]


def _create_arcade_server() -> MCPServer | None:
    """Create the built-in arcade server if ARCADE_API_KEY is set.

    Uses stdio transport for MCP communication. Each tool call creates
    a fresh server connection due to async event loop constraints.

    Returns:
        MCPServer for arcade, or None if not configured.
    """
    if not settings.has_arcade:
        return None

    toolkits = (
        ", ".join(settings.arcade_toolkits)
        if settings.arcade_toolkits
        else "various services"
    )

    env = {}
    if settings.arcade_api_key:
        env["ARCADE_API_KEY"] = settings.arcade_api_key
    if settings.arcade_user_id:
        env["ARCADE_USER_ID"] = settings.arcade_user_id
    if settings.arcade_toolkits:
        env["ARCADE_TOOLKITS"] = ",".join(settings.arcade_toolkits)
    # Suppress all server logging for cleaner output
    # Using CRITICAL to suppress INFO messages from arcade_mcp_server
    env["LOGURU_LEVEL"] = "CRITICAL"

    return MCPServer(
        name=ARCADE_SERVER_NAME,
        server_type="stdio",
        description=f"Arcade AI tools for {toolkits}",
        command=[sys.executable, "-m", "deepagents_mcp.server", "stdio"],
        env=env,
    )


def load_config() -> MCPConfig:
    """Load MCP configuration from environment and config file.

    Loads the built-in arcade server first (if configured), then
    loads any custom servers from ~/.deepagents/mcp_servers.json.

    Returns:
        MCPConfig with all available servers.
    """
    config = MCPConfig()

    # Add arcade server if configured (as builtin)
    arcade = _create_arcade_server()
    if arcade:
        config.add(arcade, builtin=True)

    # Load custom servers from config file
    if CONFIG_PATH.exists():
        try:
            with CONFIG_PATH.open() as f:
                data = json.load(f)
            for s in data.get("servers", []):
                try:
                    config.add(
                        MCPServer(
                            name=s["name"],
                            server_type=s.get("type", "http"),
                            description=s.get("description", ""),
                            url=s.get("url"),
                            command=s.get("command"),
                            env=s.get("env"),
                            api_key=s.get("api_key"),
                        )
                    )
                except (KeyError, ValueError):
                    # Skip invalid server configurations
                    continue
        except (json.JSONDecodeError, OSError):
            # Ignore config file errors
            pass

    return config


# Global config instance (lazy loaded)
_config: MCPConfig | None = None


def get_config() -> MCPConfig:
    """Get the global MCP configuration.

    Lazy-loads the configuration on first call.

    Returns:
        The global MCPConfig instance.
    """
    global _config  # noqa: PLW0603
    if _config is None:
        _config = load_config()
    return _config


def reload_config() -> MCPConfig:
    """Reload configuration from disk.

    Call this after modifying the config file to pick up changes.

    Returns:
        The reloaded MCPConfig instance.
    """
    global _config  # noqa: PLW0603
    _config = load_config()
    return _config
