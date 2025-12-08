"""CLI commands for MCP server management.

Provides commands to add, list, and remove MCP servers:
- deepagents mcp list
- deepagents mcp add <name> --url <url>
- deepagents mcp add <name> --command <cmd>
- deepagents mcp remove <name>
"""

import argparse
import shlex

from deepagents_cli.config import COLORS, console
from deepagents_cli.mcp_config import (
    CONFIG_PATH,
    MCPServer,
    get_config,
    reload_config,
)


def setup_mcp_parser(subparsers: argparse._SubParsersAction) -> None:
    """Set up the mcp subcommand parser.

    Args:
        subparsers: Parent subparsers to add mcp commands to.
    """
    mcp_parser = subparsers.add_parser("mcp", help="Manage MCP servers")
    mcp_parser.set_defaults(command="mcp")
    mcp_subparsers = mcp_parser.add_subparsers(dest="mcp_command", help="MCP command")

    # mcp list
    mcp_subparsers.add_parser("list", help="List configured MCP servers")

    # mcp add
    add_parser = mcp_subparsers.add_parser("add", help="Add an MCP server")
    add_parser.add_argument("name", help="Unique name for the server")
    add_parser.add_argument(
        "--url",
        help="URL for HTTP servers (e.g., http://localhost:9099)",
    )
    add_parser.add_argument(
        "--command",
        help="Command for stdio servers (e.g., 'python -m my_server')",
    )
    add_parser.add_argument(
        "--description",
        default="",
        help="Optional description of the server",
    )
    add_parser.add_argument(
        "--api-key",
        help="Optional API key for HTTP server authentication",
    )

    # mcp remove
    remove_parser = mcp_subparsers.add_parser("remove", help="Remove an MCP server")
    remove_parser.add_argument("name", help="Name of the server to remove")


def execute_mcp_command(args: argparse.Namespace) -> None:
    """Execute an MCP management command.

    Args:
        args: Parsed command line arguments.
    """
    if args.mcp_command == "list":
        _list_servers()
    elif args.mcp_command == "add":
        _add_server(args)
    elif args.mcp_command == "remove":
        _remove_server(args)
    else:
        console.print("[yellow]Usage: deepagents mcp <list|add|remove>[/yellow]")
        console.print("[dim]Run 'deepagents mcp --help' for more info.[/dim]")


def _list_servers() -> None:
    """List all configured MCP servers."""
    config = get_config()
    servers = config.all()

    if not servers:
        console.print("[yellow]No MCP servers configured.[/yellow]")
        console.print()
        console.print("[dim]Add a server with:[/dim]")
        console.print("  deepagents mcp add my-server --url http://localhost:9099")
        console.print("  deepagents mcp add local --command 'python -m my_server'")
        console.print()
        console.print("[dim]Or set ARCADE_API_KEY for the built-in arcade server.[/dim]")
        return

    console.print()
    console.print("[bold]Configured MCP Servers:[/bold]", style=COLORS["primary"])
    console.print()

    for server in servers:
        # Server name and type
        type_badge = f"[cyan]{server.server_type}[/cyan]"
        console.print(f"  • [bold]{server.name}[/bold] {type_badge}")

        # Connection info
        if server.server_type == "http" and server.url:
            console.print(f"    URL: {server.url}", style=COLORS["dim"])
        elif server.server_type == "stdio" and server.command:
            cmd_str = " ".join(server.command)
            console.print(f"    Command: {cmd_str}", style=COLORS["dim"])

        # Description
        if server.description:
            console.print(f"    {server.description}", style=COLORS["dim"])

        console.print()

    console.print(f"[dim]Config file: {CONFIG_PATH}[/dim]")
    console.print()


def _add_server(args: argparse.Namespace) -> None:
    """Add a new MCP server.

    Args:
        args: Parsed arguments with name, url/command, description, api_key.
    """
    name = args.name
    url = args.url
    command_str = args.command
    description = args.description or ""
    api_key = args.api_key

    # Validate: must have either url or command, not both
    if url and command_str:
        console.print("[red]Error: Specify either --url or --command, not both.[/red]")
        return

    if not url and not command_str:
        console.print("[red]Error: Must specify either --url or --command.[/red]")
        console.print()
        console.print("[dim]Examples:[/dim]")
        console.print("  deepagents mcp add my-api --url http://localhost:9099")
        console.print("  deepagents mcp add local --command 'python -m my_server'")
        return

    # Determine server type and create MCPServer
    if url:
        server = MCPServer(
            name=name,
            server_type="http",
            url=url,
            description=description,
            api_key=api_key,
        )
    else:
        # Parse command string into list
        command = shlex.split(command_str)
        server = MCPServer(
            name=name,
            server_type="stdio",
            command=command,
            description=description,
        )

    # Check if server already exists
    config = get_config()
    existing = config.get(name)

    if existing:
        console.print(f"[yellow]Replacing existing server '{name}'[/yellow]")

    # Add and save
    config.add(server)
    config.save()
    reload_config()

    console.print()
    console.print(f"[green]✓ Added MCP server '{name}'[/green]")

    if url:
        console.print(f"  Type: http")
        console.print(f"  URL: {url}")
    else:
        console.print(f"  Type: stdio")
        console.print(f"  Command: {command_str}")

    console.print()


def _remove_server(args: argparse.Namespace) -> None:
    """Remove an MCP server.

    Args:
        args: Parsed arguments with server name.
    """
    name = args.name
    config = get_config()

    # Check if server exists
    server = config.get(name)
    if not server:
        console.print(f"[red]Error: Server '{name}' not found.[/red]")
        return

    # Try to remove
    if not config.remove(name):
        console.print(f"[red]Error: Cannot remove built-in server '{name}'.[/red]")
        console.print("[dim]Built-in servers are configured via environment variables.[/dim]")
        return

    config.save()
    reload_config()

    console.print()
    console.print(f"[green]✓ Removed MCP server '{name}'[/green]")
    console.print()

