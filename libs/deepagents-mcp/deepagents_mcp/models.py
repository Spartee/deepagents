"""Pydantic models for MCP tool schemas and responses.

This module defines the data structures used for tool discovery,
schema representation, and execution results.
"""

from pydantic import BaseModel, Field


class ToolInfo(BaseModel):
    """Basic tool information from discovery.

    Contains minimal info needed to list available tools.
    """

    name: str = Field(description="Fully qualified tool name (e.g., GoogleCalendar.CreateEvent)")
    description: str = Field(default="", description="Brief description of what the tool does")
    server: str = Field(default="", description="The MCP server this tool belongs to")


class ToolSchema(BaseModel):
    """Complete tool schema in Anthropic format.

    Contains all information needed to call a tool, formatted
    for use with Anthropic's Claude API.
    """

    name: str = Field(description="Tool name")
    description: str = Field(default="", description="Tool description")
    input_schema: dict = Field(
        default_factory=dict,
        description="JSON Schema for the tool's input parameters",
    )


class DiscoverToolsResponse(BaseModel):
    """Response containing discovered tool names."""

    tools: list[str] = Field(
        default_factory=list,
        description="List of tool names",
    )
    servers_queried: list[str] = Field(
        default_factory=list,
        description="MCP servers that were queried",
    )
    count: int = Field(default=0, description="Total number of tools found")


class GetToolSchemasResponse(BaseModel):
    """Response containing tool schemas."""

    schemas: list[ToolSchema] = Field(
        default_factory=list,
        description="Anthropic-formatted tool schemas",
    )
    count: int = Field(default=0, description="Number of schemas returned")


class ToolExecutionResult(BaseModel):
    """Result from tool execution."""

    success: bool = Field(description="Whether execution succeeded")
    result: str | dict | list | None = Field(
        default=None,
        description="Execution result value",
    )
    error: str | None = Field(
        default=None,
        description="Error message if execution failed",
    )
    auth_required: bool = Field(
        default=False,
        description="Whether authorization is required",
    )
    auth_url: str | None = Field(
        default=None,
        description="OAuth URL if authorization is needed",
    )
