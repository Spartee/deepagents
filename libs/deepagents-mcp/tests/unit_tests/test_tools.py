"""Unit tests for deepagents-mcp tools."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deepagents_mcp.cache import ToolSchemaCache
from deepagents_mcp.models import (
    DiscoverToolsResponse,
    ToolExecutionResult,
    ToolInfo,
    ToolSchema,
)


class TestToolSchemaCache:
    """Tests for the ToolSchemaCache class."""

    def test_cache_initialization(self):
        """Test cache initializes with correct defaults."""
        cache = ToolSchemaCache()
        assert cache.size == 0
        assert cache.schema_count == 0
        assert cache.tools_count == 0

    def test_cache_set_and_get_schema(self):
        """Test setting and getting a schema from cache."""
        cache = ToolSchemaCache()
        schema = ToolSchema(
            name="GoogleCalendar.CreateEvent",
            description="Create a calendar event",
            input_schema={"type": "object", "properties": {}},
        )

        cache.set_schema("user1", "GoogleCalendar.CreateEvent", schema)
        assert cache.schema_count == 1

        retrieved = cache.get_schema("user1", "GoogleCalendar.CreateEvent")
        assert retrieved is not None
        assert retrieved.name == "GoogleCalendar.CreateEvent"

    def test_cache_miss(self):
        """Test cache miss returns None."""
        cache = ToolSchemaCache()
        result = cache.get_schema("user1", "NonExistent.Tool")
        assert result is None

    def test_cache_different_users(self):
        """Test cache separates entries by user."""
        cache = ToolSchemaCache()
        schema1 = ToolSchema(name="Tool1", description="", input_schema={})
        schema2 = ToolSchema(name="Tool1", description="Different", input_schema={})

        cache.set_schema("user1", "Tool1", schema1)
        cache.set_schema("user2", "Tool1", schema2)

        r1 = cache.get_schema("user1", "Tool1")
        r2 = cache.get_schema("user2", "Tool1")

        assert r1.description == ""
        assert r2.description == "Different"

    def test_cache_batch_operations(self):
        """Test batch get and set operations."""
        cache = ToolSchemaCache()
        schema1 = ToolSchema(name="Tool1", description="", input_schema={})
        schema2 = ToolSchema(name="Tool2", description="", input_schema={})

        cache.set_schemas_batch("user1", [("Tool1", schema1), ("Tool2", schema2)])
        assert cache.schema_count == 2

        found, missing = cache.get_schemas_batch("user1", ["Tool1", "Tool2", "Tool3"])
        assert len(found) == 2
        assert missing == ["Tool3"]

    def test_cache_tools_list(self):
        """Test caching tool lists."""
        cache = ToolSchemaCache()
        tools = [
            ToolInfo(name="Tool1", description="", toolkit="Test"),
            ToolInfo(name="Tool2", description="", toolkit="Test"),
        ]

        cache.set_tools("user1", tools)
        assert cache.tools_count == 1

        retrieved = cache.get_tools("user1")
        assert retrieved is not None
        assert len(retrieved) == 2

    def test_cache_tools_with_filter(self):
        """Test caching tool lists with server filter."""
        cache = ToolSchemaCache()
        tools = [ToolInfo(name="Tool1", description="", server="GoogleCalendar")]

        cache.set_tools("user1", tools, server="GoogleCalendar")

        # Different filter should be a cache miss
        assert cache.get_tools("user1", server="Gmail") is None

        # Same filter should hit
        retrieved = cache.get_tools("user1", server="GoogleCalendar")
        assert retrieved is not None

    def test_cache_invalidation(self):
        """Test cache invalidation."""
        cache = ToolSchemaCache()
        schema = ToolSchema(name="Tool1", description="", input_schema={})
        tools = [ToolInfo(name="Tool1", description="", server="Test")]

        cache.set_schema("user1", "Tool1", schema)
        cache.set_tools("user1", tools)

        assert cache.size == 2

        cache.invalidate_user("user1")
        assert cache.size == 0

    def test_cache_clear(self):
        """Test clearing all cache entries."""
        cache = ToolSchemaCache()
        schema = ToolSchema(name="Tool1", description="", input_schema={})

        cache.set_schema("user1", "Tool1", schema)
        cache.set_schema("user2", "Tool2", schema)
        assert cache.size == 2

        cache.clear()
        assert cache.size == 0

    def test_cache_lru_eviction(self):
        """Test LRU eviction when cache exceeds max size."""
        cache = ToolSchemaCache(max_size=2)
        schema = ToolSchema(name="Tool", description="", input_schema={})

        cache.set_schema("user1", "Tool1", schema)
        cache.set_schema("user1", "Tool2", schema)
        cache.set_schema("user1", "Tool3", schema)  # Should evict Tool1

        assert cache.schema_count == 2
        assert cache.get_schema("user1", "Tool1") is None
        assert cache.get_schema("user1", "Tool2") is not None
        assert cache.get_schema("user1", "Tool3") is not None


class TestModels:
    """Tests for Pydantic models."""

    def test_tool_info_model(self):
        """Test ToolInfo model."""
        info = ToolInfo(
            name="GoogleCalendar.CreateEvent",
            description="Create a calendar event",
            server="GoogleCalendar",
        )
        assert info.name == "GoogleCalendar.CreateEvent"
        assert info.server == "GoogleCalendar"

    def test_tool_schema_model(self):
        """Test ToolSchema model."""
        schema = ToolSchema(
            name="Test.Tool",
            description="A test tool",
            input_schema={
                "type": "object",
                "properties": {
                    "param1": {"type": "string"},
                },
                "required": ["param1"],
            },
        )
        assert schema.name == "Test.Tool"
        assert "param1" in schema.input_schema["properties"]

    def test_tool_execution_result_success(self):
        """Test successful execution result."""
        result = ToolExecutionResult(
            success=True,
            result={"data": "value"},
        )
        assert result.success is True
        assert result.error is None
        assert result.auth_required is False

    def test_tool_execution_result_auth_required(self):
        """Test auth required execution result."""
        result = ToolExecutionResult(
            success=False,
            error="Authorization required",
            auth_required=True,
            auth_url="https://auth.example.com",
        )
        assert result.success is False
        assert result.auth_required is True
        assert result.auth_url is not None

    def test_discover_tools_response(self):
        """Test DiscoverToolsResponse model."""
        response = DiscoverToolsResponse(
            tools=["Tool1", "Tool2"],
            servers_queried=["GoogleCalendar"],
            count=2,
        )
        assert len(response.tools) == 2
        assert response.count == 2


class TestMCPClient:
    """Tests for MCPClient."""

    @pytest.mark.asyncio
    async def test_http_transport_call_tool(self):
        """Test HTTP transport tool calls."""
        from deepagents_mcp.client import HTTPTransport

        transport = HTTPTransport("http://localhost:9099")

        with patch.object(transport, "_get_client") as mock_get_client:
            mock_client = AsyncMock()
            mock_response = MagicMock()
            # Return JSON-RPC format with result containing content
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [{"type": "text", "text": "success"}],
                    "isError": False,
                },
            }
            mock_response.raise_for_status = MagicMock()
            mock_client.post.return_value = mock_response
            mock_get_client.return_value = mock_client

            result = await transport.call_tool("test_tool", {"arg": "value"})
            assert result == {
                "content": [{"type": "text", "text": "success"}],
                "isError": False,
            }

    def test_client_parse_result(self):
        """Test MCPClient JSON result parsing."""
        from deepagents_mcp.client import MCPClient, HTTPTransport

        transport = HTTPTransport("http://localhost:9099")
        client = MCPClient(transport=transport)

        # Test parsing content array with JSON text
        result = client._parse_result({
            "content": [
                {"type": "text", "text": '{"key": "value"}'}
            ]
        })
        assert result == {"key": "value"}

        # Test passthrough when content is not JSON
        result = client._parse_result({
            "content": [
                {"type": "text", "text": "plain text response"}
            ]
        })
        # Should return original dict when JSON decode fails
        assert result == {
            "content": [{"type": "text", "text": "plain text response"}]
        }

        # Test passthrough for non-content format
        result = client._parse_result({"other": "data"})
        assert result == {"other": "data"}

