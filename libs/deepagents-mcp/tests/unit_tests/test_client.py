"""Unit tests for MCP client."""

import pytest

from deepagents_mcp.client import (
    HTTPTransport,
    MCPClientError,
    MCPExecutionError,
)


class TestHTTPTransport:
    """Tests for HTTP transport."""

    def test_transport_initialization(self):
        """Test HTTP transport initializes correctly."""
        transport = HTTPTransport(
            url="http://localhost:9099",
            api_key="test-key",
            timeout=60.0,
        )
        assert transport._url == "http://localhost:9099"
        assert transport._api_key == "test-key"
        assert transport._timeout == 60.0

    def test_transport_strips_trailing_slash(self):
        """Test base URL trailing slash is stripped."""
        transport = HTTPTransport("http://localhost:9099/")
        assert transport._url == "http://localhost:9099"


class TestExceptions:
    """Tests for exception classes."""

    def test_mcp_client_error(self):
        """Test base exception."""
        error = MCPClientError("Test error")
        assert str(error) == "Test error"

    def test_mcp_execution_error(self):
        """Test execution error inherits from base."""
        error = MCPExecutionError("Execution failed")
        assert isinstance(error, MCPClientError)

