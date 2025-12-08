"""Unit tests for cache module."""

import time
from unittest.mock import patch

import pytest

from deepagents_mcp.cache import (
    ToolSchemaCache,
    get_cache,
    set_cache,
)
from deepagents_mcp.models import ToolInfo, ToolSchema


class TestToolSchemaCacheTTL:
    """Tests for cache TTL functionality."""

    def test_cache_entry_expires(self):
        """Test cache entries expire after TTL."""
        cache = ToolSchemaCache(ttl_seconds=0.1)  # 100ms TTL
        schema = ToolSchema(name="Tool1", description="", input_schema={})

        cache.set_schema("user1", "Tool1", schema)
        assert cache.get_schema("user1", "Tool1") is not None

        # Wait for expiry
        time.sleep(0.15)
        assert cache.get_schema("user1", "Tool1") is None

    def test_tools_cache_expires(self):
        """Test tools cache expires after TTL."""
        cache = ToolSchemaCache(ttl_seconds=0.1)
        tools = [ToolInfo(name="Tool1", description="", toolkit="Test")]

        cache.set_tools("user1", tools)
        assert cache.get_tools("user1") is not None

        time.sleep(0.15)
        assert cache.get_tools("user1") is None


class TestGlobalCache:
    """Tests for global cache functions."""

    def test_get_cache_creates_singleton(self):
        """Test get_cache creates a singleton instance."""
        cache1 = get_cache()
        cache2 = get_cache()
        assert cache1 is cache2

    def test_set_cache_replaces_global(self):
        """Test set_cache replaces the global instance."""
        original = get_cache()
        new_cache = ToolSchemaCache(max_size=10)
        set_cache(new_cache)

        current = get_cache()
        assert current is new_cache
        assert current._max_size == 10

        # Cleanup
        set_cache(original)


class TestCacheThreadSafety:
    """Tests for cache thread safety."""

    def test_concurrent_access(self):
        """Test cache handles concurrent access."""
        import threading

        cache = ToolSchemaCache()
        errors = []

        def writer():
            try:
                for i in range(100):
                    schema = ToolSchema(name=f"Tool{i}", description="", input_schema={})
                    cache.set_schema("user1", f"Tool{i}", schema)
            except Exception as e:
                errors.append(e)

        def reader():
            try:
                for i in range(100):
                    cache.get_schema("user1", f"Tool{i}")
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=writer),
            threading.Thread(target=reader),
            threading.Thread(target=writer),
            threading.Thread(target=reader),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0

