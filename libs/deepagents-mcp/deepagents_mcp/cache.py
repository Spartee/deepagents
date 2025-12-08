"""Tool schema caching for efficient tool retrieval.

This module provides LRU caching for tool schemas to avoid
repeated API calls when retrieving tool definitions.
"""

import time
from collections import OrderedDict
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from threading import Lock

from deepagents_mcp.models import ToolInfo, ToolSchema


@dataclass
class CacheEntry:
    """A cached entry with timestamp for TTL checking."""

    value: ToolSchema | list[ToolInfo]
    timestamp: float = dataclass_field(default_factory=time.time)


class ToolSchemaCache:
    """LRU cache for tool schemas with TTL support.

    Caches tool schemas and tool lists per user to minimize
    API calls to the Arcade backend.

    Args:
        max_size: Maximum number of entries in the cache.
        ttl_seconds: Time-to-live for cache entries in seconds.

    Example:
        >>> cache = ToolSchemaCache(max_size=100, ttl_seconds=300)
        >>> cache.set_schema("user1", "GoogleCalendar.CreateEvent", schema)
        >>> cached = cache.get_schema("user1", "GoogleCalendar.CreateEvent")
    """

    def __init__(self, max_size: int = 500, ttl_seconds: float = 300.0) -> None:
        """Initialize the cache.

        Args:
            max_size: Maximum number of entries to store.
            ttl_seconds: Time-to-live for entries in seconds.
        """
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._schema_cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._tools_cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = Lock()

    def _make_schema_key(self, user_id: str, tool_name: str) -> str:
        """Create a cache key for a tool schema."""
        return f"{user_id}:{tool_name}"

    def _make_tools_key(self, user_id: str, server: str | None = None) -> str:
        """Create a cache key for tool listing."""
        filter_part = server or "all"
        return f"{user_id}:{filter_part}"

    def _is_expired(self, entry: CacheEntry) -> bool:
        """Check if a cache entry has expired."""
        return (time.time() - entry.timestamp) > self._ttl_seconds

    def _evict_if_needed(self, cache: OrderedDict) -> None:
        """Evict oldest entries if cache exceeds max size."""
        while len(cache) > self._max_size:
            cache.popitem(last=False)

    def get_schema(self, user_id: str, tool_name: str) -> ToolSchema | None:
        """Get a cached tool schema.

        Args:
            user_id: User ID for cache key.
            tool_name: Fully qualified tool name.

        Returns:
            Cached ToolSchema or None if not cached or expired.
        """
        key = self._make_schema_key(user_id, tool_name)

        with self._lock:
            entry = self._schema_cache.get(key)
            if entry is None:
                return None

            if self._is_expired(entry):
                del self._schema_cache[key]
                return None

            # Move to end for LRU
            self._schema_cache.move_to_end(key)
            return entry.value if isinstance(entry.value, ToolSchema) else None

    def set_schema(self, user_id: str, tool_name: str, schema: ToolSchema) -> None:
        """Cache a tool schema.

        Args:
            user_id: User ID for cache key.
            tool_name: Fully qualified tool name.
            schema: The tool schema to cache.
        """
        key = self._make_schema_key(user_id, tool_name)

        with self._lock:
            self._schema_cache[key] = CacheEntry(value=schema)
            self._schema_cache.move_to_end(key)
            self._evict_if_needed(self._schema_cache)

    def get_schemas_batch(
        self, user_id: str, tool_names: list[str]
    ) -> tuple[list[ToolSchema], list[str]]:
        """Get multiple schemas, returning hits and misses.

        Args:
            user_id: User ID for cache key.
            tool_names: List of tool names to look up.

        Returns:
            Tuple of (found schemas, missing tool names).
        """
        found: list[ToolSchema] = []
        missing: list[str] = []

        for name in tool_names:
            schema = self.get_schema(user_id, name)
            if schema is not None:
                found.append(schema)
            else:
                missing.append(name)

        return found, missing

    def set_schemas_batch(
        self, user_id: str, schemas: list[tuple[str, ToolSchema]]
    ) -> None:
        """Cache multiple schemas at once.

        Args:
            user_id: User ID for cache key.
            schemas: List of (tool_name, schema) tuples.
        """
        for tool_name, schema in schemas:
            self.set_schema(user_id, tool_name, schema)

    def get_tools(
        self, user_id: str, server: str | None = None
    ) -> list[ToolInfo] | None:
        """Get cached tool list.

        Args:
            user_id: User ID for cache key.
            server: Optional MCP server name filter.

        Returns:
            Cached list of ToolInfo or None if not cached.
        """
        key = self._make_tools_key(user_id, server)

        with self._lock:
            entry = self._tools_cache.get(key)
            if entry is None:
                return None

            if self._is_expired(entry):
                del self._tools_cache[key]
                return None

            self._tools_cache.move_to_end(key)
            return entry.value if isinstance(entry.value, list) else None

    def set_tools(
        self,
        user_id: str,
        tools: list[ToolInfo],
        server: str | None = None,
    ) -> None:
        """Cache tool list.

        Args:
            user_id: User ID for cache key.
            tools: List of tool info to cache.
            server: Optional MCP server name used for the query.
        """
        key = self._make_tools_key(user_id, server)

        with self._lock:
            self._tools_cache[key] = CacheEntry(value=tools)
            self._tools_cache.move_to_end(key)
            self._evict_if_needed(self._tools_cache)

    def invalidate_user(self, user_id: str) -> None:
        """Invalidate all cache entries for a user.

        Args:
            user_id: User ID to invalidate.
        """
        prefix = f"{user_id}:"

        with self._lock:
            # Invalidate schemas
            keys_to_remove = [k for k in self._schema_cache if k.startswith(prefix)]
            for key in keys_to_remove:
                del self._schema_cache[key]

            # Invalidate tools
            keys_to_remove = [k for k in self._tools_cache if k.startswith(prefix)]
            for key in keys_to_remove:
                del self._tools_cache[key]

    def invalidate_server(self, user_id: str, server: str) -> None:
        """Invalidate cache entries for a specific MCP server.

        Args:
            user_id: User ID to invalidate.
            server: MCP server name to invalidate.
        """
        prefix = f"{user_id}:{server}."

        with self._lock:
            # Invalidate schemas for this server
            keys_to_remove = [k for k in self._schema_cache if k.startswith(prefix)]
            for key in keys_to_remove:
                del self._schema_cache[key]

            # Invalidate tools list (since server content changed)
            tools_prefix = f"{user_id}:"
            keys_to_remove = [k for k in self._tools_cache if k.startswith(tools_prefix)]
            for key in keys_to_remove:
                del self._tools_cache[key]

    def clear(self) -> None:
        """Clear all cache entries."""
        with self._lock:
            self._schema_cache.clear()
            self._tools_cache.clear()

    @property
    def size(self) -> int:
        """Get total number of cached entries."""
        with self._lock:
            return len(self._schema_cache) + len(self._tools_cache)

    @property
    def schema_count(self) -> int:
        """Get number of cached schemas."""
        with self._lock:
            return len(self._schema_cache)

    @property
    def tools_count(self) -> int:
        """Get number of cached tool lists."""
        with self._lock:
            return len(self._tools_cache)


# Global cache instance
_global_cache: ToolSchemaCache | None = None


def get_cache() -> ToolSchemaCache:
    """Get the global cache instance.

    Returns:
        The global ToolSchemaCache instance.
    """
    global _global_cache  # noqa: PLW0603
    if _global_cache is None:
        _global_cache = ToolSchemaCache()
    return _global_cache


def set_cache(cache: ToolSchemaCache) -> None:
    """Set the global cache instance.

    Args:
        cache: The cache instance to use globally.
    """
    global _global_cache  # noqa: PLW0603
    _global_cache = cache

