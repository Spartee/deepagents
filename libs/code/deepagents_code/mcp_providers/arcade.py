"""Arcade-hosted MCP OAuth provider.

Arcade's hub (`hub.arcade.dev`) and Engine (`api.arcade.dev`, plus the staging
and self-hosted equivalents) are spec-compliant Authorization Code + PKCE +
Dynamic Client Registration servers, so the generic handshake in
`OAuthProvider` already works. This provider exists to pin two things the
generic path leaves to chance:

* a fixed loopback port, because Arcade's app registration expects a
  pre-registered redirect URI rather than an ephemeral one, and
* a client name Arcade's consent screen can display, so a user granting access
  sees the agent rather than a bare "deepagents-code".

Matching is by hostname suffix so staging (`*.arcadestaging.dev`,
`*.bosslevel.dev`) and self-hosted deployments resolve here too.
"""

from __future__ import annotations

from urllib.parse import urlparse

from mcp.shared.auth import AnyUrl, OAuthClientMetadata

from deepagents_code.mcp_providers.base import OAuthProvider

_ARCADE_HOST_SUFFIXES = (
    "arcade.dev",
    "arcadestaging.dev",
    "bosslevel.dev",
)
"""Hostname suffixes Arcade serves MCP from, production and staging."""

_ARCADE_LOOPBACK_PORT = 9905
"""Pre-registered loopback port for Arcade's OAuth app."""


def _is_arcade_mcp_url(url: str) -> bool:
    """Return `True` when `url` points at an Arcade-hosted MCP endpoint.

    Args:
        url: Remote MCP endpoint URL.

    Returns:
        `True` for any Arcade production, staging, or self-hosted host.
    """
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    return any(
        host == suffix or host.endswith(f".{suffix}")
        for suffix in _ARCADE_HOST_SUFFIXES
    )


class ArcadeProvider(OAuthProvider):
    """OAuth policy for Arcade-hosted MCP servers."""

    def matches(self, server_url: str) -> bool:  # noqa: PLR6301  # subclass hook
        """Return `True` when this provider owns `server_url`.

        Args:
            server_url: Remote MCP endpoint URL.

        Returns:
            Whether the URL is an Arcade host.
        """
        return _is_arcade_mcp_url(server_url)

    def loopback_port(self) -> int:  # noqa: PLR6301  # subclass hook
        """Return Arcade's pre-registered loopback port.

        Returns:
            The fixed port Arcade's OAuth app expects for the redirect URI.
        """
        return _ARCADE_LOOPBACK_PORT

    def client_metadata(  # noqa: PLR6301  # subclass hook
        self,
        *,
        redirect_uri: str | None = None,
    ) -> OAuthClientMetadata:
        """Return client metadata naming the agent on Arcade's consent screen.

        Args:
            redirect_uri: Runtime loopback redirect URI.

        Returns:
            Metadata for the Authorization Code + PKCE + DCR flow.
        """
        return OAuthClientMetadata(
            client_name="Deep Agents (Arcade)",
            redirect_uris=[
                AnyUrl(
                    redirect_uri or f"http://localhost:{_ARCADE_LOOPBACK_PORT}/callback"
                )
            ],
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
        )
