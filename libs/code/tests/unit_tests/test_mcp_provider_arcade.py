"""Tests for the Arcade MCP OAuth provider."""

from __future__ import annotations

import pytest

from deepagents_code.mcp_providers._registry import resolve_provider
from deepagents_code.mcp_providers.arcade import ArcadeProvider
from deepagents_code.mcp_providers.base import GenericProvider


@pytest.mark.parametrize(
    "url",
    [
        "https://hub.arcade.dev/mcp",
        "https://api.arcade.dev/v1/mcp",
        "https://arcade.dev/mcp",
        "https://omni.arcadestaging.dev/mcp",
        "https://engine.bosslevel.dev/mcp",
        "http://hub.arcade.dev:8080/mcp",
    ],
)
def test_matches_arcade_hosts(url: str) -> None:
    assert ArcadeProvider().matches(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://api.githubcopilot.com/mcp",
        "https://example.com/mcp",
        "",
        "not a url",
        # Suffix matching must be anchored on a dot boundary, or an attacker
        # could register arcade.dev.evil.com and inherit Arcade's client policy.
        "https://notarcade.dev.evil.com/mcp",
        "https://arcade.dev.evil.com/mcp",
        "https://myarcade.dev/mcp",
    ],
)
def test_does_not_match_other_hosts(url: str) -> None:
    assert not ArcadeProvider().matches(url)


def test_registry_resolves_arcade_urls_to_this_provider() -> None:
    assert isinstance(resolve_provider("https://hub.arcade.dev/mcp"), ArcadeProvider)


def test_registry_still_falls_back_for_unknown_hosts() -> None:
    assert isinstance(resolve_provider("https://example.com/mcp"), GenericProvider)


def test_uses_a_fixed_loopback_port() -> None:
    # Arcade's OAuth app registers a specific redirect URI, so an ephemeral
    # port would fail the handshake.
    assert ArcadeProvider().loopback_port() == 9905


def test_client_metadata_names_the_agent_for_the_consent_screen() -> None:
    metadata = ArcadeProvider().client_metadata()

    assert metadata.client_name == "Deep Agents (Arcade)"
    assert str(metadata.redirect_uris[0]) == "http://localhost:9905/callback"
    assert "authorization_code" in metadata.grant_types
    assert "refresh_token" in metadata.grant_types


def test_client_metadata_honors_a_runtime_redirect_uri() -> None:
    metadata = ArcadeProvider().client_metadata(redirect_uri="http://localhost:9905/cb")

    assert str(metadata.redirect_uris[0]) == "http://localhost:9905/cb"


def test_supports_loopback_callback() -> None:
    # Arcade accepts a loopback redirect, so the generic interactive flow works.
    assert ArcadeProvider().supports_loopback_callback()
