"""Keep the README honest about the public API.

Documentation rots silently: a rename lands, the tests pass because they import
the new name, and the README keeps describing the old one. These tests fail
instead. They check that every exported name is documented and that the examples
the README advertises exist — not that the prose is any good.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import deepagents_arcade
from deepagents_arcade import REQUIRED_TEMPLATES, TOOL_ROLES, load_profile

_PACKAGE_ROOT = Path(deepagents_arcade.__file__).resolve().parent.parent
_README = _PACKAGE_ROOT / "README.md"
_CHANGELOG = _PACKAGE_ROOT / "CHANGELOG.md"
_EXAMPLES = _PACKAGE_ROOT / "examples"

_UNDOCUMENTED = frozenset({"__version__"})
"""Exports that need no prose. Keep this list empty of anything explanatory."""


@pytest.fixture(scope="module")
def readme() -> str:
    return _README.read_text(encoding="utf-8")


def _exports() -> list[str]:
    return [n for n in deepagents_arcade.__all__ if n not in _UNDOCUMENTED]


@pytest.mark.parametrize("name", _exports())
def test_every_export_is_documented(name: str, readme: str) -> None:
    """A public name absent from the README is undiscoverable."""
    assert name in readme, (
        f"{name} is exported from deepagents_arcade but not mentioned in "
        f"README.md. Document it in the API reference, or drop it from __all__."
    )


def test_the_api_reference_section_exists(readme: str) -> None:
    """The parametrized test above passes vacuously if the section is deleted."""
    assert "## API reference" in readme


def test_readme_advertises_no_missing_example(readme: str) -> None:
    """Every `examples/...` path in the README must resolve."""
    referenced = set(re.findall(r"examples/[\w./-]+", readme))
    assert referenced, "the README stopped mentioning any examples"
    for path in sorted(referenced):
        resolved = _PACKAGE_ROOT / path.rstrip("/.")
        assert resolved.exists(), f"README points at {path}, which does not exist"


def test_every_example_is_advertised(readme: str) -> None:
    """And the reverse: an example nobody is told about is dead weight."""
    for child in sorted(_EXAMPLES.iterdir()):
        if child.name.startswith(("_", ".")) or child.name == "__pycache__":
            continue
        assert f"examples/{child.name}" in readme, (
            f"examples/{child.name} exists but the README never mentions it"
        )


def test_changelog_records_the_current_version() -> None:
    assert deepagents_arcade.__version__ in _CHANGELOG.read_text(encoding="utf-8")


def test_documented_role_and_template_names_match_the_code(readme: str) -> None:
    """The reference quotes these two lists; drift makes it actively misleading."""
    for role in TOOL_ROLES:
        assert f'"{role}"' in readme, f"role {role} is not named in the README"
    assert str(len(REQUIRED_TEMPLATES)) in readme, (
        "the README states a template count that no longer matches "
        f"REQUIRED_TEMPLATES ({len(REQUIRED_TEMPLATES)})"
    )


def test_the_bundled_profile_supplies_every_required_template() -> None:
    """Not documentation, but the same class of silent gap: a template the
    middleware renders and the shipped profile does not define fails only on the
    code path that happens to use it."""
    # The bundled file by path, with no other layers: user config or a stray
    # $ARCADE_DISCOVERY_PROFILE could otherwise supply a template the shipped
    # profile omits, and this would pass on the author's machine only.
    bundled = _PACKAGE_ROOT / "deepagents_arcade" / "resources" / "profile.yaml"
    profile = load_profile(bundled, include_default_layers=False)
    absent = [k for k in REQUIRED_TEMPLATES if k not in profile.templates]
    assert not absent, f"bundled profile is missing templates: {absent}"
