"""Smoke tests for the installed package."""

from importlib.metadata import version
from importlib.resources import files

import misdp


def test_version_matches_installed_metadata() -> None:
    # catches a broken [tool.hatch.version] path in pyproject.toml
    assert misdp.__version__ == version("misdp")


def test_package_is_marked_as_typed() -> None:
    # PEP 561: without py.typed, mypy treats misdp as untyped in user code (#109)
    marker = files("misdp") / "py.typed"
    assert marker.is_file()
