"""Example models with their LaTeX formulation and known optimum.

Every example module defines ``TITLE``, ``REFERENCE``, ``LATEX``,
``EXPECTED_OPTIMUM`` (the optimum of ``build()`` with its default arguments)
and ``build(...) -> Model``. ``REGISTRY`` maps the example name to its module.

Examples
--------
>>> from misdp.examples import REGISTRY
>>> REGISTRY["beispiel_a"].EXPECTED_OPTIMUM
4.0
"""

from types import ModuleType

from misdp.examples import (
    beispiel_a,
    max_cut,
    stable_set,
)

__all__ = ["REGISTRY"]

REGISTRY: dict[str, ModuleType] = {
    "beispiel_a": beispiel_a,
    "stable_set": stable_set,
    "max_cut": max_cut,
}
