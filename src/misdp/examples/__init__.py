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
    cardinality_least_squares,
    dual_lmi,
    max_cut,
    min_k_partitioning,
    stable_set,
    truss_topology,
)

__all__ = ["REGISTRY"]

REGISTRY: dict[str, ModuleType] = {
    "beispiel_a": beispiel_a,
    "stable_set": stable_set,
    "max_cut": max_cut,
    "dual_lmi": dual_lmi,
    "truss_topology": truss_topology,
    "cardinality_least_squares": cardinality_least_squares,
    "min_k_partitioning": min_k_partitioning,
}
