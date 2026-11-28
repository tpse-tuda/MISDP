"""Example models with their LaTeX formulation and known optimum.

Every example module defines ``TITLE``, ``REFERENCE``, ``LATEX``,
``EXPECTED_OPTIMUM`` (the optimum of ``build()`` with its default arguments)
and ``build(...) -> Model``. ``REGISTRY`` maps the example name to its module.

Two more constants serve the AI evaluation: ``INSTANCE`` is a LaTeX paragraph
with every datum of ``build()``'s default instance and the variable names, to be
read after ``LATEX``; ``VARIABLE_NAMES`` maps each variable symbol of ``LATEX``
to the names of the model's variables, where each placeholder such as ``{u}``
stands for a 0-based number (for example ``{"z_{uv}": "z_{u}_{v}"}`` for the
variables ``z_0_1``, ``z_0_2``, ...).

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
