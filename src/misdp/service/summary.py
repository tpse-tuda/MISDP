"""The key figures of a model as rows of text, for ``misdp check``."""

from __future__ import annotations

from typing import Any

__all__ = ["summary_rows"]


def summary_rows(summary: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ``ProblemIR.summary()`` as (label, text) rows for a reader.

    Parameters
    ----------
    summary : dict
        The result of ``misdp.ProblemIR.summary``.

    Returns
    -------
    list of (str, str)
        Name, sense, variables, rows per cone, bound rows and PSD blocks.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model("demo")
    >>> x = m.add_var("x", vtype="integer", lb=0)
    >>> _ = m.add_constraint(ms.matrix([[x, 1.0], [1.0, x]]) >> 0)
    >>> m.optimize(x)
    >>> for label, text in summary_rows(m.compile().summary()):
    ...     print(f"{label:<11} {text}")
    name        demo
    sense       MIN
    variables   1 (1 integer)
    rows        L= 0, L+ 0, L- 0
    bound rows  1
    PSD blocks  1 (sizes: 2)
    """
    rows = ", ".join(f"{cone} {n}" for cone, n in summary["rows_by_cone"].items())
    sizes = ", ".join(map(str, summary["psd_blocks"])) or "-"
    sense = summary["sense"] if summary["has_objective"] else "none (feasibility)"
    return [
        ("name", str(summary["name"])),
        ("sense", sense),
        (
            "variables",
            f"{summary['variables']} ({summary['integer_variables']} integer)",
        ),
        ("rows", rows),
        ("bound rows", str(summary["bound_rows"])),
        ("PSD blocks", f"{len(summary['psd_blocks'])} (sizes: {sizes})"),
    ]
