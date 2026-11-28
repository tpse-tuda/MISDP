"""Find SCIP-SDP and read its output (contract C1, issue #350).

Used by ``tools/run_scipsdp.py``. The output
formats are those of SCIP-SDP 4.4.0 (SCIP 10.0.3, DSDP 5.8):

- ``optimize`` prints a summary with the lines ``SCIP Status``, ``Solving Time
  (sec)``, ``Primal Bound`` (with the number of solutions found), ``Dual Bound`` and
  ``Gap`` (a percentage, or ``infinite``). An infinite bound is printed as
  ``+-1e+20``, SCIP's default value of ``numerics/infinity``, and kept as SCIP
  prints it: for example the primal bound of an unbounded problem is -1e20.
- ``display solution`` prints ``objective value:`` and one line per nonzero variable
  of the original problem, ``x_<index>  <value>  (obj:<coefficient>)``, where the
  CBF reader of SCIP-SDP names the scalar variables ``x_<index>`` in the order of
  the file. Without a solution it prints ``no solution available``.
- After a read error there is no summary.
"""

from __future__ import annotations

import math
import os
import re
import shutil
from dataclasses import dataclass

__all__ = ["NOT_FEASIBLE", "OPTIMAL", "Summary", "find_binary", "parse"]

OPTIMAL = "optimal solution found"
# printed by SCIP 10 (scip_solve.c, displayRelevantStats) after the summary; the status
# stays "optimal", but the best solution failed the check in the original problem
NOT_FEASIBLE = "best solution is not feasible in original problem"
_NUMBER = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"


@dataclass(frozen=True)
class Summary:
    """What SCIP-SDP reported about one run; None for anything it did not report.

    Attributes
    ----------
    status : str or None
        Text in brackets of ``SCIP Status``, e.g. ``"optimal solution found"``.
    objective : float or None
        Primal bound; None if SCIP found no solution.
    dual_bound : float or None
        Dual bound.
    gap : float or None
        Relative gap in percent; None if SCIP prints ``infinite``.
    seconds : float or None
        ``Solving Time (sec)``.
    values : dict of int to float, or None
        Variable index to value, nonzero values only, from the last ``display
        solution``. None without an objective or if a value is not a finite
        number.
    """

    status: str | None
    objective: float | None
    dual_bound: float | None
    gap: float | None
    seconds: float | None
    values: dict[int, float] | None


def find_binary() -> str | None:
    """Return the SCIP-SDP binary from ``MISDP_SCIPSDP`` or ``PATH``, else None."""
    return os.environ.get("MISDP_SCIPSDP") or shutil.which("scipsdp")


def parse(output: str) -> Summary:
    r"""Parse the output of ``optimize`` and ``display solution``.

    Parameters
    ----------
    output : str
        Everything SCIP-SDP printed.

    Returns
    -------
    Summary
        All fields None after a read error.

    Examples
    --------
    >>> parse("SCIP Status : problem is solved [infeasible]\n").status
    'infeasible'
    """
    status = _search(r"^SCIP Status\s*:.*\[(.*)\]\s*$", output)
    bound = re.search(
        rf"^Primal Bound\s*:\s*{_NUMBER}\s+\((\d+) solutions?\)", output, re.MULTILINE
    )
    objective = None
    if bound is not None and int(bound.group(2)) > 0:
        objective = _float(bound.group(1))
    values = _values(output) if objective is not None else None
    return Summary(
        status=status,
        objective=objective,
        dual_bound=_float(_search(rf"^Dual Bound\s*:\s*{_NUMBER}", output)),
        gap=_float(_search(rf"^Gap\s*:\s*{_NUMBER}\s*%", output)),
        seconds=_float(_search(rf"^Solving Time \(sec\)\s*:\s*{_NUMBER}", output)),
        values=values,
    )


def _search(pattern: str, output: str) -> str | None:
    """Return the first group of the first line matching ``pattern``, or None."""
    found = re.search(pattern, output, re.MULTILINE)
    return found.group(1) if found is not None else None


def _float(text: str | None) -> float | None:
    """Return ``text`` as a float; None for None and for a number too large."""
    value = None if text is None else float(text)
    # "1e999" reads as inf, which JSON cannot hold; SCIP's own infinity is 1e20
    return value if value is not None and math.isfinite(value) else None


def _values(output: str) -> dict[int, float] | None:
    """Return the values of the last ``display solution``, or None if there is none."""
    start = output.rfind("\nobjective value:")
    if start == -1:
        return None
    values: dict[int, float] = {}
    for found in re.finditer(
        r"^x_(\d+)\s+(\S+)\s+\(obj:", output[start:], re.MULTILINE
    ):
        try:
            value = float(found.group(2))
        except ValueError:
            return None
        if not math.isfinite(value):  # float() also reads "inf" and "nan"
            return None
        values[int(found.group(1))] = value
    return values
