"""Brute-force oracle: the exact optimum of a small integer ``ProblemIR`` (WP4 task 1).

The oracle enumerates every integer assignment inside the variable bounds, keeps the
ones that satisfy all rows and PSD blocks, and returns the best objective value. It is a
test tool only: it lives under ``tests/`` and is never imported by ``misdp``.

It refuses (``pytest.skip``) every problem it cannot solve exactly: a continuous
variable, a bound that is infinite or beyond 2**53 (float64 stops counting integers
exactly), more than ``MAX_ASSIGNMENTS`` assignments, more than ``MAX_POINT_FLOATS``
assignment entries, or data whose products overflow float64. It never guesses.

Tolerances: the plan's absolute values plus a rounding term of ``1e-12`` (about 4500
eps) times the magnitude of the data. Float64 rounding never rejects a feasible point,
and a large unrelated term cannot hide a real violation:

- rows: ``|violation| <= 1e-9 + 1e-12 * (sum |coef * x| + |const|)``; the rounding
  error of the dot product is at most about ``n * eps`` times that sum;
- PSD blocks: ``min eigenvalue >= -(1e-7 + 1e-12 * ||M||_F)``; LAPACK ``syevd`` (numpy
  ``eigvalsh``) computes eigenvalues to about ``eps * ||M||_2 <= eps * ||M||_F``.
"""

from __future__ import annotations

import itertools
import math
from typing import Literal

import numpy as np
import pytest

from misdp.ir import ProblemIR

MAX_ASSIGNMENTS = 2**16
MAX_POINT_FLOATS = 2**24  # assignments x variables (128 MB), e.g. 2**16 x 256
ROW_TOL = 1e-9
PSD_TOL = 1e-7
ROUNDING = 1e-12
# PSD blocks are checked in chunks of at most this many matrix entries (32 MB)
CHUNK_FLOATS = 2**22

Result = tuple[float, tuple[int, ...]] | Literal["infeasible"]


def brute_force(ir: ProblemIR) -> Result:
    """Return ``(optimum, assignment)`` of ``ir``, or ``"infeasible"``.

    ``assignment`` is the first optimal point in lexicographic order of the
    variable values. Without an objective (``has_objective=False``) every feasible
    point has value 0, so the first feasible point is returned with optimum 0.0.
    PSD blocks without variables are checked like any other block (master 6).
    """
    ir.validate()
    domains = []
    for var in ir.variables:
        if not var.integer:
            pytest.skip(
                f"brute force needs integer variables; {var.name!r} is continuous"
            )
        if not max(abs(var.lb), abs(var.ub)) <= 2**53:  # also catches inf
            pytest.skip(
                f"brute force needs finite bounds within 2**53 (exact in float64); "
                f"{var.name!r} is in [{var.lb}, {var.ub}]"
            )
        domains.append(range(int(var.lb), int(var.ub) + 1))
    count = math.prod(len(d) for d in domains)
    nvars = len(ir.variables)
    if count > MAX_ASSIGNMENTS:
        pytest.skip(f"brute force: {count} assignments > {MAX_ASSIGNMENTS}")
    if count * nvars > MAX_POINT_FLOATS:
        pytest.skip(
            f"brute force: {count} assignments x {nvars} variables is too large"
        )

    # every assignment in lexicographic order; reshape keeps (1, 0) for no variables
    points = np.array(list(itertools.product(*domains)), dtype=float).reshape(
        count, nvars
    )
    feasible = np.ones(count, dtype=bool)

    for row in ir.rows:
        coef = np.zeros(nvars)
        for j, value in row.coeffs:
            coef[j] = value
        activity = points @ coef + row.const
        tol = ROW_TOL + ROUNDING * (np.abs(points) @ np.abs(coef) + abs(row.const))
        _skip_unless_finite(tol, f"row {row.name!r}")  # finite tol: activity is finite
        if row.cone == "L=":
            feasible &= np.abs(activity) <= tol
        elif row.cone == "L+":
            feasible &= activity >= -tol
        else:  # "L-"
            feasible &= activity <= tol

    for block in ir.psd:
        # only the variables in the block, so h stays small when many are fixed
        used = sorted({j for j, _, _, _ in block.h})
        position = {j: k for k, j in enumerate(used)}
        h = np.zeros((len(used), block.size, block.size))
        for j, r, c, value in block.h:
            h[position[j], r, c] = h[position[j], c, r] = value
        d = np.zeros((block.size, block.size))
        for r, c, value in block.d:
            d[r, c] = d[c, r] = value
        step = max(1, CHUNK_FLOATS // block.size**2)
        for start in range(0, count, step):
            part = slice(start, start + step)
            matrices = d + np.einsum("pj,jrc->prc", points[part][:, used], h)
            smallest = np.linalg.eigvalsh(matrices)[:, 0]  # ascending order
            norm = np.linalg.norm(matrices, axis=(1, 2))  # Frobenius
            _skip_unless_finite(norm, f"PSD block {block.name!r}")
            feasible[part] &= smallest >= -(PSD_TOL + ROUNDING * norm)

    if not feasible.any():
        return "infeasible"
    objective = np.zeros(nvars)
    for j, value in ir.objective:
        objective[j] = value
    values = points @ objective + ir.objective_const
    _skip_unless_finite(values, "the objective")  # an overflow never comes back finite
    values = np.where(feasible, values, np.nan)
    best = int(np.nanargmax(values) if ir.sense == "MAX" else np.nanargmin(values))
    return float(values[best]), tuple(int(x) for x in points[best])


def _skip_unless_finite(values: np.ndarray, what: str) -> None:
    if not np.isfinite(values).all():
        pytest.skip(f"brute force: {what} overflows float64")
