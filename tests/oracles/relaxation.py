"""Relaxation oracle: the continuous SDP relaxation of a ``ProblemIR`` (WP4 task 2).

The oracle drops integrality, keeps every bound, row and PSD block, and solves the
continuous SDP with cvxpy and Clarabel. For a feasible MISDP the relaxation value bounds
the integer optimum: from below for MIN, from above for MAX. It is a test tool only: it
lives under ``tests/`` and is never imported by ``misdp``.

Solver: Clarabel (interior point) with its default tolerances (``tol_gap_abs``,
``tol_gap_rel`` and ``tol_feas`` all 1e-8). cvxpy's default for SDPs is SCS, a
first-order method that cvxpy runs with ``eps_abs = eps_rel = 1e-5``: the same size as
the bound tolerance, so no margin. The solver is therefore named explicitly.
Beispiel A gives 2.99999999 (exact value 3), an error of about 1e-8.

It refuses (``pytest.skip``) when cvxpy cannot be imported, when Clarabel is not
installed, and when the solver reports an inaccurate status or fails. It never guesses.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest

from misdp.ir import ProblemIR

BOUND_TOL = 1e-5

Result = float | Literal["infeasible", "unbounded"]


def relaxation(ir: ProblemIR) -> Result:
    """Return the optimal value of the continuous relaxation of ``ir``.

    Returns ``"infeasible"`` or ``"unbounded"`` when the solver proves that. Without an
    objective (``has_objective=False``) a feasible relaxation has value 0.0. PSD blocks
    without variables are kept like any other block (master 6): the relaxation is
    infeasible when their constant matrix is not PSD.

    "unbounded" is only returned after a feasibility solve: Clarabel can certify dual
    infeasibility for a problem that is primal infeasible too.
    """
    ir.validate()
    # imported here, not at module level, so that a test module importing this oracle
    # keeps its other tests when cvxpy is missing. exc_type: a blocked solver DLL raises
    # ImportError, which importorskip lets through by default since pytest 9.1
    cp = pytest.importorskip("cvxpy", exc_type=ImportError)
    if cp.CLARABEL not in cp.installed_solvers():
        pytest.skip("relaxation needs the Clarabel solver")

    def solve(problem: Any) -> str:
        try:
            problem.solve(solver=cp.CLARABEL)
        except cp.error.SolverError as error:
            pytest.skip(f"relaxation: Clarabel failed: {error}")
        return str(problem.status)

    n = len(ir.variables)
    x = cp.Variable(n)
    constraints = []

    lb = np.array([v.lb for v in ir.variables])
    ub = np.array([v.ub for v in ir.variables])
    has_lb = np.flatnonzero(np.isfinite(lb))
    has_ub = np.flatnonzero(np.isfinite(ub))
    if has_lb.size:
        constraints.append(x[has_lb] >= lb[has_lb])
    if has_ub.size:
        constraints.append(x[has_ub] <= ub[has_ub])

    # rows are a.x + b in K (master 5.1, pitfall 8)
    for cone in ("L=", "L+", "L-"):
        rows = [row for row in ir.rows if row.cone == cone]
        if not rows:
            continue
        a = np.zeros((len(rows), x.size))
        for i, row in enumerate(rows):
            for j, value in row.coeffs:
                a[i, j] = value
        activity = a @ x + np.array([row.const for row in rows])
        if cone == "L=":
            constraints.append(activity == 0)
        elif cone == "L+":
            constraints.append(activity >= 0)
        else:
            constraints.append(activity <= 0)

    # shortcut: dense size^2 x n coefficient matrices; use scipy.sparse if an example
    # with large blocks and many variables makes this slow
    for block in ir.psd:
        s = block.size
        # column-major entry (r, c) of the s x s matrix is element r + c * s
        a = np.zeros((s * s, x.size))
        for j, r, c, value in block.h:
            a[r + c * s, j] = a[c + r * s, j] = value  # mirror: IR stores r >= c only
        d = np.zeros(s * s)
        for r, c, value in block.d:
            d[r + c * s] = d[c + r * s] = value
        constraints.append(cp.reshape(a @ x + d, (s, s), order="F") >> 0)

    cost = np.zeros(x.size)
    for j, value in ir.objective:
        cost[j] = value
    objective = cost @ x + ir.objective_const
    goal = cp.Maximize(objective) if ir.sense == "MAX" else cp.Minimize(objective)
    problem = cp.Problem(goal, constraints)
    status = solve(problem)
    if status == cp.OPTIMAL:
        return float(problem.value)
    if status == cp.UNBOUNDED:
        status = solve(cp.Problem(cp.Minimize(0), constraints))
        if status == cp.OPTIMAL:
            return "unbounded"
    if status == cp.INFEASIBLE:
        return "infeasible"
    pytest.skip(f"relaxation: solver status {status!r}")


def assert_bounds(ir: ProblemIR, optimum: float, tol: float = BOUND_TOL) -> None:
    """Assert that the relaxation of ``ir`` bounds its integer ``optimum``.

    The relaxation value must be at most ``optimum`` for MIN and at least ``optimum``
    for MAX, up to ``tol * max(1, |optimum|)`` (the plan's 1e-5, scaled because
    Clarabel's gap tolerance is relative). An unbounded relaxation bounds everything;
    an infeasible one contradicts a feasible integer problem.
    """
    value = relaxation(ir)
    assert value != "infeasible", (
        f"relaxation of {ir.name!r} is infeasible, but the integer problem has "
        f"optimum {optimum}"
    )
    if value == "unbounded":
        return
    slack = tol * max(1.0, abs(optimum))
    if ir.sense == "MIN":
        assert value <= optimum + slack, f"MIN relaxation {value} > optimum {optimum}"
    else:
        assert value >= optimum - slack, f"MAX relaxation {value} < optimum {optimum}"
