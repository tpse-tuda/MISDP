"""Tests for the relaxation oracle (WP4 task 2).

All tests skip when cvxpy cannot be imported or Clarabel is missing. Clarabel solves
these tiny SDPs to about 1e-8, so values are compared with ``abs=1e-6``.
"""

from __future__ import annotations

import math

import pytest

from misdp.ir import Cone, LinearRow, ProblemIR, PsdBlock, Sense, VarInfo
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3
from tests.oracles.relaxation import assert_bounds, relaxation

TOL = 1e-6


def _var(lb: float = -math.inf, ub: float = math.inf) -> VarInfo:
    return VarInfo("x", True, lb, ub)


def _approx(expected: object) -> object:
    # numbers within TOL; "infeasible" and "unbounded" exactly
    return pytest.approx(expected, abs=TOL) if isinstance(expected, float) else expected


def test_beispiel_a_relaxation_is_3_and_bounds_4() -> None:
    # y1 y2 >= 2.25 with y >= 0: y1 + y2 >= 2 sqrt(2.25) = 3 at y = (1.5, 1.5)
    assert relaxation(BEISPIEL_A) == pytest.approx(3.0, abs=TOL)
    assert_bounds(BEISPIEL_A, 4.0)


def test_stable_set_p3_relaxation_bounds_3_from_above() -> None:
    # MAX: the diagonal is at most 1 (bounds), so the relaxation is 3 as well
    value = relaxation(STABLE_SET_P3)
    assert value == pytest.approx(3.0, abs=TOL)
    assert_bounds(STABLE_SET_P3, 3.0)


def test_max_relaxation_is_strictly_weaker() -> None:
    # max y  s.t.  [[2, y], [y, 1]] PSD: y <= sqrt(2), integer optimum 1. Off-diagonal
    # entries must be mirrored: halving them would give 2 sqrt(2)
    block = PsdBlock("b", 2, ((0, 1, 0, 1.0),), ((0, 0, 2.0), (1, 1, 1.0)))
    ir = ProblemIR("p", "MAX", (_var(),), objective=((0, 1.0),), psd=(block,))
    assert relaxation(ir) == pytest.approx(math.sqrt(2), abs=TOL)
    assert_bounds(ir, 1.0)
    with pytest.raises(AssertionError, match="MAX relaxation"):
        assert_bounds(ir, 2.0)


def test_two_blocks_with_3x3_off_diagonal() -> None:
    # min 3 x0 + x2 + 5, x1 = 2 by bounds. [[x0, 0, 1], [0, x0, x1], [1, x1, x0]] PSD
    # has eigenvalues x0 - sqrt(5), x0, x0 + sqrt(5), so x0 >= sqrt(5); [[x2, x0],
    # [x0, 1]] PSD gives x2 >= x0^2 = 5. Each block and both mirrorings matter
    b1 = PsdBlock(
        "b1", 3, ((0, 0, 0, 1.0), (0, 1, 1, 1.0), (0, 2, 2, 1.0), (1, 2, 1, 1.0)),
        ((2, 0, 1.0),),
    )  # fmt: skip
    b2 = PsdBlock("b2", 2, ((0, 1, 0, 1.0), (2, 0, 0, 1.0)), ((1, 1, 1.0),))
    variables = (
        VarInfo("x0", True),
        VarInfo("x1", True, 2.0, 2.0),
        VarInfo("x2", True),
    )
    ir = ProblemIR(
        "p", "MIN", variables, ((0, 3.0), (2, 1.0)), objective_const=5.0, psd=(b1, b2)
    )
    assert relaxation(ir) == pytest.approx(3 * math.sqrt(5) + 10, abs=TOL)


def test_min_bound_violation_is_reported() -> None:
    with pytest.raises(AssertionError, match="MIN relaxation"):
        assert_bounds(BEISPIEL_A, 2.5)


@pytest.mark.parametrize(
    ("cone", "const", "sense", "expected"),
    [
        ("L+", -5.0, "MIN", 5.0),  # x - 5 >= 0
        ("L-", -3.0, "MAX", 3.0),  # x - 3 <= 0
        ("L=", 2.0, "MIN", -2.0),  # x + 2 == 0
        ("L=", 2.0, "MAX", -2.0),
    ],
)
def test_row_sign_convention(
    cone: Cone, const: float, sense: Sense, expected: float
) -> None:
    # master 5.1: a.x + b in K; x is free, so the row alone decides the optimum
    row = LinearRow("r", cone, ((0, 1.0),), const)
    ir = ProblemIR("p", sense, (_var(),), objective=((0, 1.0),), rows=(row,))
    assert relaxation(ir) == pytest.approx(expected, abs=TOL)


def test_bounds_and_objective_constant() -> None:
    ir = ProblemIR(
        "p", "MAX", (_var(-1.0, 4.0),), objective=((0, 2.0),), objective_const=10.0
    )
    assert relaxation(ir) == pytest.approx(18.0, abs=TOL)


def test_infeasible() -> None:
    row = LinearRow("r", "L+", ((0, 1.0),), -2.0)  # x >= 2 on [0, 1]
    ir = ProblemIR("p", "MIN", (_var(0.0, 1.0),), objective=((0, 1.0),), rows=(row,))
    assert relaxation(ir) == "infeasible"
    with pytest.raises(AssertionError, match="is infeasible"):
        assert_bounds(ir, 1.0)


def test_primal_and_dual_infeasible_is_infeasible() -> None:
    # rows a - b - 1 == 0 and -a + b - 1 == 0 sum to 0 == 2; -a - b improves along
    # a = b, so Clarabel certifies dual infeasibility ("unbounded") first
    rows = (
        LinearRow("r1", "L=", ((0, 1.0), (1, -1.0)), -1.0),
        LinearRow("r2", "L=", ((0, -1.0), (1, 1.0)), -1.0),
    )
    variables = (VarInfo("a", True), VarInfo("b", True))
    ir = ProblemIR("p", "MIN", variables, ((0, -1.0), (1, -1.0)), rows=rows)
    assert relaxation(ir) == "infeasible"
    with pytest.raises(AssertionError, match="is infeasible"):
        assert_bounds(ir, 4.0)


@pytest.mark.parametrize("sense", ["MIN", "MAX"])
def test_unbounded(sense: Sense) -> None:
    ir = ProblemIR("p", sense, (_var(),), objective=((0, 1.0),))
    assert relaxation(ir) == "unbounded"
    assert_bounds(ir, 0.0)  # an unbounded relaxation bounds everything


@pytest.mark.parametrize(("lb", "expected"), [(0.0, 0.0), (2.0, "infeasible")])
def test_without_objective(lb: float, expected: object) -> None:
    row = LinearRow("r", "L-", ((0, 1.0),), -1.0)  # x <= 1
    ir = ProblemIR("p", "MAX", (_var(lb),), has_objective=False, rows=(row,))
    assert relaxation(ir) == _approx(expected)


@pytest.mark.parametrize(
    ("d", "expected"),
    [
        (((0, 0, 1.0), (1, 0, 0.5), (1, 1, 1.0)), 0.0),  # eigenvalues 0.5 and 1.5
        (((1, 0, 1.5),), "infeasible"),  # [[0, 1.5], [1.5, 0]] has eigenvalue -1.5
        ((), 0.0),  # zero matrix (master 6)
    ],
)
def test_psd_block_without_variables(
    d: tuple[tuple[int, int, float], ...], expected: object
) -> None:
    # master 6: a constant block is kept; nothing else constrains x, the block decides
    block = PsdBlock("const", 2, (), d)
    ir = ProblemIR("p", "MIN", (_var(0.0, 1.0),), objective=((0, 1.0),), psd=(block,))
    assert relaxation(ir) == _approx(expected)


@pytest.mark.parametrize(("d", "expected"), [(1.0, 7.0), (-1.0, "infeasible")])
def test_no_variables(d: float, expected: object) -> None:
    block = PsdBlock("const", 1, (), ((0, 0, d),))
    ir = ProblemIR("p", "MIN", (), objective_const=7.0, psd=(block,))
    assert relaxation(ir) == _approx(expected)
