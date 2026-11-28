"""Tests for the brute-force oracle (WP4 task 1)."""

from __future__ import annotations

import dataclasses
import math
from typing import Literal

import pytest

from misdp.errors import IRValidationError
from misdp.ir import LinearRow, ProblemIR, PsdBlock, VarInfo
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3
from tests.oracles import brute_force as brute_force_module
from tests.oracles.brute_force import MAX_ASSIGNMENTS, brute_force


def _bounded(ir: ProblemIR, lb: float, ub: float) -> ProblemIR:
    variables = tuple(dataclasses.replace(v, lb=lb, ub=ub) for v in ir.variables)
    return dataclasses.replace(ir, variables=variables)


def _ints(n: int, lb: float = 0.0, ub: float = 1.0) -> tuple[VarInfo, ...]:
    return tuple(VarInfo(f"x{i}", True, lb, ub) for i in range(n))


def test_beispiel_a_bounded_gives_4() -> None:
    # min y1 + y2 with y1 * y2 >= 2.25: (1, 3), (2, 2) and (3, 1); first is (1, 3)
    assert brute_force(_bounded(BEISPIEL_A, -2, 6)) == (4.0, (1, 3))


def test_stable_set_p3_gives_3() -> None:
    # X = I is the only optimum
    assert brute_force(STABLE_SET_P3) == (3.0, (1, 0, 1, 0, 0, 1))


def test_infeasible() -> None:
    ir = ProblemIR(
        "p", "MIN", _ints(2), rows=(LinearRow("r", "L+", ((0, 1.0), (1, 1.0)), -3.0),)
    )
    assert brute_force(ir) == "infeasible"


def test_row_cones_and_objective_constant() -> None:
    # max x0 + 2 x1 + 10  s.t.  x0 - x1 == 0,  x0 + x1 - 2 <= 0,  x0 >= 1  over [0, 3]
    ir = ProblemIR(
        "p",
        "MAX",
        _ints(2, 0, 3),
        objective=((0, 1.0), (1, 2.0)),
        objective_const=10.0,
        rows=(
            LinearRow("eq", "L=", ((0, 1.0), (1, -1.0))),
            LinearRow("ge", "L+", ((0, 1.0),), -1.0),
            LinearRow("le", "L-", ((0, 1.0), (1, 1.0)), -2.0),
        ),
    )
    assert brute_force(ir) == (13.0, (1, 1))


def test_without_objective_returns_first_feasible_point_with_value_0() -> None:
    ir = ProblemIR(
        "p",
        "MAX",
        _ints(2),
        has_objective=False,
        rows=(LinearRow("r", "L+", ((1, 1.0),), -1.0),),
    )
    assert brute_force(ir) == (0.0, (0, 1))


@pytest.mark.parametrize(("d", "expected"), [(1.0, (0.0, (0,))), (-1.0, "infeasible")])
def test_psd_block_without_variables(d: float, expected: object) -> None:
    # master 6: a constant block is kept; mathematically it holds iff D is PSD
    block = PsdBlock("const", 1, (), ((0, 0, d),))
    ir = ProblemIR("p", "MIN", _ints(1), objective=((0, 1.0),), psd=(block,))
    assert brute_force(ir) == expected


def test_singular_psd_matrix_is_feasible() -> None:
    # [[x, 1], [1, 1]] is PSD iff x >= 1; at x = 1 the smallest eigenvalue is 0
    block = PsdBlock("b", 2, ((0, 0, 0, 1.0),), ((1, 0, 1.0), (1, 1, 1.0)))
    ir = ProblemIR("p", "MIN", _ints(1, -3, 3), objective=((0, 1.0),), psd=(block,))
    assert brute_force(ir) == (1.0, (1,))


def test_off_diagonal_h_entries_count() -> None:
    # [[1, x], [x, 1]] is PSD iff |x| <= 1
    block = PsdBlock("b", 2, ((0, 1, 0, 1.0),), ((0, 0, 1.0), (1, 1, 1.0)))
    ir = ProblemIR("p", "MAX", _ints(1, -5, 5), objective=((0, 1.0),), psd=(block,))
    assert brute_force(ir) == (1.0, (1,))


@pytest.mark.parametrize("sense", ["MIN", "MAX"])
def test_equality_rows_are_two_sided(sense: Literal["MIN", "MAX"]) -> None:
    # x - 1 == 0 on [0, 2]: the objective pulls x to 0 or 2, the row holds it at 1
    row = LinearRow("r", "L=", ((0, 1.0),), -1.0)
    ir = ProblemIR("p", sense, _ints(1, 0, 2), objective=((0, 1.0),), rows=(row,))
    assert brute_force(ir) == (1.0, (1,))


def test_row_tolerance_absorbs_rounding() -> None:
    # 0.1 + 0.2 - 0.3 is 5.6e-17 in float64, not 0
    row = LinearRow("r", "L=", ((0, 0.1), (1, 0.2)), -0.3)
    ir = ProblemIR("p", "MAX", _ints(2), objective=((0, 1.0),), rows=(row,))
    assert brute_force(ir) == (1.0, (1, 1))


def test_psd_tolerance_absorbs_rounding() -> None:
    # x * ones(3, 3): eigvalsh gives a smallest eigenvalue of about -6e-16 at x = 1
    h = tuple((0, r, c, 1.0) for r in range(3) for c in range(r + 1))
    ir = ProblemIR(
        "p", "MAX", _ints(1), objective=((0, 1.0),), psd=(PsdBlock("b", 3, h),)
    )
    assert brute_force(ir) == (1.0, (1,))


def test_invalid_ir_is_rejected() -> None:
    with pytest.raises(IRValidationError):
        brute_force(ProblemIR("p", "MIN", (VarInfo("y", True, 1.0, 0.0),)))


def test_large_terms_do_not_hide_a_row_violation() -> None:
    # x0 - x1 == 0 on [1e9, 1e9 + 1]: (1e9, 1e9 + 1) misses by exactly 1 in float64
    ir = ProblemIR(
        "p",
        "MAX",
        _ints(2, 1e9, 1e9 + 1),
        objective=((1, 1.0),),
        rows=(LinearRow("r", "L=", ((0, 1.0), (1, -1.0))),),
    )
    assert brute_force(ir) == (1e9 + 1, (10**9 + 1, 10**9 + 1))


def test_large_entry_does_not_hide_a_negative_eigenvalue() -> None:
    # diag(x0, [[1, 1], [1, 0]]): the 2x2 part has eigenvalue -0.618 whatever x0 is
    block = PsdBlock("b", 3, ((0, 0, 0, 1.0),), ((1, 1, 1.0), (2, 1, 1.0)))
    ir = ProblemIR("p", "MIN", _ints(1, 1e8, 1e8 + 1), psd=(block,))
    assert brute_force(ir) == "infeasible"


def test_psd_check_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    # 3 floats per chunk = one 1x1 matrix at a time: same answer as all at once
    monkeypatch.setattr(brute_force_module, "CHUNK_FLOATS", 3)
    block = PsdBlock("b", 1, ((0, 0, 0, 1.0), (1, 0, 0, -1.0)))
    ir = ProblemIR("p", "MAX", _ints(2, 0, 3), objective=((1, 1.0),), psd=(block,))
    assert brute_force(ir) == (3.0, (3, 3))


def test_largest_allowed_problem() -> None:
    # 16 binaries: exactly the limit; max sum with x0 + x1 <= 1
    ir = ProblemIR(
        "p",
        "MAX",
        _ints(16),
        objective=tuple((i, 1.0) for i in range(16)),
        rows=(LinearRow("r", "L-", ((0, 1.0), (1, 1.0)), -1.0),),
        psd=(
            PsdBlock(
                "b", 2, ((0, 0, 0, 1.0), (2, 1, 1, 1.0)), ((0, 0, 1.0), (1, 1, 1.0))
            ),
        ),
    )
    assert MAX_ASSIGNMENTS == 2**16
    assert brute_force(ir) == (15.0, (0, 1) + (1,) * 14)


@pytest.mark.parametrize(
    ("variables", "reason"),
    [
        ((VarInfo("y", False, 0.0, 1.0),), "continuous"),
        ((VarInfo("y", True, 0.0, math.inf),), "finite bounds"),
        ((VarInfo("y", True, -math.inf, 0.0),), "finite bounds"),
        (_ints(17), "131072 assignments"),
        ((VarInfo("y", True, 0.0, 1e20),), r"within 2\*\*53"),
        ((VarInfo("y", True, 2.0**53 + 2, 2.0**53 + 2),), r"within 2\*\*53"),
        (_ints(16) + _ints(257, 0, 0)[16:], "65536 assignments x 257 variables"),
    ],
    ids=[
        "continuous",
        "no upper bound",
        "no lower bound",
        "too many",
        "huge bound",
        "beyond 2**53",
        "too many entries",
    ],
)
def test_refuses_what_it_cannot_enumerate(
    variables: tuple[VarInfo, ...], reason: str
) -> None:
    with pytest.raises(pytest.skip.Exception, match=reason):
        brute_force(ProblemIR("p", "MIN", variables))


@pytest.mark.parametrize(
    ("ir", "what"),
    [
        (
            ProblemIR(
                "p",
                "MIN",
                _ints(2, 2, 2),
                rows=(LinearRow("r", "L=", ((0, 1e308), (1, -1e308))),),
            ),
            "row 'r'",
        ),
        (
            ProblemIR(
                "p", "MIN", _ints(1, 2, 2), psd=(PsdBlock("b", 1, ((0, 0, 0, 1e308),)),)
            ),
            "PSD block 'b'",
        ),
        (
            ProblemIR("p", "MIN", _ints(2, 2, 2), objective=((0, 1e308), (1, -1e308))),
            "objective",
        ),
    ],
    ids=["row", "psd", "objective"],
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # numpy reports the overflow
def test_refuses_float_overflow(ir: ProblemIR, what: str) -> None:
    # 2 * 1e308 is inf in float64; the exact answers would be finite or infeasible
    with pytest.raises(pytest.skip.Exception, match=f"{what}.* overflows"):
        brute_force(ir)
