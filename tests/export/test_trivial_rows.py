"""Rows without variables in the rebuild and the code generator (issue #150).

Master section 6: a scalar constraint without variables that holds is dropped with
one ``TrivialConstraintWarning``; one that is false is an error. Real files have
such rows: 7 of the 280 CBLIB files up to 1 MB that misdp reads (the
``expdesign_A_*`` family, ``0 = 0`` in ``L=``).
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable

import pytest

import misdp as ms
from misdp import read_cbf
from misdp.errors import InfeasibleConstantConstraintError, TrivialConstraintWarning
from misdp.export.codegen import to_python
from misdp.export.latex import to_latex
from misdp.export.rebuild import ir_to_model
from misdp.ir import Group, LinearRow, ProblemIR, VarInfo
from tests.export.test_codegen import run

# r0 and r4 have the variable x (x - 1 = 0, x + 2 >= 0); the other rows have none
# and hold, three of them only at the tolerance 1e-9 of Model.compile()
TRUE_ROWS = """\
VER
2

OBJSENSE
MIN

VAR
1 1
F 1

CON
8 3
L= 3
L+ 3
L- 2

OBJACOORD
1
0 1.0

ACOORD
2
0 0 1.0
4 0 1.0

BCOORD
7
0 -1.0
2 1e-9
3 2.5
4 2.0
5 -1e-9
6 1e-9
7 -0.5
"""


def expected_rows() -> tuple[LinearRow, ...]:
    return (
        LinearRow("r0", "L=", ((0, 1.0),), -1.0),
        LinearRow("r4", "L+", ((0, 1.0),), 2.0),
    )


def false_row(cone: str, const: float) -> ProblemIR:
    return ProblemIR(
        "false_row",
        "MIN",
        (VarInfo("x"),),
        objective=((0, 1.0),),
        rows=(
            LinearRow("r0", "L+", ((0, 1.0),)),
            LinearRow("r1", cone, (), const),  # type: ignore[arg-type]
        ),
    )


def trivial_warnings(
    convert: Callable[[ProblemIR], object], ir: ProblemIR
) -> list[str]:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        convert(ir)
    return [str(w.message) for w in record if w.category is TrivialConstraintWarning]


def test_true_rows_are_dropped_by_the_rebuild() -> None:
    ir = read_cbf(TRUE_ROWS)
    with pytest.warns(TrivialConstraintWarning):
        model = ir_to_model(ir)
    assert len(model.constraints) == 2
    assert model.compile().rows == expected_rows()


def test_true_rows_are_dropped_by_the_code_generator() -> None:
    ir = read_cbf(TRUE_ROWS)
    with pytest.warns(TrivialConstraintWarning):
        code = to_python(ir)
    assert run(code).rows == expected_rows()


@pytest.mark.parametrize("convert", [ir_to_model, to_python])
def test_one_warning_names_the_count_and_the_first_rows(
    convert: Callable[[ProblemIR], object],
) -> None:
    assert trivial_warnings(convert, read_cbf(TRUE_ROWS)) == [
        "Model 'model': dropped 6 constraints without variables that always hold: "
        "'r1', 'r2', 'r3' and 3 more."
    ]


@pytest.mark.parametrize("convert", [ir_to_model, to_python])
def test_warning_points_at_the_caller(convert: Callable[[ProblemIR], object]) -> None:
    with pytest.warns(TrivialConstraintWarning) as record:
        convert(read_cbf(TRUE_ROWS))
    assert [w.filename for w in record] == [__file__]


def test_one_dropped_row_is_named_alone() -> None:
    ir = false_row("L=", 0.0)
    assert trivial_warnings(ir_to_model, ir) == [
        "Model 'false_row': dropped 1 constraint without variables that always "
        "hold: 'r1'."
    ]


def test_ir_without_such_rows_gives_no_warning() -> None:
    ir = false_row("L=", 0.0)
    ir = ProblemIR(ir.name, ir.sense, ir.variables, ir.objective, rows=ir.rows[:1])
    assert trivial_warnings(ir_to_model, ir) == []


@pytest.mark.parametrize("convert", [ir_to_model, to_python])
@pytest.mark.parametrize(
    ("cone", "const", "shown"),
    [
        ("L=", 1.0, "(1 == 0)"),
        ("L=", -2e-9, "(-2e-09 == 0)"),
        ("L+", -2e-9, "(-2e-09 >= 0)"),
        ("L-", 2e-9, "(2e-09 <= 0)"),
        ("L-", 0.5, "(0.5 <= 0)"),
    ],
)
def test_false_rows_raise(
    convert: Callable[[ProblemIR], object], cone: str, const: float, shown: str
) -> None:
    with pytest.raises(InfeasibleConstantConstraintError) as info:
        convert(false_row(cone, const))
    assert info.value.message == (
        f"Row 'r1': the row has no variables and is false {shown}, so no model "
        "compiles to this IR."
    )
    assert info.value.element == "r1"


def test_false_row_after_true_rows_raises_without_warning() -> None:
    ir = read_cbf(TRUE_ROWS)
    ir = ProblemIR(
        ir.name,
        ir.sense,
        ir.variables,
        ir.objective,
        rows=(*ir.rows, LinearRow("bad", "L=", (), 3.0)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(InfeasibleConstantConstraintError, match="Row 'bad'"):
            ir_to_model(ir)


def grouped_ir() -> ProblemIR:
    """``g`` loses its middle member; all members of ``h`` hold trivially."""
    return ProblemIR(
        "groups",
        "MIN",
        (VarInfo("x"),),
        objective=((0, 1.0),),
        rows=(
            LinearRow("g[0]", "L+", ((0, 1.0),)),
            LinearRow("g[1]", "L=", ()),
            LinearRow("h", "L+", (), 1.0),
            LinearRow("g[2]", "L-", ((0, 1.0),), -5.0),
        ),
        groups=(Group("g", "g_i", (0, 1, 3), ()), Group("h", "h_0", (2,), ())),
    )


@pytest.mark.parametrize(
    "rebuild", [lambda ir: ir_to_model(ir).compile(), lambda ir: run(to_python(ir))]
)
def test_groups_keep_their_other_members_and_an_emptied_group_stays(
    rebuild: Callable[[ProblemIR], ProblemIR],
) -> None:
    with pytest.warns(TrivialConstraintWarning):
        rebuilt = rebuild(grouped_ir())
    # the members are renumbered; compile() itself keeps an emptied group
    assert rebuilt.rows == (
        LinearRow("g[0]", "L+", ((0, 1.0),)),
        LinearRow("g[1]", "L-", ((0, 1.0),), -5.0),
    )
    assert rebuilt.groups == (Group("g", "g_i", (0, 1), ()), Group("h", "h_0", (), ()))


def test_latex_still_shows_the_rows() -> None:
    # to_latex describes the IR as read, like write_cbf_string (issue #150)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        latex = to_latex(read_cbf(TRUE_ROWS))
    assert latex.count(r"& 0 = 0 \\") == 1
    # header, begin, objective, all 8 rows, domain, end
    assert len(latex.splitlines()) == 13


# -- review of #157 ------------------------------------------------------------

ULP = math.nextafter(1e-9, 1.0)  # the smallest constant beyond compile()'s tolerance


@pytest.mark.parametrize(
    ("cone", "const"), [("L=", ULP), ("L=", -ULP), ("L+", -ULP), ("L-", ULP)]
)
def test_one_ulp_beyond_the_tolerance_is_false(cone: str, const: float) -> None:
    # TRUE_ROWS holds rows at exactly 1e-9; one step further is false, as in compile()
    with pytest.raises(InfeasibleConstantConstraintError):
        ir_to_model(false_row(cone, const))


def test_three_dropped_rows_are_all_named() -> None:
    ir = false_row("L=", 0.0)
    trivial = tuple(LinearRow(f"r{k}", "L=", (), 0.0) for k in (1, 2, 3))
    ir = ProblemIR(
        ir.name, ir.sense, ir.variables, ir.objective, rows=(ir.rows[0], *trivial)
    )
    assert trivial_warnings(ir_to_model, ir) == [
        "Model 'false_row': dropped 3 constraints without variables that always "
        "hold: 'r1', 'r2', 'r3'."
    ]


def test_a_group_keeps_the_order_of_its_other_members() -> None:
    model = ms.Model("g")
    x = model.add_var("x")
    model.add_constraint([x >= 0, x == 1, x == 2], name="g")
    model.optimize(x)
    ir = model.compile()  # rows by cone: g[1] (L=), g[2] (L=), g[0] (L+)
    rows = tuple(
        dataclasses.replace(row, coeffs=(), const=0.0) if row.name == "g[1]" else row
        for row in ir.rows
    )
    with pytest.warns(TrivialConstraintWarning):
        rebuilt = ir_to_model(dataclasses.replace(ir, rows=rows)).compile()
    # x >= 0 was g[0] and stays first; x == 2 was g[2] and becomes g[1]
    assert [(row.name, row.cone, row.const) for row in rebuilt.rows] == [
        ("g[1]", "L=", -2.0),
        ("g[0]", "L+", 0.0),
    ]
