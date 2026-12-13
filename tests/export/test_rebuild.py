"""Tests for ``misdp.export.rebuild.ir_to_model`` (WP3 task 1, step 29)."""

from __future__ import annotations

import math
import warnings
from typing import Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import misdp as ms
from misdp.errors import MisdpWarning, NoObjectiveWarning
from misdp.export.rebuild import ir_to_model
from misdp.ir import (
    Group,
    LinearRow,
    MatrixVarInfo,
    ProblemIR,
    PsdBlock,
    VarInfo,
)
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3

INF = math.inf


def recompile(ir: ProblemIR) -> ProblemIR:
    """Rebuild ``ir`` and compile it again, ignoring the compile warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MisdpWarning)
        return ir_to_model(ir).compile()


def assert_round_trip(ir: ProblemIR) -> None:
    ir.validate()
    assert recompile(ir).diff(ir, compare_names=True) == []


@pytest.mark.parametrize("ir", [BEISPIEL_A, STABLE_SET_P3], ids=["beispiel_a", "p3"])
def test_fixtures_round_trip_with_names(ir: ProblemIR) -> None:
    assert_round_trip(ir)


def test_model_from_ir_delegates() -> None:
    model = ms.Model.from_ir(STABLE_SET_P3)
    assert model.compile().equivalent(STABLE_SET_P3, compare_names=True)


def test_structures_are_public_objects() -> None:
    model = ir_to_model(STABLE_SET_P3)
    names = [v.name for v in model.variables]
    assert names == [v.name for v in STABLE_SET_P3.variables]
    assert len(model.constraints) == len(STABLE_SET_P3.rows) + len(STABLE_SET_P3.psd)


# -- edge cases from the research ----------------------------------------------------


def test_matrix_with_mixed_types_and_bounds() -> None:
    m = ms.Model("mixed")
    X = m.add_matrix_var(["a", 7], "X", lb=-2)
    m.set_vtype(X.diagonal(), "integer")
    m.set_bounds(X["a", 7], lb=0.5, ub=3)
    m.set_bounds(X[7, 7], ub=4)
    y = m.add_vars(["p", "q"], "y", vtype="binary")
    m.add_constraint(X >> 0, name="psd")
    m.optimize(ms.trace(X) - y["q"])
    assert_round_trip(m.compile())


def test_without_objective_sense_is_ignored() -> None:
    ir = ProblemIR(
        "feas",
        "MAX",
        (VarInfo("x0", lb=0.0),),
        has_objective=False,
        rows=(LinearRow("c0", "L-", ((0, 1.0),), -1.0),),
    )
    with pytest.warns(NoObjectiveWarning):
        rebuilt = ir_to_model(ir).compile()
    assert rebuilt.has_objective is False
    assert rebuilt.diff(ir, compare_names=True) == []


def test_constant_psd_blocks_pass_through_with_warning() -> None:
    ir = ProblemIR(
        "const",
        "MIN",
        (VarInfo("x"),),
        psd=(
            PsdBlock("psd0", 2, (), ((0, 0, 1.0), (1, 0, 0.5), (1, 1, 2.0))),
            PsdBlock("psd1", 1, ()),  # zero matrix
            PsdBlock("psd2", 1, ((0, 0, 0, 1.0),)),
        ),
    )
    with pytest.warns(MisdpWarning, match="has no variables") as record:
        rebuilt = ir_to_model(ir).compile()
    assert len([w for w in record if "has no variables" in str(w.message)]) == 2
    assert rebuilt.diff(ir, compare_names=True) == []


def test_groups_empty_mixed_cones_and_default_names() -> None:
    m = ms.Model("groups")
    x, y = m.add_var("x"), m.add_var("y")
    m.add_constraint(x + y <= 3)  # c0, L-
    m.add_constraint(
        [x >= 0, x == y, y >= -1], name="g", latex=r"g_i"
    )  # members in all cones
    m.add_constraint([], name="empty", latex="nothing")
    m.add_constraint(x == 1)  # c1, sorted before c0
    m.add_constraint([ms.matrix([[x, 1], [1, y]]) >> 0, x <= 5], name="mixed")
    m.add_constraint(ms.matrix([[y]]) >> 0)  # psd0
    m.add_constraint(x - y >= 2, name="named")
    m.optimize(x, sense="max")
    assert_round_trip(m.compile())


def test_bound_like_rows_stay_rows() -> None:
    # bound rows of annotated files are folded into lb/ub by the reader; here a
    # file without annotations keeps x0 >= 0 as a row next to the bound ub = 4
    ir = ProblemIR(
        "rows",
        "MIN",
        (VarInfo("x0", ub=4.0),),
        objective=((0, 1.0),),
        rows=(LinearRow("c0", "L+", ((0, 1.0),)),),
    )
    assert_round_trip(ir)


def unannotated_ir() -> ProblemIR:
    """An IR as read from a CBF file without annotations (master 5.5, wp2 task 4)."""
    return ProblemIR(
        "model",
        "MIN",
        (
            VarInfo("x0", integer=True, lb=0.0),
            VarInfo("x1"),
            *(VarInfo(f"PSDVAR0[{i},{j}]") for i in range(2) for j in range(i + 1)),
        ),
        objective=((0, 1.0), (2, 1.0), (4, 1.0)),
        rows=(
            LinearRow("r1", "L=", ((1, 1.0), (3, 2.0)), -1.0),
            LinearRow("r0", "L+", ((0, 1.0),)),
        ),
        psd=(
            PsdBlock("psd0", 1, ((1, 0, 0, 1.0),), ((0, 0, 1.0),)),
            PsdBlock("PSDVAR0", 2, ((2, 0, 0, 1.0), (3, 1, 0, 1.0), (4, 1, 1, 1.0))),
        ),
        matrix_vars=(MatrixVarInfo("PSDVAR0", 2, 2, (0, 1)),),
    )


def test_unannotated_ir_round_trips_with_names() -> None:
    # ungrouped rows keep their names via add_constraint(..., group=False) (#54)
    assert_round_trip(unannotated_ir())
    assert recompile(unannotated_ir()).groups == ()


def test_group_order_conflict_falls_back_to_cone_order() -> None:
    # g and h interleave across cones; no call order reproduces the row order
    ir = ProblemIR(
        "cycle",
        "MIN",
        (VarInfo("x"),),
        rows=(
            LinearRow("g[0]", "L=", ((0, 1.0),)),
            LinearRow("h[0]", "L=", ((0, 2.0),)),
            LinearRow("h[1]", "L+", ((0, 3.0),)),
            LinearRow("g[1]", "L+", ((0, 4.0),)),
        ),
        groups=(Group("g", None, (0, 3), ()), Group("h", None, (1, 2), ())),
    )
    rebuilt = recompile(ir)
    assert rebuilt.equivalent(ir, ignore_row_order=True, compare_names=True)


def test_names_that_the_api_rejects_get_defaults() -> None:
    ir = ProblemIR(
        "odd",
        "MIN",
        (VarInfo("not a name"), VarInfo("x0")),
        rows=(LinearRow("row 1", "L=", ((0, 1.0), (1, 1.0))),),
        groups=(Group("bad name", None, (0,), ()),),
    )
    rebuilt = recompile(ir)
    assert rebuilt.equivalent(ir)
    assert [v.name for v in rebuilt.variables] == ["x0_", "x0"]
    assert [r.name for r in rebuilt.rows] == ["group0[0]"]
    assert [g.name for g in rebuilt.groups] == ["group0"]


# -- random models -------------------------------------------------------------------

_VTYPES: list[Literal["continuous", "integer", "binary"]] = [
    "continuous",
    "integer",
    "binary",
]


@st.composite
def random_models(draw: st.DrawFn) -> ms.Model:  # noqa: C901
    """A random model built with the public API (every feature WP1 compiles)."""
    m = ms.Model(draw(st.sampled_from(["model", "rnd"])))
    variables: list[ms.Var] = []
    for k in range(draw(st.integers(1, 4))):
        kind = draw(st.sampled_from(["scalar", "vector", "matrix"]))
        vtype = draw(st.sampled_from(_VTYPES))
        lb = 0.0 if vtype == "binary" else draw(st.sampled_from([-INF, -1.0, 0.0]))
        ub = 1.0 if vtype == "binary" else draw(st.sampled_from([INF, 2.0]))
        named = draw(st.booleans())
        if kind == "scalar":
            variables.append(
                m.add_var(f"s{k}" if named else None, vtype=vtype, lb=lb, ub=ub)
            )
        elif kind == "vector":
            options: list[int | list[int | str]] = [2, ["a", "b"], [3, "ä", 0]]
            labels = draw(st.sampled_from(options))
            variables.extend(
                m.add_vars(labels, f"v_{k}" if named else None, vtype=vtype)
            )
        else:
            X = m.add_matrix_var(draw(st.integers(1, 3)), f"M{k}" if named else None)
            entries = [v for _, _, v in X.entries()]
            m.set_vtype(entries[:: draw(st.integers(1, 3))], vtype)
            if vtype != "binary":  # mixed bounds within one matrix
                m.set_bounds(entries[0], lb=lb, ub=ub)
            variables.extend(entries)
    coef = st.integers(-3, 3).filter(bool).map(float)

    def linear() -> ms.LinExpr:
        chosen = draw(
            st.lists(st.sampled_from(variables), min_size=1, max_size=3, unique_by=id)
        )
        return ms.quicksum(draw(coef) * v for v in chosen) + draw(coef)

    def constraint() -> ms.LinearConstraint | ms.PsdConstraint:
        if draw(st.booleans()):
            expr = linear()
            sense = draw(st.sampled_from(["==", "<=", ">="]))
            return (
                expr == 0
                if sense == "=="
                else expr <= 0
                if sense == "<="
                else expr >= 0
            )
        n = draw(st.integers(1, 3))
        if draw(st.integers(0, 9)) == 0:  # zero matrix: block with empty h and d
            return ms.matrix([[0.0] * n for _ in range(n)]) >> 0
        lower = [
            [linear() if draw(st.booleans()) else draw(coef) for _ in range(i + 1)]
            for i in range(n)
        ]
        return (
            ms.matrix(
                [[lower[max(i, j)][min(i, j)] for j in range(n)] for i in range(n)]
            )
            >> 0
        )

    for k in range(draw(st.integers(0, 6))):
        how = draw(
            st.sampled_from(
                ["unnamed", "ungrouped", "single", "list", "latex", "empty"]
            )
        )
        latex = r"\sum_i a_i \text{für alle } i" if how == "latex" else None
        if how == "unnamed":
            m.add_constraint(constraint())
        elif how == "ungrouped":
            m.add_constraint(constraint(), name=f"r{k}", group=False)
        elif how == "single":
            m.add_constraint(
                constraint(), name=f"k{k}", latex=draw(st.sampled_from([None, "t"]))
            )
        else:
            size = 0 if how == "empty" else draw(st.integers(1, 3))
            m.add_constraint(
                [constraint() for _ in range(size)], name=f"grp{k}", latex=latex
            )
    objective = draw(st.sampled_from(["none", "min", "max"]))
    if objective == "min":
        m.optimize(linear())
    elif objective == "max":
        m.optimize(linear(), sense="max")
    return m


@settings(max_examples=150, deadline=None)
@given(random_models())
def test_random_models_round_trip_with_names(model: ms.Model) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MisdpWarning)
        ir = model.compile()
    assert_round_trip(ir)


def test_group_with_latex_but_no_name_renames_members() -> None:
    # documented gap: Model.add_constraint(list, latex=...) names members c0, c1 and the
    # group group0; the rebuild passes name="group0", so members become group0[k]
    m = ms.Model("latex_only")
    x = m.add_var("x")
    m.add_constraint([x >= 0, x <= 1], latex=r"0 \le x \le 1")
    m.optimize(x)
    ir = m.compile()
    rebuilt = recompile(ir)
    assert rebuilt.equivalent(ir)
    assert [r.name for r in ir.rows] == ["c0", "c1"]
    assert [r.name for r in rebuilt.rows] == ["group0[0]", "group0[1]"]
