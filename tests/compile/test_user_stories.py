"""Acceptance criteria of the WP1 user stories, end to end (WP1 task 8, step 24).

One test per criterion that the other test modules do not already cover from
model to CBF text. The table "US criterion -> test" in ``docs/plan/status/wp1.md``
lists these tests together with the existing ones.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest

import misdp as ms
from tests.examples.test_examples import _load_harness

# -- helpers -------------------------------------------------------------------------


def cbf_sections(text: str) -> dict[str, list[str]]:
    """Split CBF text (without comments) into ``{keyword: data lines}``."""
    sections: dict[str, list[str]] = {}
    for block in text.strip().split("\n\n"):
        keyword, *lines = block.splitlines()
        sections[keyword] = lines
    return sections


def cbf_of(model: ms.Model) -> dict[str, list[str]]:
    return cbf_sections(model.to_cbf(annotate=False))


# -- US-01: scalar and matrix variables ----------------------------------------------


def test_us01_ac1_scalar_variable_is_continuous_and_named() -> None:
    m = ms.Model()
    x = m.add_var("x")
    assert m.variables == (x,)
    assert (x.name, x.vtype) == ("x", "continuous")


def test_us01_ac2_matrix_variable_entries_by_index() -> None:
    m = ms.Model()
    X = m.add_matrix_var(3, "X")
    assert X.size == 3
    assert len(m.variables) == 6  # one variable per lower-triangle entry (D2)
    assert X[2, 0].name == "X[2,0]"


def test_us01_ac3_symmetric_entries_are_the_same_object() -> None:
    m = ms.Model()
    X = m.add_matrix_var(["a", "b", "c"], "X")
    for i in X.labels:
        for j in X.labels:
            assert X[i, j] is X[j, i]


def test_us01_ac4_bounds_reach_ir_and_cbf() -> None:
    m = ms.Model()
    x = m.add_var("x", lb=-1, ub=4)
    y = m.add_var("y", lb=2)
    m.optimize(x + y)
    ir = m.compile()
    assert [(v.lb, v.ub) for v in ir.variables] == [(-1.0, 4.0), (2.0, float("inf"))]
    cbf = cbf_of(m)
    # W4: two lower-bound rows (L+), then one upper-bound row (L-)
    assert cbf["CON"] == ["3 2", "L+ 2", "L- 1"]
    assert cbf["ACOORD"] == ["3", "0 0 1.0", "1 1 1.0", "2 0 1.0"]
    assert cbf["BCOORD"] == ["3", "0 1.0", "1 -2.0", "2 -4.0"]


# -- US-03: linear constraints ---------------------------------------------------------


def test_us03_ac1_expressions_from_sums_over_iterables() -> None:
    m = ms.Model()
    v = m.add_vars(3, "v")
    expr = 2 * v[0] - v[1] + sum(v[i] for i in range(3)) + 1
    assert isinstance(expr, ms.LinExpr)
    assert {k.name: c for k, c in expr.coefficients().items()} == {
        "v[0]": 3.0,
        "v[2]": 1.0,
    }
    assert expr.constant == 1.0


@pytest.mark.parametrize("sense", ["==", "<=", ">="])
def test_us03_ac2_comparison_of_two_expressions_is_stored(sense: str) -> None:
    m = ms.Model()
    x, y = m.add_var("x"), m.add_var("y")
    lhs, rhs = 2 * x + 1, y - 3
    constraint = {"==": lhs == rhs, "<=": lhs <= rhs, ">=": lhs >= rhs}[sense]
    m.add_constraint(constraint, name="c")
    assert len(m.constraints) == 1 and m.constraints[0] is constraint
    assert isinstance(constraint, ms.LinearConstraint)
    assert constraint.sense == sense
    assert repr(constraint) == f"<LinearConstraint 2*x - y {sense} -4>"


def test_us03_ac3_one_constraint_per_element_of_an_index_set() -> None:
    E = [(0, 1), (1, 2), (0, 2)]
    m = ms.Model()
    X = m.add_matrix_var(3, "X")
    group = m.add_constraint((X[u, v] == 0 for u, v in E), name="edge")
    m.optimize(0)
    assert len(group.members) == len(m.constraints) == 3
    assert [row.name for row in m.compile().rows] == ["edge[0]", "edge[1]", "edge[2]"]


def test_us03_ac4_constant_is_moved_to_the_right_hand_side() -> None:
    # x + 2 <= 5  ->  x - 3 in L-  (CBF: a·x + b in K, b = -3)
    m = ms.Model()
    x = m.add_var("x")
    m.add_constraint(x + 2 <= 5)
    m.add_constraint(2 * x - 1 >= x + 4)  # x - 5 in L+
    m.optimize(x)
    cbf = cbf_of(m)
    assert cbf["CON"] == ["2 2", "L+ 1", "L- 1"]
    assert cbf["ACOORD"] == ["2", "0 0 1.0", "1 0 1.0"]
    assert cbf["BCOORD"] == ["2", "0 -5.0", "1 -3.0"]


# -- US-04: objective ------------------------------------------------------------------


def test_us04_ac1_minimize_writes_objsense_min_and_coefficients() -> None:
    m = ms.Model()
    x, y = m.add_var("x", lb=0), m.add_var("y", lb=0)
    m.optimize(3 * x - y + 2)
    cbf = cbf_of(m)
    assert cbf["OBJSENSE"] == ["MIN"]
    assert cbf["OBJACOORD"] == ["2", "0 3.0", "1 -1.0"]
    assert cbf["OBJBCOORD"] == ["2.0"]


def test_us04_ac2_and_ac3_maximize_trace_refers_to_diagonal_entries() -> None:
    m = ms.Model()
    X = m.add_matrix_var(3, "X", vtype="binary")
    m.add_constraint(X >> 0)
    m.optimize(ms.trace(X), sense="max")
    cbf = cbf_of(m)
    assert cbf["OBJSENSE"] == ["MAX"]
    # entries in creation order X[0,0], X[1,0], X[1,1], X[2,0], X[2,1], X[2,2] (I6)
    diagonal = [X[i, i].index for i in range(3)]
    assert diagonal == [0, 2, 5]
    assert cbf["OBJACOORD"] == ["3", *(f"{k} 1.0" for k in diagonal)]


# -- US-05: integer and binary scalar variables ------------------------------------


def test_us05_ac1_integer_variable_is_in_int_section() -> None:
    m = ms.Model()
    m.add_var("x")
    m.add_var("n", vtype="integer")
    m.optimize(0)
    assert cbf_of(m)["INT"] == ["1", "1"]


def test_us05_ac2_binary_is_integer_with_bounds_zero_and_one() -> None:
    m = ms.Model()
    b = m.add_var("b", vtype="binary")
    m.optimize(b)
    assert (b.lb, b.ub) == (0.0, 1.0)
    cbf = cbf_of(m)
    assert cbf["INT"] == ["1", "0"]
    assert cbf["CON"] == ["2 2", "L+ 1", "L- 1"]
    assert cbf["BCOORD"] == ["1", "1 -1.0"]  # 0 is omitted (W6)


# -- US-06: integer and binary matrix variables ------------------------------------
# Deviation by design (master D2): the entries of a matrix variable *are* the scalar
# variables, so integrality needs no helper variables and no coupling rows. AC1 holds
# in the sense of the story: one scalar integer variable per triangle entry.


def test_us06_ac1_integer_matrix_has_one_integer_variable_per_entry() -> None:
    m = ms.Model()
    X = m.add_matrix_var(3, "X", vtype="integer")
    m.add_constraint(X >> 0)
    m.optimize(ms.trace(X))
    cbf = cbf_of(m)
    assert cbf["VAR"] == ["6 1", "F 6"]
    assert cbf["INT"] == ["6", "0", "1", "2", "3", "4", "5"]
    assert "CON" not in cbf  # no coupling rows


def test_us06_ac2_no_helper_variables_or_constraints_are_visible() -> None:
    m = ms.Model()
    X = m.add_matrix_var(3, "X", vtype="binary")
    psd = m.add_constraint(X >> 0, name="psd")
    # compare with `is`: `==` on variables builds constraints (pitfall 2)
    entries = [v for _, _, v in X.entries()]
    assert all(a is b for a, b in zip(m.variables, entries, strict=True))
    assert all(a is b for a, b in zip(m.constraints, psd.members, strict=True))


def test_us06_ac3_binary_matrix_entries_are_integer_in_zero_one() -> None:
    m = ms.Model()
    X = m.add_matrix_var(2, "X", vtype="binary")
    m.add_constraint(X >> 0)
    m.optimize(ms.trace(X), sense="max")
    ir = m.compile()
    assert all(v.integer and (v.lb, v.ub) == (0.0, 1.0) for v in ir.variables)
    cbf = cbf_of(m)
    assert cbf["INT"] == ["3", "0", "1", "2"]
    assert cbf["CON"] == ["6 2", "L+ 3", "L- 3"]  # bound rows only


def test_us06_only_some_entries_integer() -> None:
    # edge case "only some entries integer": supported via set_vtype (master 6)
    m = ms.Model()
    X = m.add_matrix_var(3, "X")
    m.set_vtype(X.diagonal(), "integer")
    m.add_constraint(X >> 0)
    m.optimize(ms.trace(X))
    assert cbf_of(m)["INT"] == ["3", "0", "2", "5"]


@pytest.mark.slow
def test_us06_large_binary_matrix_exports() -> None:
    # edge case "large n": n(n+1)/2 = 45 150 variables, about 1 s and 3 MB
    n = 300
    m = ms.Model()
    X = m.add_matrix_var(n, "X", vtype="binary")
    m.add_constraint(X >> 0)
    m.optimize(ms.trace(X), sense="max")
    cbf = cbf_of(m)
    assert cbf["VAR"] == [f"{n * (n + 1) // 2} 1", f"F {n * (n + 1) // 2}"]
    assert cbf["INT"][0] == str(n * (n + 1) // 2)


# -- US-06 AC4: same optimum as the formulation with helpers, solved by SCIP-SDP -----


HARNESS = _load_harness()  # tools/run_scipsdp.py, the step 27 harness (#79)


def _solve(model: ms.Model, path: Path) -> float:
    """Return the optimum; the harness refuses any other outcome (#79)."""
    path.write_text(model.to_cbf(annotate=False), encoding="utf-8", newline="\n")
    value: float = HARNESS.solve(path, time_limit=120.0)
    return value


C5 = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]


def _theta_model(vtype: Literal["continuous", "binary"], *, helpers: bool) -> ms.Model:
    """Stable set in C5 with the lifted matrix [[1, x^T], [x, X]] >= 0.

    ``helpers=False``: ``X`` itself has ``vtype``. ``helpers=True``: the original
    formulation from US-06, a continuous ``X`` coupled to scalar helper variables
    ``z`` of ``vtype`` by one equality per triangle entry.
    """
    V = range(5)
    m = ms.Model(f"c5_{vtype}_{helpers}")
    X = m.add_matrix_var(5, "X", vtype="continuous" if helpers else vtype)
    if helpers:
        pairs = [(i, j) for i in V for j in V if i >= j]
        z = m.add_vars(len(pairs), "z", vtype=vtype)
        m.add_constraint(
            (X[i, j] == z[k] for k, (i, j) in enumerate(pairs)), name="couple"
        )
    m.add_constraint((X[u, v] == 0 for u, v in C5), name="edge")
    x = X.diagonal()
    m.add_constraint(
        ms.matrix([[1, *x], *([x[v], *(X[v, w] for w in V)] for v in V)]) >> 0
    )
    m.optimize(ms.quicksum(x), sense="max")
    return m


@pytest.mark.scipsdp
@pytest.mark.skipif(HARNESS.find_binary() is None, reason="SCIP-SDP binary not found")
def test_us06_ac4_binary_matrix_matches_helper_formulation(tmp_path: Path) -> None:
    # alpha(C5) = 2 with integrality; the relaxation gives theta(C5) = sqrt(5)
    direct = _solve(_theta_model("binary", helpers=False), tmp_path / "direct.cbf")
    helper = _solve(_theta_model("binary", helpers=True), tmp_path / "helper.cbf")
    relaxed = _solve(_theta_model("continuous", helpers=False), tmp_path / "relax.cbf")
    assert direct == pytest.approx(2.0, abs=1e-6)
    assert helper == pytest.approx(2.0, abs=1e-6)
    assert relaxed == pytest.approx(5**0.5, abs=1e-4)
