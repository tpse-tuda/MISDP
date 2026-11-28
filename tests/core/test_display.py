"""Readable model output: ``Model.summary()`` and ``__repr__`` (WP1 task 7, step 22).

The two fixture models (master 5.4.1) are snapshot tests: the expected text is
written out in full, so any change to the output shows up in review.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import misdp as ms
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3


def beispiel_a() -> ms.Model:
    m = ms.Model("beispiel_a")
    y1 = m.add_var("y1", vtype="integer")
    y2 = m.add_var("y2", vtype="integer")
    m.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0)
    m.optimize(y1 + y2)
    return m


def stable_set() -> ms.Model:
    # master section 1, verbatim except for the final m.write
    E = [(0, 1), (1, 2)]
    m = ms.Model("stable_set")
    X = m.add_matrix_var(3, vtype="binary", name="X")
    m.add_constraint(X >> 0, name="psd")
    m.add_constraint((X[u, v] == 0 for u, v in E), name="edge",
          latex=r"X_{uv} = 0 \quad \forall \{u,v\} \in E")  # fmt: skip
    m.optimize(ms.trace(X), sense="max")
    return m


BEISPIEL_A_SUMMARY = """\
Model 'beispiel_a': 2 variables (2 integer), 0 linear constraints, 1 PSD constraint (2×2), minimize
minimize
  y1 + y2
subject to
  psd0: [[y1, 1.5], [1.5, y2]] >> 0
variables
  y1: integer
  y2: integer
key figures
  name: beispiel_a
  sense: MIN
  variables: 2
  integer_variables: 2
  rows_by_cone: L= 0, L+ 0, L- 0
  bound_rows: 0
  psd_blocks: [2]
  has_objective: True"""  # noqa: E501

STABLE_SET_SUMMARY = r"""Model 'stable_set': 6 variables (6 integer), 2 linear constraints, 1 PSD constraint (3×3), maximize
maximize
  X[0,0] + X[1,1] + X[2,2]
subject to
  psd: X >> 0
  edge: X_{uv} = 0 \quad \forall \{u,v\} \in E
    edge[0]: X[1,0] == 0
    edge[1]: X[2,1] == 0
variables
  X: symmetric 3×3 matrix, binary
key figures
  name: stable_set
  sense: MAX
  variables: 6
  integer_variables: 6
  rows_by_cone: L= 2, L+ 0, L- 0
  bound_rows: 12
  psd_blocks: [3]
  has_objective: True"""  # noqa: E501


# -- snapshots of the fixture models --


@pytest.mark.parametrize(
    ("build", "expected"),
    [(beispiel_a, BEISPIEL_A_SUMMARY), (stable_set, STABLE_SET_SUMMARY)],
    ids=["beispiel_a", "stable_set"],
)
def test_fixture_summary_snapshot(build: object, expected: str) -> None:
    m = build()  # type: ignore[operator]
    assert m.summary() == expected


@pytest.mark.parametrize(
    ("build", "ir"),
    [(beispiel_a, BEISPIEL_A), (stable_set, STABLE_SET_P3)],
    ids=["beispiel_a", "stable_set"],
)
def test_key_figures_match_ir_summary(build: object, ir: ms.ProblemIR) -> None:
    # the key figures block uses the keys and values of ProblemIR.summary()
    m = build()  # type: ignore[operator]
    expected = [f"  {key}: {value}" for key, value in ir.summary().items()]
    expected[4] = "  rows_by_cone: " + ", ".join(
        f"{c} {n}" for c, n in ir.summary()["rows_by_cone"].items()
    )
    assert m.summary().splitlines()[-8:] == expected
    assert m.compile().summary() == ir.summary()


def test_fixture_reprs() -> None:
    assert repr(beispiel_a()) == (
        "<Model 'beispiel_a': 2 variables (2 integer), 0 linear constraints, "
        "1 PSD constraint (2×2), minimize>"
    )
    m = stable_set()
    assert repr(m) == (
        "<Model 'stable_set': 6 variables (6 integer), 2 linear constraints, "
        "1 PSD constraint (3×3), maximize>"
    )
    assert [repr(c) for c in m.constraints] == [
        "<PsdConstraint X >> 0>",
        "<LinearConstraint X[1,0] == 0>",
        "<LinearConstraint X[2,1] == 0>",
    ]


def test_summary_does_not_compile_or_warn() -> None:
    m = ms.Model()
    x = m.add_var("x")
    m.add_constraint(ms.matrix([[1.0]]) >> 0)  # compile() would warn twice
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text = m.summary()
        repr(m)
    assert text.splitlines()[0] == (
        "Model 'model': 1 variable, 0 linear constraints, 1 PSD constraint (1×1), "
        "no objective"
    )
    assert "  psd0: [[1]] >> 0" in text
    assert "  sense: MIN" in text
    assert "  has_objective: False" in text
    assert x.name == "x"


def test_empty_model() -> None:
    assert ms.Model("e").summary() == "\n".join(
        [
            "Model 'e': 0 variables, 0 linear constraints, 0 PSD constraints, "
            "no objective",
            "key figures",
            "  name: e",
            "  sense: MIN",
            "  variables: 0",
            "  integer_variables: 0",
            "  rows_by_cone: L= 0, L+ 0, L- 0",
            "  bound_rows: 0",
            "  psd_blocks: []",
            "  has_objective: False",
        ]
    )


# -- large models stay readable --


def test_large_model_is_capped() -> None:
    m = ms.Model("big")
    v = m.add_vars(500, "v", vtype="integer", lb=0, ub=3)
    s = [m.add_var(f"s{i}") for i in range(15)]
    m.add_constraint((v[i] + v[i + 1] <= 1 for i in range(499)), name="pair")
    for i in range(12):
        m.add_constraint(s[i] >= i)
    Y = m.add_matrix_var(20, "Y")
    for _ in range(12):
        m.add_constraint(Y >> 0)
    m.optimize(v.sum())
    lines = m.summary().splitlines()
    assert lines[0] == (
        "Model 'big': 725 variables (500 integer), 511 linear constraints, "
        "12 PSD constraints (20×20, 20×20, 20×20, ...), minimize"
    )
    assert lines[1:13] == [
        "minimize",
        "  v[0] + v[1] + v[2] + v[3] + ... (500 terms)",
        "subject to",
        "  pair:",
        "    pair[0]: v[0] + v[1] <= 1",
        "    pair[1]: v[1] + v[2] <= 1",
        "    pair[2]: v[2] + v[3] <= 1",
        "    ... (496 more constraints)",
        "  c0: s0 >= 0",
        "  c1: s1 >= 1",
        "  c2: s2 >= 2",
        "  c3: s3 >= 3",
    ]
    # 1 group + 9 single constraints shown; 523 - 499 - 9 = 15 more
    assert lines[17:20] == ["  c8: s8 >= 8", "  ... (15 more constraints)", "variables"]
    assert lines[20:22] == [
        "  v: vector of 500, integer, 0 <= v <= 3",
        "  s0: continuous",
    ]
    assert lines[30] == "  ... (7 more variables)"
    assert (
        lines[-2]
        == "  psd_blocks: [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, ... (2 more blocks)]"
    )
    assert len(lines) < 45
    assert "\n" not in repr(m)


# -- reprs: one short line each --


@pytest.fixture
def model() -> tuple[ms.Model, ms.Var, ms.Var]:
    m = ms.Model("m")
    x = m.add_var("x", vtype="integer", lb=0, ub=5)
    y = m.add_var("y")
    return m, x, y


def test_var_reprs(model: tuple) -> None:
    m, x, y = model
    z = m.add_var("z", lb=2, ub=2)
    w = m.add_var("w", ub=4)
    assert repr(x) == "<Var x: integer, 0 <= x <= 5>"
    assert repr(y) == "<Var y: continuous>"
    assert repr(z) == "<Var z: continuous, z == 2>"
    assert repr(w) == "<Var w: continuous, w <= 4>"
    v = m.add_vars(3, "v", lb=0)
    assert repr(v) == "<VarVector v: vector of 3, continuous, v >= 0>"
    m.set_vtype(v[1], "binary")
    assert repr(v) == "<VarVector v: vector of 3, mixed types>"
    X = m.add_matrix_var(2, "X", vtype="binary")
    assert repr(X) == "<SymMatrixVar X: symmetric 2×2 matrix, binary>"
    m.set_bounds(X[1, 0], ub=0)
    assert repr(X) == "<SymMatrixVar X: symmetric 2×2 matrix, binary, mixed bounds>"


def test_expression_and_constraint_reprs(model: tuple) -> None:
    _, x, y = model
    assert repr(2 * x - y + 1) == "<LinExpr 2*x - y + 1>"
    assert repr(x - x) == "<LinExpr 0>"
    # variables left, constant right, in the order the user wrote them
    assert repr(2 * x + 1 <= y) == "<LinearConstraint 2*x - y <= -1>"
    assert repr(5 <= x) == "<LinearConstraint x >= 5>"  # noqa: SIM300
    assert repr(x == 0) == "<LinearConstraint x == 0>"


def test_matrix_reprs(model: tuple) -> None:
    m, x, y = model
    X = m.add_matrix_var(4, "X")
    small = ms.matrix([[x, 1], [1, y]])
    assert repr(small) == "<MatExpr [[x, 1], [1, y]]>"
    assert repr(small >> 0) == "<PsdConstraint [[x, 1], [1, y]] >> 0>"
    assert repr(X >> 0) == "<PsdConstraint X >> 0>"
    assert repr(X - np.eye(4) >> 0) == "<PsdConstraint (X - 4x4 array) >> 0>"
    assert repr(X * 2) == "<MatExpr X * 2>"
    big = ms.matrix(np.ones((5, 5)).tolist())
    assert repr(big) == "<MatExpr matrix(5x5)>"
    long = ms.matrix([[3 * x + 2 * y + 1] * 3] * 3)
    assert repr(long) == "<MatExpr matrix(3x3)>"
    # quicksum builds matrix expressions without a text
    assert repr(ms.quicksum([X, X])) == "<MatExpr 4×4 matrix expression>"


def test_unnamed_group_repr(model: tuple) -> None:
    m, x, y = model
    assert (
        repr(m.add_constraint([x <= 1, y >= 2]))
        == "<ConstraintGroup (unnamed): 2 constraints>"
    )
    assert (
        repr(m.add_constraint([x <= 1], name="g"))
        == "<ConstraintGroup 'g': 1 constraint>"
    )
