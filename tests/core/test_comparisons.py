"""Comparison operators and linear constraints (WP1 task 3, step 20).

``==``, ``<=`` and ``>=`` between ``Var``, ``LinExpr`` and numbers, in both
directions; ``ChainedComparisonError`` (pitfall 3); constant-only constraints
(master 6); ``Model.add_constraint`` with comparisons, lists and generators.
"""

# ruff: noqa: SIM300  (numbers on the left are what these tests are about)
from __future__ import annotations

import re
import warnings
from collections.abc import Callable

import numpy as np
import pytest

import misdp as ms
from misdp.errors import (
    ChainedComparisonError,
    DimensionError,
    InfeasibleConstantConstraintError,
    ModelMismatchError,
    NonFiniteCoefficientError,
    TrivialConstraintWarning,
    UnsupportedConstruct,
)
from misdp.ir import LinearRow

CHAIN_MESSAGE = (
    "Constraint '{text}': a constraint has no truth value; this happens with a "
    "chained comparison such as 0 <= x <= 1 or when a constraint is used in if, "
    "and, or, not or 'in'. Use bounds (add_var(..., lb=0, ub=1) or set_bounds) or "
    "two separate constraints, e.g. m.add_constraint([x >= 0, x <= 1])."
)
BOOL_HINT = (
    "Python evaluated the comparison to True or False before misdp saw it: at least "
    "one side must be a variable or an expression (not only numbers), and the other "
    "side a number, variable or expression. Compare vectors entry by entry."
)


def raises[E: Exception](error: type[E], message: str) -> pytest.RaisesExc[E]:
    """Expect ``error`` with exactly ``message`` (hint included)."""
    return pytest.raises(error, match=f"^{re.escape(message)}$")


@pytest.fixture
def xy() -> tuple[ms.Model, ms.Var, ms.Var]:
    m = ms.Model("m")
    return m, m.add_var("x"), m.add_var("y")


def terms(c: ms.LinearConstraint) -> tuple[str, dict[str, float], float]:
    expr = c.expr
    coefs = {var.name: coef for var, coef in expr.coefficients().items()}
    return c.sense, coefs, expr.constant


# -- operators in both directions -----------------------------------------------

CASES: list[tuple[str, Callable[..., object], tuple[str, dict[str, float], float]]] = [
    ("x == y", lambda x, y: x == y, ("==", {"x": 1.0, "y": -1.0}, 0.0)),
    ("x <= y", lambda x, y: x <= y, ("<=", {"x": 1.0, "y": -1.0}, 0.0)),
    ("x >= y", lambda x, y: x >= y, (">=", {"x": 1.0, "y": -1.0}, 0.0)),
    ("x == 3", lambda x, y: x == 3, ("==", {"x": 1.0}, -3.0)),
    ("x <= 3", lambda x, y: x <= 3, ("<=", {"x": 1.0}, -3.0)),
    ("x >= 3", lambda x, y: x >= 3, (">=", {"x": 1.0}, -3.0)),
    # number on the left: Python calls the reflected method of the variable
    ("3 == x", lambda x, y: 3 == x, ("==", {"x": 1.0}, -3.0)),
    ("3 <= x", lambda x, y: 3 <= x, (">=", {"x": 1.0}, -3.0)),
    ("3 >= x", lambda x, y: 3 >= x, ("<=", {"x": 1.0}, -3.0)),
    (
        "2*x + 1 >= y - 4",
        lambda x, y: 2 * x + 1 >= y - 4,
        (">=", {"x": 2.0, "y": -1.0}, 5.0),
    ),
    ("2*x == y + 1", lambda x, y: 2 * x == y + 1, ("==", {"x": 2.0, "y": -1.0}, -1.0)),
    # LinExpr on the left, Var on the right: reflected to y >= 2*x + 1
    ("2*x + 1 <= y", lambda x, y: 2 * x + 1 <= y, ("<=", {"x": 2.0, "y": -1.0}, 1.0)),
    ("y >= 2*x", lambda x, y: y >= 2 * x, (">=", {"x": -2.0, "y": 1.0}, 0.0)),
    ("1.5 <= x + y", lambda x, y: 1.5 <= x + y, (">=", {"x": 1.0, "y": 1.0}, -1.5)),
    ("x - x <= 1", lambda x, y: x - x <= 1, ("<=", {}, -1.0)),
    ("x == x", lambda x, y: x == x, ("==", {}, 0.0)),
    ("np.float64 <= x", lambda x, y: np.float64(2.5) <= x, (">=", {"x": 1.0}, -2.5)),
    ("x == np.int64", lambda x, y: x == np.int64(2), ("==", {"x": 1.0}, -2.0)),
]


@pytest.mark.parametrize(
    ("text", "build", "expected"), CASES, ids=[c[0] for c in CASES]
)
def test_comparison_stores_lhs_minus_rhs(
    xy: tuple, text: str, build: Callable[..., object], expected: tuple
) -> None:
    _, x, y = xy
    c = build(x, y)
    assert isinstance(c, ms.LinearConstraint)
    assert terms(c) == expected


@pytest.mark.parametrize("sense", ["==", "<=", ">="])
def test_expression_compared_with_var_keeps_order(xy: tuple, sense: str) -> None:
    # LinExpr handles a Var on the right itself, so the user's order is kept
    _, x, y = xy
    c = {"==": (2 * x) == y, "<=": (2 * x) <= y, ">=": (2 * x) >= y}[sense]
    assert terms(c) == (sense, {"x": 2.0, "y": -1.0}, 0.0)


def test_operands_are_not_changed(xy: tuple) -> None:
    _, x, y = xy
    e = 2 * x + 1
    c = e <= y
    assert e.constant == 1.0
    assert {v.name: k for v, k in e.coefficients().items()} == {"x": 2.0}
    assert c.expr is not e


def test_constraint_from_two_models() -> None:
    m1, m2 = ms.Model("a"), ms.Model("b")
    x, z = m1.add_var("x"), m2.add_var("z")
    with raises(
        ModelMismatchError,
        "Expression 'x <= z': combines variables of two different models ('a' and "
        "'b'). Build each expression from the variables of one model.",
    ):
        _ = x <= z


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_non_finite_right_hand_side(xy: tuple, value: float) -> None:
    _, x, _ = xy
    with pytest.raises(NonFiniteCoefficientError):
        _ = x <= value


def test_comparison_with_matrix_raises_dimension_error(xy: tuple) -> None:
    m, x, _ = xy
    X = m.add_matrix_var(2, "X")
    with pytest.raises(DimensionError):
        _ = x == X
    with pytest.raises(DimensionError):
        _ = (x + 1) <= X + 0
    with pytest.raises(DimensionError):
        _ = x <= X


def test_unsupported_operand_types(xy: tuple) -> None:
    _, x, _ = xy
    with pytest.raises(TypeError):
        _ = x <= "a"  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = x >= True  # bools are not numbers here, as in arithmetic
    # == falls back to identity, which Model.add_constraint then reports (see below)
    assert (x == "a") is False  # type: ignore[comparison-overlap]
    assert (x == None) is False  # noqa: E711


# -- chained comparisons and truth values (pitfall 3) ---------------------------


def test_chained_comparison_raises(xy: tuple) -> None:
    _, x, _ = xy
    with raises(ChainedComparisonError, CHAIN_MESSAGE.format(text="x >= 0")):
        _ = 0 <= x <= 1


def test_chained_comparison_names_the_first_comparison(xy: tuple) -> None:
    _, x, y = xy
    with raises(ChainedComparisonError, CHAIN_MESSAGE.format(text="x - y - 1 <= 0")):
        _ = x + 0 <= y + 1 <= 5


@pytest.mark.parametrize(
    "use",
    [
        lambda c: bool(c),
        lambda c: not c,
        lambda c: c and True,
        lambda c: 1 if c else 0,
    ],
    ids=["bool", "not", "and", "if"],
)
def test_constraint_has_no_truth_value(
    xy: tuple, use: Callable[[object], object]
) -> None:
    _, x, y = xy
    with raises(ChainedComparisonError, CHAIN_MESSAGE.format(text="x - y == 0")):
        use(x == y)


def test_in_on_variables_raises(xy: tuple) -> None:
    # pitfall 2: list membership compares with ==, unless it is the same object
    _, x, y = xy
    assert x in [x]
    with pytest.raises(ChainedComparisonError):
        _ = x in [y]


def test_variables_still_work_as_dict_keys(xy: tuple) -> None:
    _, x, y = xy
    d = {x: 1, y: 2}
    assert d[x] == 1 and d[y] == 2
    assert len({x, y, x}) == 2


# -- Model.add_constraint with comparisons --------------------------------------


def test_add_generator_of_comparisons(xy: tuple) -> None:
    m, _, _ = xy
    v = m.add_vars(3, "v", lb=0)
    group = m.add_constraint(
        (v[i] <= v[i + 1] for i in range(2)), name="chain", latex="v_i <= v_{i+1}"
    )
    assert [c.sense for c in group.members] == ["<=", "<="]
    m.optimize(v.sum())
    ir = m.compile()
    assert [row.name for row in ir.rows] == ["chain[0]", "chain[1]"]
    assert ir.groups[0].rows == (0, 1)


def test_add_list_mixed_with_psd(xy: tuple) -> None:
    m, x, y = xy
    X = m.add_matrix_var(2, "X")
    m.add_constraint([X >> 0, x + y >= 1, X[0, 1] == x], name="mix")
    m.optimize(x)
    ir = m.compile()
    assert [(r.name, r.cone) for r in ir.rows] == [("mix[2]", "L="), ("mix[1]", "L+")]
    assert ir.psd[0].name == "mix[0]"


def test_sign_convention_end_to_end(xy: tuple) -> None:
    m, x, y = xy
    m.add_constraint(x >= 5, name="a")
    m.add_constraint(5 >= x, name="b")
    m.add_constraint(x <= y, name="c")
    m.add_constraint(2 == x + y, name="d")
    m.optimize(x)
    rows = m.compile().rows
    assert rows == (
        LinearRow("d", "L=", ((0, 1.0), (1, 1.0)), -2.0),
        LinearRow("a", "L+", ((0, 1.0),), -5.0),
        LinearRow("b", "L-", ((0, 1.0),), -5.0),
        LinearRow("c", "L-", ((0, 1.0), (1, -1.0)), 0.0),
    )


@pytest.mark.parametrize(
    "value", [True, False, np.bool_(True)], ids=["True", "False", "np.bool_"]
)
def test_add_bool_explains_python_comparison(xy: tuple, value: object) -> None:
    m, _, _ = xy
    type_name = type(value).__name__
    with raises(
        UnsupportedConstruct,
        f"Model 'm': add_constraint() expects a constraint or an iterable of "
        f"constraints, got {type_name}. {BOOL_HINT}",
    ):
        m.add_constraint(value)  # type: ignore[arg-type]


def test_add_comparison_of_numbers_or_strings(xy: tuple) -> None:
    m, x, _ = xy
    with pytest.raises(UnsupportedConstruct, match="Python evaluated the comparison"):
        m.add_constraint(1 == 1)  # type: ignore[arg-type]
    with pytest.raises(UnsupportedConstruct, match="Python evaluated the comparison"):
        m.add_constraint(x == "1")  # type: ignore[arg-type, comparison-overlap]
    assert m.constraints == ()


# -- constant-only constraints (master 6) ----------------------------------------


@pytest.mark.parametrize(
    ("build", "text"),
    [
        (lambda x: x - x >= 1, "-1 >= 0"),
        (lambda x: ms.quicksum([]) == 2, "-2 == 0"),
        (lambda x: 0 * x <= -0.5, "0.5 <= 0"),
    ],
    ids=["x-x>=1", "empty sum == 2", "0*x <= -0.5"],
)
def test_false_constant_constraint(
    xy: tuple, build: Callable[[ms.Var], ms.LinearConstraint], text: str
) -> None:
    m, x, _ = xy
    m.add_constraint(build(x), name="k")
    m.optimize(x)
    with raises(
        InfeasibleConstantConstraintError,
        f"Constraint 'k': the constraint has no variables and is false ({text}). "
        "Check the data of this constraint; a constraint without variables must hold "
        "for the model to be feasible.",
    ):
        m.compile()


def test_true_constant_constraint_is_dropped_with_warning(xy: tuple) -> None:
    m, x, y = xy
    m.add_constraint([x - x <= 1, 0.1 + 0.2 + 0 * y == 0.3 + x - x, x >= 0], name="g")
    m.optimize(x)
    with pytest.warns(TrivialConstraintWarning) as record:
        ir = m.compile()
    assert len(record) == 1
    assert str(record[0].message) == (
        "Model 'm': dropped 2 constraints without variables that always hold: "
        "'g[0]', 'g[1]'."
    )
    assert [row.name for row in ir.rows] == ["g[2]"]
    assert ir.groups[0].rows == (0,)


def test_no_warning_without_constant_constraints(xy: tuple) -> None:
    m, x, _ = xy
    m.add_constraint(x >= 0)
    m.optimize(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.compile()
