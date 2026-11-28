"""Operator mistakes raise a MisdpError, never Python's bare TypeError (issue #89).

The table covers every binary operator between misdp objects, numbers and numpy
arrays (at least one operand a misdp object). Each entry either works or raises a
``MisdpError`` subclass; ``==`` and ``!=`` never fall back to a plain bool.
Operands of other types (str, None, bool, list) keep Python's ``TypeError``,
which ``test_expressions.py`` and ``test_comparisons.py`` check.
"""

from __future__ import annotations

import operator
import re
import traceback
from collections.abc import Callable
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import misdp as ms
from misdp.errors import DimensionError, NonlinearExpressionError, UnsupportedConstruct

NONLINEAR = (
    "nonlinear expressions are not supported. Multiply and divide expressions only "
    "by numbers. Products of variables need an extra variable and linearization "
    "constraints."
)
VECTOR_HINT = (
    "Work entry by entry, e.g. m.add_constraint(y[i] <= 1 for i in y.labels); "
    "c @ y gives a weighted sum."
)

BINARY: dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "**": operator.pow,
    "@": operator.matmul,
    ">>": operator.rshift,
    "<<": operator.lshift,
    "==": operator.eq,
    "!=": operator.ne,
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
}
UNARY: dict[str, Callable[[Any], Any]] = {
    "-": operator.neg,
    "+": operator.pos,
    "abs": abs,
    "~": operator.invert,
}

_m = ms.Model("t")
_x = _m.add_var("x")
_X = _m.add_matrix_var(2, "X")
MISDP: dict[str, object] = {
    "Var": _x,
    "LinExpr": 2 * _x + 1,
    "constant LinExpr": _x - _x + 3,
    "VarVector": _m.add_vars(2, "y"),
    "SymMatrixVar": _X,
    "MatExpr": _X + np.eye(2),
    "constant MatExpr": ms.matrix([[1, 0], [0, 1]]),
}
OTHER: dict[str, object] = {
    "int": 2,
    "float": 2.5,
    "zero": 0,
    "np.float64": np.float64(2.0),
    "complex": 1j,
    "1-D array": np.ones(2),
    "1-D array, wrong length": np.ones(3),
    "2-D array": np.eye(2),
    "2-D array, wrong size": np.eye(3),
}
OPERANDS = MISDP | OTHER
TABLE = [
    pytest.param(left, op, right, id=f"{left} {op} {right}")
    for left in OPERANDS
    for right in OPERANDS
    if left in MISDP or right in MISDP
    for op in BINARY
]


def raises[E: Exception](error: type[E], message: str) -> pytest.RaisesExc[E]:
    """Expect ``error`` with exactly ``message`` (hint included)."""
    return pytest.raises(error, match=f"^{re.escape(message)}$")


def _check_error(err: ms.MisdpError) -> None:
    """Errors of the new operator path (core/operators.py) must carry a hint."""
    frames = traceback.extract_tb(err.__traceback__)
    if any(frame.filename.endswith("operators.py") for frame in frames):
        assert err.hint, f"no hint: {err}"


@pytest.mark.parametrize(("left", "op", "right"), TABLE)
def test_operator_table(left: str, op: str, right: str) -> None:
    try:
        result = BINARY[op](OPERANDS[left], OPERANDS[right])
    except ms.MisdpError as err:  # a TypeError fails the test
        _check_error(err)
        return
    assert not isinstance(result, bool | np.bool_), f"silently gave {result!r}"


@pytest.mark.parametrize("op", UNARY)
@pytest.mark.parametrize("operand", MISDP)
def test_unary_operators(op: str, operand: str) -> None:
    try:
        UNARY[op](OPERANDS[operand])
    except ms.MisdpError as err:
        _check_error(err)


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (lambda o: o.X @ o.X, NonlinearExpressionError, f"'X @ X': {NONLINEAR}"),
        (lambda o: o.x @ o.x, NonlinearExpressionError, f"'x @ x': {NONLINEAR}"),
        # #225: VarVector @ an operand with variables, in the user's order
        (lambda o: o.x @ o.y, NonlinearExpressionError, f"'x @ y': {NONLINEAR}"),
        (lambda o: o.y @ o.x, NonlinearExpressionError, f"'y @ x': {NONLINEAR}"),
        (
            lambda o: (2 * o.x + 1) @ o.y,
            NonlinearExpressionError,
            f"'(2*x + 1) @ y': {NONLINEAR}",
        ),
        (
            lambda o: o.y @ (2 * o.x + 1),
            NonlinearExpressionError,
            f"'y @ (2*x + 1)': {NONLINEAR}",
        ),
        (lambda o: o.X @ o.y, NonlinearExpressionError, f"'X @ y': {NONLINEAR}"),
        (lambda o: o.y @ o.X, NonlinearExpressionError, f"'y @ X': {NONLINEAR}"),
        (
            lambda o: (o.X + o.X) @ o.y,
            NonlinearExpressionError,
            f"'(X + X) @ y': {NONLINEAR}",
        ),
        (lambda o: o.y @ o.z, NonlinearExpressionError, f"'y @ z': {NONLINEAR}"),
        (
            lambda o: o.y @ [o.x, o.x],
            NonlinearExpressionError,
            f"'y @ list': {NONLINEAR}",
        ),
        # a matrix or vector variable in a list counts as a variable too
        (
            lambda o: o.y @ [o.X, 1],
            NonlinearExpressionError,
            f"'y @ list': {NONLINEAR}",
        ),
        (
            lambda o: o.y @ [o.z, 1],
            NonlinearExpressionError,
            f"'y @ list': {NONLINEAR}",
        ),
        (
            lambda o: [o.z, 1] @ o.y,
            NonlinearExpressionError,
            f"'list @ y': {NONLINEAR}",
        ),
        (lambda o: o.y * o.y, NonlinearExpressionError, f"'y * y': {NONLINEAR}"),
        (lambda o: o.y**2, NonlinearExpressionError, f"'y ** 2': {NONLINEAR}"),
        (lambda o: o.X**2, NonlinearExpressionError, f"'X ** 2': {NONLINEAR}"),
        (
            lambda o: o.X + o.y,
            DimensionError,
            "'X + y': cannot combine a 2x2 matrix with a vector of length "
            f"2. {VECTOR_HINT}",
        ),
        (
            lambda o: o.m.add_constraint(o.y >= np.ones(3)),
            DimensionError,
            "'y >= array of shape (3,)': cannot combine a vector of length "
            f"2 with an array of shape (3,). {VECTOR_HINT}",
        ),
    ],
)
def test_issue_89_examples(
    build: Callable[[Any], object], error: type[Exception], message: str
) -> None:
    m = ms.Model("d")
    o = SimpleNamespace(
        m=m,
        x=m.add_var("x"),
        X=m.add_matrix_var(2, "X"),
        y=m.add_vars(2, "y"),
        z=m.add_vars(2, "z"),
    )
    with raises(error, f"Expression {message}"):
        build(o)


@pytest.mark.parametrize("name", ["LinExpr", "MatExpr"])
def test_matmul_with_a_constant_operand_is_unsupported(name: str) -> None:
    # #225: only an operand with variables makes @ nonlinear
    m = ms.Model("d")
    x, y = m.add_var("x"), m.add_vars(2, "y")
    constant: Any = x - x + 3 if name == "LinExpr" else ms.matrix([[1, 0], [0, 1]])
    message = (
        f"Vector variable 'y': cannot multiply with {name} using @; the array must "
        "hold numbers. Products of variables are not supported; use a numeric array."
    )
    with raises(UnsupportedConstruct, message):
        constant @ y
    with raises(UnsupportedConstruct, message):
        y @ constant


def test_matmul_with_a_list_of_constant_expressions() -> None:
    # a constant expression in a list counts as its number (#246)
    m = ms.Model("d")
    x, y = m.add_var("x"), m.add_vars(2, "y")
    expected = (y @ [1.0, 2.0]).coefficients()  # type: ignore[operator]
    assert ([x - x + 1, 2.0] @ y).coefficients() == expected  # type: ignore[operator]
    assert (y @ [x - x + 1, 2.0]).coefficients() == expected  # type: ignore[operator]


def test_other_mistakes_have_hints() -> None:
    m = ms.Model("d")
    x = m.add_var("x")
    y = m.add_vars(2, "y")
    with raises(
        UnsupportedConstruct,
        "Expression 'x < 1': strict inequalities are not supported. Use <= or >=. "
        "For an integer variable, x < 3 is x <= 2.",
    ):
        _ = x < 1  # type: ignore[operator]
    with raises(
        UnsupportedConstruct,
        "Expression '2 * y': vector variables support no operators except @. "
        f"{VECTOR_HINT}",
    ):
        _ = 2 * y  # type: ignore[operator]
    with raises(
        DimensionError,
        "Expression 'x >> 0': >> builds a PSD constraint and needs a matrix variable "
        "or matrix expression on one side. For a scalar write x >= 0; for a 1x1 "
        "matrix write ms.matrix([[x]]) >> 0.",
    ):
        _ = x >> 0  # type: ignore[operator]
    with raises(
        UnsupportedConstruct,
        "Expression 'abs(x)': abs() is not supported. For |x| <= t add the two "
        "constraints x <= t and -x <= t.",
    ):
        abs(x)  # type: ignore[arg-type]


def test_unknown_number_types_keep_type_error() -> None:
    # Decimal is a numbers.Number but no number misdp accepts: Python's TypeError
    x = ms.Model().add_var("x")
    with pytest.raises(TypeError):
        x + Decimal(1)  # type: ignore[operator]


@pytest.mark.parametrize("other", ["a", None, True, Decimal(1), [1.0, 2.0]])
def test_comparisons_with_unknown_types_keep_python_behaviour(other: object) -> None:
    # review of #104: x < "a" raised UnsupportedConstruct and y == None raised,
    # while x <= "a" and x + None kept Python's TypeError
    m = ms.Model()
    x = m.add_var("x")
    y = m.add_vars(2, "y")
    for left, op, right in [(x, "<", other), (other, "<", x), (x, ">", other)]:
        with pytest.raises(TypeError):
            BINARY[op](left, right)
    assert (y == other) is False
    assert (other == y) is False
    assert (y != other) is True
    with pytest.raises(TypeError):
        _ = y <= other  # type: ignore[operator]


def test_base_class_keeps_slots_and_hashing() -> None:
    # Operand must not give Var a __dict__ (a 1000x1000 matrix has 500500 Vars)
    m = ms.Model()
    x = m.add_var("x")
    y = m.add_vars(2, "y")
    assert not hasattr(x, "__dict__")
    assert not hasattr(x + 1, "__dict__")
    assert {y: 1}[y] == 1  # VarVector raises on == but still hashes by identity


# Operators on constraints (issue #103). == and != keep identity semantics: the
# constraints of a model live in tuples and lists, whose in, index and == use them.
LOGICAL_HINT = (
    "Add each constraint with m.add_constraint(...). An either-or condition needs "
    "a binary variable."
)
ARITHMETIC_HINT = (
    "Do the arithmetic on the expressions and compare last, e.g. 2 * x + y <= 3 or "
    "X - A >> 0."
)
CHAINED_HINT = (
    "Use bounds (add_var(..., lb=0, ub=1) or set_bounds) or two separate "
    "constraints, e.g. m.add_constraint([x >= 0, x <= 1])."
)
CONSTRAINTS: dict[str, object] = {"LinearConstraint": _x <= 1, "PsdConstraint": _X >> 0}
WITH_CONSTRAINTS = OPERANDS | CONSTRAINTS
CONSTRAINT_TABLE = [
    pytest.param(left, op, right, id=f"{left} {op} {right}")
    for left in WITH_CONSTRAINTS
    for right in WITH_CONSTRAINTS
    if left in CONSTRAINTS or right in CONSTRAINTS
    for op in BINARY
    if op not in ("==", "!=")
]


@pytest.mark.parametrize(("left", "op", "right"), CONSTRAINT_TABLE)
def test_constraint_operator_table(left: str, op: str, right: str) -> None:
    with pytest.raises(ms.MisdpError) as info:  # a TypeError fails the test
        BINARY[op](WITH_CONSTRAINTS[left], WITH_CONSTRAINTS[right])
    assert info.value.hint, f"no hint: {info.value}"


@pytest.mark.parametrize("op", UNARY)
@pytest.mark.parametrize("operand", CONSTRAINTS)
def test_unary_operators_on_constraints(op: str, operand: str) -> None:
    with pytest.raises(UnsupportedConstruct) as info:
        UNARY[op](CONSTRAINTS[operand])
    assert info.value.hint


def test_issue_103_examples() -> None:
    m = ms.Model("d")
    x = m.add_var("x")
    X = m.add_matrix_var(2, "X")
    c, p = x <= 1, X >> 0
    cases: list[tuple[Callable[[], object], type[Exception], str]] = [
        (
            lambda: c & (x >= 0),  # type: ignore[operator]
            UnsupportedConstruct,
            "Constraint '(x <= 1) & (x >= 0)': the operator & is not supported for "
            f"constraints. {LOGICAL_HINT}",
        ),
        (
            lambda: c | (x >= 2),  # type: ignore[operator]
            UnsupportedConstruct,
            "Constraint '(x <= 1) | (x >= 2)': the operator | is not supported for "
            f"constraints. {LOGICAL_HINT}",
        ),
        (
            lambda: ~c,  # type: ignore[operator]
            UnsupportedConstruct,
            "Constraint '~(x <= 1)': the operator ~ is not supported for "
            f"constraints. {LOGICAL_HINT}",
        ),
        (
            lambda: c + 1,  # type: ignore[operator]
            UnsupportedConstruct,
            "Constraint '(x <= 1) + 1': a constraint is not an expression, so + "
            f"cannot be applied to it. {ARITHMETIC_HINT}",
        ),
        (
            lambda: 2 * c,  # type: ignore[operator]
            UnsupportedConstruct,
            "Constraint '2 * (x <= 1)': a constraint is not an expression, so * "
            f"cannot be applied to it. {ARITHMETIC_HINT}",
        ),
        (
            lambda: -c,  # type: ignore[operator]
            UnsupportedConstruct,
            "Constraint '-(x <= 1)': a constraint is not an expression, so - "
            f"cannot be applied to it. {ARITHMETIC_HINT}",
        ),
        (
            lambda: abs(c),  # type: ignore[arg-type]
            UnsupportedConstruct,
            "Constraint 'abs(x <= 1)': a constraint is not an expression, so abs() "
            f"cannot be applied to it. {ARITHMETIC_HINT}",
        ),
        (
            lambda: p + p,  # type: ignore[operator]
            UnsupportedConstruct,
            "Constraint '(X >> 0) + (X >> 0)': a constraint is not an expression, so "
            f"+ cannot be applied to it. {ARITHMETIC_HINT}",
        ),
        (
            lambda: p & p,  # type: ignore[operator]
            UnsupportedConstruct,
            "Constraint '(X >> 0) & (X >> 0)': the operator & is not supported for "
            f"constraints. {LOGICAL_HINT}",
        ),
        (
            lambda: (0 <= x) <= 1,  # type: ignore[operator]  # noqa: SIM300
            ms.ChainedComparisonError,
            "Constraint '(x >= 0) <= 1': a constraint cannot be compared again; "
            "this happens with a chained comparison in parentheses, such as "
            f"(0 <= x) <= 1. {CHAINED_HINT}",
        ),
        (
            lambda: bool(p),
            UnsupportedConstruct,
            "Constraint 'X >> 0': a constraint has no truth value; this happens when "
            f"a constraint is used in if, and, or or not. {LOGICAL_HINT}",
        ),
    ]
    for build, error, message in cases:
        with raises(error, message):
            build()


def test_p_and_q_no_longer_drops_p() -> None:
    # before #103, `p and q` was q: m.add_constraint(p and q) silently added only q
    m = ms.Model("d")
    X = m.add_matrix_var(2, "X")
    Y = m.add_matrix_var(2, "Y")
    with pytest.raises(UnsupportedConstruct):
        m.add_constraint((X >> 0) and (Y >> 0))
    assert m.constraints == ()


def test_constraints_keep_identity_equality_and_hashing() -> None:
    m = ms.Model("d")
    x = m.add_var("x")
    X = m.add_matrix_var(2, "X")
    c, d, p = x <= 1, x <= 1, X >> 0
    assert c == c and c != d and p == p and p != c
    members = m.add_constraint([d, c, p], name="g").members
    assert c in members and members.index(p) == 2 and members.count(c) == 1
    assert m.constraints == (d, c, p)
    assert {c: 1, p: 2}[p] == 2
    assert (c == 1) is False and (x == c) is False and (np.eye(2) == p) is False
    # a matrix operand decides == on either side (#89): no identity fallback there
    with pytest.raises(DimensionError):
        _ = p == X
    assert not hasattr(c, "__dict__") and not hasattr(p, "__dict__")


@pytest.mark.parametrize("other", ["a", None, Decimal(1), [1.0, 2.0]])
def test_constraints_with_unknown_types_keep_type_error(other: object) -> None:
    m = ms.Model("d")
    c = m.add_var("x") <= 1
    for op in ("&", "+", "*", "<=", "<"):
        for left, right in ((c, other), (other, c)):
            with pytest.raises(TypeError):
                BINARY[op](left, right)
