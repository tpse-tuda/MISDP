"""Linear expressions (WP1 task 2, step 12): arithmetic, quicksum, numpy, errors.

The property tests build random expression trees twice: with the misdp API and
with a plain dict-based reference that applies the same float operations. Both
must give the same coefficients and constant.
"""

from __future__ import annotations

import math
import operator
import re
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import misdp as ms
from misdp.errors import (
    DimensionError,
    ModelMismatchError,
    NonFiniteCoefficientError,
    NonlinearExpressionError,
    UnsupportedConstruct,
)

NAMES = ("a", "b", "c", "d")
NONLINEAR_HINT = (
    "Multiply and divide expressions only by numbers. Products of variables need "
    "an extra variable and linearization constraints."
)


def raises[E: Exception](error: type[E], message: str) -> pytest.RaisesExc[E]:
    """Expect ``error`` with exactly ``message`` (hint included)."""
    return pytest.raises(error, match=f"^{re.escape(message)}$")


def terms(e: object) -> tuple[dict[str, float], float]:
    """Coefficients by variable name and the constant of a Var, LinExpr or number."""
    if isinstance(e, ms.Var):
        return {e.name: 1.0}, 0.0
    if isinstance(e, ms.LinExpr):
        coefs = e.coefficients()
        assert all(c != 0.0 for c in coefs.values())  # zeros are dropped
        return {v.name: c for v, c in coefs.items()}, e.constant
    assert isinstance(e, int | float | np.floating | np.integer), type(e)
    return {}, float(e)


# -- reference implementation ---------------------------------------------------------

type Tree = tuple[Any, ...]
type Ref = tuple[dict[str, float], float]


def ref_add(a: Ref, b: Ref, sign: float) -> Ref:
    coef = dict(a[0])
    for k, v in b[0].items():
        coef[k] = coef.get(k, 0.0) + sign * v
    return coef, a[1] + sign * b[1]


def ref_scale(a: Ref, f: float, divide: bool = False) -> Ref:
    if divide:
        return {k: v / f for k, v in a[0].items()}, a[1] / f
    return {k: v * f for k, v in a[0].items()}, a[1] * f


def reference(tree: Tree) -> Ref:
    op = tree[0]
    if op == "var":
        return {tree[1]: 1.0}, 0.0
    if op == "num":
        return {}, float(tree[1])
    if op in ("+", "-"):
        return ref_add(reference(tree[1]), reference(tree[2]), 1.0 if op == "+" else -1)
    if op == "lmul":
        return ref_scale(reference(tree[2]), float(tree[1]))
    if op == "rmul":
        return ref_scale(reference(tree[1]), float(tree[2]))
    if op == "div":
        return ref_scale(reference(tree[1]), float(tree[2]), divide=True)
    if op == "neg":
        return ref_scale(reference(tree[1]), -1.0)
    if op in ("sum", "quicksum"):
        total: Ref = ({}, 0.0)
        for child in tree[1]:
            total = ref_add(total, reference(child), 1.0)
        return total
    raise AssertionError(op)


def build(tree: Tree, x: dict[str, ms.Var]) -> Any:
    op = tree[0]
    if op == "var":
        return x[tree[1]]
    if op == "num":
        return tree[1]
    if op == "+":
        return build(tree[1], x) + build(tree[2], x)
    if op == "-":
        return build(tree[1], x) - build(tree[2], x)
    if op == "lmul":
        return tree[1] * build(tree[2], x)
    if op == "rmul":
        return build(tree[1], x) * tree[2]
    if op == "div":
        return build(tree[1], x) / tree[2]
    if op == "neg":
        return -build(tree[1], x)
    if op == "sum":
        return sum(build(child, x) for child in tree[1])
    if op == "quicksum":
        return ms.quicksum(build(child, x) for child in tree[1])
    raise AssertionError(op)


floats = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)
numbers = st.one_of(floats, st.integers(-50, 50), floats.map(np.float64))
nonzero = numbers.filter(lambda v: abs(v) >= 1e-3)
leaves = st.one_of(
    st.sampled_from(NAMES).map(lambda n: ("var", n)),
    numbers.map(lambda v: ("num", v)),
)


def _extend(children: st.SearchStrategy[Tree]) -> st.SearchStrategy[Tree]:
    return st.one_of(
        st.tuples(st.sampled_from(["+", "-"]), children, children),
        st.tuples(st.just("lmul"), numbers, children),
        st.tuples(st.just("rmul"), children, numbers),
        st.tuples(st.just("div"), children, nonzero),
        st.tuples(st.just("neg"), children),
        st.tuples(st.just("sum"), st.lists(children, max_size=4)),
        st.tuples(st.just("quicksum"), st.lists(children, max_size=4)),
    )


trees = st.recursive(leaves, _extend, max_leaves=20)


def _model() -> tuple[ms.Model, dict[str, ms.Var]]:
    m = ms.Model("m")
    return m, {name: m.add_var(name) for name in NAMES}


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


@settings(max_examples=300)
@given(trees)
def test_random_expressions_match_reference(tree: Tree) -> None:
    _, x = _model()
    coef, const = terms(build(tree, x))
    ref_coef, ref_const = reference(tree)
    assert _close(const, ref_const)
    for name in NAMES:
        assert _close(coef.get(name, 0.0), ref_coef.get(name, 0.0)), name


@given(trees)
def test_operands_are_never_changed(tree: Tree) -> None:
    _, x = _model()
    e = x["a"] + 2 * x["b"] + 1
    before = terms(e)
    other = build(tree, x)
    for result in (e + other, other + e, e - other, other - e, ms.quicksum([e, e])):
        assert result is not e
    assert terms(e) == before


non_constant = trees.filter(lambda t: any(v != 0 for v in reference(t)[0].values()))


@given(non_constant, non_constant)
def test_product_of_non_constant_expressions_names_both(
    left: Tree, right: Tree
) -> None:
    _, x = _model()
    a, b = build(left, x), build(right, x)
    # skip trees whose float result cancelled to a constant
    if not terms(a)[0] or not terms(b)[0]:
        return
    for op in ("*", "/"):
        with pytest.raises(NonlinearExpressionError) as info:
            _ = a * b if op == "*" else a / b
        message = str(info.value)
        assert message.endswith(
            f": nonlinear expressions are not supported. {NONLINEAR_HINT}"
        )
        assert f"{(+a)._operand()} {op} {(+b)._operand()}" in message


# -- basic behaviour -------------------------------------------------------------------


def test_coefficients_and_constant() -> None:
    _, x = _model()
    e = 2 * x["c"] - x["a"] / 4 + 1
    assert list(e.coefficients()) == [x["a"], x["c"]]  # variable order
    assert e.coefficients()[x["a"]] == -0.25
    assert e.constant == 1.0
    assert type(e.constant) is float


def test_var_arithmetic_gives_linexpr() -> None:
    _, x = _model()
    a, b = x["a"], x["b"]
    for e in (a + b, a + 1, 1 + a, a - b, 1 - a, a - 1, 2 * a, a * 2, a / 2, -a, +a):
        assert isinstance(e, ms.LinExpr)
    assert terms(1 - a) == ({"a": -1.0}, 1.0)
    assert terms(a - b - a) == ({"b": -1.0}, 0.0)


def test_cancelled_terms_are_dropped() -> None:
    _, x = _model()
    e = x["a"] - x["a"] + 3
    assert e.coefficients() == {}
    assert e.constant == 3.0
    assert terms(0 * x["a"]) == ({}, 0.0)


def test_builtin_sum_starts_at_zero() -> None:
    # pitfall 4: sum() computes 0 + first term
    _, x = _model()
    e = sum([x["a"], x["b"], x["a"]])
    assert terms(e) == ({"a": 2.0, "b": 1.0}, 0.0)
    assert terms(sum(k * x["c"] for k in range(4))) == ({"c": 6.0}, 0.0)


def test_constant_expression_factors_are_allowed() -> None:
    _, x = _model()
    two = x["a"] - x["a"] + 2
    assert terms(two * x["b"]) == ({"b": 2.0}, 0.0)  # type: ignore[operator]
    assert terms(x["b"] * two) == ({"b": 2.0}, 0.0)  # type: ignore[operator]
    assert terms((x["b"] + 1) / two) == ({"b": 0.5}, 0.5)  # type: ignore[operator]
    assert terms(1 / two) == ({}, 0.5)
    assert terms(x["b"] ** 1) == ({"b": 1.0}, 0.0)


def test_constant_expression_powers() -> None:
    # #221: a constant exponent counts as its number, as for * and /
    _, x = _model()
    one = x["a"] - x["a"] + 1
    assert terms((x["b"] + 1) ** one) == ({"b": 1.0}, 1.0)  # type: ignore[operator]
    assert terms(x["b"] ** one) == ({"b": 1.0}, 0.0)  # type: ignore[operator]
    assert terms(2**one) == ({}, 2.0)
    assert terms(np.float64(2) ** one) == ({}, 2.0)
    assert terms(one**one) == ({}, 1.0)  # type: ignore[operator]


@pytest.mark.parametrize(
    ("build_expr", "text"),
    [
        (lambda one, two: one**2, "1 ** 2"),
        (lambda one, two: 2**two, "2 ** 2"),
        (lambda one, two: two**two, "2 ** 2"),
        (lambda one, two: ms.quicksum([2.0]) ** 2, "2 ** 2"),
        (lambda one, two: one**0, "1 ** 0"),
        (lambda one, two: one**-1, "1 ** -1"),
    ],
)
def test_power_without_variables_is_unsupported(build_expr: Any, text: str) -> None:
    # #221: NonlinearExpressionError is only for powers with variables
    _, x = _model()
    one = x["a"] - x["a"] + 1
    message = (
        f"Expression '{text}': misdp expressions support only the power ** 1. "
        "Compute powers of constants with plain numbers before they enter an "
        "expression."
    )
    with raises(UnsupportedConstruct, message):
        build_expr(one, one + 1)


@pytest.mark.parametrize(
    "value", [np.float64(2.5), np.float32(2.5), np.int64(3), Fraction(1, 4), 7]
)
def test_numeric_types(value: Any) -> None:
    _, x = _model()
    expected = ({"a": float(value)}, 0.0)
    assert terms(value * x["a"]) == expected
    assert terms(x["a"] * value) == expected
    assert terms(x["a"] + value) == ({"a": 1.0}, float(value))


@pytest.mark.parametrize("other", [True, "1", None, [1.0]])
def test_unsupported_operand_types(other: Any) -> None:
    # Python's TypeError: every operator returns NotImplemented for these types
    _, x = _model()
    for e in (x["a"], x["a"] + 1):
        for op in (operator.add, operator.sub, operator.mul, operator.truediv, pow):
            with pytest.raises(TypeError):
                op(e, other)
            with pytest.raises(TypeError):
                op(other, e)


# -- quicksum -------------------------------------------------------------------------


def test_quicksum_of_nothing_is_constant_zero() -> None:
    # M0 hand-over: quicksum([]) is the constant LinExpr 0
    e = ms.quicksum([])
    assert isinstance(e, ms.LinExpr)
    assert e.coefficients() == {}
    assert e.constant == 0.0


def test_quicksum_mixed_terms() -> None:
    _, x = _model()
    e = ms.quicksum([x["a"], 2 * x["b"] + 1, 3, x["a"], -2 * x["b"], np.float64(0.5)])
    assert terms(e) == ({"a": 2.0}, 4.5)


def test_quicksum_rejects_other_terms() -> None:
    message = (
        "quicksum: term 'x' has type str. "
        "Terms must be variables, expressions or numbers."
    )
    with raises(UnsupportedConstruct, message):
        ms.quicksum(["x"])  # type: ignore[list-item]


def test_quicksum_rejects_two_models() -> None:
    _, x = _model()
    z = ms.Model("other").add_var("z")
    message = (
        "quicksum: term 'z' belongs to model 'other', earlier terms to a different "
        "model 'm'. Build each expression from the variables of one model."
    )
    with raises(ModelMismatchError, message):
        ms.quicksum([x["a"], 1, z])


# -- numpy (pitfall 1) -----------------------------------------------------------------


def test_numpy_scalars_on_the_left_defer_to_us() -> None:
    _, x = _model()
    for value in (np.float64(2.0), np.int64(2)):
        result = value * x["a"]  # type: ignore[operator]
        assert isinstance(result, ms.LinExpr)
        assert terms(result) == ({"a": 2.0}, 0.0)


def test_ndarray_plus_expression_is_no_object_array() -> None:
    _, x = _model()
    with pytest.raises(DimensionError):  # issue #89: was a bare TypeError
        np.ones(2) + x["a"]  # type: ignore[operator]
    with pytest.raises(TypeError):  # a ufunc call, not an operator: numpy decides
        np.add(np.ones(2), x["a"] + 1)  # type: ignore[call-overload]


def test_array_matmul_vector() -> None:
    m = ms.Model()
    y = m.add_vars(["p", "q", "r"], "y")
    for coefs in (np.array([2.0, 0.0, -1.0]), [2, 0, -1], np.array([2, 0, -1])):
        assert terms(coefs @ y) == ({"y[p]": 2.0, "y[r]": -1.0}, 0.0)  # type: ignore[operator]
        assert terms(y @ coefs) == ({"y[p]": 2.0, "y[r]": -1.0}, 0.0)  # type: ignore[operator]
    assert terms(np.array([True, False, True]) @ y) == ({"y[p]": 1.0, "y[r]": 1.0}, 0.0)


def test_vector_sum() -> None:
    m = ms.Model()
    m.add_var("first")
    y = m.add_vars(3, "y")
    assert terms(y.sum()) == ({"y[0]": 1.0, "y[1]": 1.0, "y[2]": 1.0}, 0.0)


def test_matmul_wrong_length() -> None:
    y = ms.Model().add_vars(3, "y")
    message = (
        "Vector variable 'y': cannot multiply an array of shape (2,) with a vector "
        "of length 3 using @. Use a 1-D array with one entry per label; for a matrix "
        "A, write [A[i] @ y for i in range(len(A))]."
    )
    with raises(DimensionError, message):
        np.ones(2) @ y
    with pytest.raises(DimensionError, match=r"shape \(3, 3\)"):
        np.eye(3) @ y


def test_matmul_with_non_numbers_is_rejected() -> None:
    m = ms.Model()
    y = m.add_vars(2, "y")
    message = (
        "Vector variable 'y': cannot multiply with ndarray using @; the array must "
        "hold numbers. Products of variables are not supported; use a numeric array."
    )
    with raises(UnsupportedConstruct, message):
        np.array(["a", "b"]) @ y


@pytest.mark.parametrize("coefficients", [np.array([1 + 2j, 3]), np.array([1, 0j])])
def test_matmul_with_complex_arrays_is_rejected(coefficients: object) -> None:
    # review of #35: np.asarray(..., dtype=float) dropped the imaginary part with only
    # a numpy ComplexWarning
    y = ms.Model().add_vars(2, "y")
    message = (
        "Vector variable 'y': the coefficient array is complex; coefficients must be "
        "real."
    )
    with raises(UnsupportedConstruct, message):
        coefficients @ y  # type: ignore[operator]
    with raises(UnsupportedConstruct, message):
        y @ coefficients  # type: ignore[operator]


@pytest.mark.filterwarnings("error")  # no numpy ComplexWarning may leak
@pytest.mark.parametrize(
    "coefficients",
    [
        [1.0, 2j],
        [np.complex128(1 + 2j), 2.0],
        (np.complex128(1 + 2j), 2.0),
        np.array([np.complex128(1 + 2j), 2.0], dtype=object),
        np.complex128(1 + 2j),
        np.array([np.array(1 + 2j), 2.0], dtype=object),
    ],
    ids=[
        "list",
        "list of numpy complex",
        "tuple",
        "object array",
        "numpy scalar",
        "0-d complex array in an object array",
    ],
)
def test_matmul_with_complex_list_is_rejected(coefficients: object) -> None:
    # #224: a numpy complex scalar in a list lost its imaginary part with only a
    # ComplexWarning
    y = ms.Model().add_vars(2, "y")
    message = (
        "Vector variable 'y': the coefficient array is complex; coefficients must be "
        "real."
    )
    with raises(UnsupportedConstruct, message):
        coefficients @ y  # type: ignore[operator]
    with raises(UnsupportedConstruct, message):
        y @ coefficients  # type: ignore[operator]


def test_matmul_non_finite() -> None:
    y = ms.Model().add_vars(2, "y")
    message = "Vector variable 'y': the coefficient array contains inf or nan."
    with raises(NonFiniteCoefficientError, message):
        np.array([1.0, np.nan]) @ y


# -- errors (US-03, US-08 AC2) --------------------------------------------------------


def test_product_of_variables() -> None:
    _, x = _model()
    message = (
        f"Expression 'a * b': nonlinear expressions are not supported. {NONLINEAR_HINT}"
    )
    with raises(NonlinearExpressionError, message) as info:
        x["a"] * x["b"]  # type: ignore[operator]
    assert info.value.element == "a * b"


@pytest.mark.parametrize(
    ("make", "text"),
    [
        (lambda x: (x["a"] + 1) * (2 * x["b"] - 3), "(a + 1) * (2*b - 3)"),
        (lambda x: (x["a"] + 1) * x["b"], "(a + 1) * b"),
        (lambda x: x["a"] * (-x["b"]), "a * (-b)"),
        (lambda x: 1 / x["a"], "1 / a"),
        (lambda x: x["a"] / (x["b"] + 1), "a / (b + 1)"),
        (lambda x: (x["a"] + 1) / x["b"], "(a + 1) / b"),
        (lambda x: x["a"] ** 2, "a ** 2"),
        (lambda x: (x["a"] - x["b"]) ** 0.5, "(a - b) ** 0.5"),
    ],
)
def test_nonlinear_operations(make: Any, text: str) -> None:
    _, x = _model()
    message = f"Expression '{text}': nonlinear expressions are not supported. "
    with raises(NonlinearExpressionError, message + NONLINEAR_HINT):
        make(x)


def test_long_expressions_are_shortened_in_messages() -> None:
    m = ms.Model()
    y = m.add_vars(6, "y")
    with pytest.raises(NonlinearExpressionError) as info:
        y.sum() * y[0]  # type: ignore[operator]
    assert info.value.element == "(y[0] + y[1] + y[2] + y[3] + ... (6 terms)) * y[0]"


def test_not_equal_is_unsupported() -> None:
    # M0 hand-over: x != a would otherwise call bool() on a constraint
    _, x = _model()
    hint = (
        "Use ==, <= or >=. For an integer variable, x != a can be written with a "
        "binary variable and two inequalities."
    )
    with raises(
        UnsupportedConstruct,
        f"Expression 'a': '!=' constraints are not supported. {hint}",
    ):
        x["a"] != 1  # noqa: B015
    with raises(
        UnsupportedConstruct,
        f"Expression '2*a + 1': '!=' constraints are not supported. {hint}",
    ):
        2 * x["a"] + 1 != x["b"]  # noqa: B015


def test_two_models() -> None:
    _, x = _model()
    z = ms.Model("other").add_var("z")
    message = (
        "Expression 'a + z': combines variables of two different models ('m' and "
        "'other'). Build each expression from the variables of one model."
    )
    with raises(ModelMismatchError, message):
        x["a"] + z
    with pytest.raises(ModelMismatchError):
        # a constant expression still belongs to its model
        (x["a"] - x["a"] + 2) * z  # type: ignore[operator]


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, np.float64("nan")])
def test_non_finite_numbers(value: float) -> None:
    _, x = _model()
    message = (
        f"Number '{float(value)!r}': expressions accept only finite numbers. "
        "Check the data for inf or nan values."
    )
    for make in (
        lambda: x["a"] + value,
        lambda: value * x["a"],
        lambda: x["a"] / value,
    ):
        with raises(NonFiniteCoefficientError, message):
            make()


def test_huge_int_is_not_finite() -> None:
    _, x = _model()
    with pytest.raises(NonFiniteCoefficientError, match="^Number 'inf'"):
        x["a"] * 10**400
    with pytest.raises(NonFiniteCoefficientError, match="^Number '-inf'"):
        x["a"] + Fraction(-(10**400), 3)  # type: ignore[operator]


def test_overflow() -> None:
    _, x = _model()
    message = (
        "Expression '1e+300*a * 1e+300': a coefficient overflows to inf. "
        "Rescale the data."
    )
    with raises(NonFiniteCoefficientError, message):
        (1e300 * x["a"]) * 1e300


def test_overflow_in_sums() -> None:
    # review of #34: an inf from adding two finite coefficients is caught where
    # the sum is formed, not only later by validate()
    _, x = _model()
    big = 1e308 * x["a"]
    hint = " Rescale the data."
    with raises(
        NonFiniteCoefficientError,
        "Expression '1e+308*a + 1e+308*a': a coefficient overflows to inf." + hint,
    ):
        big + big
    with raises(
        NonFiniteCoefficientError,
        "Expression '1e+308*a - (-1e+308*a)': a coefficient overflows to inf." + hint,
    ):
        big - (-big)
    with raises(
        NonFiniteCoefficientError,
        "Expression '(a + 1e+308) + 1e+308': a coefficient overflows to inf." + hint,
    ):
        (x["a"] + 1e308) + 1e308
    with raises(
        NonFiniteCoefficientError,
        "Expression '(a - 1e+308) - 1e+308': a coefficient overflows to inf." + hint,
    ):
        (x["a"] - 1e308) - 1e308
    with raises(
        NonFiniteCoefficientError,
        "Expression '-1e+308 - (a + 1e+308)': a coefficient overflows to inf." + hint,
    ):
        -1e308 - (x["a"] + 1e308)
    message = "quicksum: a coefficient or the constant overflows to inf." + hint
    with raises(NonFiniteCoefficientError, message):
        ms.quicksum([big, big])
    with raises(NonFiniteCoefficientError, message):
        ms.quicksum([x["a"], 1e308, 1e308])
    with pytest.raises(NonFiniteCoefficientError, match="^Expression '1e"):
        sum([big, big, -big])  # the second addition overflows
    # a long expression plus a short one checks only the touched entries
    long = ms.quicksum(x[n] for n in NAMES) + big
    with pytest.raises(NonFiniteCoefficientError, match="overflows to inf"):
        long + big
    with pytest.raises(NonFiniteCoefficientError, match="overflows to inf"):
        long - (-big)
    # large but finite sums are fine
    assert terms(ms.quicksum([big, -big, x["b"]])) == ({"b": 1.0}, 0.0)


def test_division_by_zero() -> None:
    _, x = _model()
    with raises(NonFiniteCoefficientError, "Expression 'a / 0': division by zero."):
        x["a"] / 0
    with raises(
        NonFiniteCoefficientError, "Expression '(a + 1) / 0': division by zero."
    ):
        (x["a"] + 1) / (x["b"] - x["b"])  # type: ignore[operator]


def test_underflow_drops_coefficients() -> None:
    _, x = _model()
    assert terms((1e-200 * x["a"] + x["b"]) * 1e-200) == ({"b": 1e-200}, 0.0)


# -- review of #34 ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build_expr", "text"),
    [
        (lambda x, y: x**y, "x ** y"),
        (lambda x, y: (x + 1) ** (y + 1), "(x + 1) ** (y + 1)"),
        (lambda x, y: (x + 1) ** y, "(x + 1) ** y"),  # Var.__rpow__
        (lambda x, y: 2**x, "2 ** x"),
        (lambda x, y: np.float64(2) ** (x - y), "2 ** (x - y)"),
        (lambda x, y: (x + 1) ** (x - x + 2), "(x + 1) ** 2"),  # #221
        (lambda x, y: (x - x + 1) ** y, "1 ** y"),
    ],
)
def test_power_with_a_variable_is_nonlinear(build_expr: Any, text: str) -> None:
    m = ms.Model("m")
    x, y = m.add_var("x"), m.add_var("y")
    message = f"Expression '{text}': nonlinear expressions are not supported. "
    with raises(NonlinearExpressionError, message + NONLINEAR_HINT):
        build_expr(x, y)


def test_matmul_of_variables_is_nonlinear() -> None:
    m = ms.Model("m")
    v = m.add_vars(2, "v")
    x = m.add_var("x")
    message = "Expression '{} @ v': nonlinear expressions are not supported. "
    with raises(NonlinearExpressionError, message.format("v") + NONLINEAR_HINT):
        _ = v @ v  # type: ignore[operator]
    with raises(NonlinearExpressionError, message.format("ndarray") + NONLINEAR_HINT):
        _ = np.array([x, 1.0]) @ v
    with raises(NonlinearExpressionError, message.format("list") + NONLINEAR_HINT):
        _ = [x + 1, 2.0] @ v  # type: ignore[operator]


def test_reflected_add_keeps_operand_order_in_messages() -> None:
    m1, m2 = ms.Model("m1"), ms.Model("m2")
    x, z = m1.add_var("x"), m2.add_var("z")
    message = (
        "Expression '(x + 1) + z': combines variables of two different models "
        "('m1' and 'm2'). Build each expression from the variables of one model."
    )
    with raises(ModelMismatchError, message):
        _ = (x + 1) + z
