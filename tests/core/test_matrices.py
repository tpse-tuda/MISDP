"""Matrix expressions and PSD constraints (WP1 task 4, step 14).

Entries of a ``MatExpr`` are compared against dense numpy references. Every
error case asserts type and full message (US-02, US-08 AC2).
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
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
    NonSymmetricMatrixError,
    UnsupportedConstruct,
)

NONLINEAR_HINT = (
    "Multiply and divide expressions only by numbers. Products of variables need "
    "an extra variable and linearization constraints."
)
COMPARE_HINT = (
    "Use M >> A or M << A for a PSD constraint, or compare entries, e.g. M[i, j] == 0."
)


def raises[E: Exception](error: type[E], message: str) -> pytest.RaisesExc[E]:
    """Expect ``error`` with exactly ``message`` (hint included)."""
    return pytest.raises(error, match=f"^{re.escape(message)}$")


type Entry = tuple[dict[str, float], float]


def entries(M: ms.MatExpr) -> dict[tuple[int, int], Entry]:
    """Stored lower-triangle entries by position, as names and constant.

    Also checks master I1: coefficients and constants are Python floats.
    """
    result: dict[tuple[int, int], Entry] = {}
    for key, entry in M._entries.items():
        assert key[0] >= key[1]
        coefs = entry.coefficients()
        assert all(type(c) is float and c != 0.0 for c in coefs.values())
        assert type(entry.constant) is float
        assert coefs or entry.constant != 0.0  # zero entries are not stored
        result[key] = ({v.name: c for v, c in coefs.items()}, entry.constant)
    return result


def value(M: ms.MatExpr, point: dict[str, float]) -> np.ndarray:
    """Evaluate ``M`` densely at the variable values ``point``."""
    n = M.size
    dense = np.zeros((n, n))
    for (i, j), (coefs, const) in entries(M).items():
        dense[i, j] = dense[j, i] = const + sum(c * point[v] for v, c in coefs.items())
    return dense


def model() -> tuple[ms.Model, ms.Var, ms.Var, ms.SymMatrixVar]:
    m = ms.Model("m")
    return m, m.add_var("x"), m.add_var("y"), m.add_matrix_var(2, "X")


# -- construction ---------------------------------------------------------------------


def test_beispiel_a_matrix() -> None:
    m = ms.Model("beispiel_a")
    y1 = m.add_var("y1", vtype="integer")
    y2 = m.add_var("y2", vtype="integer")
    c = ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0
    assert isinstance(c, ms.PsdConstraint)
    assert c.expr.size == 2
    # matches BEISPIEL_A: h = (0,0,0,1), (1,1,1,1); d = (1,0,1.5)
    assert entries(c.expr) == {
        (0, 0): ({"y1": 1.0}, 0.0),
        (1, 0): ({}, 1.5),
        (1, 1): ({"y2": 1.0}, 0.0),
    }


def test_matrix_variable_psd() -> None:
    m = ms.Model()
    X = m.add_matrix_var(3, "X", vtype="binary")
    c = X >> 0
    # matches STABLE_SET_P3: one unit coefficient per lower-triangle entry
    assert entries(c.expr) == {
        (i, j): ({f"X[{i},{j}]": 1.0}, 0.0) for i in range(3) for j in range(i + 1)
    }


@pytest.mark.parametrize(
    "graph",
    [
        ("triangle", 3, [(0, 1), (1, 2), (0, 2)], 2),
        ("C5", 5, [(k, (k + 1) % 5) for k in range(5)], 4),
        ("K4", 4, list(itertools.combinations(range(4), 2)), 4),
    ],
    ids=lambda g: g[0],
)
def test_max_cut_with_affine_entries(graph: tuple[str, int, list, int]) -> None:
    # briefing 2.6: X_vv = 1, X_uv = 1 - 2 z_uv with binary z_uv for all pairs
    _, n, edges, optimum = graph
    m = ms.Model("max_cut")
    pairs = list(itertools.combinations(range(n), 2))
    z = {(u, v): m.add_var(f"z_{u}_{v}", vtype="binary") for u, v in pairs}
    M = ms.matrix(
        [
            [1 if u == v else 1 - 2 * z[min(u, v), max(u, v)] for v in range(n)]
            for u in range(n)
        ]
    )
    c = M >> 0
    assert entries(c.expr)[1, 0] == ({"z_0_1": -2.0}, 1.0)
    assert entries(c.expr)[0, 0] == ({}, 1.0)
    # brute force: the PSD matrices are exactly the cuts, and the best cut is known
    best = 0
    for bits in itertools.product((0.0, 1.0), repeat=len(pairs)):
        point = {f"z_{u}_{v}": b for (u, v), b in zip(pairs, bits, strict=True)}
        if np.linalg.eigvalsh(value(c.expr, point)).min() >= -1e-9:
            best = max(best, sum(int(point[f"z_{min(e)}_{max(e)}"]) for e in edges))
    assert best == optimum


def test_scalar_times_array_and_dual_lmi() -> None:
    m, x, y, _ = model()
    A1 = np.array([[1.0, 2.0], [2.0, 0.0]])
    A2 = np.array([[0.0, 0.0], [0.0, 3.0]])
    A0 = np.eye(2)
    for M in (x * A1 + y * A2 - A0, A1 * x + A2 * y - A0):
        assert entries(M) == {
            (0, 0): ({"x": 1.0}, -1.0),
            (1, 0): ({"x": 2.0}, 0.0),
            (1, 1): ({"y": 3.0}, -1.0),
        }
    c = x * A1 + y * A2 >> A0
    assert entries(c.expr) == entries(x * A1 + y * A2 - A0)
    # (2x + 1) * A scales the constant too
    assert entries((2 * x + 1) * A2) == {(1, 1): ({"x": 6.0}, 3.0)}


def test_numpy_input_types_become_python_floats() -> None:
    m, x, _, _ = model()
    for A in (
        np.array([[1, 2], [2, 1]], dtype=np.int64),
        np.array([[1, 2], [2, 1]], dtype=np.float32),
        np.array([[True, False], [False, True]]),
    ):
        entries(x * A)  # asserts float coefficients
        entries(x * np.eye(2) + A)
    ints = np.array([[1, 2], [2, 1]], dtype=np.int64)
    entries(ms.matrix(ints) + 0)  # type: ignore[arg-type]
    one = np.int64(1)
    M = ms.matrix([[np.float64(2.0), one], [one, x]])  # type: ignore[list-item]
    assert entries(M) == {
        (0, 0): ({}, 2.0),
        (1, 0): ({}, 1.0),
        (1, 1): ({"x": 1.0}, 0.0),
    }


def test_one_by_one_psd() -> None:
    m, x, _, _ = model()
    for c in (
        ms.matrix([[x]]) >> 0,
        x * np.array([[2.0]]) >> np.array([[1.0]]),
        m.add_matrix_var(1, "S") >> 0,
    ):
        assert c.expr.size == 1
        assert len(entries(c.expr)) == 1
    assert entries((x * np.array([[2.0]]) >> np.array([[1.0]])).expr) == {
        (0, 0): ({"x": 2.0}, -1.0)
    }


# -- arithmetic -----------------------------------------------------------------------


def test_add_sub_scale() -> None:
    m, x, _, X = model()
    A = np.array([[1.0, 2.0], [2.0, 3.0]])
    assert entries(X + A) == entries(A + X)
    assert entries(X - A) == {
        (0, 0): ({"X[0,0]": 1.0}, -1.0),
        (1, 0): ({"X[1,0]": 1.0}, -2.0),
        (1, 1): ({"X[1,1]": 1.0}, -3.0),
    }
    assert entries(A - X) == entries(-(X - A))
    assert entries(2 * X / 4) == entries(X * 0.5)
    assert entries(X - X) == {}
    assert entries(X + 0) == entries(0 + X) == entries(+X)
    three = sum([X, X, X])  # type: ignore[list-item]
    assert entries(three) == entries(3 * X)  # type: ignore[arg-type]
    # a constant scalar expression is a number
    assert entries(X * (x - x + 2)) == entries(2 * X)  # type: ignore[operator]
    assert entries(X / (x - x + 2)) == entries(X * 0.5)  # type: ignore[operator]
    assert entries(X * 0) == {}
    # a constant matrix times a scalar expression is linear
    D = ms.matrix([[1.0, 0.0], [0.0, 2.0]])
    assert entries(D * x) == {  # type: ignore[operator]
        (0, 0): ({"x": 1.0}, 0.0),
        (1, 1): ({"x": 2.0}, 0.0),
    }


def test_numpy_dispatch() -> None:
    m, x, _, X = model()
    A = np.eye(2)
    assert isinstance(A + X, ms.MatExpr)
    assert isinstance(A - X, ms.MatExpr)
    assert isinstance(np.float64(2.0) * X, ms.MatExpr)
    assert entries((A >> X).expr) == entries(A - X)
    assert entries((A << X).expr) == entries(X - A)
    assert entries((X << A).expr) == entries(A - X)
    assert entries((X - A >> 0).expr) == entries(X - A)  # pitfall 5


def test_entry_access_and_labels() -> None:
    m, x, _, _ = model()
    X = m.add_matrix_var(["a", "b"], "Y")
    A = np.array([[0.0, 5.0], [5.0, 0.0]])
    M = X - A
    assert M["a", "b"].constant == -5.0
    assert M["b", "a"].coefficients() == {X["a", "b"]: 1.0}
    assert (M - M)["a", "a"].coefficients() == {}
    N = ms.matrix([[x, 1], [1, 0]])
    assert N[1, 1].constant == 0.0 and N[1, 1].coefficients() == {}
    with raises(
        UnsupportedConstruct,
        "Matrix expression 'Y - 2x2 array': index 0 is not a pair of labels. "
        "Access entries as M[i, j]; slices and single indices are not supported.",
    ):
        M[0]  # type: ignore[index]
    with pytest.raises(ms.IndexOutOfRangeError, match="^Matrix expression 'Y - 2x2"):
        M[0, 1]


def test_trace_and_inner() -> None:
    m, x, _, X = model()
    assert ms.trace(X).coefficients() == {X[0, 0]: 1.0, X[1, 1]: 1.0}
    t = ms.trace(X + 2 * np.eye(2) + x * np.eye(2))
    assert {v.name: c for v, c in t.coefficients().items()} == {
        "x": 2.0,
        "X[0,0]": 1.0,
        "X[1,1]": 1.0,
    }
    assert t.constant == 4.0
    C = np.array([[1.0, 2.0], [-2.0, 3.0]])  # need not be symmetric
    e = ms.inner(C, X)
    assert {v.name: c for v, c in e.coefficients().items()} == {
        "X[0,0]": 1.0,
        "X[1,1]": 3.0,
    }
    e = ms.inner(np.ones((2, 2)), X - np.eye(2))
    assert e.constant == -2.0
    upper = [[0, 1], [0, 0]]
    assert ms.inner(upper, X).coefficients() == {X[1, 0]: 1.0}  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("build", "text"),
    [
        (lambda X, x: ms.inner(np.zeros((2, 2)), X), "0 + y"),
        (lambda X, x: ms.inner(np.array([[0, 1.0], [-1.0, 0]]), X), "0 + y"),
        (lambda X, x: ms.inner(np.eye(2), 0 * X), "0 + y"),
        (lambda X, x: ms.trace(0 * X), "0 + y"),
        (lambda X, x: ms.trace(X - X), "0 + y"),
        (lambda X, x: ms.trace(ms.matrix([[1, x], [x, 1]])), "2 + y"),
        (lambda X, x: ms.trace(X - X + np.eye(2)), "2 + y"),
        (lambda X, x: ms.trace(0 * X + np.eye(2)), "2 + y"),
    ],
    ids=[
        "zero-weights",
        "cancelling-weights",
        "no-entry",
        "trace-0X",
        "trace-X-X",
        "trace-constant-diagonal",
        "trace-X-X-plus-eye",
        "trace-0X-plus-eye",
    ],
)
def test_trace_and_inner_keep_the_model_without_terms(
    build: Callable[[ms.SymMatrixVar, ms.Var], ms.LinExpr], text: str
) -> None:  # issue #222
    a, b = ms.Model("a"), ms.Model("b")
    X, x, y = a.add_matrix_var(2, "X"), a.add_var("x"), b.add_var("y")
    expr = build(X, x)
    assert expr._model is a
    with raises(
        ModelMismatchError,
        f"Expression '{text}': combines variables of two different models ('a' and "
        "'b'). Build each expression from the variables of one model.",
    ):
        expr + y


def test_trace_of_a_constant_diagonal_cannot_enter_another_model() -> None:  # #222
    a, b = ms.Model("a"), ms.Model("b")
    x, y = a.add_var("x"), b.add_var("y")
    with pytest.raises(ModelMismatchError):
        b.optimize(ms.trace(ms.matrix([[1, x], [x, 1]])) + y)


def test_quicksum_of_matrices() -> None:
    m, x, y, X = model()
    A = [np.array([[1.0, k], [k, 2.0]]) for k in range(3)]
    terms = [x * A[0], y * A[1], X, np.eye(2) * 0 + X]
    assert entries(ms.quicksum(terms)) == entries(sum(terms))  # type: ignore[arg-type]
    assert entries(ms.quicksum([X, -X, 0])) == {}  # type: ignore[arg-type, list-item]
    labelled = m.add_matrix_var(["a", "b"], "L")
    assert ms.quicksum([labelled, labelled])["a", "b"].coefficients() == {
        labelled["a", "b"]: 2.0
    }


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["x", "y", "X", None]),
            st.lists(st.integers(-3, 3), min_size=3, max_size=3),
            st.integers(-2, 2),
        ),
        max_size=6,
    )
)
def test_random_sums_match_dense_reference(terms: list) -> None:
    m, x, y, X = model()
    scalars = {"x": x, "y": y}
    expr: ms.MatExpr = ms.matrix([[0, 0], [0, 0]])
    ref: dict[str, np.ndarray] = {}
    for var, (a, b, c), factor in terms:
        A = np.array([[a, b], [b, c]], dtype=float)
        if var is None:
            expr = expr + factor * A
            ref["1"] = ref.get("1", np.zeros((2, 2))) + factor * A
        elif var == "X":
            expr = expr - factor * X
            for i, j in [(0, 0), (1, 0), (1, 1)]:
                key = f"X[{i},{j}]"
                unit = np.zeros((2, 2))
                unit[i, j] = unit[j, i] = 1.0
                ref[key] = ref.get(key, np.zeros((2, 2))) - factor * unit
        else:
            expr = expr + scalars[var] * A * factor
            ref[var] = ref.get(var, np.zeros((2, 2))) + factor * A
    names = ["x", "y", "X[0,0]", "X[1,0]", "X[1,1]"]
    for point in itertools.product((0.0, 1.0, -2.0), repeat=2):
        values = dict(zip(["x", "y"], point, strict=True))
        values.update({n: 1.5 for n in names[2:]})
        expected = ref.get("1", np.zeros((2, 2))) + sum(
            (values[k] * M for k, M in ref.items() if k != "1"), np.zeros((2, 2))
        )
        assert np.allclose(value(expr, values), expected)


# -- errors ---------------------------------------------------------------------------


def test_dimension_errors_name_the_constraint() -> None:
    m, x, _, X = model()
    with raises(
        DimensionError, "PSD constraint 'X >> 3x3 array': sizes differ (2x2 and 3x3)."
    ):
        X >> np.eye(3)
    with raises(
        DimensionError, "PSD constraint '3x3 array >> X': sizes differ (2x2 and 3x3)."
    ):
        np.eye(3) >> X  # type: ignore[operator]
    Y = m.add_matrix_var(3, "Y")
    with raises(DimensionError, "Expression 'X + Y': sizes differ (2x2 and 3x3)."):
        X + Y
    with raises(
        DimensionError, "PSD constraint 'X >> (Y + Y)': sizes differ (2x2 and 3x3)."
    ):
        X >> Y + Y
    with raises(
        DimensionError,
        "PSD constraint 'X >> 1': cannot combine a 2x2 matrix with the number 1; "
        "only 0 stands for the zero matrix. Write 1 * np.eye(2) for a multiple of "
        "the identity or 1 * np.ones((2, 2)) for a constant matrix.",
    ):
        X >> 1
    with raises(
        DimensionError,
        "Expression 'X + x': cannot combine a 2x2 matrix with a scalar expression. "
        "Multiply the scalar with a matrix, e.g. x * np.eye(n), or use "
        "ms.matrix([[x]]) for a 1x1 matrix.",
    ):
        X + x  # type: ignore[operator]
    with raises(
        DimensionError,
        "Expression 'x * array of shape (2,)': the array has shape (2,); matrices "
        "must be square with size at least 1.",
    ):
        x * np.ones(2)
    with raises(
        DimensionError,
        "Expression 'X - 2x3 array': the array has shape (2, 3); matrices must be "
        "square with size at least 1.",
    ):
        X - np.ones((2, 3))
    with raises(
        DimensionError,
        "Expression 'x * 0x0 array': the array has shape (0, 0); matrices must be "
        "square with size at least 1.",
    ):
        x * np.zeros((0, 0))


@pytest.mark.parametrize("op", ["==", "<=", ">=", "!="])
def test_comparisons_raise(op: str) -> None:
    _, _, _, X = model()
    compare = {
        "==": lambda a, b: a == b,
        "<=": lambda a, b: a <= b,
        ">=": lambda a, b: a >= b,
        "!=": lambda a, b: a != b,
    }[op]
    with raises(
        DimensionError,
        f"Expression 'X {op} 0': matrices cannot be compared with {op}. "
        + COMPARE_HINT,
    ):
        compare(X, 0)
    with raises(
        DimensionError,
        f"Expression '(X + X) {op} 0': matrices cannot be compared with {op}. "
        + COMPARE_HINT,
    ):
        compare(X + X, 0)


def test_symmetry_errors_name_the_position() -> None:
    m, x, _, X = model()
    A = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 1.0]])
    Y = m.add_matrix_var(3, "Y")
    with raises(
        NonSymmetricMatrixError,
        "PSD constraint 'Y >> 3x3 array': the array is not symmetric; the largest "
        "asymmetry is at position (0, 1): 2 against 0 at (1, 0). Entries may differ "
        "by at most 2e-09; use (A + A.T) / 2 to symmetrize.",
    ):
        Y >> A
    with pytest.raises(NonSymmetricMatrixError, match=r"^Expression 'x \* 3x3 array'"):
        x * A
    with raises(
        NonSymmetricMatrixError,
        "matrix: entries [0][1] = x and [1][0] = 2*x differ; the matrix must be "
        "symmetric. Write the same expression at [i][j] and [j][i] (entries may "
        "differ by at most 2e-09).",
    ):
        ms.matrix([[1, x], [2 * x, 1]])


def test_symmetry_tolerance() -> None:
    m, x, _, _ = model()
    # relative: float noise in large data passes, a real difference does not
    big = np.array([[1e6, 3e5], [3e5 * (1 + 1e-15), 1e6]])
    entries(x * big)
    assert entries(x * big)[1, 0] == ({"x": big[1, 0]}, 0.0)  # lower triangle used
    with pytest.raises(NonSymmetricMatrixError):
        x * np.array([[1e6, 3e5], [3e5 + 1e-2, 1e6]])
    # absolute below 1: 1e-10 differences pass
    entries(x * np.array([[0.0, 1e-3], [1e-3 + 1e-10, 0.0]]))
    ms.matrix([[x, 0.1 + 0.2], [0.3, x]])  # 0.1 + 0.2 != 0.3 in floats


def test_nonlinear_products_name_both_operands() -> None:
    m, x, y, X = model()
    for expr, call in (
        ("x * X", lambda: x * X),  # type: ignore[operator]
        ("X * x", lambda: X * x),  # type: ignore[operator]
        ("X * X", lambda: X * X),  # type: ignore[operator]
        ("(x + 1) * X", lambda: (x + 1) * X),  # type: ignore[operator]
        ("X / (x + 1)", lambda: X / (x + 1)),  # type: ignore[operator]
        ("(X + 2x2 array) * y", lambda: (X + np.eye(2)) * y),  # type: ignore[operator]
        ("x * 2x2 array", lambda: x * np.array([[x, 0], [0, 1]], dtype=object)),
    ):
        with raises(
            NonlinearExpressionError,
            f"Expression '{expr}': nonlinear expressions are not supported. "
            + NONLINEAR_HINT,
        ):
            call()
    with raises(
        NonlinearExpressionError,
        "inner: C must be a numeric array; an inner product of two expressions is "
        "not linear. Pass the coefficients as a numpy array.",
    ):
        ms.inner(X, X)  # type: ignore[arg-type]


def test_other_errors() -> None:
    m, x, _, X = model()
    with raises(
        UnsupportedConstruct,
        "Expression 'X * 2x2 array': products of two matrices are not supported. "
        "Multiply matrices only by numbers or scalar expressions; for sum_ij C_ij "
        "M_ij use ms.inner(C, M).",
    ):
        X * np.eye(2)  # type: ignore[operator]
    with raises(
        UnsupportedConstruct,
        "Expression 'X + 2x2 array': the array holds variables or expressions. "
        "Build matrices of expressions with ms.matrix([[...], [...]]).",
    ):
        X + np.array([[x, 0], [0, x]], dtype=object)
    with raises(
        NonFiniteCoefficientError,
        "Expression 'x * 2x2 array': the array contains inf or nan.",
    ):
        x * np.array([[np.inf, 0], [0, 1]])
    with raises(NonFiniteCoefficientError, "Expression 'X / 0': division by zero."):
        X / 0
    with raises(
        UnsupportedConstruct,
        "PSD constraint 'X >> str': the other side has type str. Compare with 0, a "
        "numpy array, a matrix variable or a matrix expression.",
    ):
        X >> "A"  # type: ignore[operator]
    with pytest.raises(TypeError):
        X + "A"  # type: ignore[operator]
    other = ms.Model("other").add_matrix_var(2, "Z")
    with raises(
        ModelMismatchError,
        "Expression 'X + Z': combines variables of two different models ('m' and "
        "'other'). Build each expression from the variables of one model.",
    ):
        X + other


def coefficients(expr: ms.LinExpr) -> Entry:
    return ({v.name: c for v, c in expr.coefficients().items()}, expr.constant)


def test_constant_expressions_in_an_array_count_as_numbers() -> None:
    # x - x + 1 holds no variable: an array of such entries works as the numeric
    # array does (#246); a nested list too, where numbers in a list work
    m, x, _, X = model()
    v = m.add_vars(2, "v")
    one = x - x + 1
    numbers = np.array([[1.0, 2.0], [2.0, 1.0]])
    # Any: numpy 2.6 types object array <op> misdp object as an ndarray
    array: Any = np.array([[one, 2], [2, one]], dtype=object)
    assert entries(X + array) == entries(X + numbers)
    assert entries(array - X) == entries(numbers - X)
    assert entries((X >> array).expr) == entries((X >> numbers).expr)
    assert entries((X << array).expr) == entries((X << numbers).expr)
    assert entries(x * array) == entries(x * numbers)
    assert entries(array * x) == entries(numbers * x)
    for c in (array, [[one, 2], [2, one]]):
        assert coefficients(ms.inner(c, X)) == coefficients(ms.inner(numbers, X))  # type: ignore[arg-type]
    for row in (np.array([one, 2.0], dtype=object), [one, 2.0]):
        assert coefficients(v @ row) == coefficients(v @ np.array([1.0, 2.0]))  # type: ignore[operator]
        assert coefficients(row @ v) == coefficients(np.array([1.0, 2.0]) @ v)  # type: ignore[operator]


def test_a_constant_expression_of_another_model_is_refused_in_an_array() -> None:
    # as x * one does when one comes from another model (#246)
    m, x, _, X = model()
    v = m.add_vars(2, "v")
    z = ms.Model("other").add_var("z")
    one = z - z + 1
    array = np.array([[one, 0], [0, 1]], dtype=object)
    message = "combines variables of two different models ('m' and 'other')"
    for build in (
        lambda: X + array,
        lambda: X >> array,
        lambda: x * array,
        lambda: ms.inner(array, X),
        lambda: v @ [one, 1.0],  # type: ignore[operator]
        lambda: [one, 1.0] @ v,  # type: ignore[operator]
    ):
        with pytest.raises(ModelMismatchError, match=re.escape(message)):
            build()


def test_constants_of_an_array_pass_their_model_on() -> None:
    # the result keeps the constants' model, so a third model is still caught (#246)
    a, b = ms.Model("a"), ms.Model("b")
    x, y = a.add_var("x"), b.add_var("y")
    Y = b.add_matrix_var(1, "Y")
    in_a = np.array([[x - x + 1]], dtype=object)
    message = "combines variables of two different models"
    for build in (
        lambda: (ms.matrix([[1.0]]) + in_a) + Y,
        lambda: Y + (in_a + ms.matrix([[1.0]])),
        lambda: in_a - Y,
        lambda: in_a * y,
        lambda: ms.inner(in_a, ms.matrix([[1.0]])) + y,
        lambda: (
            ms.matrix([[1.0, 0], [0, 1.0]])
            + np.array([[x - x + 1, 0], [0, y - y]], dtype=object)
        ),
    ):
        with pytest.raises(ModelMismatchError, match=message):
            build()
    assert (ms.matrix([[1.0]]) + in_a)[0, 0].constant == 2.0


def test_a_constant_matrix_expression_in_an_array_is_still_refused() -> None:
    # only scalar constants are numbers; ms.matrix builds matrices of expressions
    m, x, _, X = model()
    array = np.array([[ms.matrix([[1.0]]), 0], [0, 1]], dtype=object)
    with raises(
        UnsupportedConstruct,
        "Expression 'X + 2x2 array': the array holds variables or expressions. "
        "Build matrices of expressions with ms.matrix([[...], [...]]).",
    ):
        X + array


def test_overflow_in_matrix_sums() -> None:
    m, x, _, _ = model()
    big = x * np.full((2, 2), 1e308)
    with pytest.raises(NonFiniteCoefficientError, match="overflows to inf"):
        big + big
    with pytest.raises(NonFiniteCoefficientError, match="overflows to inf"):
        big * 10
    with raises(
        NonFiniteCoefficientError,
        "quicksum: a coefficient or the constant overflows to inf. Rescale the data.",
    ):
        ms.quicksum([big, big])


def test_matrix_function_errors() -> None:
    m, x, _, X = model()
    cases: list[tuple[type[Exception], str, object]] = [
        (DimensionError, "matrix: no rows given; size must be at least 1.", []),
        (
            DimensionError,
            "matrix: row 1 has 1 entries, expected 2; the matrix must be square.",
            [[x, 1], [1]],
        ),
        (
            DimensionError,
            "matrix: row 0 is a Var, not a list of entries. Pass a list of rows, "
            "e.g. ms.matrix([[x, 1], [1, y]]).",
            [x],
        ),
        (
            UnsupportedConstruct,
            "matrix: entry [0][0] has type bool. Entries must be variables, "
            "expressions or numbers.",
            [[True]],
        ),
        (
            UnsupportedConstruct,
            "matrix: entry [0][0] is a matrix; block matrices are not supported. "
            "Write every entry as a variable, expression or number.",
            [[X]],
        ),
        (
            UnsupportedConstruct,
            "matrix: rows have type str. Pass a list of rows, e.g. "
            "ms.matrix([[x, 1], [1, y]]).",
            "ab",
        ),
    ]
    for error, message, rows in cases:
        with raises(error, message):
            ms.matrix(rows)  # type: ignore[arg-type]
    z = ms.Model("other").add_var("z")
    with raises(
        ModelMismatchError,
        "matrix: entry [1][1] belongs to model 'other', earlier entries to a "
        "different model 'm'. Build each expression from the variables of one model.",
    ):
        ms.matrix([[x, 0], [0, z]])


def test_trace_inner_quicksum_errors() -> None:
    m, x, _, X = model()
    with raises(
        UnsupportedConstruct,
        "trace: argument has type ndarray. Pass a matrix variable or a matrix "
        "expression.",
    ):
        ms.trace(np.eye(2))  # type: ignore[arg-type]
    with raises(DimensionError, "inner: C has shape (3, 3), but M is 2x2."):
        ms.inner(np.eye(3), X)
    with raises(NonFiniteCoefficientError, "inner: C contains inf or nan."):
        ms.inner(np.full((2, 2), np.nan), X)
    with raises(
        UnsupportedConstruct,
        "inner: second argument has type Var. Pass a matrix variable or a matrix "
        "expression as M.",
    ):
        ms.inner(np.eye(1), x)  # type: ignore[arg-type]
    with raises(
        DimensionError,
        "quicksum: cannot add scalar and matrix terms. Sum scalar and matrix "
        "expressions separately.",
    ):
        ms.quicksum([x, X])  # type: ignore[list-item]
    with raises(
        DimensionError,
        "quicksum: term 1 is the variable 'x', but earlier terms are matrices. Only "
        "0 can be added to a matrix; sum scalar and matrix expressions separately.",
    ):
        ms.quicksum([X, x])  # type: ignore[list-item]
    with raises(DimensionError, "quicksum: term 1 is 3x3, but earlier terms are 2x2."):
        ms.quicksum([X, m.add_matrix_var(3, "Y")])
    with raises(
        UnsupportedConstruct,
        "quicksum: term 1 has type str. Terms must be variables, expressions or "
        "numbers.",
    ):
        ms.quicksum([X, "a"])  # type: ignore[list-item]


def test_complex_arrays_are_rejected() -> None:
    # review of #35: np.asarray(..., dtype=float) silently dropped the imaginary part
    _, x, _, X = model()
    complex_eye = np.eye(2) * (1 + 1j)
    with raises(
        UnsupportedConstruct,
        "PSD constraint 'X >> 2x2 array': the array is complex; matrices must be real.",
    ):
        X >> complex_eye
    with raises(
        UnsupportedConstruct,
        "Expression 'x * 2x2 array': the array is complex; matrices must be real.",
    ):
        x * complex_eye
    with raises(UnsupportedConstruct, "inner: C is complex; it must be a real array."):
        ms.inner(complex_eye, X)


@pytest.mark.filterwarnings("error")  # no numpy ComplexWarning may leak
def test_complex_object_arrays_are_rejected() -> None:
    # #224: an object array was cast to float, dropping the imaginary part
    _, x, _, X = model()
    obj = np.array([[np.complex128(1 + 2j), 0], [0, 1]], dtype=object)
    zero_d = np.array([[np.array(1 + 2j), 0], [0, 1]], dtype=object)
    with raises(
        UnsupportedConstruct,
        "PSD constraint 'X >> 2x2 array': the array is complex; matrices must be real.",
    ):
        X >> zero_d
    with raises(
        UnsupportedConstruct,
        "PSD constraint 'X >> 2x2 array': the array is complex; matrices must be real.",
    ):
        X >> obj
    with raises(
        UnsupportedConstruct,
        "Expression 'x * 2x2 array': the array is complex; matrices must be real.",
    ):
        x * obj
    with raises(UnsupportedConstruct, "inner: C is complex; it must be a real array."):
        ms.inner(obj, X)


def test_more_edge_cases() -> None:
    m, x, y, X = model()
    e = x + 1
    assert entries(ms.matrix([[0, e], [e, 0]])) == {(1, 0): ({"x": 1.0}, 1.0)}
    labelled = m.add_matrix_var(["a", "b"], "L")
    other = m.add_matrix_var(["c", "d"], "K")
    assert (labelled + np.eye(2))._labels == ("a", "b")
    assert (np.eye(2) + labelled)._labels == ("a", "b")
    assert (labelled + other)._labels == (0, 1)
    assert ms.quicksum([labelled, other])._labels == (0, 1)
    M = X + np.eye(2)
    assert entries(+M) == entries(M) and +M is not M
    with pytest.raises(TypeError):
        M / "a"  # type: ignore[operator]
    with pytest.raises(TypeError):
        M * "a"  # type: ignore[operator]
    with raises(
        UnsupportedConstruct, "Expression 'X + 2x2 array': the array must hold numbers."
    ):
        X + np.array([["a", "b"], ["b", "a"]])
    with raises(
        UnsupportedConstruct,
        "inner: C has type list; it must be an array of numbers.",
    ):
        ms.inner([["a", 0], [0, 0]], X)  # type: ignore[arg-type]
    Z = ms.Model("other").add_matrix_var(2, "Z")
    with raises(
        ModelMismatchError,
        "quicksum: term 1 belongs to model 'other', earlier terms to a different "
        "model 'm'. Build each expression from the variables of one model.",
    ):
        ms.quicksum([X, Z])
    eye = ms.matrix(np.eye(2))  # type: ignore[arg-type]
    assert ms.quicksum([eye, Z])._model is Z._model
    for term, text in [
        (x + 1, "the scalar expression 'x + 1'"),
        (2.5, "the number 2.5"),
    ]:
        with pytest.raises(DimensionError, match=re.escape(f"term 1 is {text},")):
            ms.quicksum([X, term])  # type: ignore[list-item]


def test_underflow_drops_entries() -> None:
    _, x, _, _ = model()
    D = ms.matrix([[1e-200, 0.0], [0.0, 1.0]])
    assert entries(D * (1e-200 * x)) == {(1, 1): ({"x": 1e-200}, 0.0)}  # type: ignore[operator]
    assert entries(x * np.diag([1e-200, 1.0]) * 1e-200) == {
        (1, 1): ({"x": 1e-200}, 0.0)
    }


# -- constant entries carry the matrix's model (#248) ----------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda x, X: 0 * X + np.eye(2),
        lambda x, X: ms.matrix([[1, x], [x, 1]]),
        lambda x, X: X - X + np.eye(2),
    ],
    ids=["zero_times_X_plus_eye", "matrix_with_constants", "X_minus_X_plus_eye"],
)
def test_a_constant_entry_cannot_be_combined_with_another_model(build: Any) -> None:
    # the entry (0, 0) was stored without a model, so y of model b was accepted
    a, b = ms.Model("a"), ms.Model("b")
    x = a.add_var("x")
    X = a.add_matrix_var(2, "X")
    y = b.add_var("y")
    M = build(x, X)
    with pytest.raises(ModelMismatchError):
        M[0, 0] + y
    assert (M[0, 0] + x).constant == 1.0  # its own model still works


@pytest.mark.parametrize(
    "combine",
    [
        lambda M, z: M * z,
        lambda M, z: z * M,
        lambda M, z: M * (z - z + 2),
        lambda M, z: M / (z - z + 2),
    ],
    ids=["M_times_z", "z_times_M", "M_times_constant", "M_over_constant"],
)
def test_a_constant_matrix_cannot_be_scaled_by_another_model(combine: Any) -> None:
    # the product took z's model and dropped the matrix's (review of #282)
    a, b = ms.Model("a"), ms.Model("b")
    X = a.add_matrix_var(2, "X")
    z = b.add_var("z")
    M = 0 * X + np.eye(2)
    with pytest.raises(ModelMismatchError, match="two different models"):
        combine(M, z)
    x = a.add_var("x")
    assert combine(M, x)[0, 0] is not None  # its own model still works


@pytest.mark.parametrize(
    "combine",
    [
        lambda X, z: X * z,
        lambda X, z: X / z,
        lambda X, z: X * (z - z + 2),
        lambda X, z: (z - z + 2) * X,
    ],
    ids=["X_times_z", "X_over_z", "X_times_constant", "constant_times_X"],
)
def test_a_matrix_of_variables_and_a_scalar_of_another_model(combine: Any) -> None:
    # the models are compared first, as LinExpr does: X * z said "nonlinear", and
    # X * (z - z + 2) was accepted with model a (review of #282)
    a, b = ms.Model("a"), ms.Model("b")
    X = a.add_matrix_var(2, "X")
    z = b.add_var("z")
    with pytest.raises(ModelMismatchError, match="two different models"):
        combine(X, z)


def test_a_constant_matrix_without_a_model_still_combines_with_any() -> None:
    b = ms.Model("b")
    y = b.add_var("y")
    entry = ms.matrix([[1.0, 0.0], [0.0, 2.0]])[1, 1] + y
    assert entry.constant == 2.0
    assert entry.coefficients() == {y: 1.0}
