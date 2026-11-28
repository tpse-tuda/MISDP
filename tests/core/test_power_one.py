"""``** 1`` is linear, so it returns the operand for every misdp type (issue #251)."""

from __future__ import annotations

import pytest

import misdp as ms
from misdp import NonlinearExpressionError, UnsupportedConstruct
from misdp.errors import NonFiniteCoefficientError


def test_var_power_one_is_the_variable() -> None:
    m = ms.Model("m")
    x = m.add_var("x")
    assert (x**1).coefficients() == {x: 1.0}


def test_linexpr_power_one_keeps_coefficients_and_constant() -> None:
    m = ms.Model("m")
    x = m.add_var("x")
    expr = (2 * x + 3) ** 1
    assert expr.coefficients() == {x: 2.0}
    assert expr.constant == 3.0


def test_symmatrixvar_power_one_keeps_every_entry() -> None:
    m = ms.Model("m")
    X = m.add_matrix_var(2, "X")
    P = X**1
    assert P.size == 2
    for i in range(2):
        for j in range(i + 1):
            assert P[i, j].coefficients() == {X[i, j]: 1.0}


def test_matexpr_power_one_keeps_every_entry() -> None:
    m = ms.Model("m")
    X = m.add_matrix_var(2, "X")
    P = (X * 2 - X) ** 1
    for i in range(2):
        for j in range(i + 1):
            assert P[i, j].coefficients() == {X[i, j]: 1.0}


def test_constant_matrix_power_one_is_the_matrix() -> None:
    P = ms.matrix([[1.0, 0.0], [0.0, 2.0]]) ** 1
    assert P[1, 1].constant == 2.0


def test_vector_power_one_is_a_vector_mistake_not_nonlinear() -> None:
    m = ms.Model("m")
    v = m.add_vars(2, "v")
    with pytest.raises(
        UnsupportedConstruct, match="vector variables support no operators"
    ):
        v**1  # type: ignore[operator]  # noqa: B018


def test_matrix_power_two_is_still_nonlinear() -> None:
    m = ms.Model("m")
    X = m.add_matrix_var(2, "X")
    with pytest.raises(NonlinearExpressionError, match="nonlinear"):
        X**2  # noqa: B018


@pytest.mark.parametrize("exponent", ["a", None, True])
def test_unknown_exponent_keeps_python_type_error(exponent: object) -> None:
    # misdp does not know these types: NotImplemented lets Python raise TypeError
    m = ms.Model("m")
    X = m.add_matrix_var(2, "X")
    with pytest.raises(TypeError):
        X**exponent  # type: ignore[operator]  # noqa: B018
    with pytest.raises(TypeError):
        (X * 2) ** exponent  # type: ignore[operator]  # noqa: B018


def test_nonfinite_exponent_keeps_its_error() -> None:
    m = ms.Model("m")
    X = m.add_matrix_var(2, "X")
    v = m.add_vars(2, "v")
    with pytest.raises(NonFiniteCoefficientError):
        X ** float("inf")  # noqa: B018
    with pytest.raises(NonFiniteCoefficientError):
        v ** float("inf")  # type: ignore[operator]  # noqa: B018


def test_power_one_keeps_the_expression_name() -> None:
    # a copy written as X * 1 would show in later messages
    m = ms.Model("m")
    X = m.add_matrix_var(2, "X")
    with pytest.raises(NonlinearExpressionError, match=r"Expression 'X \* X'"):
        (X**1) * (X**1)  # type: ignore[operator]  # noqa: B018
