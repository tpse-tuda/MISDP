"""Objective: ``optimize`` and its warnings (WP1 task 5, step 16).

Every error and warning asserts type and full message (US-04, US-08 AC2).
"""

from __future__ import annotations

import fractions
import re
import warnings

import numpy as np
import pytest

import misdp as ms
from misdp.errors import (
    DimensionError,
    ModelMismatchError,
    NonFiniteCoefficientError,
    NoObjectiveWarning,
    ObjectiveReplacedWarning,
    UnsupportedConstruct,
)

SCALAR_HINT = (
    "Reduce it to a scalar, e.g. ms.trace(X) or ms.inner(C, X) for a matrix, "
    "y.sum() or c @ y for a vector."
)


def exact(message: str) -> str:
    """Regex that matches exactly ``message``."""
    return f"^{re.escape(message)}$"


def model() -> tuple[ms.Model, ms.Var, ms.Var]:
    m = ms.Model("m")
    return m, m.add_var("x"), m.add_var("y")


def objective(m: ms.Model) -> tuple[str, tuple[tuple[int, float], ...], float, bool]:
    """The objective as the canonicalizer will see it (no warnings expected)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return m._objective_for_ir()


def test_optimize_min_and_max() -> None:
    m, x, y = model()
    m.optimize(2 * y - x + 3)
    assert objective(m) == ("MIN", ((0, -1.0), (1, 2.0)), 3.0, True)
    m2, x2, _ = model()
    m2.optimize(x2, sense="max")
    assert objective(m2) == ("MAX", ((0, 1.0),), 0.0, True)
    m3, x3, _ = model()
    m3.optimize(x3, "min")
    assert objective(m3) == ("MIN", ((0, 1.0),), 0.0, True)


@pytest.mark.parametrize("sense", ["MIN", "Max", "minimize", "", None, 1, True])
def test_optimize_rejects_invalid_sense(sense: object) -> None:
    m, x, _ = model()
    with pytest.raises(UnsupportedConstruct) as info:
        m.optimize(x, sense=sense)  # type: ignore[arg-type]
    assert str(info.value) == (
        f"Model 'm': invalid objective sense {sense!r}. Use sense='min' or sense='max'."
    )
    assert info.value.element == "m"
    assert m._objective is None  # a failed call changes nothing


def test_objective_from_containers_and_sums() -> None:
    m, _, _ = model()
    v = m.add_vars(3, "v")
    m.optimize(np.array([0.0, 2.0, 1.0]) @ v)
    assert objective(m)[1] == ((3, 2.0), (4, 1.0))
    m2, x, y = model()
    m2.optimize(ms.quicksum([x, y, x, 1]), sense="max")
    assert objective(m2) == ("MAX", ((0, 2.0), (1, 1.0)), 1.0, True)


@pytest.mark.parametrize(
    ("value", "const"),
    [
        (0, 0.0),
        (5, 5.0),
        (-2.5, -2.5),
        (np.float64(1.5), 1.5),
        (np.int64(7), 7.0),
        (fractions.Fraction(1, 4), 0.25),
    ],
)
def test_constant_objective(value: float, const: float) -> None:
    m, _, _ = model()
    m.optimize(value, sense="max")
    sense, coeffs, result, has_objective = objective(m)
    assert (sense, coeffs, result, has_objective) == ("MAX", (), const, True)
    assert type(result) is float  # master I1: no numpy scalars in the IR


def test_constant_expression_objective() -> None:
    m, x, _ = model()
    m.optimize(x - x + 4)
    assert objective(m) == ("MIN", (), 4.0, True)


def test_objective_values_are_python_types() -> None:
    # master I1: indices are int, values float, never numpy scalars or bools
    m, x, y = model()
    scaled_y = y * np.int64(3)  # type: ignore[operator]  # numpy stubs
    m.optimize(np.float64(2.0) * x + scaled_y + np.float32(0.5))
    _, coeffs, const, _ = objective(m)
    assert all(type(i) is int and type(c) is float for i, c in coeffs)
    assert type(const) is float


def test_objective_replaced_warning() -> None:
    m, x, y = model()
    m.optimize(x + 1)
    with pytest.warns(
        ObjectiveReplacedWarning,
        match=exact(
            "Model 'm': the objective 'maximize 2*y' replaces the earlier objective "
            "'minimize x + 1'."
        ),
    ) as record:
        m.optimize(2 * y, sense="max")
    assert len(record) == 1
    assert record[0].filename == __file__  # points at the user's line
    assert objective(m) == ("MAX", ((1, 2.0),), 0.0, True)  # last call wins


def test_objective_replaced_by_constant() -> None:
    m, x, _ = model()
    m.optimize(x, sense="max")
    with pytest.warns(
        ObjectiveReplacedWarning,
        match=exact(
            "Model 'm': the objective 'minimize 0' replaces the earlier objective "
            "'maximize x'."
        ),
    ):
        m.optimize(0)
    assert objective(m) == ("MIN", (), 0.0, True)


def test_first_objective_does_not_warn() -> None:
    m, x, _ = model()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.optimize(x)


def test_no_objective_warning() -> None:
    m, _, _ = model()
    with pytest.warns(
        NoObjectiveWarning,
        match=exact(
            "Model 'm': no objective was set; it is written as a feasibility problem "
            "(OBJSENSE MIN, zero objective). Call optimize(...), or optimize(0) to "
            "mark a feasibility problem explicitly."
        ),
    ) as record:
        result = m._objective_for_ir()
    assert len(record) == 1
    # master 5.1 I8 and writer rule W11
    assert result == ("MIN", (), 0.0, False)


def test_optimize_zero_is_feasibility_without_warning() -> None:
    m, _, _ = model()
    m.optimize(0)
    assert objective(m) == ("MIN", (), 0.0, True)


def test_failed_call_keeps_objective_and_does_not_warn() -> None:
    m, x, _ = model()
    m.optimize(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UnsupportedConstruct):
            m.optimize("x", sense="max")  # type: ignore[arg-type]
        with pytest.raises(NonFiniteCoefficientError):
            m.optimize(float("nan"), sense="max")
    assert objective(m) == ("MIN", ((0, 1.0),), 0.0, True)


def test_matrix_and_vector_objectives_are_rejected() -> None:
    m, _, _ = model()
    X = m.add_matrix_var(2, "X")
    v = m.add_vars(2, "v")
    with pytest.raises(
        DimensionError,
        match=exact(
            "Model 'm': the objective must be a scalar expression, got the matrix "
            f"variable 'X'. {SCALAR_HINT}"
        ),
    ):
        m.optimize(X)  # type: ignore[arg-type]
    with pytest.raises(
        DimensionError,
        match=exact(
            "Model 'm': the objective must be a scalar expression, got the vector "
            f"variable 'v'. {SCALAR_HINT}"
        ),
    ):
        m.optimize(v, sense="max")  # type: ignore[arg-type]
    assert m._objective is None


def test_matrix_expression_objective_is_rejected() -> None:
    m, x, _ = model()
    X = m.add_matrix_var(2, "X")
    message = exact(
        "Model 'm': the objective must be a scalar expression, got a matrix "
        f"expression. {SCALAR_HINT}"
    )
    for expr in (2 * X, X - np.eye(2), ms.matrix([[x]])):
        with pytest.raises(DimensionError, match=message):
            m.optimize(expr)  # type: ignore[arg-type]
    assert m._objective is None


def test_matrix_reduced_to_scalar_is_accepted() -> None:
    m, _, _ = model()
    X = m.add_matrix_var(2, "X")
    m.optimize(ms.trace(X) + (2 * X)[0, 1], sense="max")
    assert objective(m) == ("MAX", ((2, 1.0), (3, 2.0), (4, 1.0)), 0.0, True)


@pytest.mark.parametrize(
    ("value", "type_name"),
    [
        (True, "bool"),
        (np.bool_(False), "bool"),
        ("x", "str"),
        (None, "NoneType"),
        ([1, 2], "list"),
        (1 + 2j, "complex"),
    ],
)
def test_unsupported_objective_types(value: object, type_name: str) -> None:
    m, _, _ = model()
    with pytest.raises(
        UnsupportedConstruct,
        match=exact(
            f"Model 'm': the objective has type {type_name}. Pass a variable, a "
            "linear expression or a number; sum terms with ms.quicksum(...)."
        ),
    ):
        m.optimize(value)  # type: ignore[arg-type]


def test_generator_objective_is_rejected() -> None:
    m, x, y = model()
    with pytest.raises(UnsupportedConstruct, match="has type generator"):
        m.optimize(v for v in (x, y))  # type: ignore[arg-type]


def test_constraint_objective_is_rejected() -> None:
    m, _, _ = model()
    # comparisons are step 20; an instance is enough to test the check
    constraint = object.__new__(ms.LinearConstraint)
    with pytest.raises(
        UnsupportedConstruct,
        match=exact(
            "Model 'm': the objective is a constraint, not an expression. Pass an "
            "expression such as x + 2 * y; add constraints with m.add_constraint(...)."
        ),
    ):
        m.optimize(constraint, sense="max")  # type: ignore[arg-type]


def test_psd_constraint_objective_is_rejected() -> None:
    m, _, _ = model()
    X = m.add_matrix_var(2, "X")
    with pytest.raises(UnsupportedConstruct, match="the objective is a constraint"):
        m.optimize(X >> 0)  # type: ignore[arg-type]
    assert m._objective is None


@pytest.mark.parametrize("value", [float("inf"), -np.inf, float("nan"), 10**400])
def test_non_finite_objective(value: float) -> None:
    m, _, _ = model()
    with pytest.raises(NonFiniteCoefficientError):
        m.optimize(value)


def test_objective_from_another_model() -> None:
    m, _, _ = model()
    other = ms.Model("other")
    z = other.add_var("z")
    with pytest.raises(
        ModelMismatchError,
        match=exact(
            "Model 'm': the objective 'z + 1' uses variables of model 'other'. "
            "Build the objective from the variables of this model."
        ),
    ):
        m.optimize(z + 1)
    with pytest.raises(ModelMismatchError, match="the objective 'z' uses"):
        m.optimize(z, sense="max")
    assert m._objective is None
