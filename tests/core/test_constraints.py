"""``Model.add_constraint``, constraint naming and groups (WP1 task 6, step 17).

The comparison operators that create ``LinearConstraint`` come in step 20, so
these tests build linear constraints with the internal constructor
``LinearConstraint(lhs - rhs, sense)``. Every error asserts type and full
message (US-08 AC2).
"""

from __future__ import annotations

import re
from collections.abc import Iterator

import pytest

import misdp as ms
from misdp.core.constraints import ConstraintSense, LinearConstraint
from misdp.errors import (
    DuplicateNameError,
    InvalidNameError,
    ModelMismatchError,
    UnsupportedConstruct,
)

ADD_HINT = (
    "Pass a comparison such as x + y <= 1 or X >> 0, or a list or generator of them."
)
NAME_HINT = (
    "Names must start with an ASCII letter (A-Z, a-z) or underscore and contain only "
    "ASCII letters, digits and underscores."
)


def raises[E: Exception](error: type[E], message: str) -> pytest.RaisesExc[E]:
    """Expect ``error`` with exactly ``message`` (hint included)."""
    return pytest.raises(error, match=f"^{re.escape(message)}$")


def lin(expr: ms.LinExpr | ms.Var, sense: ConstraintSense = "==") -> LinearConstraint:
    """A linear constraint ``expr <sense> 0`` (stand-in for step 20 comparisons)."""
    return LinearConstraint(expr + 0, sense)


@pytest.fixture
def model() -> tuple[ms.Model, ms.Var, ms.SymMatrixVar]:
    m = ms.Model("m")
    x = m.add_var("x")
    X = m.add_matrix_var(2, "X")
    return m, x, X


def names(m: ms.Model) -> list[str]:
    return list(m._constraint_names)


# -- naming and groups (master 5.2) ---------------------------------------------------


def test_single_unnamed_constraints_get_default_names(model: tuple) -> None:
    m, x, X = model
    g1 = m.add_constraint(lin(x - 1))
    g2 = m.add_constraint(X >> 0)
    g3 = m.add_constraint(lin(x, ">="))
    assert names(m) == ["c0", "psd0", "c1"]
    assert (g1.name, g2.name, g3.name) == ("c0", "psd0", "c1")
    assert g1.latex is None
    assert m._groups == []  # no name, no latex: no IR group
    assert m.constraints == (g1.members[0], g2.members[0], g3.members[0])


def test_single_named_constraint_is_its_own_group(model: tuple) -> None:
    m, _, X = model
    c = X >> 0
    group = m.add_constraint(c, name="psd", latex=r"X \succeq 0")
    assert names(m) == ["psd"]
    assert (group.name, group.latex, group.members) == ("psd", r"X \succeq 0", (c,))
    assert m._groups == [group]
    assert repr(group) == "<ConstraintGroup 'psd': 1 constraint>"


def test_group_false_names_a_constraint_without_a_group(model: tuple) -> None:
    m, x, X = model
    c = lin(x - 1)
    single = m.add_constraint(c, name="r0", group=False)
    unnamed = m.add_constraint(X >> 0, group=False)
    assert names(m) == ["r0", "psd0"]
    assert (single.name, single.latex, single.members) == ("r0", None, (c,))
    assert unnamed.name == "psd0"
    assert m._groups == []
    m.optimize(0)
    ir = m.compile()
    assert ([r.name for r in ir.rows], ir.groups) == (["r0"], ())


GROUP_FALSE = (
    "Model 'm': group=False needs a single constraint and no latex. "
    "Drop group=False to add a group of constraints or LaTeX."
)


def test_group_false_rejects_an_iterable(model: tuple) -> None:
    m, x, _ = model
    with raises(UnsupportedConstruct, GROUP_FALSE):
        m.add_constraint([lin(x)], name="g", group=False)
    assert m.constraints == ()


def test_group_false_rejects_latex(model: tuple) -> None:
    m, _, X = model
    with raises(UnsupportedConstruct, GROUP_FALSE):
        m.add_constraint(X >> 0, name="p", latex=r"X \succeq 0", group=False)
    assert m.constraints == ()


def test_iterable_with_name_numbers_its_members(model: tuple) -> None:
    m, x, X = model
    group = m.add_constraint((lin(X[i, i] - x) for i in range(2)), name="diag")
    assert names(m) == ["diag[0]", "diag[1]"]
    assert group.name == "diag"
    assert len(group.members) == 2
    assert m._groups == [group]
    assert repr(group) == "<ConstraintGroup 'diag': 2 constraints>"


def test_iterable_without_name_uses_default_names(model: tuple) -> None:
    m, x, X = model
    group = m.add_constraint([lin(x), X >> 0, lin(x - 1)])
    assert names(m) == ["c0", "psd0", "c1"]
    assert group.name == ""
    assert m._groups == []


def test_latex_without_name_creates_a_default_group(model: tuple) -> None:
    m, x, X = model
    g1 = m.add_constraint(X >> 0, latex=r"X \succeq 0")
    g2 = m.add_constraint([lin(x)], latex="x = 0")
    assert names(m) == ["psd0", "c0"]
    assert (g1.name, g2.name) == ("group0", "group1")
    assert m._groups == [g1, g2]


def test_empty_iterable(model: tuple) -> None:
    m, _, _ = model
    group = m.add_constraint([], name="none")
    assert group.members == ()
    assert m._groups == [group]
    assert m.add_constraint(iter(())).members == ()
    assert m.constraints == ()


def test_default_names_skip_taken_names(model: tuple) -> None:
    m, x, X = model
    m.add_constraint(lin(x), name="c0")
    m.add_constraint(X >> 0, name="psd0")
    m.add_constraint(X >> 0, name="group0")
    m.add_constraint(lin(x))
    m.add_constraint(X >> 0, latex="L")
    assert names(m) == ["c0", "psd0", "group0", "c1", "psd1"]
    assert m._groups[-1].name == "group1"


def test_same_constraint_twice_gives_two_members(model: tuple) -> None:
    m, x, _ = model
    c = lin(x)
    m.add_constraint(c)
    m.add_constraint([c, c], name="again")
    assert names(m) == ["c0", "again[0]", "again[1]"]
    assert m.constraints == (c, c, c)


def test_constant_constraints_are_accepted_by_add(model: tuple) -> None:
    # master 6 rules for constants apply at compile time (tests/compile)
    m, _, _ = model
    m.add_constraint(lin(ms.quicksum([]) + 1))
    m.add_constraint(ms.matrix([[1.0]]) >> 0)
    assert names(m) == ["c0", "psd0"]


# -- errors ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("a b", f"Constraint 'a b': invalid name. {NAME_HINT}"),
        ("edge[0]", f"Constraint 'edge[0]': invalid name. {NAME_HINT}"),
        (5, f"Constraint name 5: names must be strings. {NAME_HINT}"),
    ],
)
def test_invalid_name(model: tuple, name: object, message: str) -> None:
    m, _, X = model
    with raises(InvalidNameError, message):
        m.add_constraint(X >> 0, name=name)  # type: ignore[arg-type]
    assert m.constraints == ()


@pytest.mark.parametrize(
    ("first", "used_by"),
    [
        ("psd", "PSD constraint"),
        ("edge", "constraint group"),
        ("c", "linear constraint"),
    ],
)
def test_duplicate_name(model: tuple, first: str, used_by: str) -> None:
    m, x, X = model
    if first == "edge":
        m.add_constraint([lin(x)], name="edge")
    elif first == "psd":
        m.add_constraint(X >> 0, name="psd")
    else:
        m.add_constraint(lin(x), name="c")
    before = m.constraints
    with raises(
        DuplicateNameError,
        f"Constraint '{first}': the name is already used by a {used_by}. "
        "Choose a different name.",
    ):
        m.add_constraint([X >> 0], name=first)
    assert m.constraints == before


def test_default_name_cannot_be_reused(model: tuple) -> None:
    m, x, _ = model
    m.add_constraint(lin(x))
    with raises(
        DuplicateNameError,
        "Constraint 'c0': the name is already used by a linear constraint. "
        "Choose a different name.",
    ):
        m.add_constraint(lin(x), name="c0")


@pytest.mark.parametrize(
    ("value", "type_name"),
    [(1, "int"), ("x >= 0", "str"), (None, "NoneType")],
)
def test_not_a_constraint(model: tuple, value: object, type_name: str) -> None:
    m, _, _ = model
    with raises(
        UnsupportedConstruct,
        f"Model 'm': add_constraint() expects a constraint or an iterable of "
        f"constraints, got {type_name}. {ADD_HINT}",
    ):
        m.add_constraint(value)  # type: ignore[arg-type]


def test_expressions_and_variables_are_not_constraints(model: tuple) -> None:
    m, x, X = model
    y = m.add_vars(2, "y")
    for value, type_name in [
        (x, "Var"),
        (x + 1, "LinExpr"),
        (X, "SymMatrixVar"),
        (X + 0, "MatExpr"),
        (y, "VarVector"),
    ]:
        with raises(
            UnsupportedConstruct,
            "Constraint group 'g': add_constraint() expects a constraint or an "
            f"iterable of constraints, got {type_name}. {ADD_HINT}",
        ):
            m.add_constraint(value, name="g")  # type: ignore[arg-type]
    assert m.constraints == ()


def test_bad_item_in_iterable_adds_nothing(model: tuple) -> None:
    m, x, X = model

    def items() -> Iterator[object]:
        yield lin(x)
        yield X >> 0
        yield False

    with raises(
        UnsupportedConstruct,
        f"Constraint group 'edge': item 2 has type bool, not a constraint. {ADD_HINT}",
    ):
        m.add_constraint(items(), name="edge")  # type: ignore[arg-type]
    assert m.constraints == ()
    assert m._groups == []
    m.add_constraint(lin(x), name="edge")  # the name is still free
    with raises(
        UnsupportedConstruct,
        f"Model 'm': item 0 has type float, not a constraint. {ADD_HINT}",
    ):
        m.add_constraint([1.0])  # type: ignore[list-item]


def test_latex_must_be_a_string(model: tuple) -> None:
    m, _, X = model
    with raises(UnsupportedConstruct, "Model 'm': latex must be a string, got int."):
        m.add_constraint(X >> 0, latex=1)  # type: ignore[arg-type]
    assert m.constraints == ()


def test_constraints_of_another_model(model: tuple) -> None:
    m, _, _ = model
    other = ms.Model("other")
    z = other.add_var("z")
    Z = other.add_matrix_var(2, "Z")
    hint = "Add each constraint to the model whose variables it uses."
    with raises(
        ModelMismatchError,
        f"Model 'm': the constraint uses variables of model 'other'. {hint}",
    ):
        m.add_constraint(Z >> 0)
    with raises(
        ModelMismatchError,
        f"Constraint 'c': uses variables of model 'other', not of model 'm'. {hint}",
    ):
        m.add_constraint(lin(z), name="c")
    with raises(
        ModelMismatchError,
        f"Constraint 'g[1]': uses variables of model 'other', not of model 'm'. {hint}",
    ):
        m.add_constraint([ms.matrix([[1.0]]) >> 0, lin(z)], name="g")
    with raises(
        ModelMismatchError,
        f"Model 'm': item 0 uses variables of model 'other'. {hint}",
    ):
        m.add_constraint([lin(z)])
    assert m.constraints == ()
