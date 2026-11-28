"""Scalar, vector and matrix variables: creation, naming, labels, types, bounds."""

import math
import re
import warnings

import numpy as np
import pytest

import misdp as ms
from misdp.errors import (
    BoundsRoundedWarning,
    InvalidBoundsError,
    InvalidNameError,
    ModelMismatchError,
    UnsupportedConstruct,
)
from tests.fixtures.ir_fixtures import STABLE_SET_P3

# -- scalar variables (US-01 AC1) -----------------------------------------------


def test_add_var_defaults() -> None:
    m = ms.Model("m")
    x = m.add_var("x")
    assert (x.name, x.index, x.vtype, x.lb, x.ub) == (
        "x",
        0,
        "continuous",
        -math.inf,
        math.inf,
    )
    assert x.model is m
    assert m.variables == (x,)


def test_add_var_default_names_use_the_index() -> None:
    m = ms.Model()
    m.add_vars(2, "y")
    assert [m.add_var().name, m.add_var("z").name, m.add_var().name] == [
        "x2",
        "z",
        "x4",
    ]


class _CountingDict(dict[str, str]):
    """A name table that counts membership tests (``name in names``)."""

    lookups = 0

    def __contains__(self, key: object) -> bool:
        _CountingDict.lookups += 1
        return super().__contains__(key)


def test_unnamed_add_var_is_linear_when_default_names_are_taken() -> None:
    # names x{n}..x{2n-1} taken first: each unnamed add_var() used to scan them all
    # again from len(variables), n**2 / 2 lookups in total (item 20 of the web round)
    n = 1000
    m = ms.Model()
    m._names = _CountingDict(m._names)
    for k in range(n, 2 * n):
        m.add_var(f"x{k}")
    _CountingDict.lookups = 0
    names = [m.add_var().name for _ in range(n)]
    assert names == [f"x{k}" for k in range(2 * n, 3 * n)]
    assert _CountingDict.lookups < 10 * n


def test_unnamed_add_var_names_are_unchanged() -> None:
    # the old rule: the first free x{k} with k >= the number of variables so far
    rng = np.random.default_rng(7)
    m = ms.Model()
    taken: set[str] = set()
    count = 0
    for step in range(600):
        choice = rng.integers(4)
        if choice == 0:  # a name that later default names run into
            name = f"x{count + int(rng.integers(0, 6))}"
            if name not in taken:
                m.add_var(name)
                taken.add(name)
                count += 1
        elif choice == 1:  # a vector adds several variables at once
            size = int(rng.integers(1, 4))
            name = f"x{count + int(rng.integers(0, 6))}"  # may take a default name
            if name in taken:
                name = f"v_{step}"
            vector = m.add_vars(size, name)
            taken.add(vector.name)
            taken.update(f"{name}[{label}]" for label in range(size))
            count += size
        elif choice == 2:  # a call that fails takes no name and no index
            with pytest.raises(InvalidBoundsError):
                m.add_var(lb=1, ub=0)
        else:
            k = count
            while f"x{k}" in taken:
                k += 1
            assert m.add_var().name == f"x{k}"
            taken.add(f"x{k}")
            count += 1


def test_bounds_are_floats() -> None:
    x = ms.Model().add_var("x", lb=np.int64(1), ub=3)  # type: ignore[arg-type]
    assert (x.lb, x.ub) == (1.0, 3.0)
    assert type(x.lb) is float and type(x.ub) is float


def test_vars_hash_by_identity_and_have_no_dict() -> None:
    m = ms.Model()
    a, b = m.add_var("a"), m.add_var("b")
    assert len({a: 0, b: 1}) == 2
    assert not hasattr(a, "__dict__")
    X, Y = m.add_matrix_var(1, "X"), m.add_matrix_var(1, "Y")
    assert len({X: 0, Y: 1}) == 2


# -- vector variables -------------------------------------------------------------


def test_add_vars_with_size() -> None:
    m = ms.Model()
    y = m.add_vars(3, "y", vtype="integer", lb=0)
    assert (y.name, y.labels, len(y)) == ("y", (0, 1, 2), 3)
    assert [v.name for v in y] == ["y[0]", "y[1]", "y[2]"]
    assert [v.index for v in y] == [0, 1, 2]
    assert y[1] is m.variables[1]
    assert all(v.vtype == "integer" and v.lb == 0 for v in y)


def test_add_vars_with_labels_from_a_generator() -> None:
    m = ms.Model()
    m.add_var("x")
    y = m.add_vars((c for c in "abc"), "y")
    assert y.labels == ("a", "b", "c")
    assert y["c"].name == "y[c]"
    assert y["c"].index == 3


def test_numpy_labels_become_plain_ints() -> None:
    m = ms.Model()
    y = m.add_vars(np.arange(1, 4), "y")
    assert y.labels == (1, 2, 3)
    assert all(type(label) is int for label in y.labels)
    # numpy integers work at runtime; the static Label type is int | str (contract)
    assert y[np.int64(2)] is y[2]
    X = m.add_matrix_var(np.int64(2), "X")
    assert X.size == 2


class _Disguised(str):
    """A ``str`` whose ``str()``, ``repr()`` and truth value hide its text."""

    def __str__(self) -> str:
        return "a b"

    def __repr__(self) -> str:
        return "'fine'"

    def __bool__(self) -> bool:
        return True


def test_str_subclass_labels_become_plain_str() -> None:
    # issue #164: the label is the text itself, never what an override returns
    m = ms.Model()
    X = m.add_matrix_var([_Disguised("ok"), "zz"], "X")
    y = m.add_vars([_Disguised("ok"), np.str_("np")], "y")
    assert (X.labels, y.labels) == (("ok", "zz"), ("ok", "np"))
    assert all(type(label) is str for label in X.labels + y.labels)
    assert [v.name for v in m.variables] == [
        "X[ok,ok]",
        "X[zz,ok]",
        "X[zz,zz]",
        "y[ok]",
        "y[np]",
    ]
    assert X["ok", "zz"] is X[_Disguised("zz"), _Disguised("ok")]
    m.optimize(y["ok"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the writer warns about labels no model allows
        m.to_cbf()
    ir = m.compile()
    assert ir.matrix_vars[0].labels == ("ok", "zz")
    assert ir.vector_vars[0].labels == ("ok", "np")


@pytest.mark.parametrize("text", ["", "a b", "a,b", "a[0]"])
def test_str_subclass_cannot_hide_a_forbidden_label(text: str) -> None:
    m = ms.Model()
    message = f"Vector variable 'y': label {text!r} is not allowed"
    with pytest.raises(InvalidNameError, match=re.escape(message)):
        m.add_vars([_Disguised(text)], "y")
    assert m.variables == ()


def test_str_subclass_names_become_plain_str() -> None:
    # same root cause as issue #164: f"{name}[{label}]" would call __str__
    m = ms.Model()
    x = m.add_var(_Disguised("x"))
    y = m.add_vars(2, _Disguised("y"))
    X = m.add_matrix_var(1, _Disguised("X"))
    group = m.add_constraint([x >= 0, x <= 1], name=_Disguised("box"))
    single = m.add_constraint(y[0] >= 0, name=_Disguised("single"))
    names = [x.name, y.name, X.name, group.name, single.name]
    assert names == ["x", "y", "X", "box", "single"]
    assert all(type(name) is str for name in names)
    assert [v.name for v in m.variables] == ["x", "y[0]", "y[1]", "X[0,0]"]
    m.optimize(x)
    ir = m.compile()
    assert [row.name for row in ir.rows] == ["box[0]", "single", "box[1]"]
    assert all(type(row.name) is str for row in ir.rows)
    with pytest.raises(InvalidNameError, match=re.escape("Variable 'a b': invalid")):
        m.add_var(_Disguised("a b"))


def test_default_container_names_count_unnamed_ones() -> None:
    m = ms.Model()
    names = [
        m.add_vars(1).name,
        m.add_vars(1, "w").name,
        m.add_vars(1).name,
        m.add_matrix_var(1).name,
        m.add_matrix_var(1, "Y").name,
        m.add_matrix_var(1).name,
    ]
    assert names == ["v0", "w", "v1", "X0", "Y", "X1"]


# -- matrix variables (US-01 AC2, AC3; D2, I6) -----------------------------------------


def test_matrix_entries_match_the_stable_set_fixture() -> None:
    m = ms.Model("stable_set")
    X = m.add_matrix_var(3, vtype="binary", name="X")
    assert [(v.name, v.vtype == "binary", v.lb, v.ub) for v in m.variables] == [
        (info.name, info.integer, info.lb, info.ub) for info in STABLE_SET_P3.variables
    ]
    assert (X.name, X.size, X.labels) == ("X", 3, (0, 1, 2))


def test_matrix_entries_are_symmetric() -> None:
    m = ms.Model()
    m.add_var("before")
    X = m.add_matrix_var(4, "X")
    for i in range(4):
        for j in range(4):
            assert X[i, j] is X[j, i]
            row, col = max(i, j), min(i, j)
            assert X[i, j].index == 1 + row * (row + 1) // 2 + col
            assert X[i, j].name == f"X[{row},{col}]"
    assert X[np.int64(3), 1] is X[1, 3]


def test_labelled_matrix_from_node_list() -> None:
    nodes = ["a", "b", "c"]
    edges = [("a", "b"), ("c", "b")]
    m = ms.Model()
    X = m.add_matrix_var(nodes, "X", vtype="binary")
    assert (X.size, X.labels) == (3, ("a", "b", "c"))
    assert [v.name for v in m.variables] == [
        "X[a,a]",
        "X[b,a]",
        "X[b,b]",
        "X[c,a]",
        "X[c,b]",
        "X[c,c]",
    ]
    assert [X[u, v].name for u, v in edges] == ["X[b,a]", "X[c,b]"]
    assert X["a", "c"] is X["c", "a"]
    assert [v.name for v in X.diagonal()] == ["X[a,a]", "X[b,b]", "X[c,c]"]
    assert [(i, j, v.name) for i, j, v in X.entries()] == [
        (i, j, f"X[{i},{j}]") for k, i in enumerate(nodes) for j in nodes[: k + 1]
    ]


def test_mixed_int_and_str_labels() -> None:
    X = ms.Model().add_matrix_var([0, "s"], "X")
    assert X["s", 0].name == "X[s,0]"


def test_one_by_one_matrix() -> None:
    m = ms.Model()
    X = m.add_matrix_var(1, "X")
    assert X[0, 0].name == "X[0,0]"
    assert len(m.variables) == 1


def test_failed_creation_leaves_the_model_unchanged() -> None:
    m = ms.Model()
    with pytest.raises(InvalidBoundsError):
        m.add_matrix_var(3, "X", lb=1, ub=0)
    with pytest.raises(ms.InvalidNameError):
        m.add_vars([0, (1, 2)], "X")  # type: ignore[list-item]
    assert m.variables == ()
    assert m.add_matrix_var(2, "X").name == "X"
    assert m.add_matrix_var(1).name == "X0"


# -- binary and integer bounds (master section 6) ------------------------------------


def test_binary_bounds_are_intersected_with_unit_interval() -> None:
    m = ms.Model()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = m.add_var("b", vtype="binary")
        c = m.add_var("c", vtype="binary", lb=0, ub=1)
        d = m.add_var("d", vtype="binary", lb=1)
    assert [(v.lb, v.ub) for v in (b, c, d)] == [(0.0, 1.0), (0.0, 1.0), (1.0, 1.0)]
    assert b.vtype == "binary"


def test_integer_fractional_bounds_are_rounded_inward() -> None:
    m = ms.Model()
    message = (
        "Variable 'z': fractional bounds [-0.5, 2.5] of an integer variable were "
        "rounded inward to [0, 2]."
    )
    with pytest.warns(BoundsRoundedWarning, match=f"^{re.escape(message)}$") as rec:
        z = m.add_var("z", vtype="integer", lb=-0.5, ub=2.5)
    assert (z.lb, z.ub) == (0.0, 2.0)
    assert rec[0].filename == __file__  # points at the caller, not at misdp


def test_binary_fractional_bound_is_rounded() -> None:
    with pytest.warns(BoundsRoundedWarning, match="rounded inward to \\[0, 0\\]"):
        b = ms.Model().add_var("b", vtype="binary", ub=0.5)
    assert (b.lb, b.ub) == (0.0, 0.0)


def test_matrix_rounding_warns_once() -> None:
    with pytest.warns(BoundsRoundedWarning) as rec:
        X = ms.Model().add_matrix_var(3, "X", vtype="integer", lb=0.5)
    assert len(rec) == 1
    assert str(rec[0].message).startswith("Matrix variable 'X': fractional bounds")
    assert all(v.lb == 1.0 for _, _, v in X.entries())


def test_float_noise_is_not_rounded_away() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = ms.Model().add_var(
            "z", vtype="integer", lb=0.1 * 3 * 10 - 1e-15, ub=2.9999999999999996
        )
    assert (z.lb, z.ub) == (3.0, 3.0)


def test_integer_infinite_bounds_stay() -> None:
    z = ms.Model().add_var("z", vtype="integer")
    assert (z.lb, z.ub) == (-math.inf, math.inf)


# -- set_vtype and set_bounds ----------------------------------------------------------


def test_set_vtype_on_some_matrix_entries() -> None:
    m = ms.Model()
    X = m.add_matrix_var(3, "X", lb=0, ub=4)
    m.set_vtype(X.diagonal(), "integer")
    assert [v.vtype for v in m.variables] == [
        "integer",
        "continuous",
        "integer",
        "continuous",
        "continuous",
        "integer",
    ]


def test_set_vtype_accepts_containers() -> None:
    m = ms.Model()
    X = m.add_matrix_var(2, "X")
    y = m.add_vars(2, "y", lb=0.5, ub=3)
    m.set_vtype(X, "binary")
    assert all((v.vtype, v.lb, v.ub) == ("binary", 0.0, 1.0) for v in X.diagonal())
    with pytest.warns(BoundsRoundedWarning) as rec:
        m.set_vtype(y, "integer")
    assert len(rec) == 1
    assert str(rec[0].message).endswith(" Bounds of 1 more variables were rounded.")
    assert [(v.lb, v.ub) for v in y] == [(1.0, 3.0), (1.0, 3.0)]


def test_set_vtype_back_to_continuous_keeps_bounds() -> None:
    m = ms.Model()
    b = m.add_var("b", vtype="binary")
    m.set_vtype(b, "continuous")
    assert (b.vtype, b.lb, b.ub) == ("continuous", 0.0, 1.0)


def test_set_bounds_keeps_unspecified_bound() -> None:
    m = ms.Model()
    x = m.add_var("x", lb=-1, ub=1)
    m.set_bounds(x, ub=5)
    assert (x.lb, x.ub) == (-1.0, 5.0)
    m.set_bounds([x], lb=-math.inf)
    assert (x.lb, x.ub) == (-math.inf, 5.0)


def test_set_bounds_on_binary_intersects() -> None:
    m = ms.Model()
    b = m.add_var("b", vtype="binary")
    m.set_bounds(b, lb=-math.inf, ub=math.inf)
    assert (b.lb, b.ub) == (0.0, 1.0)
    m.set_bounds(b, lb=1)
    assert (b.lb, b.ub) == (1.0, 1.0)


def test_large_fractional_bound_is_rounded_inward() -> None:
    # a relative tolerance would snap 1e9 + 0.6 outward to 1e9 + 1
    with pytest.warns(BoundsRoundedWarning):
        z = ms.Model().add_var("z", vtype="integer", lb=-1e9 - 0.6, ub=1e9 + 0.6)
    assert (z.lb, z.ub) == (-1e9, 1e9)


def test_set_bounds_is_all_or_nothing() -> None:
    m = ms.Model()
    y = m.add_vars(3, "y", ub=1)
    m.set_bounds(y[2], ub=-1)
    with pytest.raises(InvalidBoundsError, match="^Variable 'y\\[2\\]'"):
        m.set_bounds(y, lb=0)
    assert [v.lb for v in y] == [-math.inf] * 3


def test_escalated_rounding_warning_changes_nothing() -> None:  # issue #223
    m = ms.Model()
    a = m.add_var("a")
    z = m.add_var("z", vtype="integer")
    y = m.add_vars(2, "y", lb=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", BoundsRoundedWarning)
        with pytest.raises(BoundsRoundedWarning):
            m.set_bounds([a, z], lb=0.5)
        with pytest.raises(BoundsRoundedWarning):
            m.set_vtype(y, "integer")
    assert (a.lb, z.lb) == (-math.inf, -math.inf)
    assert [(v.vtype, v.lb) for v in y] == [("continuous", 0.5)] * 2


def test_set_bounds_rejects_variables_of_another_model() -> None:
    m, other = ms.Model("m"), ms.Model("other")
    x = m.add_var("x")
    z = other.add_var("z")
    message = "Variable 'z': belongs to model 'other', not to model 'm'."
    with pytest.raises(ModelMismatchError, match=f"^{message}$"):
        m.set_bounds([x, z], lb=0)
    assert x.lb == -math.inf


@pytest.mark.parametrize("bad", ["x", 3, [1.0]])
def test_set_vtype_rejects_non_variables(bad: object) -> None:
    m = ms.Model("m")
    m.add_var("x")
    with pytest.raises(
        UnsupportedConstruct, match="^Model 'm': set_vtype expects variables, got "
    ):
        m.set_vtype(bad, "integer")  # type: ignore[arg-type]
