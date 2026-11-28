"""Every error case of US-01, asserting type and full message (US-08 AC2).

Later WP1 steps add the error cases of US-02 to US-08 here.
"""

import math
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import misdp as ms
from misdp.errors import (
    DimensionError,
    DuplicateNameError,
    IndexOutOfRangeError,
    InvalidBoundsError,
    InvalidNameError,
    InvalidVTypeError,
    ModelMismatchError,
    NonFiniteCoefficientError,
    NonlinearExpressionError,
    UnsupportedConstruct,
)


def raises[E: Exception](error: type[E], message: str) -> pytest.RaisesExc[E]:
    """Expect ``error`` with exactly ``message`` (hint included)."""
    return pytest.raises(error, match=f"^{re.escape(message)}$")


# -- US-01: matrix size <= 0 -> clear error naming the variable ---------------------


@pytest.mark.parametrize("size", [0, -2, np.int64(0)])
def test_matrix_size_not_positive(size: int) -> None:
    m = ms.Model()
    message = f"Matrix variable 'X': size must be at least 1, got {int(size)}."
    with raises(DimensionError, message) as info:
        m.add_matrix_var(size, "X")
    assert info.value.element == "X"


def test_matrix_empty_label_list() -> None:
    m = ms.Model()
    message = (
        "Matrix variable 'X': the list of labels is empty; size must be at least 1."
    )
    with raises(DimensionError, message):
        m.add_matrix_var([], "X")


def test_vector_size_not_positive() -> None:
    message = "Vector variable 'y': size must be at least 1, got 0."
    with raises(DimensionError, message):
        ms.Model().add_vars(0, "y")


def test_unnamed_matrix_error_uses_default_name() -> None:
    message = "Matrix variable 'X0': size must be at least 1, got 0."
    with raises(DimensionError, message):
        ms.Model().add_matrix_var(0)


# -- US-01: duplicate variable name -> error ------------------------------------------


@pytest.mark.parametrize(
    ("first", "used_by"),
    [
        (lambda m: m.add_var("x"), "variable"),
        (lambda m: m.add_vars(2, "x"), "vector variable"),
        (lambda m: m.add_matrix_var(2, "x"), "matrix variable"),
    ],
)
@pytest.mark.parametrize(
    ("second", "kind"),
    [
        (lambda m: m.add_var("x"), "Variable"),
        (lambda m: m.add_vars(2, "x"), "Vector variable"),
        (lambda m: m.add_matrix_var(2, "x"), "Matrix variable"),
    ],
)
def test_duplicate_name_across_kinds(
    first: Callable[[ms.Model], object],
    used_by: str,
    second: Callable[[ms.Model], object],
    kind: str,
) -> None:
    m = ms.Model()
    first(m)
    message = (
        f"{kind} 'x': the name is already used by a {used_by}. Choose a different name."
    )
    with raises(DuplicateNameError, message) as info:
        second(m)
    assert info.value.element == "x"


def test_default_name_skips_names_the_user_took() -> None:
    # review of #31: default names must not get stuck on a user-chosen name
    m = ms.Model()
    m.add_var("x1")  # index 0
    assert m.add_var().name == "x2"  # index 1; x1 is taken
    assert m.add_var().name == "x3"  # index 2; x2 is taken


def test_default_container_names_skip_names_the_user_took() -> None:
    m = ms.Model()
    m.add_vars(2, "v0")
    m.add_matrix_var(2, "X0")
    m.add_vars(1, "v2")
    assert [m.add_vars(1).name for _ in range(3)] == ["v1", "v3", "v4"]
    assert [m.add_matrix_var(1).name for _ in range(2)] == ["X1", "X2"]


def test_duplicate_label() -> None:
    message = "Vector variable 'y': label 'a' occurs more than once."
    with raises(DuplicateNameError, message):
        ms.Model().add_vars(["a", "b", "a"], "y")


def test_labels_with_same_entry_name() -> None:
    message = "Matrix variable 'X': labels 1 and '1' give the same entry name."
    with raises(DuplicateNameError, message):
        ms.Model().add_matrix_var([1, "1"], "X")


# -- US-01: index out of range -> error naming variable, index and size --------------


def test_matrix_index_out_of_range() -> None:
    m = ms.Model()
    X = m.add_matrix_var(3, "X")
    message = (
        "Matrix variable 'X': index (5, 0) is out of range for size 3. "
        "Valid labels: 0, 1, 2."
    )
    with raises(IndexOutOfRangeError, message) as info:
        X[5, 0]
    assert info.value.element == "X"
    with raises(IndexOutOfRangeError, message.replace("(5, 0)", "(0, 5)")):
        X[0, 5]


def test_matrix_index_out_of_range_numpy_and_str() -> None:
    m = ms.Model()
    X = m.add_matrix_var(["a", "b"], "X")
    message = (
        "Matrix variable 'X': index ('a', 3) is out of range for size 2. "
        "Valid labels: 'a', 'b'."
    )
    with raises(IndexOutOfRangeError, message):
        X["a", np.int64(3)]


def test_matrix_index_bool_is_not_a_label() -> None:
    # review of #31: a wrong type is not "out of range"
    X = ms.Model().add_matrix_var(2, "X")
    message = (
        "Matrix variable 'X': label True of index (True, 0) has type bool. "
        "Labels are int or str. Use 0 and 1 instead of False and True."
    )
    with raises(UnsupportedConstruct, message):
        X[True, 0]


def test_matrix_index_float_is_not_a_label() -> None:
    X = ms.Model().add_matrix_var(2, "X")
    message = (
        "Matrix variable 'X': label 1.0 of index (0, 1.0) has type float. "
        "Labels are int or str."
    )
    with raises(UnsupportedConstruct, message):  # numpy int shown as plain int
        X[np.int64(0), 1.0]  # type: ignore[index]


@pytest.mark.parametrize("label", [True, np.bool_(False), 0.0, None])
def test_vector_index_of_wrong_type(label: object) -> None:
    y = ms.Model().add_vars(2, "y")
    with pytest.raises(UnsupportedConstruct, match=r"^Vector variable 'y': index "):
        y[label]  # type: ignore[index]


def test_vector_index_out_of_range() -> None:
    y = ms.Model().add_vars(3, "y")
    message = (
        "Vector variable 'y': index 3 is out of range for size 3. "
        "Valid labels: 0, 1, 2."
    )
    with raises(IndexOutOfRangeError, message):
        y[3]


def test_long_label_list_is_shortened() -> None:
    y = ms.Model().add_vars(20, "y")
    message = (
        "Vector variable 'y': index -1 is out of range for size 20. "
        "Valid labels: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ... (20 labels)."
    )
    with raises(IndexOutOfRangeError, message):
        y[-1]


@pytest.mark.parametrize("key", [0, (0,), (0, 1, 2), (slice(None), 0)])
def test_matrix_index_not_a_pair(key: object) -> None:
    X = ms.Model().add_matrix_var(3, "X")
    message = (
        f"Matrix variable 'X': index {key!r} is not a pair of labels. Access entries "
        "as X[i, j]; slices and single indices are not supported."
    )
    with raises(UnsupportedConstruct, message):
        X[key]  # type: ignore[index]


# -- US-01: lower bound > upper bound -> error -------------------------------------


def test_lower_bound_greater_than_upper_bound() -> None:
    message = "Variable 'x': lower bound 2 is greater than upper bound 1."
    with raises(InvalidBoundsError, message) as info:
        ms.Model().add_var("x", lb=2, ub=1)
    assert info.value.element == "x"


def test_lower_bound_greater_than_upper_bound_matrix() -> None:
    message = "Matrix variable 'X': lower bound 0.5 is greater than upper bound -0.5."
    with raises(InvalidBoundsError, message):
        ms.Model().add_matrix_var(2, "X", lb=0.5, ub=-0.5)


def test_set_bounds_lower_greater_than_current_upper() -> None:
    m = ms.Model()
    X = m.add_matrix_var(2, "X", ub=1)
    message = "Variable 'X[1,0]': lower bound 3 is greater than upper bound 1."
    with raises(InvalidBoundsError, message):
        m.set_bounds(X[0, 1], lb=3)


@pytest.mark.parametrize(("lb", "ub"), [(math.inf, math.inf), (-math.inf, -math.inf)])
def test_infinite_bound_on_wrong_side(lb: float, ub: float) -> None:
    message = (
        f"Variable 'x': bounds [{lb}, {ub}] leave no feasible value. Use -inf as lower "
        "and inf as upper bound for an unbounded variable."
    )
    with raises(InvalidBoundsError, message):
        ms.Model().add_var("x", lb=lb, ub=ub)


def test_nan_bound() -> None:
    with raises(NonFiniteCoefficientError, "Variable 'x': upper bound is NaN."):
        ms.Model().add_var("x", ub=math.nan)


@pytest.mark.parametrize(
    ("bounds", "which"),
    [({"lb": -(10**400)}, "lower"), ({"ub": 10**5000}, "upper")],
    ids=["lower", "upper"],
)
def test_bound_too_large_for_a_float(bounds: dict[str, int], which: str) -> None:
    # #87: float() raised a raw OverflowError
    message = f"Variable 'x': {which} bound is too large for a float."
    with raises(InvalidBoundsError, message):
        ms.Model().add_var("x", **bounds)  # type: ignore[arg-type]
    m = ms.Model()
    x = m.add_var("x")
    with raises(InvalidBoundsError, message):
        m.set_bounds(x, **bounds)  # type: ignore[arg-type]


_BIG = np.array([[10**400, 0], [0, 1]], dtype=object)
_VECTOR = "Vector variable 'y': the coefficient array contains inf or nan."


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda y, X: [10**400, 1] @ y, _VECTOR),
        (lambda y, X: y @ [10**400, 1], _VECTOR),
        (
            lambda y, X: X >> _BIG,
            "PSD constraint 'X >> 2x2 array': the array contains inf or nan.",
        ),
        (
            lambda y, X: X + _BIG,
            "Expression 'X + 2x2 array': the array contains inf or nan.",
        ),
        (
            lambda y, X: y[0] * _BIG,
            "Expression 'y[0] * 2x2 array': the array contains inf or nan.",
        ),
        (
            lambda y, X: ms.inner([[10**400, 0], [0, 1]], X),  # type: ignore[arg-type]
            "inner: C contains inf or nan.",
        ),
    ],
    ids=["array @ y", "y @ array", "X >> A", "X + A", "x * A", "inner"],
)
def test_int_too_large_for_a_float_in_an_array(
    build: Callable[[Any, Any], object], message: str
) -> None:
    # #187 item 1: np.asarray(..., dtype=float) raised a raw OverflowError
    m = ms.Model()
    y, X = m.add_vars(2, "y"), m.add_matrix_var(2, "X")
    with raises(NonFiniteCoefficientError, message):
        build(y, X)


# -- side effects of the #224, #225, #221 fixes (#238 review point 7) ---------------


def test_power_with_an_exponent_of_another_model() -> None:
    x = ms.Model("a").add_var("x")
    z = ms.Model("b").add_var("z")
    with raises(
        ModelMismatchError,
        "Expression 'x ** 1': combines variables of two different models ('a' and "
        "'b'). Build each expression from the variables of one model.",
    ):
        x ** (z - z + 1)  # type: ignore[operator]


def test_inner_with_a_ragged_list() -> None:
    X = ms.Model().add_matrix_var(2, "X")
    with raises(
        UnsupportedConstruct, "inner: C has type list; it must be an array of numbers."
    ):
        ms.inner([[1, 2], [3]], X)  # type: ignore[arg-type]


@pytest.mark.parametrize("as_array", [False, True])
def test_inner_says_the_same_for_a_nested_list_and_an_object_array(
    as_array: bool,
) -> None:
    # a nested list got the generic "C has type list" message (#253)
    m = ms.Model()
    x, X = m.add_var("x"), m.add_matrix_var(2, "X")
    one = x - x + 1

    def c(rows: list[list[object]]) -> Any:
        return np.array(rows, dtype=object) if as_array else rows

    # constant expressions count as numbers (#246)
    taken = ms.inner(c([[one, 0], [0, one]]), X)
    assert taken.coefficients() == ms.inner(np.eye(2), X).coefficients()
    with raises(
        NonlinearExpressionError,
        "inner: C must be a numeric array; an inner product of two expressions is "
        "not linear. Pass the coefficients as a numpy array.",
    ):
        ms.inner(c([[x, 0], [0, 1]]), X)


@pytest.mark.parametrize("as_array", [False, True])
def test_vector_matmul_says_the_same_for_a_nested_list_and_an_object_array(
    as_array: bool,
) -> None:
    # the change of #253 reaches v @ too: a nested list said "must hold numbers"
    m = ms.Model()
    x, v = m.add_var("x"), m.add_vars(2, "v")
    one = x - x + 1

    def c(rows: list[list[object]]) -> Any:
        return np.array(rows, dtype=object) if as_array else rows

    name = "ndarray" if as_array else "list"
    with raises(
        NonlinearExpressionError,
        f"Expression 'v @ {name}': nonlinear expressions are not supported. "
        "Multiply and divide expressions only by numbers. Products of variables "
        "need an extra variable and linearization constraints.",
    ):
        v @ c([[x, 0], [0, 1]])
    # constant expressions count as numbers (#246): a 2x1 array of them
    with pytest.raises(DimensionError, match=re.escape("array of shape (2, 1)")):
        v @ c([[one], [one]])


@pytest.mark.filterwarnings("error")  # no numpy ComplexWarning may leak
def test_matmul_with_a_complex_number_of_zero_imaginary_part() -> None:
    y = ms.Model().add_vars(2, "y")
    message = (
        "Vector variable 'y': the coefficient array is complex; coefficients must be "
        "real."
    )
    with raises(UnsupportedConstruct, message):
        [np.complex128(1 + 0j), 2.0] @ y  # type: ignore[operator]


def test_bound_not_a_number() -> None:
    with raises(InvalidBoundsError, "Variable 'x': lower bound '0' is not a number."):
        ms.Model().add_var("x", lb="0")  # type: ignore[arg-type]


# -- binary and integer bounds (master section 6, US-05 defaults) ----------------------


@pytest.mark.parametrize(
    ("lb", "ub", "bad"),
    [
        (2, 3, "lower bound 2"),
        (-3, -1, "lower bound -3"),
        (-math.inf, 5, "upper bound 5"),  # US-05: "ub = 5 -> error"
        (-0.5, 1, "lower bound -0.5"),
    ],
)
def test_binary_bounds_outside_unit_interval(lb: float, ub: float, bad: str) -> None:
    message = (
        f"Variable 'b': {bad} lies outside [0, 1] of a binary variable. "
        "Omit the bounds or use bounds inside [0, 1]."
    )
    with raises(InvalidBoundsError, message):
        ms.Model().add_var("b", vtype="binary", lb=lb, ub=ub)


def test_set_bounds_binary_outside_unit_interval() -> None:
    m = ms.Model()
    b = m.add_var("b", vtype="binary")
    message = (
        "Variable 'b': upper bound 7 lies outside [0, 1] of a binary variable. "
        "Omit the bounds or use bounds inside [0, 1]."
    )
    with raises(InvalidBoundsError, message):
        m.set_bounds(b, ub=7)
    assert (b.lb, b.ub) == (0.0, 1.0)


def test_integer_bounds_without_integer() -> None:
    message = "Variable 'z': bounds [0.2, 0.8] contain no integer."
    with raises(InvalidBoundsError, message):
        ms.Model().add_var("z", vtype="integer", lb=0.2, ub=0.8)


def test_set_vtype_binary_outside_unit_interval() -> None:
    m = ms.Model()
    x = m.add_var("x", lb=2)
    message = (
        "Variable 'x': lower bound 2 lies outside [0, 1] of a binary variable. "
        "Omit the bounds or use bounds inside [0, 1]."
    )
    with raises(InvalidBoundsError, message):
        m.set_vtype(x, "binary")
    assert x.vtype == "continuous"


# -- names, labels and types -----------------------------------------------------


# ASCII: "größe" is refused, so "letter" alone misleads (#95)
_NAME_HINT = (
    "Names must start with an ASCII letter (A-Z, a-z) or underscore and contain only "
    "ASCII letters, digits and underscores."
)


@pytest.mark.parametrize("name", ["1x", "x y", "", "X[0]", "ä"])
def test_invalid_name(name: str) -> None:
    with raises(InvalidNameError, f"Variable '{name}': invalid name. {_NAME_HINT}"):
        ms.Model().add_var(name)


def test_name_not_a_string() -> None:
    with raises(
        InvalidNameError, f"Matrix variable name 3: names must be strings. {_NAME_HINT}"
    ):
        ms.Model().add_matrix_var(2, 3)  # type: ignore[arg-type]


def test_tuple_label_hint() -> None:
    message = (
        "Matrix variable 'X': label (0, 1) has type tuple. Tuple labels are not "
        "supported; number the items instead, e.g. pos = {v: k for k, v in "
        "enumerate(G)}, add_matrix_var(len(pos)) and X[pos[u], pos[v]]."
    )
    with raises(InvalidNameError, message):
        ms.Model().add_matrix_var([(0, 1), (1, 2)], "X")  # type: ignore[list-item]


@pytest.mark.parametrize("label", [1.5, None])
def test_label_of_wrong_type(label: object) -> None:
    message = (
        f"Vector variable 'y': label {label!r} has type {type(label).__name__}. "
        "Labels must be int or str."
    )
    with raises(InvalidNameError, message):
        ms.Model().add_vars([0, label], "y")  # type: ignore[list-item]


def test_bool_label() -> None:
    message = (
        "Vector variable 'y': label True is a bool; labels must be int or str. "
        "Use 0 and 1 instead of False and True."
    )
    with raises(InvalidNameError, message):
        ms.Model().add_vars([True, False], "y")


@pytest.mark.parametrize("label", ["", "a b", "a,b", "x[1]"])
def test_str_label_with_forbidden_characters(label: str) -> None:
    message = (
        f"Vector variable 'y': label {label!r} is not allowed; string labels must be "
        "non-empty and contain no spaces, commas or brackets."
    )
    with raises(InvalidNameError, message):
        ms.Model().add_vars([label], "y")


@pytest.mark.parametrize("index", [2.0, True, None])
def test_index_of_wrong_type(index: object) -> None:
    message = (
        f"Matrix variable 'X': index {index!r} has type {type(index).__name__}. "
        "Pass a size n (labels 0..n-1) or a list of int or str labels."
    )
    with raises(UnsupportedConstruct, message):
        ms.Model().add_matrix_var(index, "X")  # type: ignore[arg-type]


def test_index_is_a_string() -> None:
    message = (
        "Vector variable 'y': index 'abc' is a string. Pass a list of labels instead, "
        "e.g. ['abc']."
    )
    with raises(UnsupportedConstruct, message):
        ms.Model().add_vars("abc", "y")


@pytest.mark.parametrize("vtype", ["bool", "Binary", 1])
def test_invalid_vtype(vtype: object) -> None:
    message = (
        f"Variable 'x': invalid variable type {vtype!r}. "
        "Use 'continuous', 'integer' or 'binary'."
    )
    with raises(InvalidVTypeError, message):
        ms.Model().add_var("x", vtype=vtype)  # type: ignore[arg-type]


def test_set_vtype_invalid() -> None:
    m = ms.Model()
    x = m.add_var("x")
    with pytest.raises(InvalidVTypeError, match="^Variable 'x': invalid variable type"):
        m.set_vtype(x, "int")  # type: ignore[arg-type]


def test_set_vtype_none() -> None:
    m = ms.Model()
    x = m.add_var("x")
    message = (
        "Variable 'x': invalid variable type None. "
        "Use 'continuous', 'integer' or 'binary'."
    )
    with raises(InvalidVTypeError, message):
        m.set_vtype(x, None)  # type: ignore[arg-type]


def test_index_is_a_set() -> None:
    message = (
        "Matrix variable 'X': index is a set, whose order is not deterministic. "
        "Pass a list instead, e.g. sorted(labels)."
    )
    with raises(UnsupportedConstruct, message):
        ms.Model().add_matrix_var({"a", "b"}, "X")


# -- empty variable lists still check their arguments (review of #31) ---------------


def test_set_vtype_on_empty_list_rejects_invalid_vtype() -> None:
    message = (
        "Model 'm': invalid variable type 'bogus'. "
        "Use 'continuous', 'integer' or 'binary'."
    )
    with raises(InvalidVTypeError, message):
        ms.Model("m").set_vtype([], "bogus")  # type: ignore[arg-type]


def test_set_bounds_on_empty_list_rejects_invalid_bounds() -> None:
    with raises(InvalidBoundsError, "Model 'm': upper bound 'x' is not a number."):
        ms.Model("m").set_bounds([], ub="x")  # type: ignore[arg-type]
    with raises(NonFiniteCoefficientError, "Model 'm': lower bound is NaN."):
        ms.Model("m").set_bounds([], lb=math.nan)


def test_set_vtype_and_bounds_on_empty_list_accept_valid_arguments() -> None:
    m = ms.Model("m")
    m.set_vtype([], "binary")
    m.set_bounds([], lb=0, ub=1)


# -- model name (D3 of #260, issue #277) ----------------------------------------------

_MODEL_NAME_HINT = 'Pass a str, for example ms.Model("knapsack").'


@pytest.mark.parametrize("name", [123, None, b"x", 1.5])
def test_a_model_name_that_is_no_str_is_refused_at_once(name: object) -> None:
    # compile() used to raise IRValidationError much later
    expected = f"Model name {name!r}: names must be strings. {_MODEL_NAME_HINT}"
    with pytest.raises(InvalidNameError) as info:
        ms.Model(name)  # type: ignore[arg-type]
    assert str(info.value) == expected
    m = ms.Model("m")
    with pytest.raises(InvalidNameError) as info:
        m.name = name  # type: ignore[assignment]
    assert str(info.value) == expected
    assert m.name == "m"


@pytest.mark.parametrize("name", ["", "stable set", "größe", "1st"])
def test_any_string_is_a_model_name(name: str) -> None:
    m = ms.Model(name)
    m.optimize(m.add_var("x"))
    assert m.compile().name == name


def test_a_str_subclass_model_name_is_stored_as_str() -> None:
    class Loud(str):
        def __str__(self) -> str:
            return "LOUD"

    m = ms.Model(Loud("quiet"))
    assert type(m.name) is str
    assert m.name == "quiet"
