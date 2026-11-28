"""Scalar variables (``Var``) and vector variables (``VarVector``).

Also holds the checks shared by all variable kinds: names, labels and bounds.
Arithmetic and comparisons are implemented through ``LinExpr``.
"""

from __future__ import annotations

import math
import numbers
import os
import re
import warnings
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NoReturn, overload

import numpy as np
import numpy.typing as npt

from misdp.core import display
from misdp.core.expressions import (
    LinExpr,
    _float_array,
    _raise_nonlinear,
    _raise_not_equal,
)
from misdp.core.operators import (
    Operand,
    _has_vars,
    check_forward,
    raise_operator_error,
)
from misdp.errors import (
    DimensionError,
    DuplicateNameError,
    IndexOutOfRangeError,
    InvalidBoundsError,
    InvalidNameError,
    InvalidVTypeError,
    ModelMismatchError,
    NonFiniteCoefficientError,
    UnsupportedConstruct,
)
from misdp.ir import Label

if TYPE_CHECKING:
    from misdp.core.constraints import LinearConstraint
    from misdp.core.expressions import LinOperand
    from misdp.core.matrices import MatExpr
    from misdp.core.model import Model

__all__ = ["Index", "LabelLike", "VType", "Var", "VarVector"]

type VType = Literal["continuous", "integer", "binary"]
"""Variable type. ``"binary"`` means integer with bounds intersected with [0, 1]."""

type LabelLike = int | np.integer[Any] | str
"""A label as the API accepts it; numpy integers are converted to ``int`` (5.2)."""

type Index = int | np.integer[Any] | Iterable[LabelLike]
"""Index set of a vector or matrix variable; ``n`` means labels ``0..n-1``."""

_VTYPES: tuple[VType, ...] = ("continuous", "integer", "binary")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NAME_HINT = (  # ASCII: "größe" is refused, so "letter" alone would mislead (#95)
    "Names must start with an ASCII letter (A-Z, a-z) or underscore and contain only "
    "ASCII letters, digits and underscores."
)
# String labels become part of entry names such as X[a,b] (invariant I6).
_LABEL_FORBIDDEN = re.compile(r"[\s,\[\]]")
# Bounds this close to an integer count as integral (absorbs float noise
# such as 2.9999999999999996, which floor() would turn into 2). Absolute, like
# SCIP's numerics/epsilon: a relative tolerance reaches 0.5 for |bound| >= 5e8
# and would then snap fractional bounds outward.
_INTEGRAL_TOL = 1e-9
# Hints list at most this many labels.
_MAX_LABELS_SHOWN = 10
# warnings point at the first frame outside the misdp package
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _warn(message: str, category: type[Warning]) -> None:
    """Issue a warning attributed to the user's code, not to misdp internals."""
    warnings.warn(message, category, skip_file_prefixes=(_PACKAGE_DIR,))


def _fmt(value: float) -> str:
    """Format a bound for messages: ``1`` instead of ``1.0``, ``inf`` stays."""
    if value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return repr(value)


def _check_name(kind: str, name: object, taken: dict[str, str]) -> str:
    """Return ``name`` as a plain ``str`` if it is a valid, unused identifier.

    Raise otherwise.

    ``taken`` maps used names to a description such as ``"matrix variable"``.
    """
    if not isinstance(name, str):
        raise InvalidNameError(
            f"{kind} name {name!r}: names must be strings.", hint=_NAME_HINT
        )
    # the text itself: a str subclass may override __str__ or __repr__ (issue #164)
    name = str.__str__(name)
    if not _NAME_RE.fullmatch(name):
        raise InvalidNameError(
            f"{kind} '{name}': invalid name.", element=name, hint=_NAME_HINT
        )
    if name in taken:
        raise DuplicateNameError(
            f"{kind} '{name}': the name is already used by a {taken[name]}.",
            element=name,
            hint="Choose a different name.",
        )
    return name


def _normalize_label(kind: str, name: str, label: object) -> Label:
    """Return ``label`` as a plain ``int`` or ``str``; raise if it is not one."""
    if isinstance(label, bool | np.bool_):
        raise InvalidNameError(
            f"{kind} '{name}': label {label!r} is a bool; labels must be int or str.",
            element=name,
            hint="Use 0 and 1 instead of False and True.",
        )
    if isinstance(label, int | np.integer):
        return int(label)
    if isinstance(label, str):
        # the text itself: a str subclass may override __str__, __repr__ or
        # __bool__ and so pass the check with a forbidden label (issue #164)
        text = str.__str__(label)
        if not text or _LABEL_FORBIDDEN.search(text):
            raise InvalidNameError(
                f"{kind} '{name}': label {text!r} is not allowed; string labels "
                "must be non-empty and contain no spaces, commas or brackets.",
                element=name,
            )
        return text
    hint = "Labels must be int or str."
    if isinstance(label, tuple):
        hint = (
            "Tuple labels are not supported; number the items instead, e.g. "
            "pos = {v: k for k, v in enumerate(G)}, add_matrix_var(len(pos)) "
            "and X[pos[u], pos[v]]."
        )
    raise InvalidNameError(
        f"{kind} '{name}': label {label!r} has type {type(label).__name__}.",
        element=name,
        hint=hint,
    )


def _normalize_index(kind: str, name: str, index: object) -> tuple[Label, ...]:
    """Turn an ``Index`` (size or iterable of labels) into a tuple of unique labels."""
    if isinstance(index, bool | np.bool_) or not isinstance(
        index, int | np.integer | Iterable
    ):
        raise UnsupportedConstruct(
            f"{kind} '{name}': index {index!r} has type {type(index).__name__}.",
            element=name,
            hint="Pass a size n (labels 0..n-1) or a list of int or str labels.",
        )
    if isinstance(index, set | frozenset):
        raise UnsupportedConstruct(
            f"{kind} '{name}': index is a set, whose order is not deterministic.",
            element=name,
            hint="Pass a list instead, e.g. sorted(labels).",
        )
    if isinstance(index, str):
        raise UnsupportedConstruct(
            f"{kind} '{name}': index {index!r} is a string.",
            element=name,
            hint=f"Pass a list of labels instead, e.g. [{index!r}].",
        )
    if isinstance(index, int | np.integer):
        if index <= 0:
            raise DimensionError(
                f"{kind} '{name}': size must be at least 1, got {int(index)}.",
                element=name,
            )
        return tuple(range(int(index)))
    labels = tuple(_normalize_label(kind, name, label) for label in index)
    if not labels:
        raise DimensionError(
            f"{kind} '{name}': the list of labels is empty; size must be at least 1.",
            element=name,
        )
    seen: dict[str, Label] = {}
    for label in labels:
        # 1 and "1" would both give the entry name "y[1]"
        key = str(label)
        if key in seen:
            what = (
                f"label {label!r} occurs more than once"
                if seen[key] == label
                else f"labels {seen[key]!r} and {label!r} give the same entry name"
            )
            raise DuplicateNameError(f"{kind} '{name}': {what}.", element=name)
        seen[key] = label
    return labels


def _format_labels(labels: tuple[Label, ...]) -> str:
    """Return ``"Valid labels: 0, 1, 2."``, shortened for long label lists."""
    shown = ", ".join(repr(label) for label in labels[:_MAX_LABELS_SHOWN])
    if len(labels) > _MAX_LABELS_SHOWN:
        shown += f", ... ({len(labels)} labels)"
    return f"Valid labels: {shown}."


def _plain_key(key: object) -> object:
    """Convert numpy integers inside an index key for readable messages."""
    if isinstance(key, tuple):
        return tuple(_plain_key(k) for k in key)
    if isinstance(key, np.integer):
        return int(key)
    return key


def _lookup(
    kind: str, name: str, positions: dict[Label, int], label: object, key: object
) -> int:
    """Return the position of ``label``; raise if it is unknown or of a wrong type.

    ``key`` is what the user wrote (a label or a pair) and appears in the message.
    """
    # bool hashes like 0/1 and float like int; both are invalid labels (pitfall 14)
    if isinstance(label, bool | np.bool_) or not isinstance(
        label, int | np.integer | str
    ):
        where = (
            f"index {label!r}"
            if key is label
            else f"label {label!r} of index {_plain_key(key)!r}"
        )
        hint = "Labels are int or str."
        if isinstance(label, bool | np.bool_):
            hint += " Use 0 and 1 instead of False and True."
        raise UnsupportedConstruct(
            f"{kind} '{name}': {where} has type {type(label).__name__}.",
            element=name,
            hint=hint,
        )
    position = positions.get(label if isinstance(label, str) else int(label))
    if position is not None:
        return position
    labels = tuple(positions)
    raise IndexOutOfRangeError(
        f"{kind} '{name}': index {_plain_key(key)!r} is out of range for size "
        f"{len(labels)}.",
        element=name,
        hint=_format_labels(labels),
    )


def _check_vtype(kind: str, name: str, vtype: object) -> VType:
    """Return ``vtype`` if it is one of the three variable types; raise otherwise."""
    for valid in _VTYPES:
        if isinstance(vtype, str) and vtype == valid:
            return valid
    raise InvalidVTypeError(
        f"{kind} '{name}': invalid variable type {vtype!r}.",
        element=name,
        hint="Use 'continuous', 'integer' or 'binary'.",
    )


def _check_bound(kind: str, name: str, which: str, value: object) -> float:
    """Return ``value`` as a float; raise if it is not a real number or NaN."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidBoundsError(
            f"{kind} '{name}': {which} bound {value!r} is not a number.",
            element=name,
        )
    try:
        result = float(value)
    except OverflowError:  # an int or Fraction beyond the float range (#87)
        raise InvalidBoundsError(
            f"{kind} '{name}': {which} bound is too large for a float.", element=name
        ) from None
    if math.isnan(result):
        raise NonFiniteCoefficientError(
            f"{kind} '{name}': {which} bound is NaN.", element=name
        )
    return result


def _effective_bounds(
    kind: str, name: str, vtype: VType, lb: float, ub: float
) -> tuple[float, float, bool]:
    """Apply the bound rules and return ``(lb, ub, rounded)``.

    Binary bounds are intersected with [0, 1]; integer and binary bounds are
    rounded inward. ``rounded`` tells the caller to warn.
    """
    if lb == math.inf or ub == -math.inf:
        raise InvalidBoundsError(
            f"{kind} '{name}': bounds [{_fmt(lb)}, {_fmt(ub)}] leave no feasible "
            "value.",
            element=name,
            hint="Use -inf as lower and inf as upper bound for an unbounded variable.",
        )
    if lb > ub:
        raise InvalidBoundsError(
            f"{kind} '{name}': lower bound {_fmt(lb)} is greater than upper bound "
            f"{_fmt(ub)}.",
            element=name,
        )
    if vtype == "binary":
        # finite bounds outside [0, 1] conflict (US-05: "ub = 5 -> error");
        # infinite bounds are intersected with [0, 1]
        for which, value in (("lower", lb), ("upper", ub)):
            if (
                math.isfinite(value)
                and not -_INTEGRAL_TOL <= value <= 1 + _INTEGRAL_TOL
            ):
                raise InvalidBoundsError(
                    f"{kind} '{name}': {which} bound {_fmt(value)} lies outside "
                    "[0, 1] of a binary variable.",
                    element=name,
                    hint="Omit the bounds or use bounds inside [0, 1].",
                )
        lb, ub = max(lb, 0.0), min(ub, 1.0)
    if vtype == "continuous":
        return lb, ub, False
    new_lb, new_ub = _round_inward(lb, math.ceil), _round_inward(ub, math.floor)
    if new_lb > new_ub:
        raise InvalidBoundsError(
            f"{kind} '{name}': bounds [{_fmt(lb)}, {_fmt(ub)}] contain no integer.",
            element=name,
        )
    rounded = not (_close(lb, new_lb) and _close(ub, new_ub))
    return new_lb, new_ub, rounded


def _round_inward(value: float, direction: Callable[[float], int]) -> float:
    """Round a finite bound with ``ceil``/``floor``; snap values within tolerance."""
    if math.isinf(value):
        return value
    nearest = float(round(value))
    if _close(value, nearest):
        return nearest
    return float(direction(value))


def _close(a: float, b: float) -> bool:
    """Return whether ``a`` and ``b`` agree up to the integrality tolerance."""
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= _INTEGRAL_TOL


def _rounding_message(
    kind: str, name: str, old: tuple[float, float], new: tuple[float, float]
) -> str:
    """Message of the ``BoundsRoundedWarning`` for one variable or container."""
    return (
        f"{kind} '{name}': fractional bounds [{_fmt(old[0])}, {_fmt(old[1])}] of an "
        f"integer variable were rounded inward to [{_fmt(new[0])}, {_fmt(new[1])}]."
    )


def _items(value: object) -> Iterable[object]:
    """Return the entries of a list, tuple or object array; else nothing.

    Nested lists, tuples and arrays are opened too, so ``[[x, 0], [0, 1]]`` gets
    the same messages as an object array (#253).
    """
    if isinstance(value, np.ndarray):
        entries: Iterable[object] = value.flat if value.dtype == object else ()
    elif isinstance(value, list | tuple):
        entries = value
    else:
        return ()
    nested = (list, tuple, np.ndarray)
    return [
        item
        for entry in entries
        for item in (_items(entry) if isinstance(entry, nested) else (entry,))
    ]


def _holds_expressions(value: object) -> bool:
    """Return True if a list, tuple or object array contains any misdp operand."""
    return any(isinstance(item, Operand) for item in _items(value))


def _constant_entries(
    value: object, model: Model | None, text: Callable[[], str]
) -> tuple[object, Model | None]:
    """Replace the constant ``LinExpr`` entries of an array by their constants.

    A ``LinExpr`` without variables, such as ``x - x + 1``, counts as its number in
    a list, tuple or object array (#246). Returns ``value`` unchanged if it has no
    such entry, else an object array. The second item is ``model``, or without one
    the constants' model. A constant of another model raises
    ``ModelMismatchError``, as ``x * one`` does; ``text`` names the operation.
    """
    constants = [e for e in _items(value) if isinstance(e, LinExpr) and not e._coef]
    if not constants:
        return value, model
    for constant in constants:
        other = constant._model
        if model is None:
            model = other
        elif other is not None and other is not model:
            raise ModelMismatchError(
                f"Expression '{text()}': combines variables of two different models "
                f"('{model.name}' and '{other.name}').",
                element=text(),
                hint="Build each expression from the variables of one model.",
            )
    try:
        array = np.asarray(value, dtype=object)
    except ValueError:  # ragged: the caller refuses it as before
        return value, model
    number = np.frompyfunc(
        lambda e: e._const if isinstance(e, LinExpr) and not e._coef else e, 1, 1
    )
    return number(array), model


def _holds_variables(value: object) -> bool:
    """Return True if a list, tuple or object array contains a variable.

    ``Var``, ``VarVector`` and ``SymMatrixVar`` count, and a ``LinExpr`` or
    ``MatExpr`` with variables; a constant expression does not (#221, #225).
    """
    return any(map(_has_vars, _items(value)))


def _as_expr(value: object) -> Any:
    """Turn a ``Var`` into a one-term ``LinExpr``; leave anything else unchanged.

    Typed ``Any``: at runtime the operator methods accept more than their static
    signatures say (a ``Var`` or a constant ``LinExpr``), and unsupported types
    pass through to ``LinExpr``, which hands them to ``check_forward``.
    """
    return value._expr() if isinstance(value, Var) else value


class Var(Operand):
    """A scalar decision variable of a [`Model`][misdp.Model].

    Create variables with [`Model.add_var`][misdp.Model.add_var],
    [`Model.add_vars`][misdp.Model.add_vars] or
    [`Model.add_matrix_var`][misdp.Model.add_matrix_var]; do not instantiate this
    class directly.

    Arithmetic with numbers and other variables gives a
    [`LinExpr`][misdp.LinExpr]; ``==``, ``<=`` and ``>=`` give a
    [`LinearConstraint`][misdp.LinearConstraint]; ``Var * ndarray`` gives a
    [`MatExpr`][misdp.MatExpr]. Variables hash by identity, so they can be
    dictionary keys.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> x = m.add_var("x", lb=0)
    >>> c = 2 * x + 1 <= 5
    """

    # numpy defers binary operators to our reflected methods (NEP 13, pitfall 1)
    __array_ufunc__: ClassVar[None] = None
    # a 1000x1000 matrix variable creates 500500 Var objects
    __slots__ = ("_index", "_lb", "_model", "_name", "_ub", "_vtype")

    _model: Model
    _index: int
    _name: str
    _vtype: VType
    _lb: float
    _ub: float

    def __init__(
        self, model: Model, index: int, name: str, vtype: VType, lb: float, ub: float
    ) -> None:
        # internal: called by Model with checked arguments only
        self._model = model
        self._index = index
        self._name = name
        self._vtype = vtype
        self._lb = lb
        self._ub = ub

    @property
    def name(self) -> str:
        """Name of the variable, e.g. ``"x"`` or ``"X[1,0]"``."""
        return self._name

    @property
    def index(self) -> int:
        """Position of the variable in its model (0-based, creation order)."""
        return self._index

    @property
    def vtype(self) -> VType:
        """Variable type: ``"continuous"``, ``"integer"`` or ``"binary"``."""
        return self._vtype

    @property
    def lb(self) -> float:
        """Lower bound (``-inf`` if unbounded)."""
        return self._lb

    @property
    def ub(self) -> float:
        """Upper bound (``inf`` if unbounded)."""
        return self._ub

    @property
    def model(self) -> Model:
        """The model the variable belongs to."""
        return self._model

    def __repr__(self) -> str:
        """Return e.g. ``<Var x: integer, 0 <= x <= 5>``."""
        return f"<Var {display.var_text(self)}>"

    def __hash__(self) -> int:
        """Hash by identity (``__eq__`` builds constraints)."""
        return object.__hash__(self)

    # Arithmetic: convert to a one-term LinExpr and use its methods (D3).

    def _expr(self) -> LinExpr:
        """Return ``1.0 * self`` as a ``LinExpr``."""
        return LinExpr(self._model, {self._index: 1.0})

    def __add__(self, other: LinOperand) -> LinExpr:
        """Return ``self + other``."""
        return self._expr().__add__(_as_expr(other))

    def __radd__(self, other: LinOperand) -> LinExpr:
        """Return ``other + self`` (also makes ``sum()`` work)."""
        return self._expr().__radd__(_as_expr(other))

    def __sub__(self, other: LinOperand) -> LinExpr:
        """Return ``self - other``."""
        return self._expr().__sub__(_as_expr(other))

    def __rsub__(self, other: LinOperand) -> LinExpr:
        """Return ``other - self``."""
        return self._expr().__rsub__(_as_expr(other))

    @overload
    def __mul__(self, other: float) -> LinExpr: ...
    @overload
    def __mul__(self, other: npt.NDArray[Any]) -> MatExpr: ...
    def __mul__(self, other: float | npt.NDArray[Any]) -> LinExpr | MatExpr:
        """Return ``self * other``; with a square ndarray the result is a matrix.

        A product with another variable raises ``NonlinearExpressionError``.
        """
        result: LinExpr | MatExpr = self._expr().__mul__(_as_expr(other))
        return result

    @overload
    def __rmul__(self, other: float) -> LinExpr: ...
    @overload
    def __rmul__(self, other: npt.NDArray[Any]) -> MatExpr: ...
    def __rmul__(self, other: float | npt.NDArray[Any]) -> LinExpr | MatExpr:
        """Return ``other * self``; with a square ndarray the result is a matrix."""
        result: LinExpr | MatExpr = self._expr().__rmul__(_as_expr(other))
        return result

    def __truediv__(self, other: float) -> LinExpr:
        """Return ``self / other`` for a nonzero number."""
        return self._expr().__truediv__(_as_expr(other))

    def __rtruediv__(self, other: float) -> LinExpr:
        """Raise ``NonlinearExpressionError``: ``other / x`` is not linear."""
        if isinstance(other, LinExpr):
            return other.__truediv__(_as_expr(self))
        return self._expr().__rtruediv__(other)

    def __pow__(self, exponent: float) -> LinExpr:
        """Return ``x ** 1``; any other power raises ``NonlinearExpressionError``."""
        return self._expr().__pow__(_as_expr(exponent))

    def __rpow__(self, base: float) -> LinExpr:
        """Raise ``NonlinearExpressionError``: ``base ** x`` is not linear."""
        if isinstance(base, LinExpr):
            return base.__pow__(self._expr())
        return self._expr().__rpow__(base)

    def __neg__(self) -> LinExpr:
        """Return ``-self``."""
        return LinExpr(self._model, {self._index: -1.0})

    def __pos__(self) -> LinExpr:
        """Return ``+self`` as an expression."""
        return self._expr()

    def __ne__(self, other: object) -> NoReturn:
        """Raise [`UnsupportedConstruct`][misdp.UnsupportedConstruct].

        There are no ``!=`` constraints.
        """
        _raise_not_equal(self._name)

    def __eq__(self, other: LinOperand) -> LinearConstraint:  # type: ignore[override]
        """Return the constraint ``self == other``."""
        result = self._expr()._compare(_as_expr(other), "==")
        if result is None:
            check_forward("==", self, other)
            return NotImplemented
        return result

    def __le__(self, other: LinOperand) -> LinearConstraint:
        """Return the constraint ``self <= other``."""
        result = self._expr()._compare(_as_expr(other), "<=")
        if result is None:
            check_forward("<=", self, other)
            return NotImplemented
        return result

    def __ge__(self, other: LinOperand) -> LinearConstraint:
        """Return the constraint ``self >= other``."""
        result = self._expr()._compare(_as_expr(other), ">=")
        if result is None:
            check_forward(">=", self, other)
            return NotImplemented
        return result


class VarVector(Operand):
    """A vector of scalar variables indexed by labels.

    Create it with [`Model.add_vars`][misdp.Model.add_vars]. ``v[label]`` returns
    the [`Var`][misdp.Var] for that label; ``ndarray @ v`` gives a
    [`LinExpr`][misdp.LinExpr].

    Examples
    --------
    >>> import numpy as np
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> y = m.add_vars(3, "y", vtype="integer")
    >>> e = np.array([1.0, 2.0, 3.0]) @ y
    """

    __array_ufunc__: ClassVar[None] = None

    def __init__(
        self, model: Model, name: str, first_var: int, labels: tuple[Label, ...]
    ) -> None:
        # internal: called by Model.add_vars after the entries exist
        self._model = model
        self._name = name
        self._first_var = first_var
        self._labels = labels
        self._positions: dict[Label, int] = {lab: k for k, lab in enumerate(labels)}

    @property
    def name(self) -> str:
        """Name of the vector variable."""
        return self._name

    @property
    def labels(self) -> tuple[Label, ...]:
        """Labels in creation order."""
        return self._labels

    def __getitem__(self, label: LabelLike) -> Var:
        """Return the variable with the given label."""
        position = _lookup("Vector variable", self._name, self._positions, label, label)
        return self._model._vars[self._first_var + position]

    def __repr__(self) -> str:
        """Return e.g. ``<VarVector y: vector of 3, integer>``."""
        return f"<VarVector {display.vector_text(self)}>"

    def __len__(self) -> int:
        """Return the number of entries."""
        return len(self._labels)

    def __iter__(self) -> Iterator[Var]:
        """Iterate over the entries in label order."""
        stop = self._first_var + len(self._labels)
        return iter(self._model._vars[self._first_var : stop])

    def __rmatmul__(self, other: npt.NDArray[Any]) -> LinExpr:
        """Return ``other @ self`` for a 1-D array of matching length.

        A list of numbers works too. Zero coefficients are left out.

        Raises
        ------
        NonlinearExpressionError
            ``other`` contains variables.
        DimensionError
            ``other`` is not 1-D or its length differs from ``len(self)``.
        UnsupportedConstruct
            ``other`` does not hold real numbers (complex numbers are rejected).
        NonFiniteCoefficientError
            ``other`` contains inf, nan or an int too large for a float.

        Examples
        --------
        >>> import numpy as np
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> y = m.add_vars(3, "y")
        >>> e = np.array([2.0, 0.0, -1.0]) @ y
        >>> [var.name for var in e.coefficients()]
        ['y[0]', 'y[2]']
        """
        return self._dot(other, other, self)

    def __matmul__(self, other: npt.NDArray[Any]) -> LinExpr:
        """Return ``self @ other``, the same as ``other @ self``."""
        return self._dot(other, self, other)

    def _dot(self, other: object, left: object, right: object) -> LinExpr:
        """Return ``left @ right``, where one of the two is ``self``.

        ``other`` is whichever of ``left`` and ``right`` is not ``self``.
        """
        values = self._coefficient_list(other, left, right)
        first = self._first_var
        coef = {first + k: c for k, c in enumerate(values) if c != 0.0}
        return LinExpr(self._model, coef)

    def _coefficient_list(
        self, other: object, left: object, right: object
    ) -> list[float]:
        """Return ``other`` as a list of finite floats of length ``len(self)``.

        ``other`` is whichever of ``left`` and ``right`` is not ``self``; the
        two give the order of the operands in error messages.
        """
        kind = "Vector variable"
        if _has_vars(other):  # a Var, LinExpr, VarVector, ... with variables (#225)
            raise_operator_error("@", left, right)
        if _holds_variables(other):
            name = type(other).__name__
            _raise_nonlinear(
                f"{name} @ {self._name}" if left is other else f"{self._name} @ {name}"
            )
        name = type(other).__name__
        other, _ = _constant_entries(
            other,
            self._model,
            lambda: (
                f"{name} @ {self._name}" if left is other else f"{self._name} @ {name}"
            ),
        )
        if _holds_expressions(other):
            raise UnsupportedConstruct(
                f"{kind} '{self._name}': cannot multiply with {name} "
                "using @; the array holds expressions.",
                element=self._name,
                hint="Use numbers as coefficients, or write the sum with + and *.",
            )
        try:
            array = _float_array(other)
        except (TypeError, ValueError):
            raise UnsupportedConstruct(
                f"{kind} '{self._name}': cannot multiply with {type(other).__name__} "
                "using @; the array must hold numbers.",
                element=self._name,
                hint="Products of variables are not supported; use a numeric array.",
            ) from None
        if array is None:
            raise UnsupportedConstruct(
                f"{kind} '{self._name}': the coefficient array is complex; "
                "coefficients must be real.",
                element=self._name,
            )
        if array.ndim != 1 or array.shape[0] != len(self._labels):
            raise DimensionError(
                f"{kind} '{self._name}': cannot multiply an array of shape "
                f"{array.shape} with a vector of length {len(self._labels)} using @.",
                element=self._name,
                hint="Use a 1-D array with one entry per label; for a matrix A, "
                "write [A[i] @ y for i in range(len(A))].",
            )
        if not np.isfinite(array).all():
            raise NonFiniteCoefficientError(
                f"{kind} '{self._name}': the coefficient array contains inf or nan.",
                element=self._name,
            )
        values: list[float] = array.tolist()
        return values

    def sum(self) -> LinExpr:
        """Return the sum of all entries.

        Returns
        -------
        LinExpr
            ``v[l_1] + v[l_2] + ...`` with coefficient 1 for every entry.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> y = m.add_vars(["a", "b"], "y")
        >>> len(y.sum().coefficients())
        2
        """
        first = self._first_var
        return LinExpr(self._model, dict.fromkeys(range(first, first + len(self)), 1.0))
