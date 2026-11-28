"""Symmetric matrix variables and symmetric matrix expressions.

A ``MatExpr`` is expanded eagerly: a dictionary from lower-triangle position
``(i, j)``, ``i >= j``, to the entry as a ``LinExpr``. Zero entries are not
stored. Entry arithmetic reuses ``LinExpr``, so matrix expressions get the same
guarantees: finite Python floats only, exact zeros dropped, overflow and
nonlinear products raise.

numpy arrays enter as constants (``X - A``) or as coefficient matrices
(``y * A``). They must be square, finite and symmetric up to
``1e-9 * max(1, max|A|)``; the lower triangle is used.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn

import numpy as np
import numpy.typing as npt

from misdp.core import display
from misdp.core.constraints import PsdConstraint
from misdp.core.expressions import (
    LinExpr,
    _float_array,
    _fmt_number,
    _number,
    _raise_nonlinear,
    _to_float,
)
from misdp.core.operators import (
    Operand,
    _known,
    check_forward,
    check_reflected,
    raise_operator_error,
)
from misdp.core.variables import (
    Var,
    VarVector,
    _constant_entries,
    _holds_expressions,
    _holds_variables,
    _lookup,
)
from misdp.errors import (
    DimensionError,
    ModelMismatchError,
    NonFiniteCoefficientError,
    NonSymmetricMatrixError,
    UnsupportedConstruct,
)
from misdp.ir import Label

if TYPE_CHECKING:
    from misdp.core.model import Model
    from misdp.core.variables import LabelLike

__all__ = ["MatExpr", "MatOperand", "SymMatrixVar"]

type MatOperand = MatExpr | SymMatrixVar | npt.NDArray[Any] | float
"""Anything that can be combined with a matrix expression. The only valid number
is ``0`` (the zero matrix, so that ``sum()`` works); any other number raises
``DimensionError``."""

type Where = Callable[[], tuple[str, str]]
"""Builds the kind and text of an operation for error messages, only on error."""

# Symmetry tolerance, relative to max(1, max|A|) (master plan section 6).
SYMMETRY_TOL = 1e-9
# Operation texts longer than this are not kept for later messages.
_MAX_TEXT = 60
_OPERATORS = (" + ", " - ", " * ", " / ")


class SymMatrixVar(Operand):
    """A symmetric matrix of scalar variables, one per lower-triangle entry.

    Create it with [`Model.add_matrix_var`][misdp.Model.add_matrix_var].
    ``X[a, b]`` and ``X[b, a]`` return the same [`Var`][misdp.Var]. ``X >> 0``
    gives a [`PsdConstraint`][misdp.PsdConstraint].

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> X = m.add_matrix_var(3, "X", vtype="binary")
    >>> c = X >> 0
    """

    # numpy defers binary operators to our reflected methods (NEP 13, pitfall 1)
    __array_ufunc__: ClassVar[None] = None

    def __init__(
        self, model: Model, name: str, first_var: int, labels: tuple[Label, ...]
    ) -> None:
        # internal: called by Model.add_matrix_var after the entries exist
        self._model = model
        self._name = name
        self._first_var = first_var
        self._labels = labels
        self._positions: dict[Label, int] = {lab: k for k, lab in enumerate(labels)}

    @property
    def name(self) -> str:
        """Name of the matrix variable."""
        return self._name

    @property
    def size(self) -> int:
        """Number of rows (and columns)."""
        return len(self._labels)

    @property
    def labels(self) -> tuple[Label, ...]:
        """Row (and column) labels in order."""
        return self._labels

    def _entry(self, i: int, j: int) -> Var:
        """Return the entry at positions ``(i, j)``; symmetric."""
        if i < j:
            i, j = j, i
        return self._model._vars[self._first_var + i * (i + 1) // 2 + j]

    def __getitem__(self, key: tuple[LabelLike, LabelLike]) -> Var:
        """Return the entry variable for the labels ``(a, b)``; symmetric.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> X = m.add_matrix_var(["a", "b"], "X")
        >>> X["a", "b"] is X["b", "a"]
        True
        >>> X["b", "a"].name
        'X[b,a]'
        """
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or any(isinstance(k, slice) for k in key)
        ):
            raise UnsupportedConstruct(
                f"Matrix variable '{self._name}': index {key!r} is not a pair of "
                "labels.",
                element=self._name,
                hint="Access entries as X[i, j]; slices and single indices are not "
                "supported.",
            )
        kind = "Matrix variable"
        i = _lookup(kind, self._name, self._positions, key[0], key)
        j = _lookup(kind, self._name, self._positions, key[1], key)
        return self._entry(i, j)

    def diagonal(self) -> list[Var]:
        """Return the diagonal entries in label order.

        Returns
        -------
        list of Var
            ``[X[l, l] for l in labels]``.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> X = m.add_matrix_var(["a", "b"], "X")
        >>> [v.name for v in X.diagonal()]
        ['X[a,a]', 'X[b,b]']
        """
        return [self._entry(i, i) for i in range(len(self._labels))]

    def entries(self) -> Iterator[tuple[Label, Label, Var]]:
        """Yield ``(label_i, label_j, var)`` for every lower-triangle entry (i >= j).

        The order is the creation order of the entries (row-major lower triangle).

        Yields
        ------
        tuple of (label, label, Var)
            Row label, column label and the entry variable.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> X = m.add_matrix_var(2, "X")
        >>> [(i, j, v.name) for i, j, v in X.entries()]
        [(0, 0, 'X[0,0]'), (1, 0, 'X[1,0]'), (1, 1, 'X[1,1]')]
        """
        labels = self._labels
        for i in range(len(labels)):
            for j in range(i + 1):
                yield labels[i], labels[j], self._entry(i, j)

    def __repr__(self) -> str:
        """Return e.g. ``<SymMatrixVar X: symmetric 3×3 matrix, binary>``."""
        return f"<SymMatrixVar {display.matrix_var_text(self)}>"

    def __hash__(self) -> int:
        """Hash by identity (``__eq__`` is overloaded)."""
        return object.__hash__(self)

    def _expr(self) -> MatExpr:
        """Return the matrix as a ``MatExpr`` with one variable per entry."""
        model = self._model
        first = self._first_var
        n = len(self._labels)
        entries = {
            (i, j): LinExpr(model, {first + i * (i + 1) // 2 + j: 1.0})
            for i in range(n)
            for j in range(i + 1)
        }
        return MatExpr(model, n, entries, self._labels, self._name)

    # Arithmetic and constraints: convert to a MatExpr and use its methods.

    def __add__(self, other: MatOperand) -> MatExpr:
        """Return ``self + other``."""
        return self._expr().__add__(other)

    def __radd__(self, other: MatOperand) -> MatExpr:
        """Return ``other + self`` (also makes ``sum()`` work)."""
        return self._expr().__radd__(other)

    def __sub__(self, other: MatOperand) -> MatExpr:
        """Return ``self - other``."""
        return self._expr().__sub__(other)

    def __rsub__(self, other: MatOperand) -> MatExpr:
        """Return ``other - self``."""
        return self._expr().__rsub__(other)

    def __mul__(self, other: float) -> MatExpr:
        """Return ``self * other`` for a number."""
        return self._expr().__mul__(other)

    def __rmul__(self, other: float) -> MatExpr:
        """Return ``other * self`` for a number."""
        return self._expr().__rmul__(other)

    def __pow__(self, exponent: float) -> MatExpr:
        """Return ``self ** 1``, the same matrix; any other power raises."""
        return self._expr().__pow__(exponent)

    def __truediv__(self, other: float) -> MatExpr:
        """Return ``self / other`` for a nonzero number."""
        return self._expr().__truediv__(other)

    def __neg__(self) -> MatExpr:
        """Return ``-self``."""
        return self._expr().__neg__()

    def __pos__(self) -> MatExpr:
        """Return ``+self`` as a matrix expression."""
        return self._expr()

    def __rshift__(self, other: MatOperand) -> PsdConstraint:
        """Return the constraint ``self - other`` is PSD (``X >> 0``, ``X >> A``)."""
        return self._expr().__rshift__(other)

    def __lshift__(self, other: MatOperand) -> PsdConstraint:
        """Return the constraint ``other - self`` is PSD (``X << A``)."""
        return self._expr().__lshift__(other)

    def __rrshift__(self, other: MatOperand) -> PsdConstraint:
        """Return the constraint ``other - self`` is PSD (``A >> X``)."""
        return self._expr().__rrshift__(other)

    def __rlshift__(self, other: MatOperand) -> PsdConstraint:
        """Return the constraint ``self - other`` is PSD (``A << X``)."""
        return self._expr().__rlshift__(other)

    def __eq__(self, other: object) -> NoReturn:
        """Raise [`DimensionError`][misdp.DimensionError]; use ``>>`` or entries."""
        _raise_compare(self._name, "==", other)

    def __ne__(self, other: object) -> NoReturn:
        """Raise [`DimensionError`][misdp.DimensionError]; use entries."""
        _raise_compare(self._name, "!=", other)

    def __le__(self, other: object) -> NoReturn:
        """Raise [`DimensionError`][misdp.DimensionError]; use ``<<`` or entries."""
        _raise_compare(self._name, "<=", other)

    def __ge__(self, other: object) -> NoReturn:
        """Raise [`DimensionError`][misdp.DimensionError]; use ``>>`` or entries."""
        _raise_compare(self._name, ">=", other)


class MatExpr(Operand):
    """A symmetric affine matrix expression ``sum_j x_j A_j + A_0``.

    Built from [`SymMatrixVar`][misdp.SymMatrixVar], ``ndarray * Var`` or
    [`misdp.matrix`][misdp.matrix], combined with ``+ -``, numbers (``*``, ``/``)
    and symmetric ndarrays. ``M >> 0`` and ``M << A`` give a
    [`PsdConstraint`][misdp.PsdConstraint]; ``M[i, j]`` gives an entry as a
    [`LinExpr`][misdp.LinExpr].

    Only the lower triangle (``i >= j``) is stored. Arrays must be square,
    symmetric up to ``1e-9 * max(1, max|A|)`` and finite; within the tolerance
    the lower triangle is used.

    Examples
    --------
    >>> import numpy as np
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> y1 = m.add_var("y1")
    >>> y2 = m.add_var("y2")
    >>> c = ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0
    >>> M = y1 * np.eye(2) - np.array([[0.0, 1.0], [1.0, 0.0]])
    >>> M[0, 1].constant
    -1.0
    """

    # numpy defers binary operators to our reflected methods (NEP 13, pitfall 1)
    __array_ufunc__: ClassVar[None] = None
    __slots__ = ("_entries", "_labels", "_model", "_positions", "_size", "_text")

    _model: Model | None
    _size: int
    _entries: dict[tuple[int, int], LinExpr]
    _labels: tuple[Label, ...]
    _positions: dict[Label, int] | None
    _text: str | None

    def __init__(
        self,
        model: Model | None,
        size: int,
        entries: dict[tuple[int, int], LinExpr],
        labels: tuple[Label, ...] | None = None,
        text: str | None = None,
    ) -> None:
        # internal: ``entries`` maps (i, j) with i >= j to nonzero expressions
        self._model = model
        self._size = size
        self._entries = entries
        self._labels = tuple(range(size)) if labels is None else labels
        self._positions = None
        self._text = text

    @property
    def size(self) -> int:
        """Number of rows (and columns)."""
        return self._size

    def __repr__(self) -> str:
        """Return e.g. ``<MatExpr [[y1, 1.5], [1.5, y2]]>``."""
        return f"<MatExpr {display.matrix_text(self)}>"

    def _describe(self) -> str:
        """Short text for error messages, e.g. ``X - 2x2 array``."""
        if self._text is not None:
            return self._text
        return f"{self._size}x{self._size} matrix expression"

    def _operand(self) -> str:
        """``_describe()`` in parentheses if it is a sum, product or quotient."""
        text = self._describe()
        if self._text is not None and any(op in text for op in _OPERATORS):
            return f"({text})"
        return text

    def __getitem__(self, key: tuple[Label, Label]) -> LinExpr:
        """Return entry ``(a, b)`` as a scalar expression; symmetric.

        Entries are addressed by the labels of the matrix variable the expression
        came from, otherwise by positions ``0 .. size-1``.
        """
        name = self._describe()
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or any(isinstance(k, slice) for k in key)
        ):
            raise UnsupportedConstruct(
                f"Matrix expression '{name}': index {key!r} is not a pair of labels.",
                element=name,
                hint="Access entries as M[i, j]; slices and single indices are not "
                "supported.",
            )
        if self._positions is None:
            self._positions = {lab: k for k, lab in enumerate(self._labels)}
        kind = "Matrix expression"
        i = _lookup(kind, name, self._positions, key[0], key)
        j = _lookup(kind, name, self._positions, key[1], key)
        if i < j:
            i, j = j, i
        entry = self._entries.get((i, j))
        if entry is None:
            return LinExpr(self._model)
        if entry._model is None:  # a constant entry gets the matrix's model (#248)
            return LinExpr(self._model, dict(entry._coef), entry._const)
        return entry

    # -- helpers ---------------------------------------------------------------

    def _coerce(self, other: object, where: Where) -> MatExpr | None:
        """Return ``other`` as a ``MatExpr`` of the same size, or None if unsupported.

        ``where`` gives the kind and text of the operation for error messages,
        e.g. ``("PSD constraint", "X >> A")``.
        """
        if isinstance(other, SymMatrixVar):
            result = other._expr()
        elif isinstance(other, MatExpr):
            result = other
        elif isinstance(other, np.ndarray):
            array, model = _constant_entries(other, self._model, lambda: where()[1])
            result = _from_array(array, where, model)
        elif isinstance(other, Var | LinExpr):
            kind, text = where()
            raise DimensionError(
                f"{kind} '{text}': cannot combine a {self._size}x{self._size} "
                "matrix with a scalar expression.",
                element=text,
                hint="Multiply the scalar with a matrix, e.g. x * np.eye(n), or use "
                "ms.matrix([[x]]) for a 1x1 matrix.",
            )
        else:
            value = _number(other)
            if value is None:
                return None
            if value != 0.0:
                kind, text = where()
                raise DimensionError(
                    f"{kind} '{text}': cannot combine a {self._size}x{self._size} "
                    f"matrix with the number {_fmt_number(value)}; only 0 stands for "
                    "the zero matrix.",
                    element=text,
                    hint=f"Write {_fmt_number(value)} * np.eye({self._size}) for a "
                    f"multiple of the identity or {_fmt_number(value)} * "
                    f"np.ones(({self._size}, {self._size})) for a constant matrix.",
                )
            return MatExpr(self._model, self._size, {}, self._labels, "0")
        if result._size != self._size:
            kind, text = where()
            raise DimensionError(
                f"{kind} '{text}': sizes differ ({self._size}x{self._size} and "
                f"{result._size}x{result._size}).",
                element=text,
            )
        return result

    def _plus(self, other: MatExpr, sign: float, op: str) -> MatExpr:
        """Return ``self + sign * other`` for a matrix of the same size."""
        model = self._common_model(
            other._model, lambda: f"{self._operand()} {op} {other._operand()}"
        )
        entries = self._entries.copy()
        for key, entry in other._entries.items():
            mine = entries.get(key)
            if mine is not None:
                new = mine._plus(entry, sign, op)
            else:
                new = entry if sign == 1.0 else -entry
            if new._coef or new._const != 0.0:
                entries[key] = new
            else:
                entries.pop(key, None)
        return MatExpr(
            model,
            self._size,
            entries,
            _common_labels(self, other),
            _short(f"{self._operand()} {op} {other._operand()}"),
        )

    def _common_model(
        self, other: Model | None, text: Callable[[], str]
    ) -> Model | None:
        """Return the model of ``self`` combined with ``other``; raise for two."""
        if other is None or other is self._model:
            return self._model
        if self._model is not None:
            raise ModelMismatchError(
                f"Expression '{text()}': combines variables of two different "
                f"models ('{self._model.name}' and '{other.name}').",
                element=text(),
                hint="Build each expression from the variables of one model.",
            )
        return other

    def _scaled(self, factor: float, *, divide: bool = False) -> MatExpr:
        """Return ``self * factor`` (or ``/ factor``); zero entries dropped."""
        if divide and factor == 0.0:
            text = f"{self._operand()} / 0"
            raise NonFiniteCoefficientError(
                f"Expression '{text}': division by zero.", element=text
            )
        entries = {}
        for key, entry in self._entries.items():
            new = entry._scaled(factor, divide=divide)
            if new._coef or new._const != 0.0:
                entries[key] = new
        op = "/" if divide else "*"
        short = _short(f"{self._operand()} {op} {_fmt_number(factor)}")
        return MatExpr(self._model, self._size, entries, self._labels, short)

    def _times(self, other: object, text: Callable[[], str]) -> MatExpr | None:
        """Return ``self * other`` for a number or scalar expression.

        ``text`` gives the operation text for error messages.
        """
        if isinstance(other, Var):
            other = other._expr()
        if isinstance(other, LinExpr):
            # a constant matrix keeps its model, as its entries do (#248)
            model = self._common_model(other._model, text)
            if not other._coef:
                result = self._scaled(other._const)
                result._model = model
                return result
            if self._has_vars():
                _raise_nonlinear(text())
            # a constant matrix times a scalar expression is linear
            entries = {}
            for key, entry in self._entries.items():
                new = other._scaled(entry._const)
                if new._coef or new._const != 0.0:  # underflow can give zero
                    entries[key] = new
            short = _short(text())
            return MatExpr(model, self._size, entries, self._labels, short)
        if isinstance(other, MatExpr | SymMatrixVar | np.ndarray):
            right = isinstance(other, SymMatrixVar) or (
                isinstance(other, MatExpr) and other._has_vars()
            )
            if self._has_vars() and right:
                _raise_nonlinear(text())
            raise UnsupportedConstruct(
                f"Expression '{text()}': products of two matrices are not supported.",
                element=text(),
                hint="Multiply matrices only by numbers or scalar expressions; for "
                "sum_ij C_ij M_ij use ms.inner(C, M).",
            )
        value = _number(other)
        return None if value is None else self._scaled(value)

    def _has_vars(self) -> bool:
        """Return whether any entry contains a variable."""
        return any(entry._coef for entry in self._entries.values())

    # -- arithmetic --------------------------------------------------------------

    def __add__(self, other: MatOperand) -> MatExpr:
        """Return ``self + other``."""
        right = self._coerce(other, lambda: _op(self._operand(), "+", _text(other)))
        if right is None:
            check_forward("+", self, other)
            return NotImplemented
        return self._plus(right, 1.0, "+")

    def __radd__(self, other: MatOperand) -> MatExpr:
        """Return ``other + self`` (also makes ``sum()`` work)."""
        left = self._coerce(other, lambda: _op(_text(other), "+", self._operand()))
        if left is None:
            check_reflected("+", other, self)
            return NotImplemented
        return left._plus(self, 1.0, "+")

    def __sub__(self, other: MatOperand) -> MatExpr:
        """Return ``self - other``."""
        right = self._coerce(other, lambda: _op(self._operand(), "-", _text(other)))
        if right is None:
            check_forward("-", self, other)
            return NotImplemented
        return self._plus(right, -1.0, "-")

    def __rsub__(self, other: MatOperand) -> MatExpr:
        """Return ``other - self``."""
        left = self._coerce(other, lambda: _op(_text(other), "-", self._operand()))
        if left is None:
            check_reflected("-", other, self)
            return NotImplemented
        return left._plus(self, -1.0, "-")

    def __mul__(self, other: float) -> MatExpr:
        """Return ``self * other`` for a number or a scalar expression."""
        result = self._times(other, lambda: f"{self._operand()} * {_text(other)}")
        if result is None:
            check_forward("*", self, other)
            return NotImplemented
        return result

    def __rmul__(self, other: float) -> MatExpr:
        """Return ``other * self`` for a number or a scalar expression."""
        result = self._times(other, lambda: f"{_text(other)} * {self._operand()}")
        if result is None:
            check_reflected("*", other, self)
            return NotImplemented
        return result

    def __pow__(self, exponent: float) -> MatExpr:
        """Return ``self ** 1``, the same matrix; any other power raises.

        ``** 1`` is linear, so it does not say "nonlinear" (issue #251). A
        power of a matrix with variables raises ``NonlinearExpressionError``;
        a power of a constant matrix raises ``UnsupportedConstruct``.
        """
        if _number(exponent) == 1.0:
            return +self  # a copy that keeps the name, unlike self * 1.0
        if not _known(exponent):  # Python's TypeError for str, None, bool, ...
            return NotImplemented
        raise_operator_error("**", self, exponent)

    def __truediv__(self, other: float) -> MatExpr:
        """Return ``self / other`` for a nonzero number."""
        if isinstance(other, Var | LinExpr):
            expr = other._expr() if isinstance(other, Var) else other
            text = f"{self._operand()} / {_text(other)}"
            model = self._common_model(expr._model, lambda: text)
            if expr._coef:
                _raise_nonlinear(text)
            result = self._scaled(expr._const, divide=True)
            result._model = model
            return result
        if isinstance(other, MatExpr | SymMatrixVar):
            # X / X reaches here from SymMatrixVar.__truediv__, and Python does not
            # ask the right operand for two operands of one type
            raise_operator_error("/", self, other)
        value = _number(other)
        if value is None:
            check_forward("/", self, other)
            return NotImplemented
        return self._scaled(value, divide=True)

    def __neg__(self) -> MatExpr:
        """Return ``-self``."""
        entries = {key: -entry for key, entry in self._entries.items()}
        text = None if self._text is None else f"-{self._operand()}"
        return MatExpr(self._model, self._size, entries, self._labels, text)

    def __pos__(self) -> MatExpr:
        """Return ``+self`` (a copy)."""
        return MatExpr(
            self._model, self._size, self._entries.copy(), self._labels, self._text
        )

    # -- PSD constraints ------------------------------------------------------------

    def _psd(
        self, other: object, text: str, *, self_minus_other: bool
    ) -> PsdConstraint:
        """Return the constraint ``self - other`` (or ``other - self``) is PSD.

        ``text`` is the constraint as written, e.g. ``X >> A``; errors name it.
        """
        rhs = self._coerce(other, lambda: ("PSD constraint", text))
        if rhs is None:
            raise UnsupportedConstruct(
                f"PSD constraint '{text}': the other side has type "
                f"{type(other).__name__}.",
                element=text,
                hint="Compare with 0, a numpy array, a matrix variable or a matrix "
                "expression.",
            )
        if self_minus_other:
            expr = self._plus(rhs, -1.0, "-")
        else:
            expr = rhs._plus(self, -1.0, "-")
        return PsdConstraint(expr)

    def __rshift__(self, other: MatOperand) -> PsdConstraint:
        """Return the constraint ``self - other`` is PSD (``M >> 0``, ``M >> A``)."""
        text = f"{self._describe()} >> {_text(other)}"
        return self._psd(other, text, self_minus_other=True)

    def __lshift__(self, other: MatOperand) -> PsdConstraint:
        """Return the constraint ``other - self`` is PSD (``M << A``)."""
        text = f"{self._describe()} << {_text(other)}"
        return self._psd(other, text, self_minus_other=False)

    def __rrshift__(self, other: MatOperand) -> PsdConstraint:
        """Return the constraint ``other - self`` is PSD (``A >> M``)."""
        text = f"{_text(other)} >> {self._describe()}"
        return self._psd(other, text, self_minus_other=False)

    def __rlshift__(self, other: MatOperand) -> PsdConstraint:
        """Return the constraint ``self - other`` is PSD (``A << M``)."""
        text = f"{_text(other)} << {self._describe()}"
        return self._psd(other, text, self_minus_other=True)

    # -- comparisons ---------------------------------------------------------------

    def __eq__(self, other: object) -> NoReturn:
        """Raise [`DimensionError`][misdp.DimensionError]; use ``>>`` or entries."""
        _raise_compare(self._operand(), "==", other)

    def __ne__(self, other: object) -> NoReturn:
        """Raise [`DimensionError`][misdp.DimensionError]; use entries."""
        _raise_compare(self._operand(), "!=", other)

    def __le__(self, other: object) -> NoReturn:
        """Raise [`DimensionError`][misdp.DimensionError]; use ``<<`` or entries."""
        _raise_compare(self._operand(), "<=", other)

    def __ge__(self, other: object) -> NoReturn:
        """Raise [`DimensionError`][misdp.DimensionError]; use ``>>`` or entries."""
        _raise_compare(self._operand(), ">=", other)


# -- module helpers --------------------------------------------------------------


def _text(value: object) -> str:
    """Describe an operand for error messages."""
    if isinstance(value, MatExpr):
        return value._operand()
    if isinstance(value, SymMatrixVar | Var | VarVector):
        return value.name
    if isinstance(value, LinExpr):
        return value._operand()
    if isinstance(value, np.ndarray):
        if value.ndim == 2:
            return f"{value.shape[0]}x{value.shape[1]} array"
        return f"array of shape {value.shape}"
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = _to_float(value)
        return _fmt_number(number) if math.isfinite(number) else repr(number)
    return type(value).__name__


def _short(text: str) -> str | None:
    """Return ``text`` for later messages, or None if it is too long."""
    return text if len(text) <= _MAX_TEXT else None


def _op(left: str, op: str, right: str) -> tuple[str, str]:
    """Kind and text of a binary operation for ``MatExpr._coerce``."""
    return "Expression", f"{left} {op} {right}"


def _common_labels(a: MatExpr, b: MatExpr) -> tuple[Label, ...] | None:
    """Labels of a combination: shared labels, otherwise positions."""
    if a._labels == b._labels:
        return a._labels
    if a._labels == tuple(range(a._size)):
        return b._labels
    if b._labels == tuple(range(b._size)):
        return a._labels
    return None


def _raise_compare(left: str, op: str, other: object) -> NoReturn:
    """Raise for ``M == A`` and the like."""
    text = f"{left} {op} {_text(other)}"
    raise DimensionError(
        f"Expression '{text}': matrices cannot be compared with {op}.",
        element=text,
        hint="Use M >> A or M << A for a PSD constraint, or compare entries, "
        "e.g. M[i, j] == 0.",
    )


def _check_array(
    value: object, where: Where, *, product: bool = False
) -> npt.NDArray[np.float64]:
    """Return ``value`` as a finite, square, symmetric float array; raise otherwise.

    ``product`` tells that the array is multiplied with a scalar expression; an
    array holding variables then is a nonlinear product.
    """
    if _holds_expressions(value):
        kind, text = where()
        if product and _holds_variables(value):
            _raise_nonlinear(text)
        raise UnsupportedConstruct(
            f"{kind} '{text}': the array holds variables or expressions.",
            element=text,
            hint="Build matrices of expressions with ms.matrix([[...], [...]]).",
        )
    try:
        array = _float_array(value)
    except (TypeError, ValueError):
        kind, text = where()
        raise UnsupportedConstruct(
            f"{kind} '{text}': the array must hold numbers.", element=text
        ) from None
    if array is None:
        kind, text = where()
        raise UnsupportedConstruct(
            f"{kind} '{text}': the array is complex; matrices must be real.",
            element=text,
        )
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.size == 0:
        kind, text = where()
        raise DimensionError(
            f"{kind} '{text}': the array has shape {array.shape}; matrices must "
            "be square with size at least 1.",
            element=text,
        )
    if not np.isfinite(array).all():
        kind, text = where()
        raise NonFiniteCoefficientError(
            f"{kind} '{text}': the array contains inf or nan.", element=text
        )
    _check_symmetric(array, where)
    return array


def _check_symmetric(array: npt.NDArray[np.float64], where: Where) -> None:
    """Raise ``NonSymmetricMatrixError`` at the largest asymmetry.

    Tolerance ``1e-9 * max(1, max|A|)``.
    """
    asymmetry = np.abs(array - array.T)
    worst = float(asymmetry.max())
    tolerance = SYMMETRY_TOL * max(1.0, float(np.abs(array).max()))
    if worst <= tolerance:
        return
    flat = int(asymmetry.argmax())
    i, j = sorted(divmod(flat, array.shape[0]))
    kind, text = where()
    raise NonSymmetricMatrixError(
        f"{kind} '{text}': the array is not symmetric; the largest asymmetry is "
        f"at position ({i}, {j}): {_fmt_number(float(array[i, j]))} against "
        f"{_fmt_number(float(array[j, i]))} at ({j}, {i}).",
        element=text,
        hint=f"Entries may differ by at most {tolerance:.3g}; use (A + A.T) / 2 to "
        "symmetrize.",
    )


def _from_array(value: object, where: Where, model: Model | None = None) -> MatExpr:
    """Return a constant ``MatExpr`` from a checked array (lower triangle).

    ``model`` is that of the constant expressions the array held (#246).
    """
    rows: list[list[float]] = _check_array(value, where).tolist()
    entries = {
        (i, j): LinExpr(None, {}, rows[i][j])
        for i in range(len(rows))
        for j in range(i + 1)
        if rows[i][j] != 0.0
    }
    return MatExpr(model, len(rows), entries, None, _text(value))


def _scalar_times_array(expr: LinExpr, value: npt.NDArray[Any]) -> MatExpr:
    """Return ``expr * A`` for a scalar expression and a symmetric array."""
    text = f"{expr._operand()} * {_text(value)}"
    values, model = _constant_entries(value, expr._model, lambda: text)  # #246
    array = _check_array(values, lambda: ("Expression", text), product=True)
    rows: list[list[float]] = array.tolist()
    entries: dict[tuple[int, int], LinExpr] = {}
    for i, row in enumerate(rows):
        for j in range(i + 1):
            if row[j] != 0.0:
                entry = expr._scaled(row[j])
                if entry._coef or entry._const != 0.0:
                    entries[i, j] = entry
    return MatExpr(model, len(rows), entries, None, _short(text))
