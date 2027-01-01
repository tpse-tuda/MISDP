"""Affine scalar expressions (``LinExpr``).

A ``LinExpr`` is expanded eagerly: a dictionary from variable index to coefficient
plus a constant. Exact zeros are dropped as soon as they appear, so an expression
without variables is a constant. Every operation returns a new object; operands are
never changed.

``Var`` arithmetic (in ``misdp.core.variables``) converts the variable to a
one-term ``LinExpr`` and calls the methods here. ``LinExpr`` itself does not know
``Var``: an operation with a ``Var`` on the right returns ``NotImplemented``, and
Python then calls the reflected method of ``Var``. This avoids an import cycle.
Only the comparisons convert a ``Var`` themselves, to keep the user's order.
"""

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn, overload

import numpy as np
import numpy.typing as npt

from misdp.core.constraints import LinearConstraint
from misdp.core.operators import (
    Operand,
    check_forward,
    check_reflected,
    raise_operator_error,
)
from misdp.errors import (
    ModelMismatchError,
    NonFiniteCoefficientError,
    NonlinearExpressionError,
    UnsupportedConstruct,
)

if TYPE_CHECKING:
    from misdp.core.constraints import ConstraintSense
    from misdp.core.matrices import MatExpr
    from misdp.core.model import Model
    from misdp.core.variables import Var

__all__ = ["LinExpr", "LinOperand"]

type LinOperand = Var | LinExpr | float
"""Anything that can be combined with a scalar expression."""

# Error messages show at most this many terms of an expression.
_MAX_TERMS_SHOWN = 4
_NONLINEAR_HINT = (
    "Multiply and divide expressions only by numbers. Products of variables need "
    "an extra variable and linearization constraints."
)


def _number(value: object) -> float | None:
    """Return ``value`` as a float if it is a real number (not bool), else None.

    Raises ``NonFiniteCoefficientError`` for inf, NaN and ints too large for a
    float (non-finite data is rejected when it is set).
    """
    if type(value) is float:  # fast path
        result = value
    elif isinstance(value, numbers.Real) and not isinstance(value, bool):
        # int, numpy scalars, fractions.Fraction, ...
        result = _to_float(value)
    else:
        return None
    if not math.isfinite(result):
        raise NonFiniteCoefficientError(
            f"Number '{result!r}': expressions accept only finite numbers.",
            element=repr(result),
            hint="Check the data for inf or nan values.",
        )
    return result


def _to_float(value: int | numbers.Real) -> float:
    """Convert a real number, mapping overflow (huge ints) to inf."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if int(math.trunc(value)) > 0 else -math.inf


def _float_array(value: object) -> npt.NDArray[np.float64] | None:
    """Return ``value`` as a float array, or None if it holds complex numbers.

    Unlike ``np.asarray(value, dtype=float)``, this keeps imaginary parts from
    being dropped (#224), and an int beyond the float range becomes inf as in
    ``_number`` (#187), so the caller's finiteness check rejects it. Raises
    ``TypeError`` or ``ValueError`` if numpy cannot convert ``value`` to float.
    """
    array = np.asarray(value)
    if array.dtype == object:
        # np.iscomplexobj also catches a complex 0-d array, unlike numbers.Complex
        if any(map(np.iscomplexobj, array.flat)):
            return None
        try:
            return array.astype(float)
        except OverflowError:
            floats: npt.NDArray[np.float64] = np.vectorize(_to_float, otypes=[float])(
                array
            )
            return floats
    if np.iscomplexobj(array):
        return None
    return array.astype(float, copy=False)


def _all_finite(coef: dict[int, float], const: float) -> bool:
    """Return whether every coefficient and the constant are finite.

    The built-in float ``sum`` is the fastest screen (about 6 % of the time of an
    addition of two 10 000-term expressions); only if it is not finite (an inf or
    NaN, or a sum of large finite values) are the values checked one by one.
    """
    if math.isfinite(sum(coef.values(), const)):
        return True
    return math.isfinite(const) and all(map(math.isfinite, coef.values()))


def _fmt_number(value: float) -> str:
    """Format a number for messages: ``2`` instead of ``2.0``."""
    if value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return repr(value)


class LinExpr(Operand):
    """An affine expression ``sum(coef * var) + constant``.

    Built from [`Var`][misdp.Var] objects with ``+ - * /``; do not instantiate
    it directly. Multiplying two non-constant expressions raises
    [`NonlinearExpressionError`][misdp.NonlinearExpressionError].

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> x = m.add_var("x")
    >>> y = m.add_var("y")
    >>> e = 2 * x - y / 4 + 1
    >>> {var.name: coef for var, coef in e.coefficients().items()}
    {'x': 2.0, 'y': -0.25}
    >>> e.constant
    1.0
    """

    # numpy defers binary operators to our reflected methods (NEP 13, pitfall 1)
    __array_ufunc__: ClassVar[None] = None
    __slots__ = ("_coef", "_const", "_model")

    _model: Model | None
    _coef: dict[int, float]
    _const: float

    def __init__(
        self,
        model: Model | None = None,
        coef: dict[int, float] | None = None,
        const: float = 0.0,
    ) -> None:
        # internal: callers pass checked, finite, nonzero data and give up ``coef``
        self._model = model
        self._coef = {} if coef is None else coef
        self._const = const

    # -- inspection ------------------------------------------------------------

    def coefficients(self) -> dict[Var, float]:
        """Return the nonzero coefficient of every variable, in variable order.

        Returns
        -------
        dict of Var to float
            A new dict; changing it does not change the expression.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> x = m.add_var("x")
        >>> (3 * x + x).coefficients()[x]
        4.0
        """
        if self._model is None:
            return {}
        variables = self._model._vars
        return {variables[i]: c for i, c in sorted(self._coef.items())}

    @property
    def constant(self) -> float:
        """The constant term."""
        return self._const

    def __repr__(self) -> str:
        """Return e.g. ``<LinExpr 2*x + y - 1>`` (at most four terms shown)."""
        return f"<LinExpr {self._describe()}>"

    def _describe(self) -> str:
        """Short text of the expression for error messages, e.g. ``2*x + y - 1``."""
        parts: list[str] = []
        items = sorted(self._coef.items())
        names = self._model._vars if self._model is not None else []
        for i, c in items[:_MAX_TERMS_SHOWN]:
            sign = "-" if c < 0 else "+"
            magnitude = abs(c)
            factor = "" if magnitude == 1.0 else f"{_fmt_number(magnitude)}*"
            parts.append(f"{sign} {factor}{names[i].name}")
        if len(items) > _MAX_TERMS_SHOWN:
            parts.append(f"+ ... ({len(items)} terms)")
        if self._const != 0.0 or not parts:
            sign = "-" if self._const < 0 else "+"
            parts.append(f"{sign} {_fmt_number(abs(self._const))}")
        text = " ".join(parts)
        if text.startswith("+ "):
            return text[2:]
        return "-" + text[2:]

    def _operand(self) -> str:
        """``_describe()`` in parentheses unless it is a single unsigned term."""
        text = self._describe()
        return f"({text})" if " " in text or text.startswith("-") else text

    # -- helpers ---------------------------------------------------------------

    def _common_model(self, other: LinExpr, op: str) -> Model | None:
        """Return the model of the combined expression; raise for two models."""
        if self._model is None:
            return other._model
        if other._model is None or other._model is self._model:
            return self._model
        expr = f"{self._operand()} {op} {other._operand()}"
        raise ModelMismatchError(
            f"Expression '{expr}': combines variables of two different models "
            f"('{self._model.name}' and '{other._model.name}').",
            element=expr,
            hint="Build each expression from the variables of one model.",
        )

    def _plus(self, other: LinExpr, sign: float, op: str) -> LinExpr:
        """Return ``self + sign * other``."""
        model = self._common_model(other, op)
        coef = self._coef.copy()
        for i, c in other._coef.items():
            new = coef.get(i, 0.0) + sign * c
            if new == 0.0:
                coef.pop(i, None)
            else:
                coef[i] = new
        const = self._const + sign * other._const
        # finite + finite overflows only near 1e308: one check per addition, not
        # per term in the loop above. Scanning all values is about 5x cheaper per
        # entry than looking up the touched ones, but sum() adds one term at a
        # time to a long expression, so it must only look at the touched ones.
        if len(coef) <= 4 * len(other._coef):
            finite = _all_finite(coef, const)
        else:
            touched = {i: coef.get(i, 0.0) for i in other._coef}
            finite = _all_finite(touched, const)
        if not finite:
            _raise_overflow(f"{self._operand()} {op} {other._operand()}")
        return LinExpr(model, coef, const)

    def _scaled(self, factor: float, *, divide: bool = False) -> LinExpr:
        """Return ``self * factor`` (or ``self / factor``); finite, zeros dropped."""
        if divide:
            coef = {i: c / factor for i, c in self._coef.items()}
            const = self._const / factor
        else:
            coef = {i: c * factor for i, c in self._coef.items()}
            const = self._const * factor
        # over- or underflow is rare; one pass catches both
        if not _all_finite(coef, const):
            op = "/" if divide else "*"
            _raise_overflow(f"{self._operand()} {op} {_fmt_number(factor)}")
        if not all(coef.values()):
            coef = {i: c for i, c in coef.items() if c != 0.0}
        return LinExpr(self._model, coef, const)

    @staticmethod
    def _product(left: LinExpr, right: LinExpr) -> LinExpr:
        """Return ``left * right``; raise if both contain variables."""
        model = left._common_model(right, "*")
        if not right._coef:
            result = left._scaled(right._const)
        elif not left._coef:
            result = right._scaled(left._const)
        else:
            _raise_nonlinear(f"{left._operand()} * {right._operand()}")
        result._model = model
        return result

    # -- arithmetic --------------------------------------------------------------

    def __add__(self, other: LinOperand) -> LinExpr:
        """Return ``self + other``."""
        if isinstance(other, LinExpr):
            return self._plus(other, 1.0, "+")
        value = _number(other)
        if value is None:
            check_forward("+", self, other)
            return NotImplemented
        const = self._const + value
        if not math.isfinite(const):
            _raise_overflow(f"{self._operand()} + {_fmt_number(value)}")
        return LinExpr(self._model, self._coef.copy(), const)

    def __radd__(self, other: LinOperand) -> LinExpr:
        """Return ``other + self`` (also makes ``sum()`` work)."""
        if isinstance(other, LinExpr):  # keep the operand order for messages
            return other._plus(self, 1.0, "+")
        value = _number(other)
        if value is None:
            check_reflected("+", other, self)
            return NotImplemented
        return self.__add__(value)

    def __sub__(self, other: LinOperand) -> LinExpr:
        """Return ``self - other``."""
        if isinstance(other, LinExpr):
            return self._plus(other, -1.0, "-")
        value = _number(other)
        if value is None:
            check_forward("-", self, other)
            return NotImplemented
        const = self._const - value
        if not math.isfinite(const):
            _raise_overflow(f"{self._operand()} - {_fmt_number(value)}")
        return LinExpr(self._model, self._coef.copy(), const)

    def __rsub__(self, other: LinOperand) -> LinExpr:
        """Return ``other - self``."""
        if isinstance(other, LinExpr):
            return other._plus(self, -1.0, "-")
        value = _number(other)
        if value is None:
            check_reflected("-", other, self)
            return NotImplemented
        const = value - self._const
        if not math.isfinite(const):
            _raise_overflow(f"{_fmt_number(value)} - {self._operand()}")
        return LinExpr(self._model, self._negated_coef(), const)

    @overload
    def __mul__(self, other: float) -> LinExpr: ...
    @overload
    def __mul__(self, other: npt.NDArray[Any]) -> MatExpr: ...
    def __mul__(self, other: float | npt.NDArray[Any]) -> LinExpr | MatExpr:
        """Return ``self * other``; with a square ndarray the result is a matrix."""
        if isinstance(other, LinExpr):
            return LinExpr._product(self, other)
        result = self._times(other)
        if result is None:
            check_forward("*", self, other)
            return NotImplemented
        return result

    @overload
    def __rmul__(self, other: float) -> LinExpr: ...
    @overload
    def __rmul__(self, other: npt.NDArray[Any]) -> MatExpr: ...
    def __rmul__(self, other: float | npt.NDArray[Any]) -> LinExpr | MatExpr:
        """Return ``other * self``; with a square ndarray the result is a matrix."""
        if isinstance(other, LinExpr):
            return LinExpr._product(other, self)
        result = self._times(other)
        if result is None:
            check_reflected("*", other, self)
            return NotImplemented
        return result

    def _times(self, other: object) -> LinExpr | MatExpr | None:
        """Return ``self * other`` for a number or array; None for other types."""
        value = _number(other)
        if value is not None:
            return self._scaled(value)
        if isinstance(other, np.ndarray):
            from misdp.core.matrices import _scalar_times_array  # import cycle

            return _scalar_times_array(self, other)
        return None

    def __truediv__(self, other: float) -> LinExpr:
        """Return ``self / other`` for a nonzero number."""
        if isinstance(other, LinExpr):
            model = self._common_model(other, "/")
            if other._coef:
                _raise_nonlinear(f"{self._operand()} / {other._operand()}")
            result = self._divided(other._const)
            result._model = model
            return result
        value = _number(other)
        if value is None:
            check_forward("/", self, other)
            return NotImplemented
        return self._divided(value)

    def __rtruediv__(self, other: float) -> LinExpr:
        """Return ``other / self``; only valid if ``self`` is a nonzero constant."""
        value = _number(other)
        if value is None:
            check_reflected("/", other, self)
            return NotImplemented
        if self._coef:
            _raise_nonlinear(f"{_fmt_number(value)} / {self._operand()}")
        return LinExpr(self._model, {}, value)._divided(self._const)

    def _divided(self, value: float) -> LinExpr:
        """Return ``self / value``; raise for division by zero."""
        if value == 0.0:
            expr = f"{self._operand()} / 0"
            raise NonFiniteCoefficientError(
                f"Expression '{expr}': division by zero.", element=expr
            )
        return self._scaled(value, divide=True)

    def __pow__(self, exponent: float) -> LinExpr:
        """Return ``self ** 1``; a constant expression counts as its number.

        Any other power raises ``NonlinearExpressionError``, or
        ``UnsupportedConstruct`` if neither side has a variable. An exponent
        expression of another model raises ``ModelMismatchError``.
        """
        if isinstance(exponent, LinExpr):
            model = self._common_model(exponent, "**")
            value = None if exponent._coef else exponent._const
        else:
            model = self._model
            value = _number(exponent)
            if value is None:
                check_forward("**", self, exponent)
                return NotImplemented
        if value != 1.0:
            raise_operator_error("**", self, exponent)
        return LinExpr(model, self._coef.copy(), self._const)

    def __rpow__(self, base: float) -> LinExpr:
        """Return ``base ** self`` if ``self`` is the constant 1.

        Any other power raises ``NonlinearExpressionError``, or
        ``UnsupportedConstruct`` if ``self`` has no variable.
        """
        value = _number(base)
        if value is None:
            check_reflected("**", base, self)
            return NotImplemented
        if self._coef or self._const != 1.0:
            raise_operator_error("**", base, self)
        return LinExpr(self._model, {}, value)

    def __neg__(self) -> LinExpr:
        """Return ``-self``."""
        return LinExpr(self._model, self._negated_coef(), -self._const)

    def __pos__(self) -> LinExpr:
        """Return ``+self`` (a copy)."""
        return LinExpr(self._model, self._coef.copy(), self._const)

    def _negated_coef(self) -> dict[int, float]:
        return {i: -c for i, c in self._coef.items()}

    # -- comparisons -------------------------------------------------------------
    #
    # ``lhs <sense> rhs`` becomes ``LinearConstraint(lhs - rhs, sense)``. With a
    # number on the left (``5 <= x``) Python calls the reflected method of the
    # right operand (``x >= 5``), so the stored expression is ``x - 5`` with sense
    # ``>=``; both forms mean the same row. A ``Var`` on the right is handled here
    # (not by the reflected ``Var`` method) so that ``2*x <= y`` keeps the user's
    # order, ``2*x - y <= 0``, for printing. Other misdp operands give
    # ``NotImplemented``, so matrix operands can raise their own DimensionError;
    # arrays raise in ``check_forward`` (issue #89).

    def _compare(
        self, other: object, sense: ConstraintSense
    ) -> LinearConstraint | None:
        """Return ``self - other <sense> 0``, or None if ``other`` is unsupported."""
        from misdp.core.variables import Var  # import cycle

        if isinstance(other, Var):
            other = other._expr()
        if isinstance(other, LinExpr):
            return LinearConstraint(self._plus(other, -1.0, sense), sense)
        value = _number(other)
        if value is None:
            return None
        return LinearConstraint(self.__sub__(value), sense)

    def __eq__(self, other: LinOperand) -> LinearConstraint:  # type: ignore[override]
        """Return the constraint ``self == other``."""
        result = self._compare(other, "==")
        if result is None:
            check_forward("==", self, other)
            return NotImplemented
        return result

    def __ne__(self, other: object) -> NoReturn:
        """Raise [`UnsupportedConstruct`][misdp.UnsupportedConstruct].

        There are no ``!=`` constraints.
        """
        _raise_not_equal(self._describe())

    def __le__(self, other: LinOperand) -> LinearConstraint:
        """Return the constraint ``self <= other``."""
        result = self._compare(other, "<=")
        if result is None:
            check_forward("<=", self, other)
            return NotImplemented
        return result

    def __ge__(self, other: LinOperand) -> LinearConstraint:
        """Return the constraint ``self >= other``."""
        result = self._compare(other, ">=")
        if result is None:
            check_forward(">=", self, other)
            return NotImplemented
        return result


def _raise_nonlinear(expr: str) -> NoReturn:
    """Raise ``NonlinearExpressionError`` for the operation text ``expr``."""
    raise NonlinearExpressionError(
        f"Expression '{expr}': nonlinear expressions are not supported.",
        element=expr,
        hint=_NONLINEAR_HINT,
    )


def _raise_overflow(expr: str) -> NoReturn:
    """Raise ``NonFiniteCoefficientError``: a coefficient became inf."""
    raise NonFiniteCoefficientError(
        f"Expression '{expr}': a coefficient overflows to inf.",
        element=expr,
        hint="Rescale the data.",
    )


def _raise_not_equal(description: str) -> NoReturn:
    """Raise for ``a != b``: MISDPs have no not-equal constraints."""
    raise UnsupportedConstruct(
        f"Expression '{description}': '!=' constraints are not supported.",
        element=description,
        hint="Use ==, <= or >=. For an integer variable, x != a can be written with "
        "a binary variable and two inequalities.",
    )
