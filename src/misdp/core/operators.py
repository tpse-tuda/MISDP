"""misdp errors for operator mistakes such as ``y * y`` or ``X + y`` (issue #89).

Python raises a bare ``TypeError`` when both operands of an operator return
``NotImplemented``. For every combination of misdp objects, numbers and numpy
arrays, misdp raises a ``MisdpError`` subclass instead, so one ``except MisdpError``
catches every modeling mistake:

- ``NonlinearExpressionError`` for products, quotients and powers with variables
  (``y * y``, ``X @ X``, ``y ** 2``, ``2 / X``);
- ``DimensionError`` when shapes do not fit (``X + y``, ``y >= np.ones(3)``,
  ``x >> 0``);
- ``UnsupportedConstruct`` for the rest (``x // 2``, ``x < 1``, ``2 * y``).

Constraints (issue #103) get the same treatment through ``ConstraintOperand``:
``&``, ``|``, ``^`` and ``~`` raise ``UnsupportedConstruct`` with a hint about
either-or conditions, arithmetic raises it with "a constraint is not an expression",
and ``<=``, ``>=``, ``<``, ``>`` raise ``ChainedComparisonError``
(``(0 <= x) <= 1``). ``==`` and ``!=`` keep Python's identity semantics, because
the constraints of a model live in tuples and lists, whose ``in``, ``index`` and
``==`` use them. A matrix variable, matrix expression or vector variable decides
first when it is the left operand of a binary operator, and its own error stays
(``X >> c``: "the other side has type LinearConstraint"); for ``==`` and ``!=`` it
decides on either side, so ``p == X`` raises ``DimensionError`` as ``X == p`` does.

An operator method that cannot handle its operand calls ``check_forward`` (in the
method of the left operand) or ``check_reflected`` (in the reflected method of the
right operand) and then returns ``NotImplemented``. Neither raises for types misdp
does not know, so ``x + "a"`` stays Python's ``TypeError`` and other libraries keep
their chance. ``check_forward`` also does not raise for an
operand of another misdp class: that class's reflected method gets its turn and
may handle the operation (``x * M`` works through ``MatExpr.__rmul__``). It
raises for a number, an ndarray or an operand of the same class, because Python
then raises ``TypeError`` without asking anyone else (numbers and ndarrays never
handle misdp objects, ``__array_ufunc__ = None``; Python skips the reflected
method for two operands of one type). ``Operand`` supplies the operators a
class does not define at all.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from misdp.errors import ChainedComparisonError, DimensionError, UnsupportedConstruct

__all__ = [
    "CHAINED_HINT",
    "ConstraintOperand",
    "Operand",
    "check_forward",
    "check_reflected",
    "raise_constraint_error",
    "raise_operator_error",
]

_COMPARISONS = ("==", "!=", "<=", ">=", "<", ">")
_VECTOR_HINT = (
    "Work entry by entry, e.g. m.add_constraint(y[i] <= 1 for i in y.labels); "
    "c @ y gives a weighted sum."
)
_LOGICAL_HINT = (
    "Add each constraint with m.add_constraint(...). An either-or condition needs "
    "a binary variable."
)
_ARITHMETIC_HINT = (
    "Do the arithmetic on the expressions and compare last, e.g. 2 * x + y <= 3 or "
    "X - A >> 0."
)
CHAINED_HINT = (
    "Use bounds (add_var(..., lb=0, ub=1) or set_bounds) or two separate "
    "constraints, e.g. m.add_constraint([x >= 0, x <= 1])."
)
_LOGICAL_OPERATORS = ("&", "|", "^", "~")


def _known(value: object) -> bool:
    """Return whether misdp decides the result for this operand type."""
    if isinstance(value, Operand | np.ndarray):
        return True
    # numbers.Complex: real and complex numbers, not Decimal (misdp never accepts it)
    return isinstance(value, numbers.Complex) and not isinstance(value, bool)


def check_forward(op: str, left: object, right: object) -> None:
    """Check ``left <op> right`` that the method of ``left`` cannot compute.

    Raise the misdp error, unless Python should still ask ``right``: then return,
    and the caller returns ``NotImplemented``.
    """
    if not _known(right):
        return
    if isinstance(right, Operand) and type(right) is not type(left):
        return
    raise_operator_error(op, left, right)


def check_reflected(op: str, left: object, right: object) -> None:
    """Check ``left <op> right`` that the reflected method of ``right`` cannot compute.

    This is the last chance before Python's ``TypeError``: raise the misdp error for
    every operand misdp knows; return for the others, and the caller returns
    ``NotImplemented``.
    """
    if _known(left):
        raise_operator_error(op, left, right)


def _forward_method(op: str) -> Callable[[Any, Any], Any]:
    def method(self: Any, other: Any) -> Any:
        check_forward(op, self, other)
        return NotImplemented

    return method


def _reflected_method(op: str) -> Callable[[Any, Any], Any]:
    def method(self: Any, other: Any) -> Any:
        check_reflected(op, other, self)
        return NotImplemented

    return method


def _comparison_method(op: str) -> Callable[[Any, Any], Any]:
    # No same-type exception as in check_forward: Python asks the other operand
    # after this one even for two operands of one type. Unknown types still get
    # NotImplemented, so y == None stays False and x < "a" a TypeError.
    def method(self: Any, other: Any) -> Any:
        if _known(other):
            raise_operator_error(op, self, other)
        return NotImplemented

    return method


def _unary_method(op: str) -> Callable[[Any], Any]:
    def method(self: Any) -> Any:
        _raise_unary_error(op, self)

    return method


class Operand:
    """Base class of the misdp operands (variables and expressions).

    Every operator that ``Var``, ``VarVector``, ``LinExpr``, ``SymMatrixVar`` or
    ``MatExpr`` does not define itself raises the matching misdp error.
    """

    __slots__ = ()  # keeps Var, LinExpr and MatExpr free of a __dict__

    if not TYPE_CHECKING:
        # Hidden from mypy on purpose: it should still flag y * y in user code.
        __add__, __radd__ = _forward_method("+"), _reflected_method("+")
        __sub__, __rsub__ = _forward_method("-"), _reflected_method("-")
        __mul__, __rmul__ = _forward_method("*"), _reflected_method("*")
        __truediv__, __rtruediv__ = _forward_method("/"), _reflected_method("/")
        __floordiv__, __rfloordiv__ = _forward_method("//"), _reflected_method("//")
        __mod__, __rmod__ = _forward_method("%"), _reflected_method("%")
        __pow__, __rpow__ = _forward_method("**"), _reflected_method("**")
        __matmul__, __rmatmul__ = _forward_method("@"), _reflected_method("@")
        __rshift__, __rrshift__ = _forward_method(">>"), _reflected_method(">>")
        __lshift__, __rlshift__ = _forward_method("<<"), _reflected_method("<<")
        __and__, __rand__ = _forward_method("&"), _reflected_method("&")
        __or__, __ror__ = _forward_method("|"), _reflected_method("|")
        __xor__, __rxor__ = _forward_method("^"), _reflected_method("^")
        __eq__, __ne__ = _comparison_method("=="), _comparison_method("!=")
        __le__, __ge__ = _comparison_method("<="), _comparison_method(">=")
        __lt__, __gt__ = _comparison_method("<"), _comparison_method(">")
        # defining __eq__ sets __hash__ to None; VarVector keeps identity hashing
        __hash__ = object.__hash__
        __neg__, __pos__ = _unary_method("-"), _unary_method("+")
        __abs__, __invert__ = _unary_method("abs"), _unary_method("~")


def _constraint_forward(op: str) -> Callable[[Any, Any], Any]:
    # also for comparisons: Python asks the other operand only after this one
    def method(self: Any, other: Any) -> Any:
        if _known(other) or isinstance(other, ConstraintOperand):
            raise_constraint_error(op, self, other)
        return NotImplemented

    return method


def _constraint_reflected(op: str) -> Callable[[Any, Any], Any]:
    # a constraint on the left has raised in its forward method already
    def method(self: Any, other: Any) -> Any:
        if _known(other):
            raise_constraint_error(op, other, self)
        return NotImplemented

    return method


def _constraint_unary(op: str) -> Callable[[Any], Any]:
    def method(self: Any) -> Any:
        from misdp.core.display import constraint_text  # import cycle

        text = constraint_text(self)
        _raise_constraint(op, f"abs({text})" if op == "abs" else f"{op}({text})")

    return method


class ConstraintOperand:
    """Base class of ``LinearConstraint`` and ``PsdConstraint`` (issue #103).

    Every operator except ``==`` and ``!=`` raises a misdp error for an operand
    misdp knows, and returns ``NotImplemented`` for other types.
    """

    __slots__ = ()
    __array_ufunc__ = None  # numpy hands ndarray <op> constraint to the constraint

    if not TYPE_CHECKING:
        # Hidden from mypy on purpose, as in Operand.
        __add__, __radd__ = _constraint_forward("+"), _constraint_reflected("+")
        __sub__, __rsub__ = _constraint_forward("-"), _constraint_reflected("-")
        __mul__, __rmul__ = _constraint_forward("*"), _constraint_reflected("*")
        __truediv__ = _constraint_forward("/")
        __rtruediv__ = _constraint_reflected("/")
        __floordiv__ = _constraint_forward("//")
        __rfloordiv__ = _constraint_reflected("//")
        __mod__, __rmod__ = _constraint_forward("%"), _constraint_reflected("%")
        __pow__, __rpow__ = _constraint_forward("**"), _constraint_reflected("**")
        __matmul__ = _constraint_forward("@")
        __rmatmul__ = _constraint_reflected("@")
        __rshift__ = _constraint_forward(">>")
        __rrshift__ = _constraint_reflected(">>")
        __lshift__ = _constraint_forward("<<")
        __rlshift__ = _constraint_reflected("<<")
        __and__, __rand__ = _constraint_forward("&"), _constraint_reflected("&")
        __or__, __ror__ = _constraint_forward("|"), _constraint_reflected("|")
        __xor__, __rxor__ = _constraint_forward("^"), _constraint_reflected("^")
        __le__, __ge__ = _constraint_forward("<="), _constraint_forward(">=")
        __lt__, __gt__ = _constraint_forward("<"), _constraint_forward(">")
        __neg__, __pos__ = _constraint_unary("-"), _constraint_unary("+")
        __abs__, __invert__ = _constraint_unary("abs"), _constraint_unary("~")


def raise_constraint_error(op: str, left: object, right: object) -> NoReturn:
    """Raise the misdp error for ``left <op> right`` with a constraint operand."""
    from misdp.core.display import constraint_text  # import cycle
    from misdp.core.matrices import _text

    def operand(value: object) -> str:
        if isinstance(value, ConstraintOperand):
            return f"({constraint_text(value)})"  # type: ignore[arg-type]
        return _text(value)

    text = f"{operand(left)} {op} {operand(right)}"
    if op in ("<=", ">=", "<", ">"):
        raise ChainedComparisonError(
            f"Constraint '{text}': a constraint cannot be compared again; this "
            "happens with a chained comparison in parentheses, such as "
            "(0 <= x) <= 1.",
            element=text,
            hint=CHAINED_HINT,
        )
    _raise_constraint(op, text)


def _raise_constraint(op: str, text: str) -> NoReturn:
    if op in _LOGICAL_OPERATORS:
        what = f"the operator {op} is not supported for constraints"
        hint = _LOGICAL_HINT
    else:
        shown = "abs()" if op == "abs" else op
        what = f"a constraint is not an expression, so {shown} cannot be applied to it"
        hint = _ARITHMETIC_HINT
    raise UnsupportedConstruct(f"Constraint '{text}': {what}.", element=text, hint=hint)


def raise_operator_error(op: str, left: object, right: object) -> NoReturn:
    """Raise the misdp error for ``left <op> right``, which misdp does not support.

    The error depends only on the operator and the operands, not on which
    operand's method raises it.
    """
    from misdp.core.expressions import _number, _raise_nonlinear  # import cycle
    from misdp.core.matrices import _text
    from misdp.core.variables import VarVector

    text = f"{_text(left)} {op} {_text(right)}"
    left_vars, right_vars = _has_vars(left), _has_vars(right)
    if (
        (op in ("*", "@") and left_vars and right_vars)
        or (op == "/" and right_vars)
        # ** 1 is linear, so v ** 1 reports the vector rule below (#251)
        or (op == "**" and (left_vars or right_vars) and _number(right) != 1.0)
    ):
        _raise_nonlinear(text)
    if any(_is_complex(value) for value in (left, right)):
        _unsupported(text, "complex numbers are not supported", "Use real numbers.")
    if op in ("//", "%"):
        _unsupported(
            text,
            "floor division and remainder are not supported",
            "Divide only by a number, with /. For rounding, add an integer variable "
            "and linear constraints.",
        )
    if op in ("&", "|", "^"):
        _unsupported(text, f"the operator {op} is not supported", _LOGICAL_HINT)
    if isinstance(left, VarVector) or isinstance(right, VarVector):
        _raise_vector_error(text, left, right)
    if op == "@":
        _unsupported(
            text,
            "@ is supported only between an array and a vector variable",
            "Use * to multiply by a number or a scalar expression; for "
            "sum_ij C_ij M_ij use ms.inner(C, M).",
        )
    if op == "/":
        _unsupported(
            text,
            "only division by a nonzero number is supported",
            "Divide by a number, or multiply by its inverse.",
        )
    if op == "**":
        _unsupported(
            text,
            "misdp expressions support only the power ** 1",
            "Compute powers of constants with plain numbers before they enter an "
            "expression.",
        )
    _raise_other_error(op, text, left, right)


def _raise_vector_error(text: str, left: object, right: object) -> NoReturn:
    """Raise the misdp error for an operator with a vector variable operand."""
    from misdp.core.matrices import MatExpr, SymMatrixVar  # import cycle
    from misdp.core.variables import VarVector

    vector = left if isinstance(left, VarVector) else right
    other = right if vector is left else left
    n = len(vector)  # type: ignore[arg-type]  # one of the two is a VarVector
    if (
        isinstance(other, MatExpr | SymMatrixVar)
        or (isinstance(other, np.ndarray) and other.shape != (n,))
        or (isinstance(other, VarVector) and len(other) != n)
    ):
        _dimension(
            text,
            f"cannot combine {_describe(left)} with {_describe(right)}",
            _VECTOR_HINT,
        )
    _unsupported(text, "vector variables support no operators except @", _VECTOR_HINT)


def _raise_other_error(op: str, text: str, left: object, right: object) -> NoReturn:
    """Raise the misdp error for comparisons, PSD operators and the remaining cases."""
    from misdp.core.matrices import MatExpr, SymMatrixVar, _raise_compare, _text

    if isinstance(left, MatExpr | SymMatrixVar) or isinstance(
        right, MatExpr | SymMatrixVar
    ):
        if op in _COMPARISONS:
            _raise_compare(_text(left), op, right)
    elif op in (">>", "<<"):
        _dimension(
            text,
            f"{op} builds a PSD constraint and needs a matrix variable or matrix "
            "expression on one side",
            "For a scalar write x >= 0; for a 1x1 matrix write ms.matrix([[x]]) >> 0.",
        )
    elif op in ("<", ">"):
        _unsupported(
            text,
            "strict inequalities are not supported",
            "Use <= or >=. For an integer variable, x < 3 is x <= 2.",
        )
    elif isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        _dimension(
            text,
            f"cannot combine {_describe(left)} with {_describe(right)}",
            "Index the array (b[i]) to use one entry, or multiply for a matrix: x * A.",
        )
    _unsupported(
        text,
        f"the operator {op} is not supported between {_describe(left)} and "
        f"{_describe(right)}",
        "Use + - * / with numbers and expressions, and >> or << for PSD constraints.",
    )


def _raise_unary_error(op: str, operand: object) -> NoReturn:
    """Raise the misdp error for ``-y``, ``abs(x)``, ``~x`` and the like."""
    from misdp.core.matrices import _text  # import cycle

    if op == "abs":
        _unsupported(
            f"abs({_text(operand)})",
            "abs() is not supported",
            "For |x| <= t add the two constraints x <= t and -x <= t.",
        )
    text = f"{op}{_text(operand)}"
    if op == "~":
        _unsupported(text, "the operator ~ is not supported", _LOGICAL_HINT)
    # -y and +y: only VarVector lacks these
    _unsupported(text, "vector variables support no operators except @", _VECTOR_HINT)


def _has_vars(value: object) -> bool:
    """Return whether an operand contains a variable."""
    from misdp.core.expressions import LinExpr  # import cycle
    from misdp.core.matrices import MatExpr

    if isinstance(value, LinExpr):
        return bool(value._coef)
    if isinstance(value, MatExpr):
        return value._has_vars()
    return isinstance(value, Operand)  # Var, VarVector, SymMatrixVar


def _is_complex(value: object) -> bool:
    return isinstance(value, numbers.Complex) and not isinstance(value, numbers.Real)


def _describe(value: object) -> str:
    """Shape of an operand in words, e.g. ``a vector of length 3``."""
    from misdp.core.matrices import MatExpr, SymMatrixVar  # import cycle
    from misdp.core.variables import VarVector

    if isinstance(value, np.ndarray):
        return f"an array of shape {value.shape}"
    if isinstance(value, VarVector):
        return f"a vector of length {len(value)}"
    if isinstance(value, MatExpr | SymMatrixVar):
        return f"a {value.size}x{value.size} matrix"
    return "a scalar"


def _unsupported(text: str, what: str, hint: str) -> NoReturn:
    raise UnsupportedConstruct(f"Expression '{text}': {what}.", element=text, hint=hint)


def _dimension(text: str, what: str, hint: str) -> NoReturn:
    raise DimensionError(f"Expression '{text}': {what}.", element=text, hint=hint)
