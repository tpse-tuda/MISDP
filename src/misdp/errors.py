"""Exceptions and warnings raised by misdp.

Every framework error is a subclass of ``MisdpError``, and every warning is a
subclass of ``MisdpWarning``. Code that uses misdp can therefore catch all
framework errors with one ``except MisdpError`` clause.

Message format
--------------
Messages follow the pattern ``<Kind> '<name>': <what is wrong>.`` and an optional
hint is appended after one space. The raising code writes the message; the error
class only appends the hint (and, for CBF errors, the line prefix). Name the
element by the name the user gave it, and end the message with a period.

Examples
--------
>>> from misdp.errors import IndexOutOfRangeError
>>> err = IndexOutOfRangeError(
...     "Matrix variable 'X': index (5, 0) is out of range for size 3.",
...     element="X",
...     hint="Valid labels: 0, 1, 2.",
... )
>>> str(err)
"Matrix variable 'X': index (5, 0) is out of range for size 3. Valid labels: 0, 1, 2."
>>> err.element
'X'

Pickling
--------
The service layer sends errors across process boundaries, so every error must
survive a ``pickle`` round trip with all its attributes. Python's default
``BaseException.__reduce__`` rebuilds an exception as ``cls(*self.args)``, which
fails for keyword-only parameters such as ``line_number`` (CPython issue 37489).
``MisdpError`` therefore restores instances without calling ``__init__``;
subclasses only need to store their extra attributes on ``self``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "BoundsRoundedWarning",
    "CbfError",
    "CbfParseError",
    "CbfUnsupportedError",
    "ChainedComparisonError",
    "DimensionError",
    "DuplicateNameError",
    "EmptyModelError",
    "ExecutionError",
    "ExecutionTimeoutError",
    "IRValidationError",
    "IndexOutOfRangeError",
    "InfeasibleConstantConstraintError",
    "InvalidBoundsError",
    "InvalidNameError",
    "InvalidVTypeError",
    "MisdpError",
    "MisdpWarning",
    "ModelMismatchError",
    "ModelingError",
    "NoObjectiveWarning",
    "NonFiniteCoefficientError",
    "NonSymmetricMatrixError",
    "NonlinearExpressionError",
    "NumericsWarning",
    "ObjectiveReplacedWarning",
    "TrivialConstraintWarning",
    "UnsupportedConstruct",
]


def _restore(
    cls: type[MisdpError], args: tuple[Any, ...], state: dict[str, Any]
) -> MisdpError:
    """Rebuild a pickled error without calling ``cls.__init__``.

    ``BaseException.__new__`` sets ``args``; the instance attributes (``message``,
    ``element``, ``hint`` and those of subclasses, plus ``__notes__``) come from
    ``state``.
    """
    err = cls.__new__(cls, *args)
    err.__dict__.update(state)
    return err


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class MisdpError(Exception):
    """Base class of all errors raised by misdp.

    Parameters
    ----------
    message : str
        What is wrong, in the form ``<Kind> '<name>': <what is wrong>.``
    element : str or None, optional
        Name of the model element the error is about (variable, constraint,
        model), as the user named it. Tools such as the AI frontend use it to
        point at the offending element.
    hint : str or None, optional
        How to fix the problem. Appended to the message after one space.

    Attributes
    ----------
    message : str
        The message without hint.
    element : str or None
        See above.
    hint : str or None
        See above.
    """

    message: str
    element: str | None
    hint: str | None

    def __init__(
        self,
        message: str,
        *,
        element: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.element = element
        self.hint = hint

    def __str__(self) -> str:
        """Return the message, followed by the hint if there is one."""
        if self.hint:
            return f"{self.message} {self.hint}"
        return self.message

    def __reduce__(self) -> tuple[Any, ...]:
        """Support pickling of subclasses with keyword-only parameters."""
        return (_restore, (type(self), self.args, self.__dict__.copy()))


class ModelingError(MisdpError):
    """The model built through the Python API is invalid."""


class DimensionError(ModelingError):
    """Sizes do not match, e.g. adding a 3x3 and a 4x4 matrix expression."""


class NonSymmetricMatrixError(ModelingError):
    """A coefficient matrix in a PSD constraint is not symmetric."""


class NonlinearExpressionError(ModelingError):
    """An expression is not linear, e.g. the product of two variables."""


class InvalidBoundsError(ModelingError):
    """Variable bounds are invalid, e.g. lower bound greater than upper bound."""


class InvalidVTypeError(ModelingError):
    """A variable type other than continuous, integer or binary was given."""


class DuplicateNameError(ModelingError):
    """Two variables or constraints share a name."""


class InvalidNameError(ModelingError):
    """A name does not match ``^[A-Za-z_][A-Za-z0-9_]*$``."""


class IndexOutOfRangeError(ModelingError):
    """An index or label of a vector or matrix variable does not exist."""


class ModelMismatchError(ModelingError):
    """Objects from two different models are combined."""


class InfeasibleConstantConstraintError(ModelingError):
    """A constraint without variables is false, e.g. ``0 == 1``."""


class ChainedComparisonError(ModelingError):
    """A chained comparison such as ``0 <= x <= 1`` was used."""


class NonFiniteCoefficientError(ModelingError):
    """A coefficient, constant or bound in the data is inf or NaN where not allowed."""


class EmptyModelError(ModelingError):
    """The model has no variables."""


class UnsupportedConstruct(ModelingError):
    """A modeling construct that misdp does not support (API and AI frontend)."""


class IRValidationError(MisdpError):
    """A ``ProblemIR`` violates one or more invariants.

    Parameters
    ----------
    problems : list of str
        Every violated invariant, one sentence each. ``ProblemIR.validate()``
        collects all of them before raising.

    Attributes
    ----------
    problems : list of str
        A copy of the list passed in.
    """

    problems: list[str]

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        count = len(self.problems)
        noun = "problem" if count == 1 else "problems"
        lines = [f"ProblemIR is invalid ({count} {noun}):"]
        lines.extend(f"- {problem}" for problem in self.problems)
        super().__init__("\n".join(lines))


class CbfError(MisdpError):
    """Base class of errors raised while reading a CBF file."""


class CbfParseError(CbfError):
    """A CBF file is malformed.

    Parameters
    ----------
    message : str
        What is wrong.
    line_number : int
        1-based number of the offending line.
    line : str
        The offending line, without line terminator.
    element, hint : str or None, optional
        As in [`MisdpError`][misdp.MisdpError].

    Attributes
    ----------
    line_number : int
        See above.
    line : str
        See above.
    """

    line_number: int
    line: str

    def __init__(
        self,
        message: str,
        *,
        line_number: int,
        line: str,
        element: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message, element=element, hint=hint)
        self.line_number = line_number
        self.line = line

    def __str__(self) -> str:
        """Return ``line <n>: `` followed by the message and the hint."""
        return f"line {self.line_number}: {super().__str__()}"


class CbfUnsupportedError(CbfError):
    """A CBF file is valid but uses a feature misdp cannot read.

    Parameters
    ----------
    message : str
        What is unsupported.
    line_number : int
        1-based number of the offending line.
    line : str
        The offending line, without line terminator.
    element, hint : str or None, optional
        As in [`MisdpError`][misdp.MisdpError].

    Attributes
    ----------
    line_number : int
        See above.
    line : str
        See above.
    """

    line_number: int
    line: str

    def __init__(
        self,
        message: str,
        *,
        line_number: int,
        line: str,
        element: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message, element=element, hint=hint)
        self.line_number = line_number
        self.line = line

    def __str__(self) -> str:
        """Return ``line <n>: `` followed by the message and the hint."""
        return f"line {self.line_number}: {super().__str__()}"


class ExecutionError(MisdpError):
    """Running user code in the service layer failed."""


class ExecutionTimeoutError(ExecutionError):
    """Running user code in the service layer exceeded its time limit."""


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


class MisdpWarning(UserWarning):
    """Base class of all warnings issued by misdp."""


class ObjectiveReplacedWarning(MisdpWarning):
    """The objective was set again; the last call wins."""


class NoObjectiveWarning(MisdpWarning):
    """The model has no objective and is written as a feasibility problem."""


class BoundsRoundedWarning(MisdpWarning):
    """Fractional bounds of an integer variable were rounded inward."""


class TrivialConstraintWarning(MisdpWarning):
    """A constraint without variables is always true and was dropped."""


class NumericsWarning(MisdpWarning):
    """A value has a magnitude SCIP-SDP 4.4.0 may not handle reliably.

    ``compile()`` warns about coefficients and constraint constants (not bounds or the
    objective constant) with magnitude above 1e8 or a nonzero magnitude below 1e-8;
    ``compile()`` and the CBF writer warn about any written value of magnitude 1e20 or
    more, bounds and the objective constant included.
    """
