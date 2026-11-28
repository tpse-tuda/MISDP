"""Linear constraints, PSD constraints and constraint groups.

``LinearConstraint`` (created by ``==``, ``<=`` and ``>=`` on ``Var`` and
``LinExpr``), ``PsdConstraint`` and ``ConstraintGroup`` (used by
``Model.add_constraint``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NoReturn

from misdp.core.operators import CHAINED_HINT, ConstraintOperand
from misdp.errors import ChainedComparisonError, UnsupportedConstruct

if TYPE_CHECKING:
    from misdp.core.expressions import LinExpr
    from misdp.core.matrices import MatExpr

__all__ = ["ConstraintGroup", "ConstraintSense", "LinearConstraint", "PsdConstraint"]

type ConstraintSense = Literal["==", "<=", ">="]


class LinearConstraint(ConstraintOperand):
    """A scalar constraint ``expr <sense> 0`` with ``expr = lhs - rhs``.

    Created by comparing variables or expressions with ``==``, ``<=`` or ``>=``;
    add it to a model with [`Model.add_constraint`][misdp.Model.add_constraint].
    Using it as a truth value (for example in ``0 <= x <= 1``) raises
    [`ChainedComparisonError`][misdp.ChainedComparisonError].
    Operators other than ``==`` and ``!=`` (identity) raise a misdp error too
    (issue #103), e.g. ``(x <= 1) & (y <= 1)``.

    A number on the left is moved to the right by Python: ``5 <= x`` is stored as
    ``x - 5 >= 0``. A constraint without variables, such as ``(x - x) >= 1``, is
    accepted here; [`Model.compile`][misdp.Model.compile] drops it if it holds and
    raises
    [`InfeasibleConstantConstraintError`][misdp.InfeasibleConstantConstraintError]
    if not.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> x = m.add_var("x")
    >>> y = m.add_var("y")
    >>> c = 2 * x <= y + 1
    >>> c.sense, c.expr.constant
    ('<=', -1.0)
    >>> {var.name: coef for var, coef in c.expr.coefficients().items()}
    {'x': 2.0, 'y': -1.0}
    """

    __slots__ = ("_expr", "_sense")

    def __init__(self, expr: LinExpr, sense: ConstraintSense) -> None:
        # internal: created by the comparison operators with checked arguments
        self._expr = expr
        self._sense = sense

    @property
    def expr(self) -> LinExpr:
        """The expression ``lhs - rhs``."""
        return self._expr

    @property
    def sense(self) -> ConstraintSense:
        """``"=="``, ``"<="`` or ``">="``."""
        return self._sense

    def __repr__(self) -> str:
        """Return e.g. ``<LinearConstraint 2*x - y <= 1>``."""
        from misdp.core import display  # import cycle

        return f"<LinearConstraint {display.linear_text(self)}>"

    def __bool__(self) -> NoReturn:
        """Raise [`ChainedComparisonError`][misdp.ChainedComparisonError].

        Python calls ``bool()`` on the first comparison of ``0 <= x <= 1``, and in
        ``if``, ``and``, ``or``, ``not`` and ``x in [y]``.
        """
        text = f"{self._expr._describe()} {self._sense} 0"
        raise ChainedComparisonError(
            f"Constraint '{text}': a constraint has no truth value; this happens "
            "with a chained comparison such as 0 <= x <= 1 or when a constraint "
            "is used in if, and, or, not or 'in'.",
            element=text,
            hint=CHAINED_HINT,
        )


class PsdConstraint(ConstraintOperand):
    """A constraint ``expr`` is positive semidefinite.

    Created with ``>>`` or ``<<`` on matrix variables and matrix expressions;
    add it to a model with [`Model.add_constraint`][misdp.Model.add_constraint].
    ``A >> B`` and ``B << A`` both mean ``A - B`` is PSD. Using it as a truth
    value, or with an operator other than ``==`` and ``!=`` (identity), raises a
    misdp error (issue #103).

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> X = m.add_matrix_var(2, "X")
    >>> c = X >> 0
    >>> c.expr.size
    2
    """

    __slots__ = ("_expr",)

    def __init__(self, expr: MatExpr) -> None:
        # internal: created by the >> and << operators
        self._expr = expr

    @property
    def expr(self) -> MatExpr:
        """The matrix expression that must be PSD."""
        return self._expr

    def __repr__(self) -> str:
        """Return e.g. ``<PsdConstraint X >> 0>``."""
        from misdp.core import display  # import cycle

        return f"<PsdConstraint {display.psd_text(self)}>"

    def __bool__(self) -> NoReturn:
        """Raise [`UnsupportedConstruct`][misdp.UnsupportedConstruct] (issue #103).

        ``m.add_constraint(p and q)`` would otherwise add only ``q``.
        """
        from misdp.core import display  # import cycle
        from misdp.core.operators import _LOGICAL_HINT

        text = display.psd_text(self)
        raise UnsupportedConstruct(
            f"Constraint '{text}': a constraint has no truth value; this happens when "
            "a constraint is used in if, and, or or not.",
            element=text,
            hint=_LOGICAL_HINT,
        )


class ConstraintGroup:
    r"""Constraints added together by one ``Model.add_constraint`` call.

    A group keeps the name and the optional LaTeX source of the constraints, so
    exporters can print the group as one formula.
    [`Model.add_constraint`][misdp.Model.add_constraint] returns it; do not
    instantiate this class directly.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> X = m.add_matrix_var(2, "X")
    >>> group = m.add_constraint(X >> 0, name="psd", latex=r"X \succeq 0")
    >>> group.name, group.latex, len(group.members)
    ('psd', 'X \\succeq 0', 1)
    """

    __slots__ = ("_latex", "_members", "_name", "_positions")

    def __init__(
        self,
        name: str,
        latex: str | None,
        members: tuple[LinearConstraint | PsdConstraint, ...],
        positions: tuple[int, ...],
    ) -> None:
        # internal: created by Model.add_constraint; ``positions`` index
        # Model._constraints
        self._name = name
        self._latex = latex
        self._members = members
        self._positions = positions

    @property
    def name(self) -> str:
        """Name of the group.

        The ``name`` given to [`Model.add_constraint`][misdp.Model.add_constraint];
        without one, a default name (``group0``, ...) if ``latex`` was given, the
        constraint's name for a single constraint, and ``""`` otherwise.
        """
        return self._name

    @property
    def latex(self) -> str | None:
        """LaTeX source of the group, if given."""
        return self._latex

    @property
    def members(self) -> tuple[LinearConstraint | PsdConstraint, ...]:
        """The constraints of the group in the order they were added."""
        return self._members

    def __repr__(self) -> str:
        """Return e.g. ``<ConstraintGroup 'edge': 2 constraints>``.

        A group without a name shows ``(unnamed)`` instead of ``''``.
        """
        count = len(self._members)
        noun = "constraint" if count == 1 else "constraints"
        name = repr(self._name) if self._name else "(unnamed)"
        return f"<ConstraintGroup {name}: {count} {noun}>"
