"""The ``Model`` class, entry point of the modeling API."""

from __future__ import annotations

import math
import os
import pathlib
from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal

import numpy as np

from misdp.core import display
from misdp.core.constraints import ConstraintGroup, LinearConstraint, PsdConstraint
from misdp.core.expressions import LinExpr, _number
from misdp.core.matrices import MatExpr, SymMatrixVar
from misdp.core.variables import (
    Var,
    VarVector,
    _check_bound,
    _check_name,
    _check_vtype,
    _effective_bounds,
    _normalize_index,
    _rounding_message,
    _warn,
)
from misdp.errors import (
    BoundsRoundedWarning,
    DimensionError,
    InvalidNameError,
    ModelMismatchError,
    NoObjectiveWarning,
    ObjectiveReplacedWarning,
    UnsupportedConstruct,
)

if TYPE_CHECKING:
    from misdp.core.variables import Index, VType
    from misdp.ir import Label, ProblemIR

__all__ = ["Model"]

_ADD_HINT = (
    "Pass a comparison such as x + y <= 1 or X >> 0, or a list or generator of them."
)
# m.add_constraint(1 == 1), m.add_constraint(x == "a") or m.add_constraint(v == "a")
# for a VarVector v: Python evaluates the comparison itself and add_constraint() only
# sees True or False
_BOOL_HINT = (
    "Python evaluated the comparison to True or False before misdp saw it: at least "
    "one side must be a variable or an expression (not only numbers), and the other "
    "side a number, variable or expression. Compare vectors entry by entry."
)


class Model:
    """A mixed-integer semidefinite program.

    Parameters
    ----------
    name : str, default "model"
        Name of the model; it becomes the model name in the CBF annotations.
        Any string is allowed; anything else raises ``InvalidNameError``.

    Examples
    --------
    >>> import misdp as ms
    >>> E = [(0, 1), (1, 2)]
    >>> m = ms.Model("stable_set")
    >>> X = m.add_matrix_var(3, vtype="binary", name="X")
    >>> group = m.add_constraint(X >> 0, name="psd")
    >>> group = m.add_constraint((X[u, v] == 0 for u, v in E), name="edge")
    >>> m.optimize(ms.trace(X), sense="max")
    >>> cbf = m.to_cbf(annotate=False)
    """

    _name: str  # set through the name property, which checks it

    def __init__(self, name: str = "model") -> None:
        self.name = name
        self._vars: list[Var] = []
        self._vector_vars: list[VarVector] = []
        self._matrix_vars: list[SymMatrixVar] = []
        # every used variable name -> what uses it ("variable", "vector variable", ...)
        self._names: dict[str, str] = {}
        # the next k to try for an unnamed add_var(): every x{k} below it, from
        # len(self._vars) on, is taken, so no call scans the same names again
        self._next_var_default = 0
        self._unnamed_vectors = 0
        self._unnamed_matrices = 0
        # constraints in the order they were added, with their names (a constraint
        # object added twice appears twice, under two names)
        self._constraints: list[LinearConstraint | PsdConstraint] = []
        self._constraint_names: list[str] = []
        # every used constraint or group name -> what uses it
        self._cnames: dict[str, str] = {}
        self._unnamed_linear = 0
        self._unnamed_psd = 0
        self._unnamed_groups = 0
        # groups that go into the IR (created when add_constraint() got a name or latex)
        self._groups: list[ConstraintGroup] = []
        self._objective: LinExpr | None = None
        self._sense: Literal["MIN", "MAX"] = "MIN"

    @property
    def name(self) -> str:
        """Name of the model, any string; it becomes the model name in the CBF file."""
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        # compile() would raise IRValidationError much later (#277)
        if not isinstance(name, str):
            raise InvalidNameError(
                f"Model name {name!r}: names must be strings.",
                hint='Pass a str, for example ms.Model("knapsack").',
            )
        self._name = str.__str__(name)  # the text itself, as for variables (#164)

    # -- variables -----------------------------------------------------------

    def add_var(
        self,
        name: str | None = None,
        *,
        vtype: VType = "continuous",
        lb: float = -math.inf,
        ub: float = math.inf,
    ) -> Var:
        """Add a scalar variable.

        Parameters
        ----------
        name : str, optional
            Identifier-like name; defaults to ``x{index}`` (or the next free
            ``x{k}`` if the user already took that name).
        vtype : {"continuous", "integer", "binary"}, default "continuous"
            Variable type.
        lb, ub : float, default -inf, inf
            Bounds.

        Returns
        -------
        Var
            The new variable.

        Raises
        ------
        InvalidNameError, DuplicateNameError
            ``name`` is not an identifier or already used.
        InvalidVTypeError, InvalidBoundsError
            Unknown ``vtype``; ``lb > ub``; binary bounds outside [0, 1].

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> x = m.add_var("x", lb=0)
        >>> b = m.add_var("b", vtype="binary")
        >>> (b.lb, b.ub)
        (0.0, 1.0)
        """
        kind = "Variable"
        k: int | None = None
        if name is None:
            start = max(len(self._vars), self._next_var_default)
            name, k = self._default_name("x", start)
        name = _check_name(kind, name, self._names)
        vtype, new_lb, new_ub = self._checked_bounds(kind, name, vtype, lb, ub)
        var = Var(self, len(self._vars), name, vtype, new_lb, new_ub)
        self._vars.append(var)
        self._names[name] = "variable"
        if k is not None:  # only after success: a failed call leaves x{k} free
            self._next_var_default = k + 1
        return var

    def add_vars(
        self,
        index: Index,
        name: str | None = None,
        *,
        vtype: VType = "continuous",
        lb: float = -math.inf,
        ub: float = math.inf,
    ) -> VarVector:
        """Add a vector of scalar variables, one per label of ``index``.

        Parameters
        ----------
        index : int or iterable of int or str
            Labels; an ``int`` ``n`` means labels ``0..n-1``.
        name : str, optional
            Identifier-like name; defaults to the first free ``v{k}``.
        vtype : {"continuous", "integer", "binary"}, default "continuous"
            Type of every entry.
        lb, ub : float, default -inf, inf
            Bounds of every entry.

        Returns
        -------
        VarVector
            The new vector variable; entries are named ``name[label]``.

        Raises
        ------
        DimensionError
            ``index`` is ``0``, negative or empty.
        InvalidNameError, DuplicateNameError
            Invalid or used name; labels that are not int or str (e.g. tuples),
            repeated labels.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> y = m.add_vars(["a", "b", "c"], "y", lb=0)
        >>> y["b"].name
        'y[b]'
        """
        kind = "Vector variable"
        auto = name is None
        if name is None:
            name, counter = self._default_name("v", self._unnamed_vectors)
        name = _check_name(kind, name, self._names)
        labels = _normalize_index(kind, name, index)
        vtype, new_lb, new_ub = self._checked_bounds(kind, name, vtype, lb, ub)
        if auto:
            self._unnamed_vectors = counter + 1
        first = len(self._vars)
        self._vars.extend(
            Var(self, first + k, f"{name}[{label}]", vtype, new_lb, new_ub)
            for k, label in enumerate(labels)
        )
        vector = VarVector(self, name, first, labels)
        self._vector_vars.append(vector)
        self._names[name] = "vector variable"
        return vector

    def add_matrix_var(
        self,
        index: Index,
        name: str | None = None,
        *,
        vtype: VType = "continuous",
        lb: float = -math.inf,
        ub: float = math.inf,
    ) -> SymMatrixVar:
        """Add a symmetric matrix variable with one scalar per lower-triangle entry.

        Parameters
        ----------
        index : int or iterable of int or str
            Row (and column) labels; an ``int`` ``n`` means labels ``0..n-1``.
        name : str, optional
            Identifier-like name; defaults to the first free ``X{k}``.
        vtype : {"continuous", "integer", "binary"}, default "continuous"
            Type of every entry.
        lb, ub : float, default -inf, inf
            Bounds of every entry.

        Returns
        -------
        SymMatrixVar
            The new matrix variable. Entry ``(i, j)``, ``i >= j``, is named
            ``name[label_i,label_j]``; entries are created in row-major
            lower-triangle order, and ``X[a, b]`` is ``X[b, a]``.

        Raises
        ------
        DimensionError
            ``index`` is ``0``, negative or empty.
        InvalidNameError, DuplicateNameError
            Invalid or used name; labels that are not int or str (e.g. tuples),
            repeated labels.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> X = m.add_matrix_var(3, "X", vtype="binary")
        >>> X[0, 2] is X[2, 0]
        True
        >>> nodes = ["a", "b", "c"]
        >>> Y = m.add_matrix_var(nodes, "Y")
        >>> Y["a", "c"].name
        'Y[c,a]'
        """
        kind = "Matrix variable"
        auto = name is None
        if name is None:
            name, counter = self._default_name("X", self._unnamed_matrices)
        name = _check_name(kind, name, self._names)
        labels = _normalize_index(kind, name, index)
        vtype, new_lb, new_ub = self._checked_bounds(kind, name, vtype, lb, ub)
        if auto:
            self._unnamed_matrices = counter + 1
        first = len(self._vars)
        self._vars.extend(
            Var(self, first + k, entry, vtype, new_lb, new_ub)
            for k, entry in enumerate(_entry_names(name, labels))
        )
        matrix = SymMatrixVar(self, name, first, labels)
        self._matrix_vars.append(matrix)
        self._names[name] = "matrix variable"
        return matrix

    def set_vtype(
        self, variables: Var | VarVector | SymMatrixVar | Iterable[Var], vtype: VType
    ) -> None:
        """Change the type of one or more variables.

        Parameters
        ----------
        variables : Var, VarVector, SymMatrixVar or iterable of Var
            Variables of this model; a container means all its entries.
        vtype : {"continuous", "integer", "binary"}
            New type. The current bounds are kept and then adjusted as in
            [`add_var`][misdp.Model.add_var]: ``"binary"`` intersects them with
            [0, 1], and ``"integer"`` rounds fractional bounds inward. Changing a binary
            variable back to ``"continuous"`` keeps the bounds [0, 1].

        Notes
        -----
        Either every variable is changed or, on an error, none.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> X = m.add_matrix_var(2, "X")
        >>> m.set_vtype(X.diagonal(), "integer")
        >>> X[1, 1].vtype
        'integer'
        """
        self._update(variables, "set_vtype", vtype=vtype, lb=None, ub=None)

    def set_bounds(
        self,
        variables: Var | VarVector | SymMatrixVar | Iterable[Var],
        lb: float | None = None,
        ub: float | None = None,
    ) -> None:
        """Change the bounds of one or more variables.

        Parameters
        ----------
        variables : Var, VarVector, SymMatrixVar or iterable of Var
            Variables of this model; a container means all its entries.
        lb, ub : float, optional
            New bounds; ``None`` keeps the current bound. The rules of
            [`add_var`][misdp.Model.add_var] for binary and integer variables apply.

        Notes
        -----
        Either every variable is changed or, on an error, none.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> x = m.add_var("x")
        >>> m.set_bounds(x, lb=0)
        >>> (x.lb, x.ub)
        (0.0, inf)
        """
        self._update(variables, "set_bounds", vtype=None, lb=lb, ub=ub)

    # -- variable helpers -------------------------------------------------------

    def _default_name(
        self, prefix: str, start: int, taken: dict[str, str] | None = None
    ) -> tuple[str, int]:
        """Return the first free name ``{prefix}{k}`` with ``k >= start``, and ``k``.

        Names the user already took are skipped, so an unnamed ``add_*`` call never
        fails because of a default name (review of #31). ``taken`` defaults to the
        variable names.
        """
        if taken is None:
            taken = self._names
        k = start
        while f"{prefix}{k}" in taken:
            k += 1
        return f"{prefix}{k}", k

    def _checked_bounds(
        self, kind: str, name: str, vtype: object, lb: object, ub: object
    ) -> tuple[VType, float, float]:
        """Check type and bounds of a new variable or container; warn on rounding."""
        checked = _check_vtype(kind, name, vtype)
        old = (
            _check_bound(kind, name, "lower", lb),
            _check_bound(kind, name, "upper", ub),
        )
        new_lb, new_ub, rounded = _effective_bounds(kind, name, checked, *old)
        if rounded:
            _warn(
                _rounding_message(kind, name, old, (new_lb, new_ub)),
                BoundsRoundedWarning,
            )
        return checked, new_lb, new_ub

    def _own_vars(self, variables: object, what: str) -> list[Var]:
        """Return ``variables`` as a list of this model's variables; raise otherwise."""
        if isinstance(variables, Var):
            items: Iterable[object] = [variables]
        elif isinstance(variables, SymMatrixVar):
            items = [var for _, _, var in variables.entries()]
        elif isinstance(variables, Iterable) and not isinstance(variables, str):
            items = variables
        else:
            items = [variables]
        result = []
        for item in items:
            if not isinstance(item, Var):
                raise UnsupportedConstruct(
                    f"Model '{self.name}': {what} expects variables, got "
                    f"{type(item).__name__}.",
                    element=self.name,
                    hint="Pass a Var, a VarVector, a SymMatrixVar or a list of Var.",
                )
            if item._model is not self:
                raise ModelMismatchError(
                    f"Variable '{item.name}': belongs to model '{item._model.name}', "
                    f"not to model '{self.name}'.",
                    element=item.name,
                )
            result.append(item)
        return result

    def _update(
        self,
        variables: object,
        what: Literal["set_vtype", "set_bounds"],
        *,
        vtype: object,
        lb: object,
        ub: object,
    ) -> None:
        """Shared implementation of ``set_vtype`` and ``set_bounds``.

        All variables are checked, and a rounding warning is issued, before any
        of them changes.
        """
        targets = self._own_vars(variables, what)
        if not targets:
            # nothing to change, but invalid arguments are still errors
            kind, name = "Model", self.name
            if what == "set_vtype":
                _check_vtype(kind, name, vtype)
            for which, value in (("lower", lb), ("upper", ub)):
                if value is not None:
                    _check_bound(kind, name, which, value)
            return
        kind = "Variable"
        changes: list[tuple[Var, VType, float, float]] = []
        rounded: list[tuple[Var, tuple[float, float], tuple[float, float]]] = []
        for var in targets:
            new_vtype = (
                _check_vtype(kind, var.name, vtype)
                if what == "set_vtype"
                else var.vtype
            )
            old = (
                var.lb if lb is None else _check_bound(kind, var.name, "lower", lb),
                var.ub if ub is None else _check_bound(kind, var.name, "upper", ub),
            )
            new_lb, new_ub, was_rounded = _effective_bounds(
                kind, var.name, new_vtype, *old
            )
            changes.append((var, new_vtype, new_lb, new_ub))
            if was_rounded:
                rounded.append((var, old, (new_lb, new_ub)))
        if rounded:
            var, old, new = rounded[0]
            message = _rounding_message(kind, var.name, old, new)
            if len(rounded) > 1:
                message += f" Bounds of {len(rounded) - 1} more variables were rounded."
            _warn(message, BoundsRoundedWarning)
        # after the warning: escalated to an error, it leaves every variable unchanged
        for var, new_vtype, new_lb, new_ub in changes:
            var._vtype, var._lb, var._ub = new_vtype, new_lb, new_ub

    # -- constraints and objective ---------------------------------------------

    def add_constraint(
        self,
        constraint: LinearConstraint
        | PsdConstraint
        | Iterable[LinearConstraint | PsdConstraint],
        name: str | None = None,
        *,
        latex: str | None = None,
        group: bool = True,
    ) -> ConstraintGroup:
        """Add one constraint or an iterable of constraints.

        Parameters
        ----------
        constraint : LinearConstraint, PsdConstraint or iterable of them
            The constraint(s); a generator works.
        name : str, optional
            Name of a single constraint, or the group name for an iterable
            (members are then called ``name[0]``, ``name[1]``, ...).
        latex : str, optional
            LaTeX source of the constraint(s), used by the exporters.
        group : bool, default True
            ``False`` names a single constraint without creating an IR group
            (issue #54). The return value then holds that one constraint.

        Returns
        -------
        ConstraintGroup
            The added constraints. It also goes into the IR (and the CBF
            annotations) as a group when ``name`` or ``latex`` is given and
            ``group`` is true.

        Raises
        ------
        InvalidNameError, DuplicateNameError
            ``name`` is not an identifier or already names a constraint or group.
        ModelMismatchError
            A constraint uses variables of another model.
        UnsupportedConstruct
            ``constraint`` is not a constraint or an iterable of constraints,
            ``latex`` is not a string, or ``group=False`` comes with an iterable
            or with ``latex``.

        Notes
        -----
        Default names: ``c0, c1, ...`` for linear constraints, ``psd0, psd1, ...``
        for PSD constraints, ``group0, ...`` for a group with ``latex`` but no
        ``name``; names the user already took are skipped. Constraint and group
        names share one namespace, except that a single named constraint and its
        group have the same name. The iterable is read completely and checked
        before the model changes, so a failed call adds nothing.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> X = m.add_matrix_var(3, "X", vtype="binary")
        >>> group = m.add_constraint(X >> 0, name="psd")
        >>> group.name
        'psd'
        """
        if latex is not None and not isinstance(latex, str):
            raise UnsupportedConstruct(
                f"Model '{self.name}': latex must be a string, got "
                f"{type(latex).__name__}.",
                element=self.name,
            )
        single_types = LinearConstraint | PsdConstraint
        if not group and (
            latex is not None or not isinstance(constraint, single_types)
        ):
            raise UnsupportedConstruct(
                f"Model '{self.name}': group=False needs a single constraint and no "
                "latex.",
                element=self.name,
                hint="Drop group=False to add a group of constraints or LaTeX.",
            )
        if name is not None:
            name = _check_name("Constraint", name, self._cnames)
        members: tuple[LinearConstraint | PsdConstraint, ...]
        if isinstance(constraint, LinearConstraint | PsdConstraint):
            single, members = True, (constraint,)
        else:
            single, members = False, self._constraint_items(constraint, name)
        for k, member in enumerate(members):
            self._check_constraint_model(member, name, None if single else k)

        # all checks passed: change the model
        member_names: list[str] = []
        for member in members:
            if name is not None and not single:
                member_names.append(f"{name}[{len(member_names)}]")
            elif name is not None:
                member_names.append(name)
            elif isinstance(member, LinearConstraint):
                default, k = self._default_name("c", self._unnamed_linear, self._cnames)
                self._unnamed_linear = k + 1
                member_names.append(default)
            else:
                default, k = self._default_name("psd", self._unnamed_psd, self._cnames)
                self._unnamed_psd = k + 1
                member_names.append(default)
            kind = "linear" if isinstance(member, LinearConstraint) else "PSD"
            self._cnames[member_names[-1]] = f"{kind} constraint"
        start = len(self._constraints)
        positions = tuple(range(start, start + len(members)))
        self._constraints.extend(members)
        self._constraint_names.extend(member_names)

        if group and (name is not None or latex is not None):
            if name is None:
                name, k = self._default_name(
                    "group", self._unnamed_groups, self._cnames
                )
                self._unnamed_groups = k + 1
            # a single named constraint already holds its group's name
            self._cnames.setdefault(name, "constraint group")
            new_group = ConstraintGroup(name, latex, members, positions)
            self._groups.append(new_group)
            return new_group
        return ConstraintGroup(
            member_names[0] if single else "", None, members, positions
        )

    def _constraint_items(
        self, constraint: object, name: str | None
    ) -> tuple[LinearConstraint | PsdConstraint, ...]:
        """Return the constraints of an iterable for ``add_constraint``; raise else."""
        where = f"Constraint group '{name}'" if name else f"Model '{self.name}'"
        element = name or self.name
        not_iterable = str | bytes | Var | VarVector | LinExpr | MatExpr | SymMatrixVar
        if isinstance(constraint, not_iterable) or not isinstance(constraint, Iterable):
            raise UnsupportedConstruct(
                f"{where}: add_constraint() expects a constraint or an iterable of "
                f"constraints, got {type(constraint).__name__}.",
                element=element,
                hint=_BOOL_HINT
                if isinstance(constraint, bool | np.bool_)
                else _ADD_HINT,
            )
        items: tuple[object, ...] = tuple(constraint)
        for k, item in enumerate(items):
            if not isinstance(item, LinearConstraint | PsdConstraint):
                raise UnsupportedConstruct(
                    f"{where}: item {k} has type {type(item).__name__}, not a "
                    "constraint.",
                    element=element,
                    hint=_ADD_HINT,
                )
        return items  # type: ignore[return-value]  # every item was checked

    def _check_constraint_model(
        self,
        constraint: LinearConstraint | PsdConstraint,
        name: str | None,
        k: int | None,
    ) -> None:
        """Raise ``ModelMismatchError`` if ``constraint`` uses another model."""
        other = constraint.expr._model
        if other is None or other is self:
            return
        if name is None:
            what = "the constraint" if k is None else f"item {k}"
            message = (
                f"Model '{self.name}': {what} uses variables of model '{other.name}'."
            )
            element = self.name
        else:
            element = name if k is None else f"{name}[{k}]"
            message = (
                f"Constraint '{element}': uses variables of model '{other.name}', "
                f"not of model '{self.name}'."
            )
        raise ModelMismatchError(
            message,
            element=element,
            hint="Add each constraint to the model whose variables it uses.",
        )

    def optimize(
        self, expr: LinExpr | Var | float, sense: Literal["min", "max"] = "min"
    ) -> None:
        """Set the objective to minimize or maximize ``expr``.

        A second call replaces an earlier objective.

        Parameters
        ----------
        expr : LinExpr, Var or number
            A linear expression of this model's variables. A number gives a
            constant objective; ``m.optimize(0)`` marks a pure feasibility
            problem without the warning of [`compile`][misdp.Model.compile].
        sense : {"min", "max"}, default "min"
            Minimize or maximize ``expr``.

        Raises
        ------
        DimensionError
            ``expr`` is a matrix or a vector (use ``ms.trace``, ``ms.inner``,
            ``y.sum()`` or ``a @ y``).
        ModelMismatchError
            ``expr`` uses variables of another model.
        NonFiniteCoefficientError
            ``expr`` is inf or nan.
        UnsupportedConstruct
            ``expr`` is a constraint, a bool or another unsupported type, or
            ``sense`` is not ``"min"`` or ``"max"``.

        Warns
        -----
        ObjectiveReplacedWarning
            An objective was already set; the new one replaces it.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> x = m.add_var("x", lb=0)
        >>> m.optimize(2 * x + 1)
        >>> m2 = ms.Model()
        >>> X = m2.add_matrix_var(2, "X", vtype="binary")
        >>> m2.optimize(X[0, 0] + X[1, 1], sense="max")
        """
        if not isinstance(sense, str) or sense not in ("min", "max"):
            raise UnsupportedConstruct(
                f"Model '{self.name}': invalid objective sense {sense!r}.",
                element=self.name,
                hint="Use sense='min' or sense='max'.",
            )
        self._set_objective(expr, "MIN" if sense == "min" else "MAX")

    def _set_objective(self, expr: object, sense: Literal["MIN", "MAX"]) -> None:
        """Check ``expr``, warn if it replaces an objective, then store it."""
        objective = self._objective_expr(expr)
        if self._objective is not None:
            _warn(
                f"Model '{self.name}': the objective "
                f"'{_objective_text(sense, objective)}' replaces the earlier "
                f"objective '{_objective_text(self._sense, self._objective)}'.",
                ObjectiveReplacedWarning,
            )
        self._objective = objective
        self._sense = sense

    def _objective_expr(self, expr: object) -> LinExpr:
        """Return ``expr`` as a ``LinExpr`` of this model; raise for anything else."""
        kind, name = "Model", self.name
        if isinstance(expr, Var):
            expr = expr._expr()
        if isinstance(expr, LinExpr):
            if expr._model is not None and expr._model is not self:
                raise ModelMismatchError(
                    f"{kind} '{name}': the objective '{expr._describe()}' uses "
                    f"variables of model '{expr._model.name}'.",
                    element=name,
                    hint="Build the objective from the variables of this model.",
                )
            return expr
        if isinstance(expr, SymMatrixVar | MatExpr | VarVector):
            if isinstance(expr, VarVector):
                what = f"the vector variable '{expr.name}'"
            elif isinstance(expr, SymMatrixVar):
                what = f"the matrix variable '{expr.name}'"
            else:
                what = "a matrix expression"
            raise DimensionError(
                f"{kind} '{name}': the objective must be a scalar expression, got "
                f"{what}.",
                element=name,
                hint="Reduce it to a scalar, e.g. ms.trace(X) or ms.inner(C, X) for "
                "a matrix, y.sum() or c @ y for a vector.",
            )
        if isinstance(expr, LinearConstraint | PsdConstraint):
            raise UnsupportedConstruct(
                f"{kind} '{name}': the objective is a constraint, not an expression.",
                element=name,
                hint="Pass an expression such as x + 2 * y; add constraints with "
                "m.add_constraint(...).",
            )
        value = _number(expr)  # rejects bool; raises for inf and nan
        if value is None:
            raise UnsupportedConstruct(
                f"{kind} '{name}': the objective has type {type(expr).__name__}.",
                element=name,
                hint="Pass a variable, a linear expression or a number; sum terms "
                "with ms.quicksum(...).",
            )
        return LinExpr(None, {}, value)

    def _objective_for_ir(
        self,
    ) -> tuple[Literal["MIN", "MAX"], tuple[tuple[int, float], ...], float, bool]:
        """Return ``(sense, objective, objective_const, has_objective)`` for the IR.

        Used by the canonicalizer. Without an objective it issues
        ``NoObjectiveWarning`` and returns ``("MIN", (), 0.0, False)``, which the
        CBF writer turns into ``OBJSENSE MIN``.
        """
        if self._objective is None:
            _warn(
                f"Model '{self.name}': no objective was set; it is written as a "
                "feasibility problem (OBJSENSE MIN, zero objective). Call "
                "optimize(...), or optimize(0) to mark a feasibility problem "
                "explicitly.",
                NoObjectiveWarning,
            )
            return "MIN", (), 0.0, False
        objective = self._objective
        # LinExpr keeps nonzero, finite Python floats (I1, I2); sort by index
        coeffs = tuple(sorted(objective._coef.items()))
        return self._sense, coeffs, objective._const, True

    # -- inspection ----------------------------------------------------------

    @property
    def variables(self) -> tuple[Var, ...]:
        """All scalar variables in creation order (matrix entries included).

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> X = m.add_matrix_var(2, "X")
        >>> [v.name for v in m.variables]
        ['X[0,0]', 'X[1,0]', 'X[1,1]']
        """
        return tuple(self._vars)

    @property
    def constraints(self) -> tuple[LinearConstraint | PsdConstraint, ...]:
        """All constraints in the order they were added.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> x = m.add_var("x")
        >>> _ = m.add_constraint([x >= 0, x <= 1], name="box")
        >>> m.constraints
        (<LinearConstraint x >= 0>, <LinearConstraint x <= 1>)
        """
        return tuple(self._constraints)

    def summary(self) -> str:
        """Return a readable description of the model.

        The first line is ``repr()`` without the angle brackets. Then follow
        the objective, the constraints (groups with their LaTeX and first
        members), the variables and the key figures of
        [`ProblemIR.summary`][misdp.ir.ProblemIR.summary], computed without compiling.
        Long listings show their first entries and count the rest.

        Returns
        -------
        str
            Several lines, no trailing newline.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model("lp")
        >>> x = m.add_var("x", lb=0)
        >>> _ = m.add_constraint(2 * x <= 3, name="cap")
        >>> m.optimize(x, sense="max")
        >>> print(m.summary())
        Model 'lp': 1 variable, 1 linear constraint, 0 PSD constraints, maximize
        maximize
          x
        subject to
          cap: 2*x <= 3
        variables
          x: continuous, x >= 0
        key figures
          name: lp
          sense: MAX
          variables: 1
          integer_variables: 0
          rows_by_cone: L= 0, L+ 0, L- 1
          bound_rows: 1
          psd_blocks: []
          has_objective: True
        """
        return display.summary(self)

    def __repr__(self) -> str:
        """Return e.g. ``<Model 'lp': 1 variable, 1 linear constraint, ...>``."""
        return f"<{display.headline(self)}>"

    def compile(self) -> ProblemIR:
        """Validate the model and return its intermediate representation.

        Returns
        -------
        ProblemIR
            The canonical form that every exporter reads; it passes
            [`ProblemIR.validate`][misdp.ir.ProblemIR.validate]. Compiling the same
            model twice gives equal IRs.

        Raises
        ------
        EmptyModelError
            The model has no variables.
        InfeasibleConstantConstraintError
            A linear constraint without variables is false, e.g. ``0 == 1``.

        Warns
        -----
        NoObjectiveWarning
            No objective was set.
        TrivialConstraintWarning
            Linear constraints without variables that are always true were
            dropped.
        MisdpWarning
            Once per PSD constraint without variables: it is written unchanged,
            but SCIP-SDP 4.4.0 refuses to read such blocks (issue #42). Also once
            per PSD constraint whose variable coefficients all have magnitude at
            most 1e-9: SCIP-SDP 4.4.0 drops them while reading and then refuses
            the block in the same way (issue #83).
        NumericsWarning
            A coefficient or constant has magnitude above 1e8 or a nonzero
            magnitude below 1e-8. Variable bounds and the objective constant are
            checked only from magnitude 1e20 on (``ub=1e9`` is often meant as a
            big-M bound): SCIP-SDP 4.4.0 reads such values as infinite and
            refuses the file, or reports a meaningless objective value. This
            second warning has the text of the CBF writer's, so
            [`to_cbf`][misdp.Model.to_cbf] and [`write`][misdp.Model.write] show it
            once (issue #85).

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model("beispiel_a")
        >>> y1 = m.add_var("y1", vtype="integer")
        >>> y2 = m.add_var("y2", vtype="integer")
        >>> group = m.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0)
        >>> m.optimize(y1 + y2)
        >>> ir = m.compile()
        >>> ir.psd[0].d
        ((1, 0, 1.5),)
        """
        from misdp.compile.canonicalize import canonicalize  # avoids an import cycle

        return canonicalize(self)

    # -- delegating methods (final, written by WP0) ------------------------------

    def to_cbf(self, *, annotate: bool = True) -> str:
        """Return the model as CBF version 2 text.

        Parameters
        ----------
        annotate : bool, default True
            Write the ``# misdp-`` annotation comments (names, structure, groups).

        Returns
        -------
        str
            The CBF file content.

        Raises
        ------
        EmptyModelError
            The model has no variables (from ``compile``).
        InfeasibleConstantConstraintError
            A linear constraint without variables is false (from ``compile``).
        UnsupportedConstruct
            The file would hold more variables, constraint rows (bound rows
            included) or lower-triangle PSD block entries than ``read_cbf`` reads
            (10**6 each), so misdp could not read it back.

        Examples
        --------
        >>> import misdp as ms
        >>> m = ms.Model()
        >>> x = m.add_var("x", vtype="integer")
        >>> m.optimize(x)
        >>> print(m.to_cbf(annotate=False).splitlines()[:5])
        ['VER', '2', '', 'OBJSENSE', 'MIN']
        """
        from misdp.io.cbf_writer import write_cbf_string

        return write_cbf_string(self.compile(), annotate=annotate)

    def write(
        self, path: str | os.PathLike[str], *, annotate: bool = True
    ) -> pathlib.Path:
        """Write the model to a CBF version 2 file.

        Parameters
        ----------
        path : str or path-like
            Target file.
        annotate : bool, default True
            Write the ``# misdp-`` annotation comments.

        Returns
        -------
        pathlib.Path
            The path that was written.

        Raises
        ------
        EmptyModelError
            The model has no variables (from ``compile``).
        InfeasibleConstantConstraintError
            A linear constraint without variables is false (from ``compile``).
        UnsupportedConstruct
            The file would hold more variables, constraint rows (bound rows
            included) or lower-triangle PSD block entries than ``read_cbf`` reads
            (10**6 each), so misdp could not read it back.
        OSError
            The file cannot be written. The subclass (e.g. ``FileNotFoundError``) and
            ``errno`` are kept; the message names the path.
        """
        from misdp.io.cbf_writer import write_cbf_file

        return write_cbf_file(self.compile(), path, annotate=annotate)

    def to_latex(self, *, standalone: bool = False, max_rows_per_group: int = 3) -> str:
        """Return the model as LaTeX.

        Parameters
        ----------
        standalone : bool, default False
            Return a complete document instead of a formula block.
        max_rows_per_group : int, default 3
            Groups without LaTeX source show at most this many rows.

        Returns
        -------
        str
            LaTeX source.
        """
        from misdp.export.latex import to_latex

        return to_latex(
            self.compile(),
            standalone=standalone,
            max_rows_per_group=max_rows_per_group,
        )

    def to_python(self) -> str:
        """Return Python code that rebuilds this model with the misdp API.

        Returns
        -------
        str
            Python source code.
        """
        from misdp.export.codegen import to_python

        return to_python(self.compile())

    @classmethod
    def from_ir(cls, ir: ProblemIR) -> Model:
        """Build a model from an intermediate representation.

        Parameters
        ----------
        ir : ProblemIR
            The problem, e.g. from [`misdp.read_cbf`][misdp.read_cbf].

        Returns
        -------
        Model
            A new model whose ``compile()`` is equivalent to ``ir``.
        """
        from misdp.export.rebuild import ir_to_model

        return ir_to_model(ir)

    @classmethod
    def read(cls, path: str | os.PathLike[str], *, trust_latex: bool = False) -> Model:
        """Read a CBF file into a new model.

        Parameters
        ----------
        path : str or path-like
            The CBF file.
        trust_latex : bool, default False
            Keep the LaTeX of constraint groups from the file; see
            [`read_cbf`][misdp.read_cbf]. Pass ``True`` only for files you
            trust.

        Returns
        -------
        Model
            The model; names and groups are restored from annotations if present.
        """
        from misdp.io.cbf_reader import read_cbf

        # Path(): read_cbf treats a plain str as CBF text unless the file exists
        # or ends with ".cbf"; Model.read always means a file
        return cls.from_ir(read_cbf(pathlib.Path(path), trust_latex=trust_latex))


def _objective_text(sense: Literal["MIN", "MAX"], expr: LinExpr) -> str:
    """Describe an objective for messages, e.g. ``minimize x + 1``."""
    verb = "minimize" if sense == "MIN" else "maximize"
    return f"{verb} {expr._describe()}"


def _entry_names(name: str, labels: tuple[Label, ...]) -> Iterable[str]:
    """Names of the lower-triangle entries in row-major order."""
    for i, label_i in enumerate(labels):
        for label_j in labels[: i + 1]:
            yield f"{name}[{label_i},{label_j}]"
