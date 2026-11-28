"""Canonicalize a model into the intermediate representation.

``misdp.Model.compile`` calls ``canonicalize``. The function reads the
model's internal state; it is not a contract and may change with the core
classes.

Conventions:

- A linear constraint stores ``expr = lhs - rhs`` and becomes the row
  ``a·x + b ∈ K`` with ``a`` the coefficients and ``b`` the constant of
  ``expr``: ``==`` gives ``L=`` (``a·x + b = 0``), ``>=`` gives ``L+``
  (``a·x + b >= 0``) and ``<=`` gives ``L-`` (``a·x + b <= 0``). So
  ``x >= 5`` is coefficient 1, constant -5, cone ``L+``.
- Rows are stable-sorted by cone in the order ``L=``, ``L+``, ``L-``; group row
  indices refer to the sorted rows.
- A PSD constraint ``M ⪰ 0`` becomes ``sum_j x_j H_j + D ⪰ 0`` with the lower
  triangle of ``M`` split into variable parts (``h``) and constants (``d``).
- Zeros, including ``-0.0``, never reach the IR: zero coordinates are dropped
  and a ``-0.0`` constant or bound is stored as ``0.0``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from misdp.core.constraints import LinearConstraint, PsdConstraint
from misdp.core.variables import _warn
from misdp.errors import (
    EmptyModelError,
    InfeasibleConstantConstraintError,
    MisdpWarning,
    NumericsWarning,
    TrivialConstraintWarning,
)
from misdp.ir import (
    Cone,
    Group,
    LinearRow,
    MatrixVarInfo,
    ProblemIR,
    PsdBlock,
    VarInfo,
    VectorVarInfo,
)

if TYPE_CHECKING:
    from misdp.core.expressions import LinExpr
    from misdp.core.model import Model

__all__ = ["canonicalize"]

_CONES: dict[str, Cone] = {"==": "L=", ">=": "L+", "<=": "L-"}
_CONE_ORDER: dict[Cone, int] = {"L=": 0, "L+": 1, "L-": 2}

# NumericsWarning range (master 5.3). SCIP-SDP 4.4.0 sets numerics/feastol and
# the SDP solver's feasibility and gap tolerances to 1e-5 and keeps SCIP's
# numerics/epsilon of 1e-9, below which SCIP treats a value as zero. A nonzero
# below 1e-8 is one decade above that epsilon: its term stays below the 1e-5
# feasibility tolerance unless the variable exceeds 1e3, so it is most likely a
# rounding artefact. Above 1e8, a feasibility tolerance of 1e-5 asks for an
# accuracy of 1e-13 in a variable of size 1, which interior-point SDP solvers
# (relative accuracy about 1e-7 to 1e-8) cannot deliver. The thresholds are the
# ones documented on NumericsWarning (errors.py, a contract).
_SMALL = 1e-8
_LARGE = 1e8
# Constant-only linear constraints: a constant this close to satisfying the
# constraint counts as satisfied (float noise like 0.1 + 0.2 - 0.3). Absolute,
# like SCIP's numerics/epsilon and the integrality tolerance of the bounds.
_CONSTANT_TOL = 1e-9
# SCIP's numerics/epsilon. SCIP-SDP 4.4.0 drops every value with magnitude at most
# this while reading (reading/removesmallval, default TRUE; SCIP's EPSZ is
# |x| <= eps), so a PSD block whose coefficients are all that small has no
# variables left and is refused like a constant block (issue #83).
_SCIP_EPSILON = 1e-9
# Warnings list at most this many offending values or constraints.
_MAX_SHOWN = 3


def canonicalize(model: Model) -> ProblemIR:
    """Return the intermediate representation of ``model``.

    Parameters
    ----------
    model : Model
        The model to compile.

    Returns
    -------
    ProblemIR
        Rows grouped by cone, coordinates sorted, zeros dropped; the result
        passed ``ProblemIR.validate``.

    Raises
    ------
    EmptyModelError
        The model has no variables.
    InfeasibleConstantConstraintError
        A linear constraint without variables is false.
    """
    if not model._vars:
        # before the objective helper, so an empty model does not also warn
        raise EmptyModelError(
            f"Model '{model.name}': the model has no variables.",
            element=model.name,
            hint="Add variables with add_var, add_vars or add_matrix_var.",
        )
    builder = _Builder(model)
    builder.add_constraints()
    # every error has been raised by now; the warnings follow
    sense, objective, objective_const, has_objective = model._objective_for_ir()
    builder.check_objective(objective)
    builder.warn()
    ir = ProblemIR(
        name=model.name,
        sense=sense,
        variables=tuple(
            VarInfo(
                var.name,
                integer=var.vtype != "continuous",
                lb=_plain(var.lb),
                ub=_plain(var.ub),
            )
            for var in model._vars
        ),
        objective=objective,
        objective_const=_plain(objective_const),
        has_objective=has_objective,
        rows=tuple(row for _, row in builder.rows),
        psd=tuple(builder.psd),
        vector_vars=tuple(
            VectorVarInfo(v.name, v._first_var, v.labels) for v in model._vector_vars
        ),
        matrix_vars=tuple(
            MatrixVarInfo(X.name, X.size, X._first_var, X.labels)
            for X in model._matrix_vars
        ),
        groups=builder.groups(),
    )
    ir.validate()
    # The writer's own check of values SCIP-SDP reads as infinite (bounds, the
    # objective constant, coefficients; issue #85), with its exact text: to_cbf()
    # and write() compile and then write, and Python's default filter shows the same
    # warning from the same line once (the UI's worker drops repeats as well).
    from misdp.io.cbf_writer import _scip_infinity_message  # import cycle

    message = _scip_infinity_message(ir)
    if message is not None:
        _warn(message, NumericsWarning)
    return ir


class _Builder:
    """Collects rows, PSD blocks and diagnostics while reading the constraints."""

    def __init__(self, model: Model) -> None:
        self.model = model
        # (position in model._constraints, row); sorted by cone after reading
        self.rows: list[tuple[int, LinearRow]] = []
        self.psd: list[PsdBlock] = []
        # position in model._constraints -> PSD block index
        self.psd_index: dict[int, int] = {}
        self.trivial: list[str] = []
        # PSD constraints without variables, passed through (master 6, issue #42)
        self.constant_psd: list[str] = []
        # (name, largest magnitude) of blocks SCIP-SDP empties while reading (#83)
        self.tiny_psd: list[tuple[str, float]] = []
        self.extreme: list[str] = []
        self.extreme_count = 0

    def add_constraints(self) -> None:
        """Turn every constraint into a row or a PSD block; sort rows by cone."""
        model = self.model
        for position, (constraint, name) in enumerate(
            zip(model._constraints, model._constraint_names, strict=True)
        ):
            if isinstance(constraint, LinearConstraint):
                self._add_row(position, name, constraint)
            else:
                self._add_block(position, name, constraint)
        self.rows.sort(key=lambda item: _CONE_ORDER[item[1].cone])  # stable (D5)

    def _add_row(self, position: int, name: str, constraint: LinearConstraint) -> None:
        expr = constraint.expr
        cone = _CONES[constraint.sense]
        coeffs = _sorted_coeffs(expr)
        const = _plain(expr._const)
        if not coeffs:
            self._constant_row(name, constraint, const)
            return
        for var, coef in coeffs:
            if _extreme(coef):
                self._record(
                    f"coefficient of '{self._var(var)}' in constraint '{name}'", coef
                )
        if _extreme(const):
            self._record(f"constant of constraint '{name}'", const)
        self.rows.append((position, LinearRow(name, cone, coeffs, const)))

    def _constant_row(
        self, name: str, constraint: LinearConstraint, const: float
    ) -> None:
        """Master 6: false raises, true is dropped with a warning."""
        sense = constraint.sense
        holds = (
            abs(const) <= _CONSTANT_TOL
            if sense == "=="
            else const >= -_CONSTANT_TOL
            if sense == ">="
            else const <= _CONSTANT_TOL
        )
        if not holds:
            raise InfeasibleConstantConstraintError(
                f"Constraint '{name}': the constraint has no variables and is false "
                f"({_fmt(const)} {sense} 0).",
                element=name,
                hint="Check the data of this constraint; a constraint without "
                "variables must hold for the model to be feasible.",
            )
        self.trivial.append(name)

    def _add_block(self, position: int, name: str, constraint: PsdConstraint) -> None:
        """Split the lower triangle into ``h`` and ``d`` (no PSD check).

        A constraint without variables is passed through as a block with empty
        ``h`` (research group decision of 2026-11-11) and gets a warning, because
        SCIP-SDP 4.4.0 refuses to read such blocks (issue #42).
        """
        h: list[tuple[int, int, int, float]] = []
        d: list[tuple[int, int, float]] = []
        for (row, col), entry in constraint.expr._entries.items():
            for var, coef in entry._coef.items():
                if coef != 0.0:
                    h.append((var, row, col, coef))
                    if _extreme(coef):
                        self._record(
                            f"coefficient of '{self._var(var)}' at ({row}, {col}) "
                            f"in PSD constraint '{name}'",
                            coef,
                        )
            const = entry._const
            if const != 0.0:  # also drops -0.0
                d.append((row, col, const))
                if _extreme(const):
                    self._record(
                        f"constant at ({row}, {col}) in PSD constraint '{name}'", const
                    )
        h.sort()
        d.sort()
        if not h:
            self.constant_psd.append(name)
        else:
            largest = max(abs(coef) for _, _, _, coef in h)
            if largest <= _SCIP_EPSILON:
                self.tiny_psd.append((name, largest))
        self.psd_index[position] = len(self.psd)
        self.psd.append(PsdBlock(name, constraint.expr.size, tuple(h), tuple(d)))

    def check_objective(self, objective: tuple[tuple[int, float], ...]) -> None:
        """Check the objective coefficients for extreme magnitudes."""
        for var, coef in objective:
            if _extreme(coef):
                self._record(f"objective coefficient of '{self._var(var)}'", coef)

    def _var(self, index: int) -> str:
        return self.model._vars[index].name

    def _record(self, where: str, value: float) -> None:
        """Remember an extreme value for the ``NumericsWarning``."""
        self.extreme_count += 1
        if len(self.extreme) < _MAX_SHOWN:
            self.extreme.append(f"{where} is {_fmt_value(value)}")

    def warn(self) -> None:
        """Issue the collected warnings, at most one of each kind."""
        name = self.model.name
        if self.trivial:
            count = len(self.trivial)
            shown = ", ".join(f"'{n}'" for n in self.trivial[:_MAX_SHOWN])
            more = f" and {count - _MAX_SHOWN} more" if count > _MAX_SHOWN else ""
            noun = "constraint" if count == 1 else "constraints"
            _warn(
                f"Model '{name}': dropped {count} {noun} without variables that "
                f"always hold: {shown}{more}.",
                TrivialConstraintWarning,
            )
        for block in self.constant_psd:
            # one warning per block (master 6, issue #42); SCIP-SDP 4.4.0 reports
            # "SDP block ... has no nonzeros or only constant nonzeros" (reader_cbf.c)
            _warn(
                f"PSD constraint '{block}': the constraint has no variables. It is "
                "written unchanged and not checked, but SCIP-SDP 4.4.0 refuses to "
                "read PSD blocks without variables. Remove the constraint, or check "
                "its constant matrix yourself (e.g. numpy.linalg.eigvalsh).",
                MisdpWarning,
            )
        for block, largest in self.tiny_psd:
            _warn(
                f"PSD constraint '{block}': every variable coefficient has magnitude "
                f"at most 1e-09 (the largest is {_fmt_value(largest)}). SCIP-SDP "
                "4.4.0 drops such values when it reads the file, which leaves a PSD "
                "block without variables, and then refuses to read the file. Rescale "
                "the constraint, or remove it.",
                MisdpWarning,
            )
        if self.extreme_count:
            count = self.extreme_count
            hidden = count - len(self.extreme)
            tail = f"; and {hidden} more" if hidden else ""
            values = "value is" if count == 1 else "values are"
            _warn(
                f"Model '{name}': {count} {values} outside the range "
                "1e-08 <= |value| <= 1e+08 that SCIP-SDP handles reliably "
                f"(tolerance 1e-5): {'; '.join(self.extreme)}{tail}. Rescale "
                "variables or constraints.",
                NumericsWarning,
            )

    def groups(self) -> tuple[Group, ...]:
        """Return the IR groups, with row indices into the cone-sorted rows."""
        row_index = {position: k for k, (position, _) in enumerate(self.rows)}
        result: list[Group] = []
        for group in self.model._groups:
            positions = group._positions
            rows = sorted(row_index[p] for p in positions if p in row_index)
            psd = sorted(self.psd_index[p] for p in positions if p in self.psd_index)
            result.append(Group(group.name, group.latex, tuple(rows), tuple(psd)))
        return tuple(result)


def _extreme(value: float) -> bool:
    """Tell whether ``value`` is nonzero with magnitude outside [1e-8, 1e8]."""
    magnitude = abs(value)
    return magnitude != 0.0 and not _SMALL <= magnitude <= _LARGE


def _sorted_coeffs(expr: LinExpr) -> tuple[tuple[int, float], ...]:
    """Nonzero coefficients sorted by variable index (I2)."""
    return tuple(sorted((var, c) for var, c in expr._coef.items() if c != 0.0))


def _plain(value: float) -> float:
    """``value`` as a Python float with ``-0.0`` turned into ``0.0``."""
    return float(value) + 0.0


def _fmt(value: float) -> str:
    """Format a constant for messages: ``1`` instead of ``1.0``."""
    if math.isfinite(value) and value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return repr(value)


def _fmt_value(value: float) -> str:
    """Format a value for messages: ``1e+09`` when exact, all digits otherwise."""
    text = f"{value:g}"
    return text if float(text) == value else _fmt(value)
