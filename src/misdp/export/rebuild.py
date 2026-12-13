"""Rebuild a ``Model`` from a ``ProblemIR``.

Only the public API is used, so the rebuilt model behaves like one written by hand.

Two properties of ``Model.compile()`` decide how the model is rebuilt:

- Rows are stable-sorted by cone. The constraints are therefore added in an
  order that sorts back into the IR's row order: a topological order of the
  "units" (one group, or one ungrouped row or PSD block) under the precedence
  "row k comes before row k+1 of the same cone" (PSD blocks likewise).
- An ungrouped row or block is added with ``Model.add_constraint(c, name, group=False)``
  (issue #54), so it keeps its name without creating a group. Files without
  annotations name their rows ``r0, r1, ...``; they rebuild exactly.
"""

from __future__ import annotations

import graphlib
import heapq
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import misdp as ms
from misdp.compile.canonicalize import _CONSTANT_TOL, _MAX_SHOWN, _fmt
from misdp.errors import (
    InfeasibleConstantConstraintError,
    TrivialConstraintWarning,
)
from misdp.ir import Group, MatrixVarInfo, ProblemIR, VectorVarInfo

if TYPE_CHECKING:
    from misdp.core.constraints import LinearConstraint, PsdConstraint
    from misdp.core.expressions import LinExpr
    from misdp.core.model import Model
    from misdp.core.variables import Var

__all__ = ["ir_to_model"]

# master 5.2 naming rule for user-given names
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")  # use fullmatch

_PACKAGE_DIR = os.path.dirname(ms.__file__)

# A member of a unit: ("row", index into ir.rows) or ("psd", index into ir.psd).
_Member = tuple[str, int]


def ir_to_model(ir: ProblemIR) -> Model:
    """Return a new model whose ``compile()`` is equivalent to ``ir``.

    Variables are created in IR index order. Vector and matrix variables come
    back as ``VarVector`` and ``SymMatrixVar``, and groups come back as
    ``Model.add_constraint`` calls with their name and LaTeX.

    Parameters
    ----------
    ir : ProblemIR
        The problem, for example from ``misdp.read_cbf``.

    Returns
    -------
    Model
        ``model.compile().equivalent(ir, compare_names=True)`` holds, except for
        the dropped rows and the names listed under Notes.

    Raises
    ------
    InfeasibleConstantConstraintError
        A row has no variables and is false, for example ``1 == 0`` (as in
        ``Model.compile()``), so no model compiles to this IR.
    InvalidNameError
        A vector or matrix variable name, or a string label, is not allowed by the
        API; such IRs come only from foreign CBF annotations.

    Warns
    -----
    TrivialConstraintWarning
        Rows without variables that hold, such as ``0 == 0`` (CBLIB's
        ``expdesign_A_*`` files have them), are dropped, as ``Model.compile()``
        drops such constraints. One warning names their count.

    Notes
    -----
    The mathematical problem is always rebuilt exactly, except for the dropped
    rows above. A group keeps its other members, which are renumbered, and stays
    empty if all its members are dropped. Names are rebuilt differently in these
    cases:

    - A group whose members are not named ``name[0], name[1], ...`` (or, for a
      single member, ``name``) gets members with exactly these names. Of the
      models ``compile()`` sees, only ``Model.add_constraint(..., latex=...)`` without a
      name produces this case (group ``group0``, members ``c0, ...``).
    - A scalar variable, constraint or group name that is not a Python
      identifier is replaced by a default name.

    If no order of the groups reproduces the IR's row order, the rows come back
    in a different order within their cone.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model("demo")
    >>> X = m.add_matrix_var(2, "X", vtype="binary")
    >>> _ = m.add_constraint(X >> 0, name="psd")
    >>> m.optimize(ms.trace(X), sense="max")
    >>> ir = m.compile()
    >>> ir_to_model(ir).compile().equivalent(ir, compare_names=True)
    True
    """
    model = ms.Model(ir.name)
    variables = _add_variables(model, ir)
    rows = [_row_constraint(ir, k, variables) for k in range(len(ir.rows))]
    blocks = [_psd_constraint(ir, k, variables) for k in range(len(ir.psd))]
    for call in _add_calls(ir):
        constraints = [
            rows[k] if kind == "row" else blocks[k] for kind, k in call.members
        ]
        if call.form == "list":
            model.add_constraint(constraints, name=call.name, latex=call.latex)
        else:
            model.add_constraint(
                constraints[0],
                name=call.name,
                latex=call.latex,
                group=call.form == "single",
            )
    if ir.has_objective:
        objective = _linear(ir.objective, ir.objective_const, variables)
        model.optimize(objective, sense="max" if ir.sense == "MAX" else "min")
    return model


# -- variables -------------------------------------------------------------------------


def _variable_steps(ir: ProblemIR) -> list[VectorVarInfo | MatrixVarInfo | str]:
    """Return the variable creation calls in IR index order (shared with codegen).

    A step is a vector or matrix info, or the name of one scalar variable.
    """
    structures: dict[int, VectorVarInfo | MatrixVarInfo] = {}
    for vector_info in ir.vector_vars:
        structures[vector_info.first_var] = vector_info
    for matrix_info in ir.matrix_vars:
        structures[matrix_info.first_var] = matrix_info
    # container names too: add_vars(..., 'x0') fails if a scalar took 'x0'
    taken = {v.name for v in ir.variables} | {i.name for i in ir.vector_vars}
    taken |= {i.name for i in ir.matrix_vars}
    steps: list[VectorVarInfo | MatrixVarInfo | str] = []
    index = 0
    while index < len(ir.variables):
        info = structures.get(index)
        if isinstance(info, MatrixVarInfo):
            steps.append(info)
            index += info.size * (info.size + 1) // 2
        elif isinstance(info, VectorVarInfo) and info.labels:
            steps.append(info)
            index += len(info.labels)
        else:
            name = ir.variables[index].name
            if not _IDENTIFIER.fullmatch(name):
                # the default x{index} could be the name of a later variable
                name = f"x{index}"
                while name in taken:
                    name += "_"
                taken.add(name)
            steps.append(name)
            index += 1
    return steps


def _add_variables(model: Model, ir: ProblemIR) -> list[Var]:
    """Create the variables in IR index order; return them by index."""
    created: list[Var] = []
    for step in _variable_steps(ir):
        if isinstance(step, MatrixVarInfo):
            matrix = model.add_matrix_var(list(step.labels), step.name)
            # entries() follows the IR layout first_var + i*(i+1)//2 + j (D2)
            created.extend(var for _, _, var in matrix.entries())
        elif isinstance(step, VectorVarInfo):
            created.extend(model.add_vars(list(step.labels), step.name))
        else:
            created.append(model.add_var(step))
    for var, var_info in zip(created, ir.variables, strict=True):
        if (var.lb, var.ub) != (var_info.lb, var_info.ub):
            model.set_bounds(var, lb=var_info.lb, ub=var_info.ub)
        if var_info.integer:
            model.set_vtype(var, "integer")
    return created


# -- constraints ---------------------------------------------------------------------


def _linear(
    coeffs: tuple[tuple[int, float], ...], const: float, variables: list[Var]
) -> LinExpr | float:
    """Return ``sum(coef * x[var]) + const`` (just ``const`` without terms)."""
    if not coeffs:
        return const
    return ms.quicksum(coef * variables[var] for var, coef in coeffs) + const


def _row_constraint(ir: ProblemIR, k: int, variables: list[Var]) -> LinearConstraint:
    """Return the constraint ``a·x + b`` in cone (``>= 0`` is ``L+``)."""
    row = ir.rows[k]
    expr = ms.quicksum(coef * variables[var] for var, coef in row.coeffs) + row.const
    if row.cone == "L=":
        return expr == 0
    if row.cone == "L+":
        return expr >= 0
    return expr <= 0


def _psd_constraint(ir: ProblemIR, k: int, variables: list[Var]) -> PsdConstraint:
    """Return ``sum_j x_j H_j + D >> 0`` built entry by entry with ``ms.matrix``."""
    block = ir.psd[k]
    terms: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for var, row, col, value in block.h:
        terms.setdefault((row, col), []).append((var, value))
    constants = {(row, col): value for row, col, value in block.d}
    lower = [
        [
            _linear(tuple(terms.get((i, j), ())), constants.get((i, j), 0.0), variables)
            for j in range(i + 1)
        ]
        for i in range(block.size)
    ]
    # the same object at (i, j) and (j, i), as ms.matrix requires symmetry
    full = [
        [lower[max(i, j)][min(i, j)] for j in range(block.size)]
        for i in range(block.size)
    ]
    return ms.matrix(full) >> 0


# -- order and names ------------------------------------------------------------------


@dataclass
class _Unit:
    """Constraints added by one ``Model.add_constraint`` call."""

    group: Group | None
    members: list[_Member] = field(default_factory=list)


def _member_name(ir: ProblemIR, member: _Member) -> str:
    kind, k = member
    return ir.rows[k].name if kind == "row" else ir.psd[k].name


def _trivial_rows(ir: ProblemIR) -> list[int]:
    """Return the rows without variables that hold; raise if one is false.

    Master 6, with the tolerance and wording of ``Model.compile()``.
    """
    trivial: list[int] = []
    for k, row in enumerate(ir.rows):
        if row.coeffs:
            continue
        b = row.const
        if row.cone == "L=":
            holds, sense = abs(b) <= _CONSTANT_TOL, "=="
        elif row.cone == "L+":
            holds, sense = b >= -_CONSTANT_TOL, ">="
        else:
            holds, sense = b <= _CONSTANT_TOL, "<="
        if not holds:
            raise InfeasibleConstantConstraintError(
                f"Row '{row.name}': the row has no variables and is false "
                f"({_fmt(b)} {sense} 0), so no model compiles to this IR.",
                element=row.name,
                hint="Check the data of this row; a row without variables must hold "
                "for the problem to be feasible.",
            )
        trivial.append(k)
    if trivial:
        count = len(trivial)
        shown = ", ".join(f"'{ir.rows[k].name}'" for k in trivial[:_MAX_SHOWN])
        more = f" and {count - _MAX_SHOWN} more" if count > _MAX_SHOWN else ""
        noun = "constraint" if count == 1 else "constraints"
        warnings.warn(
            f"Model '{ir.name}': dropped {count} {noun} without variables that "
            f"always hold: {shown}{more}.",
            TrivialConstraintWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),  # point at the user's call
        )
    return trivial


def _ordered_units(
    ir: ProblemIR, dropped: frozenset[_Member] = frozenset()
) -> list[_Unit]:
    """Return the units in an order whose cone-sorted rows match the IR.

    Members in ``dropped`` are left out; a group can end up without members.
    """
    units: list[_Unit] = []
    owner: dict[_Member, int] = {}
    for group in ir.groups:
        members = [("row", k) for k in group.rows] + [("psd", k) for k in group.psd]
        kept = [m for m in members if m not in dropped]
        units.append(_Unit(group, _numbered_order(ir, group, kept)))
    grouped = {member for unit in units for member in unit.members} | dropped
    for kind, count in (("row", len(ir.rows)), ("psd", len(ir.psd))):
        for k in range(count):
            if (kind, k) not in grouped:
                units.append(_Unit(None, [(kind, k)]))
    for u, unit in enumerate(units):
        for member in unit.members:
            owner[member] = u

    graph: dict[int, set[int]] = {u: set() for u in range(len(units))}

    def chain(members: list[_Member]) -> None:
        for before, after in zip(members, members[1:], strict=False):
            if owner[before] != owner[after]:
                graph[owner[after]].add(owner[before])

    for cone in ("L=", "L+", "L-"):
        rows = [("row", k) for k, row in enumerate(ir.rows) if row.cone == cone]
        chain([member for member in rows if member not in dropped])
    chain([("psd", k) for k in range(len(ir.psd))])
    try:
        # Kahn's algorithm, smallest ready unit first: groups in IR order, then
        # ungrouped rows and blocks in IR order (static_order() interleaves them)
        sorter = graphlib.TopologicalSorter(graph)
        sorter.prepare()
        ready = list(sorter.get_ready())
        heapq.heapify(ready)
        order: list[int] = []
        while ready:
            u = heapq.heappop(ready)
            order.append(u)
            sorter.done(u)
            for v in sorter.get_ready():
                heapq.heappush(ready, v)
    except graphlib.CycleError:
        order = list(range(len(units)))  # rows keep their cone, not their order
    return [units[u] for u in order]


def _numbered_order(
    ir: ProblemIR, group: Group, members: list[_Member]
) -> list[_Member]:
    """Order members by ``k`` if they are named ``name[0], name[1], ...``."""
    position = {_member_name(ir, m): m for m in members}
    numbered = [position.get(f"{group.name}[{k}]") for k in range(len(members))]
    if all(m is not None for m in numbered):
        return [m for m in numbered if m is not None]
    # dropped rows (#150) leave gaps: keep the order of the numbers that are left
    index = {f"{group.name}[{k}]": k for k in range(len(group.rows) + len(group.psd))}
    if all(_member_name(ir, m) in index for m in members):
        return sorted(members, key=lambda m: index[_member_name(ir, m)])
    return members


@dataclass
class _Names:
    """Constraint and group names in use; IR names are reserved for their owners."""

    reserved: set[str]
    used: set[str] = field(default_factory=set)
    # where the search for a fresh name per prefix stopped: names are only added,
    # so every number below it is taken; from 0 each time, K names cost K**2 (#322)
    start: dict[str, int] = field(default_factory=dict)

    @classmethod
    def reserve(cls, ir: ProblemIR) -> _Names:
        names = {r.name for r in ir.rows} | {b.name for b in ir.psd}
        return cls(names | {g.name for g in ir.groups})

    def explicit(self, wanted: str, prefix: str) -> str:
        """Return ``wanted`` if it can be passed as a name, else a fresh name."""
        if _IDENTIFIER.fullmatch(wanted) and wanted not in self.used:
            return wanted
        k = self.start.get(prefix, 0)
        while f"{prefix}{k}" in self.used or f"{prefix}{k}" in self.reserved:
            k += 1
        self.start[prefix] = k
        return f"{prefix}{k}"


@dataclass
class _Call:
    """One ``Model.add_constraint`` call (shared with codegen).

    ``form`` is ``"ungrouped"`` (one constraint, ``group=False``), ``"single"``
    (one constraint, its own group) or ``"list"`` (members ``name[k]``).
    """

    form: Literal["ungrouped", "single", "list"]
    members: list[_Member]
    name: str
    latex: str | None = None


def _add_calls(ir: ProblemIR) -> list[_Call]:
    """Return the ``add_constraint`` calls, ordered and named to rebuild ``ir``."""
    names = _Names.reserve(ir)
    calls = []
    dropped = frozenset(("row", k) for k in _trivial_rows(ir))
    for unit in _ordered_units(ir, dropped):
        group = unit.group
        if group is None:
            prefix = "c" if unit.members[0][0] == "row" else "psd"
            name = names.explicit(_member_name(ir, unit.members[0]), prefix)
            names.used.add(name)
            calls.append(_Call("ungrouped", unit.members, name))
            continue
        name = names.explicit(group.name, "group")
        if len(unit.members) == 1 and _member_name(ir, unit.members[0]) == group.name:
            names.used.add(name)
            calls.append(_Call("single", unit.members, name, group.latex))
        else:
            count = len(unit.members)
            names.used.update([name, *(f"{name}[{k}]" for k in range(count))])
            calls.append(_Call("list", unit.members, name, group.latex))
    return calls
