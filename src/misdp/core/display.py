"""Readable text for models, variables, expressions and constraints.

``Model.summary`` and the ``__repr__`` methods of the public classes use the
helpers here. Every listing is capped, so a model with thousands of constraints
still prints a screenful: long expressions show their first terms
(``_MAX_TERMS_SHOWN`` in ``misdp.core.expressions``), and long lists show
their first entries plus a count of the rest.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from misdp.core.constraints import LinearConstraint, PsdConstraint
from misdp.core.expressions import LinExpr, _fmt_number

if TYPE_CHECKING:
    from collections.abc import Sequence

    from misdp.core.matrices import MatExpr, SymMatrixVar
    from misdp.core.model import Model
    from misdp.core.variables import Var, VarVector

# At most this many constraints (or groups), variables (or vector and matrix
# variables) and PSD block sizes are listed; the rest is counted.
_MAX_LISTED = 10
# At most this many members are listed per constraint group (like the default
# ``max_rows_per_group`` of ``Model.to_latex``).
_MAX_GROUP_MEMBERS = 3
# The one-line headline (and so ``repr(model)``) shows this many PSD sizes.
_MAX_HEADLINE_SIZES = 3
# Matrix expressions up to this size are printed entry by entry if that text
# is not longer than _MAX_LITERAL_CHARS.
_MAX_LITERAL_SIZE = 3
_MAX_LITERAL_CHARS = 100
# Cone of the IR row for each sense (master 5.1: a·x + b in K).
_CONES = {"==": "L=", ">=": "L+", "<=": "L-"}


def _times(n: int) -> str:
    """Return ``3×3``."""
    return f"{n}\N{MULTIPLICATION SIGN}{n}"


def _plural(count: int, noun: str) -> str:
    """Return ``1 variable`` or ``2 variables``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _capped(items: Sequence[str], limit: int, more: str) -> list[str]:
    """Return the first ``limit`` items plus ``... (N more <more>)`` if needed."""
    if len(items) <= limit:
        return list(items)
    return [*items[:limit], f"... ({len(items) - limit} more {more})"]


def bounds_text(name: str, lb: float, ub: float) -> str:
    """Return ``0 <= x <= 5``, ``x >= 0`` or ``x == 2`` (at least one is finite)."""
    if lb == ub:
        return f"{name} == {_fmt_number(lb)}"
    if math.isinf(ub):
        return f"{name} >= {_fmt_number(lb)}"
    if math.isinf(lb):
        return f"{name} <= {_fmt_number(ub)}"
    return f"{_fmt_number(lb)} <= {name} <= {_fmt_number(ub)}"


def _kind_text(variables: Sequence[Var], name: str) -> str:
    """Return the shared type and bounds, e.g. ``binary`` or ``integer, y >= 0``."""
    vtypes = {v.vtype for v in variables}
    bounds = {(v.lb, v.ub) for v in variables}
    if len(vtypes) > 1:
        return "mixed types"
    vtype = vtypes.pop()
    if len(bounds) > 1:
        return f"{vtype}, mixed bounds"
    lb, ub = bounds.pop()
    if (vtype == "binary" and (lb, ub) == (0.0, 1.0)) or (
        math.isinf(lb) and math.isinf(ub)
    ):
        return vtype
    return f"{vtype}, {bounds_text(name, lb, ub)}"


def var_text(var: Var) -> str:
    """Return e.g. ``x: integer, 0 <= x <= 5``."""
    return f"{var.name}: {_kind_text([var], var.name)}"


def linear_text(constraint: LinearConstraint) -> str:
    """Return ``2*x - y <= 1``: variables left, constant right."""
    expr = constraint.expr
    terms = LinExpr(expr._model, expr._coef, 0.0)._describe()
    rhs = -expr.constant + 0.0  # + 0.0 turns -0.0 into 0.0
    return f"{terms} {constraint.sense} {_fmt_number(rhs)}"


def matrix_text(expr: MatExpr) -> str:
    """Return ``X``, ``[[y1, 1.5], [1.5, y2]]`` or ``10×10 matrix expression``."""
    text = expr._text
    if text is not None and text.endswith(" - 0"):  # X >> 0 is stored as X - 0
        text = text[:-4]
    if text is not None and text.isidentifier():  # a matrix variable
        return text
    n = expr.size
    if n <= _MAX_LITERAL_SIZE:
        rows = []
        for i in range(n):
            cells = []
            for j in range(n):
                entry = expr._entries.get((i, j) if i >= j else (j, i))
                cells.append("0" if entry is None else entry._describe())
            rows.append("[" + ", ".join(cells) + "]")
        literal = "[" + ", ".join(rows) + "]"
        if len(literal) <= _MAX_LITERAL_CHARS:
            return literal
    if text is not None:
        return text
    return f"{_times(n)} matrix expression"


def psd_text(constraint: PsdConstraint) -> str:
    """Return ``X >> 0``."""
    return f"{matrix_text(constraint.expr)} >> 0"


def constraint_text(constraint: LinearConstraint | PsdConstraint) -> str:
    """Return the text of a linear or PSD constraint."""
    if isinstance(constraint, LinearConstraint):
        return linear_text(constraint)
    return psd_text(constraint)


def key_figures(model: Model) -> dict[str, Any]:
    """Return the figures of ``ProblemIR.summary()`` without compiling.

    Constant linear constraints count here although ``Model.compile`` drops
    the ones that always hold.
    """
    rows_by_cone = {"L=": 0, "L+": 0, "L-": 0}
    psd_blocks = []
    for constraint in model._constraints:
        if isinstance(constraint, LinearConstraint):
            rows_by_cone[_CONES[constraint.sense]] += 1
        else:
            psd_blocks.append(constraint.expr.size)
    variables = model._vars
    return {
        "name": model.name,
        "sense": model._sense if model._objective is not None else "MIN",
        "variables": len(variables),
        "integer_variables": sum(v.vtype != "continuous" for v in variables),
        "rows_by_cone": rows_by_cone,
        "bound_rows": sum(math.isfinite(v.lb) + math.isfinite(v.ub) for v in variables),
        "psd_blocks": psd_blocks,
        "has_objective": model._objective is not None,
    }


def headline(model: Model) -> str:
    """Return the one-line description, e.g. ``Model 'm': 6 variables, ...``."""
    variables = model._vars
    integer = sum(v.vtype != "continuous" for v in variables)
    sizes = [c.expr.size for c in model._constraints if isinstance(c, PsdConstraint)]
    n_linear = len(model._constraints) - len(sizes)
    parts = [
        _plural(len(variables), "variable")
        + (f" ({integer} integer)" if integer else ""),
        _plural(n_linear, "linear constraint"),
    ]
    psd = _plural(len(sizes), "PSD constraint")
    if sizes:
        shown = [_times(n) for n in sizes[:_MAX_HEADLINE_SIZES]]
        if len(sizes) > _MAX_HEADLINE_SIZES:
            shown.append("...")
        psd += " (" + ", ".join(shown) + ")"
    parts.append(psd)
    if model._objective is None:
        parts.append("no objective")
    else:
        parts.append("maximize" if model._sense == "MAX" else "minimize")
    return f"Model {model.name!r}: " + ", ".join(parts)


def _constraint_lines(model: Model) -> list[str]:
    """Return the ungrouped constraints and the groups (with members) in order."""
    group_of = {p: g for g in model._groups for p in g._positions}
    names = model._constraint_names
    entries: list[tuple[list[str], int]] = []  # (lines, number of constraints)
    seen: set[int] = set()
    for position, constraint in enumerate(model._constraints):
        group = group_of.get(position)
        # a single named constraint is a group of one under the same name
        if group is None or names[position] == group.name:
            entries.append(([f"{names[position]}: {constraint_text(constraint)}"], 1))
        elif id(group) not in seen:
            seen.add(id(group))
            header = f"{group.name}: {group.latex}" if group.latex else f"{group.name}:"
            members = [
                f"{names[p]}: {constraint_text(model._constraints[p])}"
                for p in group._positions
            ]
            listed = _capped(members, _MAX_GROUP_MEMBERS, "constraints")
            lines = [header, *(f"  {line}" for line in listed)]
            entries.append((lines, len(members)))
    shown = entries[:_MAX_LISTED]
    result = [line for lines, _ in shown for line in lines]
    rest = len(model._constraints) - sum(count for _, count in shown)
    if rest:
        result.append(f"... ({rest} more constraints)")
    return result


def vector_text(vector: VarVector) -> str:
    """Return e.g. ``y: vector of 3, integer, y >= 0``."""
    members = list(vector)
    kind = _kind_text(members, vector.name)
    return f"{vector.name}: vector of {len(members)}, {kind}"


def _matrix_members(matrix: SymMatrixVar) -> list[Var]:
    """Return the variables of the lower triangle of ``matrix``."""
    n = matrix.size
    first = matrix._first_var
    return matrix._model._vars[first : first + n * (n + 1) // 2]


def matrix_var_text(matrix: SymMatrixVar) -> str:
    """Return e.g. ``X: symmetric 3×3 matrix, binary``."""
    kind = _kind_text(_matrix_members(matrix), matrix.name)
    return f"{matrix.name}: symmetric {_times(matrix.size)} matrix, {kind}"


def _variable_lines(model: Model) -> list[str]:
    """Return one line per vector, matrix or single scalar variable, in order."""
    first_line: dict[int, str] = {}  # index of the first entry -> line
    covered: set[int] = set()
    for vector in model._vector_vars:
        first_line[vector._first_var] = vector_text(vector)
        covered.update(var.index for var in vector)
    for matrix in model._matrix_vars:
        first_line[matrix._first_var] = matrix_var_text(matrix)
        covered.update(var.index for var in _matrix_members(matrix))
    lines = []
    for var in model._vars:
        if var.index in first_line:
            lines.append(first_line[var.index])
        elif var.index not in covered:
            lines.append(var_text(var))
    return _capped(lines, _MAX_LISTED, "variables")


def summary(model: Model) -> str:
    """Return the text of ``Model.summary``."""
    lines = [headline(model)]
    if model._objective is not None:
        sense = "maximize" if model._sense == "MAX" else "minimize"
        lines += [sense, f"  {model._objective._describe()}"]
    if model._constraints:
        lines.append("subject to")
        lines += [f"  {line}" for line in _constraint_lines(model)]
    if model._vars:
        lines.append("variables")
        lines += [f"  {line}" for line in _variable_lines(model)]
    figures = key_figures(model)
    cones = ", ".join(f"{c} {n}" for c, n in figures["rows_by_cone"].items())
    sizes = _capped([str(n) for n in figures["psd_blocks"]], _MAX_LISTED, "blocks")
    lines.append("key figures")
    for key, value in figures.items():
        if key == "rows_by_cone":
            value = cones
        elif key == "psd_blocks":
            value = "[" + ", ".join(sizes) + "]"
        lines.append(f"  {key}: {value}")
    return "\n".join(lines)
