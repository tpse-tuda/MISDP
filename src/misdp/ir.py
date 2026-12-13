"""Intermediate representation (IR) of an MISDP.

The IR is the fixed interface between all packages of misdp.
The canonicalizer produces it, the CBF reader produces it, and every exporter
(CBF writer, LaTeX, Python code generator, model rebuild) only reads it.

All classes are frozen dataclasses that hold tuples, so an IR never changes after
it is built. The IR describes the problem in dual form:

    min/max  sum_j c_j x_j + c_0
    s.t.     a_i . x + b_i  in  K_i            for every row i, K_i in {L=, L+, L-}
             sum_j x_j H_kj + D_k  is PSD      for every PSD block k
             lb_j <= x_j <= ub_j,  x_j integer where requested

Matrices of PSD blocks are symmetric; only the lower triangle (``row >= col``)
is stored. Vector and matrix variables, constraint groups and all names are
metadata for back-translation; they do not change the mathematical problem.

Examples
--------
>>> from misdp.ir import ProblemIR, PsdBlock, VarInfo
>>> ir = ProblemIR(
...     name="beispiel_a",
...     sense="MIN",
...     variables=(VarInfo("y1", integer=True), VarInfo("y2", integer=True)),
...     objective=((0, 1.0), (1, 1.0)),
...     psd=(PsdBlock("psd0", 2, h=((0, 0, 0, 1.0), (1, 1, 1, 1.0)),
...                   d=((1, 0, 1.5),)),),
... )
>>> ir.validate()
>>> ir.summary()["psd_blocks"]
[2]
>>> ProblemIR.from_dict(ir.to_dict()) == ir
True
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeGuard

from misdp.errors import IRValidationError

__all__ = [
    "Cone",
    "Group",
    "Label",
    "LinearRow",
    "MatrixVarInfo",
    "ProblemIR",
    "PsdBlock",
    "Sense",
    "VarInfo",
    "VectorVarInfo",
]

Cone = Literal["L=", "L+", "L-"]
Sense = Literal["MIN", "MAX"]
Label = int | str

# Cones in the order rows must appear in (invariant I10, design decision D5).
_CONE_ORDER: dict[str, int] = {"L=": 0, "L+": 1, "L-": 2}
_CONES: dict[str, Cone] = {"L=": "L=", "L+": "L+", "L-": "L-"}
_SENSES: dict[str, Sense] = {"MIN": "MIN", "MAX": "MAX"}
# I9: the largest PSD block size n with n(n+1)/2 <= 10**6 lower-triangle entries, the
# cap of the CBF reader (_MAX_SCALARS), so every file it reads is valid (#319)
_MAX_PSD_SIZE = 1413

# Version of the dictionary format of ProblemIR.to_dict().
_DICT_VERSION = 1

# diff() stops after this many lines; equivalent() stops after the first one.
_DIFF_LIMIT = 100


# ---------------------------------------------------------------------------
# Data classes (contract, master plan section 5.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VarInfo:
    """A scalar variable.

    Parameters
    ----------
    name : str
        Unique variable name, e.g. ``"y1"`` or ``"X[2,1]"``.
    integer : bool, optional
        Whether the variable must take integer values. Binary variables are
        integer variables with bounds 0 and 1.
    lb, ub : float, optional
        Lower and upper bound; ``-inf`` and ``inf`` mean unbounded.
    """

    name: str
    integer: bool = False
    lb: float = -math.inf
    ub: float = math.inf


@dataclass(frozen=True, slots=True)
class LinearRow:
    """A scalar constraint ``sum(coef * x[var]) + const in cone``.

    Parameters
    ----------
    name : str
        Unique row name.
    cone : {"L=", "L+", "L-"}
        ``L=`` means ``= 0``, ``L+`` means ``>= 0``, ``L-`` means ``<= 0``.
    coeffs : tuple of (int, float)
        ``(variable index, coefficient)`` pairs, sorted by index, nonzero.
    const : float, optional
        Constant term.
    """

    name: str
    cone: Cone
    coeffs: tuple[tuple[int, float], ...]
    const: float = 0.0


@dataclass(frozen=True, slots=True)
class PsdBlock:
    """A PSD constraint ``sum_j x[j] * H_j + D`` is PSD (one CBF ``PSDCON`` entry).

    Only lower-triangle entries (``row >= col``) are stored.

    Parameters
    ----------
    name : str
        Unique block name.
    size : int
        Matrix dimension, at least 1.
    h : tuple of (int, int, int, float)
        ``(var, row, col, value)`` entries of the matrices ``H_j``, sorted by
        ``(var, row, col)``.
    d : tuple of (int, int, float), optional
        ``(row, col, value)`` entries of the constant matrix ``D``, sorted by
        ``(row, col)``.
    """

    name: str
    size: int
    h: tuple[tuple[int, int, int, float], ...]
    d: tuple[tuple[int, int, float], ...] = ()


@dataclass(frozen=True, slots=True)
class VectorVarInfo:
    """A vector variable: consecutive scalar variables with labels.

    Parameters
    ----------
    name : str
        Name of the vector; entries are named ``name[label]``.
    first_var : int
        Index of the first entry; the entries are ``first_var`` to
        ``first_var + len(labels) - 1``.
    labels : tuple of int or str
        One label per entry.
    """

    name: str
    first_var: int
    labels: tuple[Label, ...]


@dataclass(frozen=True, slots=True)
class MatrixVarInfo:
    """A symmetric matrix variable: one scalar variable per lower-triangle entry.

    Parameters
    ----------
    name : str
        Name of the matrix; entries are named ``name[label_i,label_j]``, i >= j.
    size : int
        Matrix dimension, at least 1.
    first_var : int
        Entry ``(i, j)``, ``i >= j``, is variable ``first_var + i*(i+1)//2 + j``.
    labels : tuple of int or str
        Row (and column) labels; ``len(labels) == size``.
    """

    name: str
    size: int
    first_var: int
    labels: tuple[Label, ...]


@dataclass(frozen=True, slots=True)
class Group:
    """A named group of constraints, created by one ``Model.add_constraint`` call.

    Parameters
    ----------
    name : str
        Unique group name.
    latex : str or None
        LaTeX formula of the group as the user wrote it, if any.
    rows : tuple of int
        Indices into ``ProblemIR.rows``.
    psd : tuple of int
        Indices into ``ProblemIR.psd``.
    """

    name: str
    latex: str | None
    rows: tuple[int, ...]
    psd: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ProblemIR:
    """A complete MISDP in dual form; the contract between all packages.

    Parameters
    ----------
    name : str
        Model name.
    sense : {"MIN", "MAX"}
        Objective sense.
    variables : tuple of VarInfo
        Scalar variables; position = variable index.
    objective : tuple of (int, float), optional
        Objective coefficients, sorted by variable index, nonzero.
    objective_const : float, optional
        Constant term of the objective.
    has_objective : bool, optional
        ``False`` for a feasibility problem.
    rows : tuple of LinearRow, optional
        Scalar constraints, grouped by cone in the order ``L=``, ``L+``, ``L-``.
    psd : tuple of PsdBlock, optional
        PSD constraints.
    vector_vars, matrix_vars : tuple, optional
        Structure of vector and matrix variables (metadata).
    groups : tuple of Group, optional
        Constraint groups (metadata).

    Notes
    -----
    Building a ``ProblemIR`` does not check it; call
    [`validate`][misdp.ir.ProblemIR.validate].
    """

    name: str
    sense: Sense
    variables: tuple[VarInfo, ...]
    objective: tuple[tuple[int, float], ...] = ()
    objective_const: float = 0.0
    has_objective: bool = True
    rows: tuple[LinearRow, ...] = ()
    psd: tuple[PsdBlock, ...] = ()
    vector_vars: tuple[VectorVarInfo, ...] = ()
    matrix_vars: tuple[MatrixVarInfo, ...] = ()
    groups: tuple[Group, ...] = ()

    def validate(self) -> None:
        """Check that the IR is well formed.

        The invariants are: variable indices are in range (I1); objective and row
        coefficients are sorted by variable, unique, nonzero and finite, and the
        objective and row constants are finite (I2); PSD entries are sorted,
        unique, nonzero, finite and in the lower triangle (I3); bounds are valid,
        and finite bounds of integer variables are integral (I4); names are unique
        within each kind, and no vector or matrix variable has the name of a
        variable (I5); vector and matrix variables cover disjoint index ranges with
        matching entry names (I6); group indices are valid and each row or block is
        in at most one group (I7); a feasibility problem has no objective data
        (I8); PSD blocks and matrix variables have size at least 1, and a PSD block
        at most 1413, the largest that the CBF reader accepts (I9); rows are
        grouped by cone in the order ``L=``, ``L+``, ``L-`` (I10).

        All problems are collected before raising. Each problem starts with the
        invariant it violates (``"I3: ..."``), or with ``"Types: ..."`` when a
        field has the wrong type.

        Raises
        ------
        IRValidationError
            If at least one invariant is violated; ``problems`` lists all of them.
        """
        problems = _validation_problems(self)
        if problems:
            raise IRValidationError(problems)

    def equivalent(
        self,
        other: ProblemIR,
        *,
        tol: float = 1e-9,
        match_by: Literal["index", "name"] = "index",
        ignore_row_order: bool = False,
        compare_names: bool = False,
    ) -> bool:
        """Return whether two IRs describe the same problem.

        Both IRs should be valid (see [`validate`][misdp.ir.ProblemIR.validate]).

        Parameters
        ----------
        other : ProblemIR
            The IR to compare with.
        tol : float, optional
            Floats ``a`` and ``b`` are equal if
            ``abs(a - b) <= tol * max(1, abs(a), abs(b))``.
        match_by : {"index", "name"}, optional
            ``"index"`` pairs variables by position. ``"name"`` pairs them by name,
            for models that create the same variables in a different order.
        ignore_row_order : bool, optional
            Compare the rows of each cone and the PSD blocks as multisets, with
            the same tolerance as the ordered comparison. Matching is greedy.
        compare_names : bool, optional
            Also compare the model name, row and block names, variable names
            (with ``match_by="index"``), vector and matrix variables, and groups.
            Without it only the mathematical problem is compared: sense,
            objective, variable types and bounds, rows and PSD blocks. The
            sense is ignored when neither IR has an objective.

        Returns
        -------
        bool
            ``True`` if no difference was found.
        """
        options = _CompareOptions(tol, match_by, ignore_row_order, compare_names)
        return not _differences(self, other, options, limit=1)

    def diff(
        self,
        other: ProblemIR,
        *,
        tol: float = 1e-9,
        match_by: Literal["index", "name"] = "index",
        ignore_row_order: bool = False,
        compare_names: bool = False,
    ) -> list[str]:
        """Describe the differences between two IRs, one line each.

        Takes the same options as
        [`equivalent`][misdp.ir.ProblemIR.equivalent], and returns an empty list exactly
        when it returns ``True``. Meant for test failure messages; at most about
        100 lines are returned.

        Returns
        -------
        list of str
            Human-readable differences; ``self`` is called "self", ``other`` is
            called "other".
        """
        options = _CompareOptions(tol, match_by, ignore_row_order, compare_names)
        return _differences(self, other, options, limit=_DIFF_LIMIT)

    def summary(self) -> dict[str, Any]:
        """Return key figures of the problem.

        The IR must be valid; on an invalid one (for example an int bound beyond
        the float range) it may raise a plain ``OverflowError``. Call ``validate``
        first for an IR that was not built by misdp.

        Returns
        -------
        dict
            Keys ``name``, ``sense``, ``variables`` (count), ``integer_variables``
            (count), ``rows_by_cone`` (``{"L=": n, "L+": n, "L-": n}``, IR rows
            only), ``bound_rows`` (rows the CBF writer adds for finite bounds),
            ``psd_blocks`` (list of block sizes) and ``has_objective``.
        """
        rows_by_cone = {cone: 0 for cone in _CONES}
        for row in self.rows:
            rows_by_cone[row.cone] += 1
        bound_rows = sum(
            math.isfinite(v.lb) + math.isfinite(v.ub) for v in self.variables
        )
        return {
            "name": self.name,
            "sense": self.sense,
            "variables": len(self.variables),
            "integer_variables": sum(1 for v in self.variables if v.integer),
            "rows_by_cone": rows_by_cone,
            "bound_rows": bound_rows,
            "psd_blocks": [block.size for block in self.psd],
            "has_objective": self.has_objective,
        }

    def to_dict(self) -> dict[str, Any]:
        """Convert the IR to a JSON-safe dictionary.

        The IR must be valid, as for ``summary``: call ``validate`` first for an IR
        that was not built by misdp.

        Tuples become lists. Infinite and NaN floats become the strings
        ``"inf"``, ``"-inf"`` and ``"nan"``, so the result passes
        ``json.dumps(..., allow_nan=False)``. The key ``ir_version`` (currently
        1) identifies the format.

        Returns
        -------
        dict
            Input for [`from_dict`][misdp.ir.ProblemIR.from_dict].
        """
        f = _encode_float
        return {
            "ir_version": _DICT_VERSION,
            "name": self.name,
            "sense": self.sense,
            "has_objective": self.has_objective,
            "variables": [
                {"name": v.name, "integer": v.integer, "lb": f(v.lb), "ub": f(v.ub)}
                for v in self.variables
            ],
            "objective": [[var, f(coef)] for var, coef in self.objective],
            "objective_const": f(self.objective_const),
            "rows": [
                {
                    "name": r.name,
                    "cone": r.cone,
                    "coeffs": [[var, f(coef)] for var, coef in r.coeffs],
                    "const": f(r.const),
                }
                for r in self.rows
            ],
            "psd": [
                {
                    "name": b.name,
                    "size": b.size,
                    "h": [[var, i, j, f(val)] for var, i, j, val in b.h],
                    "d": [[i, j, f(val)] for i, j, val in b.d],
                }
                for b in self.psd
            ],
            "vector_vars": [
                {"name": v.name, "first_var": v.first_var, "labels": list(v.labels)}
                for v in self.vector_vars
            ],
            "matrix_vars": [
                {
                    "name": m.name,
                    "size": m.size,
                    "first_var": m.first_var,
                    "labels": list(m.labels),
                }
                for m in self.matrix_vars
            ],
            "groups": [
                {
                    "name": g.name,
                    "latex": g.latex,
                    "rows": list(g.rows),
                    "psd": list(g.psd),
                }
                for g in self.groups
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProblemIR:
        """Build an IR from the output of ``to_dict`` (or parsed JSON of it).

        Keys with default values in the data classes may be omitted. Unknown
        keys are rejected. The result is not validated; call
        [`validate`][misdp.ir.ProblemIR.validate].

        Parameters
        ----------
        data : dict
            Dictionary in the format of [`to_dict`][misdp.ir.ProblemIR.to_dict].

        Returns
        -------
        ProblemIR
            The rebuilt IR.

        Raises
        ------
        IRValidationError
            If the data does not have the expected shape or types; the single
            problem names the offending path, e.g. ``rows[2].coeffs[0]``.
        """
        return _ir_from_dict(data)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _is_int(value: object) -> TypeGuard[int]:
    """Return whether ``value`` is an ``int`` (``bool`` excluded)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _show(value: object, convert: Callable[[object], str] = repr) -> str:
    """Return ``repr(value)`` (or ``convert(value)``) for a validation message.

    An int longer than ``sys.get_int_max_str_digits()`` (4300 digits by default)
    cannot be turned into a str; it is named by its size instead, so ``validate``
    still lists every problem (#187).
    """
    try:
        return convert(value)
    except ValueError:
        if not isinstance(value, int):  # a container that holds such an int
            return f"a {type(value).__name__} with an int too long to show"
        digits = int(abs(value).bit_length() * math.log10(2)) + 1
        return f"an int of about {digits} digits"


def _is_real(value: object) -> TypeGuard[int | float]:
    """Return whether ``value`` is an ``int`` or ``float`` (``bool`` excluded)."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _too_large(value: int | float) -> bool:
    """Return whether ``value`` is an int beyond the float range (#87)."""
    try:
        float(value)
    except OverflowError:
        return True
    return False


def _close(a: float, b: float, tol: float) -> bool:
    """Compare floats as ``abs(a - b) <= tol * max(1, abs(a), abs(b))``."""
    if a == b:  # also equal infinities
        return True
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _duplicates(names: Iterable[object]) -> list[object]:
    """Return every value that occurs more than once, in order of first repeat."""
    seen: set[object] = set()
    reported: set[object] = set()
    result: list[object] = []
    for name in names:
        if name in seen and name not in reported:
            reported.add(name)
            result.append(name)
        seen.add(name)
    return result


def _index_problem(var: object, nvars: int) -> str | None:
    """I1: return why ``var`` is not a valid variable index, or None."""
    if not _is_int(var):
        return f"variable index {_show(var)} is not an int"
    if not 0 <= var < nvars:
        return f"variable index {_show(var)} is out of range for {nvars} variables"
    return None


def _matrix_entry_count(size: int) -> int:
    """Return the number of lower-triangle entries of a ``size x size`` matrix."""
    return size * (size + 1) // 2


# ---------------------------------------------------------------------------
# validate()
# ---------------------------------------------------------------------------


def _validation_problems(ir: ProblemIR) -> list[str]:
    """Collect all invariant violations of ``ir``."""
    problems: list[str] = []
    containers = (
        "variables",
        "objective",
        "rows",
        "psd",
        "vector_vars",
        "matrix_vars",
        "groups",
    )
    for field in containers:
        if not isinstance(getattr(ir, field), tuple):
            problems.append(f"Types: '{field}' must be a tuple.")
    if problems:  # the checks below iterate over these fields
        return problems
    if not isinstance(ir.name, str):
        problems.append("Types: the model name must be a str.")
    if not (isinstance(ir.sense, str) and ir.sense in _SENSES):
        problems.append(f"Types: sense must be 'MIN' or 'MAX', got {_show(ir.sense)}.")
    if not isinstance(ir.has_objective, bool):
        problems.append("Types: has_objective must be a bool.")

    nvars = len(ir.variables)
    _check_variables(ir.variables, problems)
    _check_sparse_vector(ir.objective, "objective", nvars, problems)
    _check_number(ir.objective_const, "objective constant", problems)
    _check_objective_flag(ir, problems)
    _check_rows(ir.rows, nvars, problems)
    _check_psd_blocks(ir.psd, nvars, problems)
    _check_structures(ir, problems)
    _check_groups(ir, problems)
    _check_unique_names(ir, problems)
    return problems


def _check_number(value: object, where: str, problems: list[str]) -> None:
    """I2/I3: a data value is a finite number (zero allowed)."""
    if not _is_real(value):
        problems.append(f"I2: {where}: {_show(value)} is not a number.")
    elif _too_large(value):  # no repr: it may have too many digits for str()
        problems.append(f"I2: {where}: number is too large for a float.")
    elif not math.isfinite(value):
        problems.append(f"I2: {where}: {_show(value)} is not finite.")


def _check_coefficient(
    value: object, where: str, inv: str, problems: list[str]
) -> None:
    """I2/I3: a coefficient is a finite, nonzero number."""
    if not _is_real(value):
        problems.append(f"{inv}: {where}: {_show(value)} is not a number.")
    elif _too_large(value):
        problems.append(f"{inv}: {where}: number is too large for a float.")
    elif not math.isfinite(value):
        problems.append(f"{inv}: {where}: {_show(value)} is not finite.")
    elif value == 0:
        problems.append(f"{inv}: {where}: coefficient is zero.")


def _check_variables(variables: tuple[VarInfo, ...], problems: list[str]) -> None:
    """I4: bounds and integrality of every variable."""
    for index, var in enumerate(variables):
        if not isinstance(var, VarInfo):
            problems.append(f"Types: variables[{index}] is not a VarInfo.")
            continue
        where = f"variable {_show(var.name)} (index {index})"
        if not isinstance(var.name, str):
            problems.append(f"Types: {where}: name must be a str.")
        if not isinstance(var.integer, bool):
            problems.append(f"Types: {where}: integer must be a bool.")
        if not (_is_real(var.lb) and _is_real(var.ub)):
            problems.append(f"I4: {where}: bounds must be numbers.")
            continue
        if _too_large(var.lb) or _too_large(var.ub):
            problems.append(f"I4: {where}: a bound is too large for a float.")
            continue
        lb, ub = float(var.lb), float(var.ub)
        if math.isnan(lb) or math.isnan(ub):
            problems.append(f"I4: {where}: a bound is NaN.")
            continue
        if lb == math.inf:
            problems.append(f"I4: {where}: lower bound is +inf.")
        if ub == -math.inf:
            problems.append(f"I4: {where}: upper bound is -inf.")
        if lb > ub:
            problems.append(
                f"I4: {where}: lower bound {_show(lb)} > upper bound {_show(ub)}."
            )
        if var.integer is True:
            for label, bound in (("lower", lb), ("upper", ub)):
                if math.isfinite(bound) and not bound.is_integer():
                    problems.append(
                        f"I4: {where}: integer variable has fractional "
                        f"{label} bound {_show(bound)}."
                    )


def _check_sparse_vector(
    entries: object, where: str, nvars: int, problems: list[str]
) -> None:
    """I1 and I2 for the objective and the coefficients of one row."""
    if not isinstance(entries, tuple):
        problems.append(f"Types: {where}: coefficients must be a tuple.")
        return
    previous = -1
    for k, entry in enumerate(entries):
        if not (isinstance(entry, tuple) and len(entry) == 2):
            problems.append(f"Types: {where}: entry {k} is not a (var, coef) tuple.")
            continue
        var, coef = entry
        index_problem = _index_problem(var, nvars)
        if index_problem is not None:
            problems.append(f"I1: {where}: entry {k}: {index_problem}.")
            continue
        if var <= previous:
            problems.append(
                f"I2: {where}: entry {k}: variable {var} is not sorted or duplicate."
            )
        previous = max(previous, var)
        _check_coefficient(coef, f"{where}: entry {k}", "I2", problems)


def _check_objective_flag(ir: ProblemIR, problems: list[str]) -> None:
    """I8: a feasibility problem has no objective data."""
    # a constant that is no number is already an I2 problem; an array has no
    # truth value (#316)
    const = ir.objective_const
    if ir.has_objective is False and (
        ir.objective or (_is_real(const) and const != 0.0)
    ):
        problems.append(
            "I8: has_objective is False, but objective coefficients or an "
            "objective constant are set."
        )


def _check_rows(rows: tuple[LinearRow, ...], nvars: int, problems: list[str]) -> None:
    """I1, I2 and I10 for all linear rows."""
    previous_rank = 0
    for index, row in enumerate(rows):
        if not isinstance(row, LinearRow):
            problems.append(f"Types: rows[{index}] is not a LinearRow.")
            continue
        where = f"row {_show(row.name)} (index {index})"
        if not isinstance(row.name, str):
            problems.append(f"Types: {where}: name must be a str.")
        _check_sparse_vector(row.coeffs, where, nvars, problems)
        _check_number(row.const, f"{where}: constant", problems)
        rank = _CONE_ORDER.get(row.cone) if isinstance(row.cone, str) else None
        if rank is None:
            problems.append(
                f"I10: {where}: cone {_show(row.cone)} is not one of 'L=', 'L+', 'L-'."
            )
            continue
        if rank < previous_rank:
            problems.append(
                f"I10: {where}: cone {row.cone} appears after a row of a later "
                "cone; rows must be grouped in the order L=, L+, L-."
            )
        previous_rank = max(previous_rank, rank)


def _check_psd_blocks(
    blocks: tuple[PsdBlock, ...], nvars: int, problems: list[str]
) -> None:
    """I1, I3 and I9 for all PSD blocks."""
    for index, block in enumerate(blocks):
        if not isinstance(block, PsdBlock):
            problems.append(f"Types: psd[{index}] is not a PsdBlock.")
            continue
        where = f"PSD block {_show(block.name)} (index {index})"
        if not isinstance(block.name, str):
            problems.append(f"Types: {where}: name must be a str.")
        size_ok = _is_int(block.size) and block.size >= 1
        if not size_ok:
            problems.append(
                f"I9: {where}: size {_show(block.size)} is not an int >= 1."
            )
        elif block.size > _MAX_PSD_SIZE:
            problems.append(
                f"I9: {where}: size {_show(block.size)} is larger than "
                f"{_MAX_PSD_SIZE}, the largest size whose n(n+1)/2 lower-triangle "
                "entries fit the CBF reader's limit of 10**6 (it counts all blocks "
                "together)."
            )
        size = block.size if size_ok else None
        if not (isinstance(block.h, tuple) and isinstance(block.d, tuple)):
            problems.append(f"Types: {where}: h and d must be tuples.")
            continue

        previous_h: tuple[int, int, int] = (-1, -1, -1)
        for k, entry in enumerate(block.h):
            if not (isinstance(entry, tuple) and len(entry) == 4):
                problems.append(
                    f"Types: {where}: h entry {k} is not a "
                    "(var, row, col, value) tuple."
                )
                continue
            var, row, col, value = entry
            entry_where = f"{where}: h entry {k}"
            index_problem = _index_problem(var, nvars)
            if index_problem is not None:
                problems.append(f"I1: {entry_where}: {index_problem}.")
                continue
            if not _check_position(row, col, size, entry_where, problems):
                continue
            key = (var, row, col)
            if key <= previous_h:
                problems.append(
                    f"I3: {entry_where}: {_show(key)} is not sorted or duplicate."
                )
            previous_h = max(previous_h, key)
            _check_coefficient(value, entry_where, "I3", problems)

        previous_d: tuple[int, int] = (-1, -1)
        for k, d_entry in enumerate(block.d):
            if not (isinstance(d_entry, tuple) and len(d_entry) == 3):
                problems.append(
                    f"Types: {where}: d entry {k} is not a (row, col, value) tuple."
                )
                continue
            row, col, value = d_entry
            entry_where = f"{where}: d entry {k}"
            if not _check_position(row, col, size, entry_where, problems):
                continue
            if (row, col) <= previous_d:
                problems.append(
                    f"I3: {entry_where}: {_show((row, col))} is not sorted or "
                    "duplicate."
                )
            previous_d = max(previous_d, (row, col))
            _check_coefficient(value, entry_where, "I3", problems)


def _check_position(
    row: object, col: object, size: int | None, where: str, problems: list[str]
) -> bool:
    """I3: ``0 <= col <= row < size``. Return whether row and col are ints."""
    if not (_is_int(row) and _is_int(col)):
        problems.append(
            f"I3: {where}: row and col must be ints, got {_show(row)}, {_show(col)}."
        )
        return False
    if col < 0 or row < col:
        problems.append(
            f"I3: {where}: ({_show(row, str)}, {_show(col, str)}) is not in the "
            "lower triangle (0 <= col <= row)."
        )
    elif size is not None and row >= size:
        problems.append(
            f"I3: {where}: row {_show(row, str)} is out of range for size "
            f"{_show(size, str)}."
        )
    return True


def _label_problem(labels: object) -> str | None:
    """Return why ``labels`` is not a tuple of unique int/str labels, or None."""
    if not isinstance(labels, tuple):
        return "labels must be a tuple"
    for label in labels:
        if not (_is_int(label) or isinstance(label, str)):
            return f"label {_show(label)} is not an int or str"
    repeated = _duplicates(labels)
    if repeated:
        return f"label {_show(repeated[0])} occurs more than once"
    return None


def _check_structures(ir: ProblemIR, problems: list[str]) -> None:
    """I1, I6 and I9 for vector and matrix variables."""
    nvars = len(ir.variables)
    ranges: list[tuple[int, int, str]] = []  # (first, end, description)

    infos: list[VectorVarInfo | MatrixVarInfo] = []
    # each field holds its own class; to_dict and write_cbf rely on it (#317)
    kinds = (("vector_vars", VectorVarInfo), ("matrix_vars", MatrixVarInfo))
    for field, cls in kinds:
        for k, item in enumerate(getattr(ir, field)):
            if isinstance(item, cls):
                infos.append(item)
            else:
                problems.append(f"Types: {field}[{k}] is not a {cls.__name__}.")
    for info in infos:
        kind = "vector" if isinstance(info, VectorVarInfo) else "matrix"
        where = f"{kind} variable {_show(info.name)}"
        if not isinstance(info.name, str):
            problems.append(f"Types: {where}: name must be a str.")
            continue
        label_problem = _label_problem(info.labels)
        if label_problem is not None:
            problems.append(f"I6: {where}: {label_problem}.")
            continue
        if isinstance(info, MatrixVarInfo):
            if not (_is_int(info.size) and info.size >= 1):
                problems.append(
                    f"I9: {where}: size {_show(info.size)} is not an int >= 1."
                )
                continue
            if len(info.labels) != info.size:
                problems.append(
                    f"I6: {where}: has {len(info.labels)} labels for size "
                    f"{_show(info.size, str)}."
                )
                continue
            count = _matrix_entry_count(info.size)
        else:
            count = len(info.labels)
        first = info.first_var
        if not (_is_int(first) and first >= 0 and first + count <= nvars):
            problems.append(
                f"I1: {where}: entries {_show(first)} to {_show(first)} + {count} - 1 "
                f"are out of range for {nvars} variables."
            )
            continue
        if count > 0:  # an empty vector shares no variable with anything
            ranges.append((first, first + count, where))
        for offset, expected in enumerate(_entry_names(info)):
            var = ir.variables[first + offset]
            if not isinstance(var, VarInfo):  # already a Types problem
                continue
            actual = var.name
            if not (isinstance(actual, str) and actual == expected):
                problems.append(
                    f"I6: {where}: variable {first + offset} is named {_show(actual)}, "
                    f"expected {_show(expected)}."
                )

    ranges.sort()
    for (_, end_a, where_a), (first_b, _, where_b) in zip(
        ranges, ranges[1:], strict=False
    ):
        if first_b < end_a:
            problems.append(f"I6: {where_a} and {where_b} share variable {first_b}.")


def _entry_names(info: VectorVarInfo | MatrixVarInfo) -> list[str]:
    """Return the expected entry names in variable order (I6)."""
    if isinstance(info, VectorVarInfo):
        return [f"{info.name}[{_show(label, str)}]" for label in info.labels]
    labels = info.labels
    return [
        f"{info.name}[{_show(labels[i], str)},{_show(labels[j], str)}]"
        for i in range(info.size)
        for j in range(i + 1)
    ]


def _check_groups(ir: ProblemIR, problems: list[str]) -> None:
    """I7: group indices are valid and every element is in at most one group."""
    owners: dict[tuple[str, int], str] = {}
    for g_index, group in enumerate(ir.groups):
        if not isinstance(group, Group):
            problems.append(f"Types: groups[{g_index}] is not a Group.")
            continue
        where = f"group {_show(group.name)}"
        if not isinstance(group.name, str):
            problems.append(f"Types: {where}: name must be a str.")
        if not (group.latex is None or isinstance(group.latex, str)):
            problems.append(f"Types: {where}: latex must be a str or None.")
        for kind, indices, count in (
            ("row", group.rows, len(ir.rows)),
            ("PSD block", group.psd, len(ir.psd)),
        ):
            if not isinstance(indices, tuple):
                problems.append(f"Types: {where}: {kind} indices must be a tuple.")
                continue
            for index in indices:
                if not (_is_int(index) and 0 <= index < count):
                    problems.append(
                        f"I7: {where}: {kind} index {_show(index)} is out of range "
                        f"for {count} {kind}s."
                    )
                    continue
                # "in", not "is not None": a group may be named None (#315)
                if (kind, index) in owners:
                    problems.append(
                        f"I7: {kind} {index} belongs to group "
                        f"{_show(owners[(kind, index)])} and group {_show(group.name)}."
                    )
                else:
                    owners[(kind, index)] = group.name


def _str_name(item: object) -> str | None:
    """Return ``item.name`` if it is a str, else None.

    A name of another type is already a ``Types`` problem; it may not even be
    hashable, so the I5 checks skip it.
    """
    name = getattr(item, "name", None)
    return name if isinstance(name, str) else None


def _check_unique_names(ir: ProblemIR, problems: list[str]) -> None:
    """I5: names are unique per kind; container names clash with no variable."""
    named: list[tuple[str, Sequence[Any]]] = [
        ("variable", ir.variables),
        ("row", ir.rows),
        ("PSD block", ir.psd),
        ("group", ir.groups),
        ("vector/matrix variable", [*ir.vector_vars, *ir.matrix_vars]),
    ]
    for kind, items in named:
        names = [_str_name(item) for item in items]
        for name in _duplicates(name for name in names if name is not None):
            problems.append(f"I5: {kind} name {_show(name)} is used more than once.")
    variable_names = {_str_name(v) for v in ir.variables} - {None}
    for info in [*ir.vector_vars, *ir.matrix_vars]:
        name = _str_name(info)
        if name in variable_names:
            problems.append(
                f"I5: vector/matrix variable name {_show(name)} is also a variable "
                "name."
            )


# ---------------------------------------------------------------------------
# equivalent() and diff()
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _CompareOptions:
    tol: float
    match_by: Literal["index", "name"]
    ignore_row_order: bool
    compare_names: bool


class _LimitReachedError(Exception):
    """Raised internally when enough differences have been collected."""


class _Collector:
    """Collects difference lines and stops the comparison at a limit."""

    def __init__(self, limit: int) -> None:
        self.lines: list[str] = []
        self.limit = limit

    def add(self, line: str) -> None:
        self.lines.append(line)
        if len(self.lines) >= self.limit:
            raise _LimitReachedError


def _differences(
    a: ProblemIR, b: ProblemIR, options: _CompareOptions, limit: int
) -> list[str]:
    """Compare ``a`` (self) with ``b`` (other); return up to ``limit`` lines."""
    if options.match_by not in ("index", "name"):
        raise ValueError(
            f"match_by must be 'index' or 'name', got {options.match_by!r}"
        )
    out = _Collector(limit)
    try:
        _compare(a, b, options, out)
    except _LimitReachedError:
        if limit > 1:
            out.lines.append(f"... stopped after {limit} differences.")
    return out.lines


def _compare(
    a: ProblemIR, b: ProblemIR, options: _CompareOptions, out: _Collector
) -> None:
    """Run all comparisons; report through ``out``."""
    tol = options.tol
    # Without an objective the sense has no meaning (the writer emits MIN, W11).
    if a.sense != b.sense and (a.has_objective or b.has_objective):
        out.add(f"sense: self {a.sense}, other {b.sense}")
    if a.has_objective != b.has_objective:
        out.add(f"has_objective: self {a.has_objective}, other {b.has_objective}")
    if not _close(a.objective_const, b.objective_const, tol):
        out.add(
            f"objective constant: self {a.objective_const!r}, "
            f"other {b.objective_const!r}"
        )
    if options.compare_names and a.name != b.name:
        out.add(f"model name: self {a.name!r}, other {b.name!r}")

    mapping = _variable_mapping(a, b, options.match_by, out)
    if mapping is None:
        return  # coefficients cannot be compared without a complete mapping

    def var_name(index: int) -> str:
        return repr(a.variables[index].name)

    _compare_variables(a, b, mapping, options, out)
    objective_b = _remap_vector(b.objective, mapping)
    problem = _vector_difference(a.objective, objective_b, tol, var_name)
    if problem is not None:
        out.add(f"objective: {problem}")
    _compare_rows(a, b, mapping, options, out, var_name)
    _compare_psd(a, b, mapping, options, out, var_name)
    if options.compare_names:
        _compare_structures(a, b, mapping, out)
        _compare_groups(a, b, options.ignore_row_order, out)


def _variable_mapping(
    a: ProblemIR, b: ProblemIR, match_by: str, out: _Collector
) -> list[int] | None:
    """Map each variable index of ``b`` to an index of ``a``; None if incomplete."""
    if match_by == "index":
        if len(a.variables) != len(b.variables):
            out.add(
                f"number of variables: self {len(a.variables)}, "
                f"other {len(b.variables)}"
            )
            return None
        return list(range(len(b.variables)))

    index_a: dict[str, int] = {}
    for i, var in enumerate(a.variables):
        index_a.setdefault(var.name, i)
    names_b = {var.name for var in b.variables}
    mapping: list[int] = []
    complete = True
    for name in _duplicates(v.name for v in a.variables):
        out.add(f"variable name {name!r} is not unique in self")
        complete = False
    for name in _duplicates(v.name for v in b.variables):
        out.add(f"variable name {name!r} is not unique in other")
        complete = False
    for j, var in enumerate(b.variables):
        found = index_a.get(var.name)
        if found is None:
            out.add(f"variable {var.name!r} (index {j}) exists only in other")
            complete = False
        else:
            mapping.append(found)
    for i, var in enumerate(a.variables):
        if var.name not in names_b:
            out.add(f"variable {var.name!r} (index {i}) exists only in self")
            complete = False
    return mapping if complete else None


def _remap_vector(
    entries: tuple[tuple[int, float], ...], mapping: list[int]
) -> tuple[tuple[int, float], ...]:
    """Translate variable indices of ``other`` into those of ``self``."""
    return tuple(sorted((mapping[var], coef) for var, coef in entries))


def _remap_h(
    entries: tuple[tuple[int, int, int, float], ...], mapping: list[int]
) -> tuple[tuple[int, int, int, float], ...]:
    """Translate variable indices of PSD entries of ``other``."""
    return tuple(sorted((mapping[var], i, j, val) for var, i, j, val in entries))


def _vector_difference(
    a: Sequence[tuple[Any, float]],
    b: Sequence[tuple[Any, float]],
    tol: float,
    describe: Callable[[Any], str],
) -> str | None:
    """Return the first difference of two sparse vectors (missing = 0), or None."""
    values_a = dict(a)
    values_b = dict(b)
    for key in sorted(values_a.keys() | values_b.keys()):
        va = values_a.get(key, 0.0)
        vb = values_b.get(key, 0.0)
        if not _close(va, vb, tol):
            return f"entry {describe(key)}: self {va!r}, other {vb!r}"
    return None


def _compare_variables(
    a: ProblemIR,
    b: ProblemIR,
    mapping: list[int],
    options: _CompareOptions,
    out: _Collector,
) -> None:
    """Compare type, bounds and (optionally) names of paired variables."""
    for j, var_b in enumerate(b.variables):
        i = mapping[j]
        var_a = a.variables[i]
        where = f"variable {var_a.name!r} (self index {i}, other index {j})"
        if var_a.integer != var_b.integer:
            out.add(f"{where}: integer self {var_a.integer}, other {var_b.integer}")
        if not _close(var_a.lb, var_b.lb, options.tol):
            out.add(f"{where}: lb self {var_a.lb!r}, other {var_b.lb!r}")
        if not _close(var_a.ub, var_b.ub, options.tol):
            out.add(f"{where}: ub self {var_a.ub!r}, other {var_b.ub!r}")
        if options.compare_names and var_a.name != var_b.name:
            out.add(f"{where}: name self {var_a.name!r}, other {var_b.name!r}")


def _row_difference(
    a: LinearRow,
    b: LinearRow,
    coeffs_b: tuple[tuple[int, float], ...],
    options: _CompareOptions,
    var_name: Callable[[int], str],
) -> str | None:
    """Return how row ``a`` differs from row ``b`` (with remapped coeffs), or None."""
    if a.cone != b.cone:
        return f"cone self {a.cone}, other {b.cone}"
    if options.compare_names and a.name != b.name:
        return f"name self {a.name!r}, other {b.name!r}"
    if not _close(a.const, b.const, options.tol):
        return f"constant self {a.const!r}, other {b.const!r}"
    problem = _vector_difference(a.coeffs, coeffs_b, options.tol, var_name)
    if problem is not None:
        return f"coefficient {problem}"
    return None


def _block_difference(
    a: PsdBlock,
    b: PsdBlock,
    h_b: tuple[tuple[int, int, int, float], ...],
    options: _CompareOptions,
    var_name: Callable[[int], str],
) -> str | None:
    """Return how block ``a`` differs from block ``b`` (with remapped h), or None."""
    if a.size != b.size:
        return f"size self {a.size}, other {b.size}"
    if options.compare_names and a.name != b.name:
        return f"name self {a.name!r}, other {b.name!r}"
    d_a = [((i, j), v) for i, j, v in a.d]
    d_b = [((i, j), v) for i, j, v in b.d]
    problem = _vector_difference(d_a, d_b, options.tol, lambda key: f"D{key}")
    if problem is not None:
        return problem
    h_a = [((var, i, j), v) for var, i, j, v in a.h]
    h_b2 = [((var, i, j), v) for var, i, j, v in h_b]
    return _vector_difference(
        h_a,
        h_b2,
        options.tol,
        lambda key: f"H[{var_name(key[0])}]({key[1]}, {key[2]})",
    )


def _compare_rows(
    a: ProblemIR,
    b: ProblemIR,
    mapping: list[int],
    options: _CompareOptions,
    out: _Collector,
    var_name: Callable[[int], str],
) -> None:
    """Compare rows in order, or per cone as multisets."""
    coeffs_b = [_remap_vector(row.coeffs, mapping) for row in b.rows]

    if not options.ignore_row_order:
        if len(a.rows) != len(b.rows):
            out.add(f"number of rows: self {len(a.rows)}, other {len(b.rows)}")
        for k, (row_a, row_b) in enumerate(zip(a.rows, b.rows, strict=False)):
            problem = _row_difference(row_a, row_b, coeffs_b[k], options, var_name)
            if problem is not None:
                out.add(f"row {k} ({row_a.name!r}): {problem}")
        return

    def key(row: LinearRow, coeffs: tuple[tuple[int, float], ...]) -> tuple[Any, ...]:
        pattern = tuple(var for var, _ in coeffs)
        return (row.cone, row.name if options.compare_names else None, pattern)

    def matches(k_a: int, k_b: int) -> bool:
        problem = _row_difference(
            a.rows[k_a], b.rows[k_b], coeffs_b[k_b], options, var_name
        )
        return problem is None

    keys_a = [key(row, row.coeffs) for row in a.rows]
    keys_b = [key(row, coeffs_b[k]) for k, row in enumerate(b.rows)]
    unmatched_a, unmatched_b = _match_multisets(
        keys_a, keys_b, [k[:2] for k in keys_a], [k[:2] for k in keys_b], matches
    )
    for k in unmatched_a:
        out.add(f"row {k} ({a.rows[k].name!r}, {a.rows[k].cone}) has no match in other")
    for k in unmatched_b:
        out.add(f"row {k} ({b.rows[k].name!r}, {b.rows[k].cone}) of other has no match")


def _compare_psd(
    a: ProblemIR,
    b: ProblemIR,
    mapping: list[int],
    options: _CompareOptions,
    out: _Collector,
    var_name: Callable[[int], str],
) -> None:
    """Compare PSD blocks in order, or as multisets."""
    h_b = [_remap_h(block.h, mapping) for block in b.psd]

    if not options.ignore_row_order:
        if len(a.psd) != len(b.psd):
            out.add(f"number of PSD blocks: self {len(a.psd)}, other {len(b.psd)}")
        for k, (block_a, block_b) in enumerate(zip(a.psd, b.psd, strict=False)):
            problem = _block_difference(block_a, block_b, h_b[k], options, var_name)
            if problem is not None:
                out.add(f"PSD block {k} ({block_a.name!r}): {problem}")
        return

    def key(
        block: PsdBlock, h: tuple[tuple[int, int, int, float], ...]
    ) -> tuple[Any, ...]:
        h_pattern = tuple(entry[:3] for entry in h)
        d_pattern = tuple(entry[:2] for entry in block.d)
        name = block.name if options.compare_names else None
        return (block.size, name, h_pattern, d_pattern)

    def matches(k_a: int, k_b: int) -> bool:
        problem = _block_difference(a.psd[k_a], b.psd[k_b], h_b[k_b], options, var_name)
        return problem is None

    keys_a = [key(block, block.h) for block in a.psd]
    keys_b = [key(block, h_b[k]) for k, block in enumerate(b.psd)]
    unmatched_a, unmatched_b = _match_multisets(
        keys_a, keys_b, [k[:2] for k in keys_a], [k[:2] for k in keys_b], matches
    )
    for k in unmatched_a:
        out.add(f"PSD block {k} ({a.psd[k].name!r}) has no match in other")
    for k in unmatched_b:
        out.add(f"PSD block {k} ({b.psd[k].name!r}) of other has no match")


def _match_multisets(
    keys_a: list[tuple[Any, ...]],
    keys_b: list[tuple[Any, ...]],
    loose_keys_a: list[tuple[Any, ...]],
    loose_keys_b: list[tuple[Any, ...]],
    matches: Callable[[int, int], bool],
) -> tuple[list[int], list[int]]:
    """Pair elements of ``a`` and ``b`` that ``matches``; return the unpaired ones.

    The first pass buckets by an exact key (cone, name, sparsity pattern), which
    pairs almost everything in close to linear time. The second pass buckets the
    leftovers only by a loose key (cone, name), so that rows whose patterns differ
    by a coefficient within the tolerance of zero (e.g. 5.5e-17 vs. missing) still
    match, as they do without ``ignore_row_order``. Within a bucket each element
    of ``a`` takes the first unpaired element of ``b`` that matches.
    """
    first_a, first_b = _match_in_buckets(
        list(range(len(keys_a))), list(range(len(keys_b))), keys_a, keys_b, matches
    )
    return _match_in_buckets(first_a, first_b, loose_keys_a, loose_keys_b, matches)


def _match_in_buckets(
    indices_a: list[int],
    indices_b: list[int],
    keys_a: list[tuple[Any, ...]],
    keys_b: list[tuple[Any, ...]],
    matches: Callable[[int, int], bool],
) -> tuple[list[int], list[int]]:
    """Greedy matching of ``indices_a`` and ``indices_b`` within equal-key buckets."""
    buckets: dict[tuple[Any, ...], list[int]] = {}
    for k in indices_b:
        buckets.setdefault(keys_b[k], []).append(k)
    unmatched_a: list[int] = []
    for k_a in indices_a:
        candidates = buckets.get(keys_a[k_a], [])
        for position, k_b in enumerate(candidates):
            if matches(k_a, k_b):
                del candidates[position]
                break
        else:
            unmatched_a.append(k_a)
    unmatched_b = sorted(k for candidates in buckets.values() for k in candidates)
    return unmatched_a, unmatched_b


def _compare_structures(
    a: ProblemIR, b: ProblemIR, mapping: list[int], out: _Collector
) -> None:
    """Compare vector and matrix variables by name (only with compare_names)."""
    for kind, infos_a, infos_b in (
        ("vector variable", a.vector_vars, b.vector_vars),
        ("matrix variable", a.matrix_vars, b.matrix_vars),
    ):
        by_name_b = {info.name: info for info in infos_b}
        names_a = {info.name for info in infos_a}
        for info_a in infos_a:
            info_b = by_name_b.get(info_a.name)
            if info_b is None:
                out.add(f"{kind} {info_a.name!r} exists only in self")
                continue
            if info_a.labels != info_b.labels:
                out.add(
                    f"{kind} {info_a.name!r}: labels self {list(info_a.labels)}, "
                    f"other {list(info_b.labels)}"
                )
                continue
            count = len(_entry_names(info_a))
            for offset in range(count):
                j = info_b.first_var + offset
                if j >= len(mapping) or mapping[j] != info_a.first_var + offset:
                    out.add(f"{kind} {info_a.name!r}: entries are different variables")
                    break
        for info_b in infos_b:
            if info_b.name not in names_a:
                out.add(f"{kind} {info_b.name!r} exists only in other")


def _compare_groups(
    a: ProblemIR, b: ProblemIR, ignore_order: bool, out: _Collector
) -> None:
    """Compare groups by name; members are compared by their names."""

    def members(ir: ProblemIR, group: Group) -> tuple[list[str], list[str]]:
        rows = [ir.rows[k].name for k in group.rows if 0 <= k < len(ir.rows)]
        blocks = [ir.psd[k].name for k in group.psd if 0 <= k < len(ir.psd)]
        if ignore_order:
            rows.sort()
            blocks.sort()
        return rows, blocks

    by_name_b = {group.name: group for group in b.groups}
    names_a = {group.name for group in a.groups}
    for group_a in a.groups:
        group_b = by_name_b.get(group_a.name)
        if group_b is None:
            out.add(f"group {group_a.name!r} exists only in self")
            continue
        if group_a.latex != group_b.latex:
            out.add(
                f"group {group_a.name!r}: latex self {group_a.latex!r}, "
                f"other {group_b.latex!r}"
            )
        if members(a, group_a) != members(b, group_b):
            out.add(f"group {group_a.name!r}: members differ")
    for group_b in b.groups:
        if group_b.name not in names_a:
            out.add(f"group {group_b.name!r} exists only in other")


# ---------------------------------------------------------------------------
# to_dict() / from_dict()
# ---------------------------------------------------------------------------


def _encode_float(value: float) -> float | str:
    """Encode a float for JSON: non-finite values become strings."""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return float(value)


class _DictReader:
    """Typed access to nested dictionaries with path-aware error messages."""

    def fail(self, path: str, message: str) -> IRValidationError:
        return IRValidationError([f"from_dict: {path}: {message}."])

    def obj(
        self, value: object, path: str, required: set[str], optional: set[str]
    ) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise self.fail(path, f"expected an object, got {type(value).__name__}")
        missing = sorted(required - value.keys())
        if missing:
            raise self.fail(path, f"missing key {_show(missing[0])}")
        unknown = sorted(_show(k, str) for k in value.keys() - required - optional)
        if unknown:
            raise self.fail(path, f"unknown key {_show(unknown[0])}")
        return value

    def as_list(self, value: object, path: str, length: int | None = None) -> list[Any]:
        if not isinstance(value, list | tuple):
            raise self.fail(path, f"expected a list, got {type(value).__name__}")
        if length is not None and len(value) != length:
            raise self.fail(path, f"expected {length} elements, got {len(value)}")
        return list(value)

    def as_int(self, value: object, path: str) -> int:
        if not _is_int(value):
            raise self.fail(path, f"expected an int, got {_show(value)}")
        return value

    def as_float(self, value: object, path: str) -> float:
        if isinstance(value, str) and value in ("inf", "-inf", "nan"):
            return float(value)
        if not _is_real(value):
            raise self.fail(path, f"expected a number, got {_show(value)}")
        if _too_large(value):
            raise self.fail(path, "number is too large for a float")
        return float(value)

    def as_str(self, value: object, path: str) -> str:
        if not isinstance(value, str):
            raise self.fail(path, f"expected a string, got {_show(value)}")
        return value

    def as_bool(self, value: object, path: str) -> bool:
        if not isinstance(value, bool):
            raise self.fail(path, f"expected true or false, got {_show(value)}")
        return value

    def label(self, value: object, path: str) -> Label:
        if isinstance(value, str):
            return value
        return self.as_int(value, path)

    def vector(self, value: object, path: str) -> tuple[tuple[int, float], ...]:
        result = []
        for k, entry in enumerate(self.as_list(value, path)):
            pair = self.as_list(entry, f"{path}[{k}]", 2)
            result.append(
                (
                    self.as_int(pair[0], f"{path}[{k}][0]"),
                    self.as_float(pair[1], f"{path}[{k}][1]"),
                )
            )
        return tuple(result)


def _ir_from_dict(data: object) -> ProblemIR:
    """Build a ``ProblemIR`` from a dictionary; see ``ProblemIR.from_dict``."""
    r = _DictReader()
    top = r.obj(
        data,
        "ir",
        required={"name", "sense", "variables"},
        optional={
            "ir_version",
            "objective",
            "objective_const",
            "has_objective",
            "rows",
            "psd",
            "vector_vars",
            "matrix_vars",
            "groups",
        },
    )
    version = top.get("ir_version", _DICT_VERSION)
    if not (_is_int(version) and version == _DICT_VERSION):
        raise r.fail("ir.ir_version", f"unsupported version {_show(version)}")
    sense = _SENSES.get(r.as_str(top["sense"], "ir.sense"))
    if sense is None:
        raise r.fail("ir.sense", f"expected 'MIN' or 'MAX', got {_show(top['sense'])}")

    variables = []
    for k, item in enumerate(r.as_list(top["variables"], "ir.variables")):
        path = f"ir.variables[{k}]"
        v = r.obj(item, path, {"name"}, {"integer", "lb", "ub"})
        variables.append(
            VarInfo(
                name=r.as_str(v["name"], f"{path}.name"),
                integer=r.as_bool(v.get("integer", False), f"{path}.integer"),
                lb=r.as_float(v.get("lb", "-inf"), f"{path}.lb"),
                ub=r.as_float(v.get("ub", "inf"), f"{path}.ub"),
            )
        )

    rows = []
    for k, item in enumerate(r.as_list(top.get("rows", []), "ir.rows")):
        path = f"ir.rows[{k}]"
        row = r.obj(item, path, {"name", "cone", "coeffs"}, {"const"})
        cone = _CONES.get(r.as_str(row["cone"], f"{path}.cone"))
        if cone is None:
            raise r.fail(
                f"{path}.cone", f"expected 'L=', 'L+' or 'L-', got {_show(row['cone'])}"
            )
        rows.append(
            LinearRow(
                name=r.as_str(row["name"], f"{path}.name"),
                cone=cone,
                coeffs=r.vector(row["coeffs"], f"{path}.coeffs"),
                const=r.as_float(row.get("const", 0.0), f"{path}.const"),
            )
        )

    blocks = []
    for k, item in enumerate(r.as_list(top.get("psd", []), "ir.psd")):
        path = f"ir.psd[{k}]"
        block = r.obj(item, path, {"name", "size", "h"}, {"d"})
        h = []
        for n, entry in enumerate(r.as_list(block["h"], f"{path}.h")):
            p = f"{path}.h[{n}]"
            var, i, j, val = r.as_list(entry, p, 4)
            h.append(
                (r.as_int(var, p), r.as_int(i, p), r.as_int(j, p), r.as_float(val, p))
            )
        d = []
        for n, entry in enumerate(r.as_list(block.get("d", []), f"{path}.d")):
            p = f"{path}.d[{n}]"
            i, j, val = r.as_list(entry, p, 3)
            d.append((r.as_int(i, p), r.as_int(j, p), r.as_float(val, p)))
        blocks.append(
            PsdBlock(
                name=r.as_str(block["name"], f"{path}.name"),
                size=r.as_int(block["size"], f"{path}.size"),
                h=tuple(h),
                d=tuple(d),
            )
        )

    vector_vars = []
    for k, item in enumerate(r.as_list(top.get("vector_vars", []), "ir.vector_vars")):
        path = f"ir.vector_vars[{k}]"
        info = r.obj(item, path, {"name", "first_var", "labels"}, set())
        vector_vars.append(
            VectorVarInfo(
                name=r.as_str(info["name"], f"{path}.name"),
                first_var=r.as_int(info["first_var"], f"{path}.first_var"),
                labels=tuple(
                    r.label(x, f"{path}.labels")
                    for x in r.as_list(info["labels"], f"{path}.labels")
                ),
            )
        )

    matrix_vars = []
    for k, item in enumerate(r.as_list(top.get("matrix_vars", []), "ir.matrix_vars")):
        path = f"ir.matrix_vars[{k}]"
        info = r.obj(item, path, {"name", "size", "first_var", "labels"}, set())
        matrix_vars.append(
            MatrixVarInfo(
                name=r.as_str(info["name"], f"{path}.name"),
                size=r.as_int(info["size"], f"{path}.size"),
                first_var=r.as_int(info["first_var"], f"{path}.first_var"),
                labels=tuple(
                    r.label(x, f"{path}.labels")
                    for x in r.as_list(info["labels"], f"{path}.labels")
                ),
            )
        )

    groups = []
    for k, item in enumerate(r.as_list(top.get("groups", []), "ir.groups")):
        path = f"ir.groups[{k}]"
        group = r.obj(item, path, {"name"}, {"latex", "rows", "psd"})
        latex = group.get("latex")
        groups.append(
            Group(
                name=r.as_str(group["name"], f"{path}.name"),
                latex=None if latex is None else r.as_str(latex, f"{path}.latex"),
                rows=tuple(
                    r.as_int(x, f"{path}.rows")
                    for x in r.as_list(group.get("rows", []), f"{path}.rows")
                ),
                psd=tuple(
                    r.as_int(x, f"{path}.psd")
                    for x in r.as_list(group.get("psd", []), f"{path}.psd")
                ),
            )
        )

    return ProblemIR(
        name=r.as_str(top["name"], "ir.name"),
        sense=sense,
        variables=tuple(variables),
        objective=r.vector(top.get("objective", []), "ir.objective"),
        objective_const=r.as_float(
            top.get("objective_const", 0.0), "ir.objective_const"
        ),
        has_objective=r.as_bool(top.get("has_objective", True), "ir.has_objective"),
        rows=tuple(rows),
        psd=tuple(blocks),
        vector_vars=tuple(vector_vars),
        matrix_vars=tuple(matrix_vars),
        groups=tuple(groups),
    )
