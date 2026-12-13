"""Write a ``ProblemIR`` as a CBF version 2 file.

Follows the writer rules W1-W11, named where they apply. The CBF format is defined in
https://cblib.zib.de/doc/format2.pdf (sections 2 and 3, appendix B).

Output layout (W1, W2): one section per keyword, each section followed by one empty
line, the file ending with exactly one newline. Variable bounds become rows (W4)
because all variables are declared free (W3).
"""

# W1-W11: the writer rules of docs/plan/00-master.md, section 5.4
from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import overload

from misdp.errors import (
    EmptyModelError,
    MisdpWarning,
    NumericsWarning,
    UnsupportedConstruct,
)
from misdp.io import cbf_reader
from misdp.io.annotations import FileRow, _rejected_containers, encode
from misdp.io.textfile import write_text_atomic
from misdp.ir import Cone, ProblemIR

__all__ = ["write_cbf", "write_cbf_file", "write_cbf_string"]

# Cones of scalar constraints in file order (W4, design decision D5).
_CONES: tuple[Cone, ...] = ("L=", "L+", "L-")

# SCIP's numerics/infinity. SCIP-SDP 4.4.0 refuses a file with a data value of this
# magnitude (reader_cbf.c, e.g. line 1697 for BCOORD). It reads such an OBJBCOORD,
# but then reports a meaningless objective value and status (issue #88).
_SCIP_INFINITY = 1e20
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True, slots=True)
class _Row:
    """One scalar constraint row as written to the file (W4)."""

    origin: FileRow
    coeffs: tuple[tuple[int, float], ...]
    const: float


def _num(value: float) -> str:
    """Format a finite number for CBF (W5).

    ``repr(float)`` gives the shortest string that reads back to the same float and
    does not depend on the locale, so it always is a valid C-locale number. The
    ``float()`` call matters for numpy scalars, whose ``repr`` is ``np.float64(...)``.
    """
    number = float(value)
    if number == 0.0:
        return "0.0"  # also turns -0.0 into 0.0
    return repr(number)


def _file_rows(ir: ProblemIR) -> list[_Row]:
    """Return the scalar constraint rows in file order (W4).

    Per cone ``L=``, ``L+``, ``L-``: the IR rows of that cone in IR order, then one
    lower-bound row (``L+``) or upper-bound row (``L-``) per variable with a finite
    bound, in variable order. A bound row ``x_j - lb >= 0`` has coefficient 1.0 on
    ``x_j`` and constant ``-lb`` (``-ub`` for ``x_j - ub <= 0``).
    """
    rows: list[_Row] = []
    for cone in _CONES:
        for index, row in enumerate(ir.rows):
            if row.cone == cone:
                rows.append(_Row(FileRow(cone, ir_row=index), row.coeffs, row.const))
        for var_index, var in enumerate(ir.variables):
            if cone == "L+" and math.isfinite(var.lb):
                origin = FileRow(cone, bound="lb", var=var_index)
                rows.append(_Row(origin, ((var_index, 1.0),), -var.lb))
            elif cone == "L-" and math.isfinite(var.ub):
                origin = FileRow(cone, bound="ub", var=var_index)
                rows.append(_Row(origin, ((var_index, 1.0),), -var.ub))
    return rows


def _counted(keyword: str, lines: list[str]) -> list[str]:
    """Return a section whose header is the number of body lines."""
    return [keyword, str(len(lines)), *lines]


def _sections(ir: ProblemIR, rows: list[_Row]) -> list[list[str]]:
    """Return the non-empty sections in W1 order, each as a list of lines."""
    n = len(ir.variables)
    sense = ir.sense if ir.has_objective else "MIN"  # W11
    sections = [["VER", "2"], ["OBJSENSE", sense], ["VAR", f"{n} 1", f"F {n}"]]

    integers = [str(j) for j, var in enumerate(ir.variables) if var.integer]
    if integers:
        sections.append(_counted("INT", integers))
    if ir.psd:
        sections.append(_counted("PSDCON", [str(block.size) for block in ir.psd]))
    if rows:
        counts = [(c, sum(1 for r in rows if r.origin.cone == c)) for c in _CONES]
        cones = [f"{cone} {count}" for cone, count in counts if count]
        sections.append(["CON", f"{len(rows)} {len(cones)}", *cones])

    # Problem data. The IR keeps coefficients sorted and nonzero (I2, I3), and the
    # rows and blocks are visited in order, so every list is already sorted (W6).
    objective = [f"{j} {_num(v)}" for j, v in ir.objective]
    if objective:
        sections.append(_counted("OBJACOORD", objective))
    if ir.objective_const != 0.0:
        sections.append(["OBJBCOORD", _num(ir.objective_const)])
    acoord = [f"{i} {j} {_num(v)}" for i, r in enumerate(rows) for j, v in r.coeffs]
    if acoord:
        sections.append(_counted("ACOORD", acoord))
    bcoord = [f"{i} {_num(r.const)}" for i, r in enumerate(rows) if r.const != 0.0]
    if bcoord:
        sections.append(_counted("BCOORD", bcoord))
    hcoord = [
        f"{k} {j} {row} {col} {_num(v)}"
        for k, block in enumerate(ir.psd)
        for j, row, col, v in block.h
    ]
    if hcoord:
        sections.append(_counted("HCOORD", hcoord))
    dcoord = [
        f"{k} {row} {col} {_num(v)}"
        for k, block in enumerate(ir.psd)
        for row, col, v in block.d
    ]
    if dcoord:
        sections.append(_counted("DCOORD", dcoord))
    return sections


def _is_scip_infinite(value: float) -> bool:
    """Return True for a written value that SCIP-SDP reads as infinite.

    ``float()`` as in ``_num``: an int below 1e20 can round up to it. Infinite bounds
    are not written (W4).
    """
    return _SCIP_INFINITY <= abs(float(value)) < math.inf


def _scip_infinite(ir: ProblemIR) -> list[str]:
    """Describe each value SCIP-SDP refuses as infinite, in IR order.

    The objective constant is not included (see ``write_cbf_string``). The wording
    follows the ``NumericsWarning`` of ``compile()``.
    """
    name = [var.name for var in ir.variables]
    places = [(f"objective coefficient of '{name[j]}'", v) for j, v in ir.objective]
    for var in ir.variables:
        places.append((f"lower bound of '{var.name}'", var.lb))
        places.append((f"upper bound of '{var.name}'", var.ub))
    for row in ir.rows:
        places += [
            (f"coefficient of '{name[j]}' in constraint '{row.name}'", v)
            for j, v in row.coeffs
        ]
        places.append((f"constant of constraint '{row.name}'", row.const))
    for block in ir.psd:
        where = f"in PSD constraint '{block.name}'"
        places += [
            (f"coefficient of '{name[j]}' at ({r}, {c}) {where}", v)
            for j, r, c, v in block.h
        ]
        places += [(f"constant at ({r}, {c}) {where}", v) for r, c, v in block.d]
    return [
        f"{where} is {value:g}" for where, value in places if _is_scip_infinite(value)
    ]


def _scip_infinity_message(ir: ProblemIR) -> str | None:
    """Return the text of the 1e20 ``NumericsWarning`` for ``ir``, or None.

    One message per file. A refused value wins over the objective constant, because
    SCIP-SDP then does not read the file at all.

    ``Model.compile`` (``misdp.compile.canonicalize``) calls it too and issues the
    same text, so the warning shows once under Python's default filter (#185). Keep
    its name and signature; the wording may change.
    """
    huge = _scip_infinite(ir)
    if huge:
        values = "value has" if len(huge) == 1 else "values have"
        first = huge[0] if len(huge) == 1 else f"first: {huge[0]}"
        bounds = (v for var in ir.variables for v in (var.lb, var.ub))
        hint = (
            "Leave a bound out instead of setting it to 1e20, or rescale the model."
            if any(_is_scip_infinite(v) for v in bounds)
            else "Rescale the model."
        )
        return (
            f"Model '{ir.name}': {len(huge)} {values} magnitude 1e+20 or more "
            f"({first}). SCIP-SDP 4.4.0 treats such values as infinite and "
            f"refuses to read the file. {hint}"
        )
    if _is_scip_infinite(ir.objective_const):
        return (
            f"Model '{ir.name}': the objective constant is {ir.objective_const:g}. "
            "SCIP-SDP 4.4.0 reads the file but treats a constant of magnitude 1e+20 "
            "or more as infinite, so the objective value and status it reports are "
            "meaningless (a bounded problem can be reported as unbounded). Leave the "
            "constant out and add it to the result yourself."
        )
    return None


def write_cbf_string(ir: ProblemIR, *, annotate: bool = True) -> str:
    """Return ``ir`` as CBF version 2 text (rules W1-W11).

    Parameters
    ----------
    ir : ProblemIR
        The problem; it is validated first.
    annotate : bool, default True
        Write the ``# misdp-`` annotation block before ``VER``.

    Returns
    -------
    str
        The file content, ending with exactly one newline.

    Raises
    ------
    IRValidationError
        ``ir`` violates an invariant that ``ProblemIR.validate`` checks, for
        example an inf or NaN coefficient.
    EmptyModelError
        ``ir`` has no variables.
    UnsupportedConstruct
        The file would hold more variables, constraint rows (bound rows included) or
        lower-triangle PSD block entries than ``read_cbf`` reads (10**6 each), so
        misdp could not read it back.

    Warns
    -----
    NumericsWarning
        A value written to the file has magnitude 1e20 or more. The file is valid
        CBF, but SCIP-SDP 4.4.0 reads such values as infinite: it refuses the file,
        or, when only the objective constant is that large, reads it and reports a
        meaningless objective value and status. One warning per file.
    MisdpWarning
        With ``annotate=True`` only: a vector or matrix variable has a name or a
        string label that the model API rejects. Only a
        hand-built ``ProblemIR`` has one. ``read_cbf`` skips its annotation entry and
        reads its variables as scalar variables, so the IR does not round-trip. One
        warning per file.

    Examples
    --------
    >>> from misdp.ir import ProblemIR, VarInfo
    >>> ir = ProblemIR("tiny", "MIN", (VarInfo("x", lb=1.0),), objective=((0, 1.0),))
    >>> print(write_cbf_string(ir, annotate=False), end="")
    VER
    2
    <BLANKLINE>
    OBJSENSE
    MIN
    <BLANKLINE>
    VAR
    1 1
    F 1
    <BLANKLINE>
    CON
    1 1
    L+ 1
    <BLANKLINE>
    OBJACOORD
    1
    0 1.0
    <BLANKLINE>
    ACOORD
    1
    0 0 1.0
    <BLANKLINE>
    BCOORD
    1
    0 -1.0
    """
    ir.validate()  # W10; also guarantees finite numbers (W5)
    if not ir.variables:
        raise EmptyModelError(
            f"Model '{ir.name}': the model has no variables.",
            element=ir.name,
            hint="Add at least one variable before writing a CBF file.",
        )
    message = _scip_infinity_message(ir)
    if message is not None:
        warnings.warn(message, NumericsWarning, skip_file_prefixes=(_PACKAGE_DIR,))
    rows = _file_rows(ir)
    _check_reader_limit(ir, len(rows))
    lines: list[str] = []
    if annotate:
        message = _rejected_containers_message(ir)
        if message is not None:
            warnings.warn(message, MisdpWarning, skip_file_prefixes=(_PACKAGE_DIR,))
        lines.extend(encode(ir, [row.origin for row in rows]))  # W7
    for number, section in enumerate(_sections(ir, rows)):
        if number:
            lines.append("")  # W2: one empty line between sections
        lines.extend(section)
    return "\n".join(lines) + "\n"


def _check_reader_limit(ir: ProblemIR, rows: int) -> None:
    """Refuse a file that ``read_cbf`` would refuse: the counts it caps (#337).

    I9 bounds each PSD block, but the reader caps the sum over the blocks; a file
    with PSDVAR and PSDCON is read with each capped alone and written as PSDCON.
    """
    entries = sum(block.size * (block.size + 1) // 2 for block in ir.psd)
    counts = [
        (len(ir.variables), "variables (VAR)"),
        (rows, "constraint rows (CON)"),
        (entries, "PSD block entries (PSDCON)"),
    ]
    limit = cbf_reader._MAX_SCALARS  # read now: the two can never drift apart
    for count, what in counts:
        if count > limit:
            raise UnsupportedConstruct(
                f"Model '{ir.name}': the file would hold {count} {what}, more than "
                f"read_cbf reads ({limit}).",
                element=ir.name,
                hint="misdp writes no file that it cannot read back; make the "
                "model smaller.",
            )


def _rejected_containers_message(ir: ProblemIR) -> str | None:
    """Return the warning for names no model allows (issue #156), or None."""
    names = _rejected_containers(ir)
    if not names:
        return None
    shown = ", ".join(repr(name) for name in names[:3]) + (", ..." if names[3:] else "")
    count = (
        f"1 vector or matrix variable ({shown}) has"
        if len(names) == 1
        else f"{len(names)} vector or matrix variables ({shown}) have"
    )
    return (
        f"Model '{ir.name}': {count} a name or string label that no model allows. "
        "The file is written, but read_cbf skips their misdp-vector and misdp-matrix "
        "annotations and reads their variables as scalar variables."
    )


def write_cbf_file(
    ir: ProblemIR, path: str | os.PathLike[str], *, annotate: bool = True
) -> Path:
    """Write ``ir`` to a CBF version 2 file (UTF-8, LF line endings).

    The text is built before the file is touched, and the file is replaced in one
    step, so an error (invalid ``ir``, full disk, ...) never leaves an existing file
    truncated or a partial file behind. A FIFO, a device such as ``/dev/null`` or
    ``/dev/stdout`` is written directly instead (see
    ``misdp.io.write_text_atomic``).

    Parameters
    ----------
    ir : ProblemIR
        The problem; it is validated first.
    path : str or path-like
        Target file; it is overwritten.
    annotate : bool, default True
        Write the ``# misdp-`` annotation block before ``VER``.

    Returns
    -------
    pathlib.Path
        The path that was written.

    Raises
    ------
    IRValidationError, EmptyModelError
        As in ``write_cbf_string``.
    OSError
        The file cannot be written. The subclass (e.g. ``FileNotFoundError``) and
        ``errno`` are kept; the message names the path.

    Warns
    -----
    NumericsWarning
        As in ``write_cbf_string``.
    MisdpWarning
        As in ``write_cbf_string``.
    """
    text = write_cbf_string(ir, annotate=annotate)
    try:
        # path as given: Path() would drop a trailing slash (review of #280)
        target = write_text_atomic(path, text)
    except OSError as exc:
        # OSError(errno, ...) returns the matching subclass, e.g. PermissionError.
        # The path goes into the text, not the filename argument: str() would show
        # its repr, with doubled backslashes on Windows.
        raise OSError(
            exc.errno, f"Cannot write CBF file {os.fspath(path)}: {exc.strerror}"
        ) from exc
    return target


@overload
def write_cbf(ir: ProblemIR, path: None = None, *, annotate: bool = True) -> str: ...
@overload
def write_cbf(
    ir: ProblemIR, path: str | os.PathLike[str], *, annotate: bool = True
) -> Path: ...
def write_cbf(
    ir: ProblemIR, path: str | os.PathLike[str] | None = None, *, annotate: bool = True
) -> str | Path:
    """Return ``ir`` as CBF text, or write it to ``path``.

    Parameters
    ----------
    ir : ProblemIR
        The problem.
    path : str or path-like, optional
        Target file. Without it the CBF text is returned.
    annotate : bool, default True
        Write the ``# misdp-`` annotation block before ``VER``.

    Returns
    -------
    str or pathlib.Path
        The CBF text if ``path`` is None, else the path that was written.
    """
    if path is None:
        return write_cbf_string(ir, annotate=annotate)
    return write_cbf_file(ir, path, annotate=annotate)
