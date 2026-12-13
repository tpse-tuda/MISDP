"""Read a CBF file (versions 1 to 3) into a ``ProblemIR``.

The CBF format is defined in https://cblib.zib.de/doc/format2.pdf (sections 2 and 3,
appendices A and B); version 3 (https://cblib.zib.de/doc/format3.pdf) only adds
power cones, which misdp does not support. Reading happens in two stages:

1. ``_parse_cbf`` checks the structure of the text: line length and characters
   (spec 2.4), comments and empty lines (2.5), keyword order (2.2, appendix B),
   header counts, numbers, index ranges and duplicate coordinates (3.2). Every
   problem raises ``CbfParseError`` with the 1-based line number;
   valid CBF that misdp cannot represent raises
   ``CbfUnsupportedError``, also with the line.
2. ``_build`` turns the parsed file into a ``ProblemIR``: scalar
   cones become bounds or rows, each ``PSDVAR`` becomes free scalar variables plus a
   PSD block, and the ``# misdp-`` annotations restore names, vector
   and matrix variables, groups and bounds.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

from misdp.errors import (
    CbfParseError,
    CbfUnsupportedError,
    IRValidationError,
    MisdpWarning,
)
from misdp.io.annotations import Annotations, decode
from misdp.ir import (
    Cone,
    LinearRow,
    MatrixVarInfo,
    ProblemIR,
    PsdBlock,
    Sense,
    VarInfo,
)

__all__ = ["read_cbf"]

# Spec 2.4: 512 bytes per line, of which 3 are reserved for CR, LF and NUL.
_MAX_LINE_BYTES = 509
# Spec 2.4: numbers in ISO C decimal notation. Python's int() and float() also accept
# "1_000", non-ASCII digits, "inf" and "nan", so tokens are matched first.
_INT = re.compile(r"[+-]?[0-9]+")
_REAL = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")
# Spec 2.4: outside comments only printable US-ASCII; tab, VT and FF are C whitespace.
_TEXT = re.compile(r"[\x20-\x7e\t\v\f]*")

# Versions 1 and 2 have the same keywords (SCIP-SDP's readerrors files use VER 1).
# Version 3 is backwards compatible and only adds power cones; SCIP-SDP writes VER 3.
_VERSION = 3
# Spec appendix B, by information group (spec 2.2).
_STRUCTURE = frozenset({"OBJSENSE", "PSDVAR", "VAR", "INT", "PSDCON", "CON"})
_DATA = frozenset(
    {"OBJFCOORD", "OBJACOORD", "OBJBCOORD", "FCOORD", "ACOORD", "BCOORD", "HCOORD"}
    | {"DCOORD", "CHANGE"}
)
_KEYWORDS = _STRUCTURE | _DATA | {"VER"}
# SCIP-SDP extensions for rank-1 constraints (master 1: out of scope).
_RANK1 = frozenset({"PSDCONRANK1", "PSDVARRANK1"})
# CBF version 3 power cones: lookup tables (format3.pdf appendix B) and their cones.
_POWER = frozenset({"POWCONES", "POW*CONES"})
_POWER_CONE = re.compile(r"@[0-9]+:POW\*?")
# Spec appendix A. Which cones misdp supports is decided when building the IR.
_CONE_NAMES = frozenset({"F", "L+", "L-", "L=", "Q", "QR", "EXP", "EXP*"})
# The cones misdp reads (WP2 task 4): as variable bounds, and as rows (F rows dropped).
_VAR_BOUNDS = {
    "F": (-math.inf, math.inf),
    "L+": (0.0, math.inf),
    "L-": (-math.inf, 0.0),
    "L=": (0.0, 0.0),
}
_ROW_CONES: dict[str, Cone] = {"L=": "L=", "L+": "L+", "L-": "L-"}  # I10 order
# shortcut: a fixed cap on what a file may declare, so that a file of 50 bytes cannot
# cost minutes and gigabytes (issue #114): the scalar variables (VAR), the rows (CON),
# the variables that PSDVAR matrices become, and the lower-triangle entries of the
# PSDCON matrices, each counted alone. The largest CBLIB instance with the cones
# misdp reads declares 2555 rows and a PSD block of size 367 (67 528 entries). It is
# no time limit: a real file takes as long as its size. Raise it if a real file
# needs more.
_MAX_SCALARS = 10**6

# Coordinate keywords: the keyword that declares each leading index, and the keyword
# whose matrix sizes bound the trailing (row, column) pair (None: no matrix entry).
_COORDS: dict[str, tuple[tuple[str, ...], str | None]] = {
    "OBJFCOORD": (("PSDVAR",), "PSDVAR"),
    "OBJACOORD": (("VAR",), None),
    "FCOORD": (("CON", "PSDVAR"), "PSDVAR"),
    "ACOORD": (("CON", "VAR"), None),
    "BCOORD": (("CON",), None),
    "HCOORD": (("PSDCON", "VAR"), "PSDCON"),
    "DCOORD": (("PSDCON",), "PSDCON"),
}
_INDEX_NAMES = {
    "VAR": "scalar variable",
    "CON": "scalar constraint",
    "PSDVAR": "PSD variable",
    "PSDCON": "PSD constraint",
}

# warnings point at the first frame outside the misdp package
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Cone(NamedTuple):
    """One line of a ``VAR`` or ``CON`` body: a cone and how many entries it holds."""

    name: str
    size: int
    line_number: int
    line: str


@dataclass
class _CbfFile:
    """The content of a structurally valid CBF file, still in CBF terms.

    ``coords`` maps each coordinate keyword that appears in the file to its entries,
    keyed by the integer indices of the body line in file order. Matrix coordinates
    are stored in the lower triangle (row >= column); upper-triangle input is mirrored.
    """

    version: int = 0
    sense: str = ""
    psdvar: list[int] = field(default_factory=list)
    var: list[_Cone] = field(default_factory=list)
    integers: list[int] = field(default_factory=list)
    psdcon: list[int] = field(default_factory=list)
    con: list[_Cone] = field(default_factory=list)
    objbcoord: float = 0.0
    coords: dict[str, dict[tuple[int, ...], float]] = field(default_factory=dict)
    comments: list[tuple[int, str]] = field(default_factory=list)


class _Parser:
    """Line cursor over a CBF text; ``index`` values are 0-based line indices."""

    def __init__(self, text: str) -> None:
        lines = text.split("\n")
        if len(lines) > 1 and lines[-1] == "":
            lines.pop()  # the final line feed ends the last line, it starts no new one
        # Spec 2.4: carriage returns are ignored.
        lines = [line.replace("\r", "") for line in lines]
        self.sizes = [_byte_length(line) for line in lines]
        # lone surrogates (undecodable file bytes) become U+FFFD in errors and comments
        self.lines = [
            line.encode("utf-8", "surrogatepass").decode("utf-8", "replace")
            for line in lines
        ]
        self.next = 0  # index of the next line to read
        self.counts: dict[str, int] = {}  # VAR, CON, PSDVAR, PSDCON -> number declared
        self.file = _CbfFile()

    # -- errors -------------------------------------------------------------------

    def error(self, index: int, message: str, hint: str | None = None) -> CbfParseError:
        """Return a parse error for line ``index``."""
        return CbfParseError(
            message, line_number=index + 1, line=self.lines[index], hint=hint
        )

    def unsupported(self, index: int, message: str) -> CbfUnsupportedError:
        """Return an unsupported-feature error for line ``index``."""
        return CbfUnsupportedError(
            message, line_number=index + 1, line=self.lines[index]
        )

    # -- lines --------------------------------------------------------------------

    def is_comment(self, index: int) -> bool:
        """Spec 2.5: a line whose first byte is ``#`` is a comment."""
        return self.lines[index].startswith("#")

    def check(self, index: int) -> None:
        """Check length and characters of line ``index`` (spec 2.4)."""
        line = self.lines[index]
        size = self.sizes[index]
        if size > _MAX_LINE_BYTES:
            raise self.error(
                index,
                f"CBF file: the line is {size} bytes long; at most "
                f"{_MAX_LINE_BYTES} bytes are allowed.",
                "The CBF specification limits lines to 512 bytes including CR, LF "
                "and the terminating NUL byte (section 2.4).",
            )
        if not self.is_comment(index) and not _TEXT.fullmatch(line):
            raise self.error(
                index,
                "CBF file: the line contains a character that is not printable ASCII.",
                "Only comment lines (first byte '#') may contain other characters.",
            )

    def next_item(self) -> int | None:
        """Skip comments and empty lines; return the next keyword line, or None."""
        while self.next < len(self.lines):
            index = self.next
            self.next += 1
            self.check(index)
            if self.is_comment(index):
                self.file.comments.append((index + 1, self.lines[index]))
            elif self.lines[index].strip():
                return index
        return None

    def body_line(self, keyword: str, what: str) -> int:
        """Return the next line, which must belong to the item of ``keyword``."""
        if self.next >= len(self.lines):
            raise self.error(
                len(self.lines) - 1,
                f"Keyword '{keyword}': the file ends where {what} is expected.",
            )
        index = self.next
        self.next += 1
        self.check(index)
        if self.is_comment(index) or not self.lines[index].strip():
            kind = "a comment" if self.is_comment(index) else "an empty line"
            raise self.error(
                index,
                f"Keyword '{keyword}': found {kind} where {what} is expected.",
                "Comments and empty lines are allowed between information items "
                "(a keyword with its header and body), not inside one (CBF "
                "specification, section 2.5).",
            )
        return index

    def tokens(self, keyword: str, what: str, kinds: str) -> tuple[int, list[str]]:
        """Read the next line of ``keyword``; it must hold ``len(kinds)`` tokens."""
        index = self.body_line(keyword, what)
        tokens = self.lines[index].split()
        if len(tokens) == 1 and tokens[0] in _KEYWORDS | _RANK1 | _POWER:
            raise self.error(
                index,
                f"Keyword '{keyword}': found keyword '{tokens[0]}' where {what} "
                "is expected.",
                "The item ends early: its header is missing or announces more "
                "entries than follow.",
            )
        if len(tokens) != len(kinds):
            names = " ".join({"i": "INT", "r": "REAL", "s": "STR"}[k] for k in kinds)
            raise self.error(
                index,
                f"Keyword '{keyword}': expected {what} with {len(kinds)} "
                f"value(s) ({names}), found {len(tokens)}.",
            )
        for token, kind in zip(tokens, kinds, strict=True):
            if kind == "i" and not _INT.fullmatch(token):
                raise self.error(
                    index, f"Keyword '{keyword}': '{token}' is not an integer."
                )
            if kind == "r" and not _REAL.fullmatch(token):
                raise self.error(
                    index,
                    f"Keyword '{keyword}': '{token}' is not a decimal number.",
                    "CBF numbers use C notation such as 1, -2.5 or 1e-07 and must "
                    "be finite.",
                )
        return index, tokens

    def real(self, index: int, keyword: str, token: str) -> float:
        """Convert a token that matched ``_REAL``; reject overflow to infinity.

        Spec 2.4 sets no limit on magnitude, so ``1e400`` is valid CBF that a 64-bit
        float cannot hold: unsupported, not a parse error.
        """
        value = float(token)
        if math.isinf(value):
            raise self.unsupported(
                index,
                f"Keyword '{keyword}': '{token}' is too large for a 64-bit float.",
            )
        return value

    def count(self, keyword: str, index: int, token: str, what: str) -> int:
        """Convert a header count; it must not be negative."""
        value = int(token)
        if value < 0:
            raise self.error(
                index, f"Keyword '{keyword}': the {what} must not be negative."
            )
        return value

    # -- items --------------------------------------------------------------------

    def parse(self) -> _CbfFile:
        """Parse the whole text."""
        seen: dict[str, int] = {}  # keyword -> line index
        data_start: int | None = None  # line index of the first data keyword
        while (index := self.next_item()) is not None:
            keyword = self.keyword(index)
            if "VER" not in seen and keyword != "VER":
                raise self.error(
                    index,
                    f"CBF file: the first keyword must be 'VER', found '{keyword}'.",
                )
            if keyword in seen:
                raise self.error(
                    index,
                    f"Keyword '{keyword}': appears a second time (first on line "
                    f"{seen[keyword] + 1}).",
                    "Each keyword may appear at most once (CBF specification, "
                    "appendix B).",
                )
            self.check_order(index, keyword, seen, data_start)
            seen[keyword] = index
            if keyword in _DATA and data_start is None:
                data_start = index
            if keyword == "CHANGE":
                warnings.warn(
                    f"CBF file, line {index + 1}: keyword 'CHANGE' starts a hotstart "
                    "sequence; only the first problem instance is read.",
                    MisdpWarning,
                    skip_file_prefixes=(_PACKAGE_DIR,),
                )
                break  # spec 2.3: may be read as the end of the file
            self.item(index, keyword)
        if "VER" not in seen:
            raise self.error(
                len(self.lines) - 1,
                "CBF file: the keyword 'VER' is missing.",
                "A CBF file starts with the lines 'VER' and '2'.",
            )
        if "OBJSENSE" not in seen:
            raise self.error(
                len(self.lines) - 1, "CBF file: the keyword 'OBJSENSE' is missing."
            )
        return self.file

    def keyword(self, index: int) -> str:
        """Return the keyword on line ``index``, which must be the only token."""
        tokens = self.lines[index].split()
        if len(tokens) == 1 and tokens[0] in _RANK1:
            raise self.unsupported(
                index, f"Keyword '{tokens[0]}': rank-1 constraints are not supported."
            )
        if len(tokens) == 1 and tokens[0] in _POWER:
            raise self.unsupported(
                index,
                f"Keyword '{tokens[0]}': power cones (CBF version 3) are not "
                "supported.",
            )
        if len(tokens) == 1 and tokens[0] in _KEYWORDS:
            return tokens[0]
        if len(tokens) == 1 and tokens[0].upper() in _KEYWORDS:
            hint = f"Keywords are case sensitive; did you mean '{tokens[0].upper()}'?"
        elif _REAL.fullmatch(tokens[0]):
            hint = "The previous item may have more lines than its header announces."
        else:
            hint = None
        text = self.lines[index].strip()
        raise self.error(index, f"CBF file: expected a keyword, found '{text}'.", hint)

    def check_order(
        self, index: int, keyword: str, seen: dict[str, int], data_start: int | None
    ) -> None:
        """Check the information groups (spec 2.2) and the remarks of appendix B."""
        if keyword in _STRUCTURE and data_start is not None:
            raise self.error(
                index,
                f"Keyword '{keyword}': describes the problem structure and must come "
                f"before the problem data (keyword '{self.lines[data_start].strip()}' "
                f"on line {data_start + 1}).",
            )
        if keyword in _DATA and "OBJSENSE" not in seen:
            raise self.error(
                index,
                f"Keyword '{keyword}': the keyword 'OBJSENSE' must come before the "
                "problem data.",
                "OBJSENSE must appear exactly once (CBF specification, appendix B).",
            )
        if keyword == "INT" and "VAR" not in seen:
            raise self.error(index, "Keyword 'INT': must come after 'VAR'.")
        if keyword in ("VAR", "PSDVAR"):
            for later in ("CON", "PSDCON"):
                if later in seen:
                    raise self.error(
                        index,
                        f"Keyword '{keyword}': must come before '{later}' (line "
                        f"{seen[later] + 1}).",
                    )

    def item(self, index: int, keyword: str) -> None:
        """Read header and body of ``keyword`` (keyword line at ``index``)."""
        file = self.file
        if keyword == "VER":
            line, (token,) = self.tokens(keyword, "the version number", "i")
            file.version = int(token)
            if file.version < 1:
                raise self.error(line, f"Keyword 'VER': invalid version {token}.")
            if file.version > _VERSION:
                raise self.unsupported(
                    line,
                    f"Keyword 'VER': CBF version {file.version} is not supported; "
                    f"misdp reads versions 1 to {_VERSION}.",
                )
        elif keyword == "OBJSENSE":
            line, (file.sense,) = self.tokens(keyword, "MIN or MAX", "s")
            if file.sense not in ("MIN", "MAX"):
                raise self.error(
                    line,
                    f"Keyword 'OBJSENSE': expected MIN or MAX, found '{file.sense}'.",
                )
        elif keyword == "OBJBCOORD":
            line, (token,) = self.tokens(keyword, "the objective constant", "r")
            file.objbcoord = self.real(line, keyword, token)
        elif keyword in ("VAR", "CON"):
            self.cones(keyword)
        elif keyword in ("PSDVAR", "PSDCON", "INT"):
            self.int_list(keyword)
        else:
            self.coordinates(keyword)

    def cones(self, keyword: str) -> None:
        """Read a ``VAR`` or ``CON`` item: total count, then one cone per line."""
        what = "variables" if keyword == "VAR" else "constraints"
        header, (total_token, ndomains_token) = self.tokens(
            keyword, f"the number of {what} and cones", "ii"
        )
        total = self.count(keyword, header, total_token, f"number of {what}")
        ndomains = self.count(keyword, header, ndomains_token, "number of cones")
        cones = self.file.var if keyword == "VAR" else self.file.con
        for _ in range(ndomains):
            line, (name, size_token) = self.tokens(keyword, "a cone and its size", "si")
            if _POWER_CONE.fullmatch(name):
                raise self.unsupported(
                    line,
                    f"Keyword '{keyword}': cone '{name}' is a power cone (CBF version "
                    "3); power cones are not supported.",
                )
            if name not in _CONE_NAMES:
                raise self.error(line, f"Keyword '{keyword}': unknown cone '{name}'.")
            # size 0 is tolerated: CBF-pythonic writes empty L+ and L- cones
            size = self.count(keyword, line, size_token, "cone size")
            cones.append(_Cone(name, size, line + 1, self.lines[line]))
        held = sum(cone.size for cone in cones)
        if held != total:
            raise self.error(
                header,
                f"Keyword '{keyword}': the header announces {total} {what}, but the "
                f"cones hold {held}.",
            )
        if total > _MAX_SCALARS:
            raise self.unsupported(
                header,
                f"Keyword '{keyword}': {total} {what} are more than misdp reads "
                f"({_MAX_SCALARS}).",
            )
        self.counts[keyword] = total

    def int_list(self, keyword: str) -> None:
        """Read ``PSDVAR``, ``PSDCON`` (matrix sizes) or ``INT`` (variable indices)."""
        what = "a matrix size" if keyword != "INT" else "a variable index"
        header, (token,) = self.tokens(keyword, "the number of entries", "i")
        if keyword == "INT":
            values = self.file.integers
        else:
            values = self.file.psdvar if keyword == "PSDVAR" else self.file.psdcon
        first_line: dict[int, int] = {}
        entries = 0  # PSDVAR, PSDCON: lower-triangle entries, n(n+1)/2 per matrix
        for _ in range(self.count(keyword, header, token, "number of entries")):
            line, (value_token,) = self.tokens(keyword, what, "i")
            value = int(value_token)
            if keyword != "INT" and value < 1:
                raise self.error(
                    line, f"Keyword '{keyword}': matrix size {value} is not positive."
                )
            if keyword != "INT":
                # before _build makes a variable of each PSDVAR entry, and before
                # an export lays out a PSDCON block entry by entry
                entries += value * (value + 1) // 2
                if entries > _MAX_SCALARS:
                    unit = "scalar variables" if keyword == "PSDVAR" else "entries"
                    raise self.unsupported(
                        line,
                        f"Keyword '{keyword}': the matrices up to here hold {entries} "
                        f"{unit}, more than misdp reads ({_MAX_SCALARS}).",
                    )
            if keyword == "INT":
                self.check_index(line, keyword, "VAR", value)
                if value in first_line:
                    raise self.error(
                        line,
                        f"Keyword 'INT': variable {value} is listed twice (first on "
                        f"line {first_line[value] + 1}).",
                    )
                first_line[value] = line
            values.append(value)
        if keyword != "INT":
            self.counts[keyword] = len(values)

    def check_index(
        self, line: int, keyword: str, declared_by: str, value: int
    ) -> None:
        """Check that ``value`` indexes an element declared by ``declared_by``."""
        size = self.counts.get(declared_by, 0)
        if not 0 <= value < size:
            name = _INDEX_NAMES[declared_by]
            raise self.error(
                line,
                f"Keyword '{keyword}': {name} index {value} is out of range; the file "
                f"declares {size} {name}s ('{declared_by}').",
            )

    def coordinates(self, keyword: str) -> None:
        """Read a coordinate keyword such as ``ACOORD`` or ``HCOORD``."""
        declared_by, matrix = _COORDS[keyword]
        kinds = "i" * (len(declared_by) + (2 if matrix else 0)) + "r"
        header, (token,) = self.tokens(keyword, "the number of entries", "i")
        entries: dict[tuple[int, ...], float] = {}
        self.file.coords[keyword] = entries
        first_line: dict[tuple[int, ...], int] = {}
        for _ in range(self.count(keyword, header, token, "number of entries")):
            line, tokens = self.tokens(keyword, "an entry", kinds)
            key = [int(t) for t in tokens[:-1]]
            for position, owner in enumerate(declared_by):
                self.check_index(line, keyword, owner, key[position])
            if matrix is not None:
                block = key[declared_by.index(matrix)]
                size = (self.file.psdvar if matrix == "PSDVAR" else self.file.psdcon)[
                    block
                ]
                row, col = key[-2:]
                if not (0 <= row < size and 0 <= col < size):
                    raise self.error(
                        line,
                        f"Keyword '{keyword}': matrix entry ({row}, {col}) is out of "
                        f"range for {_INDEX_NAMES[matrix]} {block} of size {size}.",
                    )
                if row < col:
                    key[-2:] = [col, row]  # spec 3.2: symmetric, store lower triangle
            coordinate = tuple(key)
            if coordinate in first_line:
                raise self.error(
                    line,
                    f"Keyword '{keyword}': the entry {coordinate} appears twice "
                    f"(first on line {first_line[coordinate] + 1}).",
                    "Duplicate or transposed coordinates are an error (CBF "
                    "specification, section 3.2).",
                )
            first_line[coordinate] = line
            entries[coordinate] = self.real(line, keyword, tokens[-1])
            if (
                matrix == "PSDVAR"
                and row != col
                and math.isinf(2 * entries[coordinate])
            ):
                raise self.unsupported(  # _build doubles it (pitfall 7)
                    line,
                    f"Keyword '{keyword}': '{tokens[-1]}' is too large for a 64-bit "
                    "float once doubled for an off-diagonal entry.",
                )


def _parse_cbf(text: str) -> _CbfFile:
    """Check the structure of CBF ``text`` and return its content.

    Raises
    ------
    CbfParseError
        The text is not valid CBF (spec sections 2 and 3, appendix B).
    CbfUnsupportedError
        ``VER`` is above 3, a power cone (``POWCONES``, ``POW*CONES``,
        ``@k:POW``, ``@k:POW*``) or a SCIP-SDP rank-1 keyword appears, a
        number is too large for a 64-bit float, or the file declares more than
        ``_MAX_SCALARS`` variables, rows or matrix entries.
    """
    return _Parser(text).parse()


# problems of the annotated IR shown in the warning: a matrix annotation that does not
# fit has one per entry, and a few kB of file gave megabytes of text (#326)
_SHOWN_PROBLEMS = 10


def _shortened(exc: Exception) -> str:
    """Return ``str(exc)``, with the first ``_SHOWN_PROBLEMS`` problems only."""
    if not isinstance(exc, IRValidationError) or len(exc.problems) <= _SHOWN_PROBLEMS:
        return str(exc)
    lines = [f"ProblemIR is invalid ({len(exc.problems)} problems):"]
    lines += [f"- {problem}" for problem in exc.problems[:_SHOWN_PROBLEMS]]
    lines.append(f"- ... and {len(exc.problems) - _SHOWN_PROBLEMS} more")
    return "\n".join(lines)


class _MismatchError(Exception):
    """The annotation block does not fit the CBF data, so it cannot be applied."""


def _cones(keyword: str, cones: list[_Cone]) -> list[str]:
    """Return the cone of every variable or constraint; reject unsupported cones."""
    for cone in cones:
        if cone.name not in _VAR_BOUNDS:
            raise CbfUnsupportedError(
                f"Keyword '{keyword}': cone '{cone.name}' is not supported; misdp "
                "reads only the cones F, L+, L- and L=.",
                line_number=cone.line_number,
                line=cone.line,
            )
    return [cone.name for cone in cones for _ in range(cone.size)]


def _nonzero(entries: dict[int, float]) -> tuple[tuple[int, float], ...]:
    """Return ``(index, value)`` pairs sorted by index, without zeros (I2)."""
    return tuple((j, v) for j, v in sorted(entries.items()) if v != 0.0)


def _entry(k: int, m: int) -> int:
    """Offset of the lower-triangle entry ``(k, m)``, ``k >= m`` (I6 order)."""
    return k * (k + 1) // 2 + m


def _lowered(
    first: list[int], t: int, k: int, m: int, value: float
) -> tuple[int, float]:
    """Return the variable and coefficient of entry ``(k, m)`` of ``PSDVAR`` ``t``."""
    # <F, X> sums over both triangles, so an off-diagonal value counts twice
    # (spec 3.1, pitfall 7)
    return first[t] + _entry(k, m), value if k == m else 2 * value


def _linear_data(
    file: _CbfFile, first: list[int], n_rows: int
) -> tuple[dict[int, float], list[tuple[tuple[int, float], ...]], list[float]]:
    """Return the objective, the row coefficients and the row constants of ``file``."""
    coords = file.coords
    objective = {j: v for (j,), v in coords.get("OBJACOORD", {}).items()}
    for (t, k, m), v in coords.get("OBJFCOORD", {}).items():
        var, value = _lowered(first, t, k, m, v)
        objective[var] = value
    coeffs: list[dict[int, float]] = [{} for _ in range(n_rows)]
    for (i, j), v in coords.get("ACOORD", {}).items():
        coeffs[i][j] = v
    for (i, t, k, m), v in coords.get("FCOORD", {}).items():
        var, value = _lowered(first, t, k, m, v)
        coeffs[i][var] = value
    rows = [_nonzero(row) for row in coeffs]
    consts = [0.0] * n_rows
    for (i,), v in coords.get("BCOORD", {}).items():
        consts[i] = v
    return objective, rows, consts


def _fold_bound_rows(
    notes: Annotations,
    bounds: list[tuple[float, float]],
    row_cones: list[str],
    rows: list[tuple[tuple[int, float], ...]],
    consts: list[float],
) -> set[int]:
    """Tighten ``bounds`` by the rows ``notes`` mark as bounds; return those rows."""
    folded: set[int] = set()
    for i, (bound, j) in notes.bound_rows.items():
        cone = "L+" if bound == "lb" else "L-"
        if i >= len(rows) or row_cones[i] != cone or rows[i] != ((j, 1.0),):
            raise _MismatchError(f"file row {i} is not a bound row of variable {j}")
        value = 0.0 - consts[i]  # x_j + b >= 0 means x_j >= -b; "0.0 -" avoids -0.0
        lb, ub = bounds[j]
        bounds[j] = (max(lb, value), ub) if bound == "lb" else (lb, min(ub, value))
        folded.add(i)
    return folded


def _kept_rows(
    file: _CbfFile,
    notes: Annotations,
    row_cones: list[str],
    folded: set[int],
    n_vars: int,
) -> list[int]:
    """Return the file rows that become IR rows, in I10 order; check ``notes`` fit."""
    order = list(_ROW_CONES)
    kept = [i for i, cone in enumerate(row_cones) if cone != "F" and i not in folded]
    kept.sort(key=lambda i: order.index(row_cones[i]))  # I10; the sort is stable
    rows_kept = set(kept)
    for i in notes.row_names:
        if i not in rows_kept:
            raise _MismatchError(f"file row {i} is not a constraint row")
    # Master 5.5: one misdp-row line per file row. A missing one (deleted, skipped by
    # decode, or a row added by hand) would shift the IR rows that groups refer to.
    if notes != Annotations() and len(notes.row_names) + len(folded) != len(
        [cone for cone in row_cones if cone != "F"]
    ):
        raise _MismatchError("the annotations do not name every row of the file")
    for j in notes.var_names:
        if j >= n_vars:
            raise _MismatchError(f"variable {j} does not exist in the file")
    for k in notes.psd_names:
        if k >= len(file.psdcon):
            raise _MismatchError(f"PSD block {k} does not exist in the file")
    return kept


def _psd_blocks(
    file: _CbfFile, notes: Annotations, first: list[int]
) -> tuple[list[PsdBlock], tuple[MatrixVarInfo, ...]]:
    """Return the PSD blocks (``PSDCON``, then ``PSDVAR``) and the matrix variables."""
    h: list[list[tuple[int, int, int, float]]] = [[] for _ in file.psdcon]
    for (k, j, row, col), v in file.coords.get("HCOORD", {}).items():
        if v != 0.0:
            h[k].append((j, row, col, v))
    d: list[list[tuple[int, int, float]]] = [[] for _ in file.psdcon]
    for (k, row, col), v in file.coords.get("DCOORD", {}).items():
        if v != 0.0:
            d[k].append((row, col, v))
    # master 6 (plan PR #37): a block without variables stays, with an empty h
    blocks = [
        PsdBlock(
            notes.psd_names.get(k, f"psd{k}"),
            size,
            tuple(sorted(h[k])),
            tuple(sorted(d[k])),
        )
        for k, size in enumerate(file.psdcon)
    ]
    for t, size in enumerate(file.psdvar):
        entries = [(k, m) for k in range(size) for m in range(k + 1)]
        h_t = tuple((first[t] + _entry(k, m), k, m, 1.0) for k, m in entries)
        blocks.append(PsdBlock(f"PSDVAR{t}", size, h_t))
    matrices = tuple(
        MatrixVarInfo(f"PSDVAR{t}", size, first[t], tuple(range(size)))
        for t, size in enumerate(file.psdvar)
    )
    return blocks, matrices


def _build(file: _CbfFile, notes: Annotations, name: str) -> ProblemIR:
    """Build the problem of ``file`` and apply the annotations ``notes``.

    Scalar variables keep their file order. Each ``PSDVAR`` ``t`` of size ``n``
    follows as ``n(n+1)/2`` free variables ``PSDVAR{t}[k,m]`` (``k >= m``, in the
    order of ``MatrixVarInfo``) and a PSD block ``PSDVAR{t}`` that
    makes the matrix of these variables PSD; the ``PSDCON`` blocks come first, so
    block indices match the file. Rows keep their file order within each cone
    (I10); rows in the free cone ``F`` are dropped.

    Raises
    ------
    CbfUnsupportedError
        A ``VAR`` or ``CON`` cone other than F, L+, L- and L=.
    _MismatchError
        ``notes`` name a variable, row or block the file does not have, or mark a
        row as a bound that is not ``x_j - b`` in the matching cone.
    """
    var_cones = _cones("VAR", file.var)
    row_cones = _cones("CON", file.con)
    first: list[int] = []  # index of the first variable of each PSDVAR
    names = [f"x{j}" for j in range(len(var_cones))]
    for t, size in enumerate(file.psdvar):
        first.append(len(names))
        names += [f"PSDVAR{t}[{k},{m}]" for k in range(size) for m in range(k + 1)]
    objective, rows, consts = _linear_data(file, first, len(row_cones))

    # Bounds come from the VAR cone and from rows the annotations mark as bounds (W4).
    bounds = [_VAR_BOUNDS[cone] for cone in var_cones]
    bounds += [(-math.inf, math.inf)] * (len(names) - len(var_cones))
    folded = _fold_bound_rows(notes, bounds, row_cones, rows, consts)
    kept = _kept_rows(file, notes, row_cones, folded, len(names))

    integers = set(file.integers)
    variables = tuple(
        VarInfo(notes.var_names.get(j, default), j in integers, lb, ub)
        for j, (default, (lb, ub)) in enumerate(zip(names, bounds, strict=True))
    )
    ir_rows = tuple(
        LinearRow(
            notes.row_names.get(i, f"r{r}"),
            _ROW_CONES[row_cones[i]],
            rows[i],
            consts[i],
        )
        for r, i in enumerate(kept)
    )
    blocks, matrices = _psd_blocks(file, notes, first)

    objective_items = _nonzero(objective)
    # W11 writes OBJSENSE MIN for a feasibility problem, so MAX means "maximize 0"
    has_objective = (
        bool(objective_items) or file.objbcoord != 0.0 or file.sense == "MAX"
    )
    sense: Sense = "MAX" if file.sense == "MAX" else "MIN"
    if not has_objective and notes.has_objective is not None:
        # W11 writes no objective data and OBJSENSE MIN for a feasibility problem,
        # and none for "minimize 0"; only the annotations tell them apart
        has_objective = notes.has_objective
        sense = notes.sense or sense
    return ProblemIR(
        name=name if notes.name is None else notes.name,
        sense=sense,
        variables=variables,
        objective=objective_items,
        objective_const=file.objbcoord,
        has_objective=has_objective,
        rows=ir_rows,
        psd=tuple(blocks),
        vector_vars=tuple(notes.vector_vars),
        matrix_vars=tuple(notes.matrix_vars) + matrices,
        groups=tuple(notes.groups),
    )


def _read_text(source: str | os.PathLike[str]) -> str:
    """Return the CBF text of ``source`` (a file name, path or CBF text)."""
    if isinstance(source, str) and not (
        source.lower().endswith(".cbf") or os.path.isfile(source)
    ):
        return source
    # Spec 2.4: UTF-8 only in comments. surrogateescape keeps undecodable bytes as one
    # character each, so line lengths stay exact and such bytes fail the ASCII check.
    return Path(source).read_bytes().decode("utf-8", errors="surrogateescape")


def _byte_length(line: str) -> int:
    """Return the length of ``line`` in the bytes of the file it came from."""
    try:
        return len(line.encode("utf-8", "surrogateescape"))
    except UnicodeEncodeError:  # a lone surrogate in str input: count it as one byte
        return len(line.encode("utf-8", "replace"))


def read_cbf(source: str | os.PathLike[str], *, trust_latex: bool = False) -> ProblemIR:
    """Read a CBF file (versions 1 to 3, without power cones) from a file or a string.

    Parameters
    ----------
    source : str or path-like
        A path-like object is always a file. A ``str`` is a file name if that
        file exists or the string ends with ``.cbf`` (any case); otherwise it is
        CBF text.
    trust_latex : bool, default False
        Keep the LaTeX of constraint groups from the annotations. Group LaTeX is
        untrusted input: ``to_latex`` prints it verbatim, so a foreign file could put
        any TeX into a document you compile (issue #97). Pass ``True`` only for files
        you trust, such as your own.

    Returns
    -------
    ProblemIR
        The problem, validated. Annotation comments, if present,
        restore the names, vector and matrix variables, groups and bounds.
        Otherwise variables are named ``x0, x1, ...``, rows ``r0, ...`` and blocks
        ``psd0, ...``, bound-like rows stay rows, and the model is named after the
        file (``"model"`` for CBF text). Each ``PSDVAR`` ``t`` becomes free
        variables ``PSDVAR{t}[k,m]``, a matrix variable and a PSD block
        ``PSDVAR{t}``. Without ``trust_latex=True`` every group's ``latex`` is
        ``None``; group names, rows and blocks are kept.

    Raises
    ------
    CbfParseError
        The file is not valid CBF.
    CbfUnsupportedError
        The file uses a feature misdp cannot represent (e.g. second-order cones),
        or it declares more than 10**6 scalar variables, rows, variables from
        ``PSDVAR`` matrices or lower-triangle entries of ``PSDCON`` matrices
        (issue #114).

    Warns
    -----
    MisdpWarning
        Rows in the free cone ``F`` are dropped; annotations that do not fit the
        problem are ignored; group LaTeX is dropped (one warning per file, only
        without ``trust_latex=True`` and if a group has LaTeX).
    """
    text = _read_text(source)
    file = _parse_cbf(text)
    name = "model" if text is source else Path(source).stem
    notes = decode([line for _, line in file.comments])
    try:
        ir = _build(file, notes, name)
        ir.validate()
    except (_MismatchError, IRValidationError) as exc:
        if notes == Annotations():
            raise  # without annotations every parsed file gives a valid IR
        warnings.warn(
            f"CBF file: the misdp annotations do not fit the problem and are "
            f"ignored ({_shortened(exc)}). Default names are used and bound rows "
            "stay rows.",
            MisdpWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
        ir = _build(file, Annotations(), name)
        ir.validate()
    dropped = [group.name for group in ir.groups if group.latex is not None]
    if dropped and not trust_latex:
        groups = tuple(replace(group, latex=None) for group in ir.groups)
        ir = replace(ir, groups=groups)
        names = ", ".join(map(repr, dropped[:3]))
        more = ", ..." if len(dropped) > 3 else ""
        warnings.warn(
            f"CBF file: the LaTeX of {len(dropped)} constraint group(s) "
            f"({names}{more}) is dropped; names, rows and blocks are kept. "
            "Group LaTeX from a file is untrusted input. For a file you trust, pass "
            "trust_latex=True (command line: --trust-latex).",
            MisdpWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
    free = [cone for cone in file.con if cone.name == "F" and cone.size]
    if free:
        warnings.warn(
            f"CBF file, line {free[0].line_number}: "
            f"{sum(cone.size for cone in free)} constraint(s) in the free cone 'F' "
            "are dropped; they do not restrict the problem.",
            MisdpWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
    return ir
