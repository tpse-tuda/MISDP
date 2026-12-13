r"""Export a ``ProblemIR`` as LaTeX.

The result is one ``align*`` environment (packages ``amsmath`` and ``amssymb``):
the objective, then ``\text{s.t.}`` with the constraints in the order
``ir_to_model`` adds them, then the variable domains, then the matrices of large PSD
blocks under ``\text{where}``. A group with LaTeX
source prints that source as one line, unchanged, unless it uses a TeX command that
reads or writes files or runs programs (issue #67) or leaves the ``align*`` (issue
#92); such a group prints its rows instead, with a warning. Every other name and
label is escaped, so names cannot inject LaTeX commands.

The IR stores a row as ``lhs - rhs`` in a cone, so the side a term was written on
is lost. Rows print with positive terms on the left and negative terms on the
right: ``2*y <= x`` prints as ``2 y \le x``, while ``x - y <= 3`` prints as
``x \le y + 3``.

A PSD block prints as ``X \succeq 0`` when it is exactly a matrix variable, as an
explicit matrix when it is small and no entry holds more than 10 variables, or
when no entry holds more than one variable, and otherwise as
``y_{0} A^{(1)} + \dots + A^{(m)} \succeq 0`` with every ``A^{(k)}``
(the constant last) listed under ``\text{where}``. An explicit matrix wider than
the page of an ``article`` takes the sum form too, if its ``A^{(k)}`` fit.

Long sums continue on a new line once the line would get wider than that page
(issue #267). Widths are estimated from the characters (``_width``), so a
line of capitals, an explicit matrix near the page width, a matrix too wide in
both forms, or a single term wider than a line (it gets a line of its own) can
still run past the margin.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from collections import Counter

import misdp
from misdp.errors import MisdpWarning
from misdp.export.rebuild import _ordered_units
from misdp.ir import Group, MatrixVarInfo, ProblemIR, VectorVarInfo

__all__ = ["to_latex"]

_CONES = {"L=": "=", "L+": r"\ge", "L-": r"\le"}
_FLIP = {"=": "=", r"\ge": r"\le", r"\le": r"\ge"}
# text-mode escapes; < > | print as other glyphs in the default OT1 encoding
_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "|": r"\textbar{}",
}
_MAX_BMATRIX = 10  # amsmath's MaxMatrixCols; wider matrices use an array
# Estimated width in pt (see _width) that one line of the right align* column may
# fill (#267): an article page is 345 pt wide, and the widest left column,
# "\text{where} \quad", takes 36 pt. 270 leaves room for the estimate's error of up
# to 15 % (capitals in \mathit names are wider than average).
_WIDTH = 270.0
# A matrix (explicit, or one listed A^{(k)}) counts as fitting while its estimate
# is at most the page's line width (review of #279). The estimate of a matrix is
# mostly 4 to 7 % high (measured with pdflatex), which about makes up for the left
# column of 23 pt (\text{s.t.}) to 36 pt (\text{where}); one near this edge can
# still run over by up to about 35 pt.
_PAGE = 345.0
# at most this many variables in one entry of an explicit matrix: entries do not
# wrap, and about 700 terms exceed TeX's maxdimen
_PER_ENTRY = 10
_PREAMBLE = (
    "\\documentclass{article}\n"
    "\\usepackage{amsmath}\n"
    "\\usepackage{amssymb}\n"
    "\\allowdisplaybreaks\n"  # long problems may break across pages
    "\\begin{document}\n"
)

# Group LaTeX may come from a foreign CBF file. These TeX commands read, test or write
# files, run programs or Lua, or build and re-read command names (which hides the
# others); a group using one prints its rows instead. Not complete: see the to_latex
# notes.
_DENIED = frozenset(
    {
        *("write", "immediate", "openout", "special"),
        *("input", "include", "InputIfFileExists", "openin", "read", "readline"),
        *("lstinputlisting", "verbatiminput", "inputminted", "filecontents"),
        *("pdffiledump", "filedump", "pdfobj", "pdfximage", "saveimageresource"),
        *("pdfextension", "directlua", "latelua", "luaexec", "luadirect", "luacode"),
        *("VerbatimInput", "BVerbatimInput", "LVerbatimInput", "catcode"),
        *("makeatletter", "ExplSyntaxOn", "csname"),
        *("UseName", "ExpandArgs", "scantokens", "csuse"),
        # LuaTeX variants of \csname, \scantokens and \catcode
        *("ifcsname", "lastnamedcs", "begincsname", "scantextokens", "catcodetable"),
        # case changes: \lowercase{\begin{INPUT}} runs \begin{input}
        *("lowercase", "uppercase", "lccode", "uccode", "MakeLowercase"),
        *("MakeUppercase", "MakeTextLowercase", "MakeTextUppercase"),
        # file tests, metadata and embedding (issue #80): pdfTeX, XeTeX, kernel
        *("pdfmdfivesum", "pdffilesize", "pdffilemoddate", "pdfmapfile", "pdfmapline"),
        *("mdfivesum", "filesize", "filemoddate"),
        *("XeTeXpdffile", "XeTeXpicfile", "XeTeXpdfpagecount"),
        *("IfFileExists", "expandableinput", "bibliography"),
        # LuaTeX calls the kernel's Lua file functions by number (6 = filesize, ...)
        *("luafunction", "luafunctioncall", "luadef", "lateluafunction"),
        *("luabytecode", "luabytecodecall"),
        # name builders that reach any denied command: etoolbox, expl3 catcodes
        *("letcs", "csletcs", "csexpandonce"),
        *("ProvidesExplFile", "ProvidesExplPackage", "ProvidesExplClass"),
        # common packages that read or embed files from the document body
        *("includegraphics", "adjustimage", "adjincludegraphics", "includepdf"),
        *("includepdfmerge", "CatchFileDef", "CatchFileEdef", "import", "subimport"),
        *("inputfrom", "subinputfrom", "includefrom", "subincludefrom", "subfile"),
        *("subfileinclude", "includestandalone", "includesvg", "includeinkscape"),
        *("epsfbox", "epsffile", "epsfig", "psfig", "animategraphics", "includemedia"),
        *("embedfile", "attachfile", "textattachfile", "externaldocument"),
        *("externalcitedocument", "verbatimtabinput", "listinginput"),
        *("boxedverbatiminput", "tcbinputlisting", "tcbincludepdf"),
        *("tcbincludegraphics", "tcbuselistingtext", "tcbusetemp", "tcbiffileprocess"),
        *("pgfimage", "pgfdeclareimage", "pgfdeclaremask", "pgfplotxyfile", "addplot"),
        *("pgfplotsiffileexists", "pgfplotstableread", "pgfplotstabletypeset"),
        *("pgfplotstabletypesetfile", "csvreader", "csvloop", "csvautotabular"),
        *("csvautolongtable", "csvautobooktabular", "csvautobooklongtable"),
        *("csvautotabularray", "csvautolongtabularray", "DTLloaddb", "DTLread"),
        *("DTLloadrawdb", "DTLloaddbtex"),
        # .aux writers and readers (issue #92): pdflatex re-reads what they write with
        # @ as a letter, so \label{\string\@@input ...} reads a file on the next run
        *("label", "zlabel", "bibitem", "addcontentsline", "addtocontents"),
        *("ref", "eqref", "pageref"),
        # headings and \captionof write their title to the .toc or .lof the same way
        *("section", "subsection", "subsubsection", "part", "chapter", "captionof"),
    }
)
# environment names are compared in lower case, so \begin{INPUT} counts as \begin{input}
_DENIED_ENVIRONMENTS = frozenset(name.lower() for name in _DENIED)
_DENIED_PATTERN = re.compile(
    r"\^\^"  # ^^5c is a backslash, ^^70 a p: ^^ can spell any command
    # \begin{name} runs \csname name\endcsname, so \begin{input} is \input; a name
    # that is not plain letters may be a macro that expands to one
    r"|\\(?:begin|end)(?![A-Za-z])(?!\s*\{\s*[A-Za-z]+\*?\s*\})"
    r"|\\(?:begin|end)\s*\{\s*([A-Za-z]+)"
    r"|\\([A-Za-z]+)"
)
# half of a UTF-16 pair: Python accepts it in a str (also from JSON), UTF-8 cannot
_SURROGATE = re.compile("[\ud800-\udfff]")
# how TeX reads control sequences, comments and braces with the default catcodes
_TOKEN = re.compile(r"\\(?:[A-Za-z]+|.)|%[^\n\r]*|[{}]", re.DOTALL)
_PACKAGE_DIR = os.path.dirname(os.path.abspath(misdp.__file__))

_Kind = tuple[bool, float, float]  # integer, lb, ub
_FREE: _Kind = (False, -math.inf, math.inf)


def to_latex(
    ir: ProblemIR,
    *,
    standalone: bool = False,
    max_rows_per_group: int = 3,
    max_matrix_size: int = 4,
) -> str:
    r"""Return the problem as LaTeX.

    Parameters
    ----------
    ir : ProblemIR
        The problem.
    standalone : bool, default False
        Return a complete document instead of a formula block.
    max_rows_per_group : int, default 3
        Groups without LaTeX source show at most this many rows (or PSD
        blocks), followed by ``\vdots`` and the number of hidden ones.
    max_matrix_size : int, default 4
        Larger PSD blocks are printed in summation form instead of explicitly,
        unless no entry holds more than one variable. Blocks with more than 10
        variables in one entry use the summation form at any size. An explicit
        matrix wider than an ``article`` page takes the summation form too, if the
        listed matrices fit the page.

    Returns
    -------
    str
        A ``%`` comment line and an ``align*`` environment, or with
        ``standalone=True`` an ``article`` for ``pdflatex``.

    Raises
    ------
    ValueError
        ``max_rows_per_group`` or ``max_matrix_size`` is negative.

    Warns
    -----
    MisdpWarning
        A group's LaTeX uses a command that reads or writes files or runs programs
        (``\write18``, ``\input``, ``\label``, ``\catcode``, ``\csname``, ...), or a
        ``\begin``, ``\end`` or brace without a partner, a ``\par`` or a blank line,
        which would leave the ``align*``, or a lone surrogate such as ``"\ud800"``,
        which no file or terminal can take as UTF-8;
        the group prints its rows instead, as if it had no LaTeX.

    Notes
    -----
    ``read_cbf`` and ``Model.read`` drop group LaTeX from a file unless you pass
    ``trust_latex=True`` (``--trust-latex`` on the command line), so LaTeX from a
    foreign file reaches this function only if you opt in (issue #97). The check for
    dangerous commands described below is a second line of defence for files you
    trust; a model built in Python keeps its group LaTeX.

    misdp never compiles LaTeX itself. Group LaTeX is used as given; a trailing ``%``
    comment in it hides the ``\\`` after it, so the next line joins its line.
    Group LaTeX can come from a CBF file someone else wrote. The check for dangerous
    commands catches the common ones and their spellings with spaces, ``^^`` codes
    and ``\begin{...}``, but TeX offers too many ways around a deny-list for it to be
    complete, and it does not stop endless loops. Package commands are covered only
    for common packages, and some packages read files through options (TikZ
    ``plot file``), which no list of names catches. Compile LaTeX from foreign files
    without shell escape (``pdflatex -no-shell-escape``, not ``-shell-escape``), with
    a time limit, and in a sandbox: even without shell escape, TeX can read, test
    and embed every file the compiling user can read (TeX Live 2026 ignores the
    ``openin_any`` setting). A name that is not an identifier (only CBF files carry
    such names) is set in angle brackets, so ``-1`` cannot read as a number.
    Non-ASCII characters in labels are kept: ``pdflatex`` with the default font
    encoding handles letters such as ``ä``, ``é`` and ``ł``, but not ``ð``, ``ą`` or
    Greek and CJK characters.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model("demo")
    >>> y = m.add_vars(2, "y", vtype="integer")
    >>> _ = m.add_constraint(2 * y[0] <= y[1] + 3)
    >>> m.optimize(y[0] + y[1])
    >>> print(to_latex(m.compile()))  # doctest: +ELLIPSIS
    % Generated by misdp ... from model 'demo'
    \begin{align*}
    \min \quad & y_{0} + y_{1} \\
    \text{s.t.} \quad & 2 y_{0} \le y_{1} + 3 \\
    & y \in \mathbb{Z}^{2}
    \end{align*}
    <BLANKLINE>
    """
    if max_rows_per_group < 0 or max_matrix_size < 0:
        raise ValueError("max_rows_per_group and max_matrix_size must be >= 0")
    # repr keeps the comment on one line whatever the name contains
    header = f"% Generated by misdp {misdp.__version__} from model {ir.name[:100]!r}\n"
    body = _Writer(ir, max_rows_per_group, max_matrix_size).align()
    if standalone:
        return header + _PREAMBLE + body + "\\end{document}\n"
    return header + body


class _Writer:
    def __init__(self, ir: ProblemIR, max_rows: int, max_matrix: int) -> None:
        self.ir, self.max_rows, self.max_matrix = ir, max_rows, max_matrix
        self.refs = _references(ir)  # LaTeX of each variable, by index
        self.where: list[str] = []  # A^{(k)} = ... of large blocks
        # matrix name per diagonal (for tr) and per "X >> 0" block
        self.traces: dict[tuple[int, ...], str] = {}
        self.pure: dict[tuple[int, tuple[tuple[int, int, int, float], ...]], str] = {}
        for info in ir.matrix_vars:
            own = [
                (info.first_var + i * (i + 1) // 2 + j, i, j, 1.0)
                for i in range(info.size)
                for j in range(i + 1)
            ]
            if info.size > 1:
                diagonal = tuple(var for var, i, j, _ in own if i == j)
                self.traces[diagonal] = _name(info.name)
            self.pure[info.size, tuple(own)] = _name(info.name)

    def align(self) -> str:
        ir = self.ir
        if ir.has_objective:
            sense = r"\max" if ir.sense == "MAX" else r"\min"
            objective = _lines(_pieces(self.terms(ir.objective), ir.objective_const))
            lines = [rf"{sense} \quad & {objective}"]
        else:
            lines = [r"\text{find} \quad & \text{a feasible point}"]
        constraints: list[str] = []
        for unit in _ordered_units(ir):
            latex = _group_latex(unit.group) if unit.group is not None else None
            if latex:
                constraints.append(latex)  # user LaTeX, as given
                continue
            shown = unit.members[: self.max_rows] if unit.group else unit.members
            constraints += [
                self.row(k) if kind == "row" else self.block(k) for kind, k in shown
            ]
            hidden = len(unit.members) - len(shown)
            if hidden:
                constraints.append(rf"\vdots \quad \text{{({hidden} more)}}")
        constraints += self.domains()
        for title, items in (
            (r"\text{s.t.}", constraints),
            (r"\text{where}", self.where),
        ):
            lines += [
                (rf"{title} \quad & " if k == 0 else "& ") + item
                for k, item in enumerate(items)
            ]
        return "\\begin{align*}\n" + " \\\\\n".join(lines) + "\n\\end{align*}\n"

    def terms(self, coeffs: tuple[tuple[int, float], ...]) -> list[tuple[float, str]]:
        r"""Coefficients and variables; ``c \operatorname{tr}(X)`` for a trace."""
        matrix = self.traces.get(tuple(var for var, _ in coeffs))
        if matrix is not None and len({coef for _, coef in coeffs}) == 1:
            return [(coeffs[0][1], rf"\operatorname{{tr}}({matrix})")]
        return [(coef, self.refs[var]) for var, coef in coeffs]

    def row(self, k: int) -> str:
        row = self.ir.rows[k]
        terms = self.terms(row.coeffs)
        left = [(c, ref) for c, ref in terms if c > 0]
        right = [(-c, ref) for c, ref in terms if c < 0]
        # left - right + b in K  <=>  left K right - b
        op, const = _CONES[row.cone], -row.const
        if right and not left:  # -right + b in K  <=>  right (flipped K) b
            left, right, op, const = right, [], _FLIP[op], row.const
        right_side = _pieces(right, const)
        return _lines([*_pieces(left, 0.0), f"{op} {right_side[0]}", *right_side[1:]])

    def block(self, k: int) -> str:
        block = self.ir.psd[k]
        n = block.size
        matrix = None if block.d else self.pure.get((n, block.h))
        if matrix is not None:
            return rf"{matrix} \succeq 0"
        crowded = max(Counter((i, j) for _, i, j, _ in block.h).values(), default=0)
        # one variable per entry: listing A^{(k)} never saves space, unless the
        # matrix would be wider than the page (#267)
        if crowded <= 1 or (n <= self.max_matrix and crowded <= _PER_ENTRY):
            terms: dict[tuple[int, int], list[tuple[float, str]]] = {}
            for var, i, j, value in block.h:
                terms.setdefault((i, j), []).append((value, self.refs[var]))
            const = {(i, j): value for i, j, value in block.d}
            entries = [
                [
                    _affine(terms.get(_lower(i, j), []), const.get(_lower(i, j), 0.0))
                    for j in range(n)
                ]
                for i in range(n)
            ]
            # a constant block has no A^{(k)} to list; it prints as it is
            text = _matrix(entries) + r" \succeq 0"
            # the sum form only helps if its listed matrices fit on the page
            numbers = [_number(v) for *_, v in block.h] + [
                _number(v) for *_, v in block.d
            ]
            widest = max(numbers, key=_width, default="0")
            listed = _width("A^{(10)} = ") + _matrix_width([[widest] * n])
            if not block.h or _matrix_width(entries) + _width(r"\succeq 0") <= _PAGE:
                return text
            if listed > _PAGE:  # too wide either way: the shorter source
                return text
        per_var: dict[int, dict[tuple[int, int], float]] = {}
        for var, i, j, value in block.h:  # h is sorted by variable
            per_var.setdefault(var, {})[i, j] = value
        parts = [f"{self.refs[var]} {self.listed(n, m)}" for var, m in per_var.items()]
        if block.d:
            parts.append(self.listed(n, {(i, j): value for i, j, value in block.d}))
        return _lines([parts[0], *(f"+ {part}" for part in parts[1:]), r"\succeq 0"])

    def listed(self, n: int, values: dict[tuple[int, int], float]) -> str:
        r"""Name a matrix ``A^{(k)}`` and list it under ``\text{where}``."""
        # shortcut: dense listings of many large matrices, like one explicit
        # 300x300 block, exceed TeX's main memory (50 dense 30x30 matrices);
        # list only nonzeros or elide entries if that matters
        name = f"A^{{({len(self.where) + 1})}}"
        entries = [
            [_number(values.get(_lower(i, j), 0.0)) for j in range(n)] for i in range(n)
        ]
        self.where.append(f"{name} = {_matrix(entries)}")
        return name

    def domains(self) -> list[str]:
        """Type and bounds of every variable: vectors and matrices, then scalars."""
        ir = self.ir
        lines: list[str] = []
        inside: set[int] = set()
        infos: list[VectorVarInfo | MatrixVarInfo] = [*ir.vector_vars, *ir.matrix_vars]
        for info in sorted(infos, key=lambda info: info.first_var):
            if isinstance(info, MatrixVarInfo):
                shape = rf"^{{{info.size} \times {info.size}}}"
                real = rf"\mathbb{{S}}^{{{info.size}}}"
                count = info.size * (info.size + 1) // 2
            else:
                shape = f"^{{{len(info.labels)}}}"
                real, count = r"\mathbb{R}" + shape, len(info.labels)
            indices = range(info.first_var, info.first_var + count)
            inside.update(indices)
            kinds = {_kind(ir, var) for var in indices}
            if len(kinds) == 1:
                lines.append(_domain(_name(info.name), kinds.pop(), shape, real))
                continue
            # mixed types or bounds: the shape, then the entries by kind
            lines.append(_domain(_name(info.name), _FREE, shape, real))
            lines += self.listing([v for v in indices if _kind(ir, v) != _FREE])
        return lines + self.listing(
            [v for v in range(len(ir.variables)) if v not in inside]
        )

    def listing(self, variables: list[int]) -> list[str]:
        """One domain line per kind, listing the variables of that kind."""
        by_kind: dict[_Kind, list[str]] = {}
        for var in variables:
            by_kind.setdefault(_kind(self.ir, var), []).append(self.refs[var])
        lines = []
        for kind, refs in by_kind.items():
            # _domain may write the list twice (x, y \in \mathbb{Z}, \quad x, y \ge 0):
            # wrap the whole line, with its text glued to the names around it
            template = _domain("\0", kind, "", r"\mathbb{R}", several=len(refs) > 1)
            names = [f"{ref}," for ref in refs[:-1]] + refs[-1:]
            pieces: list[str] = []
            before = ""  # text before the first list, such as "0 \le "
            for k, text in enumerate(template.split("\0")):
                if k:
                    pieces += [before + names[0], *names[1:]]
                if pieces:
                    pieces[-1] += text.rstrip()  # _lines puts a space between
                else:
                    before = text
            lines.append(_lines(pieces))
        return lines


def _group_latex(group: Group) -> str | None:
    """Return the group's LaTeX, or ``None`` with a warning if it uses a denied one."""
    if not group.latex:
        return None
    reason = None
    for match in _DENIED_PATTERN.finditer(group.latex):
        name = match[1] or match[2]
        if (
            name is None
            or name in _DENIED
            or (match[1] is not None and name.lower() in _DENIED_ENVIRONMENTS)
        ):
            if match[1] is not None:
                command = match[0] + "}"  # \begin{INPUT}: \INPUT itself is undefined
            elif name is not None:
                command = "\\" + name
            elif match[0] == "^^":
                command = "^^ character codes"
            else:
                command = f"{match[0]} with a computed environment name"
            reason = (
                f"{command}, which can read or write files or run programs when the "
                "LaTeX is compiled"
            )
            break
    surrogate = _SURROGATE.search(group.latex)
    if reason is None and surrogate:  # a str may hold it, UTF-8 cannot (#268)
        reason = (
            f"the lone surrogate U+{ord(surrogate[0]):04X}, which is no Unicode "
            "character and cannot be written as UTF-8"
        )
    if reason is None:
        unmatched = _unmatched(group.latex)
        if unmatched is None:
            return group.latex
        reason = (
            f"{_UNMATCHED[unmatched]}, which ends the surrounding align* early or "
            "makes it run on"
        )
    warnings.warn(
        f"Group '{group.name}': its LaTeX uses {reason}. The group prints its rows "
        "instead.",
        MisdpWarning,
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
    return None


_UNMATCHED = {
    r"\end": r"\end without a matching \begin",
    "}": "} without a matching {",
    r"\begin": r"\begin without a matching \end",
    "{": "{ without a matching }",
    r"\par": r"\par or a blank line",
}
# a line end, then only blanks or ignored ^^@ up to the next line end or the end of
# the group's LaTeX, after which to_latex may write a line end
_BLANK_LINE = re.compile(r"\n(?:[^\S\n]|\x00)*(?:\n|\Z)")


def _unmatched(latex: str) -> str | None:
    r"""Return ``\end``, ``}``, ``\begin``, ``{`` or ``\par`` if it ends the body early.

    ``\begin``, ``\end`` and the braces count when they have no partner. ``\par``
    stands for the token ``\par`` and for a blank line, which TeX reads as ``\par``:
    ``\collect@@body`` is not ``\long``, so at a ``\par`` TeX abandons the body
    ("Paragraph ended before \align* was complete") and reads the rest afresh too.

    amsmath reads the body of ``align*`` as tokens up to the first ``\end`` that does
    not close a ``\begin`` read before it, whatever the environment names are
    (``\collect@body``), and TeX stops reading that body at a ``}`` that closes no
    ``{``. TeX reads everything after either one afresh, so catcode changes take
    effect there (issue #92). This function counts the four tokens the same way; an
    unclosed ``\begin`` or ``{`` makes the ``align*`` run on into the text after it.
    Like amsmath, whose delimited macro arguments skip braced groups, it counts only
    a ``\begin`` or ``\end`` outside braces: in ``{\begin{x}}\end{x}`` the ``\end``
    has no partner.

    It copies TeX's reading rules for the default catcodes: a backslash and the
    letters after it are one control word (``\beginx`` is not ``\begin``), a
    backslash and any other character are one control symbol (``\\begin`` is ``\\``
    followed by the letters ``begin``; ``\{`` is no brace and ``\%`` no comment), and
    ``%`` starts a comment up to the end of the line, which TeX Live ends at ``\n`` or
    ``\r``. Braces count even inside ``\iffalse ... \fi``, as they do for TeX. It does
    not copy catcode changes or ``^^`` codes (the deny-list refuses those before this
    check runs) and does not expand macros: an ``\end`` that comes from a macro, such
    as ``\let\E\end`` used later as ``\E``, counts where the token ``\end`` is
    written, as it does for amsmath. Letters are ``A``-``Z`` and ``a``-``z``, as for
    pdfTeX; XeTeX and LuaTeX also read other Unicode letters as letters, so for them
    ``\begin`` directly followed by a non-ASCII letter is a different control word.
    The deny-list refuses a ``\begin`` or ``\end`` that is not followed by
    ``{name}``, which covers that case.
    """
    tokens = _TOKEN.findall(latex)
    lines = latex.replace("\r\n", "\n").replace("\r", "\n")
    if r"\par" in tokens or _BLANK_LINE.search(lines):
        return r"\par"
    begins = braces = 0
    for token in tokens:
        if token == "{":
            braces += 1
        elif token == "}":
            braces -= 1
        elif token == r"\begin" and braces == 0:
            begins += 1
        elif token == r"\end" and braces == 0:
            begins -= 1
        if begins < 0 or braces < 0:
            return token
    if begins:
        return r"\begin"
    return "{" if braces else None


# -- names ---------------------------------------------------------------------------

_INTEGER = re.compile(r"-?[0-9]+")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_INDEXED = re.compile(r"([A-Za-z]+)_?([0-9]+)")  # y1, y_1 -> y_{1}


def _symbol(text: str) -> str:
    r"""Render a label: ``x``, digits, ``\mathit{name}`` or ``\text{...}``."""
    if _INTEGER.fullmatch(text) or re.fullmatch("[A-Za-z]", text):
        return text
    if _WORD.fullmatch(text):
        return r"\mathit{" + text.replace("_", r"\_") + "}"
    return _text(text)


def _name(text: str) -> str:
    r"""Render a name; ``\langle \text{-1} \rangle`` if it is no identifier."""
    return _symbol(text) if _WORD.fullmatch(text) else rf"\langle {_text(text)} \rangle"


def _text(text: str) -> str:
    # shortcut: control characters print as ? and '' looks like ", so such names
    # can look alike; make the escaping injective if real models use them
    escaped = "".join(_ESCAPES.get(c, c if c.isprintable() else "?") for c in text)
    return r"\text{" + escaped + "}"


def _references(ir: ProblemIR) -> list[str]:
    """Return the LaTeX of every variable: ``y_{1}``, ``X_{1,0}``, ``X_{10}``."""
    refs = [_name(var.name) for var in ir.variables]
    for k, var in enumerate(ir.variables):
        match = _INDEXED.fullmatch(var.name)
        if match:
            refs[k] = f"{_symbol(match[1])}_{{{match[2]}}}"
    inside: set[int] = set()
    for vector in ir.vector_vars:
        for k, label in enumerate(vector.labels):
            refs[vector.first_var + k] = (
                f"{_name(vector.name)}_{{{_symbol(str(label))}}}"
            )
            inside.add(vector.first_var + k)
    for matrix in ir.matrix_vars:
        labels = [_symbol(str(label)) for label in matrix.labels]
        # X_{10} only if every label is one character: stricter than wp3 task 3
        # (per entry), so all entries of a matrix read alike
        comma = "" if all(len(str(label)) == 1 for label in matrix.labels) else ","
        for i in range(matrix.size):
            for j in range(i + 1):
                entry = matrix.first_var + i * (i + 1) // 2 + j
                refs[entry] = f"{_name(matrix.name)}_{{{labels[i]}{comma}{labels[j]}}}"
                inside.add(entry)
    # a scalar y1 next to y_1 or a vector entry y[1]: keep the names apart
    counts = Counter(refs)
    for k, var in enumerate(ir.variables):
        if k not in inside and counts[refs[k]] > 1:
            refs[k] = _name(var.name)
    counts = Counter(refs)  # names that still collide (escaping) get their index
    return [
        f"{ref}^{{[{k}]}}" if counts[ref] > 1 else ref for k, ref in enumerate(refs)
    ]


# -- numbers and expressions ---------------------------------------------------------


def _number(value: float) -> str:
    r"""``2`` for 2.0, ``0.5``, ``1.5 \cdot 10^{-7}`` for 1.5e-07."""
    value = float(value)
    if value.is_integer() and abs(value) < 1e16:  # repr uses exponents from 1e16
        return str(int(value))
    text = repr(abs(value))
    sign = "-" if value < 0 else ""
    if "e" not in text:
        return sign + text
    mantissa, exponent = text.split("e")
    power = f"10^{{{int(exponent)}}}"
    return sign + (power if mantissa == "1" else rf"{mantissa} \cdot {power}")


def _affine(terms: list[tuple[float, str]], const: float) -> str:
    """``2 x - y + 3``; ``0`` if there is nothing."""
    return " ".join(_pieces(terms, const))


def _pieces(terms: list[tuple[float, str]], const: float) -> list[str]:
    """``["2 x", "- y", "+ 3"]``; ``["0"]`` if there is nothing."""
    pieces: list[str] = []
    for coef, ref in terms:
        scaled = ref if abs(coef) == 1 else f"{_number(abs(coef))} {ref}"
        if pieces:
            pieces.append(f"{'-' if coef < 0 else '+'} {scaled}")
        else:
            pieces.append(f"-{scaled}" if coef < 0 else scaled)
    if not pieces:
        return [_number(const)]
    if const:
        pieces.append(f"{'-' if const < 0 else '+'} {_number(abs(const))}")
    return pieces


def _lines(pieces: list[str]) -> str:
    r"""Join ``pieces`` with spaces, on a new ``align*`` line when one gets too wide.

    A line holds pieces up to an estimated width of ``_WIDTH`` (#267), and at least
    one piece; the lines after the first are indented with ``\qquad``.
    """
    lines: list[list[str]] = [[]]
    width = 0.0
    for piece in pieces:
        if lines[-1] and width + _width(piece) > _WIDTH:
            lines.append([])
            width = _width(r"\qquad")
        lines[-1].append(piece)
        width += _width(piece)
    return " \\\\\n& \\qquad ".join(" ".join(line) for line in lines)


# Rough glyph widths in pt of 10 pt Computer Modern, measured with pdflatex: enough
# to keep lines on the page, not to typeset. Spaces print nothing in math mode.
_SCRIPT = re.compile(r"(?<!\\)[_^](\{(?:[^{}]|\{[^{}]*\})*\}|\\[A-Za-z]+|\\?.)")
_TOKENS = re.compile(r"\\[A-Za-z]+|\\.|.", re.DOTALL)
_TOKEN_WIDTH = {
    **dict.fromkeys(("+", "-"), 12.0),  # with the space of a binary operator
    **dict.fromkeys(("=", r"\le", r"\ge", r"\succeq", r"\in"), 13.4),  # relations
    r"\cdot": 7.2,
    r"\quad": 10.0,
    r"\qquad": 20.0,
    **dict.fromkeys((" ", "{", "}", "&", "\n"), 0.0),
    # print only their argument
    **dict.fromkeys((r"\mathit", r"\text", r"\operatorname", r"\mathbb"), 0.0),
    **dict.fromkeys((r"\left", r"\right"), 0.0),
}
_GLYPH = 5.0  # a lowercase letter, digit or control symbol such as \_
_WIDE_GLYPHS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZmw") | {r"\#", r"\%", r"\&"}
_WIDE_GLYPH = 8.0  # capitals (W is 9.4 pt), m and w, and the escapes \# \% \&
_SCRIPT_SCALE = 0.74  # a sub- or superscript is set at 7 pt


def _width(latex: str) -> float:
    r"""Estimate the printed width of ``latex`` in math mode, in pt.

    Each token counts as in ``_TOKEN_WIDTH``, or as a glyph (``_GLYPH``, or
    ``_WIDE_GLYPH`` for capitals and other wide ones); a sub- or superscript counts
    ``_SCRIPT_SCALE`` of its glyphs. Compared with pdflatex on the sums, names and
    numbers that ``to_latex`` writes, it errs by up to about 15 % either way.
    """
    scripts = 0.0

    def script(match: re.Match[str]) -> str:
        nonlocal scripts
        scripts += _glyphs(match[1]) * _SCRIPT_SCALE
        return ""

    text = _SCRIPT.sub(script, latex)
    return (
        scripts
        + sum(_TOKEN_WIDTH.get(t, 0.0) for t in _TOKENS.findall(text))
        + (_glyphs(text))
    )


def _glyphs(latex: str) -> float:
    """Sum the widths of the glyphs of ``latex``, the tokens not in _TOKEN_WIDTH."""
    tokens = [t for t in _TOKENS.findall(latex) if t not in _TOKEN_WIDTH]
    return sum(_WIDE_GLYPH if t in _WIDE_GLYPHS else _GLYPH for t in tokens)


def _matrix_width(entries: list[list[str]]) -> float:
    """Estimate the width of ``_matrix`` of ``entries`` like ``_width``."""
    columns = list(zip(*entries, strict=True))
    widest = sum(max(_width(entry) for entry in column) for column in columns)
    # 10 pt between columns, brackets and their padding about 20 pt
    return widest + 10.0 * (len(columns) - 1) + 20.0


def _lower(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i >= j else (j, i)


def _matrix(entries: list[list[str]]) -> str:
    rows = [" & ".join(row) for row in entries]
    if len(rows) <= _MAX_BMATRIX:
        return r"\begin{bmatrix} " + r" \\ ".join(rows) + r" \end{bmatrix}"
    # one source line per row: pdfTeX reads at most 200000 characters per line
    body = " \\\\\n".join(rows)
    return rf"\left[\begin{{array}}{{{'c' * len(rows)}}} {body} \end{{array}}\right]"


# -- domains -------------------------------------------------------------------------


def _kind(ir: ProblemIR, var: int) -> _Kind:
    info = ir.variables[var]
    return (info.integer, info.lb, info.ub)


def _domain(
    subject: str, kind: _Kind, shape: str, real: str, *, several: bool = False
) -> str:
    r"""``y \in \mathbb{Z}^{3}``, ``X \in \mathbb{S}^{3}``, ``0 \le x \le 5``."""
    integer, lb, ub = kind
    if integer and (lb, ub) == (0, 1):
        return rf"{subject} \in \{{0,1\}}{shape}"
    parts = []
    bounded = (lb, ub) != (-math.inf, math.inf)
    if integer or shape or not bounded:  # scalars with bounds need no set
        parts.append(rf"{subject} \in " + (r"\mathbb{Z}" + shape if integer else real))
    if lb == ub:
        parts.append(rf"{subject} = {_number(lb)}")
    elif several and lb != -math.inf and ub != math.inf:  # not "0 <= a, b <= 5"
        parts.append(rf"{subject} \in [{_number(lb)}, {_number(ub)}]")
    elif lb != -math.inf and ub != math.inf:
        parts.append(rf"{_number(lb)} \le {subject} \le {_number(ub)}")
    elif lb != -math.inf:
        parts.append(rf"{subject} \ge {_number(lb)}")
    elif ub != math.inf:
        parts.append(rf"{subject} \le {_number(ub)}")
    return r", \quad ".join(parts)
