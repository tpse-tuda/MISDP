"""Tests of the structural CBF parser (WP2 task 3; spec 2.2-2.5, 3.2, appendix B).

Every malformed input must raise ``CbfParseError`` (or ``CbfUnsupportedError``)
pointing at the right 1-based line. Most cases edit one line of ``VALID``, a small
file that uses every keyword; the comments give its line numbers. The cases named
after SCIP-SDP's ``instances/readerrors/`` files reproduce their mistakes.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from misdp.errors import CbfParseError, CbfUnsupportedError, MisdpWarning
from misdp.io import cbf_reader
from misdp.io.cbf_reader import _Cone, _parse_cbf, read_cbf
from misdp.ir import LinearRow, MatrixVarInfo, ProblemIR, PsdBlock, VarInfo

CBF_DIR = Path(__file__).parents[1] / "fixtures" / "cbf"

VALID_LINES = [
    "# a comment before VER",  # 1
    "VER",  # 2
    "2",  # 3
    "",  # 4
    "OBJSENSE",  # 5
    "MIN",  # 6
    "",  # 7
    "PSDVAR",  # 8
    "1",  # 9
    "2",  # 10
    "",  # 11
    "VAR",  # 12
    "3 2",  # 13
    "F 2",  # 14
    "L+ 1",  # 15
    "",  # 16
    "INT",  # 17
    "1",  # 18
    "1",  # 19
    "",  # 20
    "PSDCON",  # 21
    "1",  # 22
    "2",  # 23
    "",  # 24
    "CON",  # 25
    "2 2",  # 26
    "L= 1",  # 27
    "L- 1",  # 28
    "",  # 29
    "OBJFCOORD",  # 30
    "1",  # 31
    "0 1 0 1.0",  # 32
    "",  # 33
    "OBJACOORD",  # 34
    "1",  # 35
    "0 2.5",  # 36
    "",  # 37
    "OBJBCOORD",  # 38
    "-1.5",  # 39
    "",  # 40
    "FCOORD",  # 41
    "1",  # 42
    "0 0 0 1 0.5",  # 43 (upper triangle, stored as row 1, column 0)
    "",  # 44
    "ACOORD",  # 45
    "2",  # 46
    "0 0 1.0",  # 47
    "1 2 -1e-07",  # 48
    "",  # 49
    "BCOORD",  # 50
    "1",  # 51
    "1 3.0",  # 52
    "",  # 53
    "HCOORD",  # 54
    "2",  # 55
    "0 0 1 0 1.0",  # 56
    "0 1 1 1 2.0",  # 57
    "",  # 58
    "DCOORD",  # 59
    "1",  # 60
    "0 0 0 -1.0",  # 61
]
VALID = "\n".join(VALID_LINES) + "\n"
# What read_cbf makes of VALID (step 19): PSDVAR 0 becomes variables 3, 4, 5 and a
# block; its off-diagonal OBJFCOORD 1.0 and FCOORD 0.5 count twice (pitfall 7).
VALID_IR = ProblemIR(
    name="model",
    sense="MIN",
    variables=(
        VarInfo("x0"),
        VarInfo("x1", integer=True),
        VarInfo("x2", lb=0.0),
        VarInfo("PSDVAR0[0,0]"),
        VarInfo("PSDVAR0[1,0]"),
        VarInfo("PSDVAR0[1,1]"),
    ),
    objective=((0, 2.5), (4, 2.0)),
    objective_const=-1.5,
    rows=(
        LinearRow("r0", "L=", ((0, 1.0), (4, 1.0))),
        LinearRow("r1", "L-", ((2, -1e-07),), 3.0),
    ),
    psd=(
        PsdBlock("psd0", 2, ((0, 1, 0, 1.0), (1, 1, 1, 2.0)), ((0, 0, -1.0),)),
        PsdBlock("PSDVAR0", 2, ((3, 0, 0, 1.0), (4, 1, 0, 1.0), (5, 1, 1, 1.0))),
    ),
    matrix_vars=(MatrixVarInfo("PSDVAR0", 2, 3, (0, 1)),),
)


def edit(line_number: int, new: str) -> str:
    """Return ``VALID`` with line ``line_number`` replaced (``new`` may hold \\n)."""
    lines = list(VALID_LINES)
    lines[line_number - 1] = new
    return "\n".join(lines) + "\n"


def cbf(*lines: str) -> str:
    """Join lines into a CBF text."""
    return "\n".join(lines) + "\n"


HEAD = ("VER", "2", "OBJSENSE", "MIN")  # lines 1-4 of the small inline cases


# -- valid input ------------------------------------------------------------------


def test_valid_file_content() -> None:
    f = _parse_cbf(VALID)
    assert (f.version, f.sense) == (2, "MIN")
    assert f.psdvar == [2] and f.psdcon == [2]
    assert f.var == [_Cone("F", 2, 14, "F 2"), _Cone("L+", 1, 15, "L+ 1")]
    assert [(c.name, c.size) for c in f.con] == [("L=", 1), ("L-", 1)]
    assert f.integers == [1]
    assert f.objbcoord == -1.5
    assert f.coords == {
        "OBJFCOORD": {(0, 1, 0): 1.0},
        "OBJACOORD": {(0,): 2.5},
        "FCOORD": {(0, 0, 1, 0): 0.5},
        "ACOORD": {(0, 0): 1.0, (1, 2): -1e-07},
        "BCOORD": {(1,): 3.0},
        "HCOORD": {(0, 0, 1, 0): 1.0, (0, 1, 1, 1): 2.0},
        "DCOORD": {(0, 0, 0): -1.0},
    }
    assert f.comments == [(1, "# a comment before VER")]


@pytest.mark.parametrize("name", ["beispiel_a.cbf", "stable_set_p3.cbf"])
def test_golden_files_parse(name: str) -> None:
    f = _parse_cbf((CBF_DIR / name).read_text(encoding="utf-8"))
    assert f.version == 2 and f.comments == []


def test_layout_variants_parse_the_same() -> None:
    expected = _parse_cbf(VALID)
    crlf = VALID.replace("\n", "\r\n")
    spaced = VALID.replace("0 0 1 0 1.0", " \t0  0\t1 0   1.0 ").replace(
        "\n\n", "\n \n"
    )
    no_final_newline = VALID.rstrip("\n")
    for text in (crlf, spaced, no_final_newline):
        assert _parse_cbf(text) == expected


def test_comments_and_empty_lines_between_items() -> None:
    text = edit(4, "\n# é ünïcödé comment\n   \n\t")
    f = _parse_cbf(text)
    assert f.comments == [(1, "# a comment before VER"), (5, "# é ünïcödé comment")]


def test_lenient_but_valid_input() -> None:
    # VER 1 (SCIP-SDP's readerrors files), empty cones (CBF-pythonic), large values
    # (SCIP-SDP treats |v| >= 1e20 as infinite, CBF does not), the longest line
    text = edit(3, "1").replace("L+ 1", "L+ 1\nL- 0").replace("3 2", "3 3")
    text = text.replace("0 2.5", "0 1e+25") + "#" + "x" * 508 + "\n"
    f = _parse_cbf(text)
    assert f.version == 1 and f.var[-1].size == 0
    assert f.coords["OBJACOORD"] == {(0,): 1e25}


def test_version_3_is_read() -> None:
    # CBF v3 is backwards compatible (format3.pdf); SCIP-SDP writes VER 3
    f = _parse_cbf(edit(3, "3"))
    assert f.version == 3
    assert replace(f, version=2) == _parse_cbf(VALID)


def test_change_stops_reading_with_one_warning() -> None:
    text = VALID + cbf("CHANGE", "ACOORD", "1", "0 0 5.0", "not CBF at all")
    with pytest.warns(MisdpWarning, match="line 62: keyword 'CHANGE'") as record:
        f = _parse_cbf(text)
    assert len(record) == 1
    assert f == _parse_cbf(VALID)


# -- malformed input -------------------------------------------------------------

PARSE_ERRORS = [
    # missing or wrong VER (ver_wrongorder, emptyfile)
    ("empty_file", "", 1, "keyword 'VER' is missing"),
    ("comments_only", cbf("# a", "# b"), 2, "keyword 'VER' is missing"),
    ("ver_not_first", VALID.replace("VER\n2\n", "\n\n"), 5, "must be 'VER'"),
    ("ver_wrongorder", cbf("OBJSENSE", "MIN", "VER", "2"), 1, "must be 'VER'"),
    ("ver_zero", edit(3, "0"), 3, "invalid version 0"),
    ("ver_not_int", edit(3, "2.0"), 3, "'2.0' is not an integer"),
    ("ver_with_value", edit(2, "VER 2"), 2, "expected a keyword, found 'VER 2'"),
    # keywords
    ("lower_case", edit(5, "objsense"), 5, "did you mean 'OBJSENSE'"),
    ("unknown", edit(4, "FOO"), 4, "expected a keyword, found 'FOO'"),
    ("indented_comment", edit(4, "  # x"), 4, "found '# x'"),
    ("duplicate", edit(40, "OBJBCOORD\n1.0"), 40, "appears a second time"),
    ("duplicate_ver", cbf("VER", "2", "VER", "2"), 3, "first on line 1"),
    # order (spec 2.2 and remarks of appendix B)
    ("int_wrongorder", cbf(*HEAD, "INT", "0", "VAR", "1 1", "F 1"), 5, "after 'VAR'"),
    ("var_after_con", cbf(*HEAD, "CON", "0 0", "VAR", "0 0"), 7, "before 'CON'"),
    (
        "psdvar_wrongorder",
        cbf(*HEAD, "PSDCON", "1", "2", "PSDVAR", "1", "2"),
        8,
        "must come before 'PSDCON' (line 5)",
    ),
    (
        "structure_after_data",
        cbf(*HEAD, "VAR", "1 1", "F 1", "OBJACOORD", "0", "CON", "0 0"),
        10,
        "keyword 'OBJACOORD' on line 8",
    ),
    ("data_before_objsense", cbf("VER", "2", "OBJBCOORD", "1.0"), 3, "'OBJSENSE'"),
    ("missing_objsense", cbf("VER", "2", "VAR", "1 1", "F 1"), 5, "OBJSENSE' is miss"),
    # header counts and body length
    (
        "var_wrongsum",
        edit(13, "4 2"),
        13,
        "announces 4 variables, but the cones hold 3",
    ),
    ("negative_count", edit(51, "-1"), 51, "must not be negative"),
    ("negative_cone_size", edit(14, "F -1"), 14, "must not be negative"),
    ("body_too_short_eof", edit(60, "2"), 61, "the file ends where an entry"),
    ("fgets_nocontent", "VER\n2\n\nOBJSENSE", 4, "ends where MIN or MAX"),
    ("bcoord_wrongorder", edit(46, "3"), 49, "found an empty line"),
    (
        "body_too_short_keyword",
        cbf(*HEAD, "VAR", "1 1", "F 1", "OBJACOORD", "2", "0 1.0", "ACOORD", "0"),
        11,
        "found keyword 'ACOORD' where an entry is expected",
    ),
    (
        "int_body_too_short",
        cbf(*HEAD, "VAR", "2 1", "F 2", "INT", "2", "0", "ACOORD", "0"),
        11,
        "found keyword 'ACOORD' where a variable index is expected",
    ),
    (
        "header_missing",
        VALID.replace("ACOORD\n2\n0 0 1.0\n1 2 -1e-07\n\n", "ACOORD\n"),
        46,
        "found keyword 'BCOORD' where the number of entries is expected",
    ),
    ("body_too_long", edit(46, "1"), 48, "found '1 2 -1e-07'"),
    ("comment_in_body", edit(46, "2\n# note"), 47, "found a comment where"),
    ("comment_after_keyword", edit(45, "ACOORD\n# x"), 46, "found a comment"),
    ("empty_line_in_body", edit(22, "1\n"), 23, "found an empty line where"),
    ("too_few_tokens", edit(47, "0 0"), 47, "3 value(s) (INT INT REAL), found 2"),
    ("too_many_tokens", edit(47, "0 0 1.0 7"), 47, "found 4"),
    ("header_tokens", edit(26, "2"), 26, "2 value(s) (INT INT), found 1"),
    # values
    ("psdcon_couldnotread", edit(23, "?"), 23, "'?' is not an integer"),
    ("int_as_float", edit(19, "1.0"), 19, "'1.0' is not an integer"),
    ("int_hex", edit(19, "0x1"), 19, "is not an integer"),
    ("int_underscore", edit(18, "1_0"), 18, "is not an integer"),
    ("real_inf", edit(36, "0 inf"), 36, "'inf' is not a decimal number"),
    ("real_nan", edit(36, "0 nan"), 36, "'nan' is not a decimal number"),
    ("real_comma", edit(36, "0 2,5"), 36, "'2,5' is not a decimal number"),
    ("real_hex", edit(36, "0 0x1p3"), 36, "is not a decimal number"),
    ("objsense", edit(6, "min"), 6, "expected MIN or MAX, found 'min'"),
    ("psd_size_zero", edit(10, "0"), 10, "matrix size 0 is not positive"),
    ("con_wrongtype", edit(27, "H 1"), 27, "unknown cone 'H'"),
    # indices (spec 3.1) and duplicates (spec 3.2)
    ("int_index", edit(19, "3"), 19, "scalar variable index 3 is out of range"),
    ("int_twice", edit(19, "1\n1").replace("INT\n1", "INT\n2"), 20, "listed twice"),
    ("objacoord_wrongvar", edit(36, "-1 2.5"), 36, "variable index -1 is out of"),
    ("acoord_wrongcoeff", edit(48, "1 3 1.0"), 48, "declares 3 scalar variables"),
    ("acoord_row", edit(47, "2 0 1.0"), 47, "scalar constraint index 2"),
    ("bcoord_row", edit(52, "2 1.0"), 52, "scalar constraint index 2"),
    ("fcoord_psdvar", edit(43, "0 1 0 0 1.0"), 43, "PSD variable index 1"),
    ("objfcoord_row", edit(32, "0 -1 1 1.0"), 32, "entry (-1, 1) is out of range"),
    ("hcoord_block", edit(56, "1 0 0 0 1.0"), 56, "PSD constraint index 1"),
    ("hcoord_var", edit(56, "0 3 0 0 1.0"), 56, "scalar variable index 3"),
    ("hcoord_col", edit(56, "0 0 0 2 1.0"), 56, "for PSD constraint 0 of size 2"),
    ("dcoord_row", edit(61, "0 2 0 1.0"), 61, "entry (2, 0) is out of range"),
    ("duplicate_entry", edit(48, "0 0 2.0"), 48, "(0, 0) appears twice (first on"),
    ("transposed_entry", edit(57, "0 0 0 1 3.0"), 57, "(0, 0, 1, 0) appears twice"),
    # characters and line length (spec 2.4)
    ("non_ascii", edit(5, "OBJSENSÉ"), 5, "not printable ASCII"),
    ("nul_byte", edit(47, "0 0 1.0\0"), 47, "not printable ASCII"),
    ("long_comment", edit(1, "#" + "x" * 509), 1, "510 bytes long"),
    ("long_utf8_comment", edit(1, "#" + "é" * 255), 1, "511 bytes long"),
    ("long_data_line", edit(36, "0 " + "1" * 508), 36, "510 bytes long"),
]


@pytest.mark.parametrize(
    ("text", "line_number", "match"),
    [case[1:] for case in PARSE_ERRORS],
    ids=[case[0] for case in PARSE_ERRORS],
)
def test_parse_error_line(text: str, line_number: int, match: str) -> None:
    with pytest.raises(CbfParseError, match=re.escape(match)) as info:
        _parse_cbf(text)
    lines = text.replace("\r", "").split("\n")
    assert info.value.line_number == line_number
    assert info.value.line == lines[line_number - 1]
    assert str(info.value).startswith(f"line {line_number}: ")


@pytest.mark.parametrize(
    ("text", "line_number", "match"),
    [
        (edit(3, "4"), 3, "CBF version 4 is not supported; misdp reads versions 1 to"),
        (edit(4, "\nPOWCONES\n1 2\n2\n0.5\n0.5"), 5, "'POWCONES': power cones"),
        (edit(4, "\nPOW*CONES\n1 2\n2\n0.5\n0.5"), 5, "'POW*CONES': power cones"),
        (edit(15, "@0:POW 1"), 15, "Keyword 'VAR': cone '@0:POW' is a power cone"),
        (edit(28, "@12:POW* 1"), 28, "Keyword 'CON': cone '@12:POW*' is a power"),
        (edit(11, "PSDVARRANK1\n1\n0"), 11, "rank-1 constraints are not supported"),
        (edit(24, "PSDCONRANK1"), 24, "'PSDCONRANK1': rank-1"),
        (edit(36, "0 1e400"), 36, "'1e400' is too large for a 64-bit float"),
    ],
    ids=[
        "version_4",
        "powcones",
        "pow*cones",
        "pow_cone_var",
        "dual_pow_cone_con",
        "psdvarrank1",
        "psdconrank1",
        "real_overflow",
    ],
)
def test_unsupported_line(text: str, line_number: int, match: str) -> None:
    with pytest.raises(CbfUnsupportedError, match=re.escape(match)) as info:
        _parse_cbf(text)
    assert info.value.line_number == line_number
    assert info.value.line == text.split("\n")[line_number - 1]


# -- size cap (issue #114) ----------------------------------------------------------

# keyword -> (lines after HEAD holding exactly 6 scalars, one more, line of the error)
AT_THE_CAP = {
    "VAR": (("VAR", "6 1", "F 6"), ("VAR", "7 1", "F 7"), 6),
    "CON": (
        ("VAR", "1 1", "F 1", "CON", "6 1", "L+ 6"),
        ("VAR", "1 1", "F 1", "CON", "7 1", "L+ 7"),
        9,
    ),
    # a matrix of size n holds n(n+1)/2 scalars: 3 -> 6, and 3 with 1 -> 7
    "PSDVAR": (("PSDVAR", "1", "3"), ("PSDVAR", "2", "3", "1"), 8),
    "PSDCON": (
        ("VAR", "1 1", "F 1", "PSDCON", "1", "3"),
        ("VAR", "1 1", "F 1", "PSDCON", "2", "3", "1"),
        11,
    ),
}


@pytest.mark.parametrize("keyword", AT_THE_CAP)
def test_size_cap_boundary(keyword: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cbf_reader, "_MAX_SCALARS", 6)
    fits, too_many, line_number = AT_THE_CAP[keyword]
    read_cbf(cbf(*HEAD, *fits))
    text = cbf(*HEAD, *too_many)
    with pytest.raises(CbfUnsupportedError, match="more than misdp reads") as info:
        read_cbf(text)
    assert f"Keyword '{keyword}'" in str(info.value)
    assert info.value.line_number == line_number
    assert info.value.line == text.split("\n")[line_number - 1]


@pytest.mark.parametrize(
    "lines",
    [
        ("VAR", "1000001 1", "F 1000001"),
        ("VAR", "1 1", "F 1", "CON", "1000001 1", "L+ 1000001"),
        ("PSDVAR", "1", "1414"),  # 1414 * 1415 / 2 = 1 000 405
        ("VAR", "1 1", "F 1", "PSDCON", "1", "1414"),
    ],
    ids=["VAR", "CON", "PSDVAR", "PSDCON"],
)
def test_size_cap_is_one_million(lines: tuple[str, ...]) -> None:
    # Marcel's value for #114. Just above the cap, not 10**20: without the check
    # this test then fails after a few seconds instead of exhausting the memory.
    with pytest.raises(CbfUnsupportedError, match=r"misdp reads \(1000000\)"):
        read_cbf(cbf(*HEAD, *lines))


def test_size_cap_is_far_above_cblib() -> None:
    # largest declared sizes of the 1172 CBLIB instances that use only the cones
    # misdp reads (measured 2026-11-14, docs/plan/status/wp2.md): 2415 variables,
    # 2555 rows, one PSD block of size 367
    largest = max(2415, 2555, 367 * 368 // 2)
    assert 10 * largest <= cbf_reader._MAX_SCALARS


def test_parse_error_hints() -> None:
    with pytest.raises(CbfParseError) as info:
        _parse_cbf(edit(46, "1"))
    assert info.value.hint == (
        "The previous item may have more lines than its header announces."
    )


def test_index_checks_are_linear() -> None:
    # check_index once re-summed all cones per entry: quadratic, minutes for this
    n = 50_000
    entries = [f"{j} 1.0" for j in range(n)]
    text = cbf(*HEAD, "VAR", f"{n} {n}", *["F 1"] * n, "OBJACOORD", str(n), *entries)
    assert len(_parse_cbf(text).coords["OBJACOORD"]) == n


# -- read_cbf ---------------------------------------------------------------------


def test_read_cbf_checks_structure_first(tmp_path: Path) -> None:
    with pytest.raises(CbfParseError, match="line 3"):
        read_cbf(edit(3, "x"))
    path = tmp_path / "model.cbf"
    path.write_bytes(VALID.replace("\n", "\r\n").encode())
    for source in (path, str(path), VALID):
        assert read_cbf(source) == VALID_IR


def test_read_cbf_file_bytes(tmp_path: Path) -> None:
    path = tmp_path / "bad.cbf"
    path.write_bytes(edit(1, "# caf\xe9").encode("latin-1"))  # invalid UTF-8 comment
    assert read_cbf(path) == replace(VALID_IR, name="bad")
    path.write_bytes(edit(5, "OBJSENS\xc9").encode("latin-1"))
    with pytest.raises(CbfParseError, match="not printable ASCII") as info:
        read_cbf(path)
    assert info.value.line_number == 5
    for name in ("missing.cbf", "missing.CBF"):
        with pytest.raises(FileNotFoundError):
            read_cbf(str(tmp_path / name))


@pytest.mark.parametrize(("count", "accepted"), [(508, True), (509, False)])
def test_line_length_counts_file_bytes(
    tmp_path: Path, count: int, accepted: bool
) -> None:
    # undecodable comment bytes count as one byte each (spec 2.4: 509 + CR, LF, NUL)
    path = tmp_path / "latin1.cbf"
    path.write_bytes(b"#" + b"\xe4" * count + b"\n" + VALID.encode())
    if accepted:
        assert read_cbf(path) == replace(VALID_IR, name="latin1")
    else:
        with pytest.raises(CbfParseError, match="510 bytes long") as info:
            read_cbf(path)
        assert info.value.line_number == 1
        assert info.value.line.startswith("#�")  # no lone surrogates leak out


def test_lone_surrogate_in_str_comment() -> None:
    f = _parse_cbf(edit(1, "# \ud800"))
    assert f.comments[0][1].startswith("# �")
    f.comments[0][1].encode("utf-8")  # valid text, no lone surrogate
