"""Tests of the CBF writer (master plan 5.4, rules W1-W11; WP2 task 1).

The golden files are authoritative. For IRs without a golden file, the output is
read back with the independent spec-based parser of ``tests/test_fixtures.py`` and
compared with the IR translated by rule W4.
"""

from __future__ import annotations

import dataclasses
import errno
import locale
import math
import os
import re
import stat
import subprocess
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import misdp
import misdp.io.cbf_writer as cbf_writer
from misdp.errors import (
    EmptyModelError,
    IRValidationError,
    NumericsWarning,
    UnsupportedConstruct,
)
from misdp.io.annotations import FileRow
from misdp.io.cbf_writer import write_cbf, write_cbf_file, write_cbf_string
from misdp.ir import LinearRow, ProblemIR, PsdBlock, VarInfo
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3
from tests.test_fixtures import from_ir, parse_cbf

CBF_DIR = Path(__file__).parents[1] / "fixtures" / "cbf"
GOLDEN = [("beispiel_a.cbf", BEISPIEL_A), ("stable_set_p3.cbf", STABLE_SET_P3)]
GOLDEN_IDS = ["beispiel_a", "stable_set_p3"]

# Uses every section the writer can emit: rows of all three cones (grouped by cone,
# I10), finite and infinite bounds, an objective constant and two PSD blocks.
RICH = ProblemIR(
    name="rich",
    sense="MAX",
    variables=(
        VarInfo("a", lb=-2.5),
        VarInfo("b", integer=True, lb=0.0, ub=7.0),
        VarInfo("c", ub=1e-07),
        VarInfo("d", integer=True),
    ),
    objective=((0, 0.1), (3, -3.0)),
    objective_const=12.75,
    rows=(
        LinearRow("e0", "L=", ((0, 1.0), (1, 2.0)), -4.0),
        LinearRow("g0", "L+", ((2, 1e16), (3, -1.0))),
        LinearRow("g1", "L+", ((0, 1.0 / 3.0),), 0.5),
        LinearRow("l0", "L-", ((1, 1.0), (3, 1.0)), -10.0),
    ),
    psd=(
        PsdBlock("p0", 2, h=((0, 0, 0, 1.0), (2, 1, 0, -0.5)), d=((1, 1, 2.0),)),
        PsdBlock("p1", 1, h=((3, 0, 0, 1.0),)),
    ),
)


def _keywords(text: str) -> list[str]:
    """First line of every section (sections are separated by one empty line, W2)."""
    return [section.split("\n")[0] for section in text.split("\n\n")]


# -- golden files (acceptance) ---------------------------------------------------------


@pytest.mark.parametrize(("filename", "ir"), GOLDEN, ids=GOLDEN_IDS)
def test_golden_string_byte_for_byte(filename: str, ir: ProblemIR) -> None:
    golden = (CBF_DIR / filename).read_bytes()
    assert write_cbf_string(ir, annotate=False).encode("utf-8") == golden


@pytest.mark.parametrize(("filename", "ir"), GOLDEN, ids=GOLDEN_IDS)
def test_golden_file_byte_for_byte(
    filename: str, ir: ProblemIR, tmp_path: Path
) -> None:
    target = tmp_path / filename
    assert write_cbf_file(ir, target, annotate=False) == target
    assert target.read_bytes() == (CBF_DIR / filename).read_bytes()


@pytest.mark.parametrize("ir", [BEISPIEL_A, STABLE_SET_P3, RICH])
def test_output_is_deterministic(ir: ProblemIR) -> None:
    # US-07 AC3
    assert write_cbf_string(ir, annotate=False) == write_cbf_string(ir, annotate=False)


def test_output_is_deterministic_across_processes() -> None:
    # nothing may depend on hash randomization (str hashes differ per process)
    code = (
        "from misdp.io.cbf_writer import write_cbf_string\n"
        "from tests.fixtures.ir_fixtures import STABLE_SET_P3\n"
        "print(write_cbf_string(STABLE_SET_P3, annotate=False), end='')\n"
    )
    root = Path(__file__).parents[2]
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            cwd=root,
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(root)},
        ).stdout
        for seed in ("1", "2")
    }
    assert outputs == {write_cbf_string(STABLE_SET_P3, annotate=False)}


# -- structure (W1-W6, W11) ------------------------------------------------------------


def test_rich_ir_reads_back_as_the_same_problem() -> None:
    assert parse_cbf(write_cbf_string(RICH, annotate=False)) == from_ir(RICH)


def test_sections_in_w1_order() -> None:
    assert _keywords(write_cbf_string(RICH, annotate=False)) == [
        "VER",
        "OBJSENSE",
        "VAR",
        "INT",
        "PSDCON",
        "CON",
        "OBJACOORD",
        "OBJBCOORD",
        "ACOORD",
        "BCOORD",
        "HCOORD",
        "DCOORD",
    ]


def test_rich_ir_sections() -> None:
    text = write_cbf_string(RICH, annotate=False)
    # file rows: e0 | g0, g1, lb(a), lb(b) | l0, ub(b), ub(c)
    assert "CON\n8 3\nL= 1\nL+ 4\nL- 3\n" in text
    assert "OBJBCOORD\n12.75\n" in text
    assert "INT\n2\n1\n3\n" in text
    assert "PSDCON\n2\n2\n1\n" in text
    assert (
        "BCOORD\n6\n0 -4.0\n2 0.5\n3 2.5\n5 -10.0\n6 -7.0\n7 -1e-07\n" in text
    )  # lb(b) = 0 gives no BCOORD entry (row 4)
    assert "HCOORD\n3\n0 0 0 0 1.0\n0 2 1 0 -0.5\n1 3 0 0 1.0\n" in text
    assert text.endswith("DCOORD\n1\n0 1 1 2.0\n")


def test_feasibility_problem_writes_min_and_no_objective() -> None:
    # W11: sense MAX in the IR does not matter without an objective
    ir = ProblemIR("feas", "MAX", (VarInfo("x", ub=3.0),), has_objective=False)
    assert write_cbf_string(ir, annotate=False) == (
        "VER\n2\n\nOBJSENSE\nMIN\n\nVAR\n1 1\nF 1\n\n"
        "CON\n1 1\nL- 1\n\nACOORD\n1\n0 0 1.0\n\nBCOORD\n1\n0 -3.0\n"
    )


def test_minimal_model_has_only_the_three_required_sections() -> None:
    ir = ProblemIR("free", "MIN", (VarInfo("x"),))
    assert write_cbf_string(ir, annotate=False) == (
        "VER\n2\n\nOBJSENSE\nMIN\n\nVAR\n1 1\nF 1\n"
    )


def test_con_lists_only_non_empty_cones() -> None:
    ir = ProblemIR(
        "only_ge", "MIN", (VarInfo("x"),), rows=(LinearRow("r", "L+", ((0, 2.0),)),)
    )
    text = write_cbf_string(ir, annotate=False)
    assert "CON\n1 1\nL+ 1\n" in text
    assert "BCOORD" not in text  # constant 0 is omitted (W6)


# -- numbers (W5) ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.0, "1.0"),
        (-0.0, "0.0"),
        (0.0, "0.0"),
        (2, "2.0"),
        (0.1, "0.1"),
        (1.0 / 3.0, "0.3333333333333333"),
        (1e-07, "1e-07"),
        (1e16, "1e+16"),
        (-123456.789, "-123456.789"),
        (np.float64(1.5), "1.5"),  # repr would give "np.float64(1.5)"
    ],
)
def test_number_format(value: float, expected: str) -> None:
    text = cbf_writer._num(value)
    assert text == expected
    assert float(text) == float(value)  # shortest repr reads back exactly


def _decimal_comma_locale() -> Iterator[str]:
    for name in ("de_DE.UTF-8", "de_DE.utf8", "de_DE", "fr_FR.UTF-8", "German"):
        try:
            locale.setlocale(locale.LC_NUMERIC, name)
        except locale.Error:
            continue
        yield name
        return


def test_number_format_ignores_locale() -> None:
    # repr(float) never uses the locale (pitfall 9); check it where a locale with a
    # decimal comma is installed (e.g. Windows CI), skip otherwise
    saved = locale.setlocale(locale.LC_NUMERIC)
    try:
        name = next(_decimal_comma_locale(), None)
        if name is None:
            pytest.skip("no locale with a decimal comma is installed")
        assert locale.localeconv()["decimal_point"] == ","
        golden = (CBF_DIR / "beispiel_a.cbf").read_text(encoding="utf-8")
        assert write_cbf_string(BEISPIEL_A, annotate=False) == golden
    finally:
        locale.setlocale(locale.LC_NUMERIC, saved)


# -- bytes (W8, W9) --------------------------------------------------------------------


def test_lines_fit_509_bytes() -> None:
    # widest data line: five large indices and a 24-character float
    n = 100_000
    ir = ProblemIR(
        "wide",
        "MIN",
        tuple(VarInfo(f"x{j}") for j in range(n)),
        psd=(PsdBlock("p", 1, h=((n - 1, 0, 0, -1.2345678901234567e-300),)),),
    )
    lines = write_cbf_string(ir, annotate=False).encode("utf-8").split(b"\n")
    assert max(len(line) + 1 for line in lines) <= 509


def test_file_is_utf8_with_lf_and_non_ascii_names(tmp_path: Path) -> None:
    # W9 (M0 hand-over): non-ASCII variable names and a non-ASCII path. Without
    # annotations no name reaches the file, so the content is ASCII.
    ir = ProblemIR(
        "größe",
        "MIN",
        (VarInfo("λ", lb=1.0), VarInfo("x_ä")),
        rows=(LinearRow("Zeile_ü", "L=", ((0, 1.0), (1, 1.0)), -2.0),),
    )
    target = tmp_path / "modell_ä.cbf"
    write_cbf_file(ir, target, annotate=False)
    data = target.read_bytes()
    assert b"\r" not in data
    assert data.decode("utf-8") == write_cbf_string(ir, annotate=False)
    assert data.isascii()


# -- annotations hook (W7) -------------------------------------------------------------


def test_annotate_puts_encoder_lines_before_ver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[FileRow]] = []

    def fake_encode(ir: ProblemIR, file_rows: list[FileRow]) -> list[str]:
        seen.append(file_rows)
        return ["# misdp-cbf 1"]

    monkeypatch.setattr(cbf_writer, "encode", fake_encode)
    text = write_cbf_string(STABLE_SET_P3)
    golden = (CBF_DIR / "stable_set_p3.cbf").read_text(encoding="utf-8")
    assert text == "# misdp-cbf 1\n" + golden
    (rows,) = seen
    assert rows == [
        FileRow("L=", ir_row=0),
        FileRow("L=", ir_row=1),
        *(FileRow("L+", bound="lb", var=j) for j in range(6)),
        *(FileRow("L-", bound="ub", var=j) for j in range(6)),
    ]


def test_annotate_false_writes_no_comment_lines() -> None:
    text = write_cbf_string(RICH, annotate=False)
    assert not any(line.startswith("#") for line in text.split("\n"))


# -- errors (W10, US-07) ---------------------------------------------------------------


def test_empty_model() -> None:
    message = (
        "Model 'empty': the model has no variables. "
        "Add at least one variable before writing a CBF file."
    )
    with pytest.raises(EmptyModelError, match=f"^{re.escape(message)}$") as info:
        write_cbf_string(ProblemIR("empty", "MIN", ()))
    assert info.value.element == "empty"


def test_a_file_read_cbf_reads_is_refused_when_written_back() -> None:
    # #337: PSDVAR and PSDCON are capped one by one, but the written file holds both
    # in PSDCON (1 001 000 entries), which read_cbf refused after write_cbf wrote it
    cbf = "VER\n2\n\nOBJSENSE\nMIN\n\nPSDVAR\n1\n1000\n\nVAR\n1 1\nF 1\n"
    ir = misdp.read_cbf(cbf + "\nPSDCON\n1\n1000\n")
    message = (
        "Model 'model': the file would hold 1001000 PSD block entries (PSDCON), more "
        "than read_cbf reads (1000000)."
    )
    with pytest.raises(UnsupportedConstruct, match=f"^{re.escape(message)}") as info:
        write_cbf_string(ir)
    assert "cannot read back" in str(info.value)


@pytest.mark.parametrize(
    ("ir", "what"),
    [
        (
            ProblemIR("m", "MIN", tuple(VarInfo(f"x{j}") for j in range(11))),
            "11 variables (VAR)",
        ),
        (  # a lower and an upper bound row per variable
            ProblemIR(
                "m", "MIN", tuple(VarInfo(f"x{j}", lb=0, ub=1) for j in range(6))
            ),
            "12 constraint rows (CON)",
        ),
        (
            ProblemIR(
                "m",
                "MIN",
                (VarInfo("x"),),
                psd=tuple(PsdBlock(k, 3, (), ((0, 0, 1.0),)) for k in "ab"),
            ),
            "12 PSD block entries (PSDCON)",
        ),
    ],
    ids=["VAR", "CON", "PSDCON"],
)
def test_the_writer_refuses_what_the_reader_refuses(
    monkeypatch: pytest.MonkeyPatch, ir: ProblemIR, what: str
) -> None:
    # #337: every count the reader caps, with a cap of 10 for both sides
    monkeypatch.setattr(misdp.io.cbf_reader, "_MAX_SCALARS", 10)
    with pytest.raises(UnsupportedConstruct, match=re.escape(what)):
        write_cbf_string(ir)
    monkeypatch.setattr(misdp.io.cbf_reader, "_MAX_SCALARS", 12)
    assert misdp.read_cbf(write_cbf_string(ir)).equivalent(ir)  # at the cap: fine


@pytest.mark.parametrize(
    "ir",
    [
        ProblemIR("inf", "MIN", (VarInfo("x"),), objective=((0, math.inf),)),
        ProblemIR("nan", "MIN", (VarInfo("x", lb=math.nan),)),
        ProblemIR("range", "MIN", (VarInfo("x"),), objective=((1, 1.0),)),
    ],
    ids=["inf", "nan", "index"],
)
def test_invalid_ir_is_rejected_before_writing(ir: ProblemIR, tmp_path: Path) -> None:
    target = tmp_path / "keep.cbf"
    target.write_text("old", encoding="utf-8")
    with pytest.raises(IRValidationError):
        write_cbf_file(ir, target, annotate=False)
    assert target.read_text(encoding="utf-8") == "old"  # not truncated


def test_validation_comes_before_the_empty_check() -> None:
    ir = ProblemIR("bad", "MIN", (), objective=((0, 1.0),))
    with pytest.raises(IRValidationError):
        write_cbf_string(ir)


def test_missing_directory(tmp_path: Path) -> None:
    target = tmp_path / "missing" / "model.cbf"
    with pytest.raises(FileNotFoundError) as info:
        write_cbf_file(BEISPIEL_A, target, annotate=False)
    assert str(target) in str(info.value)
    assert "Cannot write CBF file" in str(info.value)
    assert info.value.errno is not None
    assert isinstance(info.value.__cause__, FileNotFoundError)


@pytest.mark.skipif(not os.path.exists("/dev/null"), reason="no /dev/null")
def test_write_cbf_file_to_dev_null() -> None:
    # replacing the device failed with EPERM, and as root it would replace it (#69)
    assert write_cbf_file(BEISPIEL_A, "/dev/null") == Path("/dev/null")


def test_path_is_a_directory(tmp_path: Path) -> None:
    # IsADirectoryError on every platform (#231)
    with pytest.raises(IsADirectoryError) as info:
        write_cbf_file(BEISPIEL_A, tmp_path, annotate=False)
    assert str(tmp_path) in str(info.value)


@pytest.mark.skipif(os.name != "posix", reason="a trailing backslash is untested")
def test_a_trailing_slash_reaches_the_file_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Path(path) dropped the slash, so "w.cbf/" wrote w.cbf (review of #280)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(OSError, match="Cannot write CBF file w.cbf/:"):
        write_cbf_file(BEISPIEL_A, "w.cbf/", annotate=False)
    m = misdp.Model("m")
    m.optimize(m.add_var("x", lb=0))
    with pytest.raises(OSError):
        m.write("mw.cbf/")
    assert list(tmp_path.iterdir()) == []


def test_root_directory_is_refused() -> None:
    # "/" raised ValueError from Path.with_name, outside the OSError wrapping (#231)
    root = Path(Path.cwd().anchor)
    with pytest.raises(IsADirectoryError) as info:
        write_cbf_file(BEISPIEL_A, root, annotate=False)
    assert f"Cannot write CBF file {root}:" in str(info.value)


# -- dispatch --------------------------------------------------------------------------


def test_write_cbf_dispatches(tmp_path: Path) -> None:
    golden = (CBF_DIR / "beispiel_a.cbf").read_text(encoding="utf-8")
    assert write_cbf(BEISPIEL_A, annotate=False) == golden
    target = str(tmp_path / "a.cbf")
    assert write_cbf(BEISPIEL_A, target, annotate=False) == Path(target)
    assert misdp.write_cbf is write_cbf


# -- no partial files (review of PR #33) -----------------------------------------------


def _old_file(tmp_path: Path) -> Path:
    target = tmp_path / "keep.cbf"
    target.write_text("old", encoding="utf-8")
    return target


def test_failed_write_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a lone surrogate (e.g. from a name in a later annotation) fails mid-write
    target = _old_file(tmp_path)
    monkeypatch.setattr(cbf_writer, "write_cbf_string", lambda ir, annotate: "\udcff\n")
    with pytest.raises(UnicodeEncodeError):
        write_cbf_file(BEISPIEL_A, target)
    assert target.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.iterdir()) == [target]  # temporary file removed


def test_failed_replace_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _old_file(tmp_path)

    def full_disk(src: object, dst: object) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(os, "replace", full_disk)
    with pytest.raises(OSError, match="Cannot write CBF file") as info:
        write_cbf_file(BEISPIEL_A, target, annotate=False)
    assert info.value.errno == errno.ENOSPC
    assert str(target) in str(info.value)
    assert target.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.iterdir()) == [target]


def test_overwrite_replaces_content(tmp_path: Path) -> None:
    target = _old_file(tmp_path)
    write_cbf_file(BEISPIEL_A, target, annotate=False)
    assert target.read_bytes() == (CBF_DIR / "beispiel_a.cbf").read_bytes()
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_overwrite_keeps_permission_bits(tmp_path: Path) -> None:
    target = _old_file(tmp_path)
    target.chmod(0o640)
    write_cbf_file(BEISPIEL_A, target, annotate=False)
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_read_only_file_is_refused(tmp_path: Path) -> None:
    target = _old_file(tmp_path)
    target.chmod(stat.S_IREAD)
    try:
        if os.access(target, os.W_OK):
            pytest.skip("running with privileges that ignore read-only files")
        with pytest.raises(PermissionError, match="Cannot write CBF file"):
            write_cbf_file(BEISPIEL_A, target, annotate=False)
        assert target.read_text(encoding="utf-8") == "old"
    finally:
        target.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_symlink_is_followed(tmp_path: Path) -> None:
    real = _old_file(tmp_path)
    link = tmp_path / "link.cbf"
    try:
        link.symlink_to(real)
    except OSError:
        pytest.skip("symlinks are not available")
    assert write_cbf_file(BEISPIEL_A, link, annotate=False) == link
    assert link.is_symlink()
    assert real.read_bytes() == (CBF_DIR / "beispiel_a.cbf").read_bytes()


# -- coordinate order (W6) -------------------------------------------------------------


def _body(text: str, keyword: str) -> list[tuple[float, ...]]:
    section = next(s for s in text.split("\n\n") if s.startswith(keyword + "\n"))
    return [tuple(map(float, line.split())) for line in section.splitlines()[2:]]


def test_coordinates_sorted_and_lower_triangle() -> None:
    text = write_cbf_string(RICH, annotate=False)
    sort_keys = (("ACOORD", 2), ("BCOORD", 1), ("HCOORD", 4), ("DCOORD", 3))
    for keyword, key_len in sort_keys:
        keys = [entry[:key_len] for entry in _body(text, keyword)]
        assert keys == sorted(set(keys)), keyword
    for *_, row, col, _value in _body(text, "HCOORD"):
        assert row >= col
    for _block, row, col, _value in _body(text, "DCOORD"):
        assert row >= col


# -- values SCIP-SDP treats as infinite (WP2 step 30) ------------------------------


@pytest.mark.parametrize(
    ("ir", "place"),
    [
        (
            dataclasses.replace(
                BEISPIEL_A,
                variables=(VarInfo("y1", True, ub=1e20), VarInfo("y2", True)),
            ),
            "upper bound of 'y1' is 1e+20",
        ),
        (
            dataclasses.replace(
                BEISPIEL_A,
                variables=(VarInfo("y1", True), VarInfo("y2", True, lb=-1e20)),
            ),
            "lower bound of 'y2' is -1e+20",
        ),
        (
            dataclasses.replace(
                BEISPIEL_A, rows=(LinearRow("cap", "L-", ((1, -1e20),), -1.0),)
            ),
            "coefficient of 'y2' in constraint 'cap' is -1e+20",
        ),
        (
            dataclasses.replace(BEISPIEL_A, objective=((0, 1.0), (1, -2e20))),
            "objective coefficient of 'y2' is -2e+20",
        ),
        (
            dataclasses.replace(
                BEISPIEL_A, rows=(LinearRow("cap", "L-", ((0, 1.0),), -1e25),)
            ),
            "constant of constraint 'cap' is -1e+25",
        ),
        (
            dataclasses.replace(
                BEISPIEL_A,
                psd=(PsdBlock("lmi", 2, ((0, 0, 0, 1e20),), ((1, 0, 1.5),)),),
            ),
            "coefficient of 'y1' at (0, 0) in PSD constraint 'lmi' is 1e+20",
        ),
        (
            dataclasses.replace(
                BEISPIEL_A,
                psd=(PsdBlock("lmi", 2, ((0, 0, 0, 1.0),), ((1, 0, 3e21),)),),
            ),
            "constant at (1, 0) in PSD constraint 'lmi' is 3e+21",
        ),
        (  # an int below 1e20 that is written as 1e+20 (W5 writes float(v))
            dataclasses.replace(
                BEISPIEL_A,
                variables=(VarInfo("y1", True, ub=10**20 - 1), VarInfo("y2", True)),
            ),
            "upper bound of 'y1' is 1e+20",
        ),
    ],
    ids=[
        "bound",
        "lower_bound",
        "row_coefficient",
        "objective",
        "row_constant",
        "psd",
        "psd_constant",
        "int_rounds_up",
    ],
)
def test_values_scipsdp_treats_as_infinite_warn(ir: ProblemIR, place: str) -> None:
    with pytest.warns(NumericsWarning) as record:
        write_cbf_string(ir)
    assert len(record) == 1
    message = str(record[0].message)
    assert message.startswith("Model 'beispiel_a': 1 value has magnitude 1e+20")
    assert place in message
    assert "SCIP-SDP 4.4.0" in message
    assert "refuses to read the file" in message
    # the bound hint only when a bound is involved (#88)
    assert ("Leave a bound out" in message) == ("bound of" in place)
    assert record[0].filename == __file__  # points at the caller, not at misdp


def test_values_below_scip_infinity_do_not_warn() -> None:
    below = math.nextafter(1e20, 0.0)  # 9.999999999999998e+19, still read by SCIP-SDP
    ir = dataclasses.replace(
        BEISPIEL_A,
        variables=(VarInfo("y1", True, ub=below), VarInfo("y2", True, lb=-below)),
        objective_const=-below,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_cbf_string(ir)


@pytest.mark.parametrize("const", [1e20, -1e20, 3e21])
def test_huge_objective_constant_warns_with_its_own_wording(const: float) -> None:
    # SCIP-SDP reads OBJBCOORD 1e20 but reports nonsense (#88, test_scipsdp_compat.py)
    ir = dataclasses.replace(BEISPIEL_A, objective_const=const)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        silent = write_cbf_string(ir)
    with pytest.warns(NumericsWarning) as record:
        text = write_cbf_string(ir)
    assert len(record) == 1
    message = str(record[0].message)
    assert message.startswith(
        f"Model 'beispiel_a': the objective constant is {const:g}. "
        "SCIP-SDP 4.4.0 reads the file"
    )
    assert "meaningless" in message
    assert "refuses" not in message
    assert "Leave a bound out" not in message
    assert record[0].filename == __file__
    assert text == silent
    assert f"\nOBJBCOORD\n{const!r}\n" in text  # written as given, not clamped


def test_refused_value_wins_over_the_objective_constant() -> None:
    # SCIP-SDP does not read the file at all, so only the refusal is reported
    ir = dataclasses.replace(
        BEISPIEL_A,
        variables=(VarInfo("y1", True, ub=1e20), VarInfo("y2", True)),
        objective_const=1e20,
    )
    with pytest.warns(NumericsWarning) as record:
        write_cbf_string(ir)
    assert len(record) == 1
    message = str(record[0].message)
    assert "1 value has magnitude 1e+20 or more (upper bound of 'y1'" in message
    assert "objective constant" not in message


def test_infinite_value_warning_counts_all_and_names_the_first() -> None:
    ir = dataclasses.replace(
        BEISPIEL_A,
        variables=(VarInfo("y1", True, -1e20, 1e20), VarInfo("y2", True, ub=1e30)),
    )
    with pytest.warns(
        NumericsWarning,
        match=(
            r"3 values have magnitude 1e\+20 or more "
            r"\(first: lower bound of 'y1' is -1e\+20\)"
        ),
    ):
        write_cbf_string(ir, annotate=False)


def test_infinite_value_warning_leaves_the_file_unchanged(tmp_path: Path) -> None:
    ir = dataclasses.replace(
        BEISPIEL_A,
        variables=(VarInfo("y1", True, ub=1e20), VarInfo("y2", True, lb=-1e30)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        silent = write_cbf_string(ir)
    with pytest.warns(NumericsWarning) as record:
        path = write_cbf_file(ir, tmp_path / "huge.cbf")
    # one warning per file, also through write_cbf_file, pointing at the caller
    assert len(record) == 1
    assert record[0].filename == __file__
    assert path.read_text(encoding="utf-8") == silent
    # written as given, not clamped: bound rows y2 >= -1e30 (L+) and y1 <= 1e20 (L-)
    assert _body(silent, "BCOORD") == [(0, 1e30), (1, -1e20)]
