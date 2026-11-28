"""SCIP-SDP compatibility of the files the writer produces (WP2 task 6).

Each case is a small IR with an optimum worked out by hand. The writer's file is solved
with SCIP-SDP, with and without the annotation block, and must give that optimum. Where
the case allows it, a misreading (a sign, a constant, a cone, a missing section) changes
the optimum or makes the problem infeasible or unbounded. ``no_con`` and
``no_objective`` only check that SCIP-SDP accepts the file, and only the annotated run
of ``comments_before_ver`` has comment lines.

Checked with SCIP-SDP 4.4.0 (SCIP 10.0.3, SoPlex 8.0.3, DSDP 5.8). The reasons are in
SCIP-SDP's ``src/scipsdp/reader_cbf.c``; line numbers refer to 4.4.0. The solver
tests are marked ``scipsdp`` and skip without the binary. ``test_scipsdp_refuses``
pins what 4.4.0 refuses (see the comment above ``REFUSED``), and
``test_scipsdp_misreports_huge_objective_constant`` what it reports for an objective
constant of 1e20 (see ``HUGE_CONSTANT``).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from misdp.io.cbf_writer import write_cbf_file
from misdp.ir import Group, LinearRow, ProblemIR, PsdBlock, VarInfo
from tests.examples.test_examples import _load_harness
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3

harness = _load_harness()

needs_scipsdp = pytest.mark.skipif(
    harness.find_binary() is None,
    reason="SCIP-SDP not found (set MISDP_SCIPSDP or put scipsdp on PATH)",
)

# Comments before VER, with everything the annotation block can hold: non-ASCII,
# '#', quotes and backslashes in names, and a LaTeX string long enough for
# '# misdp+ ' continuation lines. CBFfgets skips every line that starts with '#'
# (reader_cbf.c:338). Same problem as Beispiel A: optimum 4.
RICH_NAMES = dataclasses.replace(
    BEISPIEL_A,
    name='Prüfung #1 "数" \\ \U0001f600',
    variables=(VarInfo('y₁ "a" #1', integer=True), VarInfo("y₂ \\ ü", integer=True)),
    psd=(dataclasses.replace(BEISPIEL_A.psd[0], name="Matrix «M» # 1"),),
    groups=(Group("lmi ü", r"\sum_{i \in I} ü_i \# 数 " * 80, (), (0,)),),
)

# L- rows: max x0 + x1 + x2  s.t.  2 x0 + x1 - 7.5 <= 0,  x0 >= 0 integer,
# 0 <= x1 <= 0.5,  x2 <= -1.25 (upper bounds are L- rows too, W4).
# x1 = 0.5 leaves x0 <= 3.5, so x0 = 3: optimum 3 + 0.5 - 1.25 = 2.25.
# L- read as L+ makes it unbounded; a dropped cap constant gives -1.25
# (x0 = x1 = 0); a flipped constant sign makes it infeasible. No PSDCON, so this
# is also a plain MILP.
L_MINUS = ProblemIR(
    name="l_minus",
    sense="MAX",
    variables=(
        VarInfo("x0", integer=True, lb=0.0),
        VarInfo("x1", lb=0.0, ub=0.5),
        VarInfo("x2", ub=-1.25),
    ),
    objective=((0, 1.0), (1, 1.0), (2, 1.0)),
    rows=(LinearRow("cap", "L-", ((0, 2.0), (1, 1.0)), -7.5),),
)

# OBJBCOORD: the constant is added in the file's sense (SCIPaddOrigObjoffset,
# reader_cbf.c:1331-1361). Constant only: max 5 over 0 <= x <= 1 gives 5.
CONSTANT_ONLY = ProblemIR(
    name="constant_only",
    sense="MAX",
    variables=(VarInfo("x", lb=0.0, ub=1.0),),
    objective_const=5.0,
)

# (id, IR, optimum, keywords the file must contain, keywords it must not contain)
CASES = [
    ("comments_before_ver", RICH_NAMES, 4.0, [], []),
    ("l_minus_rows_no_psdcon", L_MINUS, 2.25, ["CON"], ["PSDCON"]),
    (
        "objbcoord_min",
        dataclasses.replace(BEISPIEL_A, objective_const=10.5),
        14.5,
        ["OBJBCOORD"],
        [],
    ),
    (
        "objbcoord_max",
        dataclasses.replace(STABLE_SET_P3, objective_const=-4.25),
        -1.25,
        ["OBJBCOORD"],
        [],
    ),
    ("objbcoord_only", CONSTANT_ONLY, 5.0, ["OBJBCOORD"], ["OBJACOORD"]),
    # Beispiel A has no linear rows and no bounds
    ("no_con", BEISPIEL_A, 4.0, ["PSDCON"], ["CON"]),
    # without integrality y1 = y2 = 1.5 is optimal, so a phantom INT would give 4
    (
        "no_int",
        dataclasses.replace(BEISPIEL_A, variables=(VarInfo("y1"), VarInfo("y2"))),
        3.0,
        [],
        ["INT"],
    ),
    # W11: no objective is written as OBJSENSE MIN with no objective data
    (
        "no_objective",
        dataclasses.replace(BEISPIEL_A, sense="MAX", objective=(), has_objective=False),
        0.0,
        [],
        ["OBJACOORD", "OBJBCOORD"],
    ),
]


@pytest.mark.parametrize("annotate", [False, True], ids=["plain", "annotated"])
@pytest.mark.parametrize(
    ("ir", "optimum", "present", "absent"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
@pytest.mark.scipsdp
@needs_scipsdp
def test_scipsdp_reads_writer_output(
    ir: ProblemIR,
    optimum: float,
    present: list[str],
    absent: list[str],
    annotate: bool,
    tmp_path: Path,
) -> None:
    path = write_cbf_file(ir, tmp_path / "model.cbf", annotate=annotate)
    lines = path.read_text(encoding="utf-8").splitlines()
    # the case tests what its name says
    assert all(keyword in lines for keyword in present)
    assert not any(keyword in lines for keyword in absent)
    # SCIP-SDP's default SDP gap and feasibility tolerances are 1e-5
    expected = pytest.approx(optimum, rel=1e-5, abs=1e-6)
    assert harness.solve(path) == expected


def test_rich_annotations_reach_scipsdp(tmp_path: Path) -> None:
    """The comment case really has continuation lines and non-ASCII bytes.

    Needs no SCIP-SDP binary, so it runs everywhere.
    """
    path = write_cbf_file(RICH_NAMES, tmp_path / "rich.cbf")
    data = path.read_bytes()
    assert data.startswith(b"# ")  # comments before VER
    assert b"\n# misdp+ " in data
    assert not data.isascii()
    assert max(len(line) for line in data.split(b"\n")) <= 509  # W8


# Known limits of SCIP-SDP 4.4.0 for files misdp can write. These tests fail when a
# new SCIP-SDP version reads such files, so the warnings can be revisited.
REFUSED = [
    # |value| >= 1e20 is infinite to SCIP (numerics/infinity); the reader refuses
    # it in BCOORD (reader_cbf.c:1697) and the other data keywords except OBJBCOORD
    # (see HUGE_CONSTANT)
    pytest.param(
        dataclasses.replace(
            BEISPIEL_A, variables=(VarInfo("y1", True, ub=1e20), VarInfo("y2", True))
        ),
        "is infinity, which is not allowed",
        id="bound_1e20",
    ),
    # a PSD block without variables (master 6, issue #42; reader_cbf.c:2553)
    pytest.param(
        dataclasses.replace(
            BEISPIEL_A, psd=(*BEISPIEL_A.psd, PsdBlock("const", 1, (), ((0, 0, 1.0),)))
        ),
        "has no nonzeros or only constant nonzeros",
        id="psd_block_without_variables",
    ),
]


@pytest.mark.scipsdp
@needs_scipsdp
@pytest.mark.filterwarnings("ignore::misdp.errors.NumericsWarning")
@pytest.mark.parametrize(("ir", "reason"), REFUSED)
def test_scipsdp_refuses(ir: ProblemIR, reason: str, tmp_path: Path) -> None:
    """Pin SCIP-SDP 4.4.0's refusals (not a misdp requirement).

    If this fails after a SCIP-SDP upgrade, misdp is not broken: the new version
    reads the file. Revisit the writer's 1e20 ``NumericsWarning`` or the #42 warning
    of ``compile()`` and update this test, the status file and tests/fixtures/README.md.
    """
    path = write_cbf_file(ir, tmp_path / "model.cbf", annotate=False)
    # the reader's own message, not only the generic "Error <-2> in function call"
    with pytest.raises(
        harness.ScipSdpError, match=rf"reader_cbf\.c:\d+\] ERROR: .*{reason}"
    ):
        harness.run(path)


# An objective constant of magnitude >= 1e20 is read (OBJBCOORD has no infinity
# check), but SCIP treats it as infinite (#88). Observed with 4.4.0 on 2026-11-13:
# - Beispiel A + 1e20 (MIN, true optimum 1e20 + 4): status optimal, primal bound
#   1e20, while "display solution" prints +infinity and "display statistics"
#   prints "Primal Bound: unbounded".
# - stable set P3 - 1e20 (MAX, true optimum 3 - 1e20): presolve "detected
#   unboundedness", status unbounded, primal bound +1e20 (wrong sign).
HUGE_CONSTANT = [
    pytest.param(
        dataclasses.replace(BEISPIEL_A, objective_const=1e20),
        "optimal solution found",
        id="min_plus_1e20",
    ),
    pytest.param(
        dataclasses.replace(STABLE_SET_P3, objective_const=-1e20),
        "unbounded",
        id="max_minus_1e20",
    ),
]


@pytest.mark.scipsdp
@needs_scipsdp
@pytest.mark.filterwarnings("ignore::misdp.errors.NumericsWarning")
@pytest.mark.parametrize(("ir", "status"), HUGE_CONSTANT)
def test_scipsdp_misreports_huge_objective_constant(
    ir: ProblemIR, status: str, tmp_path: Path
) -> None:
    """Pin SCIP-SDP 4.4.0's result for OBJBCOORD 1e20 (not a misdp requirement).

    This is why the writer warns for such a constant. If this fails after a
    SCIP-SDP upgrade (the public 4.4.0 commit b8851022ef refuses every OBJBCOORD),
    revisit that warning and update this test and the status file.
    """
    path = write_cbf_file(ir, tmp_path / "model.cbf", annotate=False)
    result = harness.run(path)
    assert result.status == status
    assert result.objective == 1e20
