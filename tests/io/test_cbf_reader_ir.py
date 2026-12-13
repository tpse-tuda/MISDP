"""Tests of the CBF reader semantics: cones, PSDVAR lowering, annotations (WP2 task 4).

Spec examples C.1 and C.3 are copied from the CBF version 2 document
(https://cblib.zib.de/doc/format2.pdf, appendix C, master 11), comments included.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import misdp as ms
from misdp.errors import CbfUnsupportedError, MisdpWarning
from misdp.export.latex import to_latex
from misdp.io.annotations import _split
from misdp.io.cbf_reader import read_cbf
from misdp.io.cbf_writer import write_cbf_string
from misdp.ir import (
    Group,
    LinearRow,
    MatrixVarInfo,
    ProblemIR,
    PsdBlock,
    VarInfo,
    VectorVarInfo,
)
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3

CBF_DIR = Path(__file__).parents[1] / "fixtures" / "cbf"


def cbf(*lines: str) -> str:
    return "\n".join(lines) + "\n"


HEAD = ("VER", "2", "OBJSENSE", "MIN")

SPEC_C1 = cbf(
    "# File written using this version of the Conic Benchmark Format:",
    "# | Version 2.",
    "VER",
    "2",
    "",
    "# The sense of the objective is:",
    "# | Minimize.",
    "OBJSENSE",
    "MIN",
    "",
    "# One PSD variable of this size:",
    "# | Three times three.",
    "PSDVAR",
    "1",
    "3",
    "",
    "# Three scalar variables in this one conic domain:",
    "# | Three are free.",
    "VAR",
    "3 1",
    "F 3",
    "",
    "# Five scalar constraints with affine expressions in two conic domains:",
    "# | Two are fixed to zero.",
    "# | Three are in conic quadratic domain.",
    "CON",
    "5 2",
    "L= 2",
    "Q 3",
    "",
    "# Five coordinates in F^{obj}_j coefficients:",
    "# | F^{obj}[0][0,0] = 2.0",
    "# | F^{obj}[0][1,0] = 1.0",
    "# | and more...",
    "OBJFCOORD",
    "5",
    "0 0 0 2.0",
    "0 1 0 1.0",
    "0 1 1 2.0",
    "0 2 1 1.0",
    "0 2 2 2.0",
    "",
    "# One coordinate in a^{obj}_j coefficients:",
    "# | a^{obj}[1] = 1.0",
    "OBJACOORD",
    "1",
    "1 1.0",
    "",
    "# Nine coordinates in F_ij coefficients:",
    "# | F[0,0][0,0] = 1.0",
    "# | F[0,0][1,1] = 1.0",
    "# | and more...",
    "FCOORD",
    "9",
    "0 0 0 0 1.0",
    "0 0 1 1 1.0",
    "0 0 2 2 1.0",
    "1 0 0 0 1.0",
    "1 0 1 0 1.0",
    "1 0 2 0 1.0",
    "1 0 1 1 1.0",
    "1 0 2 1 1.0",
    "1 0 2 2 1.0",
    "",
    "# Six coordinates in a_ij coefficients:",
    "# | a[0,1] = 1.0",
    "# | a[1,0] = 1.0",
    "# | and more...",
    "ACOORD",
    "6",
    "0 1 1.0",
    "1 0 1.0",
    "1 2 1.0",
    "2 1 1.0",
    "3 0 1.0",
    "4 2 1.0",
    "",
    "# Two coordinates in b_i coefficients:",
    "# | b[0] = -1.0",
    "# | b[1] = -0.5",
    "BCOORD",
    "2",
    "0 -1.0",
    "1 -0.5",
)

SPEC_C3 = cbf(
    "# File written using this version of the Conic Benchmark Format:",
    "# | Version 2.",
    "VER",
    "2",
    "",
    "# The sense of the objective is:",
    "# | Minimize.",
    "OBJSENSE",
    "MIN",
    "",
    "# One PSD variable of this size:",
    "# | Two times two.",
    "PSDVAR",
    "1",
    "2",
    "",
    "# Two scalar variables in this one conic domain:",
    "# | Two are free.",
    "VAR",
    "2 1",
    "F 2",
    "",
    "# One PSD constraint of this size:",
    "# | Two times two.",
    "PSDCON",
    "1",
    "2",
    "",
    "# One scalar constraint with its affine expression in this one conic domain:",
    "# | One is greater than or equal to zero.",
    "CON",
    "1 1",
    "L+ 1",
    "",
    "# Two coordinates in F^{obj}_j coefficients:",
    "# | F^{obj}[0][0,0] = 1.0",
    "# | F^{obj}[0][1,1] = 1.0",
    "OBJFCOORD",
    "2",
    "0 0 0 1.0",
    "0 1 1 1.0",
    "",
    "# Two coordinates in a^{obj}_j coefficients:",
    "# | a^{obj}[0] = 1.0",
    "# | a^{obj}[1] = 1.0",
    "OBJACOORD",
    "2",
    "0 1.0",
    "1 1.0",
    "",
    "# One coordinate in b^{obj} coefficient:",
    "# | b^{obj} = 1.0",
    "OBJBCOORD",
    "1.0",
    "",
    "# One coordinate in F_ij coefficients:",
    "# | F[0,0][1,0] = 1.0",
    "FCOORD",
    "1",
    "0 0 1 0 1.0",
    "",
    "# Two coordinates in a_ij coefficients:",
    "# | a[0,0] = -1.0",
    "# | a[0,1] = -1.0",
    "ACOORD",
    "2",
    "0 0 -1.0",
    "0 1 -1.0",
    "",
    "# Four coordinates in H_ij coefficients:",
    "# | H[0,0][1,0] = 1.0",
    "# | H[0,0][1,1] = 3.0",
    "# | and more...",
    "HCOORD",
    "4",
    "0 0 1 0 1.0",
    "0 0 1 1 3.0",
    "0 1 0 0 3.0",
    "0 1 1 0 1.0",
    "",
    "# Two coordinates in D_i coefficients:",
    "# | D[0][0,0] = -1.0",
    "# | D[0][1,1] = -1.0",
    "DCOORD",
    "2",
    "0 0 0 -1.0",
    "0 1 1 -1.0",
)

# Problem (4) of the spec: min <I, X1> + x1 + x2 + 1 s.t. <[[0,1],[1,0]], X1> - x1 - x2
# >= 0, x1*[[0,1],[1,3]] + x2*[[3,1],[1,0]] - I PSD, X1 PSD. X1 becomes the variables
# 2, 3, 4 = X1[0,0], X1[1,0], X1[1,1]; <[[0,1],[1,0]], X1> = 2 * X1[1,0].
SPEC_C3_IR = ProblemIR(
    name="model",
    sense="MIN",
    variables=(
        VarInfo("x0"),
        VarInfo("x1"),
        VarInfo("PSDVAR0[0,0]"),
        VarInfo("PSDVAR0[1,0]"),
        VarInfo("PSDVAR0[1,1]"),
    ),
    objective=((0, 1.0), (1, 1.0), (2, 1.0), (4, 1.0)),
    objective_const=1.0,
    rows=(LinearRow("r0", "L+", ((0, -1.0), (1, -1.0), (3, 2.0))),),
    psd=(
        PsdBlock(
            "psd0",
            2,
            ((0, 1, 0, 1.0), (0, 1, 1, 3.0), (1, 0, 0, 3.0), (1, 1, 0, 1.0)),
            ((0, 0, -1.0), (1, 1, -1.0)),
        ),
        PsdBlock("PSDVAR0", 2, ((2, 0, 0, 1.0), (3, 1, 0, 1.0), (4, 1, 1, 1.0))),
    ),
    matrix_vars=(MatrixVarInfo("PSDVAR0", 2, 2, (0, 1)),),
)


# -- spec examples (WP2 task 5) ---------------------------------------------------


def test_spec_example_c3() -> None:
    assert read_cbf(SPEC_C3) == SPEC_C3_IR
    # CBF version 3 calls it example C.4; only the version line differs
    assert read_cbf(SPEC_C3.replace("VER\n2\n", "VER\n3\n", 1)) == SPEC_C3_IR


def test_spec_example_c1_quadratic_cone_is_unsupported() -> None:
    with pytest.raises(CbfUnsupportedError, match="cone 'Q' is not supported") as info:
        read_cbf(SPEC_C1)
    assert info.value.line == "Q 3"
    assert SPEC_C1.split("\n")[info.value.line_number - 1] == "Q 3"


# -- PSDVAR lowering (pitfall 7) --------------------------------------------------

# min <C, X> with C = [[2, 1], [1, 2]] s.t. trace(X) = 1, X PSD: optimum lambda_min(C)
# = 1 at X = [[.5, -.5], [-.5, .5]]
TINY = cbf(
    *HEAD,
    "PSDVAR",
    "1",
    "2",
    "CON",
    "1 1",
    "L= 1",
    "OBJFCOORD",
    "3",
    "0 0 0 2.0",
    "0 1 0 1.0",
    "0 1 1 2.0",
    "FCOORD",
    "2",
    "0 0 0 0 1.0",
    "0 0 1 1 1.0",
    "BCOORD",
    "1",
    "0 -1.0",
)


def test_off_diagonal_coefficient_counts_twice() -> None:
    ir = read_cbf(TINY)
    assert ir.objective == ((0, 2.0), (1, 2.0), (2, 2.0))  # 2 * C[1,0] for X[1,0]
    assert ir.rows == (LinearRow("r0", "L=", ((0, 1.0), (2, 1.0)), -1.0),)
    # the lowered objective equals <C, X> at the optimum, and only with the factor 2
    x = {0: 0.5, 1: -0.5, 2: 0.5}
    assert sum(c * x[j] for j, c in ir.objective) == pytest.approx(1.0)
    c = np.array([[2.0, 1.0], [1.0, 2.0]])
    assert np.linalg.eigvalsh(c)[0] == pytest.approx(1.0)


def test_lowering_matches_trace_for_random_matrices() -> None:
    rng = np.random.default_rng(0)
    n = 3
    f = rng.normal(size=(n, n))
    f = f + f.T
    lines = [f"0 {k} {m} {float(f[k, m])!r}" for k in range(n) for m in range(k + 1)]
    ir = read_cbf(
        cbf(*HEAD, "PSDVAR", "1", str(n), "OBJFCOORD", str(len(lines)), *lines)
    )
    a = rng.normal(size=(n, n))
    x = a @ a.T
    values = [x[k, m] for k in range(n) for m in range(k + 1)]  # MatrixVarInfo order
    lowered = sum(c * values[j] for j, c in ir.objective)
    assert lowered == pytest.approx(float(np.trace(f @ x)))


def test_upper_triangle_coordinates_are_mirrored() -> None:
    upper = TINY.replace("0 1 0 1.0", "0 0 1 1.0")
    assert read_cbf(upper) == read_cbf(TINY)


def test_overflow_when_doubling_is_unsupported() -> None:
    text = TINY.replace("0 1 0 1.0", "0 1 0 1e308")
    with pytest.raises(CbfUnsupportedError, match="once doubled") as info:
        read_cbf(text)
    assert info.value.line == "0 1 0 1e308"
    read_cbf(TINY.replace("0 0 0 2.0", "0 0 0 1e308"))  # diagonal: not doubled


def test_psdvar_without_coordinates_and_several_psdvars() -> None:
    ir = read_cbf(cbf(*HEAD, "PSDVAR", "2", "1", "2", "VAR", "1 1", "F 1"))
    assert [v.name for v in ir.variables] == [
        "x0",
        "PSDVAR0[0,0]",
        "PSDVAR1[0,0]",
        "PSDVAR1[1,0]",
        "PSDVAR1[1,1]",
    ]
    assert ir.matrix_vars == (
        MatrixVarInfo("PSDVAR0", 1, 1, (0,)),
        MatrixVarInfo("PSDVAR1", 2, 2, (0, 1)),
    )
    assert [block.h for block in ir.psd] == [
        ((1, 0, 0, 1.0),),
        ((2, 0, 0, 1.0), (3, 1, 0, 1.0), (4, 1, 1, 1.0)),
    ]


# -- cones and rows ---------------------------------------------------------------


def test_variable_cones_become_bounds() -> None:
    text = cbf(
        *HEAD, "VAR", "5 5", "F 1", "L+ 1", "L- 1", "L= 1", "L+ 1", "INT", "1", "4"
    )
    ir = read_cbf(text)
    inf = math.inf
    assert [(v.lb, v.ub, v.integer) for v in ir.variables] == [
        (-inf, inf, False),
        (0.0, inf, False),
        (-inf, 0.0, False),
        (0.0, 0.0, False),
        (0.0, inf, True),
    ]
    assert not ir.has_objective and ir.rows == () and ir.psd == ()


@pytest.mark.parametrize(
    ("section", "cone"),
    [("VAR", "Q"), ("VAR", "QR"), ("VAR", "EXP"), ("CON", "EXP*"), ("CON", "QR")],
)
def test_other_cones_are_unsupported(section: str, cone: str) -> None:
    body: tuple[str, ...] = ("VAR", "3 1", f"{cone} 3")
    if section == "CON":
        body = ("VAR", "1 1", "F 1", "CON", "3 1", f"{cone} 3")
    text = cbf(*HEAD, *body)
    with pytest.raises(CbfUnsupportedError, match=re.escape(f"cone '{cone}'")) as info:
        read_cbf(text)
    assert info.value.line == f"{cone} 3"
    assert info.value.line_number == len(HEAD) + len(body)


def test_rows_are_grouped_by_cone_and_free_rows_dropped() -> None:
    text = cbf(
        *HEAD,
        "VAR",
        "1 1",
        "F 1",
        "CON",
        "5 4",
        "L- 1",
        "F 2",
        "L+ 1",
        "L= 1",
        "ACOORD",
        "5",
        "0 0 1.0",
        "1 0 2.0",
        "2 0 3.0",
        "3 0 4.0",
        "4 0 5.0",
        "BCOORD",
        "1",
        "3 -1.5",
    )
    with pytest.warns(MisdpWarning, match="line 11: 2 constraint.* free cone 'F'"):
        ir = read_cbf(text)
    assert ir.rows == (
        LinearRow("r0", "L=", ((0, 5.0),)),
        LinearRow("r1", "L+", ((0, 4.0),), -1.5),
        LinearRow("r2", "L-", ((0, 1.0),)),
    )


def test_zero_coefficients_are_dropped_and_empty_blocks_kept() -> None:
    text = cbf(
        *HEAD,
        "VAR",
        "1 1",
        "F 1",
        "PSDCON",
        "3",
        "1",
        "2",
        "1",
        "CON",
        "1 1",
        "L= 1",
        "OBJACOORD",
        "1",
        "0 0.0",
        "ACOORD",
        "1",
        "0 0 -0.0",
        "HCOORD",
        "1",
        "0 0 0 0 0.0",
        "DCOORD",
        "1",
        "1 0 0 2.0",
    )
    ir = read_cbf(text)
    assert ir.objective == () and not ir.has_objective
    assert ir.rows == (LinearRow("r0", "L=", ()),)
    # master 6 (plan PR #37): blocks without variables are kept, not dropped
    assert ir.psd == (
        PsdBlock("psd0", 1, ()),
        PsdBlock("psd1", 2, (), ((0, 0, 2.0),)),
        PsdBlock("psd2", 1, ()),
    )


def test_large_values_are_finite_data() -> None:
    # SCIP-SDP's readerrors '*infinit*' files: 1e20 is infinite only to SCIP-SDP
    text = cbf(*HEAD, "VAR", "1 1", "F 1", "OBJACOORD", "1", "0 1e20")
    assert read_cbf(text).objective == ((0, 1e20),)


def test_version_1_and_file_name(tmp_path: Path) -> None:
    path = tmp_path / "small model.CBF"
    path.write_text(cbf("VER", "1", "OBJSENSE", "MAX", "VAR", "1 1", "F 1"))
    ir = read_cbf(path)
    assert (ir.name, ir.sense, ir.variables) == ("small model", "MAX", (VarInfo("x0"),))


# -- annotations (master 5.5) -----------------------------------------------------


def _rich() -> ProblemIR:
    """An IR with every kind of annotation: names, vector, matrix, groups, bounds."""
    return ProblemIR(
        name="rich ü",
        sense="MAX",
        variables=(
            VarInfo("X[0,0]", lb=0.0),
            VarInfo("X[1,0]"),
            VarInfo("X[1,1]", lb=0.0),
            VarInfo("y[a]", integer=True, lb=0.0, ub=1.0),
            VarInfo("y[b]", lb=-2.5, ub=-2.5),
            VarInfo("zé", ub=5.0),
        ),
        objective=((3, 1.0), (5, -2.0)),
        objective_const=0.5,
        rows=(
            LinearRow("eq", "L=", ((0, 1.0), (3, -1.0)), 1.0),
            LinearRow("cut[0]", "L+", ((4, 2.0),)),
            LinearRow("one", "L+", ((5, 1.0),), -1.0),  # looks like a bound, is a row
            LinearRow("cap", "L-", ((1, 1.0), (2, 1.0)), -4.0),
        ),
        psd=(
            PsdBlock("lmi", 2, ((0, 0, 0, 1.0), (1, 1, 0, 1.0), (2, 1, 1, 1.0))),
            PsdBlock("const", 1, (), ((0, 0, 1.0),)),
        ),
        vector_vars=(VectorVarInfo("y", 3, ("a", "b")),),
        matrix_vars=(MatrixVarInfo("X", 2, 0, (0, 1)),),
        groups=(
            Group("cut", "y_b \\ge 0 " * 300, (1, 2), ()),
            Group("psd", None, (), (0, 1)),
        ),
    )


@pytest.mark.parametrize("ir", [BEISPIEL_A, STABLE_SET_P3, _rich()])
def test_annotations_restore_the_ir(ir: ProblemIR) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = read_cbf(write_cbf_string(ir), trust_latex=True)
    assert back == ir
    assert back.equivalent(ir, compare_names=True)


@pytest.mark.parametrize(
    "ir",
    [
        ProblemIR("feasible", "MAX", (VarInfo("x", lb=1.0),), has_objective=False),
        ProblemIR("zero", "MAX", (VarInfo("x"),)),  # maximize 0
    ],
)
def test_annotations_restore_the_objective_kind(ir: ProblemIR) -> None:
    text = write_cbf_string(ir)
    assert "OBJSENSE\nMIN\n" in text or ir.has_objective  # W11
    assert read_cbf(text) == ir


@pytest.mark.parametrize("filename", ["beispiel_a.cbf", "stable_set_p3.cbf"])
def test_golden_files_read_without_annotations(filename: str) -> None:
    golden = (CBF_DIR / filename).read_text(encoding="utf-8")
    ir = read_cbf(golden)
    assert ir.name == "model" and ir.variables[0].name == "x0"
    assert write_cbf_string(ir, annotate=False) == golden  # bound rows stay rows


def _annotated(ir: ProblemIR, old: str, new: str) -> str:
    text = write_cbf_string(ir)
    assert text.count(old) == 1, old
    return text.replace(old, new)


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # a bound marker on a row that is not x_j - b in L+
        (
            '# misdp-row 4 {"bound": "lb", "var": 2}',
            '# misdp-row 4 {"bound": "lb", "var": 1}',
            "file row 4 is not a bound row of variable 1",
        ),
        ('# misdp-var 5 "zé"', '# misdp-var 6 "zé"', "variable 6 does not exist"),
        ('# misdp-psd 1 "const"', '# misdp-psd 2 "const"', "PSD block 2 does not"),
        ('# misdp-row 0 "eq"', '# misdp-row 99 "eq"', "file row 99 is not a"),
        # well-formed indices, but names that break I5
        ('# misdp-var 5 "zé"', '# misdp-var 5 "y[b]"', "I5"),
        # a missing row entry would shift the IR rows that groups refer to
        ('# misdp-row 4 {"bound": "lb", "var": 2}\n', "", "do not name every row"),
        (
            '# misdp-row 4 {"bound": "lb", "var": 2}',
            '# misdp-row 4 {"bound": "lb", "var": "2"}',  # skipped by decode
            "do not name every row",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:CBF annotations. ignoring the malformed")
def test_annotations_that_do_not_fit_are_ignored(
    old: str, new: str, reason: str
) -> None:
    ir = _rich()
    with pytest.warns(MisdpWarning, match="annotations do not fit") as record:
        back = read_cbf(_annotated(ir, old, new))
    assert any(reason in str(w.message) for w in record)
    plain = read_cbf(write_cbf_string(ir, annotate=False))
    assert back == plain
    assert write_cbf_string(back, annotate=False) == write_cbf_string(
        ir, annotate=False
    )


def test_malformed_annotation_entry_only_loses_that_entry() -> None:
    ir = _rich()
    with pytest.warns(MisdpWarning, match="malformed entry 'misdp-var'"):
        back = read_cbf(
            _annotated(ir, '# misdp-var 5 "zé"', "# misdp-var 5 zé"), trust_latex=True
        )
    assert back == replace(
        ir, variables=(*ir.variables[:5], replace(ir.variables[5], name="x5"))
    )


def _bounds_file(b0: float, first: str = "lb", second: str = "ub") -> str:
    """x0 in L+ (lb 0 from VAR), rows x0 + b0 >= 0 and x0 - 5 <= 0 marked as bounds."""
    return cbf(
        "# misdp-cbf 1",
        f'# misdp-row 0 {{"bound": "{first}", "var": 0}}',
        f'# misdp-row 1 {{"bound": "{second}", "var": 0}}',
        *HEAD,
        "VAR",
        "1 1",
        "L+ 1",
        "CON",
        "2 2",
        "L+ 1",
        "L- 1",
        "ACOORD",
        "2",
        "0 0 1.0",
        "1 0 1.0",
        "BCOORD",
        "2",
        f"0 {b0!r}",
        "1 -5.0",
    )


@pytest.mark.parametrize(("b0", "lb"), [(1.0, 0.0), (-3.0, 3.0)])
def test_folded_bounds_keep_the_tighter_bound(b0: float, lb: float) -> None:
    ir = read_cbf(_bounds_file(b0))
    assert ir.variables == (VarInfo("x0", lb=lb, ub=5.0),)
    assert ir.rows == ()


def test_bound_marker_on_the_wrong_cone_is_not_folded() -> None:
    with pytest.warns(
        MisdpWarning, match="file row 0 is not a bound row of variable 0"
    ):
        ir = read_cbf(_bounds_file(-3.0, first="ub", second="lb"))
    assert ir.variables == (VarInfo("x0", lb=0.0),)
    assert [row.cone for row in ir.rows] == ["L+", "L-"]


def test_row_added_by_hand_drops_the_annotations() -> None:
    # The annotations name one row, the file has two: names could land on the wrong
    # row, so the whole block is ignored (master 5.5, plan PR #49).
    text = cbf(
        "# misdp-cbf 1",
        '# misdp-var 0 "y"',
        '# misdp-row 0 "a"',
        *HEAD,
        "VAR",
        "1 1",
        "F 1",
        "CON",
        "2 1",
        "L+ 2",
        "ACOORD",
        "2",
        "0 0 1.0",
        "1 0 2.0",
    )
    with pytest.warns(MisdpWarning, match="do not name every row"):
        ir = read_cbf(text)
    assert [v.name for v in ir.variables] == ["x0"]
    assert [row.name for row in ir.rows] == ["r0", "r1"]


def test_maximize_zero_without_annotations() -> None:
    # W11 writes OBJSENSE MIN for a feasibility problem, so MAX means "maximize 0",
    # and writing the IR again gives the same file.
    text = "VER\n2\n\nOBJSENSE\nMAX\n\nVAR\n1 1\nF 1\n"
    ir = read_cbf(text)
    assert (ir.sense, ir.has_objective) == ("MAX", True)
    assert write_cbf_string(ir, annotate=False) == text


@pytest.mark.parametrize(
    ("lines", "line_number", "match"),
    [
        (("VAR", "100000000000000000000 1", "F 100000000000000000000"), 6, "VAR"),
        (("CON", "10000001 1", "L= 10000001"), 6, "10000001 constraints are more"),
        (("PSDVAR", "2", "3", "100000000000000000000"), 8, "'PSDVAR': the matrices"),
    ],
    ids=["var", "con", "psdvar"],
)
def test_huge_counts_fail_fast(
    lines: tuple[str, ...], line_number: int, match: str
) -> None:
    # a 60-byte file must not make the reader allocate 10**20 variables
    with pytest.raises(CbfUnsupportedError, match=re.escape(match)) as info:
        read_cbf(cbf(*HEAD, *lines))
    assert info.value.line_number == line_number


# -- group LaTeX from a file is untrusted (master 5.5, issue #97) -------------------

# The ".aux" route of issue #97: no denied name, but pdflatex writes \@@input into
# the .aux file and reads the file on the second run.
AUX_LABEL = r"y \tag{1}\label{\string\@@input\space /etc/passwd }"


def test_group_latex_from_a_file_is_dropped_with_one_warning() -> None:
    labelled = tuple(Group(f"g{i}", f"r_{i} \\ge 0", (i,), ()) for i in range(4))
    ir = replace(_rich(), groups=(*labelled, Group("psd", None, (), (0, 1))))
    text = write_cbf_string(ir)
    with pytest.warns(MisdpWarning) as record:
        back = read_cbf(text)
    assert [str(w.message) for w in record] == [
        "CBF file: the LaTeX of 4 constraint group(s) ('g0', 'g1', 'g2', ...) is "
        "dropped; names, rows and blocks are kept. Group LaTeX from a file is "
        "untrusted input. For a file you trust, pass trust_latex=True (command "
        "line: --trust-latex)."
    ]
    assert back == replace(ir, groups=tuple(replace(g, latex=None) for g in ir.groups))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert read_cbf(text, trust_latex=True) == ir


@pytest.mark.parametrize(
    ("ir", "annotate"),
    [
        (replace(_rich(), groups=(Group("psd", None, (), (0, 1)),)), True),
        (STABLE_SET_P3, False),
    ],
    ids=["groups-without-latex", "no-annotations"],
)
def test_no_warning_without_group_latex(ir: ProblemIR, annotate: bool) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read_cbf(write_cbf_string(ir, annotate=annotate))


def test_model_read_passes_trust_latex_on(tmp_path: Path) -> None:
    path = tmp_path / "s.cbf"
    path.write_text(write_cbf_string(STABLE_SET_P3), encoding="utf-8")
    with pytest.warns(
        MisdpWarning, match=r"LaTeX of 1 constraint group\(s\) \('edge'\)"
    ):
        dropped = ms.Model.read(path).compile()
    assert all(group.latex is None for group in dropped.groups)
    kept = ms.Model.read(path, trust_latex=True).compile()
    assert kept.equivalent(STABLE_SET_P3, compare_names=True)


def test_aux_trick_of_issue_97_does_not_reach_to_latex_by_default() -> None:
    m = ms.Model("aux")
    y = m.add_var("y", lb=0)
    m.add_constraint(y <= 1, name="g", latex=AUX_LABEL)
    m.optimize(y)
    ir = m.compile()
    with pytest.warns(MisdpWarning, match=r"uses \\label"):  # denied since #110
        assert AUX_LABEL not in to_latex(ir)
    with pytest.warns(MisdpWarning, match=r"LaTeX of 1 constraint group\(s\) \('g'\)"):
        text = to_latex(read_cbf(write_cbf_string(ir)))
    assert "@@input" not in text
    assert r"y \le 1" in text  # the group prints its row instead


def test_annotations_that_do_not_fit_warn_with_a_bounded_text() -> None:
    # #326: one I6 problem per matrix entry went into the warning, n(n+1)/2 lines:
    # 4 kB of file gave 27 MB of text (n = 800)
    n = 50
    count = n * (n + 1) // 2
    payload = json.dumps(
        {"name": "X", "first_var": 0, "size": n, "labels": [*range(n)]}
    )
    first, *rest = _split(payload)
    lines = [
        "# misdp-cbf 1",
        f"# misdp-matrix {first}",
        *(f"# misdp+ {p}" for p in rest),
    ]
    text = "\n".join([*lines, "VER", "2", "", "OBJSENSE", "MIN", "", "VAR"])
    with pytest.warns(MisdpWarning, match="annotations do not fit") as record:
        read_cbf(f"{text}\n{count} 1\nF {count}\n")
    (message,) = [str(w.message) for w in record]
    assert f"ProblemIR is invalid ({count} problems):" in message
    assert message.count("\n- I6: matrix variable 'X'") == 10
    assert f"\n- ... and {count - 10} more" in message
    assert len(message) < 2000
