"""Checks of the authoritative fixtures in ``tests/fixtures/`` (master 5.4.1).

The golden CBF files are read with a small parser written from the CBF version 2
specification (https://cblib.zib.de/doc/format2.pdf, sections 2-3 and appendix B),
not with ``misdp.io``. The tests check that

* the files follow the byte rules of master 5.4 (W2, W8, W9),
* each golden file describes the same problem as its IR fixture, and
* the optima stated in the plan (4 and 3) hold, by brute force with numpy eigenvalues.

The parser supports only the keywords the writer may emit (W1) and raises on anything
else.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from misdp.ir import ProblemIR
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3

CBF_DIR = Path(__file__).parent / "fixtures" / "cbf"
CASES = [("beispiel_a.cbf", BEISPIEL_A), ("stable_set_p3.cbf", STABLE_SET_P3)]
CASE_IDS = ["beispiel_a", "stable_set_p3"]

FEAS_TOL = 1e-9  # tolerance for rows and for the smallest eigenvalue


@dataclass
class CbfProblem:
    """Dense view of a CBF problem in dual form (scalar variables, no PSDVAR)."""

    sense: str = ""
    n: int = 0
    integers: set[int] = field(default_factory=set)
    obj: dict[int, float] = field(default_factory=dict)
    obj_const: float = 0.0
    cones: list[str] = field(default_factory=list)  # cone of each row, in file order
    a: dict[tuple[int, int], float] = field(default_factory=dict)  # (row, var)
    b: dict[int, float] = field(default_factory=dict)  # row
    psd_sizes: list[int] = field(default_factory=list)
    # (block, var, row, col)
    h: dict[tuple[int, int, int, int], float] = field(default_factory=dict)
    d: dict[tuple[int, int, int], float] = field(default_factory=dict)  # block, r, c


def _put[K](target: dict[K, float], key: K, value: float) -> None:
    # Spec 3.2: a coefficient written twice to the same position is an error.
    assert key not in target, f"duplicate coordinate {key}"
    target[key] = value


def parse_cbf(text: str) -> CbfProblem:
    """Parse the subset of CBF version 2 that master W1 allows."""
    # Spec 2.5: lines starting with '#' are comments; whitespace-only lines are empty.
    lines: Iterator[list[str]] = iter(
        line.split() for line in text.split("\n") if line.strip() and line[0] != "#"
    )
    p = CbfProblem()
    keywords: list[str] = []

    def body(count: int) -> Iterable[list[str]]:
        return (next(lines) for _ in range(count))

    for (keyword,) in lines:
        assert keyword not in keywords, f"keyword {keyword} appears twice (spec app. B)"
        keywords.append(keyword)
        if keyword == "VER":
            assert next(lines) == ["2"]
        elif keyword == "OBJSENSE":
            (p.sense,) = next(lines)
            assert p.sense in ("MIN", "MAX")
        elif keyword in ("VAR", "CON"):
            total, ndomains = map(int, next(lines))
            domains = [(cone, int(size)) for cone, size in body(ndomains)]
            assert sum(size for _, size in domains) == total
            if keyword == "VAR":
                assert all(cone == "F" for cone, _ in domains)  # W3
                p.n = total
            else:
                p.cones = [cone for cone, size in domains for _ in range(size)]
                assert set(p.cones) <= {"L=", "L+", "L-"}
        elif keyword == "INT":
            p.integers = {int(j) for (j,) in body(int(next(lines)[0]))}
        elif keyword == "PSDCON":
            p.psd_sizes = [int(m) for (m,) in body(int(next(lines)[0]))]
        elif keyword == "OBJACOORD":
            for j, v in body(int(next(lines)[0])):
                _put(p.obj, int(j), float(v))
        elif keyword == "OBJBCOORD":
            (v,) = next(lines)
            p.obj_const = float(v)
        elif keyword == "ACOORD":
            for i, j, v in body(int(next(lines)[0])):
                _put(p.a, (int(i), int(j)), float(v))
        elif keyword == "BCOORD":
            for i, v in body(int(next(lines)[0])):
                _put(p.b, int(i), float(v))
        elif keyword == "HCOORD":
            for k, j, r, c, v in body(int(next(lines)[0])):
                hkey = (int(k), int(j), int(r), int(c))
                assert hkey[2] >= hkey[3], "upper-triangle entry (W6)"
                _put(p.h, hkey, float(v))
        elif keyword == "DCOORD":
            for k, r, c, v in body(int(next(lines)[0])):
                dkey = (int(k), int(r), int(c))
                assert dkey[1] >= dkey[2], "upper-triangle entry (W6)"
                _put(p.d, dkey, float(v))
        else:
            raise AssertionError(f"keyword {keyword} is not allowed by W1")
    assert keywords[:3] == ["VER", "OBJSENSE", "VAR"]
    return p


def from_ir(ir: ProblemIR) -> CbfProblem:
    """Translate an IR into the same dense view, with bound rows as in master W4."""
    p = CbfProblem(sense=ir.sense, n=len(ir.variables))
    p.integers = {j for j, var in enumerate(ir.variables) if var.integer}
    p.obj = dict(ir.objective)
    p.obj_const = ir.objective_const
    rows: list[tuple[str, tuple[tuple[int, float], ...], float]] = []
    for cone in ("L=", "L+", "L-"):
        rows += [(r.cone, r.coeffs, r.const) for r in ir.rows if r.cone == cone]
        for j, var in enumerate(ir.variables):
            if cone == "L+" and math.isfinite(var.lb):
                rows.append((cone, ((j, 1.0),), -var.lb))
            if cone == "L-" and math.isfinite(var.ub):
                rows.append((cone, ((j, 1.0),), -var.ub))
    for i, (cone, coeffs, const) in enumerate(rows):
        p.cones.append(cone)
        p.a.update(((i, j), v) for j, v in coeffs)
        if const != 0.0:  # W6: zeros omitted
            p.b[i] = const
    p.psd_sizes = [block.size for block in ir.psd]
    for k, block in enumerate(ir.psd):
        p.h.update(((k, j, r, c), v) for j, r, c, v in block.h)
        p.d.update(((k, r, c), v) for r, c, v in block.d)
    return p


def psd_matrices(p: CbfProblem, x: tuple[int, ...]) -> list[np.ndarray]:
    """Return ``sum_j x_j H_kj + D_k`` for every block, with both triangles filled."""
    mats = [np.zeros((m, m)) for m in p.psd_sizes]
    entries = [(k, r, c, v * x[j]) for (k, j, r, c), v in p.h.items()]
    entries += [(k, r, c, v) for (k, r, c), v in p.d.items()]
    for k, r, c, v in entries:
        mats[k][r, c] += v
        if r != c:
            mats[k][c, r] += v
    return mats


def is_feasible(p: CbfProblem, x: tuple[int, ...]) -> bool:
    values = [p.b.get(i, 0.0) for i in range(len(p.cones))]
    for (i, j), v in p.a.items():
        values[i] += v * x[j]
    for cone, value in zip(p.cones, values, strict=True):
        if cone == "L=" and abs(value) > FEAS_TOL:
            return False
        if cone == "L+" and value < -FEAS_TOL:
            return False
        if cone == "L-" and value > FEAS_TOL:
            return False
    return all(np.linalg.eigvalsh(mat)[0] >= -FEAS_TOL for mat in psd_matrices(p, x))


def brute_force(p: CbfProblem, box: range) -> tuple[float, list[tuple[int, ...]]]:
    """Return the best objective over ``box**n`` and all points that attain it."""
    assert p.integers == set(range(p.n)), "brute force needs a pure integer problem"
    sign = 1.0 if p.sense == "MIN" else -1.0
    best, argbest = math.inf, []
    for x in itertools.product(box, repeat=p.n):
        if not is_feasible(p, x):
            continue
        value = sign * (p.obj_const + sum(v * x[j] for j, v in p.obj.items()))
        if value < best - FEAS_TOL:
            best, argbest = value, [x]
        elif abs(value - best) <= FEAS_TOL:
            argbest.append(x)
    return sign * best, argbest


# ---------------------------------------------------------------------------
# Byte rules and structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("filename", "ir"), CASES, ids=CASE_IDS)
def test_golden_file_bytes(filename: str, ir: ProblemIR) -> None:
    data = (CBF_DIR / filename).read_bytes()
    assert data.isascii()  # W9 (UTF-8); no comments, so plain ASCII
    assert b"\r" not in data  # W9
    assert data.endswith(b"\n") and not data.endswith(b"\n\n")  # W2
    assert b"#" not in data  # W7: golden files use annotate=False
    assert max(len(line) for line in data.split(b"\n")) <= 509  # W8
    # W2: one empty line after each section, never two in a row
    assert b"\n\n\n" not in data


@pytest.mark.parametrize(("filename", "ir"), CASES, ids=CASE_IDS)
def test_golden_file_matches_ir_fixture(filename: str, ir: ProblemIR) -> None:
    ir.validate()
    assert parse_cbf((CBF_DIR / filename).read_text(encoding="utf-8")) == from_ir(ir)


def test_parser_rejects_duplicate_coordinates() -> None:
    text = "VER\n2\n\nOBJSENSE\nMIN\n\nVAR\n1 1\nF 1\n\nOBJACOORD\n2\n0 1.0\n0 2.0\n"
    with pytest.raises(AssertionError, match="duplicate"):
        parse_cbf(text)


def test_parser_rejects_keywords_outside_w1() -> None:
    text = "VER\n2\n\nOBJSENSE\nMIN\n\nPSDVAR\n1\n2\n\nVAR\n1 1\nF 1\n"
    with pytest.raises(AssertionError, match="PSDVAR"):
        parse_cbf(text)


# ---------------------------------------------------------------------------
# Brute-force optima
# ---------------------------------------------------------------------------


def test_beispiel_a_optimum_is_4() -> None:
    p = parse_cbf((CBF_DIR / "beispiel_a.cbf").read_text(encoding="utf-8"))
    # The diagonal of [[y1, 1.5], [1.5, y2]] forces y >= 0, so every feasible point
    # with y1 + y2 < 4 lies in [0, 3]^2. The box [-1, 7]^2 contains that square, which
    # makes the search a proof that no feasible point is better than 4.
    best, argbest = brute_force(p, range(-1, 8))
    assert best == pytest.approx(4.0)
    assert sorted(argbest) == [(1, 3), (2, 2), (3, 1)]
    # The PSD constraint alone (y1 * y2 >= 2.25) rules out the better point (1, 2).
    assert not is_feasible(p, (1, 2))


def test_stable_set_p3_optimum_is_3() -> None:
    p = parse_cbf((CBF_DIR / "stable_set_p3.cbf").read_text(encoding="utf-8"))
    # The box [-1, 2]^6 strictly contains {0, 1}^6, so the search also checks that the
    # bound rows (W4) cut off every non-binary integer point.
    best, argbest = brute_force(p, range(-1, 3))
    assert best == pytest.approx(3.0)
    assert all(set(x) <= {0, 1} for x in argbest)
    identity = (1, 0, 1, 0, 0, 1)  # X[0,0], X[1,0], X[1,1], X[2,0], X[2,1], X[2,2]
    assert identity in argbest
    # X with X[2,0] = 1 is PSD (eigenvalues 0, 1, 2) and also optimal: 0 and 2 are not
    # adjacent on the path 0-1-2.
    assert sorted(argbest) == [identity, (1, 0, 1, 1, 0, 1)]


def test_stable_set_p3_psd_cuts_off_off_diagonal_without_diagonal() -> None:
    # X[2,0] = 1 with X[2,2] = 0 gives a 2x2 minor [[1, 1], [1, 0]] with determinant -1.
    p = parse_cbf((CBF_DIR / "stable_set_p3.cbf").read_text(encoding="utf-8"))
    assert not is_feasible(p, (1, 0, 0, 1, 0, 0))
