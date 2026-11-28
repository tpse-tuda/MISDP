"""Example registry: every example builds, writes CBF and has its expected optimum.

WP4 task 4 (US-12 AC1, US-14 AC1/AC2). Optima are checked with the brute-force
oracle where every variable is integer and bounded, or can be made so without
changing the optimum (explained at each case). The relaxation oracle bounds every
optimum (skips without cvxpy), and the
``scipsdp`` test confirms them with SCIP-SDP where a binary is available.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import itertools
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import misdp as ms
from misdp.examples import (
    REGISTRY,
    max_cut,
    stable_set,
)
from misdp.ir import ProblemIR, VarInfo
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3
from tests.oracles.brute_force import brute_force
from tests.oracles.relaxation import assert_bounds

NAMES = list(REGISTRY)
C5 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
HARNESS = Path(__file__).resolve().parents[2] / "tools" / "run_scipsdp.py"
# a hang must fail, not block
SCIPSDP_TIME_LIMIT = 300.0


def _load_harness(path: Path = HARNESS) -> ModuleType:
    """Load the step 27 harness from its file, or skip when it does not exist yet.

    Under plain ``pytest`` (import mode ``importlib``) the repository root is not on
    ``sys.path``, so ``import tools.run_scipsdp`` fails even when the file exists.
    """
    if not path.is_file():
        pytest.skip(f"harness not merged ({path.name}, step 27)")
    spec = importlib.util.spec_from_file_location("run_scipsdp", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up in sys.modules while the class body runs
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _with_vars(ir: ProblemIR, change: Callable[[VarInfo], VarInfo]) -> ProblemIR:
    return dataclasses.replace(ir, variables=tuple(change(v) for v in ir.variables))


def _enumerable(name: str, ir: ProblemIR) -> ProblemIR:
    """Return the default IR of ``name`` with the same optimum and only integer vars."""
    if name == "beispiel_a":
        # the LMI forces y >= 0; a sum below 4 needs y1, y2 <= 3, so the box keeps it
        return _with_vars(ir, lambda v: dataclasses.replace(v, lb=-2.0, ub=6.0))
    return ir


def _psd_matrix(ir: ProblemIR, block: int, x: list[float]) -> np.ndarray:
    psd = ir.psd[block]
    M = np.zeros((psd.size, psd.size))
    for j, r, c, value in psd.h:
        M[r, c] += value * x[j]
    for r, c, value in psd.d:
        M[r, c] += value
    return M + np.tril(M, -1).T


# -- registry ---------------------------------------------------------------------


def test_registry_names() -> None:
    assert NAMES == [
        "beispiel_a",
        "stable_set",
        "max_cut",
    ]


@pytest.mark.parametrize("name", NAMES)
def test_module_interface(name: str) -> None:
    module: ModuleType = REGISTRY[name]
    for attr in ("TITLE", "REFERENCE", "LATEX"):
        assert isinstance(getattr(module, attr), str)
        assert getattr(module, attr).strip()
    assert isinstance(module.EXPECTED_OPTIMUM, float)
    assert isinstance(module.build(), ms.Model)


def test_import_does_not_need_networkx() -> None:
    code = "import sys, misdp.examples; assert 'networkx' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_slide_examples_match_ir_fixtures() -> None:
    beispiel = REGISTRY["beispiel_a"].build().compile()
    assert beispiel.equivalent(BEISPIEL_A, compare_names=True)
    slide = REGISTRY["stable_set"].build().compile()
    assert slide.equivalent(STABLE_SET_P3, compare_names=True)


# -- expected optima ------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_expected_optimum_brute_force(name: str) -> None:
    """The optimum of the compiled model is the expected one."""
    module = REGISTRY[name]
    result = brute_force(_enumerable(name, module.build().compile()))
    assert result != "infeasible"
    assert result[0] == pytest.approx(module.EXPECTED_OPTIMUM, abs=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_relaxation_bounds_expected_optimum(name: str) -> None:
    module = REGISTRY[name]
    assert_bounds(module.build().compile(), module.EXPECTED_OPTIMUM)


@pytest.mark.scipsdp
@pytest.mark.parametrize("name", NAMES)
def test_expected_optimum_scipsdp(name: str, tmp_path: Path) -> None:
    harness = _load_harness()
    if harness.find_binary() is None:
        pytest.skip("SCIP-SDP not found (set MISDP_SCIPSDP or put scipsdp on PATH)")
    module = REGISTRY[name]
    path = module.build().write(tmp_path / f"{name}.cbf")
    # SCIP-SDP's default sdpsolvergaptol and sdpsolverfeastol are 1e-5
    expected = pytest.approx(module.EXPECTED_OPTIMUM, rel=1e-5, abs=1e-6)
    assert harness.solve(path, time_limit=SCIPSDP_TIME_LIMIT) == expected


def test_load_harness_by_path(tmp_path: Path) -> None:
    fake = tmp_path / "run_scipsdp.py"
    fake.write_text("def solve(path):\n    return 4.0\n")
    assert _load_harness(fake).solve("beispiel_a.cbf") == 4.0
    with pytest.raises(pytest.skip.Exception, match="harness not merged"):
        _load_harness(tmp_path / "missing.py")


# -- further instances ------------------------------------------------------------


@pytest.mark.parametrize(
    ("graph", "optimum"),
    [
        ([(0, 1), (1, 2), (2, 0)], 2.0),
        (C5, 4.0),
        (list(itertools.combinations(range(4), 2)), 4.0),
    ],
    ids=["K3", "C5", "K4"],
)
def test_max_cut_known_optima(graph: list[tuple[int, int]], optimum: float) -> None:
    result = brute_force(max_cut.build(graph).compile())
    assert result != "infeasible"
    assert result[0] == optimum


@pytest.mark.scipsdp
def test_max_cut_c5_scipsdp(tmp_path: Path) -> None:
    # milestone M2: Max-Cut on C5 is 4 (briefing)
    harness = _load_harness()
    if harness.find_binary() is None:
        pytest.skip("SCIP-SDP not found (set MISDP_SCIPSDP or put scipsdp on PATH)")
    path = max_cut.build(C5).write(tmp_path / "max_cut_c5.cbf")
    assert harness.solve(path) == pytest.approx(4.0, rel=1e-5, abs=1e-6)


def test_stable_set_slide_model_has_optimum_n() -> None:
    # X = I is always feasible: the slide model does not compute the stability number
    result = brute_force(stable_set.build(C5).compile())
    assert result != "infeasible"
    assert result[0] == 5.0


def test_graph_examples_accept_networkx() -> None:
    nx = pytest.importorskip("networkx")
    for module in (stable_set, max_cut):
        from_nx = module.build(nx.cycle_graph(5)).compile()
        # networkx lists edge (0, 4) before (1, 2): same rows, other order
        assert from_nx.equivalent(module.build(C5).compile(), ignore_row_order=True)
