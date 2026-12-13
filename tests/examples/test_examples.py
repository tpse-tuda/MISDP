"""Example registry: every example builds, writes CBF and has its expected optimum.

WP4 task 4 (US-12 AC1, US-14 AC1/AC2). Optima are checked with the brute-force
oracle where every variable is integer and bounded, or can be made so without
changing the optimum (explained at each case). The CLS example keeps a continuous
objective variable; its optimum is checked in closed form and its LMI point by
point. The relaxation oracle bounds every optimum (skips without cvxpy), and the
``scipsdp`` test confirms them with SCIP-SDP where a binary is available.

``INSTANCE`` and ``VARIABLE_NAMES`` are the input and the expected names of the AI
evaluation (WP6 step 55): the numbers in ``INSTANCE`` rebuild the default model, and
every variable of it has one documented name pattern.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import inspect
import itertools
import math
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import misdp as ms
from misdp.examples import (
    REGISTRY,
    beispiel_a,
    cardinality_least_squares,
    dual_lmi,
    max_cut,
    min_k_partitioning,
    stable_set,
    truss_topology,
)
from misdp.ir import ProblemIR, VarInfo
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3
from tests.oracles.brute_force import brute_force
from tests.oracles.relaxation import assert_bounds, relaxation

NAMES = list(REGISTRY)
C5 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
HARNESS = Path(__file__).resolve().parents[2] / "tools" / "run_scipsdp.py"
# min_k_partitioning may be numerically hard for DSDP; a hang must fail, not block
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
    if name == "truss_topology":
        # tau enters only as +2 tau I (PSD) and tau <= C_max = 1: tau = 1 is optimal
        return _with_vars(
            ir,
            lambda v: (
                dataclasses.replace(v, integer=True, lb=1.0, ub=1.0)
                if v.name == "tau"
                else v
            ),
        )
    if name == "cardinality_least_squares":
        pytest.skip("tau is continuous; see test_cls_optimum_closed_form")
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
        "dual_lmi",
        "truss_topology",
        "cardinality_least_squares",
        "min_k_partitioning",
    ]


@pytest.mark.parametrize("name", NAMES)
def test_module_interface(name: str) -> None:
    module: ModuleType = REGISTRY[name]
    for attr in ("TITLE", "REFERENCE", "LATEX", "INSTANCE"):
        assert isinstance(getattr(module, attr), str)
        assert getattr(module, attr).strip()
    assert isinstance(module.EXPECTED_OPTIMUM, float)
    assert isinstance(module.VARIABLE_NAMES, dict)
    assert isinstance(module.build(), ms.Model)


# -- INSTANCE and VARIABLE_NAMES (input and names for the AI evaluation) ----------


def _latex_value(text: str) -> Any:
    """``2``, ``(1, 2)^\\top``, ``\\{(0, 1)\\}`` or a ``pmatrix`` as a Python value."""
    for old, new in (
        (r"^\top", ""),
        (r"\begin{pmatrix}", "[["),
        (r"\end{pmatrix}", "]]"),
        ("\\\\", "], ["),
        ("&", ","),
        (r"\{", "["),
        (r"\}", "]"),
    ):
        text = text.replace(old, new)
    return ast.literal_eval(text.strip())


def _instance_data(instance: str) -> dict[str, Any]:
    """Every ``$symbol = value$`` of ``instance`` whose value is a literal.

    Formulas such as ``$\\ell_e = \\|v_i - v_j\\|$`` are not data and are skipped;
    a datum the test needs and cannot find fails with a ``KeyError``.
    """
    segments = instance.split("$")
    assert len(segments) % 2 == 1, "unbalanced $ in INSTANCE"
    data: dict[str, Any] = {}
    for math_text in segments[1::2]:
        symbol, equals, value = math_text.partition("=")
        if not equals:
            continue
        try:
            parsed = _latex_value(value)
        except (ValueError, SyntaxError):
            continue
        assert symbol.strip() not in data, f"{symbol.strip()} defined twice"
        data[symbol.strip()] = parsed
    return data


def _build_arguments(name: str, d: dict[str, Any]) -> dict[str, Any]:
    """The arguments of ``build()`` as read off ``LATEX`` and ``INSTANCE``."""
    if name == "beispiel_a":
        return {}
    if name in ("stable_set", "max_cut"):
        return {"graph": d["E"], "n": d["n"]}
    if name == "dual_lmi":
        integer = r"y \in \mathbb{Z}^m" in dual_lmi.LATEX
        return {
            "c": d["c"],
            "A": [d[f"A_{k}"] for k in range(1, d["m"] + 1)],
            "A0": d["A_0"],
            "vtype": "integer" if integer else "continuous",
            "lb": d[r"\ell"],
            "ub": d["u"],
        }
    if name == "truss_topology":
        loads = 1 if np.ndim(d["Q"]) == 1 else np.shape(d["Q"])[1]
        assert d["k"] == d["I_k"] == loads, "k and I_k are the columns of Q"
        return {
            "nodes": d["V"],
            "fixed": d["F"],
            "load": d["Q"],
            "bars": d["E"],
            "areas": d[r"\mathcal{A}"],
            "cmax": d[r"C_{\max}"],
            "kappa": d[r"\kappa"],
        }
    if name == "cardinality_least_squares":
        assert (d["m"], d["d"]) == np.shape(d["A"]), "A is m x d"
        return {"A": d["A"], "b": d["b"], "k": d["k"], "rho": d[r"\rho"]}
    if name == "min_k_partitioning":
        C, n = d["C"], d["n"]
        assert [list(row) for row in zip(*C, strict=True)] == C, "C is symmetric"
        return {
            "graph": [(i, j, C[i][j]) for i in range(n) for j in range(i + 1, n)],
            "k": d["k"],
            "n": n,
            "node_weights": d["w"],
            "lower": d[r"\ell"],
            "upper": d["u"],
        }
    raise AssertionError(f"no argument mapping for {name}")


def _rebuild(module: ModuleType, arguments: dict[str, Any]) -> ProblemIR:
    """``build(**arguments)`` with every parameter given, none left at its default."""
    missing = set(inspect.signature(module.build).parameters) - set(arguments)
    assert not missing, f"INSTANCE does not give {sorted(missing)}"
    model: ms.Model = module.build(**arguments)
    return model.compile()


@pytest.mark.parametrize("name", NAMES)
def test_instance_holds_the_default_data(name: str) -> None:
    """``build()`` from the numbers in ``INSTANCE`` alone is the default model."""
    module = REGISTRY[name]
    rebuilt = _rebuild(module, _build_arguments(name, _instance_data(module.INSTANCE)))
    assert rebuilt.equivalent(module.build().compile(), compare_names=True)


def test_beispiel_a_latex_holds_its_data() -> None:
    """``build()`` has no parameters; the off-diagonal 1.5 is read from ``LATEX``."""
    found = re.search(r"\\begin\{pmatrix\}.*?\\end\{pmatrix\}", beispiel_a.LATEX)
    assert found is not None
    text = found.group().replace("y_1", "None").replace("y_2", "None")
    (y1_entry, upper), (lower, y2_entry) = _latex_value(text)
    assert y1_entry is None and y2_entry is None
    m = ms.Model("beispiel_a")
    y1 = m.add_var("y1", vtype="integer")
    y2 = m.add_var("y2", vtype="integer")
    m.add_constraint(ms.matrix([[y1, upper], [lower, y2]]) >> 0)
    m.optimize(y1 + y2)
    assert m.compile().equivalent(beispiel_a.build().compile(), compare_names=True)


@pytest.mark.parametrize(
    ("name", "datum", "value", "message"),
    [
        ("cardinality_least_squares", "m", 6, "A is m x d"),
        ("cardinality_least_squares", "d", 5, "A is m x d"),
        ("truss_topology", "k", 2, "columns of Q"),
        ("truss_topology", "I_k", 2, "columns of Q"),
    ],
)
def test_arguments_check_the_sizes(
    name: str, datum: str, value: int, message: str
) -> None:
    """Sizes that no ``build()`` parameter takes must still agree with the data."""
    data = _instance_data(REGISTRY[name].INSTANCE)
    data[datum] = value
    with pytest.raises(AssertionError, match=message):
        _build_arguments(name, data)


def test_rebuild_needs_every_parameter() -> None:
    module = cardinality_least_squares
    data = _instance_data(module.INSTANCE)
    arguments = _build_arguments("cardinality_least_squares", data)
    del arguments["rho"]
    with pytest.raises(AssertionError, match=r"does not give \['rho'\]"):
        _rebuild(module, arguments)


def _name_pattern(pattern: str) -> re.Pattern[str]:
    """``"z_{u}_{v}"`` -> a regex matching ``z_0_1``; each ``{index}`` is a number."""
    return re.compile(re.sub(r"\\\{\w+\\\}", r"\\d+", re.escape(pattern)))


def _check_names(
    names: dict[str, str], variables: list[str], latex: str, instance: str
) -> None:
    """Every variable has exactly one pattern of ``names``, every pattern a variable,
    every symbol is a whole symbol of ``latex``, every pattern is a ``\\verb`` of
    ``instance``, and every other ``\\verb`` there is a real name (a variable, or the
    vector or matrix ``z`` of ``z[0]``) or a placeholder of a pattern (``{i}``)."""
    patterns = {s: _name_pattern(p) for s, p in names.items()}
    hits = dict.fromkeys(patterns, 0)
    for var in variables:
        symbols = [s for s, regex in patterns.items() if regex.fullmatch(var)]
        assert len(symbols) == 1, f"{var!r} matches {symbols}"
        hits[symbols[0]] += 1
    assert all(hits.values()), f"patterns without a variable: {hits}"
    for symbol in names:
        # not inside a longer symbol: "y" is not a symbol of "y_1", nor "X" of "\Xi"
        whole = rf"(?<![\w\\]){re.escape(symbol)}(?!\w)"
        assert re.search(whole, latex), f"{symbol!r} is not a symbol of LATEX"
    # the LLM reads the same names in INSTANCE
    verbatim = set(re.findall(r"\\verb\|([^|]*)\|", instance))
    assert set(names.values()) <= verbatim, "INSTANCE does not name every pattern"
    placeholders = set(re.findall(r"\{\w+\}", "".join(names.values())))
    for text in verbatim - set(names.values()):
        real = text in variables or any(v.startswith(f"{text}[") for v in variables)
        assert text in placeholders or real, f"\\verb|{text}| is not a variable name"


# Index ranges behind each pattern of the default models, written out here so that
# a change of index base or order (z_1_2, z_{v}_{u}, ...) fails: WP6 step 55
# compares a converted model's names with these.
_INDEXES: dict[str, dict[str, list[dict[str, int]]]] = {
    "beispiel_a": {"y_1": [{}], "y_2": [{}]},
    "stable_set": {"X": [{"u": u, "v": v} for u in range(3) for v in range(u + 1)]},
    "max_cut": {
        "z_{uv}": [{"u": u, "v": v} for u in range(5) for v in range(u + 1, 5)]
    },
    "dual_lmi": {"y_k": [{"j": j} for j in range(3)]},
    "truss_topology": {
        "x_e^a": [{"e": e, "t": t} for e in range(5) for t in range(2)],
        r"\tau": [{}],
    },
    "cardinality_least_squares": {"z_j": [{"i": i} for i in range(4)], r"\tau": [{}]},
    "min_k_partitioning": {
        "Y_{ij}": [{"i": i, "j": j} for i in range(6) for j in range(i + 1, 6)]
    },
}


@pytest.mark.parametrize("name", NAMES)
def test_variable_names_are_pinned(name: str) -> None:
    """Each pattern filled in with the index ranges above gives exactly the names of
    ``build()``'s variables; the symbols are exactly those of the table."""
    names, indexes = REGISTRY[name].VARIABLE_NAMES, _INDEXES[name]
    assert set(names) == set(indexes)
    expected = [names[s].format(**i) for s, ranges in indexes.items() for i in ranges]
    variables = [v.name for v in REGISTRY[name].build().compile().variables]
    assert sorted(variables) == sorted(expected)


@pytest.mark.parametrize("name", NAMES)
def test_variable_names_match_the_model(name: str) -> None:
    """Every variable of ``build()`` has exactly one documented name pattern."""
    module = REGISTRY[name]
    variables = [v.name for v in module.build().compile().variables]
    _check_names(module.VARIABLE_NAMES, variables, module.LATEX, module.INSTANCE)


@pytest.mark.parametrize(
    ("names", "variables", "message"),
    [
        ({"y_1": "y1"}, ["y1", "w"], r"'w' matches \[\]"),
        ({"y_1": "y{i}", "y_2": "y2"}, ["y2"], r"'y2' matches \['y_1', 'y_2'\]"),
        ({"y_1": "y1", "y_2": "y2"}, ["y1"], "without a variable"),
        ({"q": "y1"}, ["y1"], "not a symbol of LATEX"),
        ({"y": "y1"}, ["y1"], "not a symbol of LATEX"),
        ({"y_1": "y1", "y_2": "w"}, ["y1", "w"], "INSTANCE does not name"),
        ({"y_1": "y1"}, ["y1"], r"\\verb\|y2\| is not a variable name"),
    ],
    ids=[
        "unnamed-variable",
        "two-patterns",
        "unused-pattern",
        "not-in-latex",
        "part-of-a-symbol",
        "verb",
        "example-not-a-variable",
    ],
)
def test_check_names_rejects(
    names: dict[str, str], variables: list[str], message: str
) -> None:
    latex, instance = r"y_1 + y_2", r"\verb|y1| and \verb|y2|"
    with pytest.raises(AssertionError, match=message):
        _check_names(names, variables, latex, instance)


def test_check_names_rejects_an_unknown_placeholder() -> None:
    instance = r"\verb|z[{i}]|, where \verb|{w}| stands for a number"
    with pytest.raises(AssertionError, match=r"\\verb\|\{w\}\| is not"):
        _check_names({"z_j": "z[{i}]"}, ["z[0]"], r"\sum_j z_j", instance)


def test_check_names_accepts_placeholders_and_container_names() -> None:
    instance = r"\verb|z[{i}]| of \verb|z|, \verb|{i}| a number, e.g. \verb|z[1]|"
    _check_names({"z_j": "z[{i}]"}, ["z[0]", "z[1]"], r"\sum_j z_j", instance)


def test_min_k_arguments_need_a_symmetric_c() -> None:
    with pytest.raises(AssertionError, match="symmetric"):
        _build_arguments("min_k_partitioning", {"C": [[0, 1], [2, 0]], "n": 2})


def test_instance_parser() -> None:
    text = (
        r"$n = 3$, $E = \{(0, 1), (1, 2)\}$, $b = (1, -2.5)^\top$, "
        r"$\ell_e = \|v_i - v_j\|$, $0 \le u$, "
        r"$A = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$"
    )
    assert _instance_data(text) == {
        "n": 3,
        "E": [(0, 1), (1, 2)],
        "b": (1, -2.5),
        "A": [[1, 0], [0, -1]],
    }
    with pytest.raises(AssertionError, match="defined twice"):
        _instance_data("$k = 1$ and $k = 2$")
    with pytest.raises(AssertionError, match="unbalanced"):
        _instance_data("$k = 1")
    assert _name_pattern("X[{u},{v}]").fullmatch("X[10,2]")
    assert not _name_pattern("z_{u}_{v}").fullmatch("z_0")


def test_import_does_not_need_networkx() -> None:
    code = "import sys, misdp.examples; assert 'networkx' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("name", NAMES)
def test_writes_cbf_that_reads_back(name: str, tmp_path: Path) -> None:
    model = REGISTRY[name].build()
    path = model.write(tmp_path / f"{name}.cbf")
    assert ms.read_cbf(path, trust_latex=True).equivalent(
        model.compile(), compare_names=True
    )


def test_slide_examples_match_ir_fixtures() -> None:
    beispiel = REGISTRY["beispiel_a"].build().compile()
    assert beispiel.equivalent(BEISPIEL_A, compare_names=True)
    slide = REGISTRY["stable_set"].build().compile()
    assert slide.equivalent(STABLE_SET_P3, compare_names=True)


# -- expected optima ------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_expected_optimum_brute_force(name: str, tmp_path: Path) -> None:
    """The optimum of the written CBF file, read back, is the expected one."""
    module = REGISTRY[name]
    path = module.build().write(tmp_path / f"{name}.cbf")
    result = brute_force(_enumerable(name, ms.read_cbf(path, trust_latex=True)))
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


def _min_partition(
    edges: list[tuple[int, int, float]],
    n: int,
    k: int,
    lower: float | None,
    upper: float | None,
    node_weights: list[float] | None,
) -> float:
    """Independent check: try every assignment of nodes to k labels."""
    w = [1.0] * n if node_weights is None else node_weights
    best = math.inf
    for labels in itertools.product(range(k), repeat=n):
        part = [sum(w[j] for j in range(n) if labels[j] == labels[i]) for i in range(n)]
        if lower is not None and min(part) < lower:
            continue
        if upper is not None and max(part) > upper:
            continue
        cost = sum(c for u, v, c in edges if labels[u] == labels[v])
        best = min(best, cost)
    return best


K5_NEGATIVE = [(i, j, -1.0) for i in range(5) for j in range(i + 1, 5)]


@pytest.mark.parametrize(
    ("edges", "n", "k", "lower", "upper", "node_weights"),
    [
        (list(min_k_partitioning.CLIQUE_K6), 6, 3, 2.0, 2.0, None),
        ([(u, v, 1.0) for u, v in C5], 5, 2, None, None, None),
        (
            [(0, 1, 3.0), (1, 2, -1.0), (2, 3, 2.0), (0, 3, 1.0), (0, 2, 2.0)],
            4,
            2,
            1.0,
            3.0,
            None,
        ),
        # the size rows bind: -4 with them, -10 (one part) without
        (K5_NEGATIVE, 5, 2, 2.0, 3.0, None),
        # the node weights matter: -4 with them, infeasible with unit weights
        (K5_NEGATIVE, 5, 2, 3.0, 4.0, [2.0, 1.0, 1.0, 1.0, 1.0]),
    ],
    ids=["default-K6", "C5-k2", "weighted-sizes", "K5-sizes-bind", "K5-node-weights"],
)
def test_min_k_partitioning_matches_enumeration(
    edges: list[tuple[int, int, float]],
    n: int,
    k: int,
    lower: float | None,
    upper: float | None,
    node_weights: list[float] | None,
) -> None:
    model = min_k_partitioning.build(
        edges, k, n=n, node_weights=node_weights, lower=lower, upper=upper
    )
    result = brute_force(model.compile())
    assert result != "infeasible"
    expected = _min_partition(edges, n, k, lower, upper, node_weights)
    assert result[0] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("y", "feasible"),
    [
        ((0, 0, 8), True),  # optimal
        ((1, 2, 5), True),  # optimal
        ((3, 0, 5), True),
        ((0, 1, 1), False),  # violates only block 1: [[y1, y2], [y2, y3]]
        ((1, 0, 0), False),  # violates only block 2: [[y3, y1], [y1, 2.1]]
        ((3, 0, 4), False),  # violates only block 2 (feasible if 2.1 were 2.25)
        ((0, 0, 0), False),  # violates only y1 + y2 + y3 >= 1
        ((0, 0, 9), False),  # violates only y1 + y2 + y3 <= 8
    ],
)
def test_dual_lmi_matches_example_small(
    y: tuple[int, int, int], feasible: bool
) -> None:
    """Every constraint of example_small.dat-s is in the LMI, not just active ones."""
    ir = dual_lmi.build().compile()
    assert len(ir.psd) == 1 and not ir.rows
    smallest = np.linalg.eigvalsh(_psd_matrix(ir, 0, [float(v) for v in y]))[0]
    assert (smallest >= -1e-9) == feasible


def test_truss_optimum_by_compliance() -> None:
    """Independent check: enumerate area choices, compliance f^T A^+ f / 2 <= C_max."""
    coords = np.array(truss_topology.NODES)
    free = [2, 3]
    bars = [(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    f = np.array(truss_topology.LOAD)
    stiff, lengths = [], []
    for i, j in bars:
        diff = coords[i] - coords[j]
        b = np.zeros(4)
        for v, sign in ((i, 1.0), (j, -1.0)):
            if v in free:
                b[2 * free.index(v) : 2 * free.index(v) + 2] = sign * diff
        lengths.append(np.linalg.norm(diff))
        stiff.append(np.outer(b, b) / lengths[-1] ** 3)
    best = math.inf
    for choice in itertools.product((0.0, 1.0, 2.0), repeat=len(bars)):
        K = sum(a * S for a, S in zip(choice, stiff, strict=True))
        u = np.linalg.lstsq(K, f, rcond=None)[0]
        if np.allclose(K @ u, f) and f @ u / 2 <= 1.0 + 1e-12:
            best = min(best, float(np.dot(choice, lengths)))
    assert best == pytest.approx(truss_topology.EXPECTED_OPTIMUM)


def _cls_values(
    A: np.ndarray, b: np.ndarray, rho: float
) -> dict[tuple[int, ...], float]:
    m, d = A.shape
    return {
        z: float(b @ np.linalg.solve(np.eye(m) + A @ np.diag(z) @ A.T / rho, b))
        for z in itertools.product((0, 1), repeat=d)
    }


def test_cls_optimum_closed_form() -> None:
    A, b = cardinality_least_squares.A, cardinality_least_squares.B
    values = _cls_values(A, b, 1.0)
    best = min(v for z, v in values.items() if sum(z) <= 2)
    assert best == pytest.approx(cardinality_least_squares.EXPECTED_OPTIMUM, abs=1e-12)


# rho = 5 tells 1/rho from rho; rho = 1 cannot (parked AG question 3)
@pytest.mark.parametrize("rho", [1.0, 5.0])
def test_cls_value_is_the_ridge_residual(rho: float) -> None:
    """The docstring's claim: b^T M(z)^{-1} b = min ||A_S x - b||^2 + rho ||x||^2."""
    A, b = cardinality_least_squares.A, cardinality_least_squares.B
    for z, value in _cls_values(A, b, rho).items():
        S = [j for j, chosen in enumerate(z) if chosen]
        x = np.linalg.solve(A[:, S].T @ A[:, S] + rho * np.eye(len(S)), A[:, S].T @ b)
        ridge = np.sum((A[:, S] @ x - b) ** 2) + rho * np.sum(x**2)
        assert ridge == pytest.approx(value)


@pytest.mark.parametrize("rho", [1.0, 5.0])
def test_cls_lmi_is_the_schur_bound(rho: float) -> None:
    """At every z the LMI holds exactly for tau >= b^T M(z)^{-1} b."""
    ir = cardinality_least_squares.build(rho=rho).compile()
    values = _cls_values(cardinality_least_squares.A, cardinality_least_squares.B, rho)
    for z, tau in values.items():
        smallest = np.linalg.eigvalsh(_psd_matrix(ir, 0, [*z, tau]))[0]
        below = np.linalg.eigvalsh(_psd_matrix(ir, 0, [*z, tau - 1e-6]))[0]
        assert -1e-9 <= smallest < 1e-9 < -below
    cardinality = ir.rows[0]
    assert cardinality.cone == "L-"
    assert cardinality.coeffs == ((0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0))
    assert cardinality.const == -2.0


def test_cls_model_optimum_by_fixing_z() -> None:
    """Enumerate z, fix it by bounds, solve the SDP in tau: the minimum is expected."""
    ir = cardinality_least_squares.build().compile()
    values = []
    for z in itertools.product((0.0, 1.0), repeat=4):
        fixed = list(ir.variables)
        fixed[:4] = [
            dataclasses.replace(v, lb=x, ub=x)
            for v, x in zip(fixed[:4], z, strict=True)
        ]
        value = relaxation(dataclasses.replace(ir, variables=tuple(fixed)))
        assert (value == "infeasible") == (sum(z) > 2)
        if value != "infeasible":
            values.append(value)
    assert min(values) == pytest.approx(
        cardinality_least_squares.EXPECTED_OPTIMUM, abs=1e-6
    )


def test_graph_examples_accept_networkx() -> None:
    nx = pytest.importorskip("networkx")
    for module in (stable_set, max_cut):
        from_nx = module.build(nx.cycle_graph(5)).compile()
        # networkx lists edge (0, 4) before (1, 2): same rows, other order
        assert from_nx.equivalent(module.build(C5).compile(), ignore_row_order=True)
    weighted = nx.Graph()
    weighted.add_weighted_edges_from(min_k_partitioning.CLIQUE_K6)
    from_nx = min_k_partitioning.build(weighted).compile()
    assert from_nx.equivalent(min_k_partitioning.build().compile(), compare_names=True)
