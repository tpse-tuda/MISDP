"""Canonicalizer ``Model.compile()`` (WP1 task 6, step 17).

Most tests build linear constraints with the internal constructor
``LinearConstraint(lhs - rhs, sense)`` so that the canonicalizer is tested
independently of the comparison operators (step 20).
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import misdp as ms
from misdp.core.constraints import ConstraintSense, LinearConstraint
from misdp.errors import (
    EmptyModelError,
    InfeasibleConstantConstraintError,
    MisdpWarning,
    NoObjectiveWarning,
    NumericsWarning,
    TrivialConstraintWarning,
)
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

GOLDEN = Path(__file__).parent.parent / "fixtures" / "cbf"
CONSTANT_PSD = (
    "PSD constraint '{name}': the constraint has no variables. It is written "
    "unchanged and not checked, but SCIP-SDP 4.4.0 refuses to read PSD blocks "
    "without variables. Remove the constraint, or check its constant matrix "
    "yourself (e.g. numpy.linalg.eigvalsh)."
)


def exact(message: str) -> str:
    """Regex that matches exactly ``message``."""
    return f"^{re.escape(message)}$"


def lin(expr: ms.LinExpr | ms.Var, sense: ConstraintSense) -> LinearConstraint:
    """``expr <sense> 0`` (stand-in for the step 20 comparisons)."""
    return LinearConstraint(expr + 0, sense)


def compile_quietly(m: ms.Model) -> ProblemIR:
    """Compile and fail on any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return m.compile()


# -- acceptance: master 5.4.1 --


def test_beispiel_a_snippet() -> None:
    m = ms.Model("beispiel_a")
    y1 = m.add_var("y1", vtype="integer")
    y2 = m.add_var("y2", vtype="integer")
    m.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0)
    m.optimize(y1 + y2)
    ir = compile_quietly(m)
    assert ir.equivalent(BEISPIEL_A, compare_names=True), ir.diff(
        BEISPIEL_A, compare_names=True
    )
    assert ir == BEISPIEL_A
    golden = (GOLDEN / "beispiel_a.cbf").read_text(encoding="utf-8")
    assert m.to_cbf(annotate=False) == golden


def _stable_set_with_internal_constraints() -> ms.Model:
    E = [(0, 1), (1, 2)]
    m = ms.Model("stable_set")
    X = m.add_matrix_var(3, vtype="binary", name="X")
    m.add_constraint(X >> 0, name="psd")
    m.add_constraint(
        (lin(X[u, v] - 0, "==") for u, v in E),
        name="edge",
        latex=r"X_{uv} = 0 \quad \forall \{u,v\} \in E",
    )
    m.optimize(ms.trace(X), sense="max")
    return m


def test_stable_set_with_internal_constraints() -> None:
    m = _stable_set_with_internal_constraints()
    ir = compile_quietly(m)
    assert ir.equivalent(STABLE_SET_P3, compare_names=True), ir.diff(
        STABLE_SET_P3, compare_names=True
    )
    assert ir == STABLE_SET_P3
    golden = (GOLDEN / "stable_set_p3.cbf").read_text(encoding="utf-8")
    assert m.to_cbf(annotate=False) == golden


def test_slide_example_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # master section 1, verbatim (US-09 AC1); only m.write is wrapped, because
    # annotate=True needs WP2's annotation encoder (PR #41)
    monkeypatch.chdir(tmp_path)
    import misdp as ms

    E = [(0, 1), (1, 2)]
    m = ms.Model("stable_set")
    X = m.add_matrix_var(3, vtype="binary", name="X")
    m.add_constraint(X >> 0, name="psd")
    m.add_constraint((X[u, v] == 0 for u, v in E), name="edge",
          latex=r"X_{uv} = 0 \quad \forall \{u,v\} \in E")  # fmt: skip
    m.optimize(ms.trace(X), sense="max")
    try:
        m.write("stable_set.cbf")
        written = True
    except NotImplementedError as exc:
        assert "WP2" in str(exc)
        written = False

    assert m.compile().equivalent(STABLE_SET_P3, compare_names=True)
    golden = (GOLDEN / "stable_set_p3.cbf").read_text(encoding="utf-8")
    assert m.to_cbf(annotate=False) == golden
    if not written:
        pytest.xfail("m.write(annotate=True) needs WP2 annotations (PR #41)")
    text = (tmp_path / "stable_set.cbf").read_text(encoding="utf-8")
    data = "".join(line for line in text.splitlines(True) if not line.startswith("#"))
    assert data == golden


# -- sign convention (pitfall 8) --


@pytest.mark.parametrize(
    ("lhs", "sense", "rhs", "cone", "coef", "const"),
    [
        ("x", ">=", 5.0, "L+", 1.0, -5.0),  # x >= 5  ->  x - 5 in L+
        (5.0, ">=", "x", "L+", -1.0, 5.0),  # 5 >= x  ->  5 - x in L+
        ("x", "<=", 5.0, "L-", 1.0, -5.0),  # x <= 5  ->  x - 5 in L-
        (5.0, "<=", "x", "L-", -1.0, 5.0),  # 5 <= x  ->  5 - x in L-
        ("2x", "==", -3.0, "L=", 2.0, 3.0),  # 2x == -3  ->  2x + 3 in L=
        (-3.0, "==", "2x", "L=", -2.0, -3.0),
    ],
)
def test_sign_convention(
    lhs: object, sense: ConstraintSense, rhs: object, cone: str, coef: float,
    const: float,
) -> None:  # fmt: skip
    m = ms.Model()
    x = m.add_var("x")
    terms = {"x": x, "2x": 2 * x}
    left = terms.get(lhs, lhs) if isinstance(lhs, str) else lhs
    right = terms.get(rhs, rhs) if isinstance(rhs, str) else rhs
    m.add_constraint(lin(left - right, sense), name="r")  # type: ignore[operator]
    m.optimize(x)
    (row,) = compile_quietly(m).rows
    assert row == LinearRow("r", cone, ((0, coef),), const)  # type: ignore[arg-type]


# -- rows grouped by cone (D5, I10) --


def test_rows_are_stable_sorted_by_cone_and_groups_follow() -> None:
    m = ms.Model("order")
    x = m.add_vars(4, "x")
    m.add_constraint(lin(x[0], "<="), name="a")  # L-
    m.add_constraint(
        [lin(x[1], ">="), lin(x[2], "=="), lin(x[3], "<="), lin(x[0], "==")],
        name="g",
        latex="mixed",
    )
    m.add_constraint(lin(x[1] + x[2], ">="))  # L+, unnamed: c0
    m.optimize(x.sum())
    ir = compile_quietly(m)
    assert [(r.name, r.cone) for r in ir.rows] == [
        ("g[1]", "L="),
        ("g[3]", "L="),
        ("g[0]", "L+"),
        ("c0", "L+"),
        ("a", "L-"),
        ("g[2]", "L-"),
    ]
    assert ir.groups == (
        Group("a", None, (4,), ()),
        Group("g", "mixed", (0, 1, 2, 5), ()),
    )
    assert ir.vector_vars == (VectorVarInfo("x", 0, (0, 1, 2, 3)),)


def test_groups_with_psd_blocks_and_rows() -> None:
    m = ms.Model()
    x = m.add_var("x")
    X = m.add_matrix_var(2, "X")
    m.add_constraint(X >> 0)  # psd0, no group
    m.add_constraint([lin(x, "<="), X >> np.eye(2), lin(x, ">=")], name="g")
    m.optimize(x)
    ir = compile_quietly(m)
    assert [b.name for b in ir.psd] == ["psd0", "g[1]"]
    assert [r.name for r in ir.rows] == ["g[2]", "g[0]"]
    assert ir.groups == (Group("g", None, (0, 1), (1,)),)


# -- variables --


def test_variable_infos() -> None:
    m = ms.Model()
    x = m.add_var("x", lb=-0.0, ub=2.5)
    m.add_var("n", vtype="integer", lb=-3)
    m.add_vars(["a", "b"], "y", vtype="binary")
    m.add_matrix_var(["p", "q"], "Z", lb=0)
    m.optimize(x)
    ir = compile_quietly(m)
    assert ir.variables == (
        VarInfo("x", False, 0.0, 2.5),
        VarInfo("n", True, -3.0, math.inf),
        VarInfo("y[a]", True, 0.0, 1.0),
        VarInfo("y[b]", True, 0.0, 1.0),
        VarInfo("Z[p,p]", False, 0.0, math.inf),
        VarInfo("Z[q,p]", False, 0.0, math.inf),
        VarInfo("Z[q,q]", False, 0.0, math.inf),
    )
    assert math.copysign(1.0, ir.variables[0].lb) == 1.0  # not -0.0
    assert ir.vector_vars == (VectorVarInfo("y", 2, ("a", "b")),)
    assert ir.matrix_vars == (MatrixVarInfo("Z", 2, 4, ("p", "q")),)


# -- PSD blocks --


def _floats(ir: ProblemIR) -> list[float]:
    values = [ir.objective_const] + [c for _, c in ir.objective]
    for row in ir.rows:
        values += [row.const] + [c for _, c in row.coeffs]
    for block in ir.psd:
        values += [v for *_, v in block.h] + [v for *_, v in block.d]
    for var in ir.variables:
        values += [var.lb, var.ub]
    return values


def test_no_negative_zero_reaches_the_ir() -> None:
    # review note: 0 >> X stores constants of -0.0
    m = ms.Model("negzero")
    X = m.add_matrix_var(2, "X", lb=-0.0)
    x = m.add_var("x")
    m.add_constraint(0 >> X, name="neg")
    m.add_constraint(lin(-(x + 0.0), "<="), name="r")  # constant -0.0
    m.optimize(-(x + 0.0))  # objective constant -0.0
    ir = compile_quietly(m)
    assert ir.psd == (
        PsdBlock("neg", 2, h=((0, 0, 0, -1.0), (1, 1, 0, -1.0), (2, 1, 1, -1.0))),
    )
    assert all(math.copysign(1.0, v) == 1.0 for v in _floats(ir) if v == 0.0)
    cbf = m.to_cbf(annotate=False)
    assert not re.search(r"(^|\s)-0(\.0*)?(\s|$)", cbf), cbf  # W5: no "-0" token


def test_psd_coordinates_are_sorted_lower_triangle() -> None:
    m = ms.Model()
    y = m.add_vars(2, "y")
    A = np.array([[0.0, 2.0], [2.0, 3.0]])
    B = np.array([[1.0, 0.0], [0.0, 0.0]])
    m.add_constraint(
        y[1] * A + y[0] * B + np.array([[4.0, -1.0], [-1.0, 0.0]]) >> 0, name="lmi"
    )
    m.optimize(y.sum())
    (block,) = compile_quietly(m).psd
    assert block.h == ((0, 0, 0, 1.0), (1, 1, 0, 2.0), (1, 1, 1, 3.0))
    assert block.d == ((0, 0, 4.0), (1, 0, -1.0))


@pytest.mark.parametrize(
    ("matrix", "d"),
    [
        ([[1.0, 0.0], [0.0, 2.0]], ((0, 0, 1.0), (1, 1, 2.0))),  # PSD
        ([[-1.0]], ((0, 0, -1.0),)),  # not PSD: still passed through
        ([[0.0, 0.0], [0.0, 0.0]], ()),  # zero matrix
    ],
)
def test_constant_psd_constraints_pass_through(matrix: list, d: tuple) -> None:
    # master 6 (research group, 2026-11-11; issue #42): no PSD check, one warning
    m = ms.Model()
    x = m.add_var("x")
    m.add_constraint(ms.matrix(matrix) >> 0, name="const")
    m.optimize(x)
    with pytest.warns(MisdpWarning) as record:
        ir = m.compile()
    assert ir.psd == (PsdBlock("const", len(matrix), h=(), d=d),)
    assert [str(w.message) for w in record] == [CONSTANT_PSD.format(name="const")]
    assert [w.category for w in record] == [MisdpWarning]
    assert record[0].filename == __file__  # points at the user's compile() call


def test_zero_psd_constraint_from_cancellation() -> None:
    m = ms.Model()
    X = m.add_matrix_var(2, "X")
    m.add_constraint(X - X >> 0)
    m.optimize(X[0, 0])
    with pytest.warns(MisdpWarning, match="^PSD constraint 'psd0': "):
        assert m.compile().psd == (PsdBlock("psd0", 2, h=()),)


def test_one_warning_per_constant_psd_block_in_order() -> None:
    m = ms.Model()
    X = m.add_matrix_var(2, "X")
    m.add_constraint(
        [ms.matrix([[1.0]]) >> 0, X >> 0, ms.matrix([[2.0]]) >> 0], name="b"
    )
    m.optimize(X[0, 0])
    with pytest.warns(MisdpWarning) as record:
        m.compile()
    assert [str(w.message) for w in record] == [
        CONSTANT_PSD.format(name="b[0]"),
        CONSTANT_PSD.format(name="b[2]"),
    ]


def test_psd_block_with_variables_does_not_warn() -> None:
    m = ms.Model()
    X = m.add_matrix_var(2, "X")
    m.add_constraint(X >> np.eye(2))
    m.optimize(X[0, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.compile()


# -- constant linear constraints (master 6) --


@pytest.mark.parametrize(
    ("const", "sense"),
    [
        (0.0, "=="),
        (1e-10, "=="),
        (2.0, ">="),
        (-1e-10, ">="),
        (-2.0, "<="),
        (0.0, "<="),
    ],
)
def test_true_constant_constraints_are_dropped(
    const: float, sense: ConstraintSense
) -> None:
    m = ms.Model("t")
    x = m.add_var("x")
    m.add_constraint([lin(x, ">="), lin(x - x + const, sense), lin(x, "<=")], name="g")
    m.optimize(x)
    with pytest.warns(TrivialConstraintWarning) as record:
        ir = m.compile()
    assert len(record) == 1
    assert str(record[0].message) == (
        "Model 't': dropped 1 constraint without variables that always hold: 'g[1]'."
    )
    assert [r.name for r in ir.rows] == ["g[0]", "g[2]"]
    assert ir.groups == (Group("g", None, (0, 1), ()),)


def test_many_trivial_constraints_give_one_warning() -> None:
    m = ms.Model("t")
    x = m.add_var("x")
    m.add_constraint((lin(x - x, "==") for _ in range(5)), name="z")
    m.optimize(x)
    with pytest.warns(TrivialConstraintWarning) as record:
        m.compile()
    assert [str(w.message) for w in record] == [
        "Model 't': dropped 5 constraints without variables that always hold: "
        "'z[0]', 'z[1]', 'z[2]' and 2 more."
    ]


@pytest.mark.parametrize(
    ("const", "sense", "text"),
    [(1.0, "==", "1 == 0"), (-0.5, ">=", "-0.5 >= 0"), (1e-8, "<=", "1e-08 <= 0")],
)
def test_false_constant_constraint_raises(
    const: float, sense: ConstraintSense, text: str
) -> None:
    m = ms.Model("f")
    x = m.add_var("x")
    m.add_constraint(lin(ms.quicksum([]) + const, sense), name="bad")
    m.optimize(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the error comes before any warning
        with pytest.raises(
            InfeasibleConstantConstraintError,
            match=exact(
                f"Constraint 'bad': the constraint has no variables and is false "
                f"({text}). Check the data of this constraint; a constraint without "
                "variables must hold for the model to be feasible."
            ),
        ):
            m.compile()


# -- empty model, objective helper, validate --


def test_empty_model_raises_without_objective_warning() -> None:
    m = ms.Model("empty")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(
            EmptyModelError,
            match=exact(
                "Model 'empty': the model has no variables. Add variables with "
                "add_var, add_vars or add_matrix_var."
            ),
        ):
            m.compile()


def test_objective_helper_called_once(monkeypatch: pytest.MonkeyPatch) -> None:
    m = ms.Model("noobj")
    m.add_var("x")
    calls = []
    original = ms.Model._objective_for_ir

    def counting(self: ms.Model) -> object:
        calls.append(self)
        return original(self)

    monkeypatch.setattr(ms.Model, "_objective_for_ir", counting)
    with pytest.warns(NoObjectiveWarning) as record:
        ir = m.compile()
    assert len(calls) == 1
    assert len(record) == 1
    assert (ir.sense, ir.objective, ir.has_objective) == ("MIN", (), False)


def test_compile_calls_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = ProblemIR.validate

    def counting(self: ProblemIR) -> None:
        calls.append(self)
        original(self)

    monkeypatch.setattr(ProblemIR, "validate", counting)
    ir = _stable_set_with_internal_constraints().compile()
    assert calls == [ir]


def test_compile_is_deterministic() -> None:
    m = _stable_set_with_internal_constraints()
    first, second = m.compile(), m.compile()
    assert first == second
    assert first.to_dict() == second.to_dict()
    assert m.to_cbf(annotate=False) == m.to_cbf(annotate=False)
    assert _stable_set_with_internal_constraints().compile() == first


# -- NumericsWarning --


def test_numerics_warning_lists_extreme_values() -> None:
    m = ms.Model("num")
    x = m.add_var("x")
    X = m.add_matrix_var(2, "X")
    m.add_constraint(lin(1e9 * x - 1e-9, ">="), name="big")
    m.add_constraint(X + 1e-12 * np.ones((2, 2)) >> 0, name="lmi")
    m.optimize(1e-10 * x)
    with pytest.warns(NumericsWarning) as record:
        m.compile()
    assert [str(w.message) for w in record] == [
        "Model 'num': 6 values are outside the range 1e-08 <= |value| <= 1e+08 that "
        "SCIP-SDP handles reliably (tolerance 1e-5): coefficient of 'x' in "
        "constraint 'big' is 1e+09; constant of constraint 'big' is -1e-09; "
        "constant at (0, 0) in PSD constraint 'lmi' is 1e-12; and 3 more. "
        "Rescale variables or constraints."
    ]


def test_numerics_warning_for_psd_coefficient_and_objective() -> None:
    m = ms.Model("num")
    x = m.add_var("x")
    m.add_constraint(x * np.array([[2e8]]) >> 0, name="p")
    m.optimize(-1e-9 * x)
    with pytest.warns(NumericsWarning) as record:
        m.compile()
    assert [str(w.message) for w in record] == [
        "Model 'num': 2 values are outside the range 1e-08 <= |value| <= 1e+08 that "
        "SCIP-SDP handles reliably (tolerance 1e-5): coefficient of 'x' at (0, 0) "
        "in PSD constraint 'p' is 2e+08; objective coefficient of 'x' is -1e-09. "
        "Rescale variables or constraints."
    ]


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (100000000.5, "100000000.5"),
        (-100000000.5, "-100000000.5"),
        (9.9999999e-9, "9.9999999e-09"),
    ],
)
def test_numerics_warning_shows_values_outside_the_range(
    value: float, shown: str
) -> None:  # issue #226
    m = ms.Model("num")
    x = m.add_var("x")
    m.add_constraint(value * x >= 0, name="big")
    m.optimize(x)
    with pytest.warns(NumericsWarning) as record:
        m.compile()
    assert str(record[0].message).endswith(
        f"coefficient of 'x' in constraint 'big' is {shown}. "
        "Rescale variables or constraints."
    )


def test_threshold_values_do_not_warn() -> None:
    m = ms.Model()
    # bounds and the objective constant warn only from 1e20 on (#85)
    x = m.add_var("x", lb=1e-20, ub=9.99e19)
    m.add_constraint(lin(1e8 * x - 1e-8, "<="))
    m.add_constraint(x * np.array([[-1e-8]]) + np.array([[-1e8]]) >> 0)
    m.optimize(1e8 * x - 9.99e19)
    compile_quietly(m)


# -- values SCIP-SDP 4.4.0 refuses to read (#83, #85) --

TINY_PSD = (
    "PSD constraint '{name}': every variable coefficient has magnitude at most "
    "1e-09 (the largest is {largest}). SCIP-SDP 4.4.0 drops such values when it "
    "reads the file, which leaves a PSD block without variables, and then refuses "
    "to read the file. Rescale the constraint, or remove it."
)


def misdp_warnings(record: pytest.WarningsRecorder) -> list[str]:
    """The texts of the plain MisdpWarnings (not NumericsWarning) in ``record``."""
    return [str(w.message) for w in record if w.category is MisdpWarning]


def test_psd_block_with_only_tiny_coefficients_warns() -> None:
    # issue #83: SCIP-SDP drops |v| <= 1e-9 (reading/removesmallval, SCIP's EPSZ)
    m = ms.Model("tiny_psd")
    y = m.add_var("y", lb=1.0)
    X = m.add_matrix_var(2, "X")
    m.optimize(y)
    m.add_constraint(ms.matrix([[1e-10 * y + 1]]) >> 0, name="tiny")
    m.add_constraint(
        ms.matrix([[-1e-9 * y, 0], [0, 1e-12 * X[1, 1]]]) >> 0, name="edge"
    )
    with pytest.warns(MisdpWarning) as record:
        ir = m.compile()
    assert misdp_warnings(record) == [
        TINY_PSD.format(name="tiny", largest="1e-10"),
        TINY_PSD.format(name="edge", largest="1e-09"),
    ]
    assert ir.psd[0].h == ((0, 0, 0, 1e-10),)  # the data stays unchanged
    tiny = [w for w in record if w.category is MisdpWarning]
    assert all(w.filename == __file__ for w in tiny)


def test_tiny_psd_warning_shows_the_largest_value_exactly() -> None:  # issue #226
    m = ms.Model()
    y = m.add_var("y")
    m.optimize(y)
    m.add_constraint(ms.matrix([[9.9999999e-10 * y + 1]]) >> 0, name="tiny")
    with pytest.warns(MisdpWarning) as record:
        m.compile()
    assert misdp_warnings(record) == [
        TINY_PSD.format(name="tiny", largest="9.9999999e-10")
    ]


def test_psd_block_with_one_coefficient_above_1e_9_does_not_warn() -> None:
    m = ms.Model()
    y = m.add_var("y")
    m.optimize(y)
    m.add_constraint(ms.matrix([[1e-10 * y, 0], [0, 1.1e-9 * y]]) >> 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MisdpWarning)
        warnings.simplefilter("ignore", NumericsWarning)  # 1e-10 is below 1e-8
        m.compile()


def writer_warnings(m: ms.Model) -> list[str]:
    """The NumericsWarning texts the CBF writer (WP2) issues for ``m``.

    The 1e20 text belongs to the writer; these tests pin only that compile() issues
    the same text, so a rewording in WP2 does not break WP1's tests.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ir = m.compile()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        write_cbf_string(ir)
    return [str(w.message) for w in record if w.category is NumericsWarning]


def test_bound_of_1e20_warns_at_compile_time() -> None:
    # issue #85: the writer's own text, so that to_cbf() shows it only once
    m = ms.Model("big")
    y = m.add_var("y", ub=1e20)
    m.optimize(y)
    with pytest.warns(NumericsWarning) as record:
        m.compile()
    texts = [str(w.message) for w in record]
    assert texts == writer_warnings(m)
    assert len(texts) == 1 and "'y'" in texts[0] and "1e+20" in texts[0]
    assert record[0].filename == __file__


def test_bounds_and_objective_constant_of_1e20_warn() -> None:
    m = ms.Model("big")
    y = m.add_vars(3, "y", lb=-1e21)
    m.optimize(y.sum() + 1e20)
    with pytest.warns(NumericsWarning) as record:
        m.compile()
    # one warning per model; a refused bound wins over the objective constant
    texts = [str(w.message) for w in record]
    assert texts == writer_warnings(m)
    assert len(texts) == 1 and "'y[0]'" in texts[0] and "-1e+21" in texts[0]
    m.set_bounds(y, lb=0)  # only the objective constant is left
    with pytest.warns(NumericsWarning) as record:
        m.compile()
    texts = [str(w.message) for w in record]
    assert texts == writer_warnings(m)
    assert len(texts) == 1 and "1e+20" in texts[0] and "'y" not in texts[0]


def test_values_below_1e20_get_no_1e20_warning() -> None:
    m = ms.Model("big")
    y = m.add_var("y", lb=-9.99e19, ub=9.99e19)
    m.optimize(y - 9.99e19)
    assert writer_warnings(m) == []
    compile_quietly(m)


@pytest.mark.parametrize("call", ["to_cbf", "write"])
def test_to_cbf_and_write_show_the_1e20_warning_once(call: str, tmp_path: Path) -> None:
    # compile() and the writer issue the same text from the same user line; Python's
    # default filter shows such a warning once (the UI worker drops repeats too)
    m = ms.Model("big")
    y = m.add_var("y", ub=1e20)
    m.optimize(y)
    expected = writer_warnings(m)
    args = [tmp_path / "big.cbf"] if call == "write" else []
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("default")
        getattr(m, call)(*args)
    assert len(expected) == 1
    assert [str(w.message) for w in record] == expected


# -- property: compile() output always validates --

coefficients = st.one_of(
    st.just(0.0), st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)
)


@settings(max_examples=60, deadline=None)
@given(
    rows=st.lists(
        st.tuples(
            st.lists(coefficients, min_size=3, max_size=3),
            coefficients,
            st.sampled_from(["==", "<=", ">="]),
            st.booleans(),
        ),
        max_size=8,
    ),
    psd=st.lists(st.lists(coefficients, min_size=6, max_size=6), max_size=2),
)
def test_compile_output_validates(
    rows: list[tuple[list[float], float, ConstraintSense, bool]],
    psd: list[list[float]],
) -> None:
    m = ms.Model("prop")
    x = m.add_vars(3, "x", vtype="integer", lb=-5, ub=5)
    expected = []
    for k, (coefs, const, sense, grouped) in enumerate(rows):
        expr = ms.quicksum(c * x[i] for i, c in enumerate(coefs)) + const
        if not expr.coefficients():
            continue  # constant rows are tested above
        m.add_constraint(
            [lin(expr, sense)] if grouped else lin(expr, sense), name=f"r{k}"
        )
        expected.append(f"r{k}[0]" if grouped else f"r{k}")
    for values in psd:
        M = ms.matrix(
            [[values[0] * x[0], values[1]], [values[1], values[2] * x[1] + values[3]]]
        )
        m.add_constraint(M + values[4] * x[2] * np.eye(2) >> 0)
    m.optimize(x.sum(), sense="max")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericsWarning)
        # zero coefficients can leave a block without variables (issue #42)
        warnings.filterwarnings("ignore", "PSD constraint .* has no variables")
        # tiny coefficients leave a block SCIP-SDP empties while reading (issue #83)
        warnings.filterwarnings("ignore", "PSD constraint .* at most 1e-09")
        ir = m.compile()  # validates
        again = m.compile()
    order = {"L=": 0, "L+": 1, "L-": 2}
    assert [order[r.cone] for r in ir.rows] == sorted(order[r.cone] for r in ir.rows)
    assert sorted(r.name for r in ir.rows) == sorted(expected)
    for group in ir.groups:
        assert all(ir.rows[i].name.startswith(group.name) for i in group.rows)
    assert again == ir
