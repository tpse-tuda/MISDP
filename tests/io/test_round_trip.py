"""Round trips between ``ProblemIR`` and CBF text (WP2 task 5).

The fixed cases (golden files, spec examples, malformed input) live in
``test_cbf_reader.py`` and ``test_cbf_reader_ir.py``. This module adds the random
part: hypothesis builds small valid IRs with every feature the writer and the
annotations know (vector and matrix variables, groups with long LaTeX, bounds,
integers, PSD blocks without variables, non-ASCII names) and checks that

- ``read_cbf(write_cbf_string(ir)) == ir`` (names included),
- write -> read -> write gives the same bytes, with and without annotations,
- mutated CBF text raises only :class:`~misdp.errors.CbfError` or reads to a
  valid IR (the promise of WP2 task 5 for SCIP-SDP's ``readerrors`` files).
"""

from __future__ import annotations

import math
import warnings

import pytest
from hypothesis import HealthCheck, Phase, assume, find, given, settings
from hypothesis import strategies as st

from misdp.errors import CbfError, IRValidationError, MisdpWarning, NumericsWarning
from misdp.io.cbf_reader import read_cbf
from misdp.io.cbf_writer import write_cbf_string
from misdp.ir import (
    Cone,
    Group,
    LinearRow,
    MatrixVarInfo,
    ProblemIR,
    PsdBlock,
    VarInfo,
    VectorVarInfo,
)
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3

# Any finite float must round-trip, also those SCIP-SDP reads as infinite (the
# writer warns about them; tested in test_cbf_writer.py).
pytestmark = pytest.mark.filterwarnings("ignore::misdp.errors.NumericsWarning")

# Small sizes keep each example fast (a few ms); 100 examples take about 2 s.
SETTINGS = settings(
    max_examples=100,
    deadline=2000,  # ms; generous for slow CI runners, catches pathological cases
    suppress_health_check=[HealthCheck.too_slow],
)

# Any Unicode except lone surrogates, which are not valid UTF-8 text.
_CHARS = st.characters(exclude_categories=["Cs"])
# Characters JSON, str.isspace() or line splitting treat specially. st.text draws
# them only rarely (U+2028/U+2029 about once in 10^4 strings), so they are spliced in.
_SPECIAL = st.sampled_from('"\\#\t\n\r\x0b\x0c\x1c\x85\xa0\u2028\u2029\u3000\ufeff\x00')
_SHORT_TEXT = st.one_of(
    st.text(_CHARS, max_size=6),
    st.builds(
        lambda a, c, b: a + c + b,
        st.text(_CHARS, max_size=2),
        _SPECIAL,
        st.text(_CHARS, max_size=2),
    ),
)
# Long strings by repetition: cheap to generate, and they cross the 400-byte split.
_LONG_TEXT = st.builds(
    lambda part, times: part * times,
    st.text(_CHARS, min_size=1, max_size=12),
    st.integers(30, 300),
)
_NAMES = st.one_of(_SHORT_TEXT, _SHORT_TEXT, _SHORT_TEXT, _LONG_TEXT)
_LABELS = st.one_of(st.integers(-3, 20), st.text("abcxyz_", min_size=1, max_size=3))
# Vector and matrix names as the model allows them (master 5.2): the reader skips
# a container with any other name (issue #148), so such an IR does not come back.
# Long ones (more than the 400 bytes of a part) cross the "# misdp+" split.
_CONTAINER_NAMES = st.one_of(
    st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,5}", fullmatch=True),
    st.builds(
        lambda part, times: "_" + part * times,
        st.from_regex(r"[A-Za-z0-9_]{1,3}", fullmatch=True),
        st.integers(400, 1000),
    ),
)
# Finite floats over the whole range, plus small integers that make bounds tight.
_REALS = st.one_of(
    st.floats(allow_nan=False, allow_infinity=False),
    st.integers(-5, 5).map(float),
)
_NONZERO = st.one_of(
    st.floats(allow_nan=False, allow_infinity=False).filter(bool),
    st.sampled_from([-5.0, -2.0, -1.0, 0.5, 1.0, 3.0]),
)


@st.composite
def _bounds(draw: st.DrawFn, integer: bool) -> tuple[float, float]:
    """A valid ``(lb, ub)`` pair (I4); finite bounds are integral for integers."""
    value = st.integers(-5, 5).map(float) if integer else _REALS
    lb = draw(st.one_of(st.just(-math.inf), value))
    ub = draw(st.one_of(st.just(math.inf), value))
    if lb > ub:
        lb, ub = ub, lb
    return lb, ub


@st.composite
def _sparse(draw: st.DrawFn, size: int) -> tuple[tuple[int, float], ...]:
    """A sorted, unique, nonzero sparse vector over ``range(size)`` (I2)."""
    if size == 0:
        return ()
    indices = draw(st.sets(st.integers(0, size - 1), max_size=3))
    return tuple((j, draw(_NONZERO)) for j in sorted(indices))


@st.composite
def _psd_block(draw: st.DrawFn, name: str, nvars: int) -> PsdBlock:
    """A block with lower-triangle entries (I3); ``h`` may be empty (master 6)."""
    size = draw(st.integers(1, 3))
    cells = [(row, col) for row in range(size) for col in range(row + 1)]
    h_keys = (
        draw(st.sets(st.tuples(st.integers(0, nvars - 1), st.sampled_from(cells))))
        if nvars and draw(st.booleans())
        else set()
    )
    d_keys = draw(st.sets(st.sampled_from(cells)))
    h = tuple((j, r, c, draw(_NONZERO)) for j, (r, c) in sorted(h_keys))
    d = tuple((r, c, draw(_NONZERO)) for r, c in sorted(d_keys))
    return PsdBlock(name, size, h, d)


@st.composite
def problem_irs(draw: st.DrawFn) -> ProblemIR:
    """A small valid ``ProblemIR`` using every field of the IR."""
    # Variables: plain scalars, vector and matrix variables, in random order.
    segments: list[tuple[str, int]] = []  # ("scalar" | "vector" | "matrix", size)
    segments += [("scalar", 1)] * draw(st.integers(0, 4))
    segments += [
        ("vector", draw(st.integers(1, 3))) for _ in range(draw(st.integers(0, 2)))
    ]
    segments += [
        ("matrix", draw(st.integers(1, 3))) for _ in range(draw(st.integers(0, 2)))
    ]
    segments = draw(st.permutations(segments))
    assume(segments)  # EmptyModelError: the writer needs a variable (W10)

    names = iter(draw(st.lists(_NAMES, min_size=len(segments), unique=True)))
    containers = iter(
        draw(st.lists(_CONTAINER_NAMES, min_size=len(segments), unique=True))
    )
    var_names: list[str] = []
    vectors: list[VectorVarInfo] = []
    matrices: list[MatrixVarInfo] = []
    for kind, size in segments:
        if kind == "scalar":
            var_names.append(next(names))
            continue
        name = next(containers)
        labels = tuple(
            draw(st.lists(_LABELS, min_size=size, max_size=size, unique=True))
        )
        if kind == "vector":
            vectors.append(VectorVarInfo(name, len(var_names), labels))
            var_names += [f"{name}[{label}]" for label in labels]
        else:
            matrices.append(MatrixVarInfo(name, size, len(var_names), labels))
            var_names += [
                f"{name}[{labels[i]},{labels[j]}]"
                for i in range(size)
                for j in range(i + 1)
            ]
    nvars = len(var_names)
    variables = []
    for name in var_names:
        integer = draw(st.booleans())
        lb, ub = draw(_bounds(integer))
        variables.append(VarInfo(name, integer, lb, ub))

    has_objective = draw(st.booleans())
    objective = draw(_sparse(nvars)) if has_objective else ()
    objective_const = draw(_REALS) if has_objective else 0.0

    row_names = draw(st.lists(_NAMES, max_size=5, unique=True))
    cones: list[Cone] = sorted(
        (draw(st.sampled_from(["L=", "L+", "L-"])) for _ in row_names),
        key=["L=", "L+", "L-"].index,  # I10
    )
    rows = tuple(
        LinearRow(name, cone, draw(_sparse(nvars)), draw(_REALS))
        for name, cone in zip(row_names, cones, strict=True)
    )
    block_names = draw(st.lists(_NAMES, max_size=3, unique=True))
    psd = tuple(draw(_psd_block(name, nvars)) for name in block_names)

    # Groups take disjoint parts of the rows and blocks (I7).
    group_names = draw(st.lists(_NAMES, max_size=2, unique=True))
    row_owner = [draw(st.integers(-1, len(group_names) - 1)) for _ in rows]
    psd_owner = [draw(st.integers(-1, len(group_names) - 1)) for _ in psd]
    groups = tuple(
        Group(
            name,
            draw(st.one_of(st.none(), _SHORT_TEXT, _LONG_TEXT)),
            tuple(i for i, owner in enumerate(row_owner) if owner == g),
            tuple(k for k, owner in enumerate(psd_owner) if owner == g),
        )
        for g, name in enumerate(group_names)
    )
    ir = ProblemIR(
        name=draw(_NAMES),
        sense=draw(st.sampled_from(["MIN", "MAX"])),
        variables=tuple(variables),
        objective=objective,
        objective_const=objective_const,
        has_objective=has_objective,
        rows=rows,
        psd=psd,
        vector_vars=tuple(vectors),
        matrix_vars=tuple(matrices),
        groups=groups,
    )
    try:
        ir.validate()
    except IRValidationError:
        # rare name clashes, e.g. a scalar named like a vector entry (I5)
        assume(False)
    return ir


FIXTURES = pytest.mark.parametrize(
    "ir", [BEISPIEL_A, STABLE_SET_P3], ids=["beispiel_a", "stable_set_p3"]
)


def _read(text: str) -> ProblemIR:
    """``read_cbf`` with every warning turned into an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return read_cbf(text, trust_latex=True)


def _check_round_trip(ir: ProblemIR) -> None:
    with warnings.catch_warnings():
        # the warning about names no model allows (#156) never fires for these IRs
        warnings.simplefilter("error", MisdpWarning)
        warnings.simplefilter("ignore", NumericsWarning)
        text = write_cbf_string(ir)
    back = _read(text)
    assert back == ir, "\n".join(back.diff(ir, compare_names=True))
    assert back.equivalent(ir, compare_names=True)
    assert write_cbf_string(back) == text


def _check_unannotated(ir: ProblemIR) -> None:
    # Without annotations names and bounds are lost (bound rows stay rows), but
    # writing what was read gives the same file again.
    text = write_cbf_string(ir, annotate=False)
    assert write_cbf_string(_read(text), annotate=False) == text


@FIXTURES
def test_fixture_round_trip(ir: ProblemIR) -> None:
    _check_round_trip(ir)
    _check_unannotated(ir)


@SETTINGS
@given(problem_irs())
def test_random_round_trip(ir: ProblemIR) -> None:
    _check_round_trip(ir)
    _check_unannotated(ir)


_HARD_CASES = {
    "non-ASCII name": lambda ir: any(
        not name.isascii()
        for name in [
            ir.name,
            *(v.name for v in ir.variables),
            *(r.name for r in ir.rows),
        ]
    ),
    "PSD block without variables": lambda ir: any(not block.h for block in ir.psd),
    "LaTeX longer than 400 bytes": lambda ir: any(
        len((group.latex or "").encode()) > 400 for group in ir.groups
    ),
    "vector and matrix variables": lambda ir: bool(ir.vector_vars and ir.matrix_vars),
    "line separator in a name": lambda ir: any(
        "\u2028" in name for name in [ir.name, *(v.name for v in ir.variables)]
    ),
}


@pytest.mark.parametrize("case", sorted(_HARD_CASES))
@pytest.mark.filterwarnings("ignore:Generating overly large repr")
def test_generator_reaches(case: str) -> None:
    """The strategy produces the cases step 21 asks for, within 300 examples."""
    # derandomize: the same example sequence locally as in CI (hypothesis' ci profile)
    quick = settings(
        max_examples=300, database=None, derandomize=True, phases=[Phase.generate]
    )
    find(problem_irs(), _HARD_CASES[case], settings=quick)


# -- mutated input: only CbfError, or a valid IR -------------------------------------


@st.composite
def _mutated(draw: st.DrawFn) -> str:
    """CBF text of a random IR with a few lines deleted, repeated or replaced."""
    ir = draw(problem_irs())
    lines = write_cbf_string(ir, annotate=draw(st.booleans())).split("\n")
    junk = st.sampled_from(
        [
            "",
            "#",
            "0",
            "-1",
            "1 1",
            "F 1",
            "L+ 2",
            "Q 3",
            "1e400",
            "VER",
            "2",
            "PSDVAR",
            "CON",
            "0 0 0 1.0",
            "nan",
            "x",
            "# misdp-row 0 {}",
        ]
    )
    for _ in range(draw(st.integers(1, 3))):
        i = draw(st.integers(0, len(lines) - 1))
        action = draw(st.sampled_from(["delete", "repeat", "replace", "insert"]))
        if action == "delete":
            del lines[i]
        elif action == "repeat":
            lines.insert(i, lines[i])
        elif action == "replace":
            lines[i] = draw(junk)
        else:
            lines.insert(i, draw(junk))
        if not lines:
            break
    return "\n".join(lines)


@SETTINGS
@given(_mutated())
def test_mutated_input_raises_only_cbf_errors(text: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MisdpWarning)  # expected annotation fallbacks
        try:
            ir = read_cbf(text)
        except CbfError:
            return
    ir.validate()


# -- SCIP-SDP readerrors: the '*infinit*' files are valid CBF ------------------------


@pytest.mark.parametrize("value", ["1e20", "-1e20", "1e30", "1.0E+20", "-9.99e307"])
def test_values_infinite_to_scip_sdp_read_as_data(value: str) -> None:
    # SCIP-SDP's readerrors '*infinit*' files (WP2 task 5, plan PR #39): valid CBF
    text = "\n".join(
        [
            "VER",
            "3",
            "",
            "OBJSENSE",
            "MIN",
            "",
            "VAR",
            "1 1",
            "F 1",
            "",
            "PSDCON",
            "1",
            "1",
            "",
            "CON",
            "1 1",
            "L+ 1",
            "",
            "OBJACOORD",
            "1",
            f"0 {value}",
            "",
            "OBJBCOORD",
            value,
            "",
            "ACOORD",
            "1",
            f"0 0 {value}",
            "",
            "BCOORD",
            "1",
            f"0 {value}",
            "",
            "HCOORD",
            "1",
            f"0 0 0 0 {value}",
            "",
            "DCOORD",
            "1",
            f"0 0 0 {value}",
            "",
        ]
    )
    v = float(value)
    ir = read_cbf(text)
    assert ir.objective == ((0, v),) and ir.objective_const == v
    assert ir.rows == (LinearRow("r0", "L+", ((0, v),), v),)
    assert ir.psd == (PsdBlock("psd0", 1, ((0, 0, 0, v),), ((0, 0, v),)),)
