"""CBLIB and SCIP-SDP instance comparison (WP4 task 6, US-13).

Criterion (master section 6): both files read with ``read_cbf`` are
``equivalent(..., ignore_row_order=True)``; under ``scipsdp`` the optima agree too.

CBF lets the same problem be written in several ways, so both IRs are first brought
into one written form by ``_normal`` (test-local, decision of step 37): a bound
may be a ``VAR`` cone (CBLIB) or a one-variable row (misdp), ``x <= 1`` may be the
row ``x - 1 <= 0`` (misdp) or ``-x + 1 >= 0`` (CBLIB), and files without
annotations carry no variable names to match by.

What each case checks:

- ``kpart_clique_20_k3_6_7``: all data comes from the instance name and the
  paper's clique class (weight ``|i - j|``), not from the file. Checks data and model.
- ``kpart_diw.15.4.29`` (= SCIP-SDP ``example_MkP``) and ``clsq_random_32_2_a``
  (= SCIP-SDP ``example_CLS``): the data (weights, A, b) is read from the file
  itself, so these only check that our formulation has the same structure.
- ``rt_2x3_3bars`` (= SCIP-SDP ``example_TT``): the geometry was reconstructed
  from the file once (step 37) and is written out below. The instance scales the
  stiffness with ``1/l^4``, our example with the papers' ``1/l^3`` (an open question
  for the research group), hence the strict xfail.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import http.client
import math
import socket
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from email.message import Message
from pathlib import Path

import numpy as np
import pytest

import misdp as ms
from misdp import read_cbf
from misdp.examples import (
    cardinality_least_squares,
    min_k_partitioning,
    truss_topology,
)
from misdp.ir import LinearRow, ProblemIR

# the step 27 harness loader; the binary skip below repeats test_examples.py
from tests.examples.test_examples import _load_harness

DATA = Path(__file__).parent / "data"
CLS_URL = "https://cblib.zib.de/download/all/clsq_random_32_2_a.cbf.gz"
CLS_SHA256 = "bb73fd444c5c7230b281151fec267c48ff9de15a975236c029a582f885b36f66"
# kpart_clique_20_k3_6_7 has 190 binaries; give SCIP-SDP more than the default
SCIPSDP_TIME_LIMIT = 600.0

# rt_2x3_3bars: 3 x 2 unit grid, left column fixed, the 12 bars that do not pass
# through a node, in file order; kappa, areas, C_max and Q as in the file
TRUSS_NODES = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1))
TRUSS_FIXED = (0, 1)
TRUSS_BARS = (
    (2, 3), (2, 4), (2, 5), (2, 0), (2, 1), (3, 4),
    (3, 5), (3, 0), (3, 1), (4, 5), (4, 1), (5, 0),
)  # fmt: skip
TRUSS_LOAD = np.zeros((8, 2))
TRUSS_LOAD[7, 0] = -0.3  # nominal load, y of node (2, 1)
TRUSS_LOAD[6, 1] = 0.04  # ellipsoid radius "elipsr" of example_TT, x of node (2, 1)


def _read_gz(path: Path) -> ProblemIR:
    with gzip.open(path, "rt", encoding="ascii") as file:
        return read_cbf(file.read())


def _ours(model: ms.Model) -> ProblemIR:
    # without annotations bounds stay rows, as in a file from another tool
    return read_cbf(model.to_cbf(annotate=False))


def _normal(ir: ProblemIR, order: Sequence[int] | None = None) -> ProblemIR:
    """Return ``ir`` with one-variable inequalities as bounds and ``L-`` rows as ``L+``.

    ``order[i]`` is the old index of the variable that gets index ``i``.
    shortcut: ``L=`` rows are kept as they are (no CBLIB MISDP has one); normalise
    their sign too if a case needs it.
    """
    lb = [v.lb for v in ir.variables]
    ub = [v.ub for v in ir.variables]
    equal: list[LinearRow] = []
    greater: list[LinearRow] = []
    for row in ir.rows:
        coeffs, const = row.coeffs, row.const
        if row.cone == "L-":
            coeffs, const = tuple((j, -c) for j, c in coeffs), -const
        if row.cone != "L=" and len(coeffs) == 1:
            ((j, c),) = coeffs  # c x_j + const >= 0
            value = (0.0 - const) / c  # "0.0 -" avoids -0.0, as in the reader
            if c > 0:
                lb[j] = max(lb[j], value)
            else:
                ub[j] = min(ub[j], value)
        elif row.cone == "L=":
            equal.append(row)
        else:
            greater.append(
                dataclasses.replace(row, cone="L+", coeffs=coeffs, const=const)
            )
    variables = [
        dataclasses.replace(v, lb=lo, ub=up)
        for v, lo, up in zip(ir.variables, lb, ub, strict=True)
    ]
    out = dataclasses.replace(ir, variables=tuple(variables), rows=(*equal, *greater))
    if order is not None:
        new = {old: i for i, old in enumerate(order)}

        def remap(row: LinearRow) -> LinearRow:
            coeffs = tuple(sorted((new[j], c) for j, c in row.coeffs))
            return dataclasses.replace(row, coeffs=coeffs)

        out = dataclasses.replace(
            out,
            variables=tuple(out.variables[old] for old in order),
            objective=tuple(sorted((new[j], c) for j, c in out.objective)),
            rows=tuple(remap(row) for row in out.rows),
            psd=tuple(
                dataclasses.replace(
                    b, h=tuple(sorted((new[j], r, c, v) for j, r, c, v in b.h))
                )
                for b in out.psd
            ),
        )
    out.validate()
    return out


def _assert_same(instance: ProblemIR, ours: ProblemIR, tol: float = 1e-9) -> None:
    a, b = _normal(instance), _normal(ours)  # _normal is idempotent
    if not a.equivalent(b, tol=tol, ignore_row_order=True):
        # the multiset comparison only says "no match"; the ordered diff says where
        lines = a.diff(b, tol=tol, ignore_row_order=True)
        lines += ["ordered:"] + a.diff(b, tol=tol)[:20]
        pytest.fail("\n".join(lines))


def _clique_model(k: int = 3, upper: float = 7.0) -> ms.Model:
    edges = [(i, j, float(j - i)) for i in range(20) for j in range(i + 1, 20)]
    return min_k_partitioning.build(edges, k, lower=6.0, upper=upper)


def test_kpart_clique() -> None:
    instance = _read_gz(DATA / "kpart_clique_20_k3_6_7.cbf.gz")
    _assert_same(instance, _ours(_clique_model()))


@pytest.mark.parametrize(
    "model", [_clique_model(k=4), _clique_model(upper=8.0)], ids=["k=4", "upper=8"]
)
def test_normal_form_keeps_differences(model: ms.Model) -> None:
    instance = _normal(_read_gz(DATA / "kpart_clique_20_k3_6_7.cbf.gz"))
    assert not instance.equivalent(_normal(_ours(model)), ignore_row_order=True)


def _diw_model(instance: ProblemIR) -> ms.Model:
    """Rebuild kpart_diw.15.4.29 with data read from the file (structure check)."""
    block = instance.psd[0]
    n = block.size
    pair = [(i, j) for i in range(n) for j in range(i + 1, n)]  # file order
    k = round(1 - 1 / next(v for r, c, v in block.d if r != c))  # -1/(k-1)
    weights = [0.0] * n
    lower: set[tuple[int, float]] = set()
    upper: set[tuple[int, float]] = set()
    for row in instance.rows:
        if len(row.coeffs) == 1:
            continue
        # sum_j w_j Y_ij + w_i - l >= 0, or -sum_j w_j Y_ij + u - w_i >= 0
        pairs = [set(pair[j]) for j, _ in row.coeffs]
        (i,) = set.intersection(*pairs)  # the node whose part the row bounds
        sign = 1.0 if row.coeffs[0][1] > 0 else -1.0
        for (_, c), p in zip(row.coeffs, pairs, strict=True):
            (other,) = p - {i}
            weights[other] = sign * c
        (lower if sign > 0 else upper).add((i, row.const))
    # one capacity pair [l, u] for all nodes, as in our builder
    (low,) = {weights[i] - c for i, c in lower}
    (up,) = {weights[i] + c for i, c in upper}
    edges = [(*pair[j], c) for j, c in instance.objective]
    return min_k_partitioning.build(
        edges, k, n=n, node_weights=weights, lower=low, upper=up
    )


def test_kpart_diw() -> None:
    instance = _read_gz(DATA / "kpart_diw.15.4.29.cbf.gz")
    # the file prints 4/3 as 1.33333333 (8 digits)
    _assert_same(instance, _ours(_diw_model(instance)), tol=1e-8)


def _truss_model() -> ms.Model:
    return truss_topology.build(
        TRUSS_NODES, TRUSS_FIXED, TRUSS_LOAD, bars=TRUSS_BARS,
        areas=(0.5, 1.0, 1.5), cmax=0.1, kappa=210.0,
    )  # fmt: skip


def _truss_ours(*, scale_by_length: bool) -> ProblemIR:
    ours = _ours(_truss_model())
    if scale_by_length:
        # variable 1 + 3 e + t is bar e with area t (tau is variable 0)
        length = [math.dist(TRUSS_NODES[i], TRUSS_NODES[j]) for i, j in TRUSS_BARS]
        block = ours.psd[0]
        h = tuple(
            (j, r, c, v / length[(j - 1) // 3] if j else v) for j, r, c, v in block.h
        )
        ours = dataclasses.replace(ours, psd=(dataclasses.replace(block, h=h),))
    # the file has tau last
    return _normal(ours, order=[*range(1, len(ours.variables)), 0])


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,  # the comparison fails; any other error is a bug
    reason="rt_2x3_3bars (= SCIP-SDP example_TT) scales the bar stiffness with 1/l^4, "
    "the papers and our example with 1/l^3 (an open question for the research group)",
)
def test_truss() -> None:
    _assert_same(
        _read_gz(DATA / "rt_2x3_3bars.cbf.gz"), _truss_ours(scale_by_length=False)
    )


def test_truss_instance_uses_one_over_l4() -> None:
    """Our model with every bar's stiffness divided by its length is the instance."""
    _assert_same(
        _read_gz(DATA / "rt_2x3_3bars.cbf.gz"), _truss_ours(scale_by_length=True)
    )


def _download(url: str, path: Path) -> None:
    """Save ``url`` to ``path``; skip the test only when the network is unreachable."""
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    except urllib.error.HTTPError:
        raise  # a moved or renamed file must fail, not skip
    except urllib.error.URLError as error:  # also an OSError, like ssl.SSLError
        if isinstance(error.reason, ssl.SSLError):
            # a missing CA store is not "offline"; the traceback hides this line
            error.add_note(
                "Missing CA store? See SSL_CERT_FILE in tests/cblib/data/README.md"
            )
            raise
        pytest.skip(f"cannot download {url}: {error}")
    except (TimeoutError, ConnectionError, http.client.IncompleteRead) as error:
        pytest.skip(f"cannot download {url}: {error}")


@pytest.fixture(scope="module")
def cls_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("cblib") / "clsq_random_32_2_a.cbf.gz"
    _download(CLS_URL, path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CLS_SHA256
    return path


def _failing_urlopen(error: BaseException) -> Callable[..., object]:
    def urlopen(*args: object, **kwargs: object) -> object:
        raise error

    return urlopen


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided")),
        urllib.error.URLError(TimeoutError("timed out")),
        TimeoutError("The read operation timed out"),
        ConnectionResetError(54, "Connection reset by peer"),
        http.client.IncompleteRead(b""),
    ],
    ids=["dns", "connect-timeout", "read-timeout", "reset", "incomplete"],
)
def test_download_skips_when_offline(
    error: BaseException, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", _failing_urlopen(error))
    with pytest.raises(pytest.skip.Exception):
        _download(CLS_URL, tmp_path / "file")


@pytest.mark.parametrize(
    "error",
    [
        # what uv's standalone Python raises without a CA store (comment on #98)
        urllib.error.URLError(
            ssl.SSLCertVerificationError(1, "certificate verify failed")
        ),
        ssl.SSLError(1, "wrong version number"),
        urllib.error.HTTPError(CLS_URL, 404, "Not Found", Message(), None),
    ],
    ids=["certificate", "tls", "http-404"],
)
def test_download_fails_on_certificate_and_http_errors(
    error: BaseException, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A broken CA store or a moved file must not look like being offline."""
    monkeypatch.setattr(urllib.request, "urlopen", _failing_urlopen(error))
    with pytest.raises(type(error)) as raised:
        try:
            _download(CLS_URL, tmp_path / "file")
        except pytest.skip.Exception:  # a skip here would hide exactly this bug
            pytest.fail(f"{error!r} skipped the test instead of failing it")
    if type(error) is urllib.error.URLError:  # the certificate case names the fix
        assert "SSL_CERT_FILE" in str(raised.value.__notes__)


def _cls_model(instance: ProblemIR) -> ms.Model:
    """Rebuild clsq_random_32_2_a with data read from the file (structure check)."""
    block = instance.psd[0]
    m, d = block.size - 1, len(instance.variables) - 1
    H = np.zeros((d, m, m))
    for j, r, c, v in block.h:
        if j < d:
            H[j, r, c] = H[j, c, r] = v
    # H_j = a_j a_j^T / rho is rank one; take rho = 1 and a_j from its largest column
    top = H.diagonal(axis1=1, axis2=2).argmax(axis=1)
    A = np.stack([H[j, :, p] / np.sqrt(H[j, p, p]) for j, p in enumerate(top)], axis=1)
    b = np.zeros(m)
    for r, c, v in block.d:
        if r == m:
            b[c] = v
    (k,) = [row.const for row in instance.rows if len(row.coeffs) > 1]  # sum z <= k
    return cardinality_least_squares.build(A, b, k=int(k))


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::misdp.errors.NumericsWarning")
def test_cls(cls_path: Path) -> None:
    instance = _read_gz(cls_path)
    # the file prints 6 significant digits, so a_j a_j^T is exact to about 3e-6
    _assert_same(instance, _ours(_cls_model(instance)), tol=1e-5)


SCIPSDP_CASES: dict[str, tuple[Callable[[], ms.Model], float | None]] = {
    # file: (our model, optimum of the SCIP-SDP twin in short.solu, or None)
    "kpart_clique_20_k3_6_7.cbf.gz": (_clique_model, None),
    "kpart_diw.15.4.29.cbf.gz": (
        lambda: _diw_model(_read_gz(DATA / "kpart_diw.15.4.29.cbf.gz")),
        -95.0,
    ),
    # not an xfail: 1/l^3 and 1/l^4 have the same optimum here (brute force over all
    # 4^12 area choices in step 37: 2.118034 for both)
    "rt_2x3_3bars.cbf.gz": (_truss_model, 2.11803),
}


def _check_equal_optimum(
    gz: Path, ours: ms.Model, known: float | None, tmp_path: Path
) -> None:
    harness = _load_harness()
    if harness.find_binary() is None:
        pytest.skip("SCIP-SDP not found (set MISDP_SCIPSDP or put scipsdp on PATH)")
    instance = tmp_path / gz.name.removesuffix(".gz")
    with gzip.open(gz, "rb") as file:
        instance.write_bytes(file.read())  # SCIP may be built without zlib
    path = ours.write(tmp_path / "ours.cbf")
    theirs = harness.solve(instance, time_limit=SCIPSDP_TIME_LIMIT)
    # SCIP-SDP's default sdpsolvergaptol and sdpsolverfeastol are 1e-5
    assert harness.solve(path, time_limit=SCIPSDP_TIME_LIMIT) == pytest.approx(
        theirs, rel=1e-5, abs=1e-6
    )
    if known is not None:
        assert theirs == pytest.approx(known, rel=1e-5, abs=1e-6)


@pytest.mark.scipsdp
@pytest.mark.parametrize("name", list(SCIPSDP_CASES))
def test_equal_optimum_scipsdp(name: str, tmp_path: Path) -> None:
    build, known = SCIPSDP_CASES[name]
    _check_equal_optimum(DATA / name, build(), known, tmp_path)


@pytest.mark.slow
@pytest.mark.scipsdp
@pytest.mark.filterwarnings("ignore::misdp.errors.NumericsWarning")
def test_cls_equal_optimum_scipsdp(cls_path: Path, tmp_path: Path) -> None:
    # example_CLS (7.1485) adds -10 <= tau <= 10, inactive at the optimum
    model = _cls_model(_read_gz(cls_path))
    _check_equal_optimum(cls_path, model, 7.1485, tmp_path)
