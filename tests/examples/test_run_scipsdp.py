"""SCIP-SDP harness ``tools/run_scipsdp.py`` (WP4 task 3).

The parser tests use output recorded from SCIP-SDP 4.4.0 and run everywhere. The tests
marked ``scipsdp`` call the real binary and skip without it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.examples.test_examples import _load_harness

harness = _load_harness()
GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "cbf"

needs_scipsdp = pytest.mark.skipif(
    harness.find_binary() is None,
    reason="SCIP-SDP not found (set MISDP_SCIPSDP or put scipsdp on PATH)",
)

# Summaries copied from SCIP-SDP 4.4.0 runs (SCIP 10.0.3, DSDP 5.8).
OPTIMAL = """\
SCIP Status        : problem is solved [optimal solution found]
Solving Time (sec) : 0.02
Solving Nodes      : 3
Primal Bound       : +4.00000000000000e+00 (2 solutions)
Dual Bound         : +4.00000000000000e+00
Gap                : 0.00 %
"""
INFEASIBLE = """\
presolving detected infeasibility
SCIP Status        : problem is solved [infeasible]
Solving Time (sec) : 0.00
Solving Nodes      : 0
Primal Bound       : +1.00000000000000e+20 (0 solutions)
Dual Bound         : +1.00000000000000e+20
Gap                : 0.00 %
"""
TIME_LIMIT = """\
SCIP Status        : solving was interrupted [time limit reached]
Solving Time (sec) : 0.00
Solving Nodes      : 0
Primal Bound       : +0.00000000000000e+00 (1 solutions)
"""
READ_ERROR = """\
read problem <bad.cbf>
============

[reader_cbf.c:2335] ERROR: First keyword should be VER.
error reading file <bad.cbf>

no problem exists
"""
# x integer, x >= 0.6 and x <= 0.4
INFEASIBLE_CBF = """\
VER
3

OBJSENSE
MIN

VAR
1 1
F 1

INT
1
0

CON
2 2
L+ 1
L- 1

ACOORD
2
0 0 1.0
1 0 1.0

BCOORD
2
0 -0.6
1 -0.4

OBJACOORD
1
0 1.0
"""


def test_parse_optimal() -> None:
    result = harness.parse(OPTIMAL)
    assert (result.status, result.objective, result.seconds) == (
        "optimal solution found",
        4.0,
        0.02,
    )


def test_parse_infeasible_has_no_objective() -> None:
    result = harness.parse(INFEASIBLE)
    assert (result.status, result.objective) == ("infeasible", None)


def test_parse_time_limit_keeps_incumbent() -> None:
    result = harness.parse(TIME_LIMIT)
    assert (result.status, result.objective) == ("time limit reached", 0.0)


def test_parse_read_error_raises() -> None:
    with pytest.raises(harness.ScipSdpError, match="First keyword should be VER"):
        harness.parse(READ_ERROR)


def test_solve_refuses_non_optimal_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        harness, "run", lambda path, time_limit: harness.parse(TIME_LIMIT)
    )
    with pytest.raises(harness.ScipSdpError, match="time limit reached"):
        harness.solve("model.cbf")


def test_solve_refuses_solution_not_feasible_in_original_problem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # SCIP 10 prints this after the summary and keeps the status "optimal"
    output = OPTIMAL + "best solution is not feasible in original problem\n"
    monkeypatch.setattr(
        harness, "run", lambda path, time_limit=60: harness.parse(output)
    )
    with pytest.raises(harness.ScipSdpError, match="not feasible in original"):
        harness.solve("model.cbf")
    assert harness.main(["model.cbf"]) == 1


def test_run_call_is_safe_and_decodes_non_utf8(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # runs without the binary: a Python child stands in for SCIP-SDP
    fake = tmp_path / "fake_scipsdp.py"
    summary = OPTIMAL.replace("\n", "\r\n").encode()
    fake.write_text(
        f"import sys\nsys.stdout.buffer.write(b'\\xff\\xe4\\n' + {summary!r})\n"
    )
    # two backslashes in a row, as in a UNC path, must survive the SCIP dialog
    name = "with space" if sys.platform == "win32" else 'two \\\\ "q"'
    model = tmp_path / name
    model.mkdir()
    shutil.copyfile(GOLDEN / "beispiel_a.cbf", model / "beispiel_a.cbf")
    calls: list[tuple[list[str], dict[str, object]]] = []
    real_run = subprocess.run

    def fake_run(args: list[str], **kwargs: object) -> object:
        cwd = str(kwargs["cwd"])
        calls.append((args, {**kwargs, "cwd_entries": os.listdir(cwd)}))
        return real_run([sys.executable, str(fake)], **kwargs)  # type: ignore[call-overload]

    monkeypatch.setenv("MISDP_SCIPSDP", "scipsdp")
    monkeypatch.setattr(harness.subprocess, "run", fake_run)
    assert harness.solve(model / "beispiel_a.cbf", time_limit=5) == 4.0

    [(args, kwargs)] = calls
    assert args[:2] == ["scipsdp", "-c"]
    assert kwargs["stdin"] is subprocess.DEVNULL and "shell" not in kwargs
    assert kwargs["timeout"] == 5 + harness.TIMEOUT_MARGIN
    assert kwargs["cwd_entries"] == [] and kwargs["cwd"] != os.getcwd()
    word = re.fullmatch(
        r'set limits time 5 read "((?:[^"\\]|\\.)*)" optimize quit', args[2]
    )
    assert word is not None
    # the SCIP dialog turns \" into " and \\ into \ inside a quoted word
    unescaped = re.sub(r'\\(["\\])', r"\1", word.group(1))
    assert unescaped == str((model / "beispiel_a.cbf").resolve())


def test_run_timeout_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(args: list[str], **kwargs: object) -> object:
        raise subprocess.TimeoutExpired(args, float(str(kwargs["timeout"])))

    monkeypatch.setenv("MISDP_SCIPSDP", "scipsdp")
    monkeypatch.setattr(harness.subprocess, "run", hang)
    with pytest.raises(harness.ScipSdpError, match="did not finish within 31"):
        harness.solve(GOLDEN / "beispiel_a.cbf", time_limit=1)


def test_find_binary_prefers_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISDP_SCIPSDP", "/opt/scipsdp")
    assert harness.find_binary() == "/opt/scipsdp"


def test_run_without_binary_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISDP_SCIPSDP", raising=False)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(harness.ScipSdpError, match="SCIP-SDP not found"):
        harness.run("model.cbf")


def test_run_with_wrong_binary_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISDP_SCIPSDP", str(GOLDEN / "no-such-scipsdp"))
    with pytest.raises(harness.ScipSdpError, match="cannot run SCIP-SDP"):
        harness.run(GOLDEN / "beispiel_a.cbf")


@pytest.mark.scipsdp
@needs_scipsdp
@pytest.mark.parametrize(
    ("name", "optimum"),
    [("beispiel_a.cbf", 4.0), ("stable_set_p3.cbf", 3.0)],  # OBJSENSE MIN and MAX
)
def test_golden_files(name: str, optimum: float) -> None:
    assert harness.solve(GOLDEN / name) == pytest.approx(optimum, rel=1e-5, abs=1e-6)


@pytest.mark.scipsdp
@needs_scipsdp
def test_infeasible_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "with space" / "infeasible.cbf"
    path.parent.mkdir()
    path.write_text(INFEASIBLE_CBF, encoding="utf-8", newline="\n")
    with pytest.raises(harness.ScipSdpError, match=r"status .*: infeasible"):
        harness.solve(path)


@pytest.mark.scipsdp
@needs_scipsdp
def test_unreadable_file_raises_instead_of_hanging(tmp_path: Path) -> None:
    path = tmp_path / "bad.cbf"
    path.write_text("garbage\n", encoding="utf-8")
    with pytest.raises(harness.ScipSdpError, match="First keyword should be VER"):
        harness.solve(path, time_limit=10)


@pytest.mark.scipsdp
@needs_scipsdp
@pytest.mark.skipif(sys.platform == "win32", reason="quote in a file name")
def test_path_with_backslashes_and_quote(tmp_path: Path) -> None:
    # the SCIP dialog reads backslash as an escape; unescaped, two would become one
    path = tmp_path / 'back\\\\slash "quote"' / "beispiel_a.cbf"
    path.parent.mkdir()
    shutil.copyfile(GOLDEN / "beispiel_a.cbf", path)
    assert harness.solve(path) == pytest.approx(4.0, rel=1e-5, abs=1e-6)
