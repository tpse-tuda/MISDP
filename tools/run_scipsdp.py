"""Run SCIP-SDP on a CBF file and read back status and objective (WP4 task 3).

The binary comes from the environment variable ``MISDP_SCIPSDP``, else ``scipsdp`` on
``PATH``. Tests marked ``scipsdp`` skip when neither exists.

Working call, checked with SCIP-SDP 4.4.0 (SCIP 10.0.3, DSDP 5.8)::

    scipsdp -c 'set limits time 60 read "/abs/model.cbf" optimize quit'

What the binary does that this module has to handle (all observed on 4.4.0):

- The exit code is 0 even when the file cannot be read, so success is decided only by
  the ``SCIP Status`` line of the summary that ``optimize`` prints.
- After the summary, SCIP re-checks the best solution in the original problem and, if
  that fails, prints "best solution is not feasible in original problem" while the
  status stays optimal (SCIP 10.0.3 source; not seen on a run yet). ``solve`` raises.
- When ``read`` fails, the remaining ``-c`` commands are dropped and SCIP-SDP waits at
  its interactive prompt. stdin is therefore closed, and a timeout guards the call.
- SCIP loads ``scip.set`` from the working directory, so the solver runs in an empty
  temporary directory and always uses default parameters.
- Inside a quoted word the SCIP dialog treats backslash as an escape character, so
  backslashes and double quotes in the path are escaped (unescaped, the double
  backslash of a Windows UNC path would collapse to one).

The returned objective is the ``Primal Bound`` line. SCIP prints it in the original
objective sense of the file (``OBJSENSE MIN`` or ``MAX``), and it is the value of a
solution SCIP found and checked, while the dual bound is only a relaxation value.
With status "optimal solution found" both agree within SCIP's gap tolerance.

The parser and ``find_binary`` live in ``misdp.service.solve``, which the web app's
Solve button uses too (issue #350).

Command line: ``python tools/run_scipsdp.py FILE.cbf [...]`` prints status, objective
and solving time per file.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# "X as X": tools/eval_ai.py imports these from here (explicit re-export for mypy)
from misdp.service.solve import NOT_FEASIBLE as NOT_FEASIBLE
from misdp.service.solve import OPTIMAL as OPTIMAL
from misdp.service.solve import find_binary as find_binary
from misdp.service.solve import parse as parse_summary

TIMEOUT_MARGIN = 30.0  # seconds on top of SCIP's own time limit (start-up, presolve)


class ScipSdpError(RuntimeError):
    """SCIP-SDP did not report an optimal solution (or could not be run)."""


@dataclasses.dataclass(frozen=True)
class Result:
    """Parsed outcome of one SCIP-SDP run."""

    status: str  # text in brackets, e.g. "optimal solution found", "infeasible"
    objective: float | None  # primal bound; None when no solution was found
    seconds: float | None  # SCIP's "Solving Time (sec)"
    output: str  # full stdout and stderr


def parse(output: str) -> Result:
    """Parse the summary that SCIP-SDP prints after ``optimize``.

    Raises ``ScipSdpError`` when the output has no ``SCIP Status`` line, e.g. after
    a read error.
    """
    summary = parse_summary(output)
    if summary.status is None:
        raise ScipSdpError(f"no 'SCIP Status' in SCIP-SDP output:\n{_tail(output)}")
    return Result(summary.status, summary.objective, summary.seconds, output)


def run(path: str | os.PathLike[str], time_limit: float = 60.0) -> Result:
    """Solve the CBF file at ``path`` with SCIP-SDP and return the parsed result."""
    binary = find_binary()
    if binary is None:
        raise ScipSdpError(
            "SCIP-SDP not found (set MISDP_SCIPSDP or put scipsdp on PATH)"
        )
    file = Path(path).resolve()
    if not file.is_file():
        raise ScipSdpError(f"no such file: {file}")
    # inside a quoted word the SCIP dialog reads backslash as an escape character
    quoted = str(file).replace("\\", "\\\\").replace('"', '\\"')
    command = f'set limits time {time_limit:g} read "{quoted}" optimize quit'
    with tempfile.TemporaryDirectory() as cwd:
        try:
            done = subprocess.run(
                [binary, "-c", command],
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",  # a stray byte in the log must not hide the status
                timeout=time_limit + TIMEOUT_MARGIN,
            )
        except subprocess.TimeoutExpired as exc:
            raise ScipSdpError(
                f"SCIP-SDP did not finish within {exc.timeout} s"
            ) from exc
        except OSError as exc:
            raise ScipSdpError(f"cannot run SCIP-SDP {binary!r}: {exc}") from exc
    return parse(done.stdout + done.stderr)


def solve(path: str | os.PathLike[str], time_limit: float = 60.0) -> float:
    """Return the optimal objective value of the CBF file at ``path``.

    Raises ``ScipSdpError`` for any other outcome (infeasible, unbounded, time limit,
    read error), so a test can never compare a non-optimal number.
    """
    result = run(path, time_limit)
    if result.status != OPTIMAL or result.objective is None:
        raise ScipSdpError(
            f"SCIP-SDP status for {path}: {result.status}\n{_tail(result.output)}"
        )
    if NOT_FEASIBLE in result.output:
        raise ScipSdpError(
            f"SCIP-SDP for {path}: {NOT_FEASIBLE}\n{_tail(result.output)}"
        )
    return result.objective


def _tail(output: str, lines: int = 20) -> str:
    return "\n".join(output.splitlines()[-lines:])


def main(argv: list[str]) -> int:
    """Print status, objective and solving time for each file."""
    failed = False
    for name in argv:
        try:
            result = run(name)
        except ScipSdpError as exc:
            print(f"{name}\terror\t{exc}")
            failed = True
            continue
        note = f"\t{NOT_FEASIBLE}" if NOT_FEASIBLE in result.output else ""
        print(f"{name}\t{result.status}\t{result.objective}\t{result.seconds}{note}")
        failed = failed or result.status != OPTIMAL or bool(note)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
