"""Tests for the ``misdp`` command line (WP3 task 5): every command and error exit."""

from __future__ import annotations

import errno
import io
import os
import stat
import subprocess
import sys
import textwrap
import threading
import tomllib
import warnings
from pathlib import Path

import pytest

import misdp as ms
from misdp import cli, read_cbf, write_cbf
from misdp.errors import MisdpWarning
from misdp.ir import Group, LinearRow, ProblemIR, VarInfo
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3

FIXTURES = Path(__file__).parent / "fixtures" / "cbf"

SCRIPT = """\
import misdp as ms

model = ms.Model("knap")
x = model.add_vars(3, "x", vtype="binary")
model.add_constraint(2 * x[0] + 3 * x[1] + x[2] <= 4, name="cap")
model.optimize(x[0] + x[1] + x[2], sense="max")
"""


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    """A folder with a space and a non-ASCII letter (Windows path handling)."""
    folder = tmp_path / "my mödels"
    folder.mkdir()
    return folder


def write(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def annotated(path: Path) -> Path:
    write_cbf(STABLE_SET_P3, path)
    return path


def run_python(code: str) -> ms.ProblemIR:
    namespace: dict[str, object] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MisdpWarning)
        exec(compile(code, "<cli>", "exec"), namespace)
        model = namespace["model"]
        assert isinstance(model, ms.Model)
        return model.compile()


# -- usage ----------------------------------------------------------------------


@pytest.mark.parametrize("argv", [[], ["frobnicate"], ["check"]])
def test_usage_errors_exit_2(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as info:
        cli.main(argv)
    assert info.value.code == 2
    assert "usage: misdp" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "extra"),
    [
        (["check", "a.cbf", "extra"], "extra"),
        (["to-python", "a.cbf", "extra"], "extra"),
        (["to-latex", "a.cbf", "extra"], "extra"),
        (["convert", "m.py", "extra"], "extra"),
        (["check", "a.cbf", "-x", "5"], "-x 5"),  # all of them, in order
    ],
)
def test_extra_argument_is_reported_under_its_command(
    argv: list[str], extra: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as info:
        cli.main(argv)
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert f"usage: misdp {argv[0]} [-h]" in err  # the command's usage line
    assert f"misdp {argv[0]}: error: unrecognized arguments: {extra}\n" in err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        cli.main(["--version"])
    assert info.value.code == 0
    assert capsys.readouterr().out.strip() == f"misdp {ms.__version__}"


@pytest.mark.parametrize("command", ["convert", "to-latex"])
def test_help_says_code_runs_unsandboxed(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main([command, "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "like 'python FILE.py'" in text
    assert "without a sandbox" in text


def test_help_lists_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "Exit codes: 0 success, 1 error, 2 usage error." in text
    assert "ui" not in text.split()


def test_console_script_entry_point() -> None:
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["misdp"] == "misdp.cli:main"


def test_stdout_is_utf8_with_lf_when_redirected(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows redirects stdout as cp1252 with CRLF; the CLI writes what -o writes."""
    model = ms.Model("größe_ω")
    x = model.add_var("x", vtype="binary")
    model.optimize(x, sense="max")
    path = workdir / "m.cbf"
    model.write(path)
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252", newline="\r\n")
    monkeypatch.setattr(sys, "stdout", stream)
    assert cli.main(["to-python", str(path)]) == 0
    stream.flush()
    data = buffer.getvalue()
    assert b"\r\n" not in data
    assert run_python(data.decode("utf-8")).name == "größe_ω"


# -- check ----------------------------------------------------------------------


def test_check_prints_summary(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["check", str(annotated(workdir / "stable set.cbf"))]) == 0
    out = capsys.readouterr().out
    assert "name        stable_set" in out
    assert "sense       MAX" in out
    assert "PSD blocks  1 (sizes: 3)" in out


def test_check_prints_the_rows_it_shares_with_the_web_ui(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "summary_rows", lambda summary: [("key", "value")])
    assert cli.main(["check", str(FIXTURES / "beispiel_a.cbf")]) == 0
    assert capsys.readouterr().out == "key         value\n"


def test_check_golden_file(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["check", str(FIXTURES / "beispiel_a.cbf")]) == 0
    out = capsys.readouterr().out
    assert "variables   2 (2 integer)" in out
    assert "rows        L= 0, L+ 0, L- 0" in out


def test_check_file_without_cbf_suffix_is_read_as_file(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = workdir / "problem.txt"
    path.write_bytes((FIXTURES / "beispiel_a.cbf").read_bytes())
    assert cli.main(["check", str(path)]) == 0
    assert "name        problem" in capsys.readouterr().out


def test_check_invalid_cbf_exits_1_with_line(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = write(workdir / "bad.cbf", "VER\n2\n\nOBJSENSE\nSIDEWAYS\n")
    assert cli.main(["check", str(bad)]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"misdp: error: {bad}: line 5: ")


def test_check_missing_file_exits_1(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = workdir / "missing.cbf"
    assert cli.main(["check", str(missing)]) == 1
    # the plain path, not its repr (doubled backslashes on Windows)
    assert capsys.readouterr().err.endswith(f": {missing}\n")


def test_check_does_not_warn_about_group_latex(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # the summary never shows group LaTeX, so check has nothing to drop (issue #97)
    assert cli.main(["check", str(annotated(workdir / "s.cbf"))]) == 0
    assert capsys.readouterr().err == ""


# -- to-python ------------------------------------------------------------------


def test_to_python_stdout_round_trips(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(annotated(workdir / "s.cbf"))
    assert cli.main(["to-python", "--trust-latex", path]) == 0
    ir = run_python(capsys.readouterr().out)
    assert ir.equivalent(STABLE_SET_P3, compare_names=True)


def test_to_python_output_file(workdir: Path) -> None:
    out = workdir / "out dir" / "model.py"
    out.parent.mkdir()
    assert (
        cli.main(["to-python", str(FIXTURES / "beispiel_a.cbf"), "-o", str(out)]) == 0
    )
    assert b"\r\n" not in out.read_bytes()
    assert run_python(out.read_text(encoding="utf-8")).equivalent(BEISPIEL_A)


@pytest.mark.skipif(sys.platform == "win32", reason="no FIFOs on Windows")
def test_to_python_output_into_a_fifo(workdir: Path) -> None:
    # mkfifo f; misdp to-python a.cbf -o f must feed the pipe, not replace it (#69)
    if sys.platform == "win32":  # skipped there; tells mypy --platform win32
        return
    fifo = workdir / "f"
    os.mkfifo(fifo)
    received: list[str] = []
    reader = threading.Thread(
        target=lambda: received.append(fifo.read_text(encoding="utf-8")), daemon=True
    )
    reader.start()
    args = ["to-python", str(FIXTURES / "beispiel_a.cbf"), "-o", str(fifo)]
    assert cli.main(args) == 0
    reader.join(timeout=10)
    assert received, "the reader got nothing"
    assert run_python(received[0]).equivalent(BEISPIEL_A)
    assert stat.S_ISFIFO(fifo.stat().st_mode)


def test_to_python_keeps_existing_output_on_error(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = write(workdir / "bad.cbf", "VER\n2\n\nNOPE\n")
    out = write(workdir / "keep.py", "precious = 1\n")
    assert cli.main(["to-python", str(bad), "--output", str(out)]) == 1
    assert out.read_text(encoding="utf-8") == "precious = 1\n"
    assert {p.name for p in workdir.iterdir()} == {"bad.cbf", "keep.py"}
    assert "line 4:" in capsys.readouterr().err


def test_to_python_unwritable_output_exits_1(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = workdir / "no such dir" / "m.py"
    assert (
        cli.main(["to-python", str(FIXTURES / "beispiel_a.cbf"), "-o", str(out)]) == 1
    )
    err = capsys.readouterr().err
    assert err.startswith(f"misdp: error: Cannot write {out}: ")
    assert "Errno" not in err


def test_closed_pipe_exits_quietly(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``misdp to-python big.cbf | head`` must not report an error.

    A real pipe, so each platform raises its own error: EPIPE on POSIX, EINVAL on
    Windows. ``stream.close()`` flushes the rest and fails unless main() redirected
    stdout to the null device.
    """
    read_end, write_end = os.pipe()
    os.close(read_end)
    stream = open(write_end, "w", encoding="utf-8")  # noqa: SIM115
    monkeypatch.setattr(sys, "stdout", stream)
    assert cli.main(["to-python", str(FIXTURES / "beispiel_a.cbf")]) == 1
    stream.close()
    assert capsys.readouterr().err == ""


def test_output_equal_to_input_is_refused(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = annotated(workdir / "s.cbf")
    before = path.read_bytes()
    assert cli.main(["to-python", str(path), "-o", str(path)]) == 1
    assert path.read_bytes() == before
    assert "is the input file" in capsys.readouterr().err


# -- to-latex -------------------------------------------------------------------


def test_to_latex_from_cbf(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["to-latex", str(annotated(workdir / "s.cbf"))]) == 0
    out = capsys.readouterr().out
    assert out.startswith("% Generated by misdp")
    assert r"\begin{align*}" in out
    assert r"\documentclass" not in out


LABEL = r"X_{uv} = 0 \quad \forall \{u,v\} \in E"  # the group LaTeX of STABLE_SET_P3


@pytest.mark.parametrize("command", ["to-latex", "to-python"])
def test_group_latex_from_cbf_needs_trust_latex(
    command: str, workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(annotated(workdir / "s.cbf"))
    assert cli.main([command, path]) == 0
    out, err = capsys.readouterr()
    assert "X_{uv}" not in out
    assert err.startswith("misdp: warning: CBF file: the LaTeX of 1 constraint group")
    assert "--trust-latex" in err
    assert cli.main([command, "--trust-latex", path]) == 0
    out, err = capsys.readouterr()
    assert LABEL in out
    assert err == ""


def test_to_latex_from_script_standalone(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(workdir / "knap.py", SCRIPT + "print('chatty script')\n")
    out = workdir / "knap.tex"
    assert cli.main(["to-latex", str(script), "--standalone", "-o", str(out)]) == 0
    tex = out.read_text(encoding="utf-8")
    assert r"\documentclass" in tex and "model 'knap'" in tex
    captured = capsys.readouterr()
    assert captured.out == ""  # script output goes to stderr
    assert "chatty script" in captured.err


def test_to_latex_script_to_stdout_is_only_latex(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(workdir / "knap.PY", SCRIPT + "print('noise')\n")
    assert cli.main(["to-latex", str(script)]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("% Generated by misdp")
    assert "noise" not in captured.out


def test_to_latex_invalid_cbf_exits_1(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = write(workdir / "bad.cbf", "VER\n9\n")
    assert cli.main(["to-latex", str(bad)]) == 1
    assert "line 2:" in capsys.readouterr().err


# -- convert --------------------------------------------------------------------


def test_convert_writes_cbf_next_to_script(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(workdir / "knap.py", SCRIPT)
    assert cli.main(["convert", str(script)]) == 0
    out = workdir / "knap.cbf"
    assert f"Wrote {out}" in capsys.readouterr().err
    text = out.read_bytes()
    assert text.startswith(b"# misdp-cbf") and b"\r\n" not in text
    assert read_cbf(out).equivalent(run_python(SCRIPT), compare_names=True)


def test_convert_output_and_no_annotate(workdir: Path) -> None:
    script = write(workdir / "knap.py", SCRIPT)
    out = workdir / "sub" / "plain.cbf"
    out.parent.mkdir()
    assert cli.main(["convert", str(script), "-o", str(out), "--no-annotate"]) == 0
    assert "#" not in out.read_text(encoding="utf-8")


def test_convert_runs_script_like_python(workdir: Path) -> None:
    """__main__ block, sys.argv and imports from the script's folder all work."""
    write(workdir / "helper_mod_cli.py", "SIZE = 2\n")
    script = write(
        workdir / "main.py",
        """\
        import sys
        import misdp as ms
        from helper_mod_cli import SIZE

        assert sys.argv == [__file__], sys.argv
        if __name__ == "__main__":
            m = ms.Model("from_main")
            X = m.add_matrix_var(SIZE, "X")
            m.add_constraint(X >> 0)
            m.optimize(0)
        """,
    )
    argv, path = sys.argv[:], sys.path[:]
    try:
        assert cli.main(["convert", str(script)]) == 0
    finally:
        sys.modules.pop("helper_mod_cli", None)
    assert sys.argv == argv and sys.path == path  # restored
    assert read_cbf(workdir / "main.cbf").name == "from_main"


def test_convert_script_error_shows_user_traceback(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(workdir / "broken.py", SCRIPT + "\n1 / 0\n")
    out = write(workdir / "broken.cbf", "old\n")
    assert cli.main(["convert", str(script)]) == 1
    err = capsys.readouterr().err
    assert f'File "{script}", line 8' in err
    assert "ZeroDivisionError" in err
    assert "runpy" not in err
    assert out.read_text(encoding="utf-8") == "old\n"


def test_convert_modeling_error_in_script(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(
        workdir / "dup.py",
        """\
        import misdp as ms
        model = ms.Model()
        model.add_var("x")
        model.add_var("x")
        """,
    )
    assert cli.main(["convert", str(script)]) == 1
    err = capsys.readouterr().err
    assert "DuplicateNameError" in err and "line 4" in err
    assert not (workdir / "dup.cbf").exists()


def test_convert_syntax_error(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(workdir / "syntax.py", "model = (\n")
    assert cli.main(["convert", str(script)]) == 1
    err = capsys.readouterr().err
    assert "SyntaxError" in err and "syntax.py" in err


def test_convert_sys_exit_in_script(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(workdir / "quits.py", SCRIPT + "raise SystemExit(0)\n")
    assert cli.main(["convert", str(script)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("misdp: error: ")  # reported like every other error
    assert "called sys.exit(0); no output written" in err
    assert not (workdir / "quits.cbf").exists()


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("x = 1\n", "no top-level variable that holds a misdp Model"),
        ("import misdp as ms\na = ms.Model()\nb = ms.Model()\n", "2 models"),
    ],
)
def test_convert_without_unique_model(
    workdir: Path, capsys: pytest.CaptureFixture[str], code: str, message: str
) -> None:
    script = write(workdir / "m.py", code)
    assert cli.main(["convert", str(script)]) == 1
    err = capsys.readouterr().err
    assert message in err and "variable named 'model'" in err


def test_warnings_name_misdp_not_the_entry_point(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(workdir / "m.py", SCRIPT.replace("model.optimize", "# "))
    assert cli.main(["convert", str(script)]) == 0
    err = capsys.readouterr().err
    assert err.startswith("misdp: warning: Model 'knap': no objective was set;")


def test_warning_turned_into_error_by_script_exits_1(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = "import warnings\nwarnings.simplefilter('error')\n"
    script = write(workdir / "m.py", code + SCRIPT.replace("model.optimize", "# "))
    assert cli.main(["convert", str(script)]) == 1
    assert capsys.readouterr().err.startswith("misdp: error: Model 'knap':")
    assert not (workdir / "m.cbf").exists()
    assert warnings.filters[0][0] != "error"  # the script's filter is gone


def test_convert_empty_model_exits_1(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(workdir / "empty.py", "import misdp as ms\nmodel = ms.Model()\n")
    out = write(workdir / "empty.cbf", "old\n")
    assert cli.main(["convert", str(script)]) == 1
    assert "misdp: error:" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "old\n"


@pytest.mark.parametrize(
    ("command", "name"),
    [
        ("convert", "nope.py"),
        ("to-latex", "nope.py"),
        ("convert", "nope.cbf"),  # convert runs any path as a script
        ("check", "nope.cbf"),
        ("to-python", "nope.cbf"),
        ("to-latex", "nope.cbf"),
    ],
)
def test_a_missing_file_gives_one_message_for_scripts_and_cbf_files(
    workdir: Path, capsys: pytest.CaptureFixture[str], command: str, name: str
) -> None:
    # before #167 item 11, a script got "No such file", a CBF file the OS text
    missing = workdir / name
    assert cli.main([command, str(missing)]) == 1
    expected = f"misdp: error: {os.strerror(errno.ENOENT)}: {missing}\n"
    assert capsys.readouterr().err == expected


def test_python_m_misdp_runs_the_command(tmp_path: Path) -> None:
    # for machines whose policy blocks the .venv/Scripts launchers (#167 item 9)
    result = subprocess.run(
        [sys.executable, "-m", "misdp", "--version"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert (result.returncode, result.stdout) == (0, f"misdp {ms.__version__}\n")


def test_convert_refuses_to_overwrite_script(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # a .cbf script is refused before this check since #323
    script = write(workdir / "model.py", SCRIPT)
    assert cli.main(["convert", str(script), "-o", str(script)]) == 1
    assert script.read_text(encoding="utf-8") == SCRIPT
    assert "is the input file" in capsys.readouterr().err


def test_to_latex_refuses_output_equal_to_script_before_running_it(
    workdir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = write(workdir / "m.py", SCRIPT + "open('ran.txt', 'w').close()\n")
    monkeypatch.chdir(workdir)
    assert cli.main(["to-latex", "m.py", "-o", str(script)]) == 1
    assert not (workdir / "ran.txt").exists()
    assert script.read_text(encoding="utf-8").startswith("import misdp")
    assert "is the input file" in capsys.readouterr().err


def test_convert_script_that_changes_directory(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative outputs mean what the user typed; the cwd and __file__ as in python."""
    sub = workdir / "models"
    sub.mkdir()
    write(sub / "out.cbf", "IMPORTANT\n")
    write(
        sub / "cd.py",
        "import os\n"
        "assert os.path.isabs(__file__), __file__\n"
        "os.chdir(os.path.dirname(__file__))\n" + SCRIPT,
    )
    monkeypatch.chdir(workdir)
    assert cli.main(["convert", "models/cd.py", "-o", "out.cbf"]) == 0
    assert Path.cwd() == workdir
    assert read_cbf(workdir / "out.cbf").name == "knap"
    assert (sub / "out.cbf").read_text(encoding="utf-8") == "IMPORTANT\n"
    assert cli.main(["convert", "models/cd.py"]) == 0
    assert read_cbf(sub / "cd.cbf").name == "knap"
    assert cli.main(["to-latex", "models/cd.py", "-o", "models/cd.py"]) == 1
    assert (sub / "cd.py").read_text(encoding="utf-8").startswith("import os")


# -- error paths found in the M4 check (#260) -------------------------------------


@pytest.mark.parametrize("name", ["", ".", "/"])
def test_convert_of_a_directory_without_a_name_gives_one_line(
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    # the default output name came first and raised ValueError: empty name (#264)
    monkeypatch.chdir(workdir)
    assert cli.main(["convert", name]) == 1
    shown = str(Path(name))  # Path("") is Path("."); "/" is "\\" on Windows
    expected = f"misdp: error: {os.strerror(errno.EISDIR)}: {shown}\n"
    assert capsys.readouterr().err == expected


@pytest.mark.parametrize(
    "command",
    [
        "convert",
        "to-latex",
        # Windows reports reading a directory as "Permission denied" (untested)
        *(
            pytest.param(
                c, marks=pytest.mark.skipif(sys.platform == "win32", reason="")
            )
            for c in ("check", "to-python")
        ),
    ],
)
def test_a_directory_is_reported_as_a_directory(
    workdir: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    # convert and to-latex said "No such file or directory" (#269)
    folder = workdir / "dir.py"
    folder.mkdir()
    assert cli.main([command, str(folder)]) == 1
    expected = f"misdp: error: {os.strerror(errno.EISDIR)}: {folder}\n"
    assert capsys.readouterr().err == expected


def test_a_script_that_closes_stdout_still_gets_its_cbf_and_exit_0(
    workdir: Path,
) -> None:
    # print output goes to misdp's stderr, which the script closed (#270)
    script = write(workdir / "close.py", SCRIPT + "import sys\nsys.stdout.close()\n")
    result = subprocess.run(
        [sys.executable, "-m", "misdp", "convert", str(script), "-o", "out.cbf"],
        capture_output=True,
        text=True,
        cwd=workdir,
        check=False,
    )
    assert (result.returncode, result.stderr) == (0, "Wrote out.cbf\n")
    assert read_cbf(workdir / "out.cbf").name == "knap"


def test_a_script_that_closes_stdout_does_not_close_misdps_stderr(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(
        workdir / "close.py",
        SCRIPT + "import sys\nprint('before')\nsys.stdout.close()\n",
    )
    assert cli.main(["convert", str(script), "-o", str(workdir / "o.cbf")]) == 0
    err = capsys.readouterr().err
    assert err == f"before\nWrote {workdir / 'o.cbf'}\n"
    assert not sys.stderr.closed


@pytest.mark.parametrize(
    "use",
    [
        "with sys.stdout:\n    print('in')\n",
        "print(sum(1 for _ in []), file=sys.stdout)\nsys.stdout.flush()\n",
        "sys.stdout.write('w\\n')\nsys.stdout.writelines(['a\\n'])\n",
    ],
)
def test_the_scripts_stdout_still_works_like_a_file(
    workdir: Path, capsys: pytest.CaptureFixture[str], use: str
) -> None:
    # the wrapper that keeps misdp's stderr open (#270) must not break these
    script = write(workdir / "use.py", SCRIPT + "import sys\n" + use)
    assert cli.main(["convert", str(script), "-o", str(workdir / "o.cbf")]) == 0
    assert capsys.readouterr().err.endswith(f"Wrote {workdir / 'o.cbf'}\n")


@pytest.mark.parametrize("source", ["script", "cbf"])
def test_a_lone_surrogate_in_group_latex_prints_the_rows_with_a_warning(
    workdir: Path, capsys: pytest.CaptureFixture[str], source: str
) -> None:
    # to-latex died with UnicodeEncodeError while writing (#268)
    script = write(
        workdir / "surrogate.py",
        "import misdp as ms\n"
        'model = ms.Model("m")\n'
        'x = model.add_var("x")\n'
        'model.add_constraint(x >= 1, name="g", latex="\\ud800")\n'
        "model.optimize(x)\n",
    )
    argv = ["to-latex", str(script)]
    if source == "cbf":
        assert cli.main(["convert", str(script), "-o", str(workdir / "s.cbf")]) == 0
        capsys.readouterr()
        argv = ["to-latex", str(workdir / "s.cbf"), "--trust-latex"]
    assert cli.main(argv) == 0
    out, err = capsys.readouterr()
    assert r"x \ge 1" in out
    assert err == (
        "misdp: warning: Group 'g': its LaTeX uses the lone surrogate U+D800, "
        "which is no Unicode character and cannot be written as UTF-8. The group "
        "prints its rows instead.\n"
    )


# -- follow-ups of the bug round (#281, #287, #288, #290) ---------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="trailing backslash untested")
@pytest.mark.parametrize(
    ("command", "source", "out"),
    [
        ("convert", "m.py", "y.cbf/"),
        ("to-python", "s.cbf", "z.py/"),
        ("to-latex", "s.cbf", "z.tex/"),
        ("to-latex", "m.py", "z.tex/"),
    ],
)
def test_a_trailing_slash_after_output_is_refused(
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    source: str,
    out: str,
) -> None:
    # type=Path dropped the slash, so -o y.cbf/ wrote the file y.cbf (#281)
    monkeypatch.chdir(workdir)
    write(workdir / "m.py", SCRIPT)
    annotated(workdir / "s.cbf")
    assert cli.main([command, source, "-o", out]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err[-1].startswith("misdp: error: Cannot write ")
    assert err[-1].endswith(f"{out}: {os.strerror(errno.ENOENT)}")
    assert sorted(p.name for p in workdir.iterdir()) == ["m.py", "s.cbf"]


@pytest.mark.skipif(sys.platform == "win32", reason="trailing backslash untested")
@pytest.mark.parametrize(
    ("command", "source"),
    [
        ("check", "s.cbf/"),
        ("to-python", "s.cbf/"),
        ("to-latex", "s.cbf/"),
        ("to-latex", "m.py/"),
        ("convert", "m.py/"),
        # "/." names the same file to pathlib, a folder to open() (#293)
        ("check", "s.cbf/."),
        ("check", "s.cbf/./."),
        ("to-python", "s.cbf/."),
        ("to-latex", "s.cbf/."),
        ("to-latex", "m.py/."),
        ("convert", "m.py/."),
    ],
)
def test_a_trailing_slash_after_an_input_file_is_refused(
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    source: str,
) -> None:
    # misdp check s.cbf/ read s.cbf; open() and python m.py/ refuse it (#281, #293)
    monkeypatch.chdir(workdir)
    write(workdir / "m.py", SCRIPT + "open('ran.txt', 'w').close()\n")
    annotated(workdir / "s.cbf")
    assert cli.main([command, source]) == 1
    expected = f"misdp: error: {os.strerror(errno.ENOTDIR)}: {source}\n"
    assert capsys.readouterr() == ("", expected)
    assert sorted(p.name for p in workdir.iterdir()) == ["m.py", "s.cbf"]


@pytest.mark.parametrize("command", ["convert", "to-python"])
def test_an_empty_output_is_refused_as_open_refuses_it(
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    # -o "" is a path, as in open(""): not "." and not the default name (#281)
    monkeypatch.chdir(workdir)
    write(workdir / "m.py", SCRIPT)
    annotated(workdir / "s.cbf")
    source = "m.py" if command == "convert" else "s.cbf"
    assert cli.main([command, source, "-o", ""]) == 1
    last = capsys.readouterr().err.splitlines()[-1]  # after the group LaTeX warning
    assert last.startswith("misdp: error: Cannot write ")
    assert last.endswith(f" : {os.strerror(errno.ENOENT)}")
    assert sorted(p.name for p in workdir.iterdir()) == ["m.py", "s.cbf"]


def test_a_script_that_closes_stderr_still_gets_its_cbf_and_exit_0(
    workdir: Path,
) -> None:
    # the script closed misdp's own stderr, so "Wrote" and the final flush failed (#287)
    script = write(workdir / "close.py", SCRIPT + "import sys\nsys.stderr.close()\n")
    result = subprocess.run(
        [sys.executable, "-m", "misdp", "convert", str(script), "-o", "out.cbf"],
        capture_output=True,
        text=True,
        cwd=workdir,
        check=False,
    )
    assert (result.returncode, result.stderr) == (0, "Wrote out.cbf\n")
    assert read_cbf(workdir / "out.cbf").name == "knap"


def test_a_script_that_closes_stderr_does_not_close_misdps_stderr(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = write(
        workdir / "close.py",
        SCRIPT + "import sys\nprint('before', file=sys.stderr)\nsys.stderr.close()\n",
    )
    assert cli.main(["to-latex", str(script), "-o", str(workdir / "o.tex")]) == 0
    assert capsys.readouterr().err == "before\n"
    assert not sys.stderr.closed
    assert (workdir / "o.tex").read_text(encoding="utf-8").startswith("%")


def test_check_escapes_a_lone_surrogate_in_the_model_name(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # the summary printed "a\ud800" to strict UTF-8 stdout: a traceback (#288)
    script = write(
        workdir / "surrogate.py",
        'import misdp as ms\nmodel = ms.Model("a\\ud800")\n'
        'x = model.add_var("x", lb=0)\nmodel.optimize(x)\n',
    )
    cbf = workdir / "s.cbf"
    assert cli.main(["convert", str(script), "-o", str(cbf)]) == 0
    capsys.readouterr()
    assert cli.main(["check", str(cbf)]) == 0
    out, err = capsys.readouterr()
    assert "name        a\\ud800\n" in out
    assert err == ""


def test_a_script_that_closes_stderr_and_fails_still_shows_its_traceback(
    workdir: Path,
) -> None:
    script = write(
        workdir / "fail.py",
        "import sys\nsys.stderr.close()\nraise ValueError('boom')\n",
    )
    result = subprocess.run(
        [sys.executable, "-m", "misdp", "convert", str(script)],
        capture_output=True,
        text=True,
        cwd=workdir,
        check=False,
    )
    assert result.returncode == 1
    assert result.stderr.endswith("ValueError: boom\n")
    assert "fail.py" in result.stderr
    assert not (workdir / "fail.cbf").exists()


# -- audit round after v0.3.0 (#322, #323, #325) ------------------------------------


def test_convert_refuses_a_cbf_file(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # #323: convert ran any input as Python, a CBF file too
    cbf = annotated(workdir / "model.cbf")
    out = workdir / "out.cbf"
    assert cli.main(["convert", str(cbf), "-o", str(out)]) == 1
    err = capsys.readouterr().err
    assert err == (
        f"misdp: error: convert runs a Python model script (.py), not {cbf}; "
        "for a CBF file use 'misdp check' or 'misdp to-python'\n"
    )
    assert not out.exists()


def test_convert_takes_an_upper_case_suffix(workdir: Path) -> None:
    script = write(workdir / "knap.PY", SCRIPT)
    assert cli.main(["convert", str(script), "-o", str(workdir / "k.cbf")]) == 0


ESCAPE = "\x1b[31mRED\x1b[0m\x07"


def hostile_names(path: Path) -> Path:
    """An annotated CBF file whose names hold terminal escape sequences."""
    ir = ProblemIR(
        "m" + ESCAPE,
        "MIN",
        (VarInfo("x"),),
        rows=(
            LinearRow("t" + ESCAPE, "L+", (), 1.0),  # always holds: dropped
            LinearRow("r", "L+", ((0, 1.0),)),
        ),
        groups=(Group("g" + ESCAPE, r"\input{x}", (1,), ()),),
    )
    write_cbf(ir, path)
    return path


@pytest.mark.parametrize(
    ("argv", "stream", "shown"),
    [
        (["check"], "out", r"name        m\x1b[31mRED\x1b[0m\x07"),
        (["to-python"], "err", r"Model 'm\x1b[31mRED\x1b[0m\x07': dropped"),
        (["to-latex", "--trust-latex"], "err", r"Group 'g\x1b[31mRED\x1b[0m\x07'"),
    ],
    ids=["check", "to-python", "to-latex"],
)
def test_names_from_a_file_reach_the_terminal_escaped(
    workdir: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    stream: str,
    shown: str,
) -> None:
    # #325: summary rows and warnings printed the names as they are
    path = hostile_names(workdir / "hostile.cbf")
    assert cli.main([*argv, str(path)]) == 0
    out, err = capsys.readouterr()
    for text in (out, err):
        assert "\x1b" not in text and "\x07" not in text
    assert shown in (out if stream == "out" else err)


def test_trusted_group_latex_reaches_the_terminal_escaped(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # #325 review: --trust-latex prints the group LaTeX as it is, on stdout too
    ir = ProblemIR(
        "m",
        "MIN",
        (VarInfo("x"),),
        rows=(LinearRow("r", "L+", ((0, 1.0),)),),
        groups=(Group("g", r"x \ge 0" + ESCAPE, (0,), ()),),
    )
    path = workdir / "latex.cbf"
    write_cbf(ir, path)
    assert cli.main(["to-latex", "--trust-latex", str(path)]) == 0
    out = capsys.readouterr().out
    assert r"x \ge 0\x1b[31mRED\x1b[0m\x07" in out and "\x1b" not in out
    tex = workdir / "latex.tex"  # a file keeps the text as it is
    assert cli.main(["to-latex", "--trust-latex", str(path), "-o", str(tex)]) == 0
    assert ESCAPE in tex.read_text(encoding="utf-8")


def test_unrecognized_arguments_reach_the_terminal_escaped(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # #325 review: misdp check *.cbf with a second file named with an escape
    with pytest.raises(SystemExit):
        cli.main(["check", "a.cbf", "b\x1b[2J.cbf"])
    err = capsys.readouterr().err
    assert "\x1b" not in err and r"unrecognized arguments: b\x1b[2J.cbf" in err


# a JSON name in an annotation may hold all of them; U+2028 splits lines for
# str.splitlines and some log viewers
FAKE = "\nmisdp: warning: FAKE\u202e\u2028misdp: warning: FAKE2"


@pytest.mark.parametrize(
    ("argv", "stream", "shown", "lines"),
    [
        (
            ["check"],
            "out",
            r"m\nmisdp: warning: FAKE\u202e\u2028misdp: warning: FAKE2",
            0,
        ),
        (
            ["to-python"],
            "err",
            "Model 'm\n  misdp: warning: FAKE\\u202e\\u2028misdp: warning: FAKE2':",
            1,
        ),
    ],
    ids=["check", "to-python"],
)
def test_names_cannot_fake_lines_or_turn_text_around(
    workdir: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    stream: str,
    shown: str,
    lines: int,
) -> None:
    # #334: a line break in a name started a second "misdp: warning:" line, and
    # bidi controls (U+202A-U+202E, U+2066-U+2069) passed everywhere
    ir = ProblemIR(
        "m" + FAKE,
        "MIN",
        (VarInfo("x"),),
        rows=(
            LinearRow("t" + FAKE, "L+", (), 1.0),  # always holds: dropped
            LinearRow("r", "L+", ((0, 1.0),)),
        ),
    )
    path = workdir / "fake.cbf"
    write_cbf(ir, path)
    assert cli.main([*argv, str(path)]) == 0
    out, err = capsys.readouterr()
    for text in (out, err):
        assert not any(c in text for c in "\u202a\u202b\u202c\u202d\u202e")
        assert not any(c in text for c in "\u2066\u2067\u2068\u2069\u2028\u2029")
    # splitlines also splits at U+2028
    assert sum(line.startswith("misdp:") for line in err.splitlines()) == lines
    assert shown in (out if stream == "out" else err)


@pytest.mark.skipif(sys.platform == "win32", reason="no line break in Windows names")
def test_error_lines_cannot_be_faked_by_a_file_name(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # #334: the file name of the error line could start a line of its own
    path = workdir / "bad\nmisdp: error: FAKE\u2066.cbf"
    path.write_text("VER\n2\n\nOBJSENSE\nNONE\n", encoding="utf-8")
    assert cli.main(["check", str(path)]) == 1
    err = capsys.readouterr().err
    assert [line[:6] for line in err.splitlines()] == ["misdp:", "  misd"]
    assert "\u2066" not in err and r"FAKE\u2066.cbf" in err


@pytest.mark.skipif(sys.platform == "win32", reason="no ESC in Windows file names")
def test_errors_reach_the_terminal_escaped(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # #325: the error line names the file as given; the reader refuses control
    # characters in the data lines, but a file name may hold them
    path = workdir / "bad\x1b[2J.cbf"
    path.write_text("VER\n2\n\nOBJSENSE\nNONE\n", encoding="utf-8")
    assert cli.main(["check", str(path)]) == 1
    err = capsys.readouterr().err
    assert "\x1b" not in err and r"bad\x1b[2J.cbf" in err
