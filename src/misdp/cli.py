"""Command-line interface behind the ``misdp`` command.

Commands:

    misdp check FILE.cbf
    misdp to-python FILE.cbf [--trust-latex] [-o OUT.py]
    misdp to-latex FILE.cbf|FILE.py [--standalone] [--trust-latex] [-o OUT.tex]
    misdp convert MODEL.py [-o OUT.cbf] [--no-annotate]

``convert`` and ``to-latex FILE.py`` execute the Python file in this process, like
``python FILE.py`` does, with the same rights as the user; it is not sandboxed. Only
run files you trust. Group LaTeX from a ``.cbf`` file is dropped unless
``--trust-latex`` is given (issue #97).

Exit codes: 0 success, 1 error (invalid CBF file, failing script, unwritable output),
2 usage error.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import io
import os
import re
import runpy
import sys
import traceback
import warnings
from pathlib import Path
from typing import Any

from misdp._version import __version__
from misdp.errors import CbfError, MisdpError, MisdpWarning
from misdp.export.codegen import to_python
from misdp.export.discover import find_model
from misdp.export.latex import to_latex
from misdp.io import write_text_atomic
from misdp.io.cbf_reader import read_cbf
from misdp.io.cbf_writer import write_cbf_file
from misdp.ir import ProblemIR
from misdp.service.summary import summary_rows

__all__ = ["main"]

# C0 and C1 control characters and DEL, except line break and tab: a name in a CBF
# file or a file name could move the cursor, clear or retitle the terminal (#325);
# the bidi marks, embeddings, overrides and isolates, which turn text around, and
# the line and paragraph separators, which split lines for some readers (#334)
_CONTROL = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]"
)

# as in misdp/io/textfile.py
_SEPARATORS = tuple(sep for sep in (os.sep, os.altsep) if sep)
_DROPPED_ENDS = _SEPARATORS + tuple(sep + "." for sep in _SEPARATORS)  # "m.cbf/." too

_RUNS_CODE = (
    "A .py file is executed in this process like 'python FILE.py', with your user's "
    "rights and without a sandbox. Only run files you trust."
)


class _ScriptError(Exception):
    """The user's script raised; its traceback has been printed already."""


class _KeepOpen:
    """The script's ``sys.stdout`` and ``sys.stderr``: misdp's stderr, kept open.

    ``sys.stdout.close()`` or ``sys.stderr.close()`` in a script would close misdp's
    own stderr, so the "Wrote" line and Python's final flush failed (#270, #287);
    ``close`` only flushes. Everything else goes to the stream, so ``detach()``,
    ``buffer.close()`` or ``os.close(2)`` still reach misdp's stderr, as before.
    """

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def close(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    # Python looks these up on the class, not through __getattr__
    def __enter__(self) -> _KeepOpen:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __iter__(self) -> Any:
        return iter(self._stream)


def _run_script(path: Path) -> dict[str, Any]:
    """Run ``path`` like ``python path`` and return its globals.

    ``runpy.run_path`` alone leaves ``sys.path`` and most of ``sys.argv`` alone, so
    both are set here; ``__file__`` is absolute, as in Python 3.9+. Afterwards
    ``sys.argv``, ``sys.path`` and the working directory are restored, so relative
    output paths still mean what the user typed if the script calls ``os.chdir``.
    The script's ``print`` output goes to stderr, so ``misdp to-latex model.py >
    model.tex`` contains only the LaTeX; output of subprocesses or C extensions
    still reaches stdout (``-o`` avoids it).
    """
    path = path.absolute()
    saved_argv, saved_path, saved_cwd = sys.argv, sys.path[:], os.getcwd()
    sys.argv = [str(path)]
    sys.path.insert(0, str(path.resolve().parent))
    try:
        with (
            contextlib.redirect_stdout(_KeepOpen(sys.stderr)),
            contextlib.redirect_stderr(_KeepOpen(sys.stderr)),
        ):
            return runpy.run_path(str(path), run_name="__main__")
    except SystemExit as exc:
        _error(f"{path} called sys.exit({exc.code!r}); no output written")
        raise _ScriptError from exc
    except Exception as exc:
        # Show only the frames from the user's file onwards, as python FILE.py does;
        # a SyntaxError has none, its message names the file and line itself.
        tb = exc.__traceback__
        while tb is not None and Path(tb.tb_frame.f_code.co_filename) != path:
            tb = tb.tb_next
        traceback.print_exception(type(exc), exc, tb)
        raise _ScriptError from exc
    finally:
        sys.argv = saved_argv
        sys.path[:] = saved_path
        os.chdir(saved_cwd)


def _source(raw: str) -> Path:
    """Return the input file ``raw`` as a ``Path``, refused as ``open`` refuses it.

    ``Path("m.cbf/")`` and ``Path("m.cbf/.")`` are ``Path("m.cbf")``, so a
    trailing separator or ``/.`` would be dropped and the file read anyway (#281,
    #293); ``os.stat`` sees it and raises ``NotADirectoryError`` (or
    ``FileNotFoundError``) with ``raw``.
    """
    if raw.endswith(_DROPPED_ENDS):
        os.stat(raw)
    return Path(raw)


def _printable(text: str) -> str:
    r"""Return ``text`` with control characters but ``\n``, ``\t`` escaped."""
    return _CONTROL.sub(lambda match: ascii(match.group())[1:-1], text)


def _message(text: str) -> str:
    """Return ``text`` printable, every further line indented by two spaces.

    A line break in a name or file name then cannot start a line of its own that
    reads ``misdp: warning: ...`` or ``Wrote ...`` (#334).
    """
    return _printable(text).replace("\n", "\n  ")


def _error(message: str) -> None:
    print(f"misdp: error: {_message(message)}", file=sys.stderr)


def _check_script(path: Path) -> None:
    """Raise the ``OSError`` that ``open`` gives unless ``path`` is a file."""
    if path.is_dir():  # as check and to-python report it (#269)
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
    if not path.is_file():
        # the text open() gives a missing CBF file, so both read the same
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))


def _ir_from_script(path: Path) -> ProblemIR:
    """Run the script at ``path`` and compile the model it defines."""
    _check_script(path)
    return find_model(_run_script(path)).compile()


def _refuse_input_as_output(source: Path, output: str | Path | None) -> None:
    """Raise before any work if ``output`` is the input file (any spelling)."""
    if output is None:
        return
    target = Path(output)  # "-o s.cbf/" is the input too; it is refused either way
    if target.exists() and source.exists() and source.samefile(target):
        raise OSError(f"Output {output} is the input file; choose another -o path")


def _emit(text: str, output: str | None) -> None:
    """Print ``text``, or write it atomically to ``output`` (UTF-8, LF).

    On stdout, control characters other than line breaks and tabs are escaped: group
    LaTeX that ``--trust-latex`` keeps could hold them (#325). The file keeps them.
    """
    if output is None:
        try:
            sys.stdout.write(_printable(text))
            sys.stdout.flush()  # a closed pipe raises here, inside main()
        except OSError as exc:
            # Windows reports a closed pipe as EINVAL instead of EPIPE
            if sys.platform == "win32" and exc.errno == errno.EINVAL:
                raise BrokenPipeError(errno.EPIPE, "Broken pipe") from exc
            raise
        return
    try:
        write_text_atomic(output, text)
    except OSError as exc:
        raise OSError(exc.errno, f"Cannot write {output}: {exc.strerror}") from exc


def _check(args: argparse.Namespace) -> int:
    # the summary never shows group LaTeX, so there is nothing to drop or warn about
    summary = read_cbf(_source(args.file), trust_latex=True).summary()
    for key, value in summary_rows(summary):
        # a name can hold a line break, which would fake a row of its own
        line = _printable(f"{key:<11} {value}".replace("\n", "\\n"))
        # a lone surrogate, such as in the model name "a\ud800", is no UTF-8 (#288)
        print(line.encode("utf-8", "backslashreplace").decode("utf-8"))
    return 0


def _to_python(args: argparse.Namespace) -> int:
    path = _source(args.file)
    _refuse_input_as_output(path, args.output)
    _emit(to_python(read_cbf(path, trust_latex=args.trust_latex)), args.output)
    return 0


def _to_latex(args: argparse.Namespace) -> int:
    path = _source(args.file)
    _refuse_input_as_output(path, args.output)
    is_code = path.suffix.lower() == ".py"
    if is_code:
        ir = _ir_from_script(path)
    else:
        ir = read_cbf(path, trust_latex=args.trust_latex)
    _emit(to_latex(ir, standalone=args.standalone), args.output)
    return 0


def _convert(args: argparse.Namespace) -> int:
    path = _source(args.file)
    # before the default output name: "", "." and "/" have no name for it (#264)
    _check_script(path)
    if path.suffix.lower() != ".py":  # it would run a CBF file as Python (#323)
        raise OSError(
            f"convert runs a Python model script (.py), not {path}; for a CBF file "
            "use 'misdp check' or 'misdp to-python'"
        )
    output: str | Path = args.output
    if output is None:  # not "or": -o "" is a path, refused when it is written
        output = path.with_suffix(".cbf")
    _refuse_input_as_output(path, output)
    ir = _ir_from_script(path)
    write_cbf_file(ir, output, annotate=not args.no_annotate)
    print(_message(f"Wrote {output}"), file=sys.stderr)
    return 0


# str, not Path: Path() would drop a trailing slash, so "-o y.cbf/" wrote y.cbf
# and "check s.cbf/" read s.cbf (#281); the commands keep the text as typed
_OUT_HELP = "write to this file (UTF-8) instead of standard output"
_TRUST_HELP = (
    "keep the LaTeX of constraint groups in a .cbf file (dropped by default); "
    "use only for files you trust"
)

type _Commands = argparse._SubParsersAction[argparse.ArgumentParser]


def _add(
    commands: _Commands, name: str, func: Any, summary: str, description: str
) -> argparse.ArgumentParser:
    """Add the subcommand ``name`` that runs ``func`` and return its parser."""
    sub = commands.add_parser(name, help=summary, description=description)
    sub.set_defaults(func=func, usage_error=sub.error)
    return sub


def _add_check(commands: _Commands) -> None:
    """Add the subcommand ``check``."""
    sub = _add(
        commands,
        "check",
        _check,
        "read a CBF file and print a summary",
        "Read a CBF file and print its key figures. Exit code 1 if it is invalid.",
    )
    sub.add_argument("file", metavar="FILE.cbf")


def _add_to_python(commands: _Commands) -> None:
    """Add the subcommand ``to-python``."""
    sub = _add(
        commands,
        "to-python",
        _to_python,
        "print Python code that builds the model of a CBF file",
        "Print a Python script that rebuilds the model of a CBF file with misdp.",
    )
    sub.add_argument("file", metavar="FILE.cbf")
    sub.add_argument("--trust-latex", action="store_true", help=_TRUST_HELP)
    sub.add_argument("-o", "--output", metavar="OUT.py", help=_OUT_HELP)


def _add_to_latex(commands: _Commands) -> None:
    """Add the subcommand ``to-latex``."""
    sub = _add(
        commands,
        "to-latex",
        _to_latex,
        "print the LaTeX formulation of a CBF file or model script",
        "Print the model as a LaTeX align* environment. FILE is a CBF file, or a "
        "Python file ending in .py that defines the model. " + _RUNS_CODE,
    )
    sub.add_argument("file", metavar="FILE")
    sub.add_argument(
        "--standalone",
        action="store_true",
        help="print a complete LaTeX document (article class)",
    )
    sub.add_argument("--trust-latex", action="store_true", help=_TRUST_HELP)
    sub.add_argument("-o", "--output", metavar="OUT.tex", help=_OUT_HELP)


def _add_convert(commands: _Commands) -> None:
    """Add the subcommand ``convert``."""
    sub = _add(
        commands,
        "convert",
        _convert,
        "run a model script and write its model as a CBF file",
        "Run a Python model script and write its model as a CBF file. The model is "
        "the variable 'model', or the only Model the script defines. " + _RUNS_CODE,
    )
    sub.add_argument("file", metavar="MODEL.py")
    sub.add_argument(
        "-o",
        "--output",
        metavar="OUT.cbf",
        help="output file (default: MODEL.cbf next to the script)",
    )
    sub.add_argument(
        "--no-annotate",
        action="store_true",
        help="leave out the '# misdp-' comments (names, groups, structure)",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="misdp",
        description="Check, convert and export mixed-integer SDP models (CBF v2).",
        epilog="Exit codes: 0 success, 1 error, 2 usage error.",
    )
    parser.add_argument("--version", action="version", version=f"misdp {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    _add_check(commands)
    _add_to_python(commands)
    _add_to_latex(commands)
    _add_convert(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the ``misdp`` command-line tool.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code: 0 success, 1 error. Usage errors exit with code 2
        through ``SystemExit``, as argparse does.
    """
    args, extra = _parser().parse_known_args(argv)
    if extra:  # under the command, like its other usage errors (parse_args: top level)
        args.usage_error(f"unrecognized arguments: {_message(' '.join(extra))}")
    if isinstance(sys.stdout, io.TextIOWrapper):
        # Same bytes as -o (UTF-8, LF), also when cmd.exe redirects to a file, where
        # the default is the ANSI code page and CRLF. Windows PowerShell 5.1 re-encodes
        # what it redirects with > (UTF-16), whatever this writes; docs/cli.md says -o.
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    try:
        # also undoes warning filters that a user script sets
        with warnings.catch_warnings():
            warnings.showwarning = _show_warning
            result: int = args.func(args)
    except _ScriptError:
        return 1
    except CbfError as exc:
        _error(f"{args.file}: {exc}")
        return 1
    except (MisdpError, MisdpWarning) as exc:  # a warning if a script set "error"
        _error(str(exc))
        return 1
    except BrokenPipeError:
        # the reader quit early (misdp ... | head); no error, as the Python docs
        # on SIGPIPE advise, and no second one when Python flushes stdout at exit
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except OSError as exc:
        # str(exc) shows the file name's repr, with doubled backslashes on Windows;
        # OSError(errno, text) has no file name, str(exc) would add "[Errno N]"
        message = f"{exc.strerror}: {exc.filename}" if exc.filename else exc.strerror
        _error(str(message or exc))
        return 1
    return result


def _show_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: Any = None,
    line: str | None = None,
) -> None:
    """Print misdp's warnings as ``misdp: warning: ...``, others as Python does."""
    if issubclass(category, MisdpWarning):
        # their location would be the console-script wrapper, not the user's file
        print(_message(f"misdp: warning: {message}"), file=sys.stderr)
    else:
        text = warnings.formatwarning(message, category, filename, lineno, line)
        sys.stderr.write(_message(text.removesuffix("\n")) + "\n")
