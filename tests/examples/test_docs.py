"""Every code block in the README and the docs pages runs (WP4 task 7).

``python`` blocks run as a script, ``pycon`` blocks as doctests (expected output and
exceptions are checked), and ``console`` blocks run their ``$ misdp ...`` lines through
``misdp.cli.main`` and compare the output. ``bash`` and ``text`` blocks are not run.
"""

import ast
import contextlib
import doctest
import io
import os
import re
import shlex
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import misdp as ms
import misdp.errors
from misdp.cli import main
from misdp.examples import REGISTRY

ROOT = Path(__file__).parents[2]
# docs/*.md only: docs/plan and docs/project are not part of the site
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
RUN_BLOCK = re.compile(
    r"^```(python|pycon|console)\n(.*?)^```", re.MULTILINE | re.DOTALL
)
FLAGS = doctest.ELLIPSIS


def run_cli(command: str) -> str:
    """Run ``misdp ...`` here; return stdout and stderr as a terminal shows them."""
    argv = shlex.split(command)
    assert argv[0] == "misdp", f"console blocks run only misdp commands: {command}"
    out = io.StringIO()
    with (
        # argparse wraps help to the terminal width; pin it for help_names
        mock.patch.dict(os.environ, {"COLUMNS": "100"}),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(out),
        contextlib.suppress(SystemExit),  # --help and usage errors exit via argparse
    ):
        main(argv[1:])
    return out.getvalue()


def run_console(body: str, where: str) -> None:
    """Run each ``$ misdp ...`` line and compare with the lines below it."""
    chunks = re.split(r"^\$ ", body, flags=re.MULTILINE)
    assert chunks[0] == "" and len(chunks) > 1, f"{where}: start with '$ misdp ...'"
    for chunk in chunks[1:]:
        command, _, expected = chunk.partition("\n")
        got = run_cli(command)
        if not doctest.OutputChecker().check_output(expected, got, FLAGS):
            pytest.fail(f"{where}: $ {command}\nexpected:\n{expected}\ngot:\n{got}")


def run_pycon(body: str, namespace: dict[str, Any], page: Path, line: int) -> None:
    test = doctest.DocTestParser().get_doctest(
        body, namespace, page.name, str(page), line
    )
    assert test.examples, f"{page.name}:{line + 1}: pycon block without '>>> ' lines"
    report: list[str] = []
    result = doctest.DocTestRunner(optionflags=FLAGS).run(
        test, out=report.append, clear_globs=False
    )
    if result.failed:
        pytest.fail("".join(report), pytrace=False)
    namespace.update(test.globs)  # DocTest runs on a copy; later blocks need its names


def run_page(page: Path) -> dict[str, Any]:
    """Run the page's blocks in order in one namespace, like one session."""
    text = page.read_text(encoding="utf-8")
    namespace: dict[str, Any] = {"__name__": "__main__"}
    for match in RUN_BLOCK.finditer(text):
        language, body = match.groups()
        line = text.count("\n", 0, match.start(2))  # 0-based line of the block body
        if language == "python":
            # pad with newlines so tracebacks show the line number in the page
            exec(compile("\n" * line + body, str(page), "exec"), namespace)
        elif language == "pycon":
            run_pycon(body, namespace, page, line)
        else:
            run_console(body, f"{page.name}:{line + 1}")
    return namespace


def run_page_checked(page: Path) -> None:
    """Run the page; a misdp warning that no block shows fails the test."""
    with warnings.catch_warnings(record=True) as caught:
        # record instead of "error": misdp commands in console blocks must print
        # warnings as a user sees them, and only the page's own filter counts
        warnings.simplefilter("always", ms.MisdpWarning)
        run_page(page)
    unexpected = [w.message for w in caught if issubclass(w.category, ms.MisdpWarning)]
    assert not unexpected, f"{page.name}: warnings no block shows: {unexpected}"


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_page_runs(page: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # the pages write CBF files
    run_page_checked(page)


WARNING_PAGE = """\
```python
from pathlib import Path

script = 'import misdp as ms\\nmodel = ms.Model("w")\\nmodel.add_var("x")\\n'
Path("w.py").write_text(script)
```

```console
$ misdp convert w.py
misdp: warning: Model 'w': no objective was set; ...
Wrote w.cbf
```
"""
SILENT_WARNING_PAGE = """\
```python
import misdp as ms

m = ms.Model("w")
m.add_var("x")
m.compile()
```
"""


def test_console_block_shows_warnings_as_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    page = tmp_path / "page.md"
    page.write_text(WARNING_PAGE, encoding="utf-8")
    run_page_checked(page)  # under a global "error" filter the CLI printed an error
    page.write_text(SILENT_WARNING_PAGE, encoding="utf-8")
    with pytest.raises(AssertionError, match="warnings no block shows"):
        run_page_checked(page)


FENCE = re.compile(r"^[ \t]*(?:```|~~~).*$", re.MULTILINE)
KNOWN_FENCES = {
    "```" + tag for tag in ("", "python", "pycon", "console", "bash", "text")
}


def check_fences(text: str) -> None:
    """Every code block starts at the line start and has a known language.

    Any other block (```py, ~~~pycon, indented in an admonition, no language)
    would be neither run nor reported.
    """
    fences = FENCE.findall(text)
    assert set(fences) <= KNOWN_FENCES, f"unknown fences: {set(fences) - KNOWN_FENCES}"
    # every block has an opening line with a language and a bare closing line
    assert fences.count("```") * 2 == len(fences), "a code block without a language"
    assert len(RUN_BLOCK.findall(text)) == sum(
        fence.removeprefix("```") in ("python", "pycon", "console") for fence in fences
    )


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_every_code_block_is_known(page: Path) -> None:
    check_fences(page.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "fence",
    ["```py", "```Python", "~~~pycon", "```", "    ```pycon", '```pycon title="x"'],
)
def test_unknown_fence_fails(fence: str) -> None:
    with pytest.raises(AssertionError):
        check_fences(f"{fence}\n>>> assert False\n```\n")


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_page_reads_on_github(page: Path) -> None:
    """The repository has no hosted site: no syntax that only MkDocs renders (#143)."""
    text = page.read_text(encoding="utf-8")
    # admonitions (!!!, ???) and snippet includes (-8<-), also indented
    assert not re.search(r"^[ \t]*(?:!!!|\?\?\?)|-8<-", text, re.MULTILINE)
    if page.name != "api.md":  # the API reference is built on the site only
        assert not re.search(r"^[ \t]*:::", text, re.MULTILINE)


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_installs_of_misdp_name_the_git_url(page: Path) -> None:
    """misdp is not on PyPI: a bare install would fetch a stranger's package (#143)."""
    for paragraph in page.read_text(encoding="utf-8").split("\n\n"):
        if "is not on PyPI" in paragraph:  # the warning names the bare form on purpose
            continue
        for command in re.findall(r"pip install[^`\n]*", paragraph):
            if re.search(r"\bmisdp\b", command):
                assert "@ git+https://github.com/tpse-tuda/MISDP.git" in command


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_pip_runs_as_python_m_pip(page: Path) -> None:
    """Windows Smart App Control can block the venv's pip.exe (#202).

    ``python -m``, ``python3 -m`` and ``py -m`` all pass; only ``pip install``
    on one line is checked.
    """
    text = page.read_text(encoding="utf-8")
    assert not re.search(r"(?<!-m )\bpip install\b", text)


def test_docstrings_use_no_sphinx_roles() -> None:
    """Without docs/hooks.py the site would show ``:meth:`` verbatim (#76)."""
    role = re.compile(r":[a-z]+(?::[a-z]+)?:`")  # :func:`, :py:class:`, :doc:`
    paths = [*(ROOT / "src").rglob("*.py"), *(ROOT / "tools").rglob("*.py")]
    found = [
        f"{path.relative_to(ROOT)}:{number}"
        for path in sorted(paths)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if role.search(line)
    ]
    assert found == []


def test_docstrings_in_src_have_no_rest_literal_blocks() -> None:
    """A reST ``text::`` would show its double colon on the site (#76)."""
    found = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(
                node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
            ):
                doc = ast.get_docstring(node) or ""
                if re.search(r"::$", doc, re.MULTILINE):
                    found.append(
                        f"{path.relative_to(ROOT)}: {getattr(node, 'name', '')}"
                    )
    assert found == []


def test_getting_started_shows_the_golden_file() -> None:
    text = (ROOT / "docs" / "getting-started.md").read_text(encoding="utf-8")
    golden = ROOT / "tests" / "fixtures" / "cbf" / "beispiel_a.cbf"
    assert f"```text\n{golden.read_text(encoding='utf-8')}```" in text


def test_tutorial_models_match_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    namespace = run_page(ROOT / "docs" / "tutorial.md")
    for name in ["stable_set", "beispiel_a", "max_cut"]:
        page_model = namespace[name]
        # with annotations: names and groups match too
        assert page_model.to_cbf() == REGISTRY[name].build().to_cbf(), name


def test_error_reference_covers_every_error() -> None:
    text = (ROOT / "docs" / "errors.md").read_text(encoding="utf-8")
    headings = set(re.findall(r"^### `(\w+)`$", text, re.MULTILINE))
    # raised only where code runs in a worker, which a later release adds
    later = {"ExecutionError", "ExecutionTimeoutError"}
    assert headings == set(misdp.errors.__all__) - later


def page_section(text: str, heading: str) -> str:
    """The text from ``heading`` up to the next heading of the same level."""
    start = text.index(heading + "\n")
    end = text.find("\n## ", start + len(heading))
    return text[start : end if end != -1 else len(text)]


def help_names(help_text: str) -> set[str]:
    """Options, positional arguments and subcommands that ``--help`` lists.

    Read from the entry lines (indent < 8), not from wrapped help text. Works with
    both help layouts: ``-o OUT, --output OUT`` (3.12) and ``-o, --output OUT`` (3.13).
    """
    names = set()
    for entry in re.findall(r"^ {2,7}(\S.*?)(?:  |$)", help_text, re.MULTILINE):
        names.update(re.findall(r"(?<![\w-])--?[A-Za-z][\w-]*", entry))
        if not entry.startswith("-"):
            names.add(entry.split()[0].strip("{}"))
    return names - {"-h", "--help"}


@pytest.mark.parametrize("command", ["check", "to-python", "to-latex", "convert"])
def test_cli_page_matches_help(command: str) -> None:
    section = page_section(
        (ROOT / "docs" / "cli.md").read_text(encoding="utf-8"), f"## `misdp {command}`"
    )
    documented = set(re.findall(r"`(--?[A-Za-z][\w-]*)", section))
    help_text = run_cli(f"misdp {command} --help")
    listed = help_names(help_text)
    options = {name for name in listed if name.startswith("-")}
    for name in listed:
        assert f"`{name}" in section, f"misdp {command}: {name} is not documented"
    assert documented - {"-h", "--help"} <= options, "page lists unknown options"
    # defaults and choices as --help states them (whitespace joined: help text wraps)
    flat = " ".join(help_text.split())
    for value in re.findall(r"default: ([^\s)]+)", flat):
        assert f"`{value}" in section, f"misdp {command}: default {value} missing"
    for choices in re.findall(r"\{.+?\}", flat):
        assert choices in section, f"misdp {command}: choices {choices} missing"
    # the synopsis is the usage line without [-h]; it shows metavars the table may not
    usage = " ".join(help_text.split("\n\n")[0].split()).replace(" [-h]", "")
    synopsis = usage.removeprefix("usage: ")
    assert f"```text\n{synopsis}\n```" in section, f"synopsis should be: {synopsis}"


def test_cli_page_lists_every_command() -> None:
    text = (ROOT / "docs" / "cli.md").read_text(encoding="utf-8")
    listed = help_names(run_cli("misdp --help")) - {"COMMAND", "--version"}
    documented = set(re.findall(r"^## `misdp ([\w-]+)`$", text, re.MULTILINE))
    assert documented == listed
