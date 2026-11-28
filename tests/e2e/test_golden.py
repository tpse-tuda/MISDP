"""End-to-end golden test (WP4 task 5, step 26): guards milestone M1 on every PR.

The two snippets of master section 5.4.1 (the slide example of section 1 and the
Beispiel A code), written exactly as there, must produce the golden files in
``tests/fixtures/cbf/`` byte for byte with ``to_cbf(annotate=False)``. On a
mismatch the test prints a line diff, not two long strings.
"""

from __future__ import annotations

import difflib
from pathlib import Path

import pytest

import misdp as ms

GOLDEN = Path(__file__).parent.parent / "fixtures" / "cbf"


def assert_same_text(
    actual: str, golden_name: str, source: str = "to_cbf(annotate=False)"
) -> None:
    """Fail with a unified line diff unless ``actual`` equals the golden file."""
    # newline="" keeps "\r\n" visible instead of translating it (W9)
    with (GOLDEN / golden_name).open(encoding="utf-8", newline="") as f:
        expected = f.read()
    if actual == expected:
        return
    # split on "\n" so a missing or extra final newline (W2) shows as an empty line,
    # and repr() makes "\r", tabs and trailing spaces visible
    diff = difflib.unified_diff(
        [repr(line) for line in expected.split("\n")],
        [repr(line) for line in actual.split("\n")],
        fromfile=f"tests/fixtures/cbf/{golden_name}",
        tofile=source,
        lineterm="",
    )
    pytest.fail("CBF output differs from the golden file:\n" + "\n".join(diff), False)


def test_slide_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # the snippet writes stable_set.cbf to the cwd
    # master section 1, verbatim
    import misdp as ms

    E = [(0, 1), (1, 2)]
    m = ms.Model("stable_set")
    X = m.add_matrix_var(3, vtype="binary", name="X")
    m.add_constraint(X >> 0, name="psd")
    m.add_constraint((X[u, v] == 0 for u, v in E), name="edge",
          latex=r"X_{uv} = 0 \quad \forall \{u,v\} \in E")  # fmt: skip
    m.optimize(ms.trace(X), sense="max")
    m.write("stable_set.cbf")

    assert_same_text(m.to_cbf(annotate=False), "stable_set_p3.cbf")
    # the file the snippet wrote: annotation lines before VER (W7, master 5.5), then the
    # same data
    with (tmp_path / "stable_set.cbf").open(encoding="utf-8", newline="") as f:
        written = f.read()
    head, sep, data = written.partition("VER\n")
    prefixes = ("# misdp-", "# misdp+ ")
    assert head and all(line.startswith(prefixes) for line in head.splitlines()), head
    assert_same_text(
        sep + data, "stable_set_p3.cbf", "stable_set.cbf after its annotations"
    )


def test_beispiel_a() -> None:
    # master section 5.4.1, verbatim
    m = ms.Model("beispiel_a")
    y1 = m.add_var("y1", vtype="integer")
    y2 = m.add_var("y2", vtype="integer")
    m.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0)
    m.optimize(y1 + y2)

    assert_same_text(m.to_cbf(annotate=False), "beispiel_a.cbf")


def test_mismatch_shows_a_line_diff() -> None:
    golden = (GOLDEN / "beispiel_a.cbf").read_text(encoding="utf-8")
    broken = golden.replace("0 1 0 1.5", "0 1 0 2.5") + "\n"
    with pytest.raises(pytest.fail.Exception) as info:
        assert_same_text(broken, "beispiel_a.cbf")
    message = str(info.value)
    assert "--- tests/fixtures/cbf/beispiel_a.cbf" in message
    assert "+++ to_cbf(annotate=False)" in message
    assert "-'0 1 0 1.5'\n+'0 1 0 2.5'" in message
    assert "+''" in message  # the extra final newline
    assert "'VER'" not in message  # unchanged lines far from a change are left out
