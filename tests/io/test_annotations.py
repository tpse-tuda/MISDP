"""Tests of the annotation comments (WP2 task 2; master plan 5.5, rules W7 and W8)."""

from __future__ import annotations

import dataclasses
import json
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest

from misdp import Model
from misdp.errors import InvalidNameError, MisdpWarning
from misdp.export.codegen import to_python
from misdp.io.annotations import Annotations, FileRow, decode, encode
from misdp.io.cbf_reader import _parse_cbf, read_cbf
from misdp.io.cbf_writer import _file_rows, write_cbf_file, write_cbf_string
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
from tests.test_fixtures import from_ir, parse_cbf

CBF_DIR = Path(__file__).parents[1] / "fixtures" / "cbf"
MAX_LINE_BYTES = 509  # W8

# 2 000 characters of LaTeX: 1-, 2-, 3- and 4-byte UTF-8 characters, and quotes and
# backslashes that JSON escapes, so the split points fall everywhere
LATEX = (r"\sum_{j} X_{ij} \le 1 \quad \text{für alle } i \in V, ≥ ∀ 𝔼 " + '"q" ') * 40
LATEX = LATEX[:2000]


def _rich(latex: str | None = LATEX) -> ProblemIR:
    """An IR that uses every annotation key: names, vector, matrix, groups, bounds."""
    return ProblemIR(
        name="rich ü",
        sense="MAX",
        variables=(
            VarInfo("X[0,0]"),
            VarInfo("X[1,0]"),
            VarInfo("X[1,1]"),
            VarInfo("y[a]", integer=True, lb=0.0, ub=1.0),
            VarInfo("y[b]", lb=-2.0),
            VarInfo("zé", ub=5.0),
        ),
        objective=((3, 1.0),),
        rows=(
            LinearRow("eq", "L=", ((0, 1.0), (3, -1.0)), 1.0),
            LinearRow("cut[0]", "L+", ((4, 2.0),)),
            LinearRow("cut[1]", "L+", ((5, 1.0),), -0.5),
        ),
        psd=(PsdBlock("lmi", 2, ((0, 0, 0, 1.0), (1, 1, 0, 1.0), (2, 1, 1, 1.0))),),
        vector_vars=(VectorVarInfo("y", 3, ("a", "b")),),
        matrix_vars=(MatrixVarInfo("X", 2, 0, (0, 1)),),
        groups=(Group("cut", latex, (1, 2), ()), Group("psd", None, (), (0,))),
    )


IRS = [BEISPIEL_A, STABLE_SET_P3, _rich()]
IDS = ["beispiel_a", "stable_set_p3", "rich"]


def _origins(ir: ProblemIR) -> list[FileRow]:
    """The file rows in W4 order, exactly as the writer passes them to ``encode``."""
    return [row.origin for row in _file_rows(ir)]


def _expected(ir: ProblemIR) -> Annotations:
    """What ``decode`` must return for the annotations of ``ir``."""
    rows = _origins(ir)
    return Annotations(
        name=ir.name,
        sense=ir.sense,
        has_objective=ir.has_objective,
        var_names={j: var.name for j, var in enumerate(ir.variables)},
        vector_vars=list(ir.vector_vars),
        matrix_vars=list(ir.matrix_vars),
        row_names={
            i: ir.rows[r.ir_row].name
            for i, r in enumerate(rows)
            if r.ir_row is not None
        },
        bound_rows={
            i: (r.bound, r.var)
            for i, r in enumerate(rows)
            if r.bound is not None and r.var is not None
        },
        psd_names={k: block.name for k, block in enumerate(ir.psd)},
        groups=list(ir.groups),
    )


def _comments(text: str) -> list[str]:
    return [line for line in text.split("\n") if line.startswith("#")]


# -- encoder ------------------------------------------------------------------------


def test_encode_every_key() -> None:
    ir = _rich(latex="X_{uv} = 0")
    assert encode(ir, _origins(ir)) == [
        "# misdp-cbf 1",
        '# misdp-model {"name": "rich ü", "sense": "MAX", "has_objective": true}',
        '# misdp-var 0 "X[0,0]"',
        '# misdp-var 1 "X[1,0]"',
        '# misdp-var 2 "X[1,1]"',
        '# misdp-var 3 "y[a]"',
        '# misdp-var 4 "y[b]"',
        '# misdp-var 5 "zé"',
        '# misdp-vector {"name": "y", "first_var": 3, "labels": ["a", "b"]}',
        '# misdp-matrix {"name": "X", "size": 2, "first_var": 0, "labels": [0, 1]}',
        '# misdp-row 0 "eq"',
        '# misdp-row 1 "cut[0]"',
        '# misdp-row 2 "cut[1]"',
        '# misdp-row 3 {"bound": "lb", "var": 3}',
        '# misdp-row 4 {"bound": "lb", "var": 4}',
        '# misdp-row 5 {"bound": "ub", "var": 3}',
        '# misdp-row 6 {"bound": "ub", "var": 5}',
        '# misdp-psd 0 "lmi"',
        '# misdp-group {"name": "cut", "latex": "X_{uv} = 0", "rows": [1, 2], '
        '"psd": []}',
        '# misdp-group {"name": "psd", "latex": null, "rows": [], "psd": [0]}',
    ]


def test_names_need_no_escaping_beyond_json() -> None:
    # a newline, '#', quotes and a backslash in names stay inside one JSON string
    name = 'a\nb # "c" \\d'
    ir = ProblemIR(name, "MIN", (VarInfo(name),))
    lines = encode(ir, [])
    assert lines[2] == r'# misdp-var 0 "a\nb # \"c\" \\d"'
    assert decode(lines).var_names == {0: name}


@pytest.mark.parametrize(
    ("name", "count"),
    [
        ("a" * 396, 1),  # payload '0 "' + 396 + '"' is 400 bytes: one line
        ("a" * 397, 2),  # 401 bytes
        ("é" * 198, 1),  # 4 + 396 bytes
        ("é" * 199, 2),  # 402 bytes, although only 203 characters
        ("𝔼" * 99, 1),  # 3 + 396 + 1 = 400 bytes
        ("𝔼" * 100, 2),  # the first part ends after 399 bytes, not inside a character
        (" " * 500, 8),  # 499 spaces become '\u0020' (6 bytes), see below
    ],
)
def test_split_counts_utf8_bytes(name: str, count: int) -> None:
    ir = ProblemIR("m", "MIN", (VarInfo(name),))
    lines = encode(ir, [])[2:]
    assert len(lines) == count
    assert lines[0].startswith('# misdp-var 0 "')
    assert all(line.startswith("# misdp+ ") for line in lines[1:])
    parts = [lines[0].removeprefix("# misdp-var ")]
    parts += [line.removeprefix("# misdp+ ") for line in lines[1:]]
    assert all(len(part.encode("utf-8")) <= 400 for part in parts)
    assert decode(encode(ir, [])).var_names == {0: name}


@pytest.mark.parametrize(
    "ir",
    [
        _rich(),
        ProblemIR("m", "MIN", (VarInfo("a" * 396 + " b"),)),
        # whitespace runs longer than a part: master 5.5 (plan PR #39), review of #41
        ProblemIR("m", "MIN", (VarInfo(" " * 500),)),
        ProblemIR("m", "MIN", (VarInfo("　" * 300),)),
        _rich(latex="a" + " " * 500 + "b"),
    ],
)
def test_no_line_ends_in_whitespace(ir: ProblemIR) -> None:
    # editors trim trailing whitespace (.editorconfig); a split must survive that
    lines = encode(ir, _origins(ir))
    assert all(line == line.rstrip() for line in lines)
    assert decode([line.rstrip() for line in lines]) == _expected(ir)


def test_lone_surrogate_in_a_name_is_written_as_utf8(tmp_path: Path) -> None:
    name = "x\udcff"  # e.g. from os.fsdecode of an undecodable file name
    ir = ProblemIR(name, "MIN", (VarInfo(name),))
    path = write_cbf_file(ir, tmp_path / "m.cbf")
    lines = path.read_bytes().decode("utf-8").split("\n")
    assert '# misdp-var 0 "x\\udcff"' in lines
    assert decode(_comments("\n".join(lines))) == _expected(ir)


# -- round trip and the writer (W7, W8) -------------------------------------------


@pytest.mark.parametrize("ir", IRS, ids=IDS)
def test_round_trip(ir: ProblemIR) -> None:
    assert decode(encode(ir, _origins(ir))) == _expected(ir)


def test_2000_character_latex_round_trips_within_509_bytes() -> None:
    ir = _rich()
    assert len(LATEX) == 2000
    text = write_cbf_string(ir)
    lines = text.encode("utf-8").split(b"\n")
    assert max(len(line) for line in lines) <= MAX_LINE_BYTES
    assert sum(line.startswith(b"# misdp+ ") for line in lines) >= 6
    assert decode(_comments(text)).groups[0].latex == LATEX
    # the reader keeps it only on request (master 5.5, issue #97)
    assert read_cbf(text, trust_latex=True).groups[0].latex == LATEX


@pytest.mark.parametrize("ir", IRS, ids=IDS)
def test_annotated_file_is_valid_cbf(ir: ProblemIR) -> None:
    text = write_cbf_string(ir)
    block, ver, rest = text.partition("VER\n")
    assert all(line.startswith("# misdp") for line in block.split("\n")[:-1])  # W7
    assert ver + rest == write_cbf_string(ir, annotate=False)
    # the independent spec-based parser skips '#' lines (spec 2.5)
    assert parse_cbf(text) == from_ir(ir)


@pytest.mark.parametrize(
    ("filename", "ir"),
    [("beispiel_a.cbf", BEISPIEL_A), ("stable_set_p3.cbf", STABLE_SET_P3)],
)
def test_golden_files_with_annotations(filename: str, ir: ProblemIR) -> None:
    golden = (CBF_DIR / filename).read_text(encoding="utf-8")
    assert write_cbf_string(ir, annotate=False) == golden
    assert write_cbf_string(ir) == "\n".join(encode(ir, _origins(ir))) + "\n" + golden


@pytest.mark.parametrize("ir", IRS, ids=IDS)
def test_reader_parses_annotated_file(ir: ProblemIR) -> None:
    # the structural reader of step 15 (PR #38) keeps the comments for step 19
    parsed = _parse_cbf(write_cbf_string(ir))
    plain = _parse_cbf(write_cbf_string(ir, annotate=False))
    assert decode([text for _, text in parsed.comments]) == _expected(ir)
    assert plain.comments == []
    # the annotation block only shifts the line numbers that _Cone keeps
    assert [cone[:2] for cone in parsed.var + parsed.con] == [
        cone[:2] for cone in plain.var + plain.con
    ]
    parsed.var, parsed.con, parsed.comments = plain.var, plain.con, []
    assert parsed == plain


# -- decoder tolerance (master 5.5) -----------------------------------------------


def test_decoder_ignores_unknown_keys_and_other_comments() -> None:
    result = decode(
        [
            "# written by another tool",
            "# misdp-cbf 1",
            '# misdp-future {"x": 1}',
            "# misdp+ continues the unknown key and is ignored with it",
            '# misdp-var 0 "x',
            '# misdp+ 0"',
            "#misdp-var 1 \"no space after '#': not an annotation\"",
            "",
        ]
    )
    assert result.var_names == {0: "x0"}


def test_continuation_after_another_comment_is_ignored() -> None:
    lines = ['# misdp-var 0 "x"', "# a note", '# misdp+ "y"', "# misdp+ orphan"]
    assert decode(lines).var_names == {0: "x"}
    assert decode(["# misdp+ orphan at the start"]) == Annotations()


def test_no_annotations() -> None:
    assert decode([]) == Annotations()
    assert decode(["# just a comment"]) == Annotations()


@pytest.mark.parametrize(
    "line",
    [
        '# misdp-var x "name"',
        "# misdp-var 0 name",
        "# misdp-var 0 1",
        '# misdp-var -1 "x"',
        '# misdp-var ０ "x"',  # fullwidth digit zero: str.isdigit() accepts it
        "# misdp-var " + "9" * 5000 + ' "x"',  # int() refuses more than 4300 digits
        '# misdp-model {"name": "m", "sense": "max", "has_objective": true}',
        '# misdp-model {"name": "m", "sense": "MAX"}',
        '# misdp-row 0 {"bound": "lo", "var": 0}',
        '# misdp-row 0 {"bound": "lb", "var": true}',
        '# misdp-vector {"name": "y", "first_var": 0, "labels": [true]}',
        '# misdp-matrix {"name": "X", "size": "2", "first_var": 0, "labels": [0, 1]}',
        '# misdp-group {"name": "g", "latex": 1, "rows": [], "psd": []}',
        '# misdp-group {"name": "g", "latex": null, "rows": [-1], "psd": []}',
        "# misdp-group [1, 2]",
        "# misdp-var",
        "# misdp-group " + "[" * 100_000,
        '# misdp-row 0 {"bound": "lb", "var": -1}',
        '# misdp-vector {"name": "y", "first_var": -1, "labels": [0]}',
        '# misdp-matrix {"name": "X", "size": 0, "first_var": 0, "labels": []}',
    ],
)
def test_malformed_entry_is_skipped_with_a_warning(line: str) -> None:
    with pytest.warns(MisdpWarning, match="ignoring the malformed entry 'misdp-"):
        result = decode(["# misdp-cbf 1", line, '# misdp-psd 0 "kept"'])
    assert result == Annotations(psd_names={0: "kept"})


def test_unknown_format_version_ignores_the_block() -> None:
    with pytest.warns(MisdpWarning, match="format version 2 is not supported"):
        result = decode(["# misdp-cbf 2", '# misdp-var 0 "x"'])
    assert result == Annotations()


@pytest.mark.parametrize(
    ("head", "match"),
    [
        ("# misdp-cbf 1\n# misdp-var 0 oops\n", "ignoring the malformed entry"),
        ("# misdp-cbf 2\n", "format version 2 is not supported"),
    ],
)
def test_reader_annotation_warnings_point_at_the_caller(
    tmp_path: Path, head: str, match: str
) -> None:
    # stacklevel=2 pointed at read_cbf inside misdp; stacklevel=3 would still miss
    # Model.read, one frame deeper (#227)
    text = head + "VER\n2\n\nOBJSENSE\nMIN\n\nVAR\n1 1\nF 1\n\nOBJACOORD\n1\n0 1.0\n"
    with pytest.warns(MisdpWarning, match=match) as direct:
        read_cbf(text)
    path = tmp_path / "a.cbf"
    path.write_text(text, encoding="utf-8")
    with pytest.warns(MisdpWarning, match=match) as via_model:
        Model.read(path)
    assert [w.filename for w in [*direct, *via_model]] == [__file__, __file__]


# -- names the model rejects (issue #148 item 1) --------------------------------------

# (name, the model accepts it): master 5.2 allows ^[A-Za-z_][A-Za-z0-9_]*$
NAMES = [
    ("X", True),
    ("_x1", True),
    ("x_1", True),  # "_" after the first character
    ("class", True),  # a Python keyword is a valid name; the code generator renames
    ('a"b', False),
    ('__import__("os").system("id")', False),
    ("<img src=x onerror=alert(1)>", False),
    (r"\input{/etc/passwd}", False),
    ("1y", False),
    ("a b", False),
    ("é", False),  # a Python identifier, but not ASCII
    ("\u212a", False),  # Kelvin sign: [A-Za-z] matches it under re.IGNORECASE
    ("x\n", False),  # "$" would match before a final line feed, fullmatch does not
    ("", False),
]
# (label, the model accepts it): not empty, no whitespace, comma or bracket
LABELS: list[tuple[int | str, bool]] = [
    (0, True),
    ("a", True),
    ('a"b', True),
    ("é", True),
    ("a b", False),
    ("a\tb", False),
    # Unicode whitespace: \s in both rules matches it; re.ASCII on one side would not
    ("a\xa0b", False),  # no-break space
    ("a\u2003b", False),  # em space
    ("a\u3000b", False),  # ideographic space
    ("p,q", False),
    ("a[b", False),
    ("a]b", False),
    ("", False),
]


def _containers(name: str = "X", label: int | str = 0) -> ProblemIR:
    """A matrix ``name`` with labels ``(1, label)`` and a vector ``y``, both in use."""
    labels = (1, label)
    entries = [
        f"{name}[{labels[i]},{labels[j]}]" for i in range(2) for j in range(i + 1)
    ]
    return ProblemIR(
        "m",
        "MIN",
        tuple(VarInfo(n) for n in [*entries, "y[0]", "y[1]"]),
        objective=((0, 1.0), (3, 1.0)),
        psd=(PsdBlock("lmi", 2, ((0, 0, 0, 1.0), (1, 1, 0, 1.0), (2, 1, 1, 1.0))),),
        vector_vars=(VectorVarInfo("y", 3, (0, 1)),),
        matrix_vars=(MatrixVarInfo(name, 2, 0, labels),),
    )


def _model_accepts(name: str, label: int | str) -> bool:
    try:
        Model().add_matrix_var([label, 1], name)
        Model().add_vars([label, 1], name)
    except InvalidNameError:
        return False
    return True


@pytest.mark.parametrize(("name", "accepted"), NAMES)
def test_reader_and_model_agree_on_container_names(name: str, accepted: bool) -> None:
    assert _model_accepts(name, 0) is accepted
    for key, rest in (
        ("matrix", '"size": 2, "labels": [0, 1]'),
        ("vector", '"labels": [0, 1]'),
    ):
        line = f'# misdp-{key} {{"name": {json.dumps(name)}, "first_var": 0, {rest}}}'
        if accepted:
            result = decode([line])
        else:
            with pytest.warns(MisdpWarning, match=f"malformed entry 'misdp-{key}'"):
                result = decode([line])
        assert bool(result.matrix_vars or result.vector_vars) is accepted


@pytest.mark.parametrize(("label", "accepted"), LABELS)
def test_reader_and_model_agree_on_labels(label: int | str, accepted: bool) -> None:
    assert _model_accepts("X", label) is accepted
    labels = json.dumps([label, 1])
    for key, rest in (("matrix", '"size": 2, '), ("vector", "")):
        line = (
            f'# misdp-{key} {{"name": "X", "first_var": 0, {rest}"labels": {labels}}}'
        )
        if accepted:
            result = decode([line])
        else:
            with pytest.warns(MisdpWarning, match=f"malformed entry 'misdp-{key}'"):
                result = decode([line])
        assert bool(result.matrix_vars or result.vector_vars) is accepted


@pytest.mark.parametrize(
    "ir",
    [_containers(name=name) for name, accepted in NAMES if not accepted]
    + [_containers(label=label) for label, accepted in LABELS if not accepted],
)
def test_code_of_a_file_with_rejected_names_runs(ir: ProblemIR) -> None:
    # "Open in editor" on the import page: before, this code raised InvalidNameError
    with pytest.warns(MisdpWarning, match="no model allows"):
        text = write_cbf_string(ir)
    with pytest.warns(MisdpWarning, match="malformed entry 'misdp-matrix'"):
        result = read_cbf(text)
    assert result.matrix_vars == ()
    assert result.vector_vars == ir.vector_vars  # the entry next to it is kept
    assert result.variables == ir.variables  # as scalar variables, names unchanged
    assert result.psd == ir.psd
    exec(to_python(result), {})


# -- the writer warns about them (issue #156) -----------------------------------------

_REJECTED = [(name, 0) for name, accepted in NAMES if not accepted] + [
    ("X", label) for label, accepted in LABELS if not accepted
]
_ACCEPTED = [(name, 0) for name, accepted in NAMES if accepted] + [
    ("X", label) for label, accepted in LABELS if accepted
]


def _vector(name: str = "v", label: int | str = 0) -> ProblemIR:
    """A vector ``name`` with labels ``(label, 1)``, alone.

    ``label`` comes first here and second in :func:`_containers`, so a check of only
    the first or only the last label fails one of them.
    """
    labels = (label, 1)
    return ProblemIR(
        "m",
        "MIN",
        tuple(VarInfo(f"{name}[{x}]") for x in labels),
        vector_vars=(VectorVarInfo(name, 0, labels),),
    )


@pytest.mark.parametrize("build", [_containers, _vector], ids=["matrix", "vector"])
@pytest.mark.parametrize(("name", "label"), _REJECTED)
def test_writer_warns_once_for_names_the_model_rejects(
    build: Callable[[str, int | str], ProblemIR], name: str, label: int | str
) -> None:
    ir = build(name, label)
    with pytest.warns(MisdpWarning) as record:
        write_cbf_string(ir)
    assert len(record) == 1
    message = str(record[0].message)
    assert message.startswith(
        f"Model 'm': 1 vector or matrix variable ({name!r}) has a name or string "
        "label that no model allows."
    )
    assert "'y'" not in message  # the valid vector next to it is not named
    assert record[0].filename == __file__  # points at the caller, not at misdp
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_cbf_string(ir, annotate=False)  # no container names in the file


@pytest.mark.parametrize("build", [_containers, _vector], ids=["matrix", "vector"])
@pytest.mark.parametrize(("name", "label"), _ACCEPTED)
def test_writer_is_silent_for_names_the_model_accepts(
    build: Callable[[str, int | str], ProblemIR], name: str, label: int | str
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_cbf_string(build(name, label))


@pytest.mark.parametrize(
    ("vectors", "shown"),
    [
        (2, "3 vector or matrix variables ('v 0', 'v 1', 'a b') have"),
        (3, "4 vector or matrix variables ('v 0', 'v 1', 'v 2', ...) have"),
        (4, "5 vector or matrix variables ('v 0', 'v 1', 'v 2', ...) have"),
    ],
)
def test_writer_warning_counts_and_shows_the_first_three(
    vectors: int, shown: str
) -> None:
    ir = _containers("a b")
    first = len(ir.variables)
    ir = dataclasses.replace(
        ir,
        variables=(*ir.variables, *(VarInfo(f"v {k}[{k}]") for k in range(vectors))),
        vector_vars=(
            *ir.vector_vars,
            *(VectorVarInfo(f"v {k}", first + k, (k,)) for k in range(vectors)),
        ),
    )
    with pytest.warns(MisdpWarning) as record:
        write_cbf_string(ir)
    assert [str(w.message) for w in record] == [
        f"Model 'm': {shown} a name or string label that no model allows. The file "
        "is written, but read_cbf skips their misdp-vector and misdp-matrix "
        "annotations and reads their variables as scalar variables."
    ]


def test_write_cbf_file_warns_at_the_callers_line(tmp_path: Path) -> None:
    with pytest.warns(MisdpWarning, match="no model allows") as record:
        write_cbf_file(_vector("a b"), tmp_path / "v.cbf")
    assert [w.filename for w in record] == [__file__]


def test_the_name_and_label_rules_are_the_models() -> None:
    # the writer warning and the reader's skip rely on these copies (#152, #156)
    from misdp.core import variables
    from misdp.io import annotations

    for ours, models in [
        (annotations._NAME, variables._NAME_RE),
        (annotations._LABEL_FORBIDDEN, variables._LABEL_FORBIDDEN),
    ]:
        assert (ours.pattern, ours.flags) == (models.pattern, models.flags)
