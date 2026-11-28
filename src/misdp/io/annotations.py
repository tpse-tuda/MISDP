"""Encode and decode the ``# misdp-`` annotation comments of a CBF file.

The annotation block sits before ``VER`` and records what CBF cannot express: the model
name, variable, row and PSD block names, vector and matrix variables, groups with their
LaTeX text, and which file rows are variable bounds (rule W4). CBF readers ignore it,
because every line is a comment (first byte ``#``, CBF specification section 2.5).

Each entry is one line ``# misdp-<key> <payload>``. A payload longer than
``_PART_BYTES`` UTF-8 bytes is split into parts of at most that size, never inside a
character and never so that a part ends in whitespace (editors trim it); the parts
after the first follow on ``# misdp+ <part>`` lines, which the decoder appends
verbatim. Counting bytes instead of characters keeps every line within the 509 bytes
of rule W8 even for names and LaTeX outside ASCII.

``FileRow`` and ``Annotations`` are internal to ``misdp.io`` and may change.
"""

# format of the comments: docs/plan/00-master.md, section 5.5
from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

from misdp.errors import MisdpWarning
from misdp.ir import Cone, Group, MatrixVarInfo, ProblemIR, Sense, VectorVarInfo

__all__ = ["Annotations", "FileRow", "decode", "encode"]

# warnings point at the first frame outside the misdp package, not at read_cbf (#227)
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ENTRY = "# misdp-"
_CONTINUATION = "# misdp+ "
_FORMAT_VERSION = "1"
# Master 5.5: parts of at most 400 UTF-8 bytes; the longest line is
# len("# misdp-matrix ") + 400 = 415 bytes, well within W8's 509.
_PART_BYTES = 400
# Master 5.2: the vector and matrix names and the string labels that Model.add_vars
# and Model.add_matrix_var accept (the rules of misdp.core.variables; a test compares
# them). No model compiles to anything else, so a file with it was not written from
# a model, and code generated from it would raise InvalidNameError (issue #148).
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")  # use fullmatch
_LABEL_FORBIDDEN = re.compile(r"[\s,\[\]]")


def _label_rejected(label: int | str) -> bool:
    """Return whether the model API rejects the vector or matrix label ``label``."""
    return isinstance(label, str) and (
        not label or bool(_LABEL_FORBIDDEN.search(label))
    )


def _rejected_containers(ir: ProblemIR) -> list[str]:
    """Return the names of the vectors and matrices of ``ir`` that no model allows.

    Only a hand-built ``ProblemIR`` has them; ``decode`` skips their entries.
    """
    infos: list[VectorVarInfo | MatrixVarInfo] = [*ir.vector_vars, *ir.matrix_vars]
    return [
        info.name
        for info in infos
        if not _NAME.fullmatch(info.name) or any(map(_label_rejected, info.labels))
    ]


@dataclass(frozen=True, slots=True)
class FileRow:
    """Origin of one row as written to the file (rule W4).

    Attributes
    ----------
    cone : {"L=", "L+", "L-"}
        Cone of the row.
    ir_row : int or None
        Index into ``ProblemIR.rows``, or None for a bound row.
    bound : {"lb", "ub"} or None
        Which bound a bound row encodes.
    var : int or None
        Variable index of a bound row.
    """

    cone: Cone
    ir_row: int | None = None
    bound: Literal["lb", "ub"] | None = None
    var: int | None = None


@dataclass(slots=True)
class Annotations:
    """What the annotation block of a file says; missing items stay empty.

    Row indices in ``row_names`` and ``bound_rows`` are file rows (after W4 grouping);
    ``groups`` use IR row indices, as in ``Group``.
    """

    name: str | None = None
    sense: Sense | None = None
    has_objective: bool | None = None
    var_names: dict[int, str] = field(default_factory=dict)
    vector_vars: list[VectorVarInfo] = field(default_factory=list)
    matrix_vars: list[MatrixVarInfo] = field(default_factory=list)
    row_names: dict[int, str] = field(default_factory=dict)
    bound_rows: dict[int, tuple[Literal["lb", "ub"], int]] = field(default_factory=dict)
    psd_names: dict[int, str] = field(default_factory=dict)
    groups: list[Group] = field(default_factory=list)


def _json(value: object) -> str:
    r"""Return ``value`` as one line of JSON; non-ASCII text stays readable UTF-8.

    A lone surrogate (e.g. from ``os.fsdecode``) cannot be written as UTF-8 (W9); it
    becomes the JSON escape ``\udXXX``, which ``json.loads`` turns back into it.
    Whitespace followed by more whitespace becomes a JSON escape (``\u0020`` for a
    space), so ``_split`` always finds a non-space to cut after. JSON writes only
    single spaces between tokens, so every such run is inside a string.
    """
    text = json.dumps(value, ensure_ascii=False)
    text = text.encode("utf-8", "backslashreplace").decode("utf-8")
    return "".join(
        f"\\u{ord(char):04x}"
        if char.isspace() and text[i + 1 : i + 2].isspace()
        else char
        for i, char in enumerate(text)
    )


def _split(payload: str) -> list[str]:
    """Split ``payload`` into parts of at most ``_PART_BYTES`` UTF-8 bytes.

    No part ends in whitespace: editors trim it (see ``.editorconfig``), which would
    change the joined text. Whitespace at a cut starts the next part instead; it is a
    single character, because ``_json`` leaves no whitespace runs.
    """
    parts: list[str] = []
    start = size = 0
    for index, char in enumerate(payload):
        char_size = len(char.encode("utf-8"))
        if size + char_size > _PART_BYTES:
            cut = index - 1 if payload[index - 1].isspace() else index
            parts.append(payload[start:cut])
            start, size = cut, len(payload[cut:index].encode("utf-8"))
        size += char_size
    parts.append(payload[start:])
    return parts


def encode(ir: ProblemIR, file_rows: list[FileRow]) -> list[str]:
    """Return the annotation lines for ``ir``, each starting with ``"# misdp"``.

    Parameters
    ----------
    ir : ProblemIR
        The problem being written.
    file_rows : list of FileRow
        The rows in file order, as the writer emits them.

    Returns
    -------
    list of str
        Lines without trailing newline; long payloads are split into
        ``# misdp+ `` continuation lines.

    Examples
    --------
    >>> from misdp.ir import ProblemIR, VarInfo
    >>> ir = ProblemIR("tiny", "MIN", (VarInfo("x", lb=1.0),), objective=((0, 1.0),))
    >>> for line in encode(ir, [FileRow("L+", bound="lb", var=0)]):
    ...     print(line)
    # misdp-cbf 1
    # misdp-model {"name": "tiny", "sense": "MIN", "has_objective": true}
    # misdp-var 0 "x"
    # misdp-row 0 {"bound": "lb", "var": 0}
    """
    model = {"name": ir.name, "sense": ir.sense, "has_objective": ir.has_objective}
    entries = [("cbf", _FORMAT_VERSION), ("model", _json(model))]
    entries += [("var", f"{j} {_json(var.name)}") for j, var in enumerate(ir.variables)]
    entries += [
        (
            "vector",
            _json({"name": v.name, "first_var": v.first_var, "labels": v.labels}),
        )
        for v in ir.vector_vars
    ]
    entries += [
        (
            "matrix",
            _json(
                {
                    "name": m.name,
                    "size": m.size,
                    "first_var": m.first_var,
                    "labels": m.labels,
                }
            ),
        )
        for m in ir.matrix_vars
    ]
    for i, row in enumerate(file_rows):
        if row.ir_row is not None:
            entries.append(("row", f"{i} {_json(ir.rows[row.ir_row].name)}"))
        else:
            entries.append(
                ("row", f"{i} {_json({'bound': row.bound, 'var': row.var})}")
            )
    entries += [("psd", f"{k} {_json(block.name)}") for k, block in enumerate(ir.psd)]
    entries += [
        (
            "group",
            _json({"name": g.name, "latex": g.latex, "rows": g.rows, "psd": g.psd}),
        )
        for g in ir.groups
    ]
    lines: list[str] = []
    for key, payload in entries:
        first, *rest = _split(payload)
        lines.append(f"{_ENTRY}{key} {first}")
        lines.extend(_CONTINUATION + part for part in rest)
    return lines


def _check[T](value: object, kind: type[T], what: str) -> T:
    """Return ``value`` if it is a ``kind`` (``bool`` is no ``int``); else raise."""
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise TypeError(f"{what} must be {kind.__name__}, found {value!r}")
    return value


def _index(value: object, what: str) -> int:
    """Return a JSON integer that is a valid index (not negative)."""
    index = _check(value, int, what)
    if index < 0:
        raise ValueError(f"{what} must not be negative, found {index}")
    return index


def _indices(value: object, what: str) -> tuple[int, ...]:
    """Return a JSON list of indices as a tuple."""
    return tuple(_index(item, what) for item in _check(value, list, what))


def _labels(value: object) -> tuple[int | str, ...]:
    """Return a JSON list of labels (``int`` or ``str``) as a tuple."""
    labels = _check(value, list, "labels")
    for label in labels:
        if isinstance(label, bool) or not isinstance(label, int | str):
            raise TypeError(f"labels must be int or str, found {label!r}")
        if _label_rejected(label):
            raise ValueError(
                f"label {label!r} is empty or holds a space, comma or bracket, "
                "which no model allows; its variables stay scalar variables"
            )
    return tuple(labels)


def _indexed(payload: str) -> tuple[int, Any]:
    """Split ``"<index> <json>"`` into the index and the decoded JSON value."""
    index, _, value = payload.partition(" ")
    if not index.isascii() or not index.isdigit():
        raise ValueError(f"expected an index, found {index!r}")
    return int(index), json.loads(value)


def _apply(result: Annotations, key: str, payload: str) -> None:
    """Store one decoded entry in ``result``; unknown keys are ignored."""
    if key == "model":
        model = _check(json.loads(payload), dict, "model")
        name = _check(model["name"], str, "name")
        sense = model["sense"]
        if sense not in ("MIN", "MAX"):
            raise ValueError(f"sense must be MIN or MAX, found {sense!r}")
        has_objective = _check(model["has_objective"], bool, "has_objective")
        result.name, result.sense, result.has_objective = name, sense, has_objective
    elif key in ("var", "psd"):
        index, value = _indexed(payload)
        names = result.var_names if key == "var" else result.psd_names
        names[index] = _check(value, str, "name")
    elif key == "row":
        index, value = _indexed(payload)
        if isinstance(value, str):
            result.row_names[index] = value
        else:
            marker = _check(value, dict, "row")
            bound = marker["bound"]
            if bound not in ("lb", "ub"):
                raise ValueError(f"bound must be 'lb' or 'ub', found {bound!r}")
            result.bound_rows[index] = (bound, _index(marker["var"], "var"))
    elif key in ("vector", "matrix", "group"):
        data = _check(json.loads(payload), dict, key)
        name = _check(data["name"], str, "name")
        if key != "group" and not _NAME.fullmatch(name):
            raise ValueError(
                f"name {name!r} is not a name a model allows (letters, digits and "
                "underscores, no digit first); its variables stay scalar variables"
            )
        if key == "vector":
            first = _index(data["first_var"], "first_var")
            labels = _labels(data["labels"])
            result.vector_vars.append(VectorVarInfo(name, first, labels))
        elif key == "matrix":
            size = _index(data["size"], "size")
            if size < 1:
                raise ValueError("size must be at least 1")
            first = _index(data["first_var"], "first_var")
            labels = _labels(data["labels"])
            result.matrix_vars.append(MatrixVarInfo(name, size, first, labels))
        else:
            latex = data["latex"]
            if latex is not None:
                _check(latex, str, "latex")
            rows, psd = _indices(data["rows"], "rows"), _indices(data["psd"], "psd")
            result.groups.append(Group(name, latex, rows, psd))


def decode(comment_lines: list[str]) -> Annotations:
    """Parse annotation lines; unknown ``misdp-`` keys and other comments are ignored.

    A ``# misdp+ `` line continues the payload of the entry on the line before it;
    after any other line it is ignored. An entry
    whose payload cannot be decoded is skipped with a ``MisdpWarning``; the
    CBF data stays valid without it. So is a ``misdp-vector`` or ``misdp-matrix``
    entry whose name or string label the model API rejects: its
    variables stay scalar variables with the names of their ``misdp-var`` entries.
    A ``misdp-cbf`` version other than 1 skips the whole block with one warning.

    Parameters
    ----------
    comment_lines : list of str
        Comment lines of a CBF file, without trailing newline.

    Returns
    -------
    Annotations
        What the lines say.
    """
    entries: list[tuple[str, str]] = []
    continues = False  # whether a "# misdp+ " line may continue the last entry
    for line in comment_lines:
        if line.startswith(_CONTINUATION):
            if continues:
                key, payload = entries[-1]
                entries[-1] = (key, payload + line[len(_CONTINUATION) :])
        elif line.startswith(_ENTRY):
            key, _, payload = line[len(_ENTRY) :].partition(" ")
            entries.append((key, payload))
            continues = True
        else:
            continues = False
    result = Annotations()
    versions = {payload for key, payload in entries if key == "cbf"}
    if versions - {_FORMAT_VERSION}:
        warnings.warn(
            f"CBF annotations: format version {', '.join(sorted(versions))} is not "
            "supported; "
            f"misdp reads version {_FORMAT_VERSION}. The annotations are ignored.",
            MisdpWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
        return result
    for key, payload in entries:
        try:
            _apply(result, key, payload)
        # RecursionError: json.loads of deeply nested input such as "[[[[..."
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            warnings.warn(
                f"CBF annotations: ignoring the malformed entry 'misdp-{key}': {exc}.",
                MisdpWarning,
                skip_file_prefixes=(_PACKAGE_DIR,),
            )
    return result
