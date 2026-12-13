"""SCIP-SDP's ``instances/readerrors/`` files (WP2 task 5 as changed by plan PR #39).

The files are copied unchanged into ``tests/fixtures/scipsdp/readerrors/`` (source and
license in the README there). Each must raise a ``CbfError``, except the three
``*infinit*`` files: values of 1e20 and above are infinite only to SCIP-SDP, so they are
valid CBF and must read. 11 files fail first on SCIP-SDP's rank-1 keywords, not on their
named mistake; ``test_cbf_reader.py`` covers those mistakes with misdp's own inputs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from misdp.errors import CbfError
from misdp.io.cbf_reader import read_cbf

READERRORS = Path(__file__).parent.parent / "fixtures" / "scipsdp" / "readerrors"
FILES = sorted(READERRORS.glob("*.cbf"))
assert len(FILES) == 20, f"expected the 20 SCIP-SDP readerrors files in {READERRORS}"
VALID = {p.name for p in READERRORS.glob("*infinit*.cbf")}
assert len(VALID) == 3, VALID


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_readerrors_file(path: Path) -> None:
    if path.name in VALID:
        read_cbf(path)
    else:
        with pytest.raises(CbfError):
            read_cbf(path)
