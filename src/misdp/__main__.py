"""``python -m misdp``: the ``misdp`` command, without its launcher."""

from misdp.cli import main

if (
    __name__ == "__main__"
):  # importing it, as pytest --doctest-modules does, runs nothing
    raise SystemExit(main())
