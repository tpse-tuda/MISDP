<img src="docs/assets/misdp-logo.svg" alt="" width="72">

# MISDP Modeling Framework

> **Version 0.2.0.** The framework is under active development; a web interface follows in
> a later release.

The MISDP Modeling Framework (Python package `misdp`) is a library for modeling
mixed-integer semidefinite programs (MISDPs). Researchers write a model in Python almost as
it appears in a paper; the framework validates it and
writes a [CBF version 2](http://cblib.zib.de/doc/format2.pdf) file that the
[SCIP-SDP](https://github.com/scipopt/SCIP-SDP) solver reads directly. It also reads CBF
files back and turns them into Python code or LaTeX.

## Install

Requirements:

- Python 3.12 or newer, and git (pip uses it to install from GitHub).
- Runtime dependencies: `numpy` and `scipy`; pip installs them.
- Optional extras: `examples` (networkx, for graph input in the example collection),
  `dev` (tests and linters).

Install from GitHub into a virtual environment:

```bash
python3 -m venv .venv            # Python 3.12 or newer; Windows: py -3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install "misdp @ git+https://github.com/tpse-tuda/MISDP.git"
```

`misdp` is not on PyPI, so always keep the part after the `@`: a plain
`python -m pip install misdp` would look for a package of that name there.

## Example

The example from the project slides: a stable set model with a binary symmetric matrix
variable.

```python
import misdp as ms

m = ms.Model("stable_set")
X = m.add_matrix_var(3, vtype="binary", name="X")
m.add_constraint(X >> 0, name="psd")
m.add_constraint(X[0, 1] == 0)
m.add_constraint(X[1, 2] == 0)
m.optimize(ms.trace(X), sense="max")
m.write("stable_set.cbf")  # optimum 3
```

A second one with two integer variables and a 2x2 matrix:

```python
import misdp as ms

m = ms.Model("beispiel_a")
y1 = m.add_var("y1", vtype="integer")
y2 = m.add_var("y2", vtype="integer")
m.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0)  # 2x2 matrix is PSD
m.optimize(y1 + y2)
m.write("beispiel_a.cbf")  # optimum 4, e.g. y = (1, 3)
```

The scripts print nothing; they write the CBF files. Solve a file with SCIP-SDP:
`scipsdp -c "read beispiel_a.cbf optimize quit"`. The framework does not install SCIP-SDP.

`m.compile()` returns the canonical form of the model (a `ProblemIR`) that the writer reads,
and `m.to_cbf()` returns the file content as a string. `help(ms.Model)` shows the full API.

More examples are in `misdp.examples`: Beispiel A, stable set, Max-Cut, a dual LMI,
truss topology design, cardinality-constrained least squares and min-k partitioning, each
with its LaTeX formulation and known optimum.

## Read a file back

```python
import misdp as ms

m2 = ms.Model.read("beispiel_a.cbf")  # names come back from the comment lines
print(m2.to_python())  # Python code that builds the model
print(m2.to_latex())  # the LaTeX formulation
```

## Command line

Installing the framework also installs the `misdp` command:

```bash
misdp check beispiel_a.cbf        # read a CBF file and print a summary
misdp to-python beispiel_a.cbf    # Python code that builds the model
misdp to-latex beispiel_a.cbf     # LaTeX formulation
misdp convert model.py            # run a model script and write model.cbf
```

`misdp convert` and `misdp to-latex model.py` run the script like `python model.py`, without
a sandbox; only run files you trust.

## Documentation

The documentation is at [misdp.de](https://misdp.de). The pages in [`docs/`](docs/index.md)
can also be read here on GitHub: [getting started](docs/getting-started.md),
a [tutorial](docs/tutorial.md), [concepts](docs/concepts.md), the
[command line](docs/cli.md), the
[API reference](docs/api.md) with the everyday syntax and an
[error reference](docs/errors.md). The site adds the full parameter lists generated
from the docstrings; build it from a clone with `mkdocs serve` or
`mkdocs build --strict` (after `python -m pip install -e ".[dev]"`).

## Development setup

```bash
git clone https://github.com/tpse-tuda/MISDP.git
cd MISDP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

The checks: `pytest`, `pytest --doctest-modules src`, `ruff check .`,
`ruff format --check .`, `mypy` and `mkdocs build --strict`. Tests marked `scipsdp` run the examples through
SCIP-SDP; they skip unless the binary is on `PATH` or in the environment variable
`MISDP_SCIPSDP`.

## License

Apache License 2.0, see [LICENSE](LICENSE).
