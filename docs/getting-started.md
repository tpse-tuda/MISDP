# Getting started

This page takes you from an empty folder to your first CBF file in about five minutes.

## Install

You need Python 3.12 or newer and [git](https://git-scm.com) (pip uses it to download
`misdp`). The package depends only on `numpy` and `scipy`; pip installs them for you.

Create a virtual environment and install the MISDP Modeling Framework (package `misdp`) from GitHub:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "misdp @ git+https://github.com/tpse-tuda/MISDP.git@v0.2.0"
```

On Windows, create the environment with `py -3.12 -m venv .venv` (or `-3.13`) and
activate it with `.venv\Scripts\activate` instead. Plain `py` takes the newest installed
Python, which may be newer than the versions the framework is tested with; `py -0p` lists the
installed ones. If PowerShell says that running scripts is disabled, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use the Command Prompt.
Inside the activated environment, `python` is the environment's Python on every system.
If Windows blocks the `pip` or `misdp` launchers in `.venv\Scripts` (Smart App Control
can), `python -m pip` and `python -m misdp` do the same.

The `@v0.2.0` at the end installs this release. Without it, pip installs the current
state of the `main` branch. If an older version is installed, pip keeps it; add
`--force-reinstall --no-deps` to the command to switch to this release.

With conda instead of venv, create a conda environment and install the framework into it
with pip (there is no conda package). Installing `numpy` and `scipy` with conda first lets
pip reuse them:

```bash
conda create -n misdp python=3.12 numpy scipy git
conda activate misdp
python -m pip install "misdp @ git+https://github.com/tpse-tuda/MISDP.git@v0.2.0"
```

Check that it worked:

```bash
python -c "import misdp; print(misdp.__version__)"
```

## Your first model

Here is a small problem with two integer variables and one linear matrix inequality (LMI):

```text
min   y1 + y2
s.t.  [ y1   1.5 ]
      [ 1.5  y2  ]  is positive semidefinite
      y1, y2 integer
```

The matrix is positive semidefinite exactly when `y1 >= 0`, `y2 >= 0` and
`y1 * y2 >= 2.25`. Without integrality the optimum is 3 at `y1 = y2 = 1.5`; with
integrality it is 4, for example at `y1 = 1, y2 = 3`.

Save this as `first_model.py` and run it with `python first_model.py`:

```python
import misdp as ms

m = ms.Model("example_a")
y1 = m.add_var("y1", vtype="integer")
y2 = m.add_var("y2", vtype="integer")
m.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0, name="lmi")
m.optimize(y1 + y2)

print(m.summary())
m.write("example_a.cbf")
```

Line by line:

- `ms.Model(...)` creates an empty model with a name.
- `add_var` creates a scalar variable. `vtype` is `"continuous"` (the default),
  `"integer"` or `"binary"`; `lb` and `ub` set bounds.
- `ms.matrix(...)` builds a symmetric matrix from variables and numbers, and `>> 0` says
  "is positive semidefinite". `m.add_constraint` adds the constraint to the model;
  `name="lmi"` names it in the summary and in the file.
- `m.optimize(...)` sets the objective. It minimizes by default; `sense="max"` maximizes.
- `m.summary()` returns an overview of the model as text; `m.write(...)` writes the CBF file.

## The CBF file

`example_a.cbf` is a plain text file in the
[Conic Benchmark Format](http://cblib.zib.de/doc/format2.pdf), version 2. It starts with a
few comment lines (`# misdp-...`) that store the names you chose; solvers ignore them. Here
is the rest, the problem itself:

```text
VER
2

OBJSENSE
MIN

VAR
2 1
F 2

INT
2
0
1

PSDCON
1
2

OBJACOORD
2
0 1.0
1 1.0

HCOORD
2
0 0 0 0 1.0
0 1 1 1 1.0

DCOORD
1
0 1 0 1.5
```

`VAR` declares two free variables, `INT` marks both as integer, `PSDCON` declares one
2×2 matrix constraint, `OBJACOORD` holds the objective, and `HCOORD` and `DCOORD` hold the
matrix entries. A `HCOORD` line `0 1 1 1 1.0` reads: PSD constraint 0, variable 1 (`y2`),
matrix entry (1, 1), coefficient 1.0. Only the lower triangle (row ≥ column) is stored.
The [Concepts](concepts.md) page explains the dual form behind this layout.

## Solve it

The framework does not solve problems; [SCIP-SDP](https://github.com/scipopt/SCIP-SDP) does,
and it is installed separately (see the build instructions in its repository). With
SCIP-SDP installed, run:

```bash
scipsdp -c "read example_a.cbf optimize display solution quit"
```

SCIP-SDP reports `optimal solution found` and `objective value: 4` (checked with SCIP-SDP 4.4.0).

## Read a file back

The framework also reads CBF files. Thanks to the comment lines, the model comes back with your
names, and you can turn it into Python code or LaTeX. Run this in the same folder, for
example as `read_back.py`:

```python
import misdp as ms

m2 = ms.Model.read("example_a.cbf")
print(m2.to_python())
print(m2.to_latex())
```

One thing does not come back by default: the LaTeX text of a constraint group
(`m.add_constraint(..., latex=...)`, see the [Tutorial](tutorial.md)). Someone else's file could
put any TeX there, so the framework drops it with a warning and writes each constraint out
instead. For a file you wrote yourself, such as the `stable_set.cbf` of the tutorial,
keep it with `ms.Model.read("stable_set.cbf", trust_latex=True)`.

## Next steps

- The [Tutorial](tutorial.md) builds three classic models step by step.
- [Concepts](concepts.md) explains what happens between your code and the file.
- The [Command line](cli.md) page covers the `misdp` command, which checks CBF files,
  turns them into Python code or LaTeX, and turns model scripts into CBF files.
- The [API reference](api.md) explains the everyday syntax, with the full parameter
  lists below it; in Python, `help(ms.Model)` shows the same text.
