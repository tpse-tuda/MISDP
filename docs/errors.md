# Error reference

This page lists every exception and warning of the MISDP Modeling Framework, with a short example that
triggers it and what to do about it. All of them are available as `ms.<Name>` and in
`misdp.errors`.

- Every error on this page is a subclass of [`MisdpError`](#misdperror), so one
  `except ms.MisdpError` catches all of them, operator mistakes such as `y * y`
  included (see [below](#misdperror)).
- Every warning is a subclass of [`MisdpWarning`](#misdpwarning).
- Messages follow the pattern `<Kind> '<name>': <what is wrong>.`, often followed by a hint
  that says how to fix it.

The examples are Python sessions. They start with:

```pycon
>>> import warnings
>>> import misdp as ms
```

Most errors are raised as soon as you write the faulty line. Some are raised only when the
model is compiled, which `compile()`, `to_cbf()`, `write()`, `to_latex()` and
`to_python()` all do first. The entries say which.

## Catching errors

### `MisdpError`

The base class of all errors. Besides the message, every error has three attributes:

- `message`: the message without the hint;
- `element`: the name of the variable, constraint or model the error is about (or
  `None`);
- `hint`: how to fix it (or `None`).

```pycon
>>> m = ms.Model("demo")
>>> try:
...     m.add_var("y", vtype="int")
... except ms.MisdpError as err:
...     print(type(err).__name__, "|", err.element, "|", err.hint)
InvalidVTypeError | y | Use 'continuous', 'integer' or 'binary'.
```

**What to do:** catch `ms.MisdpError` where your program can recover from any framework
error, for example to report it and go on with the next model. Catch a subclass when only
that problem is expected.

Operator mistakes raise a `MisdpError` too: products of variables, divisions by variables
and powers with variables give a `NonlinearExpressionError` (`y * y`, `X @ X`, `2 / x`,
`y ** 2`), shapes that do not fit give a `DimensionError` (`X + y`, `y >= np.ones(3)`,
`x >> 0`), and operators the framework does not support give an `UnsupportedConstruct` (`2 * y`
on a vector variable, `x < 1`, `x // 2`, `abs(x)`, `x + 1j`, and `&`, `|`, `~` or
arithmetic on constraints, such as `(x <= 1) | (x >= 3)`). Python's own `TypeError`
remains for operands of other types, such as `x + "a"`, `x + None`, `x + True` and
`x + Decimal(1)`.

```pycon
>>> m = ms.Model("demo")
>>> y = m.add_vars(2, "y")
>>> try:
...     y * y
... except ms.MisdpError as err:
...     print(type(err).__name__, "|", err.element)
NonlinearExpressionError | y * y
```

## Modeling errors

These come from building a model with the Python API.

### `ModelingError`

The base class of all errors in this section, so `except ms.ModelingError` catches each
of them. The framework raises plain `ModelingError` only when it looks for the model
in a script, as [`misdp convert`](cli.md#misdp-convert) and `misdp to-latex FILE.py` do,
and finds no top-level `Model`, or several and none named `model`:

```python
from pathlib import Path

Path("two_models.py").write_text(
    'import misdp as ms\n\nm1 = ms.Model("a")\nm2 = ms.Model("b")\n'
)
```

```console
$ misdp convert two_models.py
misdp: error: The code defines 2 models ('m1', 'm2') and none is named 'model'. Assign the model to a variable named 'model', e.g. model = ms.Model(...).
```

**What to do:** assign the model you want to export to a top-level variable named
`model`. A model kept only inside a list, a dict or a function is not found.

### `DimensionError`

Sizes or shapes do not fit together, most often a matrix expression combined with a
matrix of another size.

```pycon
>>> import numpy as np
>>> m = ms.Model("demo")
>>> X = m.add_matrix_var(2, "X")
>>> _ = m.add_constraint(X >> np.eye(3))
Traceback (most recent call last):
...
misdp.errors.DimensionError: PSD constraint 'X >> 3x3 array': sizes differ (2x2 and 3x3).
```

**What to do:** make both sides the same `n x n` size, here `np.eye(2)`. To compare a
matrix with a scalar `x`, write `x * np.eye(n)`; only the number `0` stands for the zero
matrix. Other triggers: comparing matrices with `==`, `<=` or `>=` (use `>>` or `<<`), a
matrix or vector as objective (reduce it with `ms.trace`, `ms.inner` or `y.sum()`), and
`ms.matrix` with rows that do not form a square.

### `NonSymmetricMatrixError`

A numeric array in a matrix expression or PSD constraint, or the entries passed to
`ms.matrix`, are not symmetric.

```pycon
>>> import numpy as np
>>> m = ms.Model("demo")
>>> X = m.add_matrix_var(2, "X")
>>> A = np.array([[1.0, 2.0], [0.0, 1.0]])
>>> _ = m.add_constraint(X >> A)
Traceback (most recent call last):
...
misdp.errors.NonSymmetricMatrixError: PSD constraint 'X >> 2x2 array': the array is not symmetric; the largest asymmetry is at position (0, 1): 2 against 0 at (1, 0). ...
```

**What to do:** pass a symmetric matrix. If the difference is rounding noise, or you meant
the symmetric part, use `(A + A.T) / 2`. With `ms.matrix`, write the same expression at
`[i][j]` and `[j][i]`. Entries may differ by at most `1e-9 * max(1, max |A|)`.

### `NonlinearExpressionError`

An operation would make the model nonlinear: a product of two expressions that both
contain variables (`x * y`), a division by an expression with variables (`2 / x`), or a
power with a variable on either side (`x ** 2`, `2 ** x`). It is raised when the
expression is built. The only power the framework accepts is `** 1`: of a variable or scalar
expression it gives a scalar expression, of a matrix variable or matrix expression
(`X ** 1`) a matrix expression. A vector variable supports no operators except `@`, so
`v ** 1` raises the [`UnsupportedConstruct`](#unsupportedconstruct) that names that.
Other powers without variables, such as `(x - x + 2) ** 2` where the variables cancel,
raise an [`UnsupportedConstruct`](#unsupportedconstruct) instead; compute such powers
with plain numbers.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var(name="x")
>>> y = m.add_var(name="y")
>>> m.optimize(x * y)
Traceback (most recent call last):
...
misdp.errors.NonlinearExpressionError: Expression 'x * y': nonlinear expressions are not supported. Multiply and divide expressions only by numbers. ...
```

**What to do:** multiply and divide expressions only by numbers. A product of variables
needs an extra variable and linearization constraints (for binaries, McCormick
inequalities). A square such as `t >= x**2` can often be written as a PSD constraint:
`m.add_constraint(ms.matrix([[t, x], [x, 1]]) >> 0)`.

### `InvalidBoundsError`

The bounds of a variable leave no valid value, most often a lower bound above the upper
bound.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x", lb=5, ub=1)
Traceback (most recent call last):
...
misdp.errors.InvalidBoundsError: Variable 'x': lower bound 5 is greater than upper bound 1.
```

**What to do:** check the order of `lb` and `ub`. For a variable without a bound, leave
`lb` or `ub` out or pass `-math.inf` or `math.inf`. Also raised for a bound that is not a
number, binary bounds outside [0, 1], and integer bounds with no integer between them.

### `InvalidVTypeError`

`vtype` is not exactly one of `"continuous"`, `"integer"` or `"binary"`.

```pycon
>>> m = ms.Model("demo")
>>> y = m.add_var("y", vtype="int")
Traceback (most recent call last):
...
misdp.errors.InvalidVTypeError: Variable 'y': invalid variable type 'int'. Use 'continuous', 'integer' or 'binary'.
```

**What to do:** spell the type out in lower case. Short forms such as `"int"` and Python
types such as `int` are not accepted.

### `DuplicateNameError`

A name is already used in the model, or a label list contains the same label twice.
Variables share one set of names; constraints and groups share another.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x")
>>> x2 = m.add_var("x", vtype="integer")
Traceback (most recent call last):
...
misdp.errors.DuplicateNameError: Variable 'x': the name is already used by a variable. Choose a different name.
```

**What to do:** give every variable its own name, or leave the name out and let the framework
choose one. To change a variable you already have, keep it and call `m.set_vtype(x,
"integer")` or `m.set_bounds(...)` instead of adding it again.

### `InvalidNameError`

A name is not an ASCII identifier (letters `A-Z` and `a-z`, digits and underscores, not
starting with a digit; umlauts such as `ä` or `ß` are not allowed),
a name is not a `str` at all (also the name of a `Model`, such as `ms.Model(1)`),
or a label of a vector or matrix variable is not a valid label.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x[1]")
Traceback (most recent call last):
...
misdp.errors.InvalidNameError: Variable 'x[1]': invalid name. Names must start with an ASCII letter (A-Z, a-z) or underscore and contain only ASCII letters, digits and underscores.
```

**What to do:** use an identifier such as `x_1`. For indexed variables, create one vector or
matrix variable, `x = m.add_vars(3, "x")`, and index it (`x[1]`) instead of building
names like `"x[1]"` yourself.

### `IndexOutOfRangeError`

An index or label of a vector or matrix variable does not exist.

```pycon
>>> m = ms.Model("demo")
>>> y = m.add_vars(3, "y")
>>> y[3]
Traceback (most recent call last):
...
misdp.errors.IndexOutOfRangeError: Vector variable 'y': index 3 is out of range for size 3. Valid labels: 0, 1, 2.
```

**What to do:** use one of the labels in the message. A size `n` gives the labels `0` to
`n - 1`; a variable created with a list of labels accepts exactly those.

### `ModelMismatchError`

Objects from two different models are combined, for example a constraint built from the
variables of one model is added to another.

```pycon
>>> m1 = ms.Model("first")
>>> m2 = ms.Model("second")
>>> x = m1.add_var("x")
>>> _ = m2.add_constraint(x >= 1)
Traceback (most recent call last):
...
misdp.errors.ModelMismatchError: Model 'second': the constraint uses variables of model 'first'. Add each constraint to the model whose variables it uses.
```

**What to do:** build each expression, constraint and objective only from variables of the
model you add it to. A common cause in notebooks: the model was created again, but old
variables from an earlier cell are still in use. Create the variables again too.

### `InfeasibleConstantConstraintError`

A linear constraint has no variables left (all coefficients are zero or cancel) and is
false. It is raised when the model is compiled, not when the constraint is added. The
message shows the constraint moved to the form `<constant> <sense> 0`.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x")
>>> _ = m.add_constraint(0 * x >= 1, "c")
>>> m.compile()
Traceback (most recent call last):
...
misdp.errors.InfeasibleConstantConstraintError: Constraint 'c': the constraint has no variables and is false (-1 >= 0). ...
```

**What to do:** check the data that builds this constraint; often its coefficients are all
zero by mistake. As written, the model is infeasible, so fix the constraint or drop it. A
constant constraint that is true is dropped with a
[`TrivialConstraintWarning`](#trivialconstraintwarning).

### `ChainedComparisonError`

Python asked a constraint for a truth value. This happens with a chained comparison such
as `0 <= x <= 1`, and when a constraint is used in `if`, `and`, `or` or `not`.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x")
>>> _ = m.add_constraint(0 <= x <= 1)
Traceback (most recent call last):
...
misdp.errors.ChainedComparisonError: Constraint 'x >= 0': a constraint has no truth value; this happens with a chained comparison such as 0 <= x <= 1 or ...
```

**What to do:** write the two sides as bounds, `m.add_var("x", lb=0, ub=1)` when you create
the variable or `m.set_bounds(x, lb=0, ub=1)` for an existing one, or as two constraints,
`m.add_constraint([x >= 0, x <= 1])`.

### `NonFiniteCoefficientError`

An `inf` or `nan` reached an expression, a coefficient array or the objective, a NaN
bound was given, an expression was divided by zero, or a coefficient overflowed to `inf`.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var(name="x")
>>> cost = float("nan")  # e.g. a missing value in a data file
>>> m.optimize(cost * x)
Traceback (most recent call last):
...
misdp.errors.NonFiniteCoefficientError: Number 'nan': expressions accept only finite numbers. Check the data for inf or nan values.
```

**What to do:** clean the input data before you build the model: fill in or drop missing
values and remove infinite ones (`np.isfinite` finds them). Infinite bounds are allowed;
a bound must not be NaN. Rescale data that overflows.

### `EmptyModelError`

The model has no variables. It is raised when the model is compiled.

```pycon
>>> m = ms.Model("demo")
>>> m.compile()
Traceback (most recent call last):
...
misdp.errors.EmptyModelError: Model 'demo': the model has no variables. Add variables with add_var, add_vars or add_matrix_var.
```

**What to do:** add at least one variable. In a script, check that the code creating the
variables runs at all, for example that a loop does not run over empty data.

### `UnsupportedConstruct`

Valid Python that has no meaning in an MISDP, most often a `!=` constraint. Other
triggers: an operator the framework does not support (see [`MisdpError`](#misdperror)), such as
`x < 1` or `(x - x + 2) ** 2`, `add_constraint()` given something that is not a
constraint, a constraint as objective, a `sense` other than `"min"` or `"max"`, or an
argument of the wrong type.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var(name="x", vtype="integer")
>>> m.add_constraint(x != 3)
Traceback (most recent call last):
...
misdp.errors.UnsupportedConstruct: Expression 'x': '!=' constraints are not supported. Use ==, <= or >=. For an integer variable, x != a can be written with a binary variable and two inequalities.
```

**What to do:** follow the hint in the message. Use `==`, `<=` or `>=` constraints, give
`add_constraint()` only constraints, and pass `optimize` a scalar linear expression.

A different cause: the file would be larger than `ms.read_cbf` reads. `ms.write_cbf`,
`to_cbf()` and `write()` refuse a file with more than `10**6` variables, more than
`10**6` constraint rows (bound rows included), or more than `10**6` lower-triangle
entries of all PSD blocks together, so the framework never writes a file it cannot read back.
As far as PSD entries go, a single block of size at most 1413 fits (a larger one is
already an [`IRValidationError`](#irvalidationerror), I9), but two blocks of size 1000 do
not:

```text
misdp.errors.UnsupportedConstruct: Model 'big': the file would hold 1001000 PSD block entries (PSDCON), more than read_cbf reads (1000000). misdp writes no file that it cannot read back; make the model smaller.
```

**What to do:** make the model smaller.

## Reading CBF files

These come from `ms.read_cbf` and from commands that read files, such as
[`misdp check`](cli.md#misdp-check).

### `CbfError`

The base class of both errors below. Both have the attributes `line_number` (1-based) and
`line` (the text of that line). `str(err)` starts with `line <n>: `; the attribute
`message` holds the text without that prefix.

**What to do:** catch `ms.CbfError` to handle any file that the framework cannot read, whether
it is broken or uses a feature it does not support.

### `CbfParseError`

The file is not valid CBF: for example a count that does not match what follows, a
misspelled or lower-case keyword, a missing `VER`, keywords in the wrong order, or a
number that is not a number.

```pycon
>>> _ = open("bad.cbf", "w").write("VER\n3\nOBJSENSE\nMIN\nVAR\n2 1\nF 1\n")
>>> ms.read_cbf("bad.cbf")
Traceback (most recent call last):
...
misdp.errors.CbfParseError: line 6: Keyword 'VAR': the header announces 2 variables, but the cones hold 1.
```

**What to do:** open the file at the line in the message and correct it there, using the
hint and the [CBF specification](http://cblib.zib.de/doc/format2.pdf). If a program wrote
the file, fix that program rather than the file. Note: `read_cbf` treats a string as a
file name only if the file exists or the name ends in `.cbf`; any other string is parsed
as CBF text. So a mistyped path without the `.cbf` ending gives a `CbfParseError`, while a
missing file whose name ends in `.cbf` raises Python's `FileNotFoundError`, which is not a
`CbfError`.

### `CbfUnsupportedError`

The file is valid CBF but uses a feature that the framework cannot represent: most often a cone
other than `F`, `L+`, `L-` and `L=` (such as the second-order cone `Q`), but also power
cones, SCIP-SDP's rank-1 keywords and `VER` above 3.

```pycon
>>> _ = open("soc.cbf", "w").write("VER\n3\nOBJSENSE\nMIN\nVAR\n3 1\nQ 3\n")
>>> ms.read_cbf("soc.cbf")
Traceback (most recent call last):
...
misdp.errors.CbfUnsupportedError: line 7: Keyword 'VAR': cone 'Q' is not supported; misdp reads only the cones F, L+, L- and L=.
```

**What to do:** the file itself is fine. Write the problem with linear and PSD constraints
only (a second-order cone, for example, becomes a PSD block through its Schur complement),
or use a tool that supports the feature.

## The problem data (IR)

### `IRValidationError`

A [`ProblemIR`](api.md) breaks one of its rules. `ProblemIR.validate()` (which
`write_cbf` runs first) collects all problems before it raises; `ProblemIR.from_dict`
reports the first wrong field.

```pycon
>>> ms.ProblemIR.from_dict({"name": "demo", "sense": "min", "variables": []})
Traceback (most recent call last):
...
misdp.errors.IRValidationError: ProblemIR is invalid (1 problem):
- from_dict: ir.sense: expected 'MIN' or 'MAX', got 'min'.
```

**What to do:** fix the fields the listed problems name; the attribute `problems` holds
them as a list. You only meet this error when you build or edit a `ProblemIR` yourself. It
is easier to build the problem with `ms.Model` and call `compile()`, or to start from the
output of `ProblemIR.to_dict()`.


## Warnings

A warning does not stop your program: Python prints it and the code goes on. To see a
warning as an error with a traceback, as in the examples below, turn the framework's warnings into
errors. The examples on this page run this way, and it is a good setting for your own
tests too:

```pycon
>>> warnings.simplefilter("error", ms.MisdpWarning)
```

### `MisdpWarning`

The base class of all warnings, so one filter covers them all:
`warnings.simplefilter("error", ms.MisdpWarning)` makes them errors, and
`warnings.filterwarnings("ignore", category=ms.MisdpWarning)` hides them. The framework also
issues plain `MisdpWarning` for problems that need no class of their own, for example a
PSD constraint without variables. It is written unchanged, but SCIP-SDP 4.4.0 refuses to
read a file with such a block:

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x", lb=0)
>>> m.optimize(x)
>>> _ = m.add_constraint(ms.matrix([[1, 0], [0, 1]]) >> 0)
>>> ir = m.compile()
Traceback (most recent call last):
...
misdp.errors.MisdpWarning: PSD constraint 'psd0': the constraint has no variables. It is written unchanged and not checked, ...
```

A PSD constraint whose variable coefficients all have magnitude at most 1e-9 gets a similar
warning from `compile()`: SCIP-SDP 4.4.0 drops such values while reading, which leaves a
block without variables, and then refuses the file. Such coefficients also get a
[`NumericsWarning`](#numericswarning).

**What to do:** read the message; it says what was ignored or dropped. Here: remove the
constant constraint (check the matrix yourself, e.g. with `numpy.linalg.eigvalsh`). For
a block of tiny coefficients, rescale the constraint or remove it. Other
plain warnings come from `read_cbf` (a file with `CHANGE`, of which only the first problem
is read; constraint rows in the free cone `F`, which are dropped; annotations that do not
fit the file) and from `to_latex`. A constraint group prints its rows instead, with a
warning, if its LaTeX uses a command that can read or write files or run programs
(including `\label`, `\ref` and the other commands that use the `.aux` file), a `\begin`,
`\end` or brace without a partner, a `\par` or blank line, or a lone surrogate such as
`"\ud800"` (a `str` can hold it, UTF-8 cannot; the warning names it).

`read_cbf`, `Model.read`, `misdp to-latex` and `misdp to-python` also warn once per file
when they drop the LaTeX of constraint groups, for example:

```text
CBF file: the LaTeX of 4 constraint group(s) ('g0', 'g1', 'g2', ...) is dropped; names, rows and blocks are kept. ...
```

Group LaTeX from a file is untrusted input: `to_latex` prints it verbatim, and TeX can read
any file you can read when you compile it. **What to do:** nothing for a file from someone
else; its groups print their rows instead. For a file you trust, such as one you wrote
yourself, pass `trust_latex=True` (`--trust-latex` on the command line) to keep the LaTeX.
A model you build in Python keeps its group LaTeX.

### `ObjectiveReplacedWarning`

`optimize` was called on a model that already has an objective. The last
call wins.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x", lb=0)
>>> m.optimize(x)
>>> m.optimize(2 * x, sense="max")
Traceback (most recent call last):
...
misdp.errors.ObjectiveReplacedWarning: Model 'demo': the objective 'maximize 2*x' replaces the earlier objective 'minimize x'.
```

**What to do:** set the objective once. A second `optimize` does not add to the first:
build the whole expression first (for example with `ms.quicksum`) and pass it once. If
you replaced it on purpose, ignore the warning.

### `NoObjectiveWarning`

The model has no objective when it is compiled. It is written as a feasibility problem
(`OBJSENSE MIN` with a zero objective).

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x", lb=0)
>>> _ = m.add_constraint(x >= 1)
>>> ir = m.compile()
Traceback (most recent call last):
...
misdp.errors.NoObjectiveWarning: Model 'demo': no objective was set; it is written as a feasibility problem (OBJSENSE MIN, zero objective). ...
```

**What to do:** call `m.optimize(...)` or `m.optimize(..., sense="max")`. For a feasibility
problem on purpose, write `m.optimize(0)`; that says so and stops the warning.

### `BoundsRoundedWarning`

An integer or binary variable got fractional bounds; the framework rounded them inward.

```pycon
>>> m = ms.Model("demo")
>>> n = m.add_var("n", vtype="integer", lb=0.5, ub=3.7)
Traceback (most recent call last):
...
misdp.errors.BoundsRoundedWarning: Variable 'n': fractional bounds [0.5, 3.7] of an integer variable were rounded inward to [1, 3].
```

**What to do:** give integer variables whole-number bounds, here `lb=1, ub=3`. Rounding
inward allows the same integers, so if the fractional values are what your data says, the
warning is harmless. If the variable should be continuous, use `vtype="continuous"`.

### `TrivialConstraintWarning`

A linear constraint has no variables left (for example because terms cancel) and always
holds. It is dropped when the model is compiled.

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x", lb=0)
>>> m.optimize(x)
>>> _ = m.add_constraint(x - x <= 1)
>>> ir = m.compile()
Traceback (most recent call last):
...
misdp.errors.TrivialConstraintWarning: Model 'demo': dropped 1 constraint without variables that always hold: 'c0'.
```

**What to do:** usually harmless. Check the named constraints: did terms cancel, or did
coefficients turn out zero when a loop built them? Fix the expression or leave the
constraint out.

### `NumericsWarning`

A value that SCIP-SDP cannot handle reliably. `compile()` warns about a coefficient (of a
constraint or the objective) or a constraint constant with magnitude above 1e8 or a
nonzero magnitude below 1e-8, such as a big-M constant of 1e9. Bounds and the objective
constant are not part of this check (`ub=1e9` is often meant as a big-M bound):

```pycon
>>> m = ms.Model("demo")
>>> x = m.add_var("x", lb=0)
>>> b = m.add_var("b", vtype="binary")
>>> m.optimize(x)
>>> _ = m.add_constraint(x <= 1e9 * b)
>>> ir = m.compile()
Traceback (most recent call last):
...
misdp.errors.NumericsWarning: Model 'demo': 1 value is outside the range 1e-08 <= |value| <= 1e+08 that SCIP-SDP handles reliably ...
```

SCIP-SDP 4.4.0 drops a nonzero coefficient or constraint constant of magnitude 1e-9 or
less while reading the file, and says so only in its log
(`ACOORD: Remove 1 coefficients with absolute value less than epsilon = 1e-09.`). A row
of such values, like `1e-10 * x >= 1e-10`, becomes `0 >= 0` and constrains nothing:
minimizing `x` with `lb=0` gives 0 instead of 1. Rescaled to `x >= 1`, it gives 1.

`compile()` and writing a CBF file also warn about any value written to the file with
magnitude 1e20 or more, bounds and the objective constant included (for example
`ub=1e20`; an infinite bound is not written): SCIP-SDP 4.4.0 reads such values as
infinite and refuses the file. An objective constant of that size is read, but SCIP-SDP
then reports a meaningless objective value and status; leave the constant out and add it
to the result yourself. `to_cbf()` and `write()` compile and then write, but Python's
default warning filter shows this warning only once, because both warnings have the same
text and point to the same line.

**What to do:** rescale the model so that values stay between 1e-8 and 1e8: change
units, make big-M constants as small as is still valid, and replace near-zero
coefficients (often rounding noise) with 0. For a variable without a bound, leave the
bound out instead of writing 1e20.
