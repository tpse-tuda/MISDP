# API reference

This page explains the syntax you use in almost every model. All names are available as
`ms.<name>` after `import misdp as ms`. The full parameter lists, generated from the
docstrings, follow in [Details](#details). In Python, `help(ms.Model.add_var)` shows the
same text.

## At a glance

The names in the table are the ones used on the whole page: `m` is a model; `x` and `k`
are scalar variables; `y` is a vector of variables with the labels `0, 1, 2` and `w` one
with the labels `"a"` and `"b"`; `X` is a symmetric matrix variable. `A` and `C` are
symmetric numpy arrays and `a` is a 1-D numpy array, all plain numbers. Each row links to
the section that explains it.

| You want to | Write |
| --- | --- |
| [create a model](#model) | `m = ms.Model("name")` |
| [add a scalar variable](#madd_var-one-scalar) | `x = m.add_var("x", vtype="integer", lb=0, ub=10)` |
| [add a vector of variables](#madd_vars-a-vector) | `y = m.add_vars(3, "y")`, or with labels `w = m.add_vars(["a", "b"], "w")` |
| [add a symmetric matrix variable](#madd_matrix_var-a-symmetric-matrix) | `X = m.add_matrix_var(3, "X", vtype="binary")` |
| [use an entry](#variables) | `y[0]`, `w["a"]`, `X[0, 1]` (same as `X[1, 0]`) |
| [build a linear expression](#expressions) | `2 * x + 3 * y[0] - 1` |
| [sum over many terms](#sums-and-products-with-arrays) | `y.sum()`, `ms.quicksum(...)`, `a @ y` |
| [build a matrix expression](#matrix-expressions) | `ms.matrix([[x, 1], [1, k]])`, `X - 2 * A`, `A * x` |
| [trace and inner product](#trace-and-inner-product) | `ms.trace(X)`, `ms.inner(C, X)` |
| [add a linear constraint](#constraints) | `m.add_constraint(x + y[0] <= 4, name="cap")` |
| [add a PSD constraint](#constraints) | `m.add_constraint(X >> 0, name="psd")` |
| [add many constraints at once](#madd_constraint) | `m.add_constraint((y[i] <= 1 for i in range(3)), name="ub")` |
| [set the objective](#objective) | `m.optimize(x + y.sum())` or `m.optimize(ms.trace(X), sense="max")` |
| [look at the model](#output) | `print(m.summary())` |
| [write the CBF file](#output) | `m.write("model.cbf")`, or `m.to_cbf()` for the text |
| [read a CBF file](#reading-files-and-translating-back) | `m = ms.Model.read("model.cbf")` |
| [get Python code or LaTeX](#reading-files-and-translating-back) | `m.to_python()`, `m.to_latex()` |

## Model

```pycon
>>> import misdp as ms
>>> m = ms.Model("demo")
>>> m
<Model 'demo': 0 variables, 0 linear constraints, 0 PSD constraints, no objective>

```

The name is optional and becomes the model name in the CBF file.

## Variables

Every variable has a type (`vtype`) and bounds (`lb`, `ub`). The types are
`"continuous"` (the default), `"integer"` and `"binary"`. Without bounds a variable is
free; a binary variable always has the bounds 0 and 1.

### `m.add_var`: one scalar

```pycon
>>> x = m.add_var("x", lb=0)
>>> k = m.add_var("k", vtype="integer", lb=0, ub=10)
>>> b = m.add_var("b", vtype="binary")
>>> (b.lb, b.ub)
(0.0, 1.0)

```

### `m.add_vars`: a vector

The first argument is the index set: a number `n` for the labels `0, ..., n-1`, or a list
of labels (numbers or strings). A label is the index of an entry: `m.add_vars(["a", "b"],
"w")` creates the two variables `w["a"]` and `w["b"]`. Type and bounds apply to every
entry.

```pycon
>>> y = m.add_vars(3, "y", lb=0)
>>> y[2]
<Var y[2]: continuous, y[2] >= 0>
>>> w = m.add_vars(["a", "b"], "w", vtype="binary")
>>> w["b"]
<Var w[b]: binary>
>>> len(y)
3

```

### `m.add_matrix_var`: a symmetric matrix

One variable per lower-triangle entry; `X[i, j]` and `X[j, i]` are the same variable.
Labels work as for vectors.

```pycon
>>> X = m.add_matrix_var(3, "X", vtype="binary")
>>> X[0, 2] is X[2, 0]
True
>>> X.diagonal()
[<Var X[0,0]: binary>, <Var X[1,1]: binary>, <Var X[2,2]: binary>]

```

## Expressions

Variables combine with numbers into linear expressions through `+`, `-`, `*` and `/`.

```pycon
>>> 2 * x + 3 * y[0] - 1
<LinExpr 2*x + 3*y[0] - 1>
>>> x / 2
<LinExpr 0.5*x>

```

### Sums and products with arrays

Three ways to write a sum over many terms:

- `y.sum()` adds all entries of a vector variable, each with coefficient 1:
  `y[0] + y[1] + y[2]`.
- `ms.quicksum(terms)` adds any terms you list, for example with a generator. Use it
  instead of the built-in `sum` for long sums; the result is the same, but `quicksum` is
  much faster, because `sum` builds a new expression for every term.
- `a @ y` is the scalar product of a 1-D numpy array `a` with a vector variable `y`:
  `a[0] * y[0] + a[1] * y[1] + ...`. `a` needs one entry per label, in the order the
  labels were given.

```pycon
>>> y.sum()
<LinExpr y[0] + y[1] + y[2]>
>>> ms.quicksum((i + 1) * y[i] for i in range(3))
<LinExpr y[0] + 2*y[1] + 3*y[2]>
>>> import numpy as np
>>> a = np.array([1.0, 0.0, 2.0])
>>> a @ y
<LinExpr y[0] + 2*y[2]>

```

### Matrix expressions

Matrix expressions come from matrix variables, from `ms.matrix` (a matrix written row by
row; entries may be variables, expressions or numbers) and from a numpy array times a
variable. They support `+`, `-` and multiplication by a number.

```pycon
>>> A = np.eye(3)
>>> S = X - 2 * A + A * x
>>> M = ms.matrix([[x, 1], [1, k]])
>>> M.size
2

```

### Trace and inner product

Two functions turn a matrix expression into a linear expression, for objectives and
linear constraints:

- `ms.trace(M)` is the sum of the diagonal entries, `M[0, 0] + M[1, 1] + ...`.
- `ms.inner(C, M)` is the inner product `C • M`: the sum over all `i, j` of
  `C[i, j] * M[i, j]`, which equals `trace(C @ M)` for symmetric `C`. `C` is a numpy
  array of the same size; `ms.inner(np.eye(n), M)` is `ms.trace(M)`. Because `M` is
  symmetric, an off-diagonal entry counts twice, as `2*X[1,0]` shows below.

```pycon
>>> ms.trace(X)
<LinExpr X[0,0] + X[1,1] + X[2,2]>
>>> C = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
>>> ms.inner(C, X)
<LinExpr 2*X[1,0] + X[2,2]>

```

Only linear expressions are allowed: `x * k` or `x ** 2` raise a
`NonlinearExpressionError`.

## Constraints

A comparison with `==`, `<=` or `>=` gives a linear constraint; `>>` and `<<` give a PSD
constraint. Nothing is added to the model until you pass the constraint to
`m.add_constraint`.

```pycon
>>> x + y[0] <= 4
<LinearConstraint x + y[0] <= 4>
>>> X >> 0
<PsdConstraint X >> 0>

```

| Syntax | Meaning |
| --- | --- |
| `a == b`, `a <= b`, `a >= b` | linear constraint between two scalar expressions |
| `M >> 0` | `M` is positive semidefinite |
| `M >> N` | `M - N` is positive semidefinite |
| `M << N` | `N - M` is positive semidefinite |

### `m.add_constraint`

```pycon
>>> _ = m.add_constraint(x + y[0] <= 4, name="cap")
>>> _ = m.add_constraint(X >> 0, name="psd")
>>> _ = m.add_constraint(M >> 0)
>>> group = m.add_constraint((X[i, i] <= y[i] for i in range(3)), name="link")
>>> group.members[0]
<LinearConstraint -y[0] + X[0,0] <= 0>

```

- `name` is optional. Without it the constraints are called `c0, c1, ...` and
  `psd0, psd1, ...`.
- A list or generator adds all its constraints at once; with a name they are called
  `name[0]`, `name[1]`, ...
- The return value is a `ConstraintGroup` with the added constraints; you can ignore it.

Not allowed, each with a clear error: `!=`, chained comparisons such as `0 <= x <= 1`
(write two constraints, or use `lb` and `ub`) and `==`, `<=` or `>=` between matrices
(use `>>`).

## Objective

`m.optimize(expr)` minimizes `expr`; `m.optimize(expr, sense="max")` maximizes it. A
second call replaces the first one, with a warning.

```pycon
>>> m.optimize(x + y.sum())

```

The objective must be a scalar expression. For a matrix, use `ms.trace` or `ms.inner`;
for a vector, `y.sum()` or `a @ y`.

## Output

```pycon
>>> print(m.summary().splitlines()[0])
Model 'demo': 14 variables (10 integer), 4 linear constraints, 2 PSD constraints (3×3, 2×2), minimize
>>> m.to_cbf(annotate=False).splitlines()[:2]
['VER', '2']

```

- `m.write("demo.cbf")` writes the CBF file and returns its path. `annotate=False`
  leaves out the `# misdp-` comments with names and groups.
- `m.to_cbf()` returns the same content as a string and takes no file name: `write` is
  the method for files.
- `print(m.summary())` shows objective, constraints and variables in readable form.
- `m.compile()` checks the model and returns its canonical form, a
  [`ProblemIR`](#misdp.ir.ProblemIR). `write` and `to_cbf` call it for you; you need it
  only to look at the model as the writer sees it.

## Reading files and translating back

`ms.Model.read` reads a CBF file into a new model. Thanks to the `# misdp-` comments,
names, vector and matrix variables and constraint groups come back. `to_python` and
`to_latex` turn a model into Python code or LaTeX.

```pycon
>>> original = ms.Model("example_a")
>>> y1 = original.add_var("y1", vtype="integer")
>>> y2 = original.add_var("y2", vtype="integer")
>>> _ = original.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0, name="psd")
>>> original.optimize(y1 + y2)
>>> path = original.write("example_a.cbf")
>>> loaded = ms.Model.read("example_a.cbf")
>>> loaded
<Model 'example_a': 2 variables (2 integer), 0 linear constraints, 1 PSD constraint (2×2), minimize>
>>> print(loaded.to_python())
# Generated by misdp ...
import misdp as ms
<BLANKLINE>
model = ms.Model("example_a")
y1 = model.add_var("y1", vtype="integer")
y2 = model.add_var("y2", vtype="integer")
<BLANKLINE>
model.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0, name="psd")
<BLANKLINE>
model.optimize(y1 + y2)
<BLANKLINE>
>>> print(loaded.to_latex())
% Generated by misdp ... from model 'example_a'
\begin{align*}
\min \quad & y_{1} + y_{2} \\
\text{s.t.} \quad & \begin{bmatrix} y_{1} & 1.5 \\ 1.5 & y_{2} \end{bmatrix} \succeq 0 \\
& y_{1}, y_{2} \in \mathbb{Z}
\end{align*}
<BLANKLINE>

```

- `read` is called on the class, `ms.Model.read(path)`, not on a model `m`: it does not
  change an existing model but creates a new one from the file, like `ms.Model("name")`
  creates an empty one.
- `ms.Model.read(path)` returns a `Model`; `ms.read_cbf(path)` returns the canonical form
  (`ProblemIR`) instead. Both read files from other tools too; without the comments the
  variables are called `x0`, `x1`, ...
- `to_python()` and `to_latex()` return a string and take no file name. To save it, write
  the string yourself, for example
  `pathlib.Path("model.tex").write_text(m.to_latex(standalone=True))`; the command line
  below writes files with `-o`.
- `to_latex(standalone=True)` returns a complete LaTeX document instead of a formula block.
- The LaTeX of constraint groups in a file is dropped with a warning, because someone
  else's file could put any TeX there. For a file you trust, pass `trust_latex=True`.
- The [command line](cli.md) does the same without Python: `misdp check`,
  `misdp to-python`, `misdp to-latex` and `misdp convert`.

## Details

### Model

::: misdp.Model
    options:
      heading_level: 4
      members:
        - add_var
        - add_vars
        - add_matrix_var
        - add_constraint
        - optimize
        - summary
        - compile
        - to_cbf
        - write
        - read
        - from_ir
        - to_python
        - to_latex

### Functions

::: misdp.read_cbf
    options:
      heading_level: 4

::: misdp.matrix
    options:
      heading_level: 4

::: misdp.trace
    options:
      heading_level: 4

::: misdp.inner
    options:
      heading_level: 4

::: misdp.quicksum
    options:
      heading_level: 4

### Canonical form

::: misdp.ir.ProblemIR
    options:
      heading_level: 4
      members:
        - summary
        - validate

### Example collection

::: misdp.examples
    options:
      heading_level: 4
