# API reference

This page explains the syntax you use in almost every model. All names are available as
`ms.<name>` after `import misdp as ms`. The full parameter lists, generated from the
docstrings, follow in [Details](#details). In Python, `help(ms.Model.add_var)` shows the
same text.

## At a glance

| You want to | Write |
| --- | --- |
| create a model | `m = ms.Model("name")` |
| add a scalar variable | `x = m.add_var("x", vtype="integer", lb=0, ub=10)` |
| add a vector of variables | `y = m.add_vars(3, "y")` or `m.add_vars(["a", "b"], "y")` |
| add a symmetric matrix variable | `X = m.add_matrix_var(3, "X", vtype="binary")` |
| use an entry | `y[0]`, `y["a"]`, `X[0, 1]` (same as `X[1, 0]`) |
| build a linear expression | `2 * x + 3 * y[0] - 1`, `y.sum()`, `ms.quicksum(...)`, `a @ y` |
| build a matrix expression | `ms.matrix([[x, 1], [1, k]])`, `X - 2 * A`, `x * A` |
| turn a matrix into a number | `ms.trace(X)`, `ms.inner(C, X)` |
| add a linear constraint | `m.add_constraint(x + y[0] <= 4, name="cap")` |
| add a PSD constraint | `m.add_constraint(X >> 0, name="psd")` |
| add many constraints at once | `m.add_constraint((y[i] <= 1 for i in range(3)), name="ub")` |
| set the objective | `m.optimize(x + y.sum())` or `m.optimize(ms.trace(X), sense="max")` |
| look at the model | `print(m.summary())` |
| write the CBF file | `m.write("model.cbf")`, or `m.to_cbf()` for the text |
| read a CBF file | `m = ms.Model.read("model.cbf")` |
| get Python code or LaTeX | `m.to_python()`, `m.to_latex()` |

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

The first argument is the index: a number `n` for the labels `0, ..., n-1`, or a list of
labels (numbers or strings). Type and bounds apply to every entry.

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

Sums over many terms:

```pycon
>>> y.sum()
<LinExpr y[0] + y[1] + y[2]>
>>> ms.quicksum((i + 1) * y[i] for i in range(3))
<LinExpr y[0] + 2*y[1] + 3*y[2]>
>>> import numpy as np
>>> np.array([1.0, 0.0, 2.0]) @ y
<LinExpr y[0] + 2*y[2]>

```

Use `ms.quicksum` instead of the built-in `sum` for long sums; it is much faster.

Matrix expressions come from matrix variables, from `ms.matrix` (a matrix written row by
row; entries may be variables, expressions or numbers) and from a variable times a numpy
array. They support `+`, `-` and multiplication by a number.

```pycon
>>> A = np.eye(3)
>>> S = X - 2 * A + x * A
>>> M = ms.matrix([[x, 1], [1, k]])
>>> M.size
2

```

Two functions turn a matrix into a linear expression:

```pycon
>>> ms.trace(X)
<LinExpr X[0,0] + X[1,1] + X[2,2]>
>>> C = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
>>> ms.inner(C, X)  # sum over i, j of C[i, j] * X[i, j]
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
- `m.to_cbf()` returns the same content as a string.
- `print(m.summary())` shows objective, constraints and variables in readable form.
- `m.compile()` checks the model and returns its canonical form, a
  [`ProblemIR`](#misdp.ir.ProblemIR). `write` and `to_cbf` call it for you; you need it
  only to look at the model as the writer sees it.

## Reading files and translating back

`ms.Model.read` reads a CBF file into a new model. Thanks to the `# misdp-` comments,
names, vector and matrix variables and constraint groups come back. `to_python` and
`to_latex` turn a model into Python code or LaTeX.

```pycon
>>> a = ms.Model("beispiel_a")
>>> y1 = a.add_var("y1", vtype="integer")
>>> y2 = a.add_var("y2", vtype="integer")
>>> _ = a.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0, name="psd")
>>> a.optimize(y1 + y2)
>>> path = a.write("beispiel_a.cbf")
>>> b = ms.Model.read("beispiel_a.cbf")
>>> b
<Model 'beispiel_a': 2 variables (2 integer), 0 linear constraints, 1 PSD constraint (2×2), minimize>
>>> print(b.to_python())
# Generated by misdp ...
import misdp as ms
<BLANKLINE>
model = ms.Model("beispiel_a")
y1 = model.add_var("y1", vtype="integer")
y2 = model.add_var("y2", vtype="integer")
<BLANKLINE>
model.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0, name="psd")
<BLANKLINE>
model.optimize(y1 + y2)
<BLANKLINE>
>>> print(b.to_latex())
% Generated by misdp ... from model 'beispiel_a'
\begin{align*}
\min \quad & y_{1} + y_{2} \\
\text{s.t.} \quad & \begin{bmatrix} y_{1} & 1.5 \\ 1.5 & y_{2} \end{bmatrix} \succeq 0 \\
& y_{1}, y_{2} \in \mathbb{Z}
\end{align*}
<BLANKLINE>

```

- `ms.Model.read(path)` returns a `Model`; `ms.read_cbf(path)` returns the canonical form
  (`ProblemIR`) instead. Both read files from other tools too; without the comments the
  variables are called `x0`, `x1`, ...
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
