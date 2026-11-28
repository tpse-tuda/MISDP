"""Modeling functions: ``trace``, ``inner``, ``matrix`` and ``quicksum``."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, overload

import numpy as np
import numpy.typing as npt

from misdp.core.expressions import LinExpr, _all_finite, _float_array, _number
from misdp.core.matrices import SYMMETRY_TOL, MatExpr, SymMatrixVar
from misdp.core.variables import (
    Var,
    _constant_entries,
    _holds_expressions,
    _holds_variables,
)
from misdp.errors import (
    DimensionError,
    ModelMismatchError,
    NonFiniteCoefficientError,
    NonlinearExpressionError,
    NonSymmetricMatrixError,
    UnsupportedConstruct,
)

if TYPE_CHECKING:
    from misdp.core.expressions import LinOperand
    from misdp.core.model import Model

__all__ = ["inner", "matrix", "quicksum", "trace"]


def trace(M: SymMatrixVar | MatExpr) -> LinExpr:
    """Return the trace of a matrix variable or matrix expression.

    Parameters
    ----------
    M : SymMatrixVar or MatExpr
        The matrix.

    Returns
    -------
    LinExpr
        Sum of the diagonal entries.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> X = m.add_matrix_var(2, "X")
    >>> [var.name for var in ms.trace(X).coefficients()]
    ['X[0,0]', 'X[1,1]']
    """
    if isinstance(M, SymMatrixVar):
        return quicksum(M.diagonal())
    if isinstance(M, MatExpr):
        # seed with a zero of M's model: constant entries may lack the model (#222)
        diagonal = (M._entries[i, i] for i in range(M._size) if (i, i) in M._entries)
        return quicksum([LinExpr(M._model), *diagonal])
    raise UnsupportedConstruct(
        f"trace: argument has type {type(M).__name__}.",
        element="trace",
        hint="Pass a matrix variable or a matrix expression.",
    )


def inner(C: npt.NDArray[Any], M: SymMatrixVar | MatExpr) -> LinExpr:
    """Return the inner product ``sum_ij C[i, j] * M[i, j]``.

    For an off-diagonal entry the coefficient is ``C[i, j] + C[j, i]``, so ``C``
    need not be symmetric.

    Parameters
    ----------
    C : numpy.ndarray
        Square coefficient matrix of the same size as ``M``: numbers, or
        expressions without variables such as ``x - x + 1``.
    M : SymMatrixVar or MatExpr
        The matrix.

    Returns
    -------
    LinExpr
        The inner product.

    Examples
    --------
    >>> import numpy as np
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> X = m.add_matrix_var(2, "X")
    >>> e = ms.inner(np.array([[1.0, 2.0], [0.0, 3.0]]), X)
    >>> {var.name: c for var, c in e.coefficients().items()}
    {'X[0,0]': 1.0, 'X[1,0]': 2.0, 'X[1,1]': 3.0}
    """
    if isinstance(M, SymMatrixVar):
        M = M._expr()
    if not isinstance(M, MatExpr):
        raise UnsupportedConstruct(
            f"inner: second argument has type {type(M).__name__}.",
            element="inner",
            hint="Pass a matrix variable or a matrix expression as M.",
        )
    if _holds_variables(C) or isinstance(C, Var | LinExpr | MatExpr | SymMatrixVar):
        raise NonlinearExpressionError(
            "inner: C must be a numeric array; an inner product of two expressions "
            "is not linear.",
            element="inner",
            hint="Pass the coefficients as a numpy array.",
        )
    values, model = _constant_entries(C, M._model, lambda: "inner(C, M)")  # #246
    # left: e.g. a constant MatExpr; variables are caught above
    if _holds_expressions(values):
        raise UnsupportedConstruct(
            "inner: C holds expressions; it must be an array of numbers.",
            element="inner",
            hint="Pass the coefficients as a numpy array.",
        )
    try:
        array = _float_array(values)
    except (TypeError, ValueError):
        raise UnsupportedConstruct(
            f"inner: C has type {type(C).__name__}; it must be an array of numbers.",
            element="inner",
        ) from None
    if array is None:
        raise UnsupportedConstruct(
            "inner: C is complex; it must be a real array.", element="inner"
        )
    n = M._size
    if array.shape != (n, n):
        raise DimensionError(
            f"inner: C has shape {array.shape}, but M is {n}x{n}.", element="inner"
        )
    if not np.isfinite(array).all():
        raise NonFiniteCoefficientError(
            "inner: C contains inf or nan.", element="inner"
        )
    rows: list[list[float]] = array.tolist()
    # seeded with M's model, so the result stays bound when no entry contributes
    terms = [LinExpr(model)]
    for (i, j), entry in M._entries.items():
        weight = rows[i][j] if i == j else rows[i][j] + rows[j][i]
        if weight != 0.0:
            terms.append(entry._scaled(weight))
    return quicksum(terms)


def matrix(rows: Sequence[Sequence[LinOperand]]) -> MatExpr:
    """Build a symmetric matrix expression from nested rows.

    Entries are variables, expressions or numbers. ``rows[i][j]`` must equal
    ``rows[j][i]`` up to ``1e-9 * max(1, largest coefficient)``; the lower
    triangle is used.

    Parameters
    ----------
    rows : sequence of sequences of Var, LinExpr or number
        Square and symmetric: ``rows[i][j]`` must equal ``rows[j][i]``.

    Returns
    -------
    MatExpr
        The matrix expression.

    Raises
    ------
    DimensionError
        ``rows`` is empty or not square.
    NonSymmetricMatrixError
        ``rows[i][j]`` and ``rows[j][i]`` differ; the message names the pair
        with the largest difference.
    UnsupportedConstruct
        An entry is not a variable, expression or number.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model("beispiel_a")
    >>> y1 = m.add_var("y1", vtype="integer")
    >>> y2 = m.add_var("y2", vtype="integer")
    >>> M = ms.matrix([[y1, 1.5], [1.5, y2]])
    >>> M[1, 0].constant
    1.5
    """
    table = _square_rows(rows)
    n = len(table)
    model: Model | None = None
    for i, row in enumerate(table):
        for j, entry in enumerate(row):
            if entry._model is None or entry._model is model:
                continue
            if model is not None:
                raise ModelMismatchError(
                    f"matrix: entry [{i}][{j}] belongs to model "
                    f"'{entry._model.name}', earlier entries to a different model "
                    f"'{model.name}'.",
                    element="matrix",
                    hint="Build each expression from the variables of one model.",
                )
            model = entry._model
    _check_matrix_symmetric(table)
    entries = {
        (i, j): table[i][j]
        for i in range(n)
        for j in range(i + 1)
        if table[i][j]._coef or table[i][j]._const != 0.0
    }
    return MatExpr(model, n, entries, None, f"matrix({n}x{n})")


def _square_rows(rows: object) -> list[list[LinExpr]]:
    """Convert nested rows to a square table of ``LinExpr``; raise otherwise."""
    if not isinstance(rows, Sequence | np.ndarray) or isinstance(rows, str):
        raise UnsupportedConstruct(
            f"matrix: rows have type {type(rows).__name__}.",
            element="matrix",
            hint="Pass a list of rows, e.g. ms.matrix([[x, 1], [1, y]]).",
        )
    n = len(rows)
    if n == 0:
        raise DimensionError(
            "matrix: no rows given; size must be at least 1.", element="matrix"
        )
    table: list[list[LinExpr]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Sequence | np.ndarray) or isinstance(row, str):
            raise DimensionError(
                f"matrix: row {i} is a {type(row).__name__}, not a list of entries.",
                element="matrix",
                hint="Pass a list of rows, e.g. ms.matrix([[x, 1], [1, y]]).",
            )
        if len(row) != n:
            raise DimensionError(
                f"matrix: row {i} has {len(row)} entries, expected {n}; the matrix "
                "must be square.",
                element="matrix",
            )
        table.append([_entry(value, i, j) for j, value in enumerate(row)])
    return table


def _entry(value: object, i: int, j: int) -> LinExpr:
    """Convert one entry of ``matrix`` to a ``LinExpr``."""
    if isinstance(value, Var):
        return value._expr()
    if isinstance(value, LinExpr):
        return value
    if isinstance(value, MatExpr | SymMatrixVar | np.ndarray):
        raise UnsupportedConstruct(
            f"matrix: entry [{i}][{j}] is a matrix; block matrices are not supported.",
            element="matrix",
            hint="Write every entry as a variable, expression or number.",
        )
    number = _number(value)
    if number is None:
        raise UnsupportedConstruct(
            f"matrix: entry [{i}][{j}] has type {type(value).__name__}.",
            element="matrix",
            hint="Entries must be variables, expressions or numbers.",
        )
    return LinExpr(None, {}, number)


def _check_matrix_symmetric(table: list[list[LinExpr]]) -> None:
    """Raise ``NonSymmetricMatrixError`` at the most asymmetric pair."""
    n = len(table)
    scale = 1.0
    for row in table:
        for entry in row:
            scale = max(scale, abs(entry._const), *map(abs, entry._coef.values()))
    worst, where = 0.0, (0, 0)
    for i in range(n):
        for j in range(i):
            lower, upper = table[i][j], table[j][i]
            if lower is upper:
                continue
            diff = abs(lower._const - upper._const)
            for k in lower._coef.keys() | upper._coef.keys():
                diff = max(diff, abs(lower._coef.get(k, 0.0) - upper._coef.get(k, 0.0)))
            if diff > worst:
                worst, where = diff, (j, i)
    tolerance = SYMMETRY_TOL * scale
    if worst > tolerance:
        i, j = where
        raise NonSymmetricMatrixError(
            f"matrix: entries [{i}][{j}] = {table[i][j]._describe()} and [{j}][{i}] = "
            f"{table[j][i]._describe()} differ; the matrix must be symmetric.",
            element="matrix",
            hint="Write the same expression at [i][j] and [j][i] (entries may "
            f"differ by at most {tolerance:.3g}).",
        )


@overload
def quicksum(items: Iterable[LinOperand]) -> LinExpr: ...
@overload
def quicksum(items: Iterable[MatExpr | SymMatrixVar]) -> MatExpr: ...
def quicksum(
    items: Iterable[LinOperand] | Iterable[MatExpr | SymMatrixVar],
) -> LinExpr | MatExpr:
    """Sum scalar or matrix expressions faster than the built-in ``sum``.

    ``sum()`` builds a new expression for every term, so its cost grows with the
    square of the number of terms; ``quicksum`` adds all terms into one
    expression (about 5 ms for 10 000 terms, against 0.2 s for ``sum()``).

    Parameters
    ----------
    items : iterable of Var, LinExpr, number, MatExpr or SymMatrixVar
        The terms; scalar and matrix terms cannot be mixed.

    Returns
    -------
    LinExpr or MatExpr
        The sum; an empty iterable gives the constant ``LinExpr`` 0.

    Raises
    ------
    ModelMismatchError
        Terms come from two different models.
    UnsupportedConstruct
        A term is not a variable, expression or number.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model()
    >>> y = m.add_vars(3, "y")
    >>> e = ms.quicksum(k * y[k] for k in range(3))
    >>> [coef for coef in e.coefficients().values()]
    [1.0, 2.0]
    """
    coef: dict[int, float] = {}
    const = 0.0
    model: Model | None = None
    iterator = iter(items)
    for item in iterator:
        if isinstance(item, Var):
            item_model: Model | None = item._model
            terms: Iterable[tuple[int, float]] = ((item._index, 1.0),)
        elif isinstance(item, LinExpr):
            item_model = item._model
            terms = item._coef.items()
            const += item._const
        elif isinstance(item, MatExpr | SymMatrixVar):
            if model is not None or coef or const != 0.0:
                raise DimensionError(
                    "quicksum: cannot add scalar and matrix terms.",
                    element="quicksum",
                    hint="Sum scalar and matrix expressions separately.",
                )
            return _matrix_sum(item, iterator)
        else:
            value = _number(item)
            if value is None:
                raise UnsupportedConstruct(
                    f"quicksum: term {item!r} has type {type(item).__name__}.",
                    element="quicksum",
                    hint="Terms must be variables, expressions or numbers.",
                )
            const += value
            continue
        if item_model is not model:
            if model is None:
                model = item_model
            elif item_model is not None:
                term = item.name if isinstance(item, Var) else item._describe()
                raise ModelMismatchError(
                    f"quicksum: term '{term}' belongs to model '{item_model.name}', "
                    f"earlier terms to a different model '{model.name}'.",
                    element=term,
                    hint="Build each expression from the variables of one model.",
                )
        for i, c in terms:
            coef[i] = coef.get(i, 0.0) + c
    # one C-level pass per call catches overflow of the accumulated sums
    if not _all_finite(coef, const):
        raise NonFiniteCoefficientError(
            "quicksum: a coefficient or the constant overflows to inf.",
            element="quicksum",
            hint="Rescale the data.",
        )
    return LinExpr(model, {i: c for i, c in coef.items() if c != 0.0}, const)


def _matrix_sum(first: MatExpr | SymMatrixVar, rest: Iterator[object]) -> MatExpr:
    """Sum matrix terms into one coefficient dictionary per entry.

    Adding with ``+`` would copy every entry's growing dictionary per term, so
    ``sum_k y_k * A_k`` would be quadratic in the number of terms.
    """
    start = first._expr() if isinstance(first, SymMatrixVar) else first
    n = start._size
    labels = start._labels
    model = start._model
    coefs: dict[tuple[int, int], dict[int, float]] = {}
    consts: dict[tuple[int, int], float] = {}
    item: object = start
    position = 0
    while True:
        if isinstance(item, SymMatrixVar):
            item = item._expr()
        if isinstance(item, MatExpr):
            if item._size != n:
                raise DimensionError(
                    f"quicksum: term {position} is {item._size}x{item._size}, but "
                    f"earlier terms are {n}x{n}.",
                    element="quicksum",
                )
            if item._model is not None and item._model is not model:
                if model is not None:
                    raise ModelMismatchError(
                        f"quicksum: term {position} belongs to model "
                        f"'{item._model.name}', earlier terms to a different model "
                        f"'{model.name}'.",
                        element="quicksum",
                        hint="Build each expression from the variables of one model.",
                    )
                model = item._model
            if item._labels != labels:
                labels = tuple(range(n))
            for key, entry in item._entries.items():
                target = coefs.setdefault(key, {})
                for i, c in entry._coef.items():
                    target[i] = target.get(i, 0.0) + c
                consts[key] = consts.get(key, 0.0) + entry._const
        elif not isinstance(item, Var | LinExpr) and _number(item) is None:
            raise UnsupportedConstruct(
                f"quicksum: term {position} has type {type(item).__name__}.",
                element="quicksum",
                hint="Terms must be variables, expressions or numbers.",
            )
        elif _number(item) != 0.0:
            raise DimensionError(
                f"quicksum: term {position} is {_describe_term(item)}, but earlier "
                "terms are matrices.",
                element="quicksum",
                hint="Only 0 can be added to a matrix; sum scalar and matrix "
                "expressions separately.",
            )
        position += 1
        try:
            item = next(rest)
        except StopIteration:
            break
    entries: dict[tuple[int, int], LinExpr] = {}
    for key, entry_coef in coefs.items():
        const = consts[key]
        if not _all_finite(entry_coef, const):
            raise NonFiniteCoefficientError(
                "quicksum: a coefficient or the constant overflows to inf.",
                element="quicksum",
                hint="Rescale the data.",
            )
        kept = {i: c for i, c in entry_coef.items() if c != 0.0}
        if kept or const != 0.0:
            entries[key] = LinExpr(model, kept, const)
    return MatExpr(model, n, entries, labels, None)


def _describe_term(item: object) -> str:
    """Describe a non-matrix term for ``quicksum`` messages."""
    if isinstance(item, Var):
        return f"the variable '{item.name}'"
    if isinstance(item, LinExpr):
        return f"the scalar expression '{item._describe()}'"
    return f"the number {item!r}"
