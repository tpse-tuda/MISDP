"""A generic dual-form LMI ``sum_k A_k y_k - A_0 >= 0`` from numpy arrays (US-02).

Default data: SCIP-SDP's ``instances/example_small.dat-s`` (optimum -8 in
``check/testset/short.solu``). Its two 2x2 SDP blocks and the first two rows of
its 8-row LP block form one 6x6 block-diagonal LMI here; the other six LP rows
become the variable bounds ``-10 <= y <= 10``. A block-diagonal matrix is PSD iff
every block is, so the model is equivalent.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

import misdp as ms
from misdp.core.variables import VType

TITLE = "Generic dual LMI from numpy arrays"
REFERENCE = (
    "SCIP-SDP 4.4.0, instances/example_small.dat-s (Apache 2.0, "
    "https://github.com/scipopt/SCIP-SDP), optimum -8 in check/testset/short.solu."
)
LATEX = r"""\begin{aligned}
\min\quad & c^\top y \\
\text{s.t.}\quad & \sum_{k=1}^{m} A_k y_k - A_0 \succeq 0, \\
& \ell \le y \le u, \quad y \in \mathbb{Z}^m
\end{aligned}"""
EXPECTED_OPTIMUM: float | None = -8.0
INSTANCE = r"""\paragraph{Data.} $m = 3$, $c = (1, -2, -1)^\top$, bounds $\ell = -10$
and $u = 10$,
$A_1 = \begin{pmatrix}
  1 & 0 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & 1 & 0 & 0 \\
  0 & 0 & 1 & 0 & 0 & 0 \\
  0 & 0 & 0 & 0 & 1 & 0 \\
  0 & 0 & 0 & 0 & 0 & -1
\end{pmatrix}$,
$A_2 = \begin{pmatrix}
  0 & 1 & 0 & 0 & 0 & 0 \\
  1 & 0 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & 0 & 1 & 0 \\
  0 & 0 & 0 & 0 & 0 & -1
\end{pmatrix}$,
$A_3 = \begin{pmatrix}
  0 & 0 & 0 & 0 & 0 & 0 \\
  0 & 1 & 0 & 0 & 0 & 0 \\
  0 & 0 & 1 & 0 & 0 & 0 \\
  0 & 0 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & 0 & 1 & 0 \\
  0 & 0 & 0 & 0 & 0 & -1
\end{pmatrix}$,
$A_0 = \begin{pmatrix}
  0 & 0 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & -2.1 & 0 & 0 \\
  0 & 0 & 0 & 0 & 1 & 0 \\
  0 & 0 & 0 & 0 & 0 & -8
\end{pmatrix}$.
\paragraph{Names.} $y_k$ is the entry \verb|y[{j}]|, $j = k - 1$, of an integer vector
variable \verb|y| of length $m$, where \verb|{j}| stands for the number $j$ (for
example \verb|y[0]| is $y_1$)."""
VARIABLE_NAMES: dict[str, str] = {"y_k": "y[{j}]"}


def _block_diag(*blocks: Sequence[Sequence[float]]) -> npt.NDArray[np.float64]:
    size = sum(len(b) for b in blocks)
    out = np.zeros((size, size))
    start = 0
    for b in blocks:
        out[start : start + len(b), start : start + len(b)] = b
        start += len(b)
    return out


# example_small: [[y1, y2], [y2, y3]] >= 0, [[y3, y1], [y1, 2.1]] >= 0,
# y1 + y2 + y3 - 1 >= 0 and 8 - y1 - y2 - y3 >= 0 (LP rows on the diagonal)
C = np.array([1.0, -2.0, -1.0])
A = np.array(
    [
        _block_diag([[1, 0], [0, 0]], [[0, 1], [1, 0]], [[1, 0], [0, -1]]),
        _block_diag([[0, 1], [1, 0]], [[0, 0], [0, 0]], [[1, 0], [0, -1]]),
        _block_diag([[0, 0], [0, 1]], [[1, 0], [0, 0]], [[1, 0], [0, -1]]),
    ]
)
A0 = _block_diag([[0, 0], [0, 0]], [[0, 0], [0, -2.1]], [[1, 0], [0, -8]])


def build(
    c: npt.ArrayLike = C,
    A: npt.ArrayLike = A,
    A0: npt.ArrayLike = A0,
    *,
    vtype: VType = "integer",
    lb: float = -10.0,
    ub: float = 10.0,
) -> ms.Model:
    """Build ``min c^T y`` s.t. ``sum_k A[k] * y_k - A0 >= 0`` and ``lb <= y <= ub``.

    Parameters
    ----------
    c : array_like, shape (m,)
        Objective coefficients.
    A : array_like, shape (m, s, s)
        Symmetric coefficient matrices ``A_1 .. A_m``.
    A0 : array_like, shape (s, s)
        Symmetric constant matrix, subtracted as in the SDPA format.
    vtype : {"continuous", "integer", "binary"}, optional
        Type of every ``y_k``.
    lb, ub : float, optional
        Bounds of every ``y_k``.

    Returns
    -------
    Model
        The model ``dual_lmi``; with the default data its optimum is -8.
    """
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    A0 = np.asarray(A0, dtype=float)
    m = ms.Model("dual_lmi")
    y = m.add_vars(len(c), name="y", vtype=vtype, lb=lb, ub=ub)
    m.add_constraint(
        ms.quicksum(y[k] * A[k] for k in range(len(c))) - A0 >> 0, name="lmi"
    )
    m.optimize(c @ y)
    return m
