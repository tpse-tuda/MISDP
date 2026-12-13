"""Cardinality-constrained least squares as an MISDP (Pilanci et al.'s model).

Formulation (CLS) of Gally, Pfetsch, Ulbrich (2016), Section 9.2: binary ``z_j``
selects feature ``j`` (column ``a_j`` of ``A``), at most ``k`` are selected, and
by the Schur complement the LMI says ``tau >= b^T M(z)^{-1} b`` with
``M(z) = I_m + (1/rho) A Diag(z) A^T``, which is positive definite. Hence the
optimum is ``min over supports S, |S| <= k, of b^T (I_m + A_S A_S^T / rho)^{-1} b``,
which equals ``min ||A x - b||^2 + rho ||x||^2`` over ``x`` with support in S.

Default instance: ``m = 5`` samples, ``d = 4`` features, ``k = 2``, ``rho = 1``
(small integer data chosen for this example); the optimum 163/36 is attained by
the support {1, 2} (0-based).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

import misdp as ms

TITLE = "Cardinality-constrained least squares (CLS)"
REFERENCE = (
    "T. Gally, M. E. Pfetsch, S. Ulbrich, A Framework for Solving Mixed-Integer "
    "Semidefinite Programs, Optimization Online, April 2016, Section 9.2, problem "
    "(CLS); model of M. Pilanci, M. J. Wainwright, L. El Ghaoui, Sparse learning via "
    "Boolean relaxations, Math. Program. Ser. B 151(1), 2015."
)
LATEX = r"""\begin{aligned}
\min\quad & \tau \\
\text{s.t.}\quad & \begin{pmatrix} I_m + \frac{1}{\rho} A \operatorname{Diag}(z) A^\top
  & b \\ b^\top & \tau \end{pmatrix} \succeq 0, \\
& \sum_{j=1}^{d} z_j \le k, \quad z \in \{0, 1\}^d, \quad \tau \in \mathbb{R}
\end{aligned}"""
EXPECTED_OPTIMUM: float | None = 163 / 36
INSTANCE = r"""\paragraph{Data.} $m = 5$ samples, $d = 4$ features, $k = 2$, $\rho = 1$,
$A = \begin{pmatrix}
  1 & 0 & 1 & 2 \\
  0 & 1 & 1 & -1 \\
  1 & 1 & 0 & 1 \\
  2 & -1 & 1 & 0 \\
  1 & 2 & -1 & 1
\end{pmatrix}$,
$b = (1, 2, 0, -1, 3)^\top$.
\paragraph{Names.} $z_j$ is the entry \verb|z[{i}]|, $i = j - 1$, of a binary vector
variable \verb|z| of length $d$, where \verb|{i}| stands for the number $i$ (for
example \verb|z[0]| is $z_1$); $\tau$ is the continuous variable \verb|tau|."""
VARIABLE_NAMES: dict[str, str] = {"z_j": "z[{i}]", r"\tau": "tau"}

A = np.array(
    [
        [1.0, 0.0, 1.0, 2.0],
        [0.0, 1.0, 1.0, -1.0],
        [1.0, 1.0, 0.0, 1.0],
        [2.0, -1.0, 1.0, 0.0],
        [1.0, 2.0, -1.0, 1.0],
    ]
)
B = np.array([1.0, 2.0, 0.0, -1.0, 3.0])


def build(
    A: npt.ArrayLike = A, b: npt.ArrayLike = B, k: int = 2, rho: float = 1.0
) -> ms.Model:
    """Build the CLS model for data ``A`` (m x d), ``b`` (m), sparsity ``k``.

    Parameters
    ----------
    A : array_like, shape (m, d)
        Sample points as rows.
    b : array_like, shape (m,)
        Measurements.
    k : int, optional
        Maximum number of selected features.
    rho : float, optional
        Positive regularization parameter.

    Returns
    -------
    Model
        The model ``cardinality_least_squares``.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    rows, features = A.shape
    if b.shape != (rows,):
        raise ValueError(f"b has shape {b.shape}, expected ({rows},)")
    if not rho > 0:
        raise ValueError(f"rho must be positive, got {rho}")

    m = ms.Model("cardinality_least_squares")
    z = m.add_vars(features, name="z", vtype="binary")
    tau = m.add_var("tau")

    def embed(top_left: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        out = np.zeros((rows + 1, rows + 1))
        out[:rows, :rows] = top_left
        return out

    constant = embed(np.eye(rows))
    constant[:rows, rows] = constant[rows, :rows] = b
    corner = np.zeros((rows + 1, rows + 1))
    corner[rows, rows] = 1.0
    lmi = ms.quicksum(
        z[j] * embed(np.outer(A[:, j], A[:, j]) / rho) for j in range(features)
    )
    m.add_constraint(lmi + tau * corner + constant >> 0, name="schur")
    m.add_constraint(z.sum() <= k, name="cardinality")
    m.optimize(tau)
    return m
