"""Truss topology design with discrete bar areas (volume minimization).

Formulation (TT) of Gally, Pfetsch, Ulbrich (2016), Section 9.1, following Mars
(2013), Sections 5.2, 5.3 and 5.3.1: binary ``x_ea`` gives bar ``e`` the area ``a``,
at most one area per bar, the compliance bound ``tau <= C_max`` and the LMI
``[[2 tau I_k, Q^T], [Q, A(x)]] >= 0`` with stiffness matrix
``A(x) = sum_e sum_a A_e a x_ea``, ``A_e = b_e b_e^T`` and
``b_e(v_i) = sqrt(kappa) (v_i - v_j) / ||v_i - v_j||^{3/2}``,
``b_e(v_j) = -b_e(v_i)`` on the free nodes of bar ``e = (v_i, v_j)``.
A single load ``f`` is ``Q = f`` (``k = 1``); more columns of ``Q`` describe the
ellipsoidal load set ``{Q g : ||g||_2 <= 1}``.

Default instance (chosen for this example): nodes (0, 0) and (0, 1) fixed,
(1, 0) and (1, 1) free, all five bars that touch a free node, areas {1, 2},
``kappa = 1``, load (0, -1) at node (1, 0), ``C_max = 1``. Optimum ``2 + 2 sqrt 2``:
the bars (0,0)-(1,0) and (0,1)-(1,0) with area 2.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

import misdp as ms

TITLE = "Truss topology design with discrete bar areas (TT)"
REFERENCE = (
    "T. Gally, M. E. Pfetsch, S. Ulbrich, A Framework for Solving Mixed-Integer "
    "Semidefinite Programs, Optimization Online, April 2016, Section 9.1, problem "
    "(TT); S. Mars, Mixed-Integer Semidefinite Programming with an Application to "
    "Truss Topology Design, PhD thesis, FAU Erlangen-Nuernberg, 2013, Section 5.2 "
    "(b_e, model (5.1)), Section 5.3 (binary areas) and 5.3.1 (volume model (5.4))."
)
LATEX = r"""\begin{aligned}
\min\quad & \sum_{e \in E} \sum_{a \in \mathcal{A}} \ell_e\, a\, x_e^a \\
\text{s.t.}\quad & \begin{pmatrix} 2 \tau I_k & Q^\top \\ Q & A(x) \end{pmatrix}
  \succeq 0, \quad A(x) = \sum_{e \in E} \sum_{a \in \mathcal{A}} A_e\, a\, x_e^a, \\
& \sum_{a \in \mathcal{A}} x_e^a \le 1 \quad \forall e \in E, \\
& \tau \le C_{\max}, \quad x_e^a \in \{0, 1\} \quad \forall e \in E,\ a \in \mathcal{A}
\end{aligned}"""
EXPECTED_OPTIMUM: float | None = 2 + 2 * math.sqrt(2)
INSTANCE = r"""\paragraph{Data.} Nodes $V = ((0, 0), (0, 1), (1, 0), (1, 1))$, called
$v_0, \dots, v_3$ in this order; fixed nodes $F = \{0, 1\}$, free nodes $v_2, v_3$.
Bars $E = ((0, 2), (0, 3), (1, 2), (1, 3), (2, 3))$: bar $e$ joins $v_i$ and $v_j$ for
the $e$-th pair $(i, j)$, $e = 0, \dots, 4$. Areas $\mathcal{A} = (1, 2)$, $\kappa = 1$,
$C_{\max} = 1$. One load, so $k = 1$ and $I_k = 1$: $Q = (0, -1, 0, 0)^\top$, the $x$
and $y$ components at $v_2$, then at $v_3$ (the force $(0, -1)$ at node $(1, 0)$).
Here $\ell_e = \|v_i - v_j\|_2$ and $A_e = b_e b_e^\top$, where $b_e$ has two
components per free node in the order of $Q$:
$b_e(v_i) = \sqrt{\kappa}\, (v_i - v_j) / \|v_i - v_j\|_2^{3/2}$ and
$b_e(v_j) = -b_e(v_i)$ at the free ends of bar $e$, and 0 elsewhere.
\paragraph{Names.} $x_e^a$ is the binary variable \verb|x_{e}_{t}|, where \verb|{e}|
stands for the number $e$ and \verb|{t}| for the position $t$ of $a$ in $\mathcal{A}$
counted from 0 (for example \verb|x_0_1| is bar 0 with area 2); $\tau$ is the
continuous variable \verb|tau|."""
VARIABLE_NAMES: dict[str, str] = {"x_e^a": "x_{e}_{t}", r"\tau": "tau"}

NODES = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0))
FIXED = (0, 1)
LOAD = (0.0, -1.0, 0.0, 0.0)  # (x, y) per free node, in node order


def build(
    nodes: Sequence[Sequence[float]] = NODES,
    fixed: Sequence[int] = FIXED,
    load: npt.ArrayLike = LOAD,
    *,
    bars: Sequence[tuple[int, int]] | None = None,
    areas: Sequence[float] = (1.0, 2.0),
    cmax: float = 1.0,
    kappa: float = 1.0,
) -> ms.Model:
    """Build the volume-minimizing truss model (TT).

    Parameters
    ----------
    nodes : sequence of coordinate tuples
        Node positions, all of the same dimension ``d`` (2 or 3).
    fixed : sequence of int
        Indices of the fixed nodes; the others are free.
    load : array_like, shape (d * n_free,) or (d * n_free, k)
        ``Q``: the coordinates per free node in node order, one column per load.
    bars : sequence of (int, int), optional
        Ground structure; default: every node pair with at least one free node.
    areas : sequence of float, optional
        The available cross-sectional areas.
    cmax : float, optional
        Upper bound on the compliance.
    kappa : float, optional
        Young's modulus.

    Returns
    -------
    Model
        The model ``truss_topology``.
    """
    coords = np.asarray(nodes, dtype=float)
    count, dim = coords.shape
    fixed_set = set(fixed)
    free = [v for v in range(count) if v not in fixed_set]
    slot = {v: dim * i for i, v in enumerate(free)}
    dof = dim * len(free)
    Q = np.asarray(load, dtype=float).reshape(dof, -1)
    loads = Q.shape[1]
    if bars is None:
        bars = [(i, j) for i in range(count) for j in range(i + 1, count)]
        bars = [(i, j) for i, j in bars if i in slot or j in slot]

    m = ms.Model("truss_topology")
    tau = m.add_var("tau")
    size = loads + dof
    corner = np.zeros((size, size))
    corner[:loads, :loads] = 2 * np.eye(loads)
    constant = np.zeros((size, size))
    constant[loads:, :loads] = Q
    constant[:loads, loads:] = Q.T

    stiffness = []
    volume = []
    per_bar = []
    for e, (i, j) in enumerate(bars):
        diff = coords[i] - coords[j]
        length = float(np.linalg.norm(diff))
        b = np.zeros(size)
        for v, sign in ((i, 1.0), (j, -1.0)):
            if v in slot:
                start = loads + slot[v]
                b[start : start + dim] = sign * math.sqrt(kappa) * diff / length**1.5
        x = [m.add_var(f"x_{e}_{t}", vtype="binary") for t in range(len(areas))]
        per_bar.append(ms.quicksum(x))
        for a, var in zip(areas, x, strict=True):
            stiffness.append(var * (a * np.outer(b, b)))
            volume.append(length * a * var)

    m.add_constraint(
        tau * corner + ms.quicksum(stiffness) + constant >> 0,
        name="compliance_lmi",
    )
    m.add_constraint((areas_used <= 1 for areas_used in per_bar), name="one_area")
    m.add_constraint(tau <= cmax, name="compliance_bound")
    m.optimize(ms.quicksum(volume))
    return m
