"""Minimum k-partitioning with bounded part sizes (Eisenblaetter's MISDP model).

Formulation (Min-k) and size constraint (4) of Gally, Pfetsch, Ulbrich (2016),
Section 9.3: binary ``Y_ij`` (``i < j``) is 1 iff nodes ``i`` and ``j`` lie in
the same part; the diagonal of ``Y`` is the constant 1, as in the paper ("only
upper triangular entries without the diagonal as variables"). The PSD condition
allows at most ``k`` non-empty parts.

Default instance: the clique K6 with edge weight ``|i - j|`` (the paper's clique
graph class, Section 10.1.3), ``k = 3``, unit node weights and part sizes in
``[floor(n/k), ceil(n/k)] = [2, 2]``. Optimum 3: parts {0, 1}, {2, 3}, {4, 5}.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

import misdp as ms
from misdp.examples._graph import nodes_and_edges

TITLE = "Minimum k-partitioning (Eisenblaetter's MISDP)"
REFERENCE = (
    "T. Gally, M. E. Pfetsch, S. Ulbrich, A Framework for Solving Mixed-Integer "
    "Semidefinite Programs, Optimization Online, April 2016, Section 9.3, problem "
    "(Min-k) and constraint (4); model of A. "
    "Eisenblaetter, The semidefinite relaxation of the k-partition polytope is strong, "
    "IPCO 2002, LNCS 2337, 273-290. Default instance: clique graph class of "
    "Section 10.1.3."
)
LATEX = r"""\begin{aligned}
\min\quad & \sum_{1 \le i < j \le n} C_{ij} Y_{ij} \\
\text{s.t.}\quad & -\tfrac{1}{k-1} J + \tfrac{k}{k-1} Y \succeq 0, \\
& Y_{ii} = 1, \quad Y \in \mathcal{S}^n \cap \{0, 1\}^{n \times n}, \\
& \ell \le \sum_{j=1}^{n} w_j Y_{ij} \le u \quad \forall i = 1, \dots, n
\end{aligned}"""
EXPECTED_OPTIMUM: float | None = 3.0
INSTANCE = r"""\paragraph{Data.} The clique $K_6$ with edge weight $|i - j|$: $n = 6$
nodes $0, \dots, n - 1$ (the index $i$ of the formulation runs over these), $k = 3$,
$C = \begin{pmatrix}
  0 & 1 & 2 & 3 & 4 & 5 \\
  1 & 0 & 1 & 2 & 3 & 4 \\
  2 & 1 & 0 & 1 & 2 & 3 \\
  3 & 2 & 1 & 0 & 1 & 2 \\
  4 & 3 & 2 & 1 & 0 & 1 \\
  5 & 4 & 3 & 2 & 1 & 0
\end{pmatrix}$,
node weights $w = (1, 1, 1, 1, 1, 1)$, $\ell = 2$, $u = 2$; $J$ is the $n \times n$
matrix of all ones.
\paragraph{Names.} $Y_{ij}$ for $0 \le i < j \le n - 1$ is the binary variable
\verb|Y_{i}_{j}|, where \verb|{i}| and \verb|{j}| stand for the numbers $i$ and $j$
(for example \verb|Y_0_1|)."""
VARIABLE_NAMES: dict[str, str] = {"Y_{ij}": "Y_{i}_{j}"}

CLIQUE_K6 = tuple((i, j, float(j - i)) for i in range(6) for j in range(i + 1, 6))


def build(
    graph: Any = CLIQUE_K6,
    k: int = 3,
    *,
    n: int | None = None,
    node_weights: Sequence[float] | None = None,
    lower: float | None = 2.0,
    upper: float | None = 2.0,
) -> ms.Model:
    """Build the minimum k-partitioning model of a weighted graph.

    Parameters
    ----------
    graph : edge list or networkx graph, optional
        Edges ``(u, v, weight)`` or ``(u, v)`` (weight 1) with nodes
        ``0 .. n - 1``, or a networkx graph (edge attribute ``"weight"``).
        Self-loops are always inside a part and are ignored.
    k : int, optional
        Maximum number of parts, at least 2.
    n : int, optional
        Number of nodes of an edge list; default: largest node plus one.
    node_weights : sequence of float, optional
        Node weights ``w`` in node order; default: all 1.
    lower, upper : float or None, optional
        Bounds ``l`` and ``u`` on the weight of the part of every node; ``None``
        drops that side of constraint (4). The default 2 belongs to the default
        instance (``floor(n/k) = ceil(n/k) = 2``); pass ``None`` for other graphs
        unless you want that bound.

    Returns
    -------
    Model
        The model ``min_k_partitioning``.
    """
    if k < 2:
        raise ValueError(f"k must be at least 2, got {k}")
    nodes, edges = nodes_and_edges(graph, n)
    count = len(nodes)
    position = {node: i for i, node in enumerate(nodes)}
    w = [1.0] * count if node_weights is None else [float(x) for x in node_weights]
    if len(w) != count:
        raise ValueError(f"{len(w)} node weights for {count} nodes")

    m = ms.Model("min_k_partitioning")
    pair = {
        (i, j): m.add_var(f"Y_{i}_{j}", vtype="binary")
        for i in range(count)
        for j in range(i + 1, count)
    }

    def entry(i: int, j: int) -> ms.Var | float:
        return 1.0 if i == j else pair[min(i, j), max(i, j)]

    Y = ms.matrix([[entry(i, j) for j in range(count)] for i in range(count)])
    J = np.ones((count, count))
    m.add_constraint(-1 / (k - 1) * J + k / (k - 1) * Y >> 0, name="psd")

    part_weight = [
        ms.quicksum(w[j] * entry(i, j) for j in range(count)) for i in range(count)
    ]
    if lower is not None:
        m.add_constraint((p >= lower for p in part_weight), name="size_lb")
    if upper is not None:
        m.add_constraint((p <= upper for p in part_weight), name="size_ub")

    cost = []
    for u, v, weight in edges:
        i, j = position[u], position[v]
        if i != j:
            cost.append(weight * entry(i, j))
    m.optimize(ms.quicksum(cost))
    return m
