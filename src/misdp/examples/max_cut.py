"""Max-Cut as an MISDP with one binary variable per node pair (default: C5, optimum 4).

``X = (x_u x_v)`` for a cut vector ``x`` in ``{-1, 1}^n`` has unit diagonal, is
PSD, and ``X_uv = 1 - 2 z_uv`` where ``z_uv = 1`` iff the edge ``uv`` is cut.
Conversely a PSD matrix with unit diagonal and entries in ``{-1, 1}`` is
``x x^T``, so the model is exact. Known optima: triangle 2, C5 4, K4 4.

``X`` is the matrix expression ``X(z)`` in the binary variables, not a matrix
variable with linking rows: the same model with fewer variables, and the
brute-force oracle can enumerate it.
"""

from __future__ import annotations

from typing import Any

import misdp as ms
from misdp.examples._graph import nodes_and_edges

TITLE = "Max-Cut with binary pair variables"
REFERENCE = (
    "Project briefing (team briefing 20.10.2026), WP4 task 4. The {-1, 1} matrix "
    "model of Max-Cut is standard, see e.g. Rendl, Rinaldi, Wiegele, Math. Program. "
    "121 (2010) 307-335."
)
LATEX = r"""\begin{aligned}
\max\quad & \sum_{\{u,v\} \in E} z_{uv} \\
\text{s.t.}\quad & X \succeq 0, \quad X_{vv} = 1 \quad \forall v \in V, \\
& X_{uv} = 1 - 2 z_{uv} \quad \forall u < v, \\
& z_{uv} \in \{0, 1\} \quad \forall u < v
\end{aligned}"""
EXPECTED_OPTIMUM: float | None = 4.0
INSTANCE = r"""\paragraph{Data.} The cycle $C_5$: $n = 5$ nodes $0, \dots, n - 1$ and
the edges $E = \{(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)\}$.
\paragraph{Names.} $z_{uv}$ for $0 \le u < v \le n - 1$ (every node pair, not only the
edges; the edge $(4, 0)$ is the pair $(0, 4)$) is the binary variable
\verb|z_{u}_{v}|, where \verb|{u}| and \verb|{v}| stand for the numbers $u$ and $v$
(for example \verb|z_0_1|)."""
VARIABLE_NAMES: dict[str, str] = {"z_{uv}": "z_{u}_{v}"}

CYCLE_C5 = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0))


def build(graph: Any = CYCLE_C5, n: int | None = None) -> ms.Model:
    """Build the Max-Cut model of ``graph`` (unweighted: each cut edge counts 1).

    Parameters
    ----------
    graph : edge list or networkx graph, optional
        Edges ``(u, v)`` with nodes ``0 .. n - 1``, or a networkx graph.
        Default: the cycle C5. Self-loops are never cut and are ignored.
    n : int, optional
        Number of nodes of an edge list; default: largest node plus one.

    Returns
    -------
    Model
        The model ``max_cut``.
    """
    nodes, edges = nodes_and_edges(graph, n)
    position = {node: i for i, node in enumerate(nodes)}
    count = len(nodes)
    m = ms.Model("max_cut")
    z = {
        (i, j): m.add_var(f"z_{i}_{j}", vtype="binary")
        for i in range(count)
        for j in range(i + 1, count)
    }

    def entry(i: int, j: int) -> ms.LinExpr | float:
        return 1.0 if i == j else 1 - 2 * z[min(i, j), max(i, j)]

    X = ms.matrix([[entry(i, j) for j in range(count)] for i in range(count)])
    m.add_constraint(X >> 0, name="psd")
    cut = [z[min(i, j), max(i, j)] for i, j in _positions(edges, position)]
    m.optimize(ms.quicksum(cut), sense="max")
    return m


def _positions(edges: Any, position: dict[Any, int]) -> list[tuple[int, int]]:
    pairs = [(position[u], position[v]) for u, v, _ in edges]
    return [(i, j) for i, j in pairs if i != j]
