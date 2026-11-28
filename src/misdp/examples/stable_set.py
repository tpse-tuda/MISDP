"""Stable set example of the project slides (default: path P3, optimum 3).

The code is the slide example; on the default path 0-1-2 it compiles to the IR
fixture ``STABLE_SET_P3``.

Note: ``X = I`` satisfies every constraint for every graph, so the optimum is
the number of nodes, not the stability number of the graph (C5 gives 5, not 2).
An exact stable set model needs ``rank(X) = 1`` (out of scope) or a different
formulation.
"""

from __future__ import annotations

from typing import Any

import misdp as ms
from misdp.examples._graph import nodes_and_edges

TITLE = "Stable set (slide example)"
REFERENCE = (
    "Project slides, Pfetsch 2026 (minimal example); misdp master plan section 1."
)
LATEX = r"""\begin{aligned}
\max\quad & \operatorname{tr}(X) \\
\text{s.t.}\quad & X \succeq 0, \\
& X_{uv} = 0 \quad \forall \{u,v\} \in E, \\
& X \in \{0, 1\}^{n \times n} \text{ symmetric}
\end{aligned}"""
EXPECTED_OPTIMUM: float | None = 3.0
INSTANCE = r"""\paragraph{Data.} The path $0 - 1 - 2$: $n = 3$ nodes $0, \dots, n - 1$
and the edges $E = \{(0, 1), (1, 2)\}$.
\paragraph{Names.} $X$ is a symmetric binary matrix variable \verb|X| with the labels
$0, \dots, n - 1$; its entry $X_{uv}$, $u \ge v$, is \verb|X[{u},{v}]|, where
\verb|{u}| and \verb|{v}| stand for the numbers $u$ and $v$ (for example
\verb|X[1,0]| is $X_{10}$)."""
VARIABLE_NAMES: dict[str, str] = {"X": "X[{u},{v}]"}

PATH_P3 = ((0, 1), (1, 2))


def build(graph: Any = PATH_P3, n: int | None = None) -> ms.Model:
    """Build the slide's stable set model on ``graph``.

    Parameters
    ----------
    graph : edge list or networkx graph, optional
        Edges ``(u, v)`` with nodes ``0 .. n - 1``, or a networkx graph whose
        nodes are ``int`` or ``str``. Default: the path 0-1-2.
    n : int, optional
        Number of nodes of an edge list; default: largest node plus one.

    Returns
    -------
    Model
        The model ``stable_set``; its optimum is the number of nodes.
    """
    nodes, edges = nodes_and_edges(graph, n)
    m = ms.Model("stable_set")
    X = m.add_matrix_var(nodes, vtype="binary", name="X")
    m.add_constraint(X >> 0, name="psd")
    m.add_constraint(
        (X[u, v] == 0 for u, v, _ in edges),
        name="edge",
        latex=r"X_{uv} = 0 \quad \forall \{u,v\} \in E",
    )
    m.optimize(ms.trace(X), sense="max")
    return m
