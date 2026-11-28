"""Graph input for the graph examples: a plain edge list or a networkx graph."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

Node = int | str


def nodes_and_edges(
    graph: Any, n: int | None = None
) -> tuple[list[Node], list[tuple[Node, Node, float]]]:
    """Return the node labels and the weighted edges ``(u, v, weight)`` of ``graph``.

    ``graph`` is either a networkx graph (anything with ``nodes`` and ``edges``;
    the weight is the edge attribute ``"weight"``, default 1) or an iterable of
    ``(u, v)`` or ``(u, v, weight)`` tuples with integer nodes. For an edge list
    the nodes are ``0 .. n - 1``; ``n`` defaults to the largest node plus one.
    networkx is never imported here.
    """
    if hasattr(graph, "nodes") and hasattr(graph, "edges"):
        if n is not None:
            raise ValueError("n is only used with an edge list, not with a graph")
        nodes = list(graph.nodes)
        edges = [(u, v, float(w)) for u, v, w in graph.edges(data="weight", default=1)]
        return nodes, edges
    edges = [_edge(e) for e in graph]
    largest = max((max(u, v) for u, v, _ in edges), default=-1)
    count = largest + 1 if n is None else n
    if count < largest + 1:
        raise ValueError(f"n = {n}, but the edges use node {largest}")
    return list(range(count)), edges  # type: ignore[return-value]


def _edge(edge: Iterable[Any]) -> tuple[int, int, float]:
    u, v, *weight = edge
    if len(weight) > 1:
        raise ValueError(f"an edge is (u, v) or (u, v, weight), not {tuple(edge)!r}")
    return int(u), int(v), float(weight[0]) if weight else 1.0
