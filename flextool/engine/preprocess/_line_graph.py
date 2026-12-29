"""The graph of the DC power-flow lines: its connected networks, its bridges and the shortest paths in it."""
from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping


def network_of(nodes: Iterable[str], lines: Iterable[tuple[str, str]]) -> dict[str, str]:
    """``{node: the first node by name of its connected network}`` of the graph *nodes*, *lines* ``(node, node)``.  A line
    with an end that is not one of *nodes* is left out."""
    parent = {n: n for n in nodes}

    def root(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a, b in lines:
        if a in parent and b in parent:
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {n: root(n) for n in parent}


def bridges(lines: Iterable[tuple[str, str, str]]) -> set[str]:
    """The names of the lines ``(name, node, node)`` whose outage splits their network: no other path joins their two
    nodes.  Two lines between the same nodes are a path for each other."""
    ends: dict[str, list[tuple[str, str]]] = {}
    for name, a, b in lines:
        ends.setdefault(a, []).append((name, b))
        ends.setdefault(b, []).append((name, a))
    order: dict[str, int] = {}
    low: dict[str, int] = {}
    found: set[str] = set()
    for start in sorted(ends):
        if start in order:
            continue
        order[start] = low[start] = len(order)
        # Depth first: (node, the line that led to it, the lines still to follow).
        stack = [(start, None, iter(ends[start]))]
        while stack:
            node, via, todo = stack[-1]
            for name, other in todo:
                if name == via:
                    continue
                if other in order:
                    low[node] = min(low[node], order[other])
                else:
                    order[other] = low[other] = len(order)
                    stack.append((other, name, iter(ends[other])))
                    break
            else:
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    low[parent] = min(low[parent], low[node])
                    if low[node] > order[parent]:
                        found.add(via)
    return found


def shortest_from(start: str, neighbours: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """``{node: length of the shortest path from *start*}`` of the nodes it can reach; *neighbours* ``{node: {node: length of the line between
    them}}``, lengths of 0 or above."""
    found: dict[str, float] = {}
    todo = [(0.0, start)]
    while todo:
        length, node = heapq.heappop(todo)
        if node in found:
            continue
        found[node] = length
        for other, further in neighbours.get(node, {}).items():
            if other not in found:
                heapq.heappush(todo, (length + further, other))
    return found


__all__ = ["bridges", "network_of", "shortest_from"]
