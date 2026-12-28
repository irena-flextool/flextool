"""The graph of the DC power-flow lines: its connected networks."""
from __future__ import annotations

from collections.abc import Iterable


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


__all__ = ["network_of"]
