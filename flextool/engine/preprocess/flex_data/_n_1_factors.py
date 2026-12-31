"""The factors of the N-1 security rows: how the flows of the monitored lines change with each outage.

With the DC power flow the flow of every line is linear in the power injected at the nodes.  Per connected network, with the
incidence matrix A (line, node; +1 at the first node, −1 at the second) and the susceptances b::

    Φ = diag(b)·A · (Aᵀ·diag(b)·A)⁻¹      the reference node left out of the inverse; its column is 0

Φ[l,n] is the share of a power injected at n (and taken out at the reference node) that flows on l;
φ[l,k] = Φ[l,i] − Φ[l,j] the share of a power sent from i to j, the end nodes of line k.

An outage of the share ``a`` of the susceptance of line k (one of its n circuits: 1/n; all of it: 1) leaves::

    f_l + λ[l,k] · f_k ,   λ[l,k] = a·φ[l,k] / (1 − a·φ[k,k])          on another line l
    μ[k] · f_k         ,   μ[k]   = (1 − a) / (1 − a·φ[k,k])            on the circuits of k that are left (1 − a of its rating)

with the flows f before the outage.  1 − a·φ[k,k] is 0 only when all of k fails and no other path joins its nodes: such an
outage splits the network (:func:`~flextool.engine.preprocess._line_graph.bridges`, found on the graph) and has no factor.

A line *beside* the network (a new line that may not be built) has a row of Φ too: the flow that its susceptance and the angles of its nodes would
give, while it carries nothing.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from flextool.engine.preprocess._line_graph import network_of

#: A factor below this is the rounding of a zero (a line that the outage does not reach).
ZERO = 1e-9


@lru_cache(maxsize=64)
def transfer_factors(nodes: tuple[str, ...], lines: tuple[tuple[str, str, str, float], ...],
                     beside: tuple[tuple[str, str, str, float], ...] = ()) -> np.ndarray:
    """``Φ[line, node]`` of the *lines* ``(name, first node, second node, susceptance)`` in the order given; the
    reference of each connected network is its first node by name (a difference of two columns does not depend on it).  After them the rows of
    the lines *beside* the network, susceptance · (angle of the first node − angle of the second); where their nodes are in two networks,
    each angle is that to the reference of its own."""
    index = {n: i for i, n in enumerate(nodes)}
    out = np.zeros((len(lines) + len(beside), len(nodes)))
    network = network_of(nodes, [(a, b) for _name, a, b, _s in lines])
    members: dict[str, list[int]] = {}
    for n in nodes:
        members.setdefault(network[n], []).append(index[n])
    rows: dict[str, list[int]] = {}
    for r, (_name, a, _b, _s) in enumerate(lines):
        rows.setdefault(network[a], []).append(r)
    for first, at in rows.items():
        others = [i for i in members[first] if i != index[first]]
        column = {i: c for c, i in enumerate(others)}
        flow = np.zeros((len(at), len(others)))         # diag(b)·A
        laplacian = np.zeros((len(others), len(others)))
        for r, line in enumerate(at):
            _name, a, b, susceptance = lines[line]
            i, j = column.get(index[a]), column.get(index[b])
            if i is not None:
                flow[r, i] += susceptance
                laplacian[i, i] += susceptance
            if j is not None:
                flow[r, j] -= susceptance
                laplacian[j, j] += susceptance
            if i is not None and j is not None:
                laplacian[i, j] -= susceptance
                laplacian[j, i] -= susceptance
        # The matrix is symmetric: Φ = flow · L⁻¹ is the solution of L · Φᵀ = flowᵀ.
        out[np.ix_(at, others)] = np.linalg.solve(laplacian, flow.T).T
        ends = np.zeros((len(beside), len(others)))
        for r, (_name, a, b, susceptance) in enumerate(beside):
            for n, sign in ((a, 1.0), (b, -1.0)):
                if (i := column.get(index[n])) is not None:
                    ends[r, i] += sign * susceptance
        if ends.any():
            out[np.ix_(range(len(lines), len(out)), others)] = np.linalg.solve(laplacian, ends.T).T
    out.setflags(write=False)
    return out


def outage_factors(phi: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(λ[l,k], μ[k])`` of the outages of the share ``share[k]`` of the lines k of ``phi[l,k]`` = φ (every line l by
    every line k, square).  λ[k,k] is 0; the caller leaves out the outages that split the network (NaN here)."""
    own = np.diagonal(phi)
    with np.errstate(divide="ignore", invalid="ignore"):
        rest = 1.0 - share * own
        factor = share * phi / rest
        left = (1.0 - share) / rest
    factor[np.abs(factor) < ZERO] = 0.0
    np.fill_diagonal(factor, 0.0)
    return factor, left


__all__ = ["ZERO", "outage_factors", "transfer_factors"]
