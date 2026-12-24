"""The greedy convex-hull pick computed the slow, obvious way: every candidate's hull distance recomputed at every
step.  Tests compare ``greedy_convex_hull_clustering`` (which recomputes lazily) with it."""

from __future__ import annotations

import numpy as np

from flextool.representative_periods.weights import distance_to_hull


def uncached_greedy_hull(C: np.ndarray, n_rp: int) -> list[int]:
    """The first pick is the column furthest from the mean, each next one the column furthest from the convex hull
    of the picks so far (ties to the earlier column)."""
    mean = C.mean(axis=1)
    picks = [int(np.argmax(np.linalg.norm(C - mean[:, None], axis=0)))]
    while len(picks) < n_rp:
        dist = np.array([-1.0 if d in picks else distance_to_hull(C[:, picks], C[:, d])[0]
                         for d in range(C.shape[1])])
        picks.append(int(np.argmax(dist)))
    return picks
