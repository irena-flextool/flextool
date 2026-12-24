"""Convex weight fitting.

Implements the weight computation from the hull clustering paper:
for each base period, find the convex combination of representative periods
that best approximates it (minimum L2 error), solved exactly.
"""

import numpy as np


#: The most passive-set changes :func:`fit_convex_weights` makes before it reports the fit as not converged.  The
#: active-set method ends in at most a few times ``n_rp`` changes; the cap only guards against cycling on
#: degenerate (affinely dependent) representatives.
_MAX_ACTIVE_SET_STEPS_PER_RP = 20
#: A weight at or below this is zero (it leaves the set of used representatives).
_ZERO_WEIGHT = 1e-12


def _simplex_ls_on(Q: np.ndarray, b: np.ndarray, passive: list[int]) -> np.ndarray:
    """Minimise ``½ zᵀQ_P z − b_Pᵀz`` subject to ``Σ z = 1`` over the indices *passive* (no sign constraint): the
    KKT system ``[[Q_P, 1], [1ᵀ, 0]] [z; ν] = [b_P; 1]``, solved by least squares so that affinely dependent
    representatives (a singular ``Q_P``) still give a minimiser."""
    k = len(passive)
    kkt = np.zeros((k + 1, k + 1))
    kkt[:k, :k] = Q[np.ix_(passive, passive)]
    kkt[:k, k] = 1.0
    kkt[k, :k] = 1.0
    rhs = np.concatenate([b[passive], [1.0]])
    sol, *_ = np.linalg.lstsq(kkt, rhs, rcond=None)
    return sol[:k]


def fit_convex_weights(R: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Find convex weights w that minimize ||R @ w - c||^2 s.t. w in simplex.

    An exact active-set method (Lawson–Hanson on the simplex): start from the representative nearest to *c*;
    repeatedly solve the equality-constrained least squares on the passive (used) set, step back to the boundary
    when a weight would turn negative and drop it, and add the unused representative whose reduced gradient is
    most negative, until the KKT conditions hold: the gradient ``Rᵀ(Rw − c)`` equal (``μ``) on the used
    representatives and not below ``μ`` on the others.  ``n_rp`` is small, so each step is a tiny dense solve.
    If the KKT conditions are not met within the step cap, the best weights found are returned and a warning
    names the violation.

    Args:
        R: Matrix of representative period feature vectors, shape (n_features, n_rp).
        c: Feature vector of the base period to approximate, shape (n_features,).

    Returns:
        Weight vector w of length n_rp, with w >= 0 and sum(w) = 1.
    """
    n_rp = R.shape[1]
    if n_rp == 1:
        return np.array([1.0])
    Q = R.T @ R
    b = R.T @ c
    scale = max(1.0, float(np.abs(Q).max()), float(np.abs(b).max()))
    tol = 1e-12 * scale
    w = np.zeros(n_rp)
    first = int(np.argmin(np.linalg.norm(R - c[:, None], axis=0)))
    w[first] = 1.0
    passive = [first]
    violation = 0.0
    for _step in range(_MAX_ACTIVE_SET_STEPS_PER_RP * n_rp):
        grad = Q @ w - b
        mu = float(grad[passive].mean())
        reduced = grad - mu
        reduced[passive] = 0.0
        j = int(np.argmin(reduced))
        violation = -float(reduced[j])
        if violation <= tol:
            return w
        passive.append(j)
        # Inner loop: move toward the passive-set optimum, dropping weights that reach zero on the way.
        while True:
            z = _simplex_ls_on(Q, b, passive)
            if np.all(z > 0.0):
                w = np.zeros(n_rp)
                w[passive] = z
                break
            current = w[passive]
            ratios = np.full(len(passive), np.inf)
            blocking = z <= 0.0
            ratios[blocking] = current[blocking] / (current[blocking] - z[blocking])
            stop = int(np.argmin(ratios))
            moved = current + ratios[stop] * (z - current)
            # The blocking weight leaves the passive set (always, so the inner loop ends), with any other weight
            # the step brought to zero.
            keep = [i for i in range(len(passive)) if i != stop and moved[i] > _ZERO_WEIGHT]
            w = np.zeros(n_rp)
            w[[passive[i] for i in keep]] = moved[keep]
            w /= w.sum()
            passive = [passive[i] for i in keep]
    print(f"Warning: the convex weights of a base period did not converge (optimality violated by "
          f"{violation:.3g}); its weights are the best found.")
    return w


def distance_to_hull(R: np.ndarray, c: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute the L2 distance from point c to the convex hull of columns of R.

    Args:
        R: Matrix of representative period feature vectors, shape (n_features, n_rp).
        c: Feature vector to measure distance from, shape (n_features,).

    Returns:
        (distance, weights): the L2 distance and the optimal weight vector.
    """
    w = fit_convex_weights(R, c)
    residual = R @ w - c
    dist = np.linalg.norm(residual)
    return dist, w


def compute_weight_matrix(
    C: np.ndarray, rep_indices: list[int]
) -> np.ndarray:
    """Compute the full weight matrix W for all base periods.

    Args:
        C: Clustering matrix, shape (n_features, n_base_periods).
        rep_indices: Indices of selected representative periods.

    Returns:
        Weight matrix W of shape (n_base_periods, n_rp),
        where W[d, r] is the weight of representative period r for base period d.
        Each row sums to 1 and all entries >= 0.
    """
    n_base = C.shape[1]
    n_rp = len(rep_indices)
    R = C[:, rep_indices]
    W = np.zeros((n_base, n_rp))

    for d in range(n_base):
        W[d, :] = fit_convex_weights(R, C[:, d])

    return W
