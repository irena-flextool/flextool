"""The most reserve that the lines can carry to the node of an outage: a linear program for each step, for the check of a solution and for the results."""
from __future__ import annotations

import highspy
import numpy as np

#: The steps that are solved together (they have nothing in common).
TOGETHER = 500
#: A dual, MW of reserve per MW of room on a line, below this is the rounding of 0.
_NO_DUAL = 1e-9


def most_deployed(per_mw: np.ndarray, held: np.ndarray, most: np.ndarray, forward: np.ndarray, back: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``y`` ``[node, step]`` MW with the largest sum in each step, and ``[line, step]``, whether the line keeps it from being larger::

        Σ_n y[n,t] ≤ most[t],   0 ≤ y[n,t] ≤ held[n,t],   −back[l,t] ≤ Σ_n per_mw[l,n] · y[n,t] ≤ forward[l,t]

    *forward*, *back* ``[line, step]``: the room of each line beside its flow before the outage; below 0 (the noise of a solution that is at the
    rating) it is 0.  Never more than *held*, and 0 everywhere is always possible.  The limits of the lines of the second (those with a dual) are enough: with them
    alone the sum is no larger.

    Each step is counted in units of its own *most*, so that the solver sees numbers around 1 whatever the size of the outage.  Steps that it cannot solve together are solved one by one; one
    that it cannot solve then has the largest part of *held* that the lines carry in proportion, less than can come perhaps, and every line that some deployment can fill in the second."""
    out, limiting = np.zeros_like(held), np.zeros(forward.shape, dtype=bool)
    forward, back, most = (np.maximum(x, 0.0) for x in (forward, back, most))
    for first in range(0, held.shape[1], TOGETHER):
        steps = np.arange(first, min(first + TOGETHER, held.shape[1]))
        steps = steps[most[steps] > 0.0]

        def of(at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return np.clip(held[:, at] / most[at], 0.0, 1.0), forward[:, at] / most[at], back[:, at] / most[at]

        together = _solve(per_mw, *of(steps)) if len(steps) > 0 else None
        found = [(steps, together)] if together is not None else [(at, _solve(per_mw, *of(at)) or _in_proportion(per_mw, *of(at))) for at in steps[:, None]]
        for at, (shares, full) in found:
            out[:, at], limiting[:, at] = shares * most[at], full
    return out, limiting


def _that_can_be_full(per_mw: np.ndarray, held: np.ndarray, forward: np.ndarray, back: np.ndarray) -> np.ndarray:
    """``[line, step]``: the lines that some deployment of the reserve, 1 in all, can fill."""
    up, down = (np.minimum(np.maximum(sign * per_mw, 0.0) @ held, np.maximum(sign * per_mw, 0.0).max(axis=1)[:, None]) for sign in (1.0, -1.0))
    return (up > forward) | (down > back)


def _in_proportion(per_mw: np.ndarray, held: np.ndarray, forward: np.ndarray, back: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The results of :func:`_solve` for a step without its solution."""
    even = held / np.maximum(held.sum(axis=0), 1.0)
    flow = per_mw @ even
    part = np.where(flow > 0.0, forward, back) / np.where(flow == 0.0, 1.0, np.abs(flow))
    return even * np.where(flow == 0.0, 1.0, np.minimum(part, 1.0)).min(axis=0, initial=1.0), _that_can_be_full(per_mw, held, forward, back)


def _solve(per_mw: np.ndarray, held: np.ndarray, forward: np.ndarray, back: np.ndarray) -> "tuple[np.ndarray, np.ndarray] | None":
    """The linear program of :func:`most_deployed` with 1 for *most* in each step; None where the solver has no solution."""
    nodes, steps = held.shape
    line, step = np.nonzero(_that_can_be_full(per_mw, held, forward, back))
    problem = highspy.HighsLp()
    problem.num_col_, problem.num_row_ = nodes * steps, steps + len(line)
    problem.sense_ = highspy.ObjSense.kMaximize
    problem.col_cost_ = np.ones(nodes * steps)
    problem.col_lower_, problem.col_upper_ = np.zeros(nodes * steps), held.T.ravel()      # step by step
    problem.row_lower_ = np.concatenate([np.full(steps, -highspy.kHighsInf), -back[line, step]])
    problem.row_upper_ = np.concatenate([np.ones(steps), forward[line, step]])
    problem.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    problem.a_matrix_.start_ = np.arange(0, nodes * (steps + len(line)) + 1, nodes)
    problem.a_matrix_.index_ = (np.concatenate([np.arange(steps), step])[:, None] * nodes + np.arange(nodes)).ravel()
    problem.a_matrix_.value_ = np.concatenate([np.ones(nodes * steps), per_mw[line].ravel()])
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.passModel(problem)
    solver.run()
    if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        return None
    found = solver.getSolution()
    limiting = np.zeros(forward.shape, dtype=bool)
    limiting[line, step] = np.abs(np.array(found.row_dual)[steps:]) > _NO_DUAL
    return np.clip(np.array(found.col_value).reshape(steps, nodes).T, 0.0, held), limiting


__all__ = ["most_deployed"]
