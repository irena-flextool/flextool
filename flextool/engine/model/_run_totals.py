"""Limits that are a total from the start of the run up to the end of a period, which the solves of the run use up one
after the other: the cumulative price ladder (``model._commodity_ladder``) and ``co2_max_total`` (``model.core._co2``).

Both count an amount for the time it stands for (:func:`represented_weights`), share a total by the time reached so far
(:func:`open_totals`; the periods and their shares: ``run_periods``, ``preprocess._period_reach``) and have one row per
total and scenario path (:func:`total_rows`).  What the solves before this one realized, and what the difference may be, is
the family's own (its EQ. header).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple

import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._common import _has_rows, _period_branch_pairs, branch_periods_inherit, leaf_rows
from flextool.engine.preprocess._total_periods import stretch_shares


def branch_anchors(d) -> dict[str, str]:
    """``{forecast branch period: its period}``."""
    pairs = _period_branch_pairs(d)
    return dict(pairs.select(pl.col("br", "anchor").cast(pl.Utf8)).iter_rows()) if pairs is not None else {}


def by_period(d, column: str) -> dict[str, float]:
    """``{period of the run: value}`` of a column of ``run_periods`` (``_period_reach.run_periods_reached``)."""
    return dict(d.run_periods.select(pl.col("d").cast(pl.Utf8), column).iter_rows())


def represented_weights(d, periods: Iterable[str]) -> dict[str, float]:
    """``{period of the solve: years_represented / period_share · weight}``: the amount of real years that one unit of the
    period's solved steps stands for, times what its hours count for in this solve (``run_periods``).  Without the periods
    that count nothing.  A forecast branch period has its period's share, years and weight unless it has its own."""
    def values(param) -> dict[str, float]:
        rows = branch_periods_inherit(d, param.frame.select("d", "value"), ())
        return dict(rows.select(pl.col("d").cast(pl.Utf8), pl.col("value").cast(pl.Float64)).iter_rows())

    share, counts, anchor = values(d.p_period_share), by_period(d, "weight"), branch_anchors(d)
    years = getattr(d, "p_years_represented_d", None)
    years = values(years) if years is not None else {}
    weights = {p: years.get(p, 1.0) / share[p] * counts[anchor.get(p, p)] for p in periods}
    return {p: w for p, w in weights.items() if w > 0.0}


class OpenTotal(NamedTuple):
    """A total that has a row in this solve (:func:`open_totals`)."""

    key: tuple[str, ...]
    last: str                   # it is the total up to the end of this period
    leaf: str                   # the scenario path; "" without recourse
    allowed: float              # the part of it that belongs to the time reached so far
    periods: tuple[str, ...]    # the periods of the run up to *last*, in the order of time


def _scenario_paths(d, periods: Iterable[str]) -> dict[str, set[str]]:
    """``{leaf: those of *periods* that lie on its path}``; ``{"": all}`` without recourse."""
    paths: dict[str, set[str]] = {}
    if _has_rows(d_leaf := getattr(d, "d_leaf", None)):
        for p, leaf in d_leaf.select(pl.col("d", "leaf").cast(pl.Utf8)).iter_rows():
            if p in periods:
                paths.setdefault(leaf, set()).add(p)
    return paths or {"": set(periods)}


def open_totals(d, totals: Mapping[tuple[str, ...], Mapping[str, float]], order: Mapping[str, Sequence[str]],
                counted: Iterable[str], realized: Mapping[tuple[str, ...], Mapping[str, float]],
                falls: Callable[..., str]) -> list[OpenTotal]:
    """The totals that get a row in this solve, per scenario path, each with the part of it that the run may have used up by
    the time this solve reaches::

        allowed_k = Σ_{j ≤ k} (Q_j − Q_{j−1}) · F_j        F_j: _total_periods.stretch_shares

    *totals* ``{key: {period: total up to its end}}``, a forecast branch period where it has a total of its own; *order*
    ``{key[0]: the periods of the run in the order of time}``; *counted*: the periods of this solve whose amounts count
    (:func:`represented_weights`); *realized* ``{key: {period: amount}}`` of the solves before this one.

    A total has a row when a counted period lies before its end, and one of the periods that it adds to the total before it
    is counted or holds something realized (otherwise the row before says the same).  *falls* ``(key, (period, total),
    (period, total))`` gives the message of the input error that a total is lower than the one before it."""
    anchor, counted = branch_anchors(d), set(counted)
    years, reached = by_period(d, "years"), by_period(d, "reached")
    out: list[OpenTotal] = []
    for leaf, on_path in sorted(_scenario_paths(d, counted).items()):
        for key, given in totals.items():
            names = order[key[0]]
            position = {p: k for k, p in enumerate(names)}
            held = {position[anchor.get(p, p)] for p in counted}
            branch = {position[anchor[p]]: p for p in on_path if p in anchor}
            limits = [(k, given[name]) for k, p in enumerate(names) if (name := branch.get(k, p)) in given]
            for (k0, q0), (k1, q1) in zip(limits, limits[1:]):
                if q1 < q0:
                    raise FlexToolConfigError(
                        falls(key, (branch.get(k0, names[k0]), q0), (branch.get(k1, names[k1]), q1)))
            allowed, before, start, used = 0.0, 0.0, 0, realized.get(key, {})
            for (k, total), share in zip(limits, stretch_shares([k for k, _q in limits], names, years, reached)):
                allowed += (total - before) * share
                if min(held) <= k and any(j in held or names[j] in used for j in range(start, k + 1)):
                    out.append(OpenTotal(key, names[k], leaf, allowed, tuple(names[:k + 1])))
                before, start = total, k + 1
    return out


def total_rows(d, var, dtypes: Mapping[str, pl.DataType], order: Mapping[str, Sequence[str]],
               found: Mapping[tuple[str, ...], Iterable[str]], limits: Mapping[OpenTotal, float],
               ) -> "tuple[bool, tuple[str, ...], pl.DataFrame, pl.DataFrame] | None":
    """``(is_path, dims, cells, cap)`` of the rows of the totals *limits* ``{total: right side}``; None without a cell.

    ``dims`` = the key's columns (*dtypes* ``{column: dtype}``), ``d_last`` (the period of the total) and, with several
    scenario paths, ``leaf``; ``cells`` ``(*dims, d)``: the periods that each row sums, those of *found* ``{key: counted
    periods of the solve with a term}`` up to the total's; ``cap`` ``(*dims, value)``.  *var*: the variable of the terms
    (:func:`~flextool.engine.model._common.leaf_rows`)."""
    anchor, d_dtype = branch_anchors(d), (var if isinstance(var, pl.DataFrame) else var.frame).schema["d"]
    dims = (*dtypes, "d_last")
    cast = [*(pl.col(c).cast(t) for c, t in dtypes.items()), pl.col("d_last").cast(d_dtype)]
    terms = [(*key, last, p) for key, last in dict.fromkeys((t.key, t.last) for t in limits) for p in found.get(key, ())
             if order[key[0]].index(anchor.get(p, p)) <= order[key[0]].index(last)]
    if not terms:
        return None
    cells = pl.DataFrame(terms, schema=[*dims, "d"], orient="row").with_columns(*cast, pl.col("d").cast(d_dtype))
    d_leaf = getattr(d, "d_leaf", None)
    is_path, over, mask = leaf_rows(cells, dims, var, d_leaf)
    periods = {p for of_key in found.values() for p in of_key}
    if is_path and (lost := periods - set().union(*_scenario_paths(d, periods).values())):
        raise ValueError(f"_run_totals: period(s) {sorted(lost)} of the solve lie on no scenario path (d_leaf); the lineage "
                         "frames are incomplete.")
    cap = pl.DataFrame([(*t.key, t.last, t.leaf, right) for t, right in limits.items()], schema=[*dims, "leaf", "value"],
                       orient="row").with_columns(*cast)
    if is_path:
        # A path whose own forecast sets no total at the end of the period has no row there.
        dims = (*dims, "leaf")
        cap = cap.with_columns(pl.col("leaf").cast(over.schema["leaf"])).join(over, on=dims, how="semi")
        mask = mask.join(cap, on=dims, how="semi")
    else:
        cap = cap.unique(subset=dims, keep="first", maintain_order=True).join(over, on=dims, how="semi")
    return is_path, dims, mask.select(*dims, "d"), cap.select(*dims, "value")
