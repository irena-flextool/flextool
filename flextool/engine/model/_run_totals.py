"""Limits that are a total from the start of the run up to the end of a period, which the solves of the run use up one
after the other: the cumulative price ladder (``model._commodity_ladder``) and ``co2_max_cumulative`` (``model.core._co2``).

Both count an amount for the time it stands for (:func:`represented_weights`), share a total by the time reached so far
(:func:`run_totals`; the periods and their shares: ``run_periods``, ``preprocess._period_reach``) and have one row per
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


def forecast_paths(d) -> set[str]:
    """The scenario paths (leaves) that hold a forecast branch period."""
    anchor, d_leaf = branch_anchors(d), getattr(d, "d_leaf", None)
    pairs = d_leaf.select(pl.col("d", "leaf").cast(pl.Utf8)).iter_rows() if _has_rows(d_leaf) else ()
    return {leaf for p, leaf in pairs if p in anchor}


class RunTotal(NamedTuple):
    """A total on a scenario path of this solve (:func:`run_totals`)."""

    key: tuple[str, ...]
    last: str                   # it is the total up to the end of this period
    leaf: str                   # the scenario path; "" without recourse
    allowed: float              # the part of it that belongs to the time reached so far
    periods: tuple[str, ...]    # the periods of the run up to *last*, in the order of time
    counted: bool               # a period of this solve whose amounts count lies in them
    adds: bool                  # so does one, or one in which something is realized, after the total before this one


def _scenario_paths(d, periods: Iterable[str]) -> dict[str, set[str]]:
    """``{leaf: those of *periods* that lie on its path}``; ``{"": all}`` without recourse."""
    paths: dict[str, set[str]] = {}
    if _has_rows(d_leaf := getattr(d, "d_leaf", None)):
        for p, leaf in d_leaf.select(pl.col("d", "leaf").cast(pl.Utf8)).iter_rows():
            if p in periods:
                paths.setdefault(leaf, set()).add(p)
    return paths or {"": set(periods)}


def run_totals(d, totals: Mapping[tuple[str, ...], Mapping[str, float]], order: Mapping[str, Sequence[str]],
               counted: Iterable[str], realized: Mapping[tuple[str, ...], Mapping[str, float]],
               falls: Callable[..., str], reached: "Mapping[str, float] | None" = None) -> list[RunTotal]:
    """The totals on each scenario path of this solve, each with the part of it that the run may have used up by the time
    this solve reaches::

        allowed_k = Σ_{j ≤ k} (Q_j − Q_{j−1}) · F_j        F_j: _total_periods.stretch_shares

    *totals* ``{key: {period: total up to its end}}``, a forecast branch period where it has a total of its own; *order*
    ``{key[0]: the periods of the run in the order of time}``; *counted*: the periods of this solve whose amounts count
    (:func:`represented_weights`); *realized* ``{key: {period: amount}}`` of the solves before this one.

    A total that ``adds`` nothing says the same as the one before it.  *falls* ``(key, (period, total), (period, total))``
    gives the message of the input error that a total is lower than the one before it.  *reached* ``{period: share}`` in place
    of the share that this solve has reached."""
    anchor, counted = branch_anchors(d), set(counted)
    years, reached = by_period(d, "years"), by_period(d, "reached") if reached is None else reached
    out: list[RunTotal] = []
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
                out.append(RunTotal(key, names[k], leaf, allowed, tuple(names[:k + 1]), any(j <= k for j in held),
                                    any(j in held or names[j] in used for j in range(start, k + 1))))
                before, start = total, k + 1
    return out


def total_rows(d, var, dtypes: Mapping[str, pl.DataType], order: Mapping[str, Sequence[str]],
               found: Mapping[tuple[str, ...], Iterable[str]], limits: Mapping[RunTotal, float], *,
               every_path: bool = False) -> tuple[bool, tuple[str, ...], pl.DataFrame, pl.DataFrame]:
    """``(is_path, dims, cells, cap)`` of the rows of the totals *limits* ``{total: right side}``.

    ``dims`` = the key's columns (*dtypes* ``{column: dtype}``), ``d_last`` (the period of the total) and, with several
    scenario paths, ``leaf``; ``cells`` ``(*dims, d)``: the periods that each row sums, those of *found* ``{key: counted
    periods of the solve with a term}`` up to the total's; ``cap`` ``(*dims, value)``.  *var*: the variable of the terms
    (:func:`~flextool.engine.model._common.leaf_rows`).

    A total has a row where it has a cell, and one for all the paths that share its cells.  *every_path*: it has one on
    every path of its key and also without a cell, for rows of one path that share a variable (a compliance fee's excess)."""
    anchor, d_dtype = branch_anchors(d), (var if isinstance(var, pl.DataFrame) else var.frame).schema["d"]
    keys, d_leaf = tuple(dtypes), getattr(d, "d_leaf", None)
    dims = (*keys, "d_last")
    cast = [*(pl.col(c).cast(t) for c, t in dtypes.items()), pl.col("d_last").cast(d_dtype)]
    place = {name: {p: k for k, p in enumerate(names)} for name, names in order.items()}
    terms = [(*key, last, p) for key, last in dict.fromkeys((t.key, t.last) for t in limits) for p in found.get(key, ())
             if place[key[0]][anchor.get(p, p)] <= place[key[0]][last]]
    cells = pl.DataFrame(terms, schema=dict.fromkeys((*dims, "d"), pl.Utf8), orient="row").with_columns(
        *cast, pl.col("d").cast(d_dtype))
    by = keys if every_path else dims
    is_path, over, mask = leaf_rows(cells.select(*by, "d").unique() if every_path else cells, by, var, d_leaf)
    if every_path:
        mask = mask.join(cells, on=(*keys, "d"), how="inner")
    periods = {p for of_key in found.values() for p in of_key}
    if is_path and (lost := periods - set().union(*_scenario_paths(d, periods).values())):
        raise ValueError(f"_run_totals: period(s) {sorted(lost)} of the solve lie on no scenario path (d_leaf); the lineage "
                         "frames are incomplete.")
    cap = pl.DataFrame([(*t.key, t.last, t.leaf, right) for t, right in limits.items()], orient="row",
                       schema={**dict.fromkeys((*dims, "leaf"), pl.Utf8), "value": pl.Float64}).with_columns(*cast)
    if is_path:
        # A path whose own forecast sets no total at the end of the period has no row there.
        cap = cap.with_columns(pl.col("leaf").cast(over.schema["leaf"]))
        dims, by = (*dims, "leaf"), (*by, "leaf")
    else:
        cap = cap.unique(subset=dims, keep="first", maintain_order=True)
    if is_path or not every_path:
        cap = cap.join(over, on=by, how="semi")
    return is_path, dims, mask.join(cap, on=dims, how="semi").select(*dims, "d"), cap.select(*dims, "value")
