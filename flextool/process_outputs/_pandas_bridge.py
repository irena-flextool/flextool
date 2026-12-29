"""From the pandas tables of the modules that still calculate in pandas (``read_*``, ``drop_levels``, ``calc_*``) to
:class:`~flextool.result_table.ResultTable`.

:class:`Tables` gives the output functions the parameters, sets, variables and results as result tables;
the functions at the end are the pandas forms of :mod:`._annualize` for the ``calc_*`` modules.  All of it goes when the last
of these modules works on result tables.  No new user.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from flextool.result_table import ResultTable


def index_labels(index: "pd.Index | pl.DataFrame") -> pl.DataFrame:
    """The labels of *index* (a frame of labels as it is) as text, one column per level; a missing label is "", and so is the
    name of a level without one.  A level name used twice raises ``ValueError``."""
    if isinstance(index, pl.DataFrame):
        return index
    names = [str(n) if n is not None else "" for n in index.names]
    if len(set(names)) != len(names):
        raise ValueError(f"a result table with two levels of the same name: {names}")
    if isinstance(index, pd.MultiIndex):
        parts = list(zip(index.levels, index.codes, strict=True))
    else:
        codes, labels = pd.factorize(index)
        parts = [(labels, codes)]
    texts = {}
    for name, (labels, codes) in zip(names, parts, strict=True):
        known = pl.Series([str(label) for label in labels.tolist()], dtype=pl.String)
        places = pl.Series(codes, dtype=pl.Int64)
        texts[name] = (known.gather(places.replace(-1, None)).fill_null("") if (codes < 0).any() and len(known)
                       else known.gather(places) if len(known) else pl.Series([""] * len(codes), dtype=pl.String))
    return pl.DataFrame(texts)


def from_pandas(table: "pd.DataFrame | pd.Series | pd.Index | ResultTable", name: str = "") -> ResultTable:
    """The result table *table*, called *name*: a frame (one with a text in a cell is a text table), a Series (a total per row) or
    an Index (a set)."""
    if isinstance(table, ResultTable):
        return table
    if isinstance(table, pd.Index):
        return ResultTable.set_of(index_labels(table), name)
    if isinstance(table, pd.Series):
        return ResultTable.total(index_labels(table.index), pl.Series(table.to_numpy(dtype=float)), name)
    if any(isinstance(cell, str) for i, kind in enumerate(table.dtypes) if not pd.api.types.is_numeric_dtype(kind) for cell in table.iloc[:, i]):
        cells = {f"c{i}": pl.Series([None if pd.isna(cell) else cell for cell in table.iloc[:, i]], dtype=pl.String) for i in range(table.shape[1])}
        return ResultTable(index_labels(table.index), index_labels(table.columns), pl.DataFrame(cells), name)
    matrix = np.ascontiguousarray(table.to_numpy(dtype=float).T)
    return ResultTable.of_matrix(index_labels(table.index), index_labels(table.columns), matrix, name)


class Tables:
    """The attributes of the namespace *source* (``par``, ``s``, ``v`` or ``r``) as the output functions take them, each made when
    it is first asked for: a pandas table or series is a :class:`ResultTable`, a set the polars frame of its labels, a
    frame without named levels (a long list: entity, line, value) a polars frame.  Anything else is as it is."""

    def __init__(self, source) -> None:
        self._source = source

    def __dir__(self) -> list[str]:
        return sorted({*dir(self._source), *vars(self)})

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        value = _as_polars(getattr(self._source, name), name)
        setattr(self, name, value)
        return value


def _as_polars(value, name: str):
    if isinstance(value, pd.Index):
        return index_labels(value)
    if isinstance(value, pd.DataFrame) and value.shape[1] and value.columns.names == [None] and value.index.names == [None]:
        return pl.DataFrame([pl.Series(c, value[c].to_numpy() if pd.api.types.is_numeric_dtype(value[c]) else value[c].astype(str).tolist())
                             for c in value.columns])
    return from_pandas(value, name) if isinstance(value, (pd.DataFrame, pd.Series)) else value


def as_series(total: ResultTable) -> pd.Series:
    """A cost line of ``out_fees`` or ``out_market`` as ``calc_costs`` adds it."""
    levels = [total.rows[level].to_list() for level in total.rows.columns]
    index = pd.Index(levels[0], name=total.rows.columns[0]) if len(levels) == 1 else pd.MultiIndex.from_arrays(levels, names=total.rows.columns)
    return pd.Series(total.values["c0"].to_numpy(), index=index)


def annualize_dt_to_d(
    frame: pd.DataFrame,
    timestep_weight: pd.Series,
    complete_period_share_of_year: pd.Series,
    step_duration: "pd.Series | None" = None,
    *,
    div_level: "int | None" = None,
) -> pd.DataFrame:
    """Weight a per-``(d, t)`` extensive frame and annualise it to per-period.

    Steps (matching the objective's annualisation):

    1. If ``step_duration`` is given (the frame holds power, MW), multiply by
       it to obtain energy per step (MWh).  Inflow-type frames are already
       MWh/step — pass ``step_duration=None``.
    2. Multiply by ``timestep_weight`` (the per-``(d, t)`` representative weight,
       1.0 when no/uniform ``timeset_weights``).
    3. Sum over the ``period`` level.
    4. Divide by ``complete_period_share_of_year`` (the uniform annualiser
       ``Σ_t step_duration / 8760``).

    ``timestep_weight`` and ``step_duration`` share the identical
    ``(period, time)`` row index (both stripped of the ``solve`` level in
    ``drop_levels``), so ``.mul(..., axis=0)`` broadcasts the same way.

    ``div_level`` mirrors the per-site ``.div(..., axis=0, level=...)``
    convention: pass ``level=1`` where the caller's frame has a multi-level
    row index whose period sits at level 1 (e.g. ``out_node`` slacks).
    """
    f = frame if step_duration is None else frame.mul(step_duration, axis=0)
    f = f.mul(timestep_weight, axis=0)
    summed = f.groupby(level="period").sum()
    if div_level is None:
        return summed.div(complete_period_share_of_year, axis=0)
    return summed.div(complete_period_share_of_year, axis=0, level=div_level)


def realized_timestep_weight(par, dt_index: pd.MultiIndex, *, what: str) -> pd.Series:
    """``par.timestep_weight`` aligned to the realized ``(period, time)`` steps ``dt_index``.

    Raises ``ValueError`` (the message starts with ``what``, the results being computed) when a realized step
    has no weight.  A plain ``.mul(weight, axis=0)`` would outer-join and turn such a step into NaN, which
    ``groupby.sum()`` then skips silently in both the numerator and the denominator of a period ratio.
    """
    w = par.timestep_weight.reindex(dt_index)
    missing = w.index[w.isna()]
    if len(missing):
        shown = ', '.join(f'({d}, {t})' for d, t in list(missing)[:5])
        more = f' and {len(missing) - 5} more' if len(missing) > 5 else ''
        raise ValueError(f'{what}: no timestep weight for the realized time steps {shown}{more}.')
    return w


def weighted_period_average(frame: pd.DataFrame, weight: pd.Series, step_duration: pd.Series) -> pd.DataFrame:
    """The time-step-weighted average of each column of ``frame`` over each period's steps.

    ``avg[d] = Σ_t w[d,t]·Δt[d,t]·X[d,t] / Σ_t w[d,t]·Δt[d,t]``, the sums over the rows of period ``d`` where
    ``X`` has a value: a NaN cell (a step whose solve did not model the quantity) is left out of the numerator and
    the denominator alike, so it is not averaged as 0.  A period without any value gives NaN.  ``weight`` and
    ``step_duration`` are indexed like ``frame``'s ``(period, time)`` rows (``weight`` from
    :func:`realized_timestep_weight`).  This is the ratio-of-weighted-sums rule of the period shares: the
    weights need no ``complete_period_share_of_year``.
    """
    w_dt = weight.mul(step_duration.reindex(weight.index), axis=0)
    w_dt = w_dt.reindex(frame.index)
    present = frame.notna()
    den = present.mul(w_dt, axis=0).groupby(level='period', sort=False).sum()
    num = frame.mul(w_dt, axis=0).groupby(level='period', sort=False).sum(min_count=1)
    return num / den.where(den != 0)
