"""The pandas pivots of :func:`~flextool.process_outputs.read_parameters.read_parameters`: FlexData Params to
the wide per-entity / multi-column frames (and their empty forms) the ``out_*`` modules consume.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import polars as pl

from flextool.process_outputs._inmemory_helpers import (
    series_with_index,
    wide_multi_col,
    wide_per_entity,
    with_solve_column,
)

if TYPE_CHECKING:
    from flextool.engine.preprocess.flex_data import FlexData


# ---------------------------------------------------------------------------
# Per-attribute helpers
# ---------------------------------------------------------------------------


def _empty_pdtX_per_entity(
    *,
    flex_data: "FlexData | None",
    solve_name: str,
    col_name: str,
    dtype=float,
) -> pd.DataFrame:
    """Return a ``(solve, period, time)``-indexed DataFrame with empty
    named columns.

    Used for the per-(solve, period, time) family when the underlying
    FlexData field is None / empty.  Critically, when ``flex_data``
    is supplied, the row index is materialised over the active solve's
    full ``(d, t)`` axis — matching the legacy CSV path which wrote
    ``solve,period,time`` rows for every timestep even when no data
    columns were present.  Without this, downstream broadcasts like
    ``v.state.mul(par.node_self_discharge_loss, axis=1, level=0)``
    raise ``TypeError: Join on level between two MultiIndex objects
    is ambiguous`` because pandas can't reconcile two empty MultiIndex
    on join.
    """
    if flex_data is not None and flex_data.dt is not None and flex_data.dt.height > 0:
        dt_pdf = flex_data.dt.to_pandas()
        idx = pd.MultiIndex.from_arrays(
            [[solve_name] * len(dt_pdf), dt_pdf["d"].tolist(), dt_pdf["t"].tolist()],
            names=["solve", "period", "time"],
        )
    else:
        idx = pd.MultiIndex.from_arrays(
            [[], [], []], names=["solve", "period", "time"],
        )
    out = pd.DataFrame(index=idx, dtype=dtype)
    out.columns = pd.Index([], dtype="object", name=col_name)
    return out


def _pdtX_per_entity(
    param,
    *,
    solve_name: str,
    entity_dim: str,
    col_name: str | None = None,
    flex_data: "FlexData | None" = None,
) -> pd.DataFrame:
    """Pivot a Param with dims ``(<entity>, d, t)`` to pandas wide-format
    indexed by ``(solve, period, time)`` × entity.

    ``param`` may be ``None`` / empty — returns an empty DataFrame
    indexed over the full ``(solve, d, t)`` axis (taken from
    ``flex_data.dt`` when supplied) so downstream broadcast-multiply
    ops align cleanly.
    """
    if param is None or param.frame.height == 0:
        return _empty_pdtX_per_entity(
            flex_data=flex_data,
            solve_name=solve_name,
            col_name=col_name or entity_dim,
        )
    # Param dims may be narrower than (entity, d, t) when
    # the source was authored as scalar / 1d_map.  The pandas pivot
    # below requires explicit "d" and "t" columns, so promote via
    # flex_data.dt when needed.
    if "d" not in param.dims or "t" not in param.dims:
        from flextool.engine.input._param_shapes import promote_param_to_dt
        if flex_data is None or flex_data.dt is None:
            return _empty_pdtX_per_entity(
                flex_data=flex_data,
                solve_name=solve_name,
                col_name=col_name or entity_dim,
            )
        pdt_frame = promote_param_to_dt(param, flex_data.dt).collect()
    else:
        pdt_frame = param.frame
    pl_df = with_solve_column(pdt_frame, solve_name)
    return wide_per_entity(
        pl_df,
        row_dims=("solve", "d", "t"),
        col_dim=entity_dim,
        dt=flex_data.dt if flex_data is not None else None,
        row_names=("solve", "period", "time"),
        col_name=col_name or entity_dim,
    )


def _pdX_per_entity(
    param,
    *,
    solve_name: str,
    entity_dim: str,
    col_name: str | None = None,
    flex_data: "FlexData | None" = None,
    densify_entities: "list[str] | None" = None,
) -> pd.DataFrame:
    """Pivot a Param with dims ``(<entity>, d)`` to pandas wide-format
    indexed by ``(solve, period)`` × entity.

    ``param`` may be ``None`` / empty — returns an empty DataFrame
    indexed over the active solve's full ``(d,)`` axis (taken from
    ``flex_data.dt`` when supplied).

    ``densify_entities`` (optional) — when supplied, the result is
    reindexed to include every entity in the list (zero-filling any
    entity that doesn't appear in ``param``).  The legacy CSV path
    (``ed_fixed_cost.csv`` etc.) did this for the entity universe;
    downstream consumers like
    ``calc_costs.py:cost_entity_fixed_invested`` index the result
    by ``v.invest.columns`` and expect every invest-entity column to
    be present.
    """
    if flex_data is not None and flex_data.dt is not None and flex_data.dt.height > 0:
        d_pdf = flex_data.dt.select("d").unique(maintain_order=True).to_pandas()
        periods_full = d_pdf["d"].tolist()
    else:
        periods_full = []

    if param is None or param.frame.height == 0:
        if periods_full:
            idx = pd.MultiIndex.from_arrays(
                [[solve_name] * len(periods_full), periods_full],
                names=["solve", "period"],
            )
        else:
            idx = pd.MultiIndex.from_arrays([[], []], names=["solve", "period"])
        out = pd.DataFrame(index=idx, dtype=float)
        out.columns = pd.Index([], dtype="object", name=col_name or entity_dim)
    else:
        pl_df = with_solve_column(param.frame, solve_name)
        out = wide_per_entity(
            pl_df,
            row_dims=("solve", "d"),
            col_dim=entity_dim,
            dt=flex_data.dt if flex_data is not None else None,
            row_names=("solve", "period"),
            col_name=col_name or entity_dim,
        )

    if densify_entities:
        # Add missing entities (zero-filled) and apply the stable column
        # ordering in a single reindex.  Inserting columns one at a time
        # (``out[e] = 0.0`` in a loop) fragments the frame and triggers a
        # PerformanceWarning once per insert — a single reindex avoids it.
        ordered = list(densify_entities) + [
            c for c in out.columns if c not in densify_entities
        ]
        out = out.reindex(columns=ordered, fill_value=0.0)
        out.columns.name = col_name or entity_dim
    return out


def _lines_per_entity(frame: "pl.DataFrame | None", *, solve_name: str, flex_data: "FlexData",
                      decision: str) -> pd.DataFrame:
    """A cost-line frame ``[e, d, line, d_report, value]`` in pandas wide format: rows ``(solve, <decision>, line,
    period_report)``, columns entity.  Inside a stochastic fan the lines are at the fan's label: a recourse
    branch's decision rows also at the label (:mod:`._fan_labels`), every report period of a branch at its label."""
    from flextool.process_outputs._fan_labels import fan_branch_labels, recourse_branch_labels, with_label_rows

    names = ("solve", decision, "line", "period_report")
    if frame is None or frame.height == 0:
        idx = pd.MultiIndex.from_arrays([[], [], [], []], names=list(names))
        out = pd.DataFrame(index=idx, dtype=float)
        out.columns = pd.Index([], dtype="object", name="entity")
        return out
    branch_of = fan_branch_labels(flex_data)
    if branch_of:
        frame = (frame.with_columns(pl.col("d_report").replace(branch_of))
                      .group_by("e", "d", "line", "d_report", maintain_order=True).agg(pl.col("value").sum()))
    frame = with_label_rows(frame, recourse_branch_labels(flex_data), ("d",))
    return wide_per_entity(with_solve_column(frame, solve_name), row_dims=("solve", "d", "line", "d_report"),
                           col_dim="e", dt=flex_data.dt, row_names=names, col_name="entity")


def _ramp_cost_by_period(flex_data: "FlexData") -> "object | None":
    """``p_ramp_cost_arc`` (p, source, sink) repeated over the periods of the solve, as a Param
    ``(p, source, sink, d)`` (the cost is constant; the period key keeps it solve-keyed like
    ``process_startup_cost``).  ``None`` without a ramp cost."""
    from polar_high import Param

    param = getattr(flex_data, "p_ramp_cost_arc", None)
    if param is None or flex_data.dt is None or flex_data.dt.height == 0:
        return None
    frame = param.frame
    if frame.height == 0:
        return None
    periods = flex_data.dt.select("d").unique(maintain_order=True)
    return Param(("p", "source", "sink", "d"),
                 frame.select("p", "source", "sink", "value").join(periods, how="cross")
                 .select("p", "source", "sink", "d", "value"))


def _pX_per_entity(
    param,
    *,
    entity_dim: str,
    col_name: str | None = None,
) -> pd.Series:
    """Per-entity scalar Param ``(<entity>,)`` → pandas Series with
    the entity as the index name.
    """
    if param is None or param.frame.height == 0:
        return pd.Series(dtype=float, name="value", index=pd.Index([], name=col_name or entity_dim))
    return series_with_index(
        param.frame, dim=entity_dim, name=col_name or entity_dim,
    )


def _pd_series_solve_period(
    param,
    *,
    solve_name: str,
) -> pd.Series:
    """Per-period Param ``(d,)`` → pandas Series indexed by
    ``(solve, period)``.
    """
    if param is None or param.frame.height == 0:
        idx = pd.MultiIndex.from_arrays([[], []], names=["solve", "period"])
        return pd.Series(dtype=float, name="value", index=idx)
    pl_df = with_solve_column(param.frame, solve_name)
    pdf = pl_df.to_pandas()
    s = pdf.set_index(["solve", "d"])["value"].astype(float)
    s.index.names = ["solve", "period"]
    s.name = "value"
    return s


def _pdt_series_solve_period_time(
    param,
    *,
    solve_name: str,
) -> pd.Series:
    """Param ``(d, t)`` → pandas Series indexed by
    ``(solve, period, time)``.
    """
    if param is None or param.frame.height == 0:
        idx = pd.MultiIndex.from_arrays([[], [], []], names=["solve", "period", "time"])
        return pd.Series(dtype=float, name="value", index=idx)
    pl_df = with_solve_column(param.frame, solve_name)
    pdf = pl_df.to_pandas()
    s = pdf.set_index(["solve", "d", "t"])["value"].astype(float)
    s.index.names = ["solve", "period", "time"]
    s.name = "value"
    return s


def _empty_pdtX_multi_col(
    *, col_names: tuple[str, str, str],
) -> pd.DataFrame:
    """Empty DataFrame with ``(solve, period, time)`` row index and a
    3-level empty column MultiIndex.
    """
    idx = pd.MultiIndex.from_arrays(
        [[], [], []], names=["solve", "period", "time"]
    )
    out = pd.DataFrame(index=idx, dtype=float)
    out.columns = pd.MultiIndex.from_arrays([[], [], []], names=list(col_names))
    return out


def _empty_pdX_multi_col(
    *, col_names: tuple[str, ...],
) -> pd.DataFrame:
    """Empty DataFrame with ``(solve, period)`` row index and an empty
    column MultiIndex of ``len(col_names)`` levels.
    """
    idx = pd.MultiIndex.from_arrays([[], []], names=["solve", "period"])
    out = pd.DataFrame(index=idx, dtype=float)
    out.columns = pd.MultiIndex.from_arrays([[]] * len(col_names), names=list(col_names))
    return out


def _pdX_multi_col(
    param,
    *,
    solve_name: str,
    col_dims: tuple[str, ...],
    col_names: tuple[str, ...],
    flex_data: "FlexData",
) -> pd.DataFrame:
    """Param ``(*col_dims, d)`` → wide pandas with row ``(solve, period)`` ×
    column MultiIndex over ``col_dims``.

    Period-only sibling of :func:`_pdtX_multi_col` (no time axis).  Used for
    the commodity-ladder tier prices, which are decided once per period, not
    per (d, t) (#57).
    """
    if param is None or param.frame.height == 0:
        return _empty_pdX_multi_col(col_names=col_names)
    pl_df = with_solve_column(param.frame, solve_name)
    return wide_multi_col(
        pl_df,
        row_dims=("solve", "d"),
        col_dims=col_dims,
        dt=flex_data.dt,
        row_names=("solve", "period"),
        col_names=col_names,
    )


def _pdtX_multi_col(
    param,
    *,
    solve_name: str,
    col_dims: tuple[str, str, str],
    col_names: tuple[str, str, str],
    densify_col_tuples: "pl.DataFrame | None" = None,
    flex_data: "FlexData | None" = None,
) -> pd.DataFrame:
    """Param ``(*col_dims, d, t)`` → wide pandas with row
    ``(solve, period, time)`` × column MultiIndex over col_dims.

    ``densify_col_tuples`` (optional) — a polars frame whose first three
    columns enumerate every ``(col_dims)`` tuple that must appear in the
    result.  Missing tuples are added as zero-valued columns; downstream
    consumers (e.g. ``calc_slacks.q_reserves_dt``) broadcast-multiply
    against ``v.q_reserve.columns`` which carries the full LP domain even
    when the source ``reservation`` parameter is sparse.
    """
    if param is None or param.frame.height == 0:
        out = _empty_pdtX_multi_col(col_names=col_names)
    else:
        # Param dims may be narrower than (*col_dims, d, t)
        # when the source was authored as scalar / 1d_map.  Promote via
        # flex_data.dt so the pivot below sees explicit d/t columns.
        if "d" not in param.dims or "t" not in param.dims:
            from flextool.engine.input._param_shapes import promote_param_to_dt
            if flex_data is None or flex_data.dt is None:
                out = _empty_pdtX_multi_col(col_names=col_names)
                if densify_col_tuples is None:
                    return out
                # Fall through to densify path.
                pdt_frame = None
            else:
                pdt_frame = promote_param_to_dt(param, flex_data.dt).collect()
        else:
            pdt_frame = param.frame
        if pdt_frame is not None:
            pl_df = with_solve_column(pdt_frame, solve_name)
            out = wide_multi_col(
                pl_df,
                row_dims=("solve", "d", "t"),
                col_dims=col_dims,
                dt=flex_data.dt if flex_data is not None else None,
                row_names=("solve", "period", "time"),
                col_names=col_names,
            )

    if densify_col_tuples is None:
        return out

    gate_cols = densify_col_tuples.columns[: len(col_dims)]
    gate_tuples = [
        tuple(row)
        for row in densify_col_tuples.select(gate_cols)
            .sort(gate_cols)
            .iter_rows()
    ]
    existing = list(out.columns) if isinstance(out.columns, pd.MultiIndex) else []
    ordered = list(gate_tuples) + [c for c in existing if c not in gate_tuples]
    full_cols = pd.MultiIndex.from_tuples(ordered, names=list(col_names))
    out = out.reindex(columns=full_cols, fill_value=0.0)
    return out


def _pdt_long_multi_col(
    frame: "pl.DataFrame | None",
    *,
    solve_name: str,
    col_dims: tuple[str, ...],
    col_names: tuple[str, ...],
    flex_data: "FlexData",
) -> pd.DataFrame:
    """A long polars frame ``(*col_dims, d, t, value)`` → wide pandas with row ``(solve, period, time)`` × column
    (Multi)Index over ``col_dims`` (a plain ``Index`` for one dim); no rows and no columns when ``frame`` is
    ``None`` / empty.  Cells without a row are NaN."""
    if frame is None or frame.height == 0:
        idx = pd.MultiIndex.from_arrays([[], [], []], names=["solve", "period", "time"])
        out = pd.DataFrame(index=idx, dtype=float)
        if len(col_names) == 1:
            out.columns = pd.Index([], dtype="object", name=col_names[0])
        else:
            out.columns = pd.MultiIndex.from_arrays([[]] * len(col_names), names=list(col_names))
        return out
    # The pivot keeps the columns in the order the keys first appear (pandas, more than one column key), and the
    # producers (``_ramp_inputs``, ``calc_piecewise``) build their frames with joins whose row order changes from
    # run to run: sort by the keys so the columns (and rows) come in the same order on every run.
    frame = frame.sort([*col_dims, "d", "t"])
    out = wide_multi_col(
        with_solve_column(frame, solve_name),
        row_dims=("solve", "d", "t"),
        col_dims=col_dims,
        dt=flex_data.dt,
        row_names=("solve", "period", "time"),
        col_names=col_names,
    )
    if len(col_names) == 1 and isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
        out.columns.name = col_names[0]
    return out


def _solve_period_multi_col(
    frame: "pl.DataFrame | None",
    periods: list[str],
    *,
    solve_name: str,
    col_dims: tuple[str, ...],
    col_names: tuple[str, ...],
) -> pd.DataFrame:
    """A long polars frame ``(*col_dims, value)`` without a period / time axis → wide pandas with one row per
    ``(solve, period)`` of ``periods`` (the same values in every row) × column MultiIndex over ``col_dims``; no
    rows and no columns when ``frame`` is ``None`` / empty."""
    if frame is None or frame.height == 0 or not periods:
        idx = pd.MultiIndex.from_arrays([[], []], names=["solve", "period"])
        out = pd.DataFrame(index=idx, dtype=float)
        out.columns = pd.MultiIndex.from_arrays([[]] * len(col_names), names=list(col_names))
        return out
    frame = frame.sort(list(col_dims))  # the columns in the same order on every run (joins upstream)
    columns = pd.MultiIndex.from_frame(frame.select(col_dims).to_pandas(), names=list(col_names))
    values = frame.get_column("value").to_numpy().astype(float)
    index = pd.MultiIndex.from_arrays([[solve_name] * len(periods), periods], names=["solve", "period"])
    return pd.DataFrame(np.tile(values, (len(periods), 1)), index=index, columns=columns)
