"""Solver noise in the derived results: a result built from solution values is exactly 0 within its operands' floors.

The values read from the solution are already snapped where the solution is read
(:mod:`flextool.engine.output._solution_noise`): a value the solve cannot tell from 0 is exactly 0, so sums, period
totals and shares of them need nothing more.  A *difference* of real values (curtailment = potential − output,
the losses of a storage = drawn − delivered, a net flow, a ramp) can still be a few floors away from 0 where the
solver met a bound only to its tolerance.  Such a result ``r = Σ c_i · x_i`` is 0 where ``|r| ≤ Σ |c_i| · floor_i``
(:func:`snap_within`); a parameter operand (a potential's profile, a demand) has floor 0.

``floor_i`` comes from the threshold of the operand's variable family in the solve that realized the step
(``v.noise_floor`` / ``v.noise_floor_d``: :func:`step_threshold` / :func:`period_threshold`, model units) times the
multiplier that turns the variable into the result's units (unit size, slope, …): ``r.flow_floor_dt`` beside
``r.flow_dt``, ``r.capacity_floor_d`` beside ``r.entity_all_capacity`` (``calc_capacity_flows``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

#: The variable families of the investment decisions that build a capacity, by entity kind.
CAPACITY_FAMILIES = {"process": ("v_invest_p", "v_divest_p", "v_divest_built_p", "v_extend_p"),
                     "node": ("v_invest_n", "v_divest_n", "v_divest_built_n", "v_extend_n")}


def snap_within(value, floor):
    """*value* with every cell ``|value| ≤ floor`` set to exactly ``0.0`` (an empty cell stays empty, ``-0.0``
    becomes ``0.0``).  A pandas *floor* aligns to *value* (a missing cell is floor 0); a scalar or array floor
    broadcasts as numpy does.  Scalars and arrays give an array."""
    if isinstance(value, (pd.DataFrame, pd.Series)):
        if isinstance(floor, (pd.DataFrame, pd.Series)):
            floor = floor.reindex_like(value).fillna(0.0)
        return value.mask(value.abs() <= floor, 0.0) + 0.0
    value = np.asarray(value, dtype=float)
    return np.where(np.abs(value) <= np.nan_to_num(np.asarray(floor, dtype=float)), 0.0, value) + 0.0


def without_negative_zero(frame):
    """*frame* (a result table: DataFrame or Series) with every ``-0.0`` of its float columns written as ``0.0``;
    anything else unchanged.  A sum of ``-0.0`` cells (a negated or clipped zero) keeps or loses its sign depending
    on the aggregation path pandas takes (``groupby`` on an index already in order or not), so without this a table
    could print ``-0`` or ``0`` depending on how the period names sort."""
    if isinstance(frame, pd.Series):
        return frame + 0.0 if pd.api.types.is_float_dtype(frame.dtype) else frame
    if not isinstance(frame, pd.DataFrame):
        return frame
    floats = [i for i, dtype in enumerate(frame.dtypes) if pd.api.types.is_float_dtype(dtype)]
    if not floats:
        return frame
    if len(floats) == frame.shape[1]:
        return frame + 0.0
    out = frame.copy()
    out.iloc[:, floats] = out.iloc[:, floats] + 0.0
    return out


def snap_within_expr(value: pl.Expr, floor: pl.Expr) -> pl.Expr:
    """The polars form of :func:`snap_within` (a null floor is 0; a null value stays null)."""
    return pl.when(value.abs() <= floor.fill_null(0.0)).then(0.0).otherwise(value) + 0.0


def step_threshold(v, family: str, index: pd.Index) -> np.ndarray:
    """The threshold of variable *family* on the ``(period, time)`` rows of *index*, from the solve that realized
    each step (``v.noise_floor``); 0 where it has none."""
    frame = getattr(v, "noise_floor", None)
    if frame is None or frame.empty or family not in frame.columns or len(index) == 0:
        return np.zeros(len(index))
    keys = pd.MultiIndex.from_arrays([index.get_level_values("period"), index.get_level_values("time")])
    series = frame[family]
    series.index = pd.MultiIndex.from_arrays([series.index.get_level_values("period"),
                                              series.index.get_level_values("time")])
    return series.reindex(keys).fillna(0.0).to_numpy(dtype=float)


def step_thresholds(v, index: pd.Index, families) -> pd.DataFrame:
    """:func:`step_threshold` of each of *families* on the ``(period, time)`` rows of *index* (columns: the
    families)."""
    return pd.DataFrame({fam: step_threshold(v, fam, index) for fam in families}, index=index, dtype=float)


def period_threshold(v, family: str, periods) -> np.ndarray:
    """The threshold of variable *family* on *periods*, from the solve that realized each investment period
    (``v.noise_floor_d``); 0 where it has none."""
    frame = getattr(v, "noise_floor_d", None)
    periods = pd.Index(periods)
    if frame is None or frame.empty or family not in frame.columns or len(periods) == 0:
        return np.zeros(len(periods))
    series = frame[family]
    series.index = pd.Index(series.index.get_level_values("period"))
    return series.reindex(periods).fillna(0.0).to_numpy(dtype=float)


def capacity_floor(v, capacity: pd.DataFrame, unitsize: pd.Series, nodes) -> pd.DataFrame:
    """The floor of each entity's capacity (``r.entity_all_capacity``: period × entity) in its units: unit size ×
    the thresholds of its investment and retirement decisions summed over the periods up to each period (the
    capacity in service sums them; the rows of *capacity* are its periods in order).  0 for an entity without such a
    decision (its capacity is a parameter)."""
    out = pd.DataFrame(0.0, index=capacity.index, columns=capacity.columns)
    if capacity.empty:
        return out
    decided = set()
    for frame in (getattr(v, name, None) for name in ("invest", "divest", "divest_built", "extend")):
        if frame is not None and not frame.empty:
            decided.update(frame.columns.get_level_values(0))
    periods = capacity.index.get_level_values("period") if "period" in capacity.index.names else capacity.index
    node_set = set(nodes)
    for kind, families in CAPACITY_FAMILIES.items():
        cols = [e for e in capacity.columns if e in decided and ((e in node_set) == (kind == "node"))]
        if not cols:
            continue
        per_period = sum(period_threshold(v, fam, periods) for fam in families)
        size = unitsize.reindex(cols).fillna(1.0).to_numpy(dtype=float)
        out[cols] = np.cumsum(per_period)[:, None] * size[None, :]
    return out
