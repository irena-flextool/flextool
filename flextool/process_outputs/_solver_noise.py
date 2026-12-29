"""Solver noise in the derived results: a result built from solution values is exactly 0 within its operands' floors.

The values read from the solution are already snapped where the solution is read
(:mod:`flextool.engine.output._solution_noise`): a value the solve cannot tell from 0 is exactly 0, so sums, period
totals and shares of them need nothing more.  A *difference* of real values (curtailment = potential − output,
the losses of a storage = drawn − delivered, a net flow, a ramp) can still be a few floors away from 0 where the
solver met a bound only to its tolerance.  Such a result ``r = Σ c_i · x_i`` is 0 where ``|r| ≤ Σ |c_i| · floor_i``
(``ResultTable.zero_within``; :func:`snap_within` of arrays, :func:`snap_within_expr` of expressions); a parameter operand (a potential's
profile, a demand) has floor 0.

``floor_i`` comes from the threshold of the operand's variable family in the solve that realized the step
(``v.noise_floor`` / ``v.noise_floor_d``: :func:`step_thresholds` / :func:`period_thresholds`, model units) times the
magnitude of the multiplier that turns the variable into the result's units (unit size, slope, …): ``r.flow_floor_dt`` beside
``r.flow_dt``, ``r.capacity_floor_d`` beside ``r.entity_all_capacity`` (``calc_capacity_flows``).
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import polars as pl

from flextool.result_table import ResultTable, places_of

#: The variable families of the investment decisions that build a capacity, by entity kind.
CAPACITY_FAMILIES = {"process": ("v_invest_p", "v_divest_p", "v_divest_built_p", "v_extend_p"),
                     "node": ("v_invest_n", "v_divest_n", "v_divest_built_n", "v_extend_n")}


def snap_within(value, floor) -> np.ndarray:
    """The array (or number) *value* with every cell ``|value| ≤ floor`` set to exactly ``0.0`` (an empty cell, NaN, stays empty, ``-0.0``
    becomes ``0.0``; an empty floor is 0)."""
    value = np.asarray(value, dtype=float)
    return np.where(np.abs(value) <= np.nan_to_num(np.asarray(floor, dtype=float)), 0.0, value) + 0.0


def snap_within_expr(value: pl.Expr, floor: pl.Expr) -> pl.Expr:
    """The polars form of :func:`snap_within` (a null floor is 0; a null value stays null)."""
    return pl.when(value.abs() <= floor.fill_null(0.0)).then(0.0).otherwise(value) + 0.0


def _thresholds(given: ResultTable, rows: pl.DataFrame, families: Iterable[str]) -> ResultTable:
    """The thresholds of *families* (columns ``variable``) in the table *given* on *rows*, 0 where it has none."""
    wanted = pl.DataFrame({"variable": list(families)}, schema={"variable": pl.String})
    given = given.with_levels(variable=pl.nth(0)) if given.columns.width else given
    return given.on_rows(rows, missing=0).pick(wanted, missing=0).filled(0.0)


def step_thresholds(v, steps: pl.DataFrame, families: Iterable[str]) -> ResultTable:
    """The threshold of each of the variable *families* on the *steps* (period, time), from the solve that realized
    each step (``v.noise_floor``); 0 where it has none."""
    return _thresholds(v.noise_floor, steps, families)


def period_thresholds(v, periods: pl.DataFrame, families: Iterable[str]) -> ResultTable:
    """The threshold of each of the variable *families* on *periods*, from the solve that realized each investment period
    (``v.noise_floor_d``); 0 where it has none."""
    return _thresholds(v.noise_floor_d, periods, families)


def capacity_floor(v, capacity: ResultTable, unitsize: ResultTable, nodes: pl.DataFrame) -> ResultTable:
    """The floor of each entity's capacity (``r.entity_all_capacity``: period × entity) in its units: the magnitude
    of its unit size × the thresholds of its investment and retirement decisions summed over the periods up to each period (the
    capacity in service sums them; the rows of *capacity* are its periods in order).  0 for an entity without such a
    decision (its capacity is a parameter)."""
    entities = capacity.columns.to_series()
    decided = pl.concat([getattr(v, name).columns.select(pl.nth(0).alias("entity")) for name in ("invest", "divest", "divest_built", "extend")]).to_series()
    is_node = entities.is_in(nodes.to_series().to_list())
    size = np.abs(np.nan_to_num(unitsize.numbers(places_of(entities.to_frame(unitsize.rows.columns[0]), unitsize.rows))[:, 0], nan=1.0))
    floor = np.zeros((len(entities), capacity.rows.height))
    for of_kind, families in ((~is_node, CAPACITY_FAMILIES["process"]), (is_node, CAPACITY_FAMILIES["node"])):
        chosen = (entities.is_in(decided.to_list()) & of_kind).to_numpy()
        in_service = np.cumsum(period_thresholds(v, capacity.rows, families).numbers().sum(axis=1))
        floor[chosen] = size[chosen, None] * in_service
    return ResultTable.of_matrix(capacity.rows, capacity.columns, floor)
