"""The capacity of the units, connections and storages by period, and by cohort."""
from __future__ import annotations

import polars as pl

from flextool.process_outputs._run_order import run_periods
from flextool.process_outputs._solver_noise import snap_within_expr
from flextool.process_outputs.out_storage import by_storage, storage_flows, storage_of_node, to_storage_unit
from flextool.result_table import ResultTable

#: The columns of the capacity tables.
CAPACITY_PARAMETERS = ("existing", "invested", "in_construction", "divested", "total")


def _long(table: ResultTable) -> pl.DataFrame:
    """The cells of a period table of entities: ``[period, entity, value]``."""
    return table.with_levels(entity=pl.nth(0)).stacked("entity").factors()


def _decided(decision: ResultTable, eligible: pl.DataFrame, par) -> pl.DataFrame:
    """``[entity, period, value]``: the capacity (MW; MWh for storage) of each decision *decision* (units, rows period) of the
    ``(entity, period)`` pairs *eligible*.  A pair that the solves never realized has no decision."""
    if decision.is_empty:
        return pl.DataFrame(schema={"entity": pl.String, "period": pl.String, "value": pl.Float64})
    sizes = par.entity_unitsize.factors()
    return (eligible.join(_long(decision), on=["entity", "period"], maintain_order="left").join(sizes, on="entity", how="left", suffix="_of_a_unit")
            .select("entity", "period", pl.col("value") * pl.col("value_of_a_unit")))


def _invested(par, s, r) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``(invested, in construction)`` (``[entity, period, value]``, MW; MWh for storage).

    ``invested`` is the capacity that comes online in the period, ``in_construction`` the capacity decided but
    not yet operating.  Both are sums of the realized investment decisions ``v_invest[e, period_invest]`` ×
    unit size over the solve's lead-time sets ``edd_invest_commission`` / ``edd_invest_in_construction``
    (``(entity, period_invest, period)``).  Without a construction lead time those sets are empty: a decision
    comes online in its own period and nothing is in construction.  Over combined solves the decisions are the
    unioned realized ``v_invest``, each counted once.  Inside a stochastic fan the decision is the one the costs
    report (``r.invest_with_fan``): under ``investments_after_reveal_period`` the reveal period's
    investment is on its forecast copies, tied to one value, and is reported at the period label.  A cell
    without a decision is empty.
    """
    decided = _decided(r.invest_with_fan, s.ed_invest, par)
    if not s.edd_invest_commission.height:
        return decided, decided.clear()
    decided = decided.drop_nulls("value").rename({"period": "period_invest"})
    return tuple(sets.join(decided, on=["entity", "period_invest"]).group_by("entity", "period").agg(pl.col("value").sum())
                 for sets in (s.edd_invest_commission, s.edd_invest_in_construction))


def _divested(par, s, v, r) -> pl.DataFrame:
    """The capacity retired in each period (``[entity, period, value]``): of the existing capacity (``r.divest_with_fan``: inside a stochastic
    fan the branch-weighted decision at the period label) and of the model-built one (``v.divest_built``,
    read_highs_solution.write_v_divest_built)."""
    parts = [_decided(r.divest_with_fan, s.ed_divest, par)]
    if not v.divest_built.is_empty:
        parts.append(_long(v.divest_built.times_column(par.entity_unitsize.factors(entity="entity"))).select("entity", "period", "value"))
    return pl.concat(parts).drop_nulls("value").group_by("entity", "period").agg(pl.col("value").sum())


def _capacity(par, s, v, r, entities: pl.DataFrame, level: str) -> ResultTable:
    """``(<level>, period)`` × :data:`CAPACITY_PARAMETERS` of *entities* in every period of the run; empty where there is no decision.

    ``existing`` is the capacity before any decision (``par.entity_pre_existing``), not ``entity_all_existing``: that has the
    investments of the solves before, which are the ``invested`` of their period; the retirements are its ``divested``;
    ``total`` has them all.  A run that realizes no period (a stochastic one with forecasts only) has no period of its own: the table has those of
    the existing capacity then."""
    entities = entities.select(pl.nth(0).alias("entity"))
    periods = run_periods(s) or par.entity_pre_existing.rows["period"].to_list()
    invested, in_construction = _invested(par, s, r)
    parts = {"existing": _long(par.entity_pre_existing.pick(entities)), "invested": invested, "in_construction": in_construction,
             "divested": _divested(par, s, v, r), "total": _long(r.entity_all_capacity.with_levels(entity="process").pick(entities))}
    cells = pl.concat([part.select("entity", "period", "value", pl.lit(name).alias("parameter")) for name, part in parts.items()])
    rows = entities.join(pl.DataFrame({"period": periods}, schema={"period": pl.String}), how="cross", maintain_order="left_right")
    # A decision for a period that no solve realizes (a commissioning after the run) and those of other classes have no row here.
    return ResultTable.from_long(cells.rename({"entity": level}), rows=[level, "period"], columns=["parameter"], all_rows=rows.rename({"entity": level}),
                                 all_columns=pl.DataFrame({"parameter": CAPACITY_PARAMETERS}), outside="skip")


def _label(entities: pl.DataFrame, s, level: str) -> str:
    """The name of the first row level, *level*; in a run that realizes no period it has always been ``entity``."""
    return level if run_periods(s) or not entities.height else "entity"


def unit_capacity(par, s, v, r, debug):
    """Unit capacity by period"""
    return _capacity(par, s, v, r, s.process_unit, _label(s.process_unit, s, "unit")), "unit_capacity_ed_p"


def connection_capacity(par, s, v, r, debug):
    """Connection capacity by period"""
    return _capacity(par, s, v, r, s.process_connection, _label(s.process_connection, s, "connection")), "connection_capacity_ed_p"


def storage_flow_capacity(par, s, v, r, debug):
    """Flow capacity of each built-in storage by period (MW): the capacity of its internal connection, keyed by the
    storage (:func:`flextool.process_outputs.out_storage.by_storage`)."""
    flows = storage_flows(s)
    if not flows.height:
        return []
    table = by_storage(_capacity(par, s, v, r, flows.select("process"), "process"), s, "process")
    table = table.at_rows(table.rows.select(pl.arg_sort_by("storage", maintain_order=True)).to_series())
    # The connection is in its node's unit in the model; unit_size_flow is in the storage's.
    return [(to_storage_unit(table, s), "storage_flow_capacity_ed_p")]


def storage_capacity(par, s, v, r, debug):
    """Energy capacity of each storage by period (MWh): its state node's capacity, keyed by the storage
    (:func:`flextool.process_outputs.out_storage.by_storage`)."""
    return to_storage_unit(by_storage(_capacity(par, s, v, r, s.node_state, "node"), s), s), "storage_capacity_ed_p"


#: The columns of the retirement tables: the capacity leaving service at the start of a period, by cause.
RETIREMENT_CAUSES = ("end_of_life", "economic", "replaced", "extended")
_COHORT_ROWS = ("cohort", "kind", "period_online", "period_end_of_life", "period")
_CLASSES = (("unit", "process_unit"), ("connection", "process_connection"), ("storage", "node_state"))


def retirement_causes(cohorts, periods: list[str], floor=None):
    """``[e, d, end_of_life, economic, replaced, extended]`` (MW, MWh) of the cohort capacity ``cohorts`` (the
    union of :func:`flextool.engine.output._cohort_capacity.read_cohort_capacity` in the realized ``periods``):

        economic[e,d]    = Σ_c retired_in_period[c,d]
        extended[e,d]    = Σ_{c extension, d_on(c) = d} (capacity + retired)[c,d]
        replaced[e,d]    = Σ_{c replacement, d_on(c) = d} capacity[c,d]
        end_of_life[e,d] = Σ_k max(0, N[k,d⁻] − N[k,d] − econ[k,d]) − extended[e,d]

    k a block of capacity (a cohort; the plants of a reinvest_automatic chain are one block, the chain's root),
    N[k,d] its capacity in d (0 when out of service), econ[k,d] its part retired at the start of d, d⁻ the realized
    period before d (a block in service there).  A block that leaves service (its end of life, a fall of a
    period-map ``existing``) is end of life, less the capacity a life extension keeps; a rise of a period-map
    ``existing`` is no cause.  The first realized period has no end of life.  ``floor`` ``[e, d, floor]``: the noise
    floor of each capacity (``r.capacity_floor_d``); a fall or an end of life within the floors of the capacities it
    is the difference of is 0 (_solver_noise; floor 0 without a row)."""
    rows = cohorts.filter(pl.col("d").is_in(periods))
    if rows.height == 0:
        return pl.DataFrame(schema={"e": pl.Utf8, "d": pl.Utf8, **{c: pl.Float64 for c in RETIREMENT_CAUSES}})
    order = {d: i for i, d in enumerate(periods)}
    block = pl.when(pl.col("cohort").str.starts_with("gen:")).then(
        pl.col("cohort").str.strip_prefix("gen:").str.replace(r":\d+$", "")).otherwise(pl.col("cohort"))
    held = (rows.with_columns(block=block)
                .group_by("e", "block", "d").agg(pl.col("capacity").sum(), pl.col("retired_in_period").sum()))
    before = (held.with_columns(_i=pl.col("d").replace_strict(order, return_dtype=pl.Int64) + 1)
                  .filter(pl.col("_i") < len(periods))
                  .select("e", "block", d=pl.col("_i").replace_strict(dict(enumerate(periods)), return_dtype=pl.Utf8),
                          before=pl.col("capacity")))
    floors = (floor.select(pl.col("e").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("floor").cast(pl.Float64))
              if floor is not None else pl.DataFrame(schema={"e": pl.Utf8, "d": pl.Utf8, "floor": pl.Float64}))
    # The floor of a change from d⁻ to d: the floors of the capacity in both periods.
    floors = (floors.with_columns(_i=pl.col("d").replace_strict(order, default=None, return_dtype=pl.Int64))
                    .join(floors.with_columns(_i=pl.col("d").replace_strict(order, default=None,
                                                                             return_dtype=pl.Int64) + 1)
                                .select("e", "_i", before_floor="floor"), on=["e", "_i"], how="left")
                    .select("e", "d", floor=pl.col("floor") + pl.col("before_floor").fill_null(0.0)))
    leaving = (before.join(held, on=["e", "block", "d"], how="left")
                     .join(floors, on=["e", "d"], how="left")
                     .select("e", "d", leaving=snap_within_expr(   # 0 within the floors (_solver_noise)
                         pl.col("before") - pl.col("capacity").fill_null(0.0)
                         - pl.col("retired_in_period").fill_null(0.0), pl.col("floor")
                     ).clip(lower_bound=0.0))
                     .group_by("e", "d").agg(pl.col("leaving").sum()))
    starts = pl.col("d_on") == pl.col("d")
    by_period = (rows.group_by("e", "d").agg(
        economic=pl.col("retired_in_period").sum(),
        extended=pl.when((pl.col("kind") == "extension") & starts)
                   .then(pl.col("capacity") + pl.col("retired")).otherwise(0.0).sum(),
        replaced=pl.when((pl.col("kind") == "replacement") & starts).then(pl.col("capacity")).otherwise(0.0).sum()))
    grid = rows.select("e").unique().join(pl.DataFrame({"d": periods}, schema={"d": pl.Utf8}), how="cross")
    return (grid.join(by_period, on=["e", "d"], how="left").join(leaving, on=["e", "d"], how="left")
                .join(floors, on=["e", "d"], how="left")
                .with_columns(pl.col("economic", "extended", "replaced", "leaving").fill_null(0.0))
                .with_columns(end_of_life=snap_within_expr(pl.col("leaving") - pl.col("extended"), pl.col("floor"))
                              .clip(lower_bound=0.0) + 0.0)
                .with_columns(_o=pl.col("d").replace_strict(order, return_dtype=pl.Int64))
                .sort("e", "_o")
                .select("e", "d", *RETIREMENT_CAUSES))


def cohort_capacity(par, s, v, r, debug):
    """Capacity by cohort and retirements by cause, per class (unit / connection / storage, by its state node):

    * ``<class>_cohort_capacity_ed_p`` — rows (entity, cohort, kind, period_online, period_end_of_life, period), one
      column ``capacity``: each cohort's capacity in service in the period
      (``output._cohort_capacity.cohort_capacity``), a reinvest_automatic chain under the plant in service; summed
      over the cohorts it is the ``total`` of the capacity table;
    * ``<class>_retirement_ed_p`` — rows (entity, period), columns :data:`RETIREMENT_CAUSES`
      (:func:`retirement_causes`).

    Over the periods of the capacity tables; none without a cohort table."""
    frame = getattr(v, 'cohort_capacity', None)
    if frame is None or frame.height == 0:
        return []
    periods = run_periods(s)
    rows = frame.filter(pl.col("d").is_in(periods))
    capacity_floor = getattr(r, 'capacity_floor_d', None)
    floor = (None if capacity_floor is None or capacity_floor.is_empty
             else _long(capacity_floor).select(e="entity", d="period", floor="value"))
    causes = retirement_causes(frame, periods, floor)
    results = []
    for name, members in _CLASSES:
        entity = pl.col("e").is_in(getattr(s, members).to_series().to_list())
        # A storage's capacity is its state node's, under the storage's name.
        names = pl.col("e").replace(storage_of_node(s)) if name == "storage" else pl.col("e")
        cap = rows.filter(entity).select(names.alias(name), "cohort", "kind", pl.col("d_on").alias("period_online"),
                                         pl.col("d_eol").fill_null("").alias("period_end_of_life"), pl.col("d").alias("period"), "capacity")
        gone = causes.filter(entity).select(names.alias(name), pl.col("d").alias("period"), *RETIREMENT_CAUSES)
        tables = ((cap, [name, *_COHORT_ROWS], ["capacity"], "parameter", f"{name}_cohort_capacity_ed_p"),
                  (gone, [name, "period"], RETIREMENT_CAUSES, "cause", f"{name}_retirement_ed_p"))
        for table, levels, columns, level, key in tables:
            table = ResultTable(table.select(levels), pl.DataFrame({level: columns}), table.select(columns))
            results.append((to_storage_unit(table, s) if name == "storage" else table, key))
    return results
