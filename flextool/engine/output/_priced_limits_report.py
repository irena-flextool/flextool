"""The compliance fees of the priced limits: per-solve tables of the deviations and the fees they cost.

At the per-roll write hook (:func:`flextool.engine.output._writer.write_outputs_for_solve`), while the solution is
live, :func:`write_priced_limits_report` reads the deviation variables of every priced-limit family and writes
``output_raw/priced_limits__<solve>.parquet``, one row per limit row, side and tier with a deviation:

    family     the limit family ("user constraint", "instant flow", "cumulative flow", "profile", "annual CO2 cap",
               "cumulative CO2 cap")
    entity     the limit's entity (the constraint, the flow group, the CO2 group; a profile row's entity, node and
               profile joined by ENTITY_SEPARATOR)
    side       above / below
    tier       the fee tier (params/_fees.ONE_TIER for a constant, period or time fee)
    level      step (a row per time step) / period (a row per period) / settled (a limit over several rolls or
               solves, settled from the realized amounts)
    period, time   the row's period and time step (time empty on a period or settled row)
    deviation  in the limit's unit (per year on an annualised period_total row; on a settled row the amount over
               the realized part of the period, e.g. MWh)
    fee        CUR per unit of deviation (per hour on a step row, per year on a period row)
    cost       CUR: deviation · fee · step_duration · timestep_weight on a step row (the cost of the step, as the
               other per-step costs), deviation · fee on a period row (a year's cost; a period_total row of a part
               of the period × f, the share of the period reached) and on a settled row (the cost over the realized
               part of the period, as a sum of step costs)
    reserve    the part of the deviation that is reserve held beyond the profile (a profile row whose fee is on a side the
               profile_method makes hard, of a flow whose unit, connection or storage holds reserve; else empty)

Step rows are filtered to the steps the solve realizes, period rows and settled rows to the periods whose dispatch it
realizes.  A row of capacity terms only (built in every roll) reports the share of the period the solve realizes:
deviation and cost × Σ_{realized t of d} step_duration / 8760 / period_share[d], keyed by the solve's first
realized step of the period, so the rolls of a period add up to its year (as the objective, ``window_share``).  A coarse row's deviation is a level over its coarse step, written on each of its fine steps.
:func:`read_priced_limits_parts` unions the solves (a row from the last solve that has it, as the other outputs), so
the last solve that realizes steps of a period settles it.

*Settlement*.  A limit carried over the rolls and solves of a run (the flow groups' cumulative
flow; the CO2 caps, ``_co2_fee_settlement``) is priced in each roll's objective for the violation projected so far,
but its cost is computed after the fact: :func:`settle_ladder` splits the realized excess over the period's limit,
pro rata to the hours realized so far, over the fee ladder, and :func:`settled_rows` makes the report rows.  A
violation is thus paid once, and a run that ends partway through a period pays against ``limit·H_realized``.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from flextool.engine.input._axis_enums import non_value_utf8
from flextool.engine.output._coarse_flows import coarse_steps

if TYPE_CHECKING:
    from polar_high import Solution

_logger = logging.getLogger(__name__)

REPORT_PREFIX = "priced_limits"
#: The columns of the report, in order.
COLUMNS = ("family", "entity", "side", "tier", "level", "period", "time", "deviation", "fee", "cost", "reserve")
#: The row key of the report below the solve.
KEYS = ("family", "entity", "side", "tier", "level", "period", "time")
#: The family of the user constraints' fees.
USER_CONSTRAINT = "user constraint"
#: The families of the flow groups' fees on the instant-flow rows and the cumulative-flow (period) rows.
INSTANT_FLOW = "instant flow"
CUMULATIVE_FLOW = "cumulative flow"
#: The ``level`` of a settled row (module docstring).
SETTLED = "settled"
#: The ``__kind`` of the settled rows of a limit over the whole run (``_co2_fee_settlement``).
SETTLED_RUN = "settled_run"
#: The family of the profiles' fees; its entity is the row's entity, node and profile joined by ENTITY_SEPARATOR.
PROFILE = "profile"
ENTITY_SEPARATOR = "\x1f"


def _frame(param) -> "pl.DataFrame | None":
    if param is None:
        return None
    frame = param.frame
    return frame.with_columns(pl.col(c).cast(pl.Utf8) for c in param.dims)


def _with_step_cost(frame: pl.DataFrame, fee: pl.DataFrame, key: str, flex_data) -> pl.DataFrame:
    """``frame`` (``key, tier, d, t, value``: the deviation of a row per time step) with its ``fee`` (``key, d, [t],
    tier``) and ``cost`` = value · fee · step_duration · timestep_weight (the cost of the step)."""
    on = [c for c in (key, "d", "t", "tier") if c in fee.columns]
    weight = (_frame(flex_data.p_step_duration).rename({"value": "__sd"})
              .join(_frame(flex_data.p_timestep_weight).rename({"value": "__tw"}), on=["d", "t"]))
    return (frame.join(fee.rename({"value": "fee"}), on=on, how="left")
                 .join(weight, on=["d", "t"], how="left")
                 .with_columns(cost=pl.col("value") * pl.col("fee") * pl.col("__sd") * pl.col("__tw")))


def _expanded_coarse(frame: pl.DataFrame, flex_data, family: str, key: str,
                     over: "pl.DataFrame | None" = None) -> pl.DataFrame:
    """``frame`` (a deviation per row and step, Utf8) with a coarse row's level written on each of its fine steps
    (the coarse steps of ``family``'s rows, :func:`coarse_row_partition`; with the rows ``over`` (key, d, t) of the
    family, only the steps they cover whole, which are the coarse rows, :func:`_coarse_flows.covered_steps`)."""
    from flextool.engine.model._coarse_flows import covered_steps
    from flextool.engine.output._coarse_flows import expand_steps
    from flextool.engine.preprocess.flex_data import coarse_row_partition

    if getattr(flex_data, "process_coarse_step", None) is None:
        return frame
    steps = coarse_row_partition(flex_data, family)
    if steps is None or steps.height == 0:
        return frame
    if over is not None:
        steps = covered_steps(over, steps)
    steps = steps.select(*(pl.col(c).cast(pl.Utf8) for c in (key, "d", "b_first", "t")))
    return expand_steps(frame, steps, mode="copy", p=key, d="d", t="t")


def _user_constraint_rows(sol: "Solution", flex_data) -> list[pl.DataFrame]:
    """The report rows of the user constraints' deviation variables (``vq_constraint_<side>[_period[_total]]``)."""
    names = getattr(sol, "_vars", {})
    out: list[pl.DataFrame] = []
    for side in ("above", "below"):
        fee = _frame(getattr(flex_data, f"p_constraint_fee_{side}", None))
        if fee is None:
            continue
        for level, kind in (("", "step"), ("_period", "period"), ("_period_total", "period_total")):
            name = f"vq_constraint_{side}{level}"
            if name not in names:
                continue
            frame = sol.value(name)
            if frame is None or frame.height == 0:
                continue
            frame = frame.with_columns(pl.col(c).cast(pl.Utf8) for c in frame.columns if c != "value")
            if kind == "step":
                frame = _with_step_cost(_expanded_coarse(frame, flex_data, "user_constraint", "cn"), fee, "cn",
                                        flex_data)
            else:
                per = fee.group_by("cn", "d", "tier").agg(pl.col("value").first().alias("fee"))
                frame = (frame.join(per, on=["cn", "d", "tier"], how="left")
                         .with_columns(t=pl.lit(None, dtype=pl.Utf8), cost=pl.col("value") * pl.col("fee")))
                if kind == "period_total":
                    # The deviation is per year of the part of the period reached (f): it costs f of a year's fee.
                    frame = _on_split_labels(
                        frame.join(_share_reached(flex_data), on="d", how="left")
                        .with_columns(cost=pl.col("cost") * pl.col("__f").fill_null(1.0)).drop("__f"), flex_data)
            out.append(frame.select(
                pl.lit(USER_CONSTRAINT).alias("family"), pl.col("cn").alias("entity"), pl.lit(side).alias("side"),
                "tier", pl.lit("step" if kind == "step" else "period").alias("level"),
                pl.col("d").alias("period"), pl.col("t").alias("time"),
                pl.col("value").cast(pl.Float64).alias("deviation"), pl.col("fee").cast(pl.Float64),
                pl.col("cost").cast(pl.Float64),
                pl.lit(kind).alias("__kind")))
    return out


def _share_reached(flex_data) -> pl.DataFrame:
    """``[d, __f]`` (Utf8 d): f_d_k, the share of each period's hours reached by the end of the solve's horizon (a
    forecast branch period inheriting its period's); empty without it (every period reached whole)."""
    from flextool.engine.model._common import branch_periods_inherit

    fdk = getattr(flex_data, "p_co2_f_d_k", None)
    if fdk is None:
        return pl.DataFrame(schema={"d": pl.Utf8, "__f": pl.Float64})
    frame = fdk.frame
    return (branch_periods_inherit(flex_data, frame.select("d", "value"), ())
            .select(pl.col("d").cast(pl.Utf8), pl.col("value").cast(pl.Float64).alias("__f")))


def _on_split_labels(frame: pl.DataFrame, flex_data) -> pl.DataFrame:
    """``frame`` (cn, tier, d, … value, cost; Utf8 keys) with the rows of a split realization roll's forecast paths (on
    their branch periods) put on the period label: per (cn, tier) the branch-weighted deviation and cost, what the
    objective pays.  The label is the period the roll realizes, so the report keeps the row, and the roll that ends
    the period overwrites it with its own.  Unchanged without a split roll."""
    from flextool.engine.preprocess._step_relations import labels_with_steps

    label_of = {f: p for p, fs in labels_with_steps(flex_data).items() for f in fs}
    if not label_of or frame.height == 0:
        return frame
    weight = _frame(getattr(flex_data, "pd_branch_weight", None))
    weights = {} if weight is None else dict(weight.select("d", pl.col("value").cast(pl.Float64)).iter_rows())
    on_path = pl.col("d").is_in(list(label_of))
    path = (frame.filter(on_path)
            .with_columns(__w=pl.col("d").replace_strict(weights, default=1.0, return_dtype=pl.Float64),
                          d=pl.col("d").replace_strict(label_of, return_dtype=pl.Utf8))
            .sort("cn", "tier", "d")
            .group_by("cn", "tier", "d", maintain_order=True)
            .agg((pl.col("value") * pl.col("__w")).sum(), pl.col("fee").first(), pl.col("t").first(),
                 (pl.col("cost") * pl.col("__w")).sum()))
    return pl.concat([frame.filter(~on_path), path.select(frame.columns)], how="vertical_relaxed")


def _instant_flow_rows(sol: "Solution", flex_data) -> list[pl.DataFrame]:
    """The report rows of the flow groups' instant-flow deviation variables (``vq_instant_flow_<side>``)."""
    from flextool.engine.model._cumulative_invest import _instant_flow_support

    names = getattr(sol, "_vars", {})
    out: list[pl.DataFrame] = []
    for side, limit in (("above", "max"), ("below", "min")):
        fee = _frame(getattr(flex_data, f"p_flowgroup_fee_{side}_{limit}_instant_flow", None))
        name = f"vq_instant_flow_{side}"
        if fee is None or name not in names:
            continue
        frame = sol.value(name)
        if frame is None or frame.height == 0:
            continue
        frame = frame.with_columns(pl.col(c).cast(pl.Utf8) for c in frame.columns if c != "value")
        cap = getattr(flex_data, f"pdt_{limit}_instant_flow", None)
        over = (None if cap is None else _instant_flow_support(
            _frame(cap), _frame(flex_data.p_step_duration).select("d", "t").unique()))
        frame = _with_step_cost(_expanded_coarse(frame, flex_data, "instant_flow", "g", over), fee, "g", flex_data)
        out.append(frame.select(
            pl.lit(INSTANT_FLOW).alias("family"), pl.col("g").alias("entity"), pl.lit(side).alias("side"), "tier",
            pl.lit("step").alias("level"), pl.col("d").alias("period"), pl.col("t").alias("time"),
            pl.col("value").cast(pl.Float64).alias("deviation"), pl.col("fee").cast(pl.Float64),
            pl.col("cost").cast(pl.Float64), pl.lit("step").alias("__kind")))
    return out


def settle_ladder(excess: pl.DataFrame, keys: "list[str]", fee: pl.DataFrame, quantity: pl.DataFrame
                  ) -> pl.DataFrame:
    """The realized excess of a limit priced through its fee ladder (module docstring, *Settlement*).

    ``excess`` ``[*keys, excess, scale]``: the excess over the limit (≥ 0) in the unit of the ladder's tier
    quantities, and the factor from that unit to the reported amount (e.g. the realized hours, from an average MW to
    MWh; 1 when the ladder is in the reported unit).  ``fee`` ``[*keys, tier, value]`` and ``quantity`` ``[*keys,
    tier, value]`` (Utf8 keys): the ladder (``params/_fees.fee_from_source``; a constant or period fee is one
    unlimited tier).  The excess fills the tiers in the order of their fees (non-decreasing, as the LP fills them);
    any excess beyond a finite last tier (where the limit is hard: a solver tolerance) goes to the last tier.
    Returns ``[*keys, tier, deviation, fee, cost]``: deviation = the tier's part · scale, cost = deviation · fee;
    a key without a ladder has no row.  Family-neutral: the flow groups' cumulative flow and the CO2 caps."""
    tiers = (fee.select(*keys, "tier", pl.col("value").alias("fee"))
             .join(quantity.select(*keys, "tier", pl.col("value").alias("__q")), on=[*keys, "tier"], how="left")
             .join(excess.select(*keys, "excess", "scale"), on=keys, how="inner")
             .sort(*keys, "fee", "tier"))
    before = pl.col("__q").shift(1, fill_value=0.0).cum_sum().over(keys)   # the quantity of the cheaper tiers
    last = pl.int_range(pl.len()).over(keys) == pl.len().over(keys) - 1
    part = pl.when(last).then(pl.col("excess") - before).otherwise(
        pl.min_horizontal(pl.col("excess") - before, pl.col("__q")))
    return (tiers.with_columns(__part=pl.max_horizontal(part, pl.lit(0.0)).fill_nan(0.0))
                 .with_columns(deviation=pl.col("__part") * pl.col("scale"))
                 .select(*keys, "tier", "deviation", "fee", cost=pl.col("deviation") * pl.col("fee")))


def settled_rows(family: str, entity: str, side: str, settled: pl.DataFrame) -> pl.DataFrame:
    """Report rows (with ``__kind`` = settled) of a :func:`settle_ladder` result ``settled`` keyed ``[entity, d]``
    (the period of the limit, Utf8): ``family``, the entity column ``entity`` and the side priced."""
    return settled.select(
        pl.lit(family).alias("family"), pl.col(entity).alias("entity"), pl.lit(side).alias("side"), "tier",
        pl.lit(SETTLED).alias("level"), pl.col("d").alias("period"), pl.lit(None, dtype=pl.Utf8).alias("time"),
        pl.col("deviation").cast(pl.Float64), pl.col("fee").cast(pl.Float64), pl.col("cost").cast(pl.Float64),
        pl.lit(SETTLED).alias("__kind"))


def _cumulative_flow_rows(sol: "Solution", flex_data) -> list[pl.DataFrame]:
    """The settled report rows of the flow groups' cumulative-flow fees: per (group, period) realized so far, the
    excess of the realized average flow R/H over the max (the shortfall below the min) in MW, priced through the fee
    ladder (tier quantities in MW of average flow) and reported in MWh over the realized hours H.  R and H are the
    history the solve read plus its own realized flow (the total the next solve reads,
    ``emit/_flowgroup_accumulators``)."""
    from flextool.engine.preprocess.emit._flowgroup_accumulators import flowgroup_realized_increment
    from flextool.engine.solve._realized_timeline import add_totals

    fees = []
    for side, limit, sign in (("above", "max", 1.0), ("below", "min", -1.0)):
        fee = _frame(getattr(flex_data, f"p_flowgroup_fee_{side}_{limit}_cumulative_flow", None))
        quantity = _frame(getattr(flex_data, f"p_flowgroup_fee_{side}_{limit}_cumulative_flow_quantity", None))
        cap = _frame(getattr(flex_data, f"pd_{limit}_cumulative_flow", None))
        if fee is not None and quantity is not None and cap is not None and cap.height > 0:
            fees.append((side, sign, fee, quantity, cap))
    if not fees:
        return []
    prior = getattr(flex_data, "flowgroup_realized", None)
    if prior is not None:
        prior = prior.rename({"g": "group", "d": "period"})
    carrier = add_totals("flowgroup", [prior, flowgroup_realized_increment(flex_data, sol)])
    if carrier is None:
        return []
    realized = getattr(flex_data, "realized_dispatch", None)
    if realized is None or realized.height == 0:
        return []
    periods = realized.select(pl.col("period").cast(pl.Utf8).alias("d")).unique()
    hist = (carrier.select(pl.col("group").cast(pl.Utf8).alias("g"), pl.col("period").cast(pl.Utf8).alias("d"),
                           pl.col("flow").alias("R"), pl.col("hours").alias("H"))
            .join(periods, on="d", how="semi").filter(pl.col("H") > 0.0))
    out = []
    for side, sign, fee, quantity, cap in fees:
        excess = (hist.join(cap.select("g", "d", pl.col("value").alias("__cap")), on=["g", "d"], how="inner")
                  .select("g", "d", excess=pl.max_horizontal(sign * (pl.col("R") / pl.col("H") - pl.col("__cap")),
                                                             pl.lit(0.0)),
                          scale="H"))
        settled = settle_ladder(excess, ["g", "d"], fee, quantity)
        if settled.height > 0:
            out.append(settled_rows(CUMULATIVE_FLOW, "g", side, settled))
    return out


def _display(frame: pl.DataFrame, flex_data, kind: str) -> pl.DataFrame:
    """``frame`` (Utf8 keys of a flow (``kind`` "flow": p, source, sink, f) or state ("state": n, f) profile row)
    with ``entity``: the row's entity, node and profile joined by :data:`ENTITY_SEPARATOR` — a built-in storage's
    internal unit, connection or state node shown as its storage; a flow's node is its sink, or its source on an
    input arc (sink = the unit) or a charge arc into a storage's state node; a direct unit's one flow (input → output)
    shows its output node."""
    owner = getattr(flex_data, "storage_internal_entity" if kind == "flow" else "storage_state_node", None)
    key = "p" if kind == "flow" else "n"
    if owner is not None and owner.height > 0:
        names = (owner.select(pl.col(owner.columns[1]).cast(pl.Utf8).alias(key),
                              pl.col("storage").cast(pl.Utf8).alias("__owner")).unique(subset=[key], keep="first"))
        frame = frame.join(names, on=key, how="left")
    else:
        frame = frame.with_columns(pl.lit(None, dtype=pl.Utf8).alias("__owner"))
    if kind == "flow":
        state = getattr(flex_data, "storage_state_node", None)
        inner = [] if state is None else state.get_column("n").cast(pl.Utf8).unique().to_list()
        node = (pl.when((pl.col("sink") == pl.col("p")) | pl.col("sink").is_in(inner)).then(pl.col("source"))
                .otherwise(pl.col("sink")))
    else:
        node = pl.col("n")
    entity = pl.concat_str([pl.coalesce("__owner", key), node, pl.col("f")], separator=ENTITY_SEPARATOR)
    return frame.with_columns(entity.alias("entity")).drop("__owner")


def _profile_rows(sol: "Solution", flex_data) -> list[pl.DataFrame]:
    """The report rows of the profiles' fees: the deviation variables ``vq_profile_{flow,state}_<side>`` and the
    determined deviation of an upper_limit (lower_limit) flow row with one unlimited tier, sign·(flow − PK) with
    PK = profile·av·capacity in service (``model/core/_profile_fees``), in MW (MWh of storage level on a state)."""
    from flextool.engine.model.core._profile_fees import fee_groups
    from flextool.engine.output._coarse_flows import var_values

    out: list[pl.DataFrame] = []
    weight = None
    for kind, size_param, size_key in (("flow", "p_unitsize", "p"), ("state", "p_state_unitsize", "n")):
        keys, fees, groups = fee_groups(flex_data, kind)
        if not groups:
            continue
        size = _frame(getattr(flex_data, size_param)).select(size_key, pl.col("value").alias("__us"))
        if weight is None:
            weight = (_frame(flex_data.p_step_duration).rename({"value": "__sd"})
                      .join(_frame(flex_data.p_timestep_weight).rename({"value": "__tw"}), on=["d", "t"]))
        for side, (fee_param, quantity) in fees.items():
            fee = _frame(fee_param).rename({"value": "fee"})
            parts = []
            values = var_values(sol, flex_data, f"vq_profile_{kind}_{side}")
            if values is not None and values.height > 0:
                values = values.with_columns(pl.col(c).cast(pl.Utf8) for c in values.columns if c != "value")
                parts.append(values.join(size, on=size_key, how="inner")
                             .select(*keys, "tier", "d", "t", (pl.col("value") * pl.col("__us")).alias("deviation")))
            determined = groups.get(("det", side))
            if determined is not None and determined.height > 0:
                parts.append(_determined(sol, flex_data, determined, side, size, quantity))
            if not parts:
                continue
            frame = pl.concat(parts, how="vertical_relaxed")
            on = [c for c in (*keys, "d", "t", "tier") if c in fee.columns]
            frame = (frame.join(fee, on=on, how="left").join(weight, on=["d", "t"], how="left")
                     .with_columns(cost=pl.col("deviation") * pl.col("fee") * pl.col("__sd") * pl.col("__tw")))
            relaxed = groups.get(("relax", side)) if kind == "flow" else None
            frame = _with_reserve_part(sol, flex_data, frame, relaxed, side, size)
            frame = _display(frame, flex_data, kind)
            out.append(frame.select(
                pl.lit(PROFILE).alias("family"), "entity", pl.lit(side).alias("side"), "tier",
                pl.lit("step").alias("level"), pl.col("d").alias("period"), pl.col("t").alias("time"),
                pl.col("deviation").cast(pl.Float64), pl.col("fee").cast(pl.Float64), pl.col("cost").cast(pl.Float64),
                "reserve", pl.lit("step").alias("__kind")))
    return out


def _with_reserve_part(sol, flex_data, frame: pl.DataFrame, relaxed: "pl.DataFrame | None", side: str,
                       size: pl.DataFrame) -> pl.DataFrame:
    """*frame* (``p, source, sink, f, tier, d, t, deviation, fee, …``: the flow deviations of a side) with ``reserve``: of the
    *relaxed* rows (a fee on a hard side: one deviation for the flow and its reserve) whose process holds reserve, the part of
    the deviation that the flow alone does not explain.  The flow's own deviation takes the cheapest tiers.  Null elsewhere."""
    active = getattr(flex_data, "process_reserve_upDown_node_active", None)
    if relaxed is None or relaxed.height == 0 or active is None or active.height == 0:
        return frame.with_columns(reserve=pl.lit(None, dtype=pl.Float64))
    arc = ["p", "source", "sink", "f"]
    holders = non_value_utf8(active.select("p")).unique()
    cells = non_value_utf8(relaxed.select(*arc, "d")).unique().join(holders, on="p", how="semi")
    gap = _flow_gap(sol, flex_data, cells, side, size)
    steps = coarse_steps(flex_data)
    if steps is not None:
        # The row of a coarse process is averaged over its coarse step, and so is its deviation.
        hours = _frame(flex_data.p_step_duration).rename({"value": "__h"})
        mean = (pl.col("gap") * pl.col("__h")).sum() / pl.col("__h").sum()
        gap = (gap.join(non_value_utf8(steps), on=["p", "d", "t"], how="left").join(hours, on=["d", "t"], how="left")
               .with_columns(gap=pl.when(pl.col("b_first").is_null()).then("gap").otherwise(mean.over(*arc, "d", "b_first"))))
    step = [*arc, "d", "t"]
    cheaper = pl.col("deviation").cum_sum().over(step, order_by=["fee", "tier"]) - pl.col("deviation")
    flow_part = (pl.col("gap") - cheaper).clip(0.0, pl.col("deviation"))
    return (frame.join(gap.select(*step, "gap"), on=step, how="left", maintain_order="left")
            .with_columns(reserve=pl.when(pl.col("gap").is_not_null()).then(pl.col("deviation") - flow_part)).drop("gap"))


def _determined(sol, flex_data, cells: pl.DataFrame, side: str, size: pl.DataFrame, quantity) -> pl.DataFrame:
    """``[p, source, sink, f, tier, d, t, deviation]`` (MW) of the determined deviation of the flow rows ``cells``
    (``(p, source, sink, f, d)``, :func:`_flow_gap`); the tier is the fee's one tier (its label from ``quantity``: a
    one-tier ladder keeps its own)."""
    tiers = non_value_utf8(_frame(quantity).select("p", "source", "sink", "f", "d", "tier"))
    return (_flow_gap(sol, flex_data, cells, side, size)
            .join(tiers, on=["p", "source", "sink", "f", "d"], how="inner", maintain_order="left")
            .select("p", "source", "sink", "f", "tier", "d", "t", pl.col("gap").alias("deviation")))


def _flow_gap(sol, flex_data, cells: pl.DataFrame, side: str, size: pl.DataFrame) -> pl.DataFrame:
    """``[p, source, sink, f, d, t, gap]`` (MW) of the flow rows ``cells`` ``(p, source, sink, f, d)``: how far the flow alone,
    without its reserve, is beyond its profile on *side*, (PK − flow)·unitsize below, (flow − PK)·unitsize above (negative on
    the other side), PK = profile·av·(exist + inv − div)."""
    from flextool.engine.input._param_shapes import promote_param_to_dt
    from flextool.engine.output._capacity_margin import with_units_in_service
    from flextool.engine.output._coarse_flows import net_flow_values
    dt = non_value_utf8(flex_data.dt.select("d", "t"))
    rows = non_value_utf8(cells.select("p", "source", "sink", "f", "d")).join(dt, on="d", how="inner")
    flows = net_flow_values(sol, flex_data)
    flows = flows.with_columns(pl.col(c).cast(pl.Utf8) for c in flows.columns if c != "value")
    rows = rows.join(flows.rename({"value": "__flow"}), on=["p", "source", "sink", "d", "t"], how="left")
    profile = non_value_utf8(promote_param_to_dt(flex_data.p_profile_value, flex_data.dt).collect())
    rows = rows.join(profile.rename({"value": "__profile"}), on=["f", "d", "t"], how="left")
    if flex_data.p_process_availability is not None:
        avail = non_value_utf8(promote_param_to_dt(flex_data.p_process_availability, flex_data.dt).collect())
        rows = rows.join(avail.rename({"value": "__av"}), on=["p", "d", "t"], how="left")
    else:
        rows = rows.with_columns(pl.lit(None, dtype=pl.Float64).alias("__av"))
    rows = with_units_in_service(flex_data, sol, rows)
    count = pl.col("exist").fill_null(0.0) + pl.col("inv").fill_null(0.0) - pl.col("div").fill_null(0.0)
    limit = pl.col("__profile").fill_null(0.0) * pl.col("__av").fill_null(1.0) * count
    gap = (limit - pl.col("__flow").fill_null(0.0)) if side == "below" else (pl.col("__flow").fill_null(0.0) - limit)
    return (rows.join(size, on="p", how="inner")
            .select("p", "source", "sink", "f", "d", "t", (gap * pl.col("__us")).alias("gap")))


def priced_limits_report(sol: "Solution", flex_data, *, provider=None, work_folder: "Path | None" = None
                         ) -> "pl.DataFrame | None":
    """The report rows of every priced-limit family of a solved solve (module docstring), with a ``__kind`` column
    (step / period / period_total / settled / settled_run) for the realization filter; None without a fee."""
    from flextool.engine.output._co2_fee_settlement import co2_cap_rows

    if flex_data is None or sol is None:
        return None
    parts = [*_user_constraint_rows(sol, flex_data), *_instant_flow_rows(sol, flex_data),
             *_cumulative_flow_rows(sol, flex_data), *_profile_rows(sol, flex_data),
             *co2_cap_rows(sol, flex_data, provider=provider, work_folder=work_folder)]
    if not parts:
        return None
    parts = [p if "reserve" in p.columns else p.with_columns(reserve=pl.lit(None, dtype=pl.Float64)) for p in parts]
    return pl.concat([p.select(*COLUMNS, "__kind") for p in parts], how="vertical_relaxed")


def _realized_share(rows: pl.DataFrame, steps: pl.DataFrame, flex_data, provider) -> pl.DataFrame:
    """The rows of capacity terms only (``kind == "period"``) on the periods of the realized ``steps`` (period,
    time), deviation and cost × the share of the period the solve realizes (module docstring), ``time`` = the
    solve's first realized step of the period."""
    if rows.height == 0 or steps.height == 0:
        return rows.clear()
    from flextool.engine.input._constants import HOURS_PER_YEAR

    from flextool.engine.preprocess._period_reach import counted_hours

    sd = counted_hours(provider, _frame(flex_data.p_step_duration)).rename({"d": "period", "t": "time", "value": "__sd"})
    share = _frame(flex_data.p_period_share).rename({"d": "period", "value": "__ps"})
    from flextool.engine.preprocess._step_relations import first_steps

    first = (first_steps(steps.select(d="period", t="time"), flex_data.dt)
             .select(period="d", __first="t"))
    realized = (steps.join(sd, on=["period", "time"], how="inner")
                .group_by("period").agg(pl.col("__sd").sum())
                .join(first, on="period", how="inner")
                .join(share, on="period", how="inner")
                .with_columns((pl.col("__sd") / HOURS_PER_YEAR / pl.col("__ps")).alias("__r")))
    return (rows.join(realized.select("period", "__first", "__r"), on="period", how="inner")
            .with_columns(time=pl.col("__first"), deviation=pl.col("deviation") * pl.col("__r"),
                          cost=pl.col("cost") * pl.col("__r"))
            .drop("__first", "__r"))


def write_priced_limits_report(sol: "Solution", flex_data, *, output_dir: Path, solve_name: str, provider=None,
                               work_folder: "Path | None" = None) -> "pl.DataFrame | None":
    """Evaluate and persist the compliance fees of one solve (module docstring); returns the rows written (a
    leading ``solve`` column), or None when the solve has no fee."""
    from flextool.engine.output._reserve_report import _realized_steps

    report = priced_limits_report(sol, flex_data, provider=provider, work_folder=work_folder)
    if report is None:
        return None
    steps = _realized_steps(flex_data, provider)
    if steps is not None:
        dispatch = steps.select("period").unique()
        kind = pl.col("__kind")
        report = pl.concat([
            report.filter(kind == "step").join(steps, on=["period", "time"], how="semi"),
            report.filter(kind == "period_total").join(dispatch, on="period", how="semi"),
            _realized_share(report.filter(kind == "period"), steps, flex_data, provider),
            # Settled from the realized periods only; a forecast fan's realized-dispatch sibling re-solves the same
            # window right after it and its rows win (the last solve that has a row).
            report.filter(kind == SETTLED).join(dispatch, on="period", how="semi"),
            # A limit over the whole run (the cumulative CO2 cap): every realized period's rows, from a solve that
            # realizes steps (the last one wins them all).
            report.filter(kind == SETTLED_RUN) if dispatch.height > 0 else report.clear(),
        ], how="vertical_relaxed")
    report = report.select(pl.lit(solve_name, dtype=pl.Utf8).alias("solve"), *COLUMNS)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report.write_parquet(output_dir / f"{REPORT_PREFIX}__{solve_name}.parquet")
    return report


def read_priced_limits_parts(output_dir: Path, solve_order: "dict[str, int] | None" = None
                             ) -> "pl.DataFrame | None":
    """The per-solve parquets ``priced_limits__<solve>.parquet`` of ``output_dir`` unioned over the solves: each
    row key (:data:`KEYS`) from the last solve (in ``solve_order``, else file order) that has it.  None without any
    row."""
    parts = sorted(Path(output_dir).glob(f"{REPORT_PREFIX}__*.parquet"))
    frames = [f for f in (pl.read_parquet(p) for p in parts) if f.height > 0]
    if not frames:
        return None
    order = solve_order or {}
    frames.sort(key=lambda f: order.get(str(f["solve"][0]), -1))
    union = pl.concat([f.with_columns(__part=pl.lit(i, dtype=pl.Int32)) for i, f in enumerate(frames)],
                      how="vertical_relaxed")
    return (union.sort("__part").unique(subset=list(KEYS), keep="last", maintain_order=True)
                 .drop("__part"))
