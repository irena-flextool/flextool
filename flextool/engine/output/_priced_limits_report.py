"""The compliance fees of the priced limits: per-solve tables of the deviations and the fees they cost.

At the per-roll write hook (:func:`flextool.engine.output._writer.write_outputs_for_solve`), while the solution is
live, :func:`write_priced_limits_report` reads the deviation variables of every priced-limit family and writes
``output_raw/priced_limits__<solve>.parquet``, one row per limit row, side and tier with a deviation:

    family     the limit family ("user constraint")
    entity     the limit's entity (the constraint)
    side       above / below
    tier       the fee tier (params/_fees.ONE_TIER for a constant, period or time fee)
    level      step (a row per time step) / period (a row per period)
    period, time   the row's period and time step (time empty on a period row)
    deviation  in the limit's unit (per year on an annualised period_total row)
    fee        CUR per unit of deviation (per hour on a step row, per year on a period row)
    cost       CUR: deviation · fee · step_duration · timestep_weight on a step row (the cost of the step, as the
               other per-step costs), deviation · fee on a period row (a year's cost)

Step rows are filtered to the steps the solve realizes, period rows to the periods whose dispatch it realizes (a
row per period of capacity terms only: the periods whose investments it realizes).  A coarse row's deviation is a
level over its coarse step, written on each of its fine steps.  :func:`read_priced_limits_parts` unions the solves
(a row from the last solve that has it, as the other outputs).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from polar_high import Solution

_logger = logging.getLogger(__name__)

REPORT_PREFIX = "priced_limits"
#: The columns of the report, in order.
COLUMNS = ("family", "entity", "side", "tier", "level", "period", "time", "deviation", "fee", "cost")
#: The row key of the report below the solve.
KEYS = ("family", "entity", "side", "tier", "level", "period", "time")
#: The family of the user constraints' fees.
USER_CONSTRAINT = "user constraint"
#: The family of the profiles' fees; its entity is the row's entity, node and profile joined by ENTITY_SEPARATOR.
PROFILE = "profile"
ENTITY_SEPARATOR = "\x1f"
_REALIZED_INVEST_KEY = "solve_data/realized_invest_periods_of_current_solve"


def _frame(param) -> "pl.DataFrame | None":
    if param is None:
        return None
    frame = param.frame
    frame = frame.collect() if isinstance(frame, pl.LazyFrame) else frame
    return frame.with_columns(pl.col(c).cast(pl.Utf8) for c in param.dims)


def _user_constraint_rows(sol: "Solution", flex_data) -> list[pl.DataFrame]:
    """The report rows of the user constraints' deviation variables (``vq_constraint_<side>[_period[_total]]``)."""
    from flextool.engine.output._coarse_flows import _expand
    from flextool.engine.preprocess.flex_data import coarse_row_partition

    names = getattr(sol, "_vars", {})
    weight = None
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
                steps = (coarse_row_partition(flex_data, "user_constraint")
                         if getattr(flex_data, "process_coarse_step", None) is not None else None)
                if steps is not None and steps.height > 0:
                    steps = steps.select(*(pl.col(c).cast(pl.Utf8) for c in ("cn", "d", "b_first", "t")))
                    frame = _expand(frame, steps, mode="copy", p="cn", d="d", t="t", value="value")
                on = [c for c in ("cn", "d", "t", "tier") if c in fee.columns]
                frame = frame.join(fee.rename({"value": "fee"}), on=on, how="left")
                if weight is None:
                    weight = (_frame(flex_data.p_step_duration).rename({"value": "__sd"})
                              .join(_frame(flex_data.p_timestep_weight).rename({"value": "__tw"}), on=["d", "t"]))
                frame = (frame.join(weight, on=["d", "t"], how="left")
                         .with_columns(cost=pl.col("value") * pl.col("fee") * pl.col("__sd") * pl.col("__tw")))
            else:
                per = fee.group_by("cn", "d", "tier").agg(pl.col("value").first().alias("fee"))
                frame = (frame.join(per, on=["cn", "d", "tier"], how="left")
                         .with_columns(t=pl.lit(None, dtype=pl.Utf8), cost=pl.col("value") * pl.col("fee")))
            out.append(frame.select(
                pl.lit(USER_CONSTRAINT).alias("family"), pl.col("cn").alias("entity"), pl.lit(side).alias("side"),
                "tier", pl.lit("step" if kind == "step" else "period").alias("level"),
                pl.col("d").alias("period"), pl.col("t").alias("time"),
                pl.col("value").cast(pl.Float64).alias("deviation"), pl.col("fee").cast(pl.Float64),
                pl.col("cost").cast(pl.Float64),
                pl.lit(kind).alias("__kind")))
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
            frame = _display(frame, flex_data, kind)
            out.append(frame.select(
                pl.lit(PROFILE).alias("family"), "entity", pl.lit(side).alias("side"), "tier",
                pl.lit("step").alias("level"), pl.col("d").alias("period"), pl.col("t").alias("time"),
                pl.col("deviation").cast(pl.Float64), pl.col("fee").cast(pl.Float64), pl.col("cost").cast(pl.Float64),
                pl.lit("step").alias("__kind")))
    return out


def _determined(sol, flex_data, cells: pl.DataFrame, side: str, size: pl.DataFrame, quantity) -> pl.DataFrame:
    """``[p, source, sink, f, tier, d, t, deviation]`` (MW) of the determined deviation of the flow rows ``cells``
    (``(p, source, sink, f, d)``): (PK − flow)·unitsize below, (flow − PK)·unitsize above, PK = profile·av·(exist +
    inv − div); the tier is the fee's one tier (its label from ``quantity``: a one-tier ladder keeps its own)."""
    from flextool.engine.input._param_shapes import promote_param_to_dt
    from flextool.engine.model._group_slack import with_units_in_service
    from flextool.engine.output._coarse_flows import var_values
    dt = _frame_utf8(flex_data.dt.select("d", "t"))
    tiers = _frame_utf8(_frame(quantity).select("p", "source", "sink", "f", "d", "tier"))
    rows = (_frame_utf8(cells.select("p", "source", "sink", "f", "d"))
            .join(tiers, on=["p", "source", "sink", "f", "d"], how="inner").join(dt, on="d", how="inner"))
    flows = var_values(sol, flex_data, "v_flow")
    flows = flows.with_columns(pl.col(c).cast(pl.Utf8) for c in flows.columns if c != "value")
    rows = rows.join(flows.rename({"value": "__flow"}), on=["p", "source", "sink", "d", "t"], how="left")
    profile = _frame_utf8(promote_param_to_dt(flex_data.p_profile_value, flex_data.dt).collect())
    rows = rows.join(profile.rename({"value": "__profile"}), on=["f", "d", "t"], how="left")
    if flex_data.p_process_availability is not None:
        avail = _frame_utf8(promote_param_to_dt(flex_data.p_process_availability, flex_data.dt).collect())
        rows = rows.join(avail.rename({"value": "__av"}), on=["p", "d", "t"], how="left")
    else:
        rows = rows.with_columns(pl.lit(None, dtype=pl.Float64).alias("__av"))
    rows = with_units_in_service(flex_data, sol, rows)
    count = pl.col("exist").fill_null(0.0) + pl.col("inv").fill_null(0.0) - pl.col("div").fill_null(0.0)
    limit = pl.col("__profile").fill_null(0.0) * pl.col("__av").fill_null(1.0) * count
    gap = (limit - pl.col("__flow").fill_null(0.0)) if side == "below" else (pl.col("__flow").fill_null(0.0) - limit)
    return (rows.join(size, on="p", how="inner")
            .select("p", "source", "sink", "f", "tier", "d", "t",
                    (gap * pl.col("__us")).alias("deviation")))


def _frame_utf8(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.col(c).cast(pl.Utf8) for c in frame.columns if c != "value")


def priced_limits_report(sol: "Solution", flex_data) -> "pl.DataFrame | None":
    """The report rows of every priced-limit family of a solved solve (module docstring), with a ``__kind`` column
    (step / period / period_total) for the realization filter; None without a fee."""
    if flex_data is None or sol is None:
        return None
    parts = _user_constraint_rows(sol, flex_data) + _profile_rows(sol, flex_data)
    if not parts:
        return None
    return pl.concat(parts, how="vertical_relaxed")


def write_priced_limits_report(sol: "Solution", flex_data, *, output_dir: Path, solve_name: str, provider=None
                               ) -> "pl.DataFrame | None":
    """Evaluate and persist the compliance fees of one solve (module docstring); returns the rows written (a
    leading ``solve`` column), or None when the solve has no fee."""
    from flextool.engine.output._reserve_report import _realized_steps

    report = priced_limits_report(sol, flex_data)
    if report is None:
        return None
    steps = _realized_steps(flex_data, provider)
    if steps is not None:
        dispatch = steps.select("period").unique()
        invest = None
        if provider is not None and provider.has(_REALIZED_INVEST_KEY):
            rip = provider.get(_REALIZED_INVEST_KEY)
            invest = rip.select(pl.col(rip.columns[0]).cast(pl.Utf8).alias("period")).unique()
        kind = pl.col("__kind")
        report = pl.concat([
            report.filter(kind == "step").join(steps, on=["period", "time"], how="semi"),
            report.filter(kind == "period_total").join(dispatch, on="period", how="semi"),
            report.filter(kind == "period").join(invest if invest is not None else dispatch, on="period",
                                                 how="semi"),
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
