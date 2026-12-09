"""Compliance fees of the priced limits: one side's fee of a family of limit rows, read in every shape as a ladder.

A fee parameter (``constraint.fee_above`` …, :data:`._param_shapes.LADDER_PARAMS`) takes a constant, a period map,
a time map, a period + time map, or a tier ladder ``tier -> {price, quantity}`` (optionally under a period).  Every
shape becomes the same pair of Params, so the model has one code path (a constant is a one-tier ladder):

    fee[key, d, (t), tier]      CUR per unit of deviation; t only when some entity gives a time series
    quantity[key, d, tier]      the tier's deviation cap, inf = unlimited

    constant / period / time value v:     one tier ONE_TIER, fee v, quantity inf
    ladder (tier_k, price_k, quantity_k): tiers in their authored order; quantity absent = inf

over the periods of the solve (``dt``; a stochastic branch period takes its anchor period's value, as every other
period-keyed input).  The tier column is ``tier`` (Utf8, the user's own labels), not the commodity ladders' axis
``i``.  Checks (:class:`FlexToolConfigError`): a negative or NaN fee, a tier quantity ≤ 0 or NaN, a tier without a
price, fees that decrease from one tier to the next, a time series where the family allows none, a time series that
leaves out a time step of the solve or has ``inf`` in a step.  A tier with fee ``inf`` ends the ladder: deviation
beyond the earlier tiers is not allowed (an ``inf`` constant or period value: no tier at all, no fee there).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool.engine.input._param_shapes import (
    Shape,
    broadcast_to_period_time,
    facet_long_frame,
    resolve_ladder_param,
)
from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

#: The tier label of a fee given as a constant, a period map or a time map.
ONE_TIER = "1"
#: The fee frames' tier column (Utf8; not the commodity ladders' axis ``i``).
TIER = "tier"


def fee_from_source(source: "InputSource", entity_class: str, parameter_name: str, entity_axis: str,
                    dt: "pl.DataFrame | None", *, allow_time: bool = True) -> "tuple[Param, Param] | None":
    """``(fee, quantity)`` of ``entity_class.parameter_name`` over the periods (and time steps) of ``dt`` (module
    docstring); None when no entity gives a fee.  ``entity_axis`` names the entity column (e.g. ``cn``);
    ``allow_time`` False refuses a time series (a family whose rows are per period)."""
    if dt is None or dt.height == 0:
        return None
    what = f"{entity_class}.{parameter_name}"
    numbers, ladders = resolve_ladder_param(source, entity_class, parameter_name, period_filter=dt)
    periods = dt.select(pl.col("d").cast(pl.Utf8)).unique(maintain_order=True)
    steps = dt.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)).unique(maintain_order=True)
    parts: list[pl.DataFrame] = []
    timed = False
    if numbers is not None and numbers.frame is not None and numbers.frame.height > 0:
        frame, timed = _number_tiers(numbers, entity_axis, dt, periods, steps, what, allow_time)
        parts.append(frame)
    for resolved in ladders:
        parts.append(_ladder_tiers(resolved, entity_axis, periods, what))
    parts = [p for p in parts if p.height > 0]
    if not parts:
        return None
    # Every part has the columns [key, d, t, tier, fee, quantity, rank]; t is null but in a time series.
    long = pl.concat(parts, how="vertical_relaxed")
    long = _checked(long, entity_axis, what)
    if long.height == 0:
        return None
    timed = timed and long.get_column("t").is_not_null().any()
    if timed:
        untimed = long.filter(pl.col("t").is_null()).drop("t").join(steps, on="d", how="inner")
        long = pl.concat([long.filter(pl.col("t").is_not_null()), untimed.select(long.columns)])
        fee_dims = (entity_axis, "d", "t", TIER)
    else:
        long = long.drop("t")
        fee_dims = (entity_axis, "d", TIER)
    fee = long.select(*fee_dims, pl.col("fee").alias("value")).sort(list(fee_dims))
    quantity = (long.select(entity_axis, "d", TIER, pl.col("quantity").alias("value"))
                .unique(subset=[entity_axis, "d", TIER], keep="first", maintain_order=True)
                .sort([entity_axis, "d", TIER]))
    return Param(fee_dims, fee), Param((entity_axis, "d", TIER), quantity)


def _number_tiers(resolved, entity_axis: str, dt: pl.DataFrame, periods: pl.DataFrame, steps: pl.DataFrame,
                  what: str, allow_time: bool) -> "tuple[pl.DataFrame, bool]":
    """``([key, d, t, tier, fee, quantity, rank], timed)`` of the entities whose fee is a constant or a period /
    time map: one tier, unlimited, over the periods of ``dt`` (a time map: its steps, every step of the solve
    required; ``t`` null without one).  ``timed``: the resolved shape has a time level (the Param's dims)."""
    param = broadcast_to_period_time(resolved, entity_axis, dt)
    if param is None:
        return pl.DataFrame(), False
    timed = "t" in param.dims
    frame = param.frame.collect() if isinstance(param.frame, pl.LazyFrame) else param.frame
    frame = frame.with_columns(pl.col(c).cast(pl.Utf8) for c in param.dims)
    if timed:
        if not allow_time:
            names = sorted(frame.get_column(entity_axis).unique().to_list())
            raise FlexToolConfigError(
                f"{what}: a time series is not allowed here ({', '.join(names)}): the limit has one row per period. "
                "Give a constant, a period map or a ladder.")
        if "d" not in param.dims:
            frame = frame.join(steps, on="t", how="inner")
        timed = sorted(frame.get_column(entity_axis).unique().to_list())
        need = pl.DataFrame({entity_axis: timed}).join(steps, how="cross")
        missing = need.join(frame, on=[entity_axis, "d", "t"], how="anti")
        if missing.height > 0:
            first = missing.group_by(entity_axis, maintain_order=True).agg(pl.col("t").first(), pl.len())
            listed = "; ".join(f"{k}: {n} step(s), e.g. {t}" for k, t, n in first.iter_rows())
            raise FlexToolConfigError(
                f"{what}: the time series leaves out time steps of the solve ({listed}). Give a fee for every time "
                "step (a period map or a constant applies to every step).")
    elif "d" not in param.dims:
        frame = frame.join(periods, how="cross")
    step = pl.col("t") if timed else pl.lit(None, dtype=pl.Utf8).alias("t")
    return frame.select(entity_axis, "d", step, pl.lit(ONE_TIER).alias(TIER),
                        pl.col("value").cast(pl.Float64).alias("fee"), pl.lit(math.inf).alias("quantity"),
                        pl.lit(0, dtype=pl.Int64).alias("rank")), timed


def _ladder_tiers(resolved, entity_axis: str, periods: pl.DataFrame, what: str) -> pl.DataFrame:
    """``[key, d, tier, fee, quantity, rank]`` of one facet group of ladders (tiers in their authored order): a
    ladder without a period applies in every period of the solve; one with periods gives each period its own, a
    stochastic branch period taking its anchor's."""
    from flextool.engine.preprocess.params._branch import inherit_active_branch_periods

    long = facet_long_frame(resolved, None)
    ent = resolved.entity_dim_columns[0]
    long = (long.rename({ent: entity_axis} if ent != entity_axis else {})
                .with_columns(pl.col(entity_axis).cast(pl.Utf8), pl.col("i").cast(pl.Utf8).alias(TIER),
                              pl.col("facet").cast(pl.Utf8))
                .drop("i"))
    off_depth = long.filter(pl.col("facet").is_null() | ~pl.col("facet").is_in(["price", "quantity"]))
    if off_depth.height > 0:
        names = sorted(off_depth.get_column(entity_axis).unique().to_list())
        raise FlexToolConfigError(
            f"{what} ({', '.join(names)}): a ladder gives each tier a 'price' and optionally a 'quantity'; the value "
            "has other keys or keys at different depths. Use tier -> price / quantity, or period -> tier -> price / "
            "quantity.")
    # The ladder's own periods (a period + tier ladder) are its d column; a tier-only ladder has none.
    keys = [entity_axis] + (["d"] if resolved.shape is Shape.MAP_PERIOD_TIER_FACET else [])
    rank = (long.select(*keys, TIER).unique(maintain_order=True)
                .with_columns(pl.int_range(pl.len()).over(keys).cast(pl.Int64).alias("rank")))
    wide = (long.with_columns(pl.col("value").cast(pl.Float64))
                .pivot(on="facet", index=[*keys, TIER], values="value", aggregate_function="first"))
    if "price" not in wide.columns:
        wide = wide.with_columns(price=pl.lit(None, dtype=pl.Float64))
    if "quantity" not in wide.columns:
        wide = wide.with_columns(quantity=pl.lit(None, dtype=pl.Float64))
    no_price = wide.filter(pl.col("price").is_null())
    if no_price.height > 0:
        listed = ", ".join(f"tier '{r[TIER]}' of '{r[entity_axis]}'" for r in no_price.iter_rows(named=True))
        raise FlexToolConfigError(f"{what}: every tier needs a price ({listed}). Add the price, or remove the tier.")
    wide = (wide.join(rank, on=[*keys, TIER], how="left")
                .with_columns(pl.col("quantity").fill_null(math.inf))
                .rename({"price": "fee"}))
    if resolved.shape is Shape.MAP_TIER_FACET:
        wide = wide.join(periods, how="cross")
    else:
        wide = inherit_active_branch_periods(wide, group_keys=(entity_axis, TIER), period_col="d")
        wide = wide.join(periods, on="d", how="semi")
    return wide.select(entity_axis, "d", pl.lit(None, dtype=pl.Utf8).alias("t"), TIER, "fee", "quantity", "rank")


def _checked(long: pl.DataFrame, entity_axis: str, what: str) -> pl.DataFrame:
    """``long`` checked (module docstring) and cut at its first tier with fee ``inf`` (that tier and the ones after
    it removed); the ``rank`` column dropped."""
    bad_fee = long.filter(pl.col("fee").is_nan() | (pl.col("fee") < 0.0))
    if bad_fee.height > 0:
        names = sorted(bad_fee.get_column(entity_axis).unique().to_list())
        raise FlexToolConfigError(
            f"{what}: a fee must be 0 or more ({', '.join(names)}). A negative fee would pay for deviating from the "
            "limit.")
    bad_qty = long.filter(pl.col("quantity").is_nan() | (pl.col("quantity") <= 0.0))
    if bad_qty.height > 0:
        names = sorted(bad_qty.get_column(entity_axis).unique().to_list())
        raise FlexToolConfigError(
            f"{what}: a ladder tier's quantity must be above 0 ({', '.join(names)}); leave it out (or inf) for an "
            "unlimited tier.")
    tiers = (long.select(entity_axis, "d", TIER, "rank", "fee").group_by(entity_axis, "d", TIER, "rank")
                 .agg(pl.col("fee").max()).sort(entity_axis, "d", "rank"))
    tiers = tiers.with_columns(prev=pl.col("fee").shift(1).over(entity_axis, "d"))
    falling = tiers.filter(pl.col("prev").is_not_null() & (pl.col("fee") < pl.col("prev")))
    if falling.height > 0:
        cases = sorted({f"{k} (tier '{t}')" for k, t in falling.select(entity_axis, TIER).iter_rows()})
        raise FlexToolConfigError(
            f"{what}: a ladder's prices must not decrease from one tier to the next ({', '.join(cases)}). Order the "
            "tiers from the cheapest to the dearest.")
    timed_inf = long.filter(pl.col("t").is_not_null() & pl.col("fee").is_infinite())
    if timed_inf.height > 0:
        names = sorted(timed_inf.get_column(entity_axis).unique().to_list())
        raise FlexToolConfigError(
            f"{what}: a time series of fees has inf in some time steps ({', '.join(names)}). Give a fee for "
            "every time step, or leave the fee out (a constant or period inf: no fee).")
    ended = (long.filter(pl.col("fee").is_infinite()).group_by(entity_axis, "d")
                 .agg(pl.col("rank").min().alias("__end")))
    if ended.height > 0:
        long = (long.join(ended, on=[entity_axis, "d"], how="left")
                    .filter(pl.col("__end").is_null() | (pl.col("rank") < pl.col("__end")))
                    .drop("__end"))
    return long.drop("rank")
