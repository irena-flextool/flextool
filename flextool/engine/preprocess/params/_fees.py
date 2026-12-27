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
leaves out a time step of the solve or has ``inf`` in one (in every solve and roll the same: ``inf`` in all of its steps is
refused too).  A tier with fee ``inf`` ends the ladder: deviation beyond the earlier tiers is not allowed (an ``inf``
constant or period value: no tier at all, no fee there).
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


def fee_from_source(source: "InputSource", entity_class: str, parameter_name: str,
                    entity_axis: "str | dict[str, str]", dt: "pl.DataFrame | None", *, allow_time: bool = True
                    ) -> "tuple[Param, Param] | None":
    """``(fee, quantity)`` of ``entity_class.parameter_name`` over the periods (and time steps) of ``dt`` (module
    docstring); None when no entity gives a fee.  ``entity_axis`` names the entity column (e.g. ``cn``), or, for a
    class of several dimensions, maps each dimension to its column (e.g. ``{"unit": "p", "node": "n", "profile":
    "f"}``: the Params' leading dims, in that order); ``allow_time`` False refuses a time series (a family whose
    rows are per period)."""
    if dt is None or dt.height == 0:
        return None
    what = f"{entity_class}.{parameter_name}"
    keys = [entity_axis] if isinstance(entity_axis, str) else list(entity_axis.values())
    numbers, ladders = resolve_ladder_param(source, entity_class, parameter_name, period_filter=dt)
    periods = dt.select(pl.col("d").cast(pl.Utf8)).unique(maintain_order=True)
    steps = dt.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)).unique(maintain_order=True)
    parts: list[pl.DataFrame] = []
    timed = False
    if numbers is not None and numbers.frame is not None and numbers.frame.height > 0:
        frame, timed = _number_tiers(numbers, entity_axis, keys, dt, periods, steps, what, allow_time)
        parts.append(frame)
    for resolved in ladders:
        parts.append(_ladder_tiers(resolved, entity_axis, keys, periods, what))
    parts = [p for p in parts if p.height > 0]
    if not parts:
        return None
    # Every part has the columns [*keys, d, t, tier, fee, quantity, rank]; t is null but in a time series.
    long = pl.concat(parts, how="vertical_relaxed")
    long = _checked(long, keys, what)
    if long.height == 0:
        return None
    timed = timed and long.get_column("t").is_not_null().any()
    if timed:
        untimed = long.filter(pl.col("t").is_null()).drop("t").join(steps, on="d", how="inner")
        long = pl.concat([long.filter(pl.col("t").is_not_null()), untimed.select(long.columns)])
        fee_dims = (*keys, "d", "t", TIER)
    else:
        long = long.drop("t")
        fee_dims = (*keys, "d", TIER)
    fee = long.select(*fee_dims, pl.col("fee").alias("value")).sort(list(fee_dims))
    quantity = (long.select(*keys, "d", TIER, pl.col("quantity").alias("value"))
                .unique(subset=[*keys, "d", TIER], keep="first", maintain_order=True)
                .sort([*keys, "d", TIER]))
    return Param(fee_dims, fee), Param((*keys, "d", TIER), quantity)


def free_tier_keys(fee: "tuple[Param, Param]", keys: "list[str] | tuple[str, ...]") -> pl.DataFrame:
    """The distinct ``keys`` (Utf8) whose fee (:func:`fee_from_source` ``(fee, quantity)``) is 0 on an unlimited tier
    in some period: the side is free there (a hard side no longer limits anything; the fee-0 warnings)."""
    price, cap = (p.frame for p in fee)
    on = [*keys, "d", TIER]
    zero = (price.filter(pl.col("value") == 0.0).select(on).unique()
            .join(cap.filter(pl.col("value").is_infinite()).select(on), on=on, how="semi"))
    return zero.select(pl.col(k).cast(pl.Utf8) for k in keys).unique().sort(list(keys))


def _name(row: tuple) -> str:
    """An entity for a message: its name, or ``(a, b, c)`` for a class of several dimensions."""
    return str(row[0]) if len(row) == 1 else f"({', '.join(str(v) for v in row)})"


def _names(frame: pl.DataFrame, keys: list[str]) -> list[str]:
    """The distinct entities of ``frame`` (:func:`_name` of their ``keys``), sorted, for a message."""
    return sorted({_name(row) for row in frame.select(keys).unique().iter_rows()})


def _axis_names(resolved, entity_axis: "str | dict[str, str]") -> dict[str, str]:
    """``{entity column of the resolved frame: its column here}`` (:func:`fee_from_source`, ``entity_axis``)."""
    columns = resolved.entity_dim_columns
    return {columns[0]: entity_axis} if isinstance(entity_axis, str) else {c: entity_axis.get(c, c) for c in columns}


def _number_tiers(resolved, entity_axis: "str | dict[str, str]", keys: list[str], dt: pl.DataFrame,
                  periods: pl.DataFrame, steps: pl.DataFrame, what: str, allow_time: bool
                  ) -> "tuple[pl.DataFrame, bool]":
    """``([*keys, d, t, tier, fee, quantity, rank], timed)`` of the entities whose fee is a constant or a period /
    time map: one tier, unlimited, over the periods of ``dt`` (a time map: its steps, every step of the solve
    required; ``t`` null without one).  ``timed``: the resolved shape has a time level (the Param's dims)."""
    param = broadcast_to_period_time(resolved, entity_axis, dt)
    if param is None:
        return pl.DataFrame(), False
    timed = "t" in param.dims
    frame = param.frame
    frame = frame.with_columns(pl.col(c).cast(pl.Utf8) for c in param.dims)
    if timed:
        if not allow_time:
            names = _names(frame, keys)
            raise FlexToolConfigError(
                f"{what}: a time series is not allowed here ({', '.join(names)}): the limit has one row per period. "
                "Give a constant, a period map or a ladder.")
        if "d" not in param.dims:
            frame = frame.join(steps, on="t", how="inner")
        need = frame.select(keys).unique().join(steps, how="cross")
        missing = need.join(frame, on=[*keys, "d", "t"], how="anti")
        if missing.height > 0:
            from flextool.engine.preprocess._step_relations import in_solve_order
            first = (in_solve_order(missing, dt, by=tuple(keys), step="t")
                     .group_by(keys, maintain_order=True).agg(pl.col("t").first(), pl.len())
                     .with_columns(pl.concat_str([pl.col(k) for k in keys], separator=", ").alias("__name")))
            listed = "; ".join(f"{k}: {n} step(s), e.g. {t}"
                               for k, t, n in first.select("__name", "t", "len").iter_rows())
            raise FlexToolConfigError(
                f"{what}: the time series leaves out time steps of the solve ({listed}). Give a fee for every time "
                "step (a period map or a constant applies to every step).")
        # Next to a time series a constant or period value of another entity stands on every step too: inf there is no fee
        # (_checked).  Only the entities that give a series must not have it.
        given = resolved.frame.filter(pl.col(resolved.time_index_column).is_not_null())
        series = given.select(pl.col(c).cast(pl.Utf8).alias(k) for c, k in _axis_names(resolved, entity_axis).items()).unique()
        endless = frame.filter(pl.col("value") == math.inf).join(series, on=keys, how="semi")
        if endless.height > 0:
            raise FlexToolConfigError(
                f"{what}: a time series of fees must not contain inf ({', '.join(_names(endless, keys))}). Give a fee for "
                "every time step. No fee: leave it out, or give inf as a constant or for a period.")
    elif "d" not in param.dims:
        frame = frame.join(periods, how="cross")
    step = pl.col("t") if timed else pl.lit(None, dtype=pl.Utf8).alias("t")
    return frame.select(*keys, "d", step, pl.lit(ONE_TIER).alias(TIER),
                        pl.col("value").cast(pl.Float64).alias("fee"), pl.lit(math.inf).alias("quantity"),
                        pl.lit(0, dtype=pl.Int64).alias("rank"), pl.lit(False).alias("__ladder")), timed


def _ladder_tiers(resolved, entity_axis: "str | dict[str, str]", keys: list[str], periods: pl.DataFrame,
                  what: str) -> pl.DataFrame:
    """``[*keys, d, tier, fee, quantity, rank]`` of one facet group of ladders (tiers in their authored order): a
    ladder without a period applies in every period of the solve; one with periods gives each period its own, a
    stochastic branch period taking its anchor's."""
    from flextool.engine.preprocess.params._branch import inherit_active_branch_periods

    long = facet_long_frame(resolved, None)
    long = (long.rename({c: k for c, k in _axis_names(resolved, entity_axis).items() if c != k})
                .with_columns(*(pl.col(k).cast(pl.Utf8) for k in keys), pl.col("i").cast(pl.Utf8).alias(TIER),
                              pl.col("facet").cast(pl.Utf8))
                .drop("i"))
    off_depth = long.filter(pl.col("facet").is_null() | ~pl.col("facet").is_in(["price", "quantity"]))
    if off_depth.height > 0:
        names = _names(off_depth, keys)
        raise FlexToolConfigError(
            f"{what} ({', '.join(names)}): a ladder gives each tier a 'price' and optionally a 'quantity'; the value "
            "has other keys or keys at different depths. Use tier -> price / quantity, or period -> tier -> price / "
            "quantity.")
    # The ladder's own periods (a period + tier ladder) are its d column; a tier-only ladder has none.
    group = keys + (["d"] if resolved.shape is Shape.MAP_PERIOD_TIER_FACET else [])
    rank = (long.select(*group, TIER).unique(maintain_order=True)
                .with_columns(pl.int_range(pl.len()).over(group).cast(pl.Int64).alias("rank")))
    wide = (long.with_columns(pl.col("value").cast(pl.Float64))
                .pivot(on="facet", index=[*group, TIER], values="value", aggregate_function="first"))
    if "price" not in wide.columns:
        wide = wide.with_columns(price=pl.lit(None, dtype=pl.Float64))
    if "quantity" not in wide.columns:
        wide = wide.with_columns(quantity=pl.lit(None, dtype=pl.Float64))
    no_price = wide.filter(pl.col("price").is_null())
    if no_price.height > 0:
        listed = ", ".join(f"tier '{r[TIER]}' of '{_name(tuple(r[k] for k in keys))}'"
                           for r in no_price.iter_rows(named=True))
        raise FlexToolConfigError(f"{what}: every tier needs a price ({listed}). Add the price, or remove the tier.")
    wide = (wide.join(rank, on=[*group, TIER], how="left")
                .with_columns(pl.col("quantity").fill_null(math.inf))
                .rename({"price": "fee"}))
    if resolved.shape is Shape.MAP_TIER_FACET:
        wide = wide.join(periods, how="cross")
    else:
        wide = inherit_active_branch_periods(wide, group_keys=(*keys, TIER), period_col="d")
        wide = wide.join(periods, on="d", how="semi")
    return wide.select(*keys, "d", pl.lit(None, dtype=pl.Utf8).alias("t"), TIER, "fee", "quantity", "rank",
                       pl.lit(True).alias("__ladder"))


def _checked(long: pl.DataFrame, keys: list[str], what: str) -> pl.DataFrame:
    """``long`` checked (module docstring) and cut at its first tier with fee ``inf`` (that tier and the ones after
    it removed; a ladder whose first tier has fee inf keeps one tier of quantity 0); the ``rank`` column dropped."""
    bad_fee = long.filter(pl.col("fee").is_nan() | (pl.col("fee") < 0.0))
    if bad_fee.height > 0:
        names = _names(bad_fee, keys)
        raise FlexToolConfigError(
            f"{what}: a fee must be 0 or more ({', '.join(names)}). A negative fee would pay for deviating from the "
            "limit.")
    bad_qty = long.filter(pl.col("quantity").is_nan() | (pl.col("quantity") <= 0.0))
    if bad_qty.height > 0:
        names = _names(bad_qty, keys)
        raise FlexToolConfigError(
            f"{what}: a ladder tier's quantity must be above 0 ({', '.join(names)}); leave it out (or inf) for an "
            "unlimited tier.")
    tiers = (long.select(*keys, "d", TIER, "rank", "fee").group_by(*keys, "d", TIER, "rank")
                 .agg(pl.col("fee").max()).sort(*keys, "d", "rank"))
    tiers = tiers.with_columns(prev=pl.col("fee").shift(1).over(*keys, "d"))
    falling = tiers.filter(pl.col("prev").is_not_null() & (pl.col("fee") < pl.col("prev")))
    if falling.height > 0:
        cases = sorted({f"{_name(row[:-1])} (tier '{row[-1]}')" for row in falling.select(*keys, TIER).iter_rows()})
        raise FlexToolConfigError(
            f"{what}: a ladder's prices must not decrease from one tier to the next ({', '.join(cases)}). Order the "
            "tiers from the cheapest to the dearest.")
    ended = (long.filter(pl.col("fee").is_infinite()).group_by(*keys, "d")
                 .agg(pl.col("rank").min().alias("__end")))
    if ended.height > 0:
        # A ladder whose first tier has fee inf allows no deviation at all: one tier of quantity 0 (on a side the
        # sense leaves free this makes it hard, as any finite ladder bounds it).  A constant or period inf has no
        # tier: no fee.
        closed = (long.filter(pl.col("__ladder") & (pl.col("rank") == 0) & pl.col("fee").is_infinite())
                      .with_columns(fee=pl.lit(0.0), quantity=pl.lit(0.0)))
        long = (long.join(ended, on=[*keys, "d"], how="left")
                    .filter(pl.col("__end").is_null() | (pl.col("rank") < pl.col("__end")))
                    .drop("__end"))
        long = pl.concat([long, closed.select(long.columns)])
    return long.drop("rank", "__ladder")
