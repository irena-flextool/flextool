"""Commodity and CO2 readers: CO2 content, unit size, price and price ladders of a commodity, and the CO2 price
and cap of a group (:func:`require_co2_cap_values`).

Part of :mod:`flextool.engine.preprocess.params._direct` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._param_shapes import (
    Shape,
    broadcast_to_period_time,
    facet_long_frame,
    resolve_facet_groups,
    resolve_param_shape,
)
from flextool.engine.input._limit_coverage import PeriodNeed, require_period_coverage
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.emit._leaf_sets import _CO2_MAX_PERIOD_METHOD
from flextool.engine.preprocess.params._direct._common import _gate_needed, _names_with_method, _entity_scalar_explicit

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# §5.2.1 — object-class scalars (Direct, scalar default → broadcast)


def p_co2_content_from_source(source: "InputSource") -> Param | None:
    """``commodity.co2_content`` → ``Param(("c",), [c, value])``.

    Default ``None`` (§5.2.1) — None-skip per §4.5.  Helpers that
    depend on ``p_co2_content`` filter to entities with explicit values.
    """
    df = source.parameter("commodity", "co2_content")
    if df.height == 0:
        return None
    return Param(("c",),
                 df.lazy().rename({"name": "c"}).select("c", "value"))


# §5.19 — commodity scalars
def p_commodity_unitsize_from_source(source: "InputSource") -> Param | None:
    """``commodity.unitsize`` → ``Param(("c",), [c, value])``.

    Default 1.0 (schema).  Used by the commodity-price-ladder feature
    only.  CSV path emits explicit rows only — mirror that via
    ``parameter_explicit``.
    """
    return _entity_scalar_explicit(source, "commodity", "unitsize", "c")


# ---------------------------------------------------------------------------
# §1.4 — CO2: group price + period cap

def p_co2_price_from_source(source: "InputSource",
                             period_filter: pl.DataFrame | None = None,
                             ) -> Param | None:
    """``group.co2_price`` → ``Param(("g", "d", "t"))``.

    Δ.17c — uses :func:`._param_shapes.resolve_param_shape` to discover
    the actual shape from the DB and validate against the per-parameter
    allow-list (scalar / 1d_map[period] / 1d_map[time] /
    2d_map[period,time]).  CSV path slices ``pdtGroup.csv``
    (param='co2_price').  None default on the schema — explicit rows
    only.
    """
    resolved = resolve_param_shape(
        source, "group", "co2_price", period_filter=period_filter)
    return broadcast_to_period_time(resolved, "g", period_filter)


def p_co2_max_period_from_source(source: "InputSource",
                                  period_filter: pl.DataFrame | None = None,
                                  *,
                                  need_periods: "PeriodNeed | None" = None,
                                  ) -> Param | None:
    """``group.co2_max_period`` → ``Param(("g", "d"))``.

    Δ.17c — uses :func:`._param_shapes.resolve_param_shape`.  Allowed
    shapes: scalar / 1d_map[period].  CSV path keys this off
    ``inp/pd_group.csv`` slice.

    Gate-coupled note: at the consumer site this Param is only emitted
    into the LP when the (g, c, n) join with ``commodity_node_co2`` ×
    ``group__node`` is non-empty (see ``_load_co2_cap``).  We return the
    Param unconditionally — the consumer decides whether to wire it.

    A group whose ``co2_method`` caps the emissions per period must give
    ``co2_max_period`` (:func:`require_co2_cap_values`), and its period map
    must cover ``need_periods`` (the solve's periods;
    :func:`require_period_coverage`): either gap would otherwise be a cap of 0.
    """
    require_co2_cap_values(source, "co2_max_period", _CO2_MAX_PERIOD_METHOD)
    resolved = resolve_param_shape(
        source, "group", "co2_max_period", period_filter=period_filter)
    active = (_names_with_method(source, "group", "co2_method", _CO2_MAX_PERIOD_METHOD)
              if _gate_needed(need_periods, resolved) else None)
    return require_period_coverage(
        resolved, "g", period_filter, entity_class="group", parameter_name="co2_max_period",
        need_periods=need_periods, active=active, limit_side="upper")


def require_co2_cap_values(source: "InputSource", parameter_name: str, methods: "frozenset[str]") -> None:
    """Raise :class:`FlexToolConfigError` naming every group whose ``co2_method`` is one of ``methods``
    but which gives no ``parameter_name`` (neither a constant nor a map).

    Without the check such a group gets a CO2 cap of 0 in every period (``co2_max_period``) or a
    developer error when no group gives a value at all.
    """
    gated = _names_with_method(source, "group", "co2_method", methods)
    if not gated:
        return
    try:
        df = source.parameter("group", parameter_name)
    except KeyError:
        df = None
    given: set[str] = set()
    if df is not None and df.height > 0 and "value" in df.columns:
        value = pl.col("value").cast(pl.Float64, strict=False)
        given = set(df.filter(value.is_not_null() & value.is_not_nan())
                      .get_column("name").cast(pl.Utf8).to_list())
    lacking = sorted(gated - given)
    if not lacking:
        return
    method = source.parameter("group", "co2_method")
    by_group = {str(n): str(v) for n, v in method.select(pl.col("name").cast(pl.Utf8),
                                                         pl.col("value").cast(pl.Utf8)).iter_rows()}
    raise FlexToolConfigError("; ".join(
        f"group '{g}', co2_method '{by_group.get(g, '')}' needs parameter '{parameter_name}' (no value is given)"
        for g in lacking) + ".")


def p_commodity_price_from_source(source: "InputSource",
                                   period_filter: pl.DataFrame | None = None,
                                   ) -> Param | None:
    """``commodity.price`` → ``Param(("c", "d", "t"))``.

    Uses :func:`._param_shapes.resolve_param_shape`: scalar / 1d_map[period] /
    1d_map[time] (no 2d_map), or a stochastic-time map, which takes the
    emit's fold from ``pdtCommodity`` (``_param_shapes.STOCHASTIC_TIME_PARAMS``).
    None default on the schema; explicit rows only.
    """
    resolved = resolve_param_shape(
        source, "commodity", "price", period_filter=period_filter)
    return broadcast_to_period_time(resolved, "c", period_filter)


# ---------------------------------------------------------------------------
# §1.19 — Commodity ladder split (price / quantity sub-frames).  Δ.17c-per-c25:
#
# Spine schema: ``commodity.price_ladder_annual`` is EITHER a depth-2 Map
# ``(tier → {"price","quantity"} → f64)`` -- the same ladder in every model
# period -- OR a depth-3 Map ``(period → tier → {"price","quantity"} → f64)``.
# ``commodity.price_ladder_cumulative`` is depth-2 only, period-agnostic.
# Column-name detection (the pre-c25 code) misread a depth-2 ladder (no
# ``period`` column at all) and any ``x``-labelled ladder (no ``tier`` column
# either -- the reader names the tier level ``x``/``x_2`` too when its own
# ``index_name`` is unset) as unreadable, and a MIX of depths on different
# commodities as positionally scrambled (the reader discovers index columns
# from the single deepest row and places every other row's values there by
# position).  :func:`._param_shapes.resolve_facet_groups` reads each entity's
# raw label PATH (never its text) and groups by depth instead, so every depth
# is read on its own, depth-pure view.  We split the resulting long frame into
# two Params keyed ``(c, i, d)`` (annual) / ``(c, i)`` (cumulative) with
# ``value`` being the price (resp. quantity) only.

def _check_ladder_tiers_have_prices(parameter_name: str, long: pl.LazyFrame, dims: tuple[str, ...]) -> None:
    """Raise when a tier of a price ladder has no price (a tier without a quantity is unlimited, but every tier
    needs a price).  ``long`` is the ladder's long frame ``(c, i, [d], facet, value)``; a depth-2 annual
    ladder already carries the solve's periods in ``d``."""
    off_depth = long.filter(pl.col("facet").is_null()).select("c").unique().sort("c").collect()
    if off_depth.height > 0:
        names = ", ".join(f"'{c}'" for c in off_depth["c"].cast(pl.Utf8).to_list())
        raise FlexToolConfigError(
            f"commodity {names}, parameter '{parameter_name}': the value has keys at different index depths "
            "(some entries have fewer levels than the others), so they cannot be read as tiers. Use one form "
            "for the whole value: tier -> price / quantity, or period -> tier -> price / quantity.")
    missing = (long.group_by(*dims)
                   .agg(pl.col("facet").cast(pl.Utf8).eq("price").any().alias("has_price"),
                        pl.col("facet").cast(pl.Utf8).eq("quantity").any().alias("has_quantity"))
                   .filter(~pl.col("has_price"))
                   .sort(*dims)
                   .collect())
    if missing.height == 0:
        return
    lines = []
    for row in missing.iter_rows(named=True):
        where = f" (period {row['d']})" if "d" in row else ""
        what = "a quantity but no price" if row["has_quantity"] else "no price"
        lines.append(f"tier '{row['i']}' of commodity '{row['c']}'{where} has {what}")
    raise FlexToolConfigError(
        f"commodity.{parameter_name}: every tier needs a price ({'; '.join(lines)}). Add the price, or remove "
        "the tier.")


def _ladder_split(source: "InputSource", parameter_name: str,
                    *, period_filter: "pl.DataFrame | None") -> tuple[Param | None, Param | None]:
    """Return ``(price_param, quantity_param)`` from the named ladder parameter, read by shape at every
    depth it is authored.  ``period_filter`` is the active solve's ``dt`` for the annual ladder (a depth-2
    group is cross-joined with it -- ``._param_shapes.facet_long_frame``'s "same ladder in every period"
    rule) and ``None`` for the cumulative ladder (period-agnostic; a depth-2 group is never cross-joined).

    A depth-2 annual group with ``period_filter`` ``None`` or empty (no active solve periods) gives no
    rows for that group -- the same "nothing to broadcast over" outcome the pre-c25 seed gave in that
    edge case, kept rather than inventing period-less ladder rows.
    """
    groups = resolve_facet_groups(source, "commodity", parameter_name)
    if not groups:
        return None, None
    is_annual = parameter_name == "price_ladder_annual"
    frames: list[pl.DataFrame] = []
    for resolved in groups:
        if (is_annual and resolved.shape is Shape.MAP_TIER_FACET
                and (period_filter is None or period_filter.height == 0)):
            continue
        frames.append(facet_long_frame(resolved, period_filter))
    if not frames:
        return None, None
    long = pl.concat(frames, how="diagonal_relaxed")
    ent_col = groups[0].entity_dim_columns[0]
    base = (long.lazy()
              .rename({ent_col: "c"} if ent_col != "c" else {})
              .filter(pl.col("value").is_not_null())
              .with_columns(pl.col("i").cast(pl.Utf8)))
    out_dims = ("c", "i", "d") if "d" in long.columns else ("c", "i")
    price_lf = base.filter(pl.col("facet") == "price").select(*out_dims, "value")
    qty_lf   = base.filter(pl.col("facet") == "quantity").select(*out_dims, "value")
    price_df = price_lf.collect()
    qty_df = qty_lf.collect()
    _check_ladder_tiers_have_prices(parameter_name, base, out_dims)
    p_price = Param(out_dims, price_df) if price_df.height > 0 else None
    p_qty = Param(out_dims, qty_df) if qty_df.height > 0 else None
    return p_price, p_qty
