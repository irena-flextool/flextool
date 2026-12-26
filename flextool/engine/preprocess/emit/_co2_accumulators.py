"""The CO2 a solve realized: its part of the run's realized CO2 total (``solve._realized_timeline``).

For each realized ``(d, t)`` (``flex_data.realized_dispatch``): the draw from the CO2 commodity nodes weighted by
``co2_content`` (:func:`~flextool.engine.preprocess.emit._commodity_node_draw.commodity_node_draw`: flow × slope on eff
arcs, min-load section fuel, start-up draws, minus the flow delivered to the node).  No further unit conversion:
``co2_content`` is already CO2 tons per MWh (``docs/reference/commodities.md``), the same measure core/'s
``co2_max_annual`` / ``co2_max_cumulative`` / ``co2_price_eff`` rows use directly — an extra ``/1000`` here
would silently undercount the carried realized total a thousandfold against what the LP itself counts.
Attribute to groups via ``group_node``.  The run's realized timeline adds the solves' parts up; a later solve
reads the total realized before it under ``K.HANDOFF_CUMULATIVE_CO2``.
"""
from __future__ import annotations

from pathlib import Path
import polars as pl

from flextool.engine.input._axis_enums import (
    alias_to_axis,
    join_aligned,
    lit_axis,
    rename_to_axis,
    schema_dtype,
)
from flextool.engine.preprocess.emit._commodity_node_draw import (
    commodity_node_draw,
    param_frame as _param_frame,
    set_frame as _set_frame,
)

# ---------------------------------------------------------------------------
# Structural inputs not yet on FlexData (read once per call).
# ---------------------------------------------------------------------------


def _read_co2_capped_groups(
    work_folder: Path,
    *, provider: "object | None" = None,
) -> set[str]:
    """Active CO2-*capped* groups (``co2_max_annual`` or ``co2_max_cumulative``, #38, Q22) from
    ``input/group__co2_method.csv``.

    Both caps' carried-budget RHS (``_co2_annual_cap_with_carry``, ``co2_cumulative_limits`` in
    ``model/core/``) need this roll's realized tonnes, so the gate is the union of
    ``_leaf_sets._CO2_MAX_ANNUAL_METHOD`` and ``_leaf_sets._CO2_MAX_CUMULATIVE_METHOD`` — every method that
    carries an actual cap (plain ``price`` excluded: pricing alone has no RHS to carry).  Originally gated on
    ``_CO2_MAX_CUMULATIVE_METHOD`` alone, which silently dropped every group with only the annual cap
    (``co2_method="annual"``): the realized carrier came back empty for them every roll, so ``co2_max_annual``'s cap re-granted its own fraction-scaled allocation
    with nothing subtracted (#38 regression caught by
    ``test_co2_max_annual_rolling.py::test_rolling_without_lookahead_equals_single_solve``).

    Provider-only — returns an empty set if
    the Provider doesn't carry the frame.  Cascade callers always
    populate the Provider with the SpineDBBackend spec output.
    """
    if provider is None or not provider.has("input/group__co2_method"):
        return set()
    df = provider.get("input/group__co2_method")
    if df.height == 0 or {"group", "co2_method"} - set(df.columns):
        return set()
    from flextool.engine.preprocess.emit._leaf_sets import (
        _CO2_MAX_ANNUAL_METHOD,
        _CO2_MAX_CUMULATIVE_METHOD,
    )
    capped_methods = _CO2_MAX_ANNUAL_METHOD | _CO2_MAX_CUMULATIVE_METHOD
    return set(
        df.filter(pl.col("co2_method").is_in(list(capped_methods)))
        ["group"].cast(pl.Utf8).to_list()
    )


def _read_commodity_node_co2(
    work_folder: Path,
    *, provider: "object | None" = None,
) -> pl.DataFrame:
    """``(c, n)`` pairs from ``solve_data/commodity_node_co2.csv`` (Provider-only)."""
    if provider is None or not provider.has("solve_data/commodity_node_co2"):
        return pl.DataFrame(schema={
            "c": schema_dtype(None, "c"),
            "n": schema_dtype(None, "n"),
        })
    df = provider.get("solve_data/commodity_node_co2")
    if df.height == 0:
        return pl.DataFrame(schema={
            "c": schema_dtype(None, "c"),
            "n": schema_dtype(None, "n"),
        })
    return (df.pipe(rename_to_axis, {"commodity": "c", "node": "n"})
            .select("c", "n").unique())


# ---------------------------------------------------------------------------
# Compute.
# ---------------------------------------------------------------------------


def rounding_of(sol, gross: "float | pl.Expr") -> "float | pl.Expr":
    """The tonnes by which a row of a CO2 cap in the solve *sol* can end above its right side and still be kept, for
    *gross* tonnes in it: emissions and removal added up.

    A solver takes a row as kept when it is broken by no more than its feasibility tolerance (HiGHS: 1e-7 unless the user
    sets it; ``NoiseFloors.tolerance``) in the problem it solves.  That is not in tonnes: FlexTool scales the rows and the
    columns, HiGHS too, so that a coefficient and a flow are of size one there.  In tonnes it is the tolerance times what
    one such flow emits in one step.  The gross tonnes add up all those flows, so tolerance · gross is not less; the net
    tonnes would not do, since emissions and removal can cancel out.  Seen: at most 2.5e-9 of the gross tonnes, in systems
    of 1 MW to 600 GW, with and without crossover.

    It cannot hide a real debt: at the tolerance of HiGHS it is 1 kg of 10 000 t burned or removed, in a small system as in
    a large one."""
    from polar_high.autoscale._precedence import HIGHS_DEFAULT_FEASIBILITY_TOLERANCE

    floors = getattr(sol, "flextool_noise_floors", None)
    return (floors.tolerance if floors is not None else HIGHS_DEFAULT_FEASIBILITY_TOLERANCE) * gross


def co2_realized_increment(flex_data, sol, *, work_folder: Path,
                           provider: "object | None" = None) -> "pl.DataFrame | None":
    """The CO2 the solve realized: the first frame of :func:`co2_realized`."""
    return co2_realized(flex_data, sol, work_folder=work_folder, provider=provider)[0]


def co2_realized(flex_data, sol, *, work_folder: Path, provider: "object | None" = None
                 ) -> "tuple[pl.DataFrame | None, pl.DataFrame | None]":
    """``(the CO2 the solve realized, its rounding)``, each ``[group, period, value, represented]`` per CO2-capped group and
    period: the solve's part of the run's realized totals ``co2`` and ``co2_rounding`` (``solve._realized_timeline``); None
    without a capped group or a realized tonne.  The rounding is what the solver's tolerance leaves open in the tonnes
    (:func:`rounding_of`); it adds up over the solves, as each can end that much above what the one before it left.

    ``value`` is the physical tonnes (co2_max_annual's carry, divided by the period share there).  ``represented``
    is the same tonnes in co2_max_cumulative's units: each realized step's tonnes × ``years_represented[d] /
    period_share[d]`` of THIS (realizing) solve, the weight co2_max_cumulative's LHS gives the step's emissions.  It is
    computed here because a period finished by an earlier solve of a chain need not be in a later solve's
    ``p_period_share``, and a chained solve can dispatch a period at a different share.  A realized period that THIS
    solve has no ``p_period_share`` row for gets a null, which co2_max_cumulative refuses (``co2_cumulative_limits``).
    ``p_years_represented_d`` absent means 1 year per period (its loader's default).

    ``realized_dispatch`` (below) holds no cell of a stochastic fan: the period label (the original period name) has
    no dispatch and the forecast branches are never realized, so a fan's tonnes come only from the realization
    solve's own extraction (#59).  A split realization roll's label dispatches its jump under its own name: those
    realized cells are in ``realized_dispatch`` and their tonnes are counted here.
    """
    co2_groups = _read_co2_capped_groups(work_folder, provider=provider)
    if not co2_groups:
        return None, None
    cn_co2 = _read_commodity_node_co2(work_folder, provider=provider)
    if cn_co2.height == 0:
        return None, None
    realized = _set_frame(getattr(flex_data, "realized_dispatch", None), "period", "step")
    if realized.height == 0:
        return None, None
    realized_dt = (realized
        .select(alias_to_axis("period", "d"), alias_to_axis("step", "t"))
        .unique())
    contrib = _contributions(flex_data, sol, co2_groups, cn_co2, realized_dt)
    if contrib.height == 0:
        return None, None

    def per_period(tonnes: pl.Expr) -> pl.DataFrame:
        attributed = contrib.group_by(["g", "period"]).agg(tonnes.sum().alias("value")).pipe(rename_to_axis, {"g": "group"})
        return with_represented(attributed, flex_data).sort(["group", "period"])

    return per_period(pl.col("contribution")), per_period(rounding_of(sol, pl.col("contribution").abs()))


def _empty_contributions() -> pl.DataFrame:
    """The empty ``[g, period, t, contribution]`` frame of :func:`co2_contributions`."""
    return pl.DataFrame(schema={"g": schema_dtype(None, "g"), "period": schema_dtype(None, "d"),
                                "t": schema_dtype(None, "t"), "contribution": pl.Float64})


def co2_contributions(flex_data, sol, *, work_folder: Path, provider: "object | None" = None,
                      dt: "pl.DataFrame | None" = None) -> pl.DataFrame:
    """``[g, period, t, contribution]``: the CO2 tonnes (net of removal) of each solved step of the CO2-capped
    groups, unaggregated and attributed to groups, measured as :func:`co2_realized_increment` measures the
    realized carry (flow, section fuel, start-ups, removal; ``timestep_weight`` applied).  ``dt`` (``[d, t]``)
    restricts the steps; None takes every step of the solve.  Empty when nothing is capped or emitted."""
    co2_groups = _read_co2_capped_groups(work_folder, provider=provider)
    if not co2_groups:
        return _empty_contributions()
    cn_co2 = _read_commodity_node_co2(work_folder, provider=provider)
    if cn_co2.height == 0:
        return _empty_contributions()
    return _contributions(flex_data, sol, co2_groups, cn_co2, dt)


def _contributions(flex_data, sol, co2_groups: set, cn_co2: pl.DataFrame,
                   dt: "pl.DataFrame | None") -> pl.DataFrame:
    """The body of :func:`co2_contributions` (groups and CO2 nodes read); empty frame when nothing is emitted."""
    co2_content = _param_frame(
        getattr(flex_data, "p_co2_content", None), "c",
    ).select("c", pl.col("value").alias("content"))
    gn_full = _set_frame(
        getattr(flex_data, "group_node", None), "g", "n",
    )
    gn = (gn_full.filter(pl.col("g").is_in(list(co2_groups)))
          if {"g", "n"}.issubset(gn_full.columns) and gn_full.height > 0
          else pl.DataFrame(schema={
              "g": schema_dtype(None, "g"),
              "n": schema_dtype(None, "n"),
          }))
    contrib = commodity_node_draw(flex_data, sol, cn_co2, co2_content, dt,
                                  measure="co2_realized_increment").drop("c")
    if contrib.height == 0:
        return _empty_contributions()

    # Attribute to groups.
    if gn.height > 0:
        return (join_aligned(contrib, gn, left_on="attr_node", right_on="n")
                .select("g", "period", "t", "contribution"))
    # No group_node mapping → fan out to every active group.
    return pl.concat(
        [contrib.with_columns(g=lit_axis(g, "g")) for g in sorted(co2_groups)],
        how="vertical",
    ).select("g", "period", "t", "contribution")


def with_represented(realized: pl.DataFrame, flex_data, value: str = "value") -> pl.DataFrame:
    """``realized`` ``[…, period, <value>]`` plus ``represented`` = value · years_represented[d] / period_share[d] of
    the extracting solve (null where the solve has no period_share row for d): the amount in the units of the limits
    over the whole run (``co2_max_cumulative``, the cumulative flow-group limits, the cumulative price ladder)."""
    share = _param_frame(getattr(flex_data, "p_period_share", None), "d").select(
        pl.col("d").cast(pl.Utf8).alias("_pk"), pl.col("value").cast(pl.Float64).alias("share"))
    years_p = getattr(flex_data, "p_years_represented_d", None)
    out = (realized.with_columns(_pk=pl.col("period").cast(pl.Utf8))
           .join(share.unique("_pk"), on="_pk", how="left"))
    if years_p is None:
        out = out.with_columns(years=pl.lit(1.0))
    else:
        years = years_p.frame.select(pl.col("d").cast(pl.Utf8).alias("_pk"),
                                     pl.col("value").cast(pl.Float64).alias("years"))
        out = out.join(years.unique("_pk"), on="_pk", how="left")
    return out.with_columns(
        represented=pl.col(value) * pl.col("years") / pl.col("share"),
    ).select(*realized.columns, "represented")


__all__ = [
    "co2_contributions",
    "co2_realized",
    "co2_realized_increment",
    "rounding_of",
    "with_represented",
]
