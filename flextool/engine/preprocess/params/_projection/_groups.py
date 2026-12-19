"""Group, constraint, reserve and investment sets: the CO2 period-cap groups, the constraint sense
partitions, the group slack sets (capacity margin, inertia, non-synchronous, membership), the reserve sets and
the investment-method filters of entities and groups.

Part of :mod:`flextool.engine.preprocess.params._projection` (see the package docstring).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import (
    alias_to_axis,
    cast_frame_axes,
    get_global_axis_enums,
    rename_to_axis,
)
from flextool.engine.preprocess._co2_methods import CO2_MAX_PERIOD_METHODS
from flextool.engine.preprocess._reserve_methods import RESERVE_METHODS_BY_PARTITION, RESERVE_NO_RESERVE
from flextool.engine.preprocess.params._projection._common import (
    _empty,
    _try_entities,
    _try_param,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# §1.4 — CO2 group set Projections
# ---------------------------------------------------------------------------

def group_co2_max_period(source: "InputSource") -> pl.DataFrame:
    """Groups whose ``co2_method`` caps the emissions per period (``period``, ``price_period``,
    ``period_total``, ``price_period_total``).

    The same set as the period-cap rows of the LP (the method-gated ``solve_data/group_co2_max_period``,
    ``emit/_leaf_sets.derive_group_co2``).  A group with ``co2_max_period`` but another method has no cap
    (an input warning); a capping method without the value is an input error
    (``params/_direct.require_co2_cap_values``).

    Schema: ``[g]``.
    """
    df = _try_param(source, "group", "co2_method")
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").cast(pl.Utf8).is_in(list(CO2_MAX_PERIOD_METHODS)))
              .select(alias_to_axis("name", "g"))
              .unique()
              .sort("g")
              .collect())


# ---------------------------------------------------------------------------
# §1.6 — Constraint sense partitions (cdt_eq / cdt_le / cdt_ge)
# ---------------------------------------------------------------------------

def cdt_filter(source: "InputSource", sense: str,
                dt: pl.DataFrame) -> pl.DataFrame | None:
    """Cross-product of constraints with the named ``sense`` and
    ``dt``.  Returns ``None`` when the partition is empty (so the caller
    can skip emitting the constraint group).

    Senses: ``equal`` / ``less_than`` / ``greater_than``.
    """
    s = _try_param(source, "constraint", "sense")
    if s is None or dt is None or dt.height == 0:
        return None
    rows = (s.lazy()
              .filter(pl.col("value") == sense)
              .select(alias_to_axis("name", "cn"))
              .collect())
    if rows.height == 0:
        return None
    # Defensive re-cast: ensure d/t are canonical Enum on the cross-join
    # output (rows carries Enum cn via alias_to_axis above).
    return (rows.lazy()
              .join(dt.lazy()
                       .with_columns(alias_to_axis(pl.col("d"), "d"),
                                     alias_to_axis(pl.col("t"), "t")),
                    how="cross")
              .sort("cn", "d", "t")
              .collect())


# ---------------------------------------------------------------------------
# §1.14 — Group-level slack Projections
# ---------------------------------------------------------------------------

def _group_yes(source: "InputSource", parameter_name: str) -> pl.DataFrame:
    """Distinct groups where the boolean param is ``yes``.  Schema: ``[g]``."""
    df = _try_param(source, "group", parameter_name)
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == "yes")
              .select(alias_to_axis("name", "g"))
              .unique()
              .sort("g")
              .collect())


def _group_param_equals(
    source: "InputSource", parameter_name: str, match: str
) -> pl.DataFrame:
    """Distinct groups where ``parameter_name`` equals ``match``.  Schema: ``[g]``."""
    df = _try_param(source, "group", parameter_name)
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == match)
              .select(alias_to_axis("name", "g"))
              .unique()
              .sort("g")
              .collect())


def groupCapacityMargin(source: "InputSource") -> pl.DataFrame:
    """Groups with a capacity margin: ``capacity_margin_method`` absolute or relative_of_peak_demand.  Schema: ``[g]``."""
    df = _try_param(source, "group", "capacity_margin_method")
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(["absolute", "relative_of_peak_demand"]))
              .select(alias_to_axis("name", "g"))
              .unique()
              .sort("g")
              .collect())


def groupCapacityMarginAbsolute(source: "InputSource") -> pl.DataFrame:
    """Groups whose margin is ``capacity_margin_absolute`` MW (``capacity_margin_method = absolute``).  Schema: ``[g]``."""
    return _group_param_equals(source, "capacity_margin_method", "absolute")


def groupCapacityMarginRelative(source: "InputSource") -> pl.DataFrame:
    """Groups whose margin is ``capacity_margin_relative`` times their peak demand (``capacity_margin_method =
    relative_of_peak_demand``).  Schema: ``[g]``."""
    return _group_param_equals(source, "capacity_margin_method", "relative_of_peak_demand")


def groupInertia(source: "InputSource") -> pl.DataFrame:
    return _group_yes(source, "has_inertia")


def groupNonSync(source: "InputSource") -> pl.DataFrame:
    return _group_yes(source, "has_non_synchronous")


def groupStochastic(source: "InputSource") -> pl.DataFrame:
    return _group_yes(source, "include_stochastics")


def group_node(source: "InputSource") -> pl.DataFrame:
    """Membership ``group__node``.  Schema: ``[g, n]``."""
    return _group_node_class(source, "group__node")


def group_follow_node(source: "InputSource") -> pl.DataFrame:
    """A built-in storage's state node in the groups of its node (the storage view's ``group__follow_node``), read
    only by the structural group roles (``flex_data.structural_group_node``).  Schema: ``[g, n]``."""
    return _group_node_class(source, "group__follow_node")


def _group_node_class(source: "InputSource", cls: str) -> pl.DataFrame:
    df = _try_entities(source, cls)
    if df is None:
        return _empty({"g": pl.Utf8, "n": pl.Utf8})
    return (df.lazy()
              .pipe(rename_to_axis, {"group": "g", "node": "n"})
              .select("g", "n")
              .sort("g", "n")
              .collect())


def process_unit(source: "InputSource") -> pl.DataFrame:
    """Unit-typed processes (excludes connections).  Schema: ``[p]``."""
    df = _try_entities(source, "unit")
    if df is None:
        return _empty({"p": pl.Utf8})
    return (df.lazy()
              .pipe(rename_to_axis, {"name": "p"})
              .select("p")
              .sort("p")
              .collect())


def process_sink_inertia(source: "InputSource") -> pl.DataFrame:
    """Output-arcs with non-zero ``inertia_constant``.  Schema: ``[p, sink]``."""
    df = _try_param(source, "unit__outputNode", "inertia_constant")
    if df is None:
        return _empty({"p": pl.Utf8, "sink": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") != 0)
              .pipe(rename_to_axis, {"unit": "p", "node": "sink"})
              .select("p", "sink")
              .sort("p", "sink")
              .collect())


def process_source_inertia(source: "InputSource") -> pl.DataFrame:
    """Input-arcs with non-zero ``inertia_constant``.  Schema: ``[p, source]``."""
    df = _try_param(source, "unit__inputNode", "inertia_constant")
    if df is None:
        return _empty({"p": pl.Utf8, "source": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") != 0)
              .pipe(rename_to_axis, {"unit": "p", "node": "source"})
              .select("p", "source")
              .sort("p", "source")
              .collect())


def process_sink_nonSync(source: "InputSource") -> pl.DataFrame:
    """Arcs whose infeed counts as non-synchronous.  Schema: ``[p, sink]``.

    process_sink_nonSync = {(u, n) : unit__outputNode (u, n) with is_non_synchronous = yes}
                         ∪ {(c, n) : connection c with is_DC = yes, n either node of its connection__node__node}
    (flextool.mod l.1980–1985, ``emit/_mid_sets.derive_process__sink_nonSync``).  A DC connection's flow
    into either of its nodes is non-synchronous.  ``connection.is_DC`` is read directly: the FlexData field
    ``connection_dc_power_flow`` is a different set (DC power-flow lines).
    """
    parts: list[pl.LazyFrame] = []
    df = _try_param(source, "unit__outputNode", "is_non_synchronous")
    if df is not None:
        parts.append(df.lazy()
                     .filter(pl.col("value") == "yes")
                     .pipe(rename_to_axis, {"unit": "p", "node": "sink"})
                     .select("p", "sink"))
    dc = _try_param(source, "connection", "is_DC")
    cnn = _try_entities(source, "connection__node__node")
    if dc is not None and cnn is not None:
        dc_names = dc.filter(pl.col("value") == "yes").get_column("name").cast(pl.Utf8).implode()
        conn = cnn.lazy().filter(pl.col("connection").cast(pl.Utf8).is_in(dc_names))
        for end in ("node_1", "node_2"):
            parts.append(conn.select(alias_to_axis("connection", "p"), alias_to_axis(end, "sink")))
    if not parts:
        return _empty({"p": pl.Utf8, "sink": pl.Utf8})
    return pl.concat(parts, how="vertical").unique().sort("p", "sink").collect()


# ---------------------------------------------------------------------------
# §1.15 — Reserves
# ---------------------------------------------------------------------------

def reserve_upDown_group(source: "InputSource") -> pl.DataFrame:
    """Distinct ``(r, ud, g)`` tuples for reserves with a ``reserve_method``
    other than ``no_reserve`` (the active reserve subset; the same set as
    ``emit/_leaf_sets.derive_reserve_upDown_group``).  A
    ``reserve__upDown__group`` without an explicit method gets the schema
    default ``no_reserve`` from the source, so it is left out as well.  A
    ``no_reserve`` group has no requirement, so it gets no shortfall
    variable or reserve rows.

    Schema: ``[r, ud, g]``.
    """
    df = _try_param(source, "reserve__upDown__group", "reserve_method")
    if df is None:
        return _empty({"r": pl.Utf8, "ud": pl.Utf8, "g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").cast(pl.Utf8) != RESERVE_NO_RESERVE)
              .pipe(rename_to_axis, {"reserve": "r", "upDown": "ud", "group": "g"})
              .select("r", "ud", "g")
              .unique()
              .sort("r", "ud", "g")
              .collect())


def reserve_upDown_group_method(source: "InputSource", method: str) -> pl.DataFrame:
    """``reserve__upDown__group`` rows whose ``reserve_method`` belongs to partition ``method``.

    ``method`` is the partition name (``timeseries`` / ``dynamic`` / ``n_1``); a group belongs to every
    partition its method names (``RESERVE_METHODS_BY_PARTITION``: ``timeseries_and_dynamic`` is in
    timeseries and dynamic, ``all`` in all three, ``no_reserve`` in none).  The ``method`` column keeps
    the authored value, as the solve_data CSV partition does.
    """
    allowed = RESERVE_METHODS_BY_PARTITION[method]
    df = _try_param(source, "reserve__upDown__group", "reserve_method")
    if df is None:
        return _empty({"r": pl.Utf8, "ud": pl.Utf8, "g": pl.Utf8,
                       "method": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(sorted(allowed)))
              .pipe(rename_to_axis, {"reserve": "r", "upDown": "ud", "group": "g",
                        "value": "method"})
              .select("r", "ud", "g", "method")
              .sort("r", "ud", "g")
              .collect())


def process_reserve_upDown_node_active(source: "InputSource") -> pl.DataFrame:
    """Union of ``reserve__upDown__unit__node`` and
    ``reserve__upDown__connection__node`` membership.

    Schema: ``[p, r, ud, n]``.
    """
    parts: list[pl.LazyFrame] = []
    u = _try_entities(source, "reserve__upDown__unit__node")
    if u is not None:
        parts.append(u.lazy().select(
            alias_to_axis("unit", "p"),
            alias_to_axis("reserve", "r"),
            alias_to_axis("upDown", "ud"),
            alias_to_axis("node", "n"),
        ))
    c = _try_entities(source, "reserve__upDown__connection__node")
    if c is not None:
        parts.append(c.lazy().select(
            alias_to_axis("connection", "p"),
            alias_to_axis("reserve", "r"),
            alias_to_axis("upDown", "ud"),
            alias_to_axis("node", "n"),
        ))
    if not parts:
        return _empty({"p": pl.Utf8, "r": pl.Utf8, "ud": pl.Utf8, "n": pl.Utf8})
    return (pl.concat(parts).unique().sort("p", "r", "ud", "n").collect())


def _process_reserve_upDown_node_filter(source: "InputSource",
                                          parameter_name: str) -> pl.DataFrame:
    """Union the per-(p, r, ud, n) parameter across the two relationship
    classes, filter to non-zero values, project to membership.
    """
    parts: list[pl.LazyFrame] = []
    u = _try_param(source, "reserve__upDown__unit__node", parameter_name)
    if u is not None:
        parts.append(u.lazy()
                       .filter(pl.col("value") != 0)
                       .select(
                           alias_to_axis("unit", "p"),
                           alias_to_axis("reserve", "r"),
                           alias_to_axis("upDown", "ud"),
                           alias_to_axis("node", "n"),
                       ))
    c = _try_param(source, "reserve__upDown__connection__node", parameter_name)
    if c is not None:
        parts.append(c.lazy()
                       .filter(pl.col("value") != 0)
                       .select(
                           alias_to_axis("connection", "p"),
                           alias_to_axis("reserve", "r"),
                           alias_to_axis("upDown", "ud"),
                           alias_to_axis("node", "n"),
                       ))
    if not parts:
        return _empty({"p": pl.Utf8, "r": pl.Utf8, "ud": pl.Utf8, "n": pl.Utf8})
    return (pl.concat(parts).unique().sort("p", "r", "ud", "n").collect())


def process_reserve_upDown_node_increase_reserve_ratio(source: "InputSource") -> pl.DataFrame:
    return _process_reserve_upDown_node_filter(source, "increase_reserve_ratio")


def process_reserve_upDown_node_large_failure_ratio(source: "InputSource") -> pl.DataFrame:
    return _process_reserve_upDown_node_filter(source, "large_failure_ratio")


# ---------------------------------------------------------------------------
# §1.16 — Cumulative / group-invest Projections
# ---------------------------------------------------------------------------

# Mirror ``invest_total_sets.py:25-32``.
_INVEST_METHODS_INVEST_TOTAL: frozenset[str] = frozenset((
    "invest_total", "invest_period_total",
    "invest_retire_total", "invest_retire_period_total",
))
_INVEST_METHODS_DIVEST_TOTAL: frozenset[str] = frozenset((
    "retire_total", "retire_period_total",
    "invest_retire_total", "invest_retire_period_total",
))
# Mirror ``_mid_sets.py:673`` / the schema's ``invest_methods`` enum.
_CUMULATIVE_METHODS: frozenset[str] = frozenset(("cumulative_limits",))


def _g_invest_method_filter(source: "InputSource",
                              allowed: frozenset[str]) -> pl.DataFrame:
    """Distinct groups whose ``invest_method`` is in ``allowed``.  Schema: ``[g]``.

    Group analogue of :func:`_e_invest_method_filter`: the old
    ``g_invest_total`` / ``g_divest_total`` / ``g_invest_cumulative`` projections picked up any
    group with a positive ``invest_max_total`` / ``retire_max_total`` / ``invest_max_cumulative``
    value, regardless of ``invest_method`` — a group with a max total but a non-total method got
    total rows it never asked for, and a total-method group with only a min total lost its min row
    once another group set a max.  Filtering by method instead (as the CSV-emit reference's
    ``emit_invest_total_sets`` already does) fixes both.
    """
    df = _try_param(source, "group", "invest_method")
    if df is None:
        return _empty({"g": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(list(allowed)))
              .select(alias_to_axis("name", "g"))
              .unique().sort("g").collect())


def _e_invest_method_filter(source: "InputSource",
                              allowed: frozenset[str]) -> pl.DataFrame:
    """Distinct entities (across unit/node/connection) whose
    ``invest_method`` is in ``allowed``.  Schema: ``[e]``.

    Mirrors ``invest_total_sets.py:74-90``: ``e_invest_total`` is the
    intersection of ``entityInvest`` (allowed-invest method enum) with
    the ``INVEST_TOTAL`` enum subset.
    """
    parts: list[pl.LazyFrame] = []
    for cls in ("unit", "node", "connection"):
        df = _try_param(source, cls, "invest_method")
        if df is None:
            continue
        parts.append(df.lazy()
                       .filter(pl.col("value").is_in(list(allowed)))
                       .select(alias_to_axis("name", "e")))
    if not parts:
        return _empty({"e": pl.Utf8})
    return pl.concat(parts).unique().sort("e").collect()


def e_invest_total(source: "InputSource") -> pl.DataFrame:
    """Entities whose ``invest_method`` ∈ INVEST_TOTAL enum subset.

    Mirrors flextool's ``invest_total_sets.write_invest_total_sets`` —
    filters ``entity__invest_method`` by the four
    ``invest_total / invest_period_total / invest_retire_total /
    invest_retire_period_total`` enum values.
    """
    return _e_invest_method_filter(source, _INVEST_METHODS_INVEST_TOTAL)


def e_divest_total(source: "InputSource") -> pl.DataFrame:
    """Entities whose ``invest_method`` ∈ DIVEST_TOTAL enum subset."""
    return _e_invest_method_filter(source, _INVEST_METHODS_DIVEST_TOTAL)


def group_entity(source: "InputSource") -> pl.DataFrame:
    """Union of ``group__node``, ``group__unit``, ``group__connection`` and the storage view's
    ``group__storage_node`` (a storage's node in the investment, retirement and cumulative limits of a group).

    Schema: ``[g, e]``.
    """
    parts: list[pl.LazyFrame] = []
    _enums = get_global_axis_enums()
    for cls, dim in (("group__node", "node"),
                      ("group__storage_node", "node"),
                      ("group__unit", "unit"),
                      ("group__connection", "connection")):
        df = _try_entities(source, cls)
        if df is None:
            continue
        parts.append(df.lazy().select(
            alias_to_axis("group", "g"),
            # cast across class-specific enum into the entity-union ``e``
            # enum so concat across (group__node, group__unit,
            # group__connection) lines up on a single dtype.
            alias_to_axis(pl.col(dim), "e"),
        ))
    if not parts:
        return _empty({"g": pl.Utf8, "e": pl.Utf8})
    out = pl.concat(parts).unique().sort("g", "e").collect()
    if _enums is not None:
        out = cast_frame_axes(out, _enums)
    return out


def group_process_node(source: "InputSource") -> pl.DataFrame:
    """Union of ``group__unit__node`` and ``group__connection__node``.

    Schema: ``[g, p, n]``.
    """
    parts: list[pl.LazyFrame] = []
    u = _try_entities(source, "flowGroup__unit__node")
    if u is not None:
        parts.append(
            u.lazy().pipe(rename_to_axis,
                           {"flowGroup": "g", "unit": "p", "node": "n"})
                    .select("g", "p", "n"),
        )
    c = _try_entities(source, "flowGroup__connection__node")
    if c is not None:
        parts.append(
            c.lazy().pipe(rename_to_axis,
                           {"flowGroup": "g", "connection": "p", "node": "n"})
                    .select("g", "p", "n"),
        )
    if not parts:
        return _empty({"g": pl.Utf8, "p": pl.Utf8, "n": pl.Utf8})
    return pl.concat(parts).unique().sort("g", "p", "n").collect()


def g_invest_total(source: "InputSource") -> pl.DataFrame:
    """Groups whose ``invest_method`` ∈ INVEST_TOTAL enum subset (method-gated, not
    "any group with a positive invest_max_total")."""
    return _g_invest_method_filter(source, _INVEST_METHODS_INVEST_TOTAL)


def g_divest_total(source: "InputSource") -> pl.DataFrame:
    """Groups whose ``invest_method`` ∈ DIVEST_TOTAL enum subset."""
    return _g_invest_method_filter(source, _INVEST_METHODS_DIVEST_TOTAL)


def g_invest_cumulative(source: "InputSource") -> pl.DataFrame:
    """Groups whose ``invest_method`` is ``cumulative_limits`` (method-gated, not "any
    group with a positive off-schema invest_max_cumulative")."""
    return _g_invest_method_filter(source, _CUMULATIVE_METHODS)


# NB: the instant-flow constraint support (``gdt_*InstantFlow``) used to
# live here as a raw-source projection, but it mis-detected the index
# axis by column name — silently dropping Spine's silent-default ``"x"``
# index_name and constant maps, and crashing on pure period maps (no
# ``t`` column to select).  The ``(g, d, t)`` support is now derived
# directly from the resolved ``pdt_*_instant_flow`` cap inside
# ``_cumulative_invest._eq_instant_flow``, which routes shape detection
# through ``_param_shapes.resolve_param_shape``.
