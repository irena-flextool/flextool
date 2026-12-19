"""Reserve readers: ``reserve__upDown__group`` reservation, penalty, duration and increase ratio, and the
``reserve__upDown__{unit,connection}__node`` parameters.

Part of :mod:`flextool.engine.preprocess.params._direct` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._param_shapes import broadcast_to_period_time, resolve_param_shape

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# §1.15 — Reserves

def pdtReserve_upDown_group_reservation_from_source(
    source: "InputSource",
    period_filter: pl.DataFrame | None = None,
) -> Param | None:
    """``reserve__upDown__group.reservation`` Map(period→time) →
    ``Param(("r", "ud", "g", "d", "t"))``.  The schema default is None (not authored); the CSV path
    emits explicit rows only (zero values are NOT filtered), and the consumer's constraint RHS treats
    an absent entity as 0 (no reservation requirement).

    Δ.17c-Tier3 — routes through ``resolve_param_shape`` +
    ``broadcast_to_period_time`` with a per-source-column rename dict
    mapping the 3-dim relationship class's ``(reserve, upDown, group)``
    columns to ``(r, ud, g)``.  ``filter_zero=False`` because an
    explicit zero row is authoring-meaningful (legacy CSV path
    preserved zero rows for this param); an entity with no key in the
    active solve (the silent-label per-entity fallback, #168) is absent
    entirely, the same as the None default.
    """
    resolved = resolve_param_shape(
        source, "reserve__upDown__group", "reservation",
        period_filter=period_filter)
    return broadcast_to_period_time(
        resolved,
        {"reserve": "r", "upDown": "ud", "group": "g"},
        period_filter, filter_zero=False)


#: Default of ``reserve__upDown__group.penalty_reserve`` [CUR/MW per hour
#: of shortfall].  The GMPL-era ``flextool.mod`` defaulted it to 5000
#: (``reserveParam_defaults``) and the schema carried the same default
#: from v18 until v56 cleared it; v70 restores it in the schema.  The
#: engine applies it to every reserve group without an authored value.
PENALTY_RESERVE_DEFAULT: float = 5000.0


def p_reserve_upDown_group_penalty_reserve_from_source(source: "InputSource") -> Param | None:
    """``reserve__upDown__group.penalty_reserve`` scalar →
    ``Param(("r", "ud", "g"))``, dense over every ``reserve__upDown__group``
    entity: the authored value where one exists, otherwise
    :data:`PENALTY_RESERVE_DEFAULT`.  (Densified here rather than relying on
    the schema default so the reserve shortfall is never free.)
    """
    keys = ["reserve", "upDown", "group"]
    try:
        ents = source.entities("reserve__upDown__group")
    except KeyError:
        ents = None
    try:
        df = source.parameter_explicit("reserve__upDown__group", "penalty_reserve")
    except (KeyError, AttributeError):
        try:
            df = source.parameter("reserve__upDown__group", "penalty_reserve")
        except KeyError:
            df = None
    if df is not None and not {*keys, "value"}.issubset(df.columns):
        df = None
    if ents is None or not set(keys).issubset(ents.columns):
        ents = df.select(keys) if df is not None else None
    if ents is None or ents.height == 0:
        return None
    lf = ents.lazy().select(keys).unique(maintain_order=True)
    if df is not None and df.height > 0:
        authored = (df.lazy()
                    .filter(pl.col("value").is_not_null())
                    .select(*[pl.col(k).cast(pl.Utf8).alias(f"__{k}")
                              for k in keys],
                            pl.col("value").cast(pl.Float64)))
        lf = (lf.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}")
                              for k in keys)
                .join(authored, on=[f"__{k}" for k in keys], how="left")
                .drop([f"__{k}" for k in keys]))
    else:
        lf = lf.with_columns(value=pl.lit(None, dtype=pl.Float64))
    out = (lf.with_columns(pl.col("value").fill_null(PENALTY_RESERVE_DEFAULT))
             .rename({"reserve": "r", "upDown": "ud", "group": "g"})
             .select("r", "ud", "g", "value")
             .collect())
    return Param(("r", "ud", "g"), out.lazy())


def p_reserve_upDown_group_reserve_duration_from_source(source: "InputSource") -> Param | None:
    """``reserve__upDown__group.reserve_duration`` scalar →
    ``Param(("r", "ud", "g"))``.  None default — explicit rows only.

    Hours over which committed reserve power must be sustainable from a
    storage-backed provider.  Absent (or 0) rows leave the LP untouched
    (no storage-energy coupling) — see ``_reserve._add_storage_energy_constraints``.
    """
    try:
        df = source.parameter_explicit("reserve__upDown__group", "reserve_duration")
    except (KeyError, AttributeError):
        try:
            df = source.parameter("reserve__upDown__group", "reserve_duration")
        except KeyError:
            return None
    if df is None or df.height == 0:
        return None
    cols = df.columns
    if not {"reserve", "upDown", "group", "value"}.issubset(cols):
        return None
    lf = (df.lazy()
            .rename({"reserve": "r", "upDown": "ud", "group": "g"})
            .filter(pl.col("value").is_not_null()))
    out = lf.select("r", "ud", "g", "value").collect()
    if out.height == 0:
        return None
    return Param(("r", "ud", "g"), out.lazy())


def p_reserve_upDown_group_increase_reserve_ratio_from_source(source: "InputSource") -> Param | None:
    """``reserve__upDown__group.increase_reserve_ratio`` scalar → ``Param(("r", "ud", "g"))``.

    Explicit rows with a value > 0 only, sorted; None when there is none.  The ratio of the group's
    demand added to its dynamic requirement (``_reserve.group_demand_requirement``).  The schema types it
    ``float`` only, so there is no map shape to resolve over ``(d, t)``.
    """
    try:
        df = source.parameter_explicit("reserve__upDown__group", "increase_reserve_ratio")
    except (KeyError, AttributeError):
        try:
            df = source.parameter("reserve__upDown__group", "increase_reserve_ratio")
        except KeyError:
            return None
    if df is None or df.height == 0 or not {"reserve", "upDown", "group", "value"}.issubset(df.columns):
        return None
    out = (df.lazy()
             .rename({"reserve": "r", "upDown": "ud", "group": "g"})
             .with_columns(pl.col("value").cast(pl.Float64, strict=False))
             .filter(pl.col("value") > 0.0)
             .select("r", "ud", "g", "value")
             .sort("r", "ud", "g")
             .collect())
    if out.height == 0:
        return None
    return Param(("r", "ud", "g"), out.lazy())


def _process_reserve_node_param(source: "InputSource",
                                  parameter_name: str) -> Param | None:
    """Union ``reserve__upDown__unit__node`` ∪
    ``reserve__upDown__connection__node`` for a per-(p, r, ud, n) scalar.

    CSV path (``_read_p_process_reserve_node`` style) emits explicit rows
    only; we preserve via ``parameter_explicit``.
    """
    parts: list[pl.LazyFrame] = []
    for cls, ent in (("reserve__upDown__unit__node", "unit"),
                       ("reserve__upDown__connection__node", "connection")):
        try:
            df = source.parameter_explicit(cls, parameter_name)
        except (KeyError, AttributeError):
            try:
                df = source.parameter(cls, parameter_name)
            except KeyError:
                continue
        if df is None or df.height == 0:
            continue
        cols = df.columns
        if not {"reserve", "upDown", ent, "node", "value"}.issubset(cols):
            continue
        parts.append(df.lazy()
                       .rename({ent: "p", "reserve": "r",
                                 "upDown": "ud", "node": "n"})
                       .filter(pl.col("value").is_not_null())
                       .select("p", "r", "ud", "n", "value"))
    if not parts:
        return None
    out = pl.concat(parts).collect()
    if out.height == 0:
        return None
    return Param(("p", "r", "ud", "n"), out.lazy().sort("p", "r", "ud", "n"))


def p_process_reserve_upDown_node_reliability_from_source(source: "InputSource") -> Param | None:
    """``reserve__upDown__{unit,connection}__node.reliability`` →
    ``Param(("p", "r", "ud", "n"))``.  Default 1.0 (schema) — broadcast.
    The CSV path uses the broadcast default; here we delegate to
    ``parameter`` (not ``parameter_explicit``) so the default-fill kicks
    in.  Result is the same shape as the CSV path's
    ``Param(("p", "r", "ud", "n"))``.
    """
    parts: list[pl.LazyFrame] = []
    for cls, ent in (("reserve__upDown__unit__node", "unit"),
                       ("reserve__upDown__connection__node", "connection")):
        try:
            df = source.parameter(cls, parameter_name="reliability")
        except KeyError:
            continue
        if df is None or df.height == 0:
            continue
        cols = df.columns
        if not {"reserve", "upDown", ent, "node", "value"}.issubset(cols):
            continue
        parts.append(df.lazy()
                       .rename({ent: "p", "reserve": "r",
                                 "upDown": "ud", "node": "n"})
                       .filter(pl.col("value").is_not_null())
                       .select("p", "r", "ud", "n", "value"))
    if not parts:
        return None
    out = pl.concat(parts).collect()
    if out.height == 0:
        return None
    return Param(("p", "r", "ud", "n"), out.lazy().sort("p", "r", "ud", "n"))


def p_process_reserve_upDown_node_max_share_from_source(source: "InputSource") -> Param | None:
    return _process_reserve_node_param(source, "max_share")


def p_process_reserve_upDown_node_large_failure_ratio_value_from_source(
    source: "InputSource") -> Param | None:
    return _process_reserve_node_param(source, "large_failure_ratio")


def p_process_reserve_upDown_node_increase_reserve_ratio_value_from_source(
    source: "InputSource") -> Param | None:
    return _process_reserve_node_param(source, "increase_reserve_ratio")
