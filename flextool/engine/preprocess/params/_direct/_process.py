"""Process readers: the per-(process, side) scalars (ramp speeds, capacity coefficients, input shares, inertia
constants), startup cost and energy, availability, and the variable costs (:func:`apply_varcost_params`).

Part of :mod:`flextool.engine.preprocess.params._direct` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._param_shapes import (
    broadcast_to_period,
    broadcast_to_period_time,
    promote_param_to_dt,
    resolve_param_shape,
)
from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# §1.9, §1.14 — relationship scalars (sink / source side params).
#
# Rows with ``value == 0`` are dropped (``filter_zero``).

def _p_side_scalar(source: "InputSource", entity_class: str,
                     parameter_name: str, side_dim: str,
                     entity_col: str = "unit",
                     *,
                     filter_zero: bool = True) -> Param | None:
    """``unit__inputNode`` / ``unit__outputNode`` per-(p, side) scalar.
    ``entity_col`` is the Spine column name for the unit ('unit' or
    'connection'); ``side_dim`` is 'source' or 'sink'.
    """
    remapped = (entity_class, parameter_name) in (("unit__outputNode", "max_share_of_capacity"),
                                                  ("unit__inputNode", "input_share_max"))
    empty = pl.DataFrame(schema={"p": pl.Utf8, side_dim: pl.Utf8, "value": pl.Float64})
    try:
        df = source.parameter_explicit(entity_class, parameter_name)
    except (KeyError, AttributeError):
        try:
            df = source.parameter(entity_class, parameter_name)
        except KeyError:
            df = None
    if df is None or df.height == 0 or "value" not in df.columns or entity_col not in df.columns \
            or "node" not in df.columns:
        out = empty
    else:
        lf = (df.lazy()
                .rename({entity_col: "p", "node": side_dim})
                .filter(pl.col("value").is_not_null()))
        if filter_zero:
            lf = lf.filter(pl.col("value") != 0.0)
        out = lf.select("p", side_dim, "value").collect()
    if remapped:
        # One-input piecewise_linear units: their input_share_max is an output cap; at most the fixed_flow_share of the arc.
        from flextool.engine.preprocess.params._fixed_flow_share import share_limits
        out = share_limits(source, out, side_dim, side_dim, "value")
    if out.height == 0:
        return None
    return Param(("p", side_dim), out.lazy())


# ramp_speed (§1.9) — relationship scalar, CSV filters zero
def p_ramp_speed_up_sink_from_source(source: "InputSource") -> Param | None:
    return _p_side_scalar(source, "unit__outputNode", "ramp_speed_up", "sink")


def p_ramp_speed_down_sink_from_source(source: "InputSource") -> Param | None:
    return _p_side_scalar(source, "unit__outputNode", "ramp_speed_down", "sink")


def p_ramp_speed_up_source_from_source(source: "InputSource") -> Param | None:
    return _p_side_scalar(source, "unit__inputNode", "ramp_speed_up", "source")


def p_ramp_speed_down_source_from_source(source: "InputSource") -> Param | None:
    return _p_side_scalar(source, "unit__inputNode", "ramp_speed_down", "source")


def p_process_sink_min_share_of_min_load_from_source(source: "InputSource") -> Param | None:
    """``unit__outputNode.min_share_of_min_load`` → ``Param(("p", "sink"))``.

    Default 0 (schema).  Optional per-output floor of a multi-output unit:
    ``v_flow[p, p, k] ≥ v_online · min_load · min_share_of_min_load_k``
    (``minFlow_output_floor``), on top of the unit floor ``Σ outputs ≥
    v_online · min_load`` which carries no coefficient.  Explicit rows
    only (``filter_zero=False`` keeps an authored ``0.0``); absent arcs
    mean no per-output floor.  Outputs with a ``fixed_flow_share``: ``_fixed_flow_share.minimum_shares``.
    """
    from flextool.engine.preprocess.params._fixed_flow_share import minimum_shares
    return minimum_shares(source, _p_side_scalar(source, "unit__outputNode", "min_share_of_min_load",
                                                 "sink", filter_zero=False), "sink")


def p_process_sink_max_share_of_capacity_from_source(source: "InputSource") -> Param | None:
    """``unit__outputNode.max_share_of_capacity`` → ``Param(("p", "sink"))``.

    Fraction of the unit's capacity available to this output edge
    (default 1.0; 0 = zero cap).  Explicit rows only, INCLUDING an
    authored ``0.0``; consumers densify absent arcs to the 1.0 default.
    """
    return _p_side_scalar(source, "unit__outputNode", "max_share_of_capacity",
                          "sink", filter_zero=False)


def p_process_source_input_share_max_from_source(source: "InputSource") -> Param | None:
    """``unit__inputNode.input_share_max`` → ``Param(("p", "source"))``.

    Input-side counterpart of :func:`p_process_sink_max_share_of_capacity_from_source`.  Explicit rows
    only, including an authored ``0.0``; consumers densify the 1.0 default.
    """
    return _p_side_scalar(source, "unit__inputNode", "input_share_max",
                          "source", filter_zero=False)


def p_process_source_input_share_min_from_source(source: "InputSource") -> Param | None:
    """``unit__inputNode.input_share_min`` → ``Param(("p", "source"))``.

    Smallest share of the unit's current input energy (flow ×
    ``conversion_flow_coeff``) the input must supply while the unit runs
    (``minInputShare``).  Default 0 (no minimum).  Explicit rows only,
    including an authored ``0.0``; times the ``fixed_flow_share`` of the input.
    """
    from flextool.engine.preprocess.params._fixed_flow_share import minimum_shares
    return minimum_shares(source, _p_side_scalar(source, "unit__inputNode", "input_share_min",
                                                 "source", filter_zero=False), "source")


# inertia_constant (§1.14) — relationship scalar, CSV filters zero
def p_process_sink_inertia_constant_from_source(source: "InputSource") -> Param | None:
    return _p_side_scalar(source, "unit__outputNode", "inertia_constant", "sink")


def p_process_source_inertia_constant_from_source(source: "InputSource") -> Param | None:
    return _p_side_scalar(source, "unit__inputNode", "inertia_constant", "source")


# ---------------------------------------------------------------------------
# §1.10 — UC: startup_cost (1d_map period)

def p_startup_cost_from_source(source: "InputSource",
                                period_filter: pl.DataFrame | None = None,
                                ) -> Param | None:
    """``unit.startup_cost`` and ``connection.startup_cost`` → ``Param(("p", "d"))``.

    Uses :func:`._param_shapes.resolve_param_shape`.
    Allowed shapes: scalar / 1d_map[period], per class.  CSV path filters zero rows
    (``_load_online``: ``filter(value != 0)``); we mirror via
    ``filter_zero=True``.  The connection rows follow the unit rows.
    """
    parts = []
    for cls in ("unit", "connection"):
        resolved = resolve_param_shape(source, cls, "startup_cost", period_filter=period_filter)
        param = broadcast_to_period(resolved, "p", period_filter, filter_zero=True)
        if param is not None:
            parts.append(param)
    if len(parts) <= 1:
        return parts[0] if parts else None
    frames = [p.frame.lazy() for p in parts]
    schema = frames[0].collect_schema()
    frames = [frames[0]] + [f.with_columns(pl.col(c).cast(schema[c]) for c in ("p", "d")) for f in frames[1:]]
    return Param(("p", "d"), pl.concat(frames).select("p", "d", "value"))


def p_startup_energy_from_source(source: "InputSource",
                                  period_filter: pl.DataFrame | None = None,
                                  ) -> Param | None:
    """``unit__inputNode.startup_energy`` [MWh per MW started] → ``Param(("p", "n", "d"))``.

    Uses :func:`._param_shapes.resolve_param_shape`; allowed shapes scalar / 1d_map[period] (as
    ``startup_cost``).  The readers hide the ``startup_only`` arcs from the arc sets but keep their start-up
    values, so this frame has every start-up arc.  Zero rows are kept: the caller (``flex_data.
    _load_startup_inputs``) drops the arcs without a non-zero value.
    """
    resolved = resolve_param_shape(source, "unit__inputNode", "startup_energy", period_filter=period_filter)
    return broadcast_to_period(resolved, {"unit": "p", "node": "n"}, period_filter)


# ---------------------------------------------------------------------------
# §1.12 — Variable cost (other_operational_cost) Map(period→time)

def p_pdt_varCost_source_from_source(
    source: "InputSource",
    period_filter: pl.DataFrame | None = None,
) -> Param | None:
    """``unit__inputNode.other_operational_cost`` Map(period→time) →
    ``Param(("p", "source", "d", "t"))``.  CSV path filters zero.

    Routes through ``resolve_param_shape`` +
    ``broadcast_to_period_time`` to carry silent-default ``index_name``
    disambiguation; the per-source-column rename dict maps the
    relationship class's ``(unit, node)`` columns to ``(p, source)``.
    """
    resolved = resolve_param_shape(
        source, "unit__inputNode", "other_operational_cost",
        period_filter=period_filter)
    return broadcast_to_period_time(
        resolved, {"unit": "p", "node": "source"},
        period_filter, filter_zero=True)


def p_pdt_varCost_sink_from_source(
    source: "InputSource",
    period_filter: pl.DataFrame | None = None,
) -> Param | None:
    """``unit__outputNode.other_operational_cost`` Map(period→time) →
    ``Param(("p", "sink", "d", "t"))``.

    See :func:`p_pdt_varCost_source_from_source`.
    """
    resolved = resolve_param_shape(
        source, "unit__outputNode", "other_operational_cost",
        period_filter=period_filter)
    return broadcast_to_period_time(
        resolved, {"unit": "p", "node": "sink"},
        period_filter, filter_zero=True)


def p_pdt_varCost_process_from_source(
    source: "InputSource",
    period_filter: pl.DataFrame | None = None,
) -> Param | None:
    """``connection.other_operational_cost`` Map(period→time) →
    ``Param(("p", "d", "t"))``.  Single-class helper.

    The call routes through ``resolve_param_shape`` +
    ``broadcast_to_period_time``, so silent-default-Map authoring
    (column ``"x"`` not ``"period"``) and SCALAR / MAP_PERIOD / MAP_TIME
    shapes are read too.

    SCALAR / MAP_PERIOD / MAP_TIME branches return Params with fewer
    dims than the canonical ``(p, d, t)``.  Results are broadcast up
    to ``(p, d, t)`` against ``period_filter``'s ``(d, t)`` axis so
    the output frame is dim-uniform.  Callers (the dispatcher) always
    pass a non-empty ``period_filter``; if the Param is a strict
    subset of ``(p, d, t)`` AND no period_filter is on hand, we raise
    rather than emit an incompatible-shape frame.
    """
    parts: list[pl.LazyFrame] = []
    for cls in ("connection",):
        resolved = resolve_param_shape(
            source, cls, "other_operational_cost",
            period_filter=period_filter)
        part = broadcast_to_period_time(
            resolved, {"name": "p"}, period_filter, filter_zero=True)
        if part is None:
            continue
        lf = part.frame.lazy()
        if part.dims == ("p", "d", "t"):
            parts.append(lf.select("p", "d", "t", "value"))
            continue
        # Lower-dim Param shapes (SCALAR / MAP_PERIOD / MAP_TIME) — the
        # union concat requires (p, d, t); broadcast the missing axes
        # against ``period_filter`` so the multi-class union stays
        # dim-uniform.  Mirrors the legacy concat semantic (the inline
        # helper accepted only MAP_PERIOD_TIME-shaped sources because
        # of its column gate; Tier-3 widens that to the full allow-list
        # by broadcasting the lower-dim shapes here).
        if period_filter is None or period_filter.height == 0:
            raise FlexToolConfigError(
                f"p_pdt_varCost_process_from_source: class {cls!r} "
                f"resolved to Param dims {part.dims}; cannot broadcast "
                "to ('p', 'd', 't') without a period_filter.  Pass "
                "period_filter=dt from the dispatcher.")
        if part.dims == ("p",):
            # SCALAR — cross-join with full (d, t).
            dt_lf = period_filter.lazy().select("d", "t").unique()
            lf = lf.join(dt_lf, how="cross").select("p", "d", "t", "value")
        elif part.dims == ("p", "d"):
            # MAP_PERIOD — cross-join across t within each d.
            t_lf = period_filter.lazy().select("d", "t").unique()
            lf = (lf.join(t_lf, on="d", how="inner")
                    .select("p", "d", "t", "value"))
        elif part.dims == ("p", "t"):
            # MAP_TIME — cross-join across d within each t.
            d_lf = period_filter.lazy().select("d", "t").unique()
            lf = (lf.join(d_lf, on="t", how="inner")
                    .select("p", "d", "t", "value"))
        else:  # pragma: no cover — guarded by allow-list above.
            raise FlexToolConfigError(
                f"p_pdt_varCost_process_from_source: unexpected per-class "
                f"Param dims {part.dims}")
        parts.append(lf)
    if not parts:
        return None
    out = pl.concat(parts).collect()
    if out.height == 0:
        return None
    return Param(("p", "d", "t"), out.lazy().sort("p", "d", "t"))


_PSS_KEYS = ("p", "source", "sink")


_PSSDT_KEYS = (*_PSS_KEYS, "d", "t")


def _varcost_side(param: "Param | None", keys: tuple[str, ...], pss: pl.DataFrame,
                  dt: pl.DataFrame) -> "pl.DataFrame | None":
    """``param`` on the solve's ``(d, t)`` pairs as ``[*keys, d, t, value]``, rows with a non-zero value only.

    The key columns are cast to the dtypes of ``pss`` (``p`` / ``source`` / ``sink``) and ``dt`` (``d`` / ``t``)
    so the joins below compare like with like: the per-side Params carry the cast of their own read (a Utf8
    seed, an Enum of the read's axis), ``process_source_sink`` the entity-union axis.
    """
    if param is None:
        return None
    target = {**{c: pss.schema[c] for c in keys}, "d": dt.schema["d"], "t": dt.schema["t"]}
    df = (promote_param_to_dt(param, dt)
          .select(*keys, "d", "t", pl.col("value").cast(pl.Float64))
          .filter(pl.col("value") != 0.0)
          .collect())
    mismatched = [c for c, dtype in target.items() if df.schema[c] != dtype]
    if mismatched:
        # A value outside the target vocabulary becomes null and joins nothing (it has no arc / step).
        df = df.with_columns(pl.col(c).cast(pl.Utf8).cast(target[c], strict=False) for c in mismatched)
    # A period × time Param passes promote_param_to_dt unchanged: keep the solve's (d, t) pairs only.
    return df.join(dt, on=["d", "t"], how="semi")


def _paying_arcs(rows: pl.DataFrame, sinks: pl.DataFrame) -> pl.DataFrame:
    """*rows* (``[p, source, sink, ...]``) without the arcs of a connection of *sinks* (``connection_cost_sink``,
    text ``[p, n]``) whose sink is not one of that connection's paying nodes: a built-in storage pays its
    ``other_operational_cost`` only on the directions its ``other_operational_cost_method`` names."""
    text = rows.with_columns(pl.col("p").cast(pl.Utf8).alias("__p"), pl.col("sink").cast(pl.Utf8).alias("__k"))
    listed = text.join(sinks.select(pl.col("p").cast(pl.Utf8).alias("__p")).unique(), on="__p", how="semi")
    paying = listed.join(sinks.select(pl.col("p").cast(pl.Utf8).alias("__p"), pl.col("n").cast(pl.Utf8).alias("__k")),
                         on=["__p", "__k"], how="semi")
    others = text.join(sinks.select(pl.col("p").cast(pl.Utf8).alias("__p")).unique(), on="__p", how="anti")
    return pl.concat([others, paying]).drop("__p", "__k")


def drop_one_variable_connection_cost(flex_data: object) -> None:
    """Drop ``p_pdt_varCost_process`` (``connection.other_operational_cost``) of the one-variable connections.

    A one-variable connection (``process_source_sink_2way_1var``: ``no_losses_no_variable_cost`` without a fork,
    and the lines of a ``dc_power_flow_n_0`` group) carries both directions in one signed flow, so a
    cost on it would be positive one way and negative (a revenue) the other: the cost is treated as zero.
    """
    cost = getattr(flex_data, "p_pdt_varCost_process", None)
    one_var = getattr(flex_data, "process_source_sink_2way_1var", None)
    if cost is None or one_var is None or one_var.height == 0:
        return
    names = {str(p) for p in one_var.get_column("p").to_list()}
    frame = cost.frame
    hit = pl.col("p").cast(pl.Utf8).is_in(sorted(names))
    if frame.filter(hit).height > 0:
        keep = frame.filter(~hit)
        flex_data.p_pdt_varCost_process = Param(cost.dims, keep) if keep.height > 0 else None


def apply_varcost_params(flex_data: object) -> None:
    """The variable-cost index sets and ``p_pssdt_varCost`` from the three per-side cost Params.

        src[p, s, d, t]  = p_pdt_varCost_source  on the solve's (d, t)     unit__inputNode.other_operational_cost
        snk[p, k, d, t]  = p_pdt_varCost_sink    on the solve's (d, t)     unit__outputNode.other_operational_cost
        proc[p, d, t]    = p_pdt_varCost_process on the solve's (d, t)     connection.other_operational_cost
                           (each: rows with value ≠ 0; every authored shape, broadcast by promote_param_to_dt)

        pssdt_varCost_eff_unit_source = {(p,s,k,d,t) : (p,s,k) ∈ process_source_sink_eff, src[p,s,d,t] exists}
        pssdt_varCost_eff_unit_sink   = {(p,s,k,d,t) : (p,s,k) ∈ process_source_sink_eff, snk[p,k,d,t] exists}
        pssdt_varCost_eff_connection  = {(p,s,k,d,t) : (p,s,k) ∈ process_source_sink_eff, proc[p,d,t] exists,
                                         p ∉ connection_cost_sink or (p,k) ∈ connection_cost_sink}
        p_pssdt_varCost[p,s,k,d,t]    = src[p,s,d,t] + snk[p,k,d,t] + proc[p,d,t]     (a missing side adds 0)
                                        ∀ (p,s,k) ∈ process_source_sink; rows with value ≠ 0
        pssdt_varCost_noEff           = {(p,s,k,d,t) ∈ keys(p_pssdt_varCost) : (p,s,k) ∈ process_source_sink_noEff}

    The emit's rule (``emit/_period_params._derive_varCost_pair`` / ``_derive_pssdt_varCost_filters``) on the
    DB-direct Params: the per-side Params read every shape (scalar, period, time, period × time, stochastic
    time) on every solve type, while the emit seeds have no period × time tier.  The ``(p, s) ∈
    process__source`` / ``(p, k) ∈ process__sink`` gates of the emit follow from the joins (the per-side
    Params are keyed by the unit's own arcs).  :func:`apply_direct_params_b` calls it right after it writes
    the three per-side Params (later steps there write none of the five fields), so on registered solves and
    synthetic sub-solves alike; the loader seeds none of the five.  Every set is an eager frame
    ``[p, source, sink, d, t]`` sorted by its columns, ``p_pssdt_varCost`` an eager Param sorted the same way;
    an empty result is None (the objective term is skipped).  First the cost of the one-variable connections is
    dropped (:func:`drop_one_variable_connection_cost`).
    """
    for field in ("pssdt_varCost_noEff", "pssdt_varCost_eff_unit_source", "pssdt_varCost_eff_unit_sink",
                  "pssdt_varCost_eff_connection", "p_pssdt_varCost"):
        setattr(flex_data, field, None)
    drop_one_variable_connection_cost(flex_data)
    dt = getattr(flex_data, "dt", None)
    pss = getattr(flex_data, "process_source_sink", None)
    if dt is None or dt.height == 0 or pss is None or pss.height == 0:
        return
    pss = pss.select(_PSS_KEYS)
    dt = dt.select("d", "t").unique(maintain_order=True)
    sides = (
        (_varcost_side(getattr(flex_data, "p_pdt_varCost_source", None), ("p", "source"), pss, dt),
         ("p", "source"), "pssdt_varCost_eff_unit_source"),
        (_varcost_side(getattr(flex_data, "p_pdt_varCost_sink", None), ("p", "sink"), pss, dt),
         ("p", "sink"), "pssdt_varCost_eff_unit_sink"),
        (_varcost_side(getattr(flex_data, "p_pdt_varCost_process", None), ("p",), pss, dt),
         ("p",), "pssdt_varCost_eff_connection"),
    )

    def _keys(frame: "pl.DataFrame | None") -> "pl.DataFrame | None":
        # The arc sets on pss's key dtypes (they come from the same producer; a seed may differ).
        if frame is None or frame.height == 0:
            return None
        frame = frame.select(_PSS_KEYS)
        mismatched = [c for c in _PSS_KEYS if frame.schema[c] != pss.schema[c]]
        if mismatched:
            frame = frame.with_columns(pl.col(c).cast(pl.Utf8).cast(pss.schema[c], strict=False)
                                       for c in mismatched)
        return frame

    sinks = getattr(flex_data, "connection_cost_sink", None)

    def _on(base: pl.DataFrame, part: pl.DataFrame, on: tuple[str, ...]) -> pl.DataFrame:
        rows = base.join(part, on=list(on), how="inner").select(*_PSSDT_KEYS, "value")
        if on == ("p",) and sinks is not None and sinks.height > 0:
            rows = _paying_arcs(rows, sinks)
        return rows

    eff = _keys(getattr(flex_data, "process_source_sink_eff", None))
    summed_parts: list[pl.DataFrame] = []
    for part, on, field in sides:
        if part is None or part.height == 0:
            continue
        summed_parts.append(_on(pss, part, on))
        if eff is not None:
            idx = _on(eff, part, on).select(_PSSDT_KEYS).sort(_PSSDT_KEYS)
            setattr(flex_data, field, idx if idx.height > 0 else None)
    if not summed_parts:
        return
    summed = (pl.concat(summed_parts)
              .group_by(_PSSDT_KEYS).agg(pl.col("value").sum())
              .filter(pl.col("value") != 0.0)
              .sort(_PSSDT_KEYS))
    if summed.height == 0:
        return
    flex_data.p_pssdt_varCost = Param(_PSSDT_KEYS, summed)
    noeff = _keys(getattr(flex_data, "process_source_sink_noEff", None))
    if noeff is not None:
        idx = (summed.select(_PSSDT_KEYS)
               .join(noeff, on=list(_PSS_KEYS), how="semi")
               .sort(_PSSDT_KEYS))
        flex_data.pssdt_varCost_noEff = idx if idx.height > 0 else None


# ---------------------------------------------------------------------------
# §1.7, §1.3 — additional Map(period→time) scalars on object classes.

def p_post_outage_rating_ratio_from_source(source: "InputSource",
                                           period_filter: pl.DataFrame | None = None,
                                           ) -> Param | None:
    """``connection.post_outage_rating_ratio`` → Param keyed on ``"p"`` plus ``"d"`` / ``"t"`` where authored; explicit
    rows only (a connection without a value has the default 1)."""
    return broadcast_to_period_time(resolve_param_shape(
        source, "connection", "post_outage_rating_ratio", period_filter=period_filter), "p", period_filter)


def p_process_availability_from_source(source: "InputSource",
                                        period_filter: pl.DataFrame | None = None,
                                        ) -> Param | None:
    """``unit/connection.availability`` → Param keyed on ``"p"`` plus
    whichever of ``"d"`` / ``"t"`` the union of unit + connection
    authoring requires.

    Uses :func:`._param_shapes.resolve_param_shape` for each of
    ``unit.availability`` and ``connection.availability`` independently
    (Spine carries them on separate classes; the LP consumes the union).
    Allowed shapes per class: scalar / 1d_map[period] / 1d_map[time] /
    2d_map[period,time].  CSV path slices ``pdtProcess.csv``
    (param='availability') and emits explicit rows only.

    Each per-class Param keeps its authored dims under the
    lazified broadcast helpers.  When the two classes carry different
    shapes (e.g. one SCALAR, one MAP_TIME) we promote each part to the
    union of their dims via lazy joins on ``period_filter`` before the
    concat, so the output Param has a single consistent dim shape but
    the upstream LazyFrames remain unmaterialised.
    """
    parts: list[Param] = []
    for cls in ("unit", "connection"):
        resolved = resolve_param_shape(
            source, cls, "availability", period_filter=period_filter)
        param = broadcast_to_period_time(resolved, "p", period_filter)
        if param is None:
            continue
        parts.append(param)
    if not parts:
        return None
    # Union of all per-part dims preserving order: always starts with
    # "p"; "d" / "t" appear only when at least one part authored them.
    union_dims: tuple[str, ...] = ("p",)
    if any("d" in pt.dims for pt in parts):
        union_dims = union_dims + ("d",)
    if any("t" in pt.dims for pt in parts):
        union_dims = union_dims + ("t",)
    # Promote each part to the union dims via lazy joins on
    # period_filter.  No-op when the part already carries union_dims.
    pf_lf = (period_filter.lazy() if period_filter is not None
                                  and period_filter.height > 0 else None)
    part_lfs: list[pl.LazyFrame] = []
    for pt in parts:
        lf = pt.lazy
        missing = [d for d in union_dims if d not in pt.dims]
        if missing:
            if pf_lf is None:
                # Cannot promote without a period_filter to source the
                # missing axis values — defensive guard, the helper's
                # contract requires a non-empty filter for any broadcast.
                return None
            # Build the (missing-dim) universe from period_filter.
            uni = pf_lf.select(missing).unique()
            lf = lf.join(uni, how="cross")
        lf = lf.select(*union_dims, "value")
        part_lfs.append(lf)
    out_lf = pl.concat(part_lfs).sort(*union_dims)
    return Param(union_dims, out_lf)
