"""The catalogue of the source-only projections and :func:`apply_projection_params`, which applies them to
``flex_data``.

Part of :mod:`flextool.engine.preprocess.params._projection` (see the package docstring).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from flextool.engine.preprocess.params._projection._topology import (
    nodeBalance,
    process_delayed,
    process_source_sink_2way_1var,
)
from flextool.engine.preprocess.params._projection._process import (
    node_profile_fixed,
    node_profile_lower,
    node_profile_upper,
    process_min_load_eff,
    process_online,
    process_online_integer,
    process_online_linear,
    process_profile_fixed,
    process_profile_lower,
    process_profile_upper,
    process_source_sink_ramp_cost,
    process_source_sink_ramp_limit_sink_down,
    process_source_sink_ramp_limit_sink_up,
    process_source_sink_ramp_limit_source_down,
    process_source_sink_ramp_limit_source_up,
)
from flextool.engine.preprocess.params._projection._storage import (
    connection_cost_sink,
    n_fix_storage_quantity,
    nodeState,
    storage_combined_limit,
    storage_fix_end,
    storage_fix_start,
    storage_group_scale,
    storage_internal_entity,
    storage_state_node,
    storage_tie,
    storage_unit_conversion,
)
from flextool.engine.preprocess.params._projection._groups import (
    cdt_filter,
    e_divest_total,
    e_invest_total,
    g_divest_total,
    g_invest_cumulative,
    g_invest_total,
    group_co2_max_period,
    group_entity,
    group_follow_node,
    group_node,
    group_process_node,
    groupCapacityMargin,
    groupInertia,
    groupNonSync,
    groupStochastic,
    process_sink_inertia,
    process_sink_nonSync,
    process_source_inertia,
    process_unit,
    reserve_upDown_group,
    reserve_upDown_group_method,
)
from flextool.engine.preprocess.params._projection._commodity import (
    commodity__tier_ann,
    commodity__tier_cum,
    commodity_with_ladder,
    commodity_with_ladder_annual,
    commodity_with_ladder_cumulative,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# Catalog (used by parity tests)
# ---------------------------------------------------------------------------

# Reclassified-Derived list (audit row says "P" but the helper actually
# requires method-aware preprocessing — see flextool's
# preprocessing/process_arc_unions.py 10-way union of method-specific
# arc tuples.  Flagged for Γ.3.):
#   process_source_sink, process_source_sink_eff, process_source_sink_noEff
#   flow_to_commodity, flow_from_commodity_eff, flow_from_commodity_noEff
#   flow_from_co2_priced/_capped (use the eff/noEff partitions)
#   process_indirect, process_input_flows, process_output_flows, process_indirect_dt
#   process_source_delayed, process_source_undelayed,
#   process_source_sink_delayed, process_source_sink_undelayed,
#   pdt_online_linear / pdt_online_integer (depend on p_online_dt — Derived)
#   p_online_dt itself (block-aware — Derived)
#
# These are still implemented in this module (taking pre-built ``pss`` /
# ``process_indirect_set`` / ``process_delayed_set`` arguments) so they
# can be invoked once the prerequisite Derived frames land in Γ.3 — but
# they are NOT wired into ``apply_projection_params``.

# Mapping: FlexData field → callable taking only ``source``.  These are
# clean, source-only Projections — no dependencies on Derived state.
SIMPLE_PROJECTIONS: dict[str, callable] = {
    "nodeBalance": nodeBalance,
    "nodeState": nodeState,
    "storage_state_node": storage_state_node,
    "storage_internal_entity": storage_internal_entity,
    "storage_unit_conversion": storage_unit_conversion,
    "storage_group_scale": storage_group_scale,
    "storage_tie": storage_tie,
    "storage_combined_limit": storage_combined_limit,
    "connection_cost_sink": connection_cost_sink,
    "process_unit": process_unit,
    "process_min_load_eff": process_min_load_eff,
    "process_online": process_online,
    "process_online_linear": process_online_linear,
    "process_online_integer": process_online_integer,
    "process_delayed": process_delayed,
    # Every storage_bind_* set (plain and blended) is derived authoritatively in
    # ``flex_data._load_storage._load_storage`` from the per-solve
    # ``solve_data/node__storage_binding_method`` frame, so that the
    # cascade-applied silent downgrade
    # (``_run_model._rp_methods._downgrade_rp_methods_for_non_rp_solve``) is honoured.
    # A DB-source projection of the raw method would drop the downgraded
    # nodes (item 127: a downgraded bind_within_solve_blended_weights node
    # lost its storage chain next to plain bind_within_solve nodes).  The
    # helper :func:`storage_bind_within_solve_blended_weights` remains
    # exported below for callers that want raw DB-source projection (e.g.
    # diagnostics), but is not wired here.
    "storage_fix_start": storage_fix_start,
    "storage_fix_end": storage_fix_end,
    "n_fix_storage_quantity": n_fix_storage_quantity,
    "groupCapacityMargin": groupCapacityMargin,
    "groupInertia": groupInertia,
    "groupNonSync": groupNonSync,
    "groupStochastic": groupStochastic,
    "group_node": group_node,
    "group_follow_node": group_follow_node,
    "group_entity": group_entity,
    "group_process_node": group_process_node,
    "group_co2_max_period": group_co2_max_period,
    "process_sink_inertia": process_sink_inertia,
    "process_source_inertia": process_source_inertia,
    "process_sink_nonSync": process_sink_nonSync,
    "node_profile_upper": node_profile_upper,
    "node_profile_lower": node_profile_lower,
    "node_profile_fixed": node_profile_fixed,
    # Δ.29 — process_profile_upper / _lower / _fixed.  The (p, source, sink, f)
    # tuple the slow path's ``_load_profiles`` reconstructs from
    # ``process__source__sink__profile__profile_method.csv`` (itself a
    # 4-way union over ``profileProcess`` connection/direct + indirect
    # source/sink helpers — preprocessing/process_arc_unions.py:1837-1851)
    # is exactly what ``_profile_method_arc`` rebuilds via the
    # ``unit__node__profile`` × ``unit__inputNode`` / ``unit__outputNode``
    # join.  Direct units with a single side (no source OR no sink) — the
    # common VRE case (wind_X with method_1way_1var_off, no source) —
    # land on the output-side branch (``source=unit, sink=node``) which
    # matches the ``no_source_arcs`` partition of
    # :func:`process_source_sink_canonical`.  Connection-side profiles
    # are covered via ``connection__profile`` × the connection's arcs.
    # Without this wiring on the fast path the wind upper-limit cap is
    # absent → the LP satisfies demand from unconstrained wind → coal
    # flow stays at 0 → obj=0 (Δ.28's gap diagnosis).
    "process_profile_upper": process_profile_upper,
    "process_profile_lower": process_profile_lower,
    "process_profile_fixed": process_profile_fixed,
    "reserve_upDown_group": reserve_upDown_group,
    # process_reserve_upDown_node_active / _increase_reserve_ratio /
    # _large_failure_ratio are reclassified Derived: their CSV-side
    # values are intersected with the per-(d, t) reservation > 0
    # "active" set, which itself depends on pdtReserve_upDown_group_
    # reservation (a Direct-Param-fed cascade, Derived in our scope).
    # See preprocessing/reserve_calc_params.py:237 for the gate.
    "e_invest_total": e_invest_total,
    "e_divest_total": e_divest_total,
    "g_invest_total": g_invest_total,
    "g_divest_total": g_divest_total,
    "g_invest_cumulative": g_invest_cumulative,
    "commodity_with_ladder": commodity_with_ladder,
    "commodity_with_ladder_annual": commodity_with_ladder_annual,
    "commodity_with_ladder_cumulative": commodity_with_ladder_cumulative,
    "commodity__tier_ann": commodity__tier_ann,
    "commodity__tier_cum": commodity__tier_cum,
    # Δ.17c Gap D — process_source_sink × ramp_method partitions.
    "process_source_sink_ramp_limit_source_up":
        process_source_sink_ramp_limit_source_up,
    "process_source_sink_ramp_limit_source_down":
        process_source_sink_ramp_limit_source_down,
    "process_source_sink_ramp_limit_sink_up":
        process_source_sink_ramp_limit_sink_up,
    "process_source_sink_ramp_limit_sink_down":
        process_source_sink_ramp_limit_sink_down,
    "process_source_sink_ramp_cost":
        process_source_sink_ramp_cost,
    # method_2way_1var_off arcs — need a non-negative reverse auxiliary
    # ``v_flow_back`` to carry sink→source flow (the engine emits
    # ``v_flow ≥ 0`` forward-only).  Union of DC + non-DC arcs.
    "process_source_sink_2way_1var":
        process_source_sink_2way_1var,
}


# Set projections whose empty result means "no member" (field set to None), not "keep the seed".
_AUTHORITATIVE_SETS: tuple[str, ...] = (
    # Complete reads of the storage view's classes (outputs only): no row means no storage.
    "storage_state_node", "storage_internal_entity", "storage_unit_conversion", "storage_group_scale", "storage_tie", "storage_combined_limit",
    "connection_cost_sink", "group_follow_node",
    "groupCapacityMargin", "groupInertia", "groupNonSync",
    "process_online", "process_online_linear", "process_online_integer",
    "process_sink_nonSync",
    # Method-gated (invest_method), a complete read of entity__invest_method —
    # "nothing in the DB" must not fall back to a stale/wrong seed.
    "g_invest_total", "g_divest_total", "g_invest_cumulative",
    # Gated by ramp_cost > 0 (ramp_cost_arc_frame): "no priced arc" must not fall back to a seed.
    "process_source_sink_ramp_cost",
    # Gated by ramp_method (ramp_limit / both) and ramp_speed_* > 0 (_ramp_limit_set), complete reads like the seed
    # (emit._arc_unions._compute_ramp_family): "no limited arc" must not fall back to a seed.
    "process_source_sink_ramp_limit_source_up", "process_source_sink_ramp_limit_source_down",
    "process_source_sink_ramp_limit_sink_up", "process_source_sink_ramp_limit_sink_down",
    # Complete reads of unit__node__profile / connection__profile by profile_method, on the arcs of the collapsed
    # arc table: a seed built from another classification must not leave a profile row on an arc the model lacks.
    "process_profile_upper", "process_profile_lower", "process_profile_fixed",
    # Method-gated (co2_method / reserve_method), complete reads: with no period cap / only no_reserve
    # groups the seed is empty too, so a stale seed must not come back.
    "group_co2_max_period", "reserve_upDown_group",
    # Non-zero inertia_constant arcs: the seed (_group_slack._read_inertia_constants) drops the zero
    # constants too, so an empty projection always meets an empty seed.
    "process_sink_inertia", "process_source_inertia",
)


# Set projections whose empty result is kept as an empty frame: "the DB has no member" differs from "not
# loaded" (None).  process_unit: without units every process is a connection (model._reserve connection rows;
# None keeps the process-generic coupling of hand-built data).
_EMPTY_KEPT_SETS: tuple[str, ...] = ("process_unit",)


def apply_projection_params(source: "InputSource",
                              flex_data: object) -> None:
    """Apply the DB-direct construction for Γ.2 Projection Params,
    mutating ``flex_data`` in place.

    Δ.12b — defensive ``try / except: continue`` removed; helper
    exceptions propagate.  The
    ``if v is None or v.height == 0: continue`` guard is retained:
    SIMPLE_PROJECTIONS' SET-frame helpers may return empty when the
    source has rows for a class but none match the projection's
    membership filter, in which case we want to keep the seed's
    populated value rather than zero it out.  Per-helper coverage
    audits (Δ.12-drop preparation) will fold this into helper-side
    "produce-or-raise" once each helper's empty-vs-None semantics
    are pinned.

    The sets in :data:`_AUTHORITATIVE_SETS` are the exception: an empty
    projection sets the field to None.  Their seed may mean something else
    (the group sets were once derived from the limit values), and a
    method / flag / value set read from the DB is complete, so "nothing in
    the DB" must not fall back to the seed.
    """
    # First pass: simple no-deps projections.
    for field_name, fn in SIMPLE_PROJECTIONS.items():
        v = fn(source)
        if v is None or (hasattr(v, "height") and v.height == 0):
            if field_name in _AUTHORITATIVE_SETS:
                setattr(flex_data, field_name, None)
            elif field_name in _EMPTY_KEPT_SETS and v is not None:
                # The DB says "no member": keep the empty frame (not None, which means "not loaded").
                setattr(flex_data, field_name, v)
            continue
        setattr(flex_data, field_name, v)

    # Second pass: projections that need ``dt`` from the CSV-loaded
    # FlexData — they overlay the CSV value of the dependent fields.
    dt = getattr(flex_data, "dt", None)

    # cdt_eq / cdt_le / cdt_ge — only emit when DB has constraints.
    if dt is not None:
        for sense, field_name in (("equal", "cdt_eq"),
                              ("less_than", "cdt_le"),
                              ("greater_than", "cdt_ge")):
            cdt = cdt_filter(source, sense, dt)
            if cdt is not None and cdt.height > 0:
                setattr(flex_data, field_name, cdt)

    # Reserve-method partitions — applied unconditionally; emit only
    # when the DB-side computes a non-empty frame.
    for method, field_name in (
        ("timeseries", "reserve_upDown_group_method_timeseries"),
        ("dynamic", "reserve_upDown_group_method_dynamic"),
        ("n_1", "reserve_upDown_group_method_n_1"),
    ):
        v = reserve_upDown_group_method(source, method)
        if v is not None and v.height > 0:
            setattr(flex_data, field_name, v)
    return {}
