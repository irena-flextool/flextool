"""Layer 2 (semantic per-type scaling) family registries.

This module declares, for every variable and constraint family FlexTool
emits, the :class:`QuantityType` that determines its Layer-2 scaling
group.

The registry is populated by walking every ``add_var(...)`` and
``add_cstr(...)`` call site in ``flextool/engine/`` (see comments
on each entry).  An unregistered name raises :class:`KeyError` at
lookup time — Layer 2 refuses to silently default.  One exception: a
constraint name that extends a registered key (``name.startswith(key +
"_")``, :func:`resolve_cstr_key`'s last step) resolves to that key, so a
new row named that way must be registered under its own name.

Per :class:`CstrFamily` semantics:

* ``rhs_type=None`` is a sentinel for *user-supplied composite-LHS
  constraints* (the ``process_constraint_*`` / ``node_balance_fix_*``
  family) and the small number of structural rows whose RHS is
  identically zero (``dc_flow_eq``, ``non_anticipativity_storage_use``)
  — Layer 2 has no per-row scaling to apply there.  The column scaler
  on each LHS variable still propagates through these rows.
* ``member_class_resolver="group_capacity"`` is the trigger for
  :func:`resolve_group_capacity_type` — the constraint name itself is
  ``[MW or MWh]`` ambiguous (group invest / divest / cumulative
  capacity); apply-time inspects the constraint suffix to pick POWER
  vs ENERGY.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ._quantity_types import QuantityType


@dataclass(frozen=True)
class VarFamily:
    """Per-variable Layer-2 metadata.

    Attributes
    ----------
    column_type:
        :class:`QuantityType` of one unit of the variable as it appears
        in the LP **column** (before any per-row coefficient
        multiplication).  Layer 2 uses this to pick the column scaler.
    multiplier_param:
        Name of the parameter (e.g. ``"p_unitsize"``) whose magnitude
        the column scaler is *expected* to absorb so the matrix entry
        ``A_{ij} = multiplier * coef`` lands near 1.  ``None`` if no
        such single dominant multiplier applies.  Informational; the
        Layer-2 bucketing in :func:`_layer2.bucket_coefficients`
        derives factors from observed magnitudes, not from this hint.
    """

    column_type: QuantityType
    multiplier_param: Optional[str] = None


@dataclass(frozen=True)
class CstrFamily:
    """Per-constraint Layer-2 metadata.

    Attributes
    ----------
    rhs_type:
        :class:`QuantityType` of the RHS / row-bound vector for this
        family.  Layer 2 uses this to pick the row scaler.  ``None``
        explicitly opts out of per-row scaling (user-defined
        composite-LHS constraints; zero-RHS structural rows).
    member_class_resolver:
        When set to ``"group_capacity"``, Layer 2 ignores ``rhs_type``
        and calls :func:`resolve_group_capacity_type` with the
        constraint's suffix (``_p`` / ``_n``) to choose POWER vs ENERGY
        at apply time.  Used by the
        ``maxInvestGroup_entity_*`` / ``maxDivestGroup_entity_*`` /
        ``maxInvest_entity_total*`` / ``maxDivest_entity_total*`` /
        ``maxCumulative_capacity`` / ``minCumulative_capacity`` /
        ``minInvest_entity_total*`` / ``minDivest_entity_total*``
        families that carry ``[MW or MWh]`` group-capacity RHS params.
    """

    rhs_type: Optional[QuantityType]
    member_class_resolver: Optional[str] = None


# ---------------------------------------------------------------------------
# Variable families.
#
# The Layer-2 ``column_type`` is the type of one unit of the LP column
# variable itself.  Matrix-entry physical units are
# ``column_type × multiplier_param`` (e.g. v_flow's column is
# DIMENSIONLESS; its row coefficient is ``p_unitsize`` → POWER on the
# row).  Bucketing in Layer 2 uses the *effective* type per (row, col)
# pair, not the column type alone.

VARIABLE_FAMILIES: dict[str, VarFamily] = {
    # ── Process / connection flow (dispatched per timestep).
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_flow": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # The increase / decrease of v_flow from its ramp predecessor (ramp cost), in v_flow's units, so that
    # ramp_change_eq keeps its ±1 coefficients after column scaling.
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_ramp_up": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    "v_ramp_down": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),

    # ── Storage / nodeBalance slacks.  Carry ENERGY directly (no
    # unitsize multiplier on the column).
    # flextool/engine/model/core/_variables.py _declare_variables
    "vq_state_up": VarFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_variables.py _declare_variables
    "vq_state_down": VarFamily(QuantityType.ENERGY),
    # The shortfall below the upper solve's planned level (follow_quantity), MWh.
    # flextool/engine/model/core/_node_balance.py _eq_storage_follow_quantity
    "vq_follow_quantity_short": VarFamily(QuantityType.ENERGY),

    # ── Storage state (per-step, per-block).  ENERGY column.
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_state": VarFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_state_inter": VarFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_state_rp_start": VarFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_variables.py _declare_variables (the envelope of each window of a block)
    "v_state_rp_max": VarFamily(QuantityType.ENERGY),
    "v_state_rp_min": VarFamily(QuantityType.ENERGY),

    # ── Unit-commitment families.  Column counts a number of units
    # online / starting / shutting; DIMENSIONLESS.  The matrix coef
    # ``p_unitsize`` (or ``v_unitsize`` from process_existing_count)
    # turns the row into POWER as needed.  Integer variants are
    # mathematically the same column type.
    # flextool/engine/model/_online.py add_variables
    "v_online_linear": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # flextool/engine/model/_online.py add_variables
    "v_startup_linear": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # flextool/engine/model/_online.py add_variables
    "v_shutdown_linear": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # flextool/engine/model/_online.py add_variables
    "v_online_integer": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # flextool/engine/model/_exact.py add_variables: the direction switch of an exact connection (binary, a
    # direction, not a capacity: no unitsize multiplier).
    "v_exact_forward": VarFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_whole_units.py add_constraints: the whole units of each capacity decision (integer).
    "v_invest_whole_p": VarFamily(QuantityType.DIMENSIONLESS),
    "v_divest_whole_p": VarFamily(QuantityType.DIMENSIONLESS),
    "v_divest_built_whole_p": VarFamily(QuantityType.DIMENSIONLESS),
    "v_extend_whole_p": VarFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py add_variables
    "v_startup_integer": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # flextool/engine/model/_online.py add_variables
    "v_shutdown_integer": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),

    # ── Investment / divestment counts.  DIMENSIONLESS column whose
    # matrix coefficient ``p_unitsize`` (process / connection) or
    # ``p_state_unitsize`` (node) sets the row's effective POWER /
    # ENERGY type.
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_invest_p": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_divest_p": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_invest_n": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_state_unitsize"),
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_divest_n": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_state_unitsize"),
    # flextool/engine/model/_retire_built.py add_variables: the retirement of a model-built cohort and the
    # model-built capacity retired so far, counts of unitsize like v_divest.
    "v_divest_built_p": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    "v_divest_built_n": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_state_unitsize"),
    "v_divested_built_p": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    "v_divested_built_n": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_state_unitsize"),
    # flextool/engine/model/_extend.py add_variables: the units of a cohort kept beyond its end of life and the
    # extended capacity in service, counts of unitsize like v_invest.
    "v_extend_p": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    "v_extend_n": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_state_unitsize"),
    "v_extended_p": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    "v_extended_n": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_state_unitsize"),

    # ── Reserve.  DIMENSIONLESS column; ``p_unitsize`` multiplier
    # carries the per-row POWER coefficient.
    # flextool/engine/model/_reserve.py add_variables
    "v_reserve": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # flextool/engine/model/_reserve.py add_variables.  A fraction of the reserve requirement, like the group
    # slacks below: typed POWER so its entry (the requirement, MW) lands in the row's bucket.
    "vq_reserve": VarFamily(QuantityType.POWER),
    # flextool/engine/model/_reserve.py add_variables (total reserve of an n-1 group, MW)
    "v_reserve_total": VarFamily(QuantityType.POWER),
    # flextool/engine/model/_reserve.py add_variables (what one failing subunit takes away, MW)
    "v_reserve_failure": VarFamily(QuantityType.POWER),
    # flextool/engine/model/_reserve.py add_variables (binary: one subunit at full output fails; its coefficient is that subunit, MW)
    "v_full_unit_fails": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # flextool/engine/model/_reserve.py add_variables (binary: a subunit is online; its coefficient in the requirement is one subunit, MW)
    "v_any_subunit_online": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),

    # ── Commodity ladder.  v_trade is DIMENSIONLESS; row coef
    # ``unitsize`` turns it into ENERGY for the ladder caps and the
    # balance row.
    # flextool/engine/model/_commodity_ladder.py add_variables
    "v_trade": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="unitsize"),

    # ── Group-level slacks: the capacity-margin and non-synchronous slacks are in MW (coefficient 1, or Δt in the
    # energy row); the inertia slack is a fraction of its row's requirement (MWs), with that requirement as its
    # coefficient.  The type is the row's own type, so in a row of the same type the row and column factors cancel
    # and the entry keeps its raw value.  Re-typing them DIMENSIONLESS was equal or worse in every fixture measured (bug review §26).
    # flextool/engine/model/_group_slack.py add_variables
    "vq_capacity_margin": VarFamily(QuantityType.POWER),
    # flextool/engine/model/_group_slack.py add_variables: the slack energy of a storage node feeding a
    # capacity-margin group (MWh, capacityMargin_slack_energy)
    "v_capacity_margin_slack_energy": VarFamily(QuantityType.ENERGY),
    # flextool/engine/model/_group_slack.py add_variables
    "vq_inertia": VarFamily(QuantityType.INERTIA),
    # flextool/engine/model/_group_slack.py add_variables
    "vq_non_synchronous": VarFamily(QuantityType.POWER),
    # The deviation of a user constraint's row with a compliance fee, in the constraint's own unit (its rows are
    # CstrFamily(None)): flextool/engine/model/core/_user_constraints.py _declare_fee_slacks
    **{f"vq_constraint_{side}{level}": VarFamily(QuantityType.DIMENSIONLESS)
       for side in ("above", "below") for level in ("", "_period", "_period_total")},
    # The deviation of a flow-group limit row with a compliance fee, MW (average flow over a cumulative row's hours):
    # flextool/engine/model/_cumulative_invest.py _fee_deviation
    **{f"vq_{kind}_flow_{side}": VarFamily(QuantityType.POWER)
       for kind in ("cumulative", "instant") for side in ("above", "below")},
    # The excess of a CO2 cap with a compliance fee, tCO2/a (annual) or tCO2 (cumulative):
    # flextool/engine/model/core/_co2.py _co2_fee_term
    **{f"vq_{family}": VarFamily(QuantityType.EMISSION_MASS)
       for family in ("co2_max_annual", "co2_max_cumulative", "co2_max_cumulative_path")},
    # The deviation of a flow (state) from its profile with a compliance fee, in the row's units: unitsize like
    # v_flow, state units like v_state (flextool/engine/model/core/_profile_fees.py _declare)
    **{f"vq_profile_flow_{side}": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize")
       for side in ("above", "below")},
    **{f"vq_profile_state_{side}": VarFamily(QuantityType.ENERGY) for side in ("above", "below")},

    # ── DC power flow.
    # ``v_angle`` (radians).  Dimensionless in our taxonomy.
    # flextool/engine/model/_dc_power_flow.py add_variables
    "v_angle": VarFamily(QuantityType.DIMENSIONLESS),
    # Whether a line in whole units has capacity (0 or 1).
    "v_line_in_service": VarFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_n_1_security.py add_variables: flow of a line after an outage above its rating, MW.
    "vq_n_1_overload_forward": VarFamily(QuantityType.POWER),
    "vq_n_1_overload_back": VarFamily(QuantityType.POWER),
    # flextool/engine/model/_n_1_injection.py add_variables: reserve after the outage of a unit, a storage or a link, MW.  The
    # deployments are counted in units of the largest loss, their coefficient (InjectionPlan.units).
    "v_n_1_deployed": VarFamily(QuantityType.DIMENSIONLESS),
    "v_n_1_replaced": VarFamily(QuantityType.POWER),
    # flextool/engine/model/_free_capacity.py add_variables: what new lines beside a failing one can take over, MW.
    "v_free_capacity": VarFamily(QuantityType.POWER),
    # flextool/engine/model/_n_1_switched.py add_variables: change of the transfer of a line in whole units after an outage, in units
    # of the most that it can be, its coefficient (n_1_switched), and of the voltage angles of an area, radians as v_angle.
    "v_n_1_switched_flow": VarFamily(QuantityType.DIMENSIONLESS),
    "v_n_1_area_angle": VarFamily(QuantityType.DIMENSIONLESS),
    # ``v_flow_back`` mirrors v_flow on the reverse direction.
    # flextool/engine/model/core/_variables.py _declare_variables
    "v_flow_back": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # The last-resort slack of a market stage's flow fix (flextool/engine/model/core/_flows.py _flow_fix_slack), in
    # units of unitsize as v_flow.
    "vq_flow_fix": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
    # The last-resort slack of a market stage's reserve award (flextool/engine/model/_reserve_market.py), in units of
    # unitsize as v_reserve.
    "vq_reserve_fix": VarFamily(QuantityType.DIMENSIONLESS, multiplier_param="p_unitsize"),
}


# ---------------------------------------------------------------------------
# Constraint families.
#
# The key is either the full constraint name (exact match) or a prefix
# (the constraint name's ``startswith(key + "_")``).  Suffixed UC
# families (``maxOnline_linear`` / ``maxOnline_integer``) are matched
# by prefix; the per-family Layer-2 type is the same for both because
# they carry the same RHS structure.
#
# ``rhs_type=None`` ⇒ Layer 2 does NOT apply a per-row factor to that
# family (the rows participate in column scaling only).

# Suffix-resolved (`_p` ⇒ POWER, `_n` ⇒ ENERGY) group capacity rows
# are flagged via member_class_resolver="group_capacity".

CONSTRAINT_FAMILIES: dict[str, CstrFamily] = {
    # ── Node balance (the central energy equation) — ENERGY.
    # flextool/engine/model/core/_node_balance.py _eq_node_balance
    "nodeBalance_eq": CstrFamily(QuantityType.ENERGY),
    # Per-period energy balance for balance_within_period nodes — ENERGY.
    # flextool/engine/model/core/_node_balance.py _eq_node_balance_period
    "nodeBalancePeriod_eq": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_node_balance.py _eq_block_coupling
    "nodeBalanceBlock_eq": CstrFamily(QuantityType.ENERGY),
    # Per-coarse-step energy balance of coarse new_stepduration group nodes — ENERGY.
    # flextool/engine/model/core/_node_balance.py _eq_node_balance_coarse
    "nodeBalanceCoarse_eq": CstrFamily(QuantityType.ENERGY),

    # ── Storage state max / state ladder.  ENERGY.
    # flextool/engine/model/core/_storage_state.py _eq_max_state
    "maxState": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_rp_storage.py _eq_rp_envelope (block envelopes and their capacity bound)
    "rp_block_state_max": CstrFamily(QuantityType.ENERGY),
    "rp_block_state_min": CstrFamily(QuantityType.ENERGY),
    "rp_block_max_state": CstrFamily(QuantityType.ENERGY),
    "maxState_rp_start": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_node_balance.py _eq_block_coupling
    "stateConstantWithinBlock_eq": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_node_balance.py _eq_node_balance_coarse
    "stateConstantCoarse_eq": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_rp_storage.py _eq_rp_storage_chain
    "rp_inter_period_balance": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_rp_storage.py _eq_rp_storage_chain
    "rp_inter_period_cyclic": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_rp_storage.py _eq_rp_storage_chain (first-period fan of forward-only blended nodes)
    "rp_inter_period_fan_start": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_rp_storage.py _eq_rp_envelope
    "rp_inter_period_max_state": CstrFamily(QuantityType.ENERGY),
    "rp_inter_period_min_state": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_rp_storage.py _eq_rp_chain_ends (the absolute level at the ends of the base-period chain)
    "rp_inter_period_start_fix": CstrFamily(QuantityType.ENERGY),
    "rp_inter_period_end_fix": CstrFamily(QuantityType.ENERGY),
    "rp_inter_period_start_max_state": CstrFamily(QuantityType.ENERGY),
    "rp_inter_period_start_min_state": CstrFamily(QuantityType.ENERGY),
    "rp_inter_period_end_match": CstrFamily(QuantityType.ENERGY),
    "rp_inter_period_reference_value": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_state.py _eq_storage_start_binding_cyclic
    "storage_state_start_binding_cyclic_period": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_state.py _eq_storage_within_solve_path_end (bind_within_solve, stochastic paths)
    "storage_within_solve_path_end": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_state.py _eq_storage_split_path_end (bind_within_period / blocks, split realization roll)
    "storage_split_path_end": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_state.py _eq_storage_state_fan_start (bind_forward_only, first-period fan)
    "storage_state_fan_start": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_state.py _eq_storage_end_binding
    "storage_state_end_binding": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_state.py _eq_storage_roll_end (rolling bind_within_solve: anchor and closure)
    "storage_state_roll_anchor": CstrFamily(QuantityType.ENERGY),
    "storage_state_roll_close": CstrFamily(QuantityType.ENERGY),
    "storage_state_roll_anchor_share": CstrFamily(QuantityType.ENERGY),
    "storage_state_roll_close_share": CstrFamily(QuantityType.ENERGY),
    "storage_state_roll_match": CstrFamily(QuantityType.ENERGY),
    "rp_inter_period_start_carry": CstrFamily(QuantityType.ENERGY),
    "rp_inter_period_start_match": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_state.py _eq_storage_end_match (forward chains whose start the solve decides)
    "storage_state_end_match": CstrFamily(QuantityType.ENERGY),
    "storage_state_end_match_share": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_windows.py _eq_storage_balance_window (storage_balance_window)
    "storage_balance_window": CstrFamily(QuantityType.ENERGY),
    "storage_balance_window_group": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_holding.py _eq_storage_holding (storage_max_advance_time / _delay_time)
    "storage_holding_advance": CstrFamily(QuantityType.ENERGY),
    "storage_holding_advance_group": CstrFamily(QuantityType.ENERGY),
    "storage_holding_delay": CstrFamily(QuantityType.ENERGY),
    "storage_holding_delay_group": CstrFamily(QuantityType.ENERGY),
    "storage_holding_baseline": CstrFamily(QuantityType.ENERGY),
    "storage_holding_baseline_group": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_storage_state.py _eq_storage_reference_value
    "storage_state_solve_horizon_reference_value": CstrFamily(QuantityType.ENERGY),

    # ── Flow caps from process side.  DIMENSIONLESS (capacity coefficient).
    # The cap is a fraction × existing_count; the row's effective type
    # lives in the coefficient, not the RHS.
    # flextool/engine/model/core/_flows.py _eq_max_flow
    "maxFlow": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/core/_flows.py _eq_max_flow
    "maxFlow_negCap": CstrFamily(QuantityType.DIMENSIONLESS),
    # Reverse-flow capacity cap on v_flow_back for method_2way_1var_off
    # arcs (DC + non-DC).  flextool/engine/model/core/ (maxFlow_back).
    "maxFlow_back": CstrFamily(QuantityType.DIMENSIONLESS),
    # A market stage's flow fix (flextool/engine/model/core/_flows.py _eq_flow_fix): v_flow (− v_flow_back) =
    # the fixed MW / unitsize, unit-count space like maxFlow.
    "flow_fix_eq": CstrFamily(QuantityType.DIMENSIONLESS),
    # A market stage's reserve award (flextool/engine/model/_reserve_market.py): v_reserve = the fixed MW / unitsize,
    # unit-count space like reserve_process_*.
    "reserve_fix_eq": CstrFamily(QuantityType.DIMENSIONLESS),
    # Coarse processes: the arc-local rows averaged over each coarse step (Σ_t w·row_t, Σ_t w = 1) keep their
    # fine family's type.  flextool/engine/model/_coarse_flows.py add_cstr (f"{name}_coarse").  Explicit: the
    # fine-family prefixes would otherwise resolve them silently.
    "maxFlow_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    "maxFlow_negCap_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    "maxFlow_back_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    # Charge + discharge of a built-in storage with combined_limit share its flow capacity (fine and coarse rows).
    # flextool/engine/model/core/_flows.py _eq_max_flow
    "combinedFlowLimit": CstrFamily(QuantityType.DIMENSIONLESS),
    "combinedFlowLimit_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    # Direction switch of exact connections, flextool/engine/model/_exact.py.  Explicit: the "maxFlow" prefix
    # would otherwise resolve them silently.
    "maxFlow_exact_forward": CstrFamily(QuantityType.DIMENSIONLESS),
    "maxFlow_exact_reverse": CstrFamily(QuantityType.DIMENSIONLESS),
    # Coarse exact connections, averaged over each coarse step — _coarse_flows.add_cstr (f"{name}_coarse").
    "maxFlow_exact_forward_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    "maxFlow_exact_reverse_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    # Indirect-unit capacity on the SUM of output flows (+ its neg-cap
    # ``≥`` twin).  flextool/engine/model/core/_flows.py (_eq_max_output_sum).
    "maxOutputSum": CstrFamily(QuantityType.DIMENSIONLESS),
    "maxOutputSum_negCap": CstrFamily(QuantityType.DIMENSIONLESS),
    "maxOutputSum_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    "maxOutputSum_negCap_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    # Ramp constraints, prefix-matched: ramp_<side>_<dir>_constraint.
    # flextool/engine/model/core/_ramp.py _eq_ramp
    "ramp": CstrFamily(QuantityType.DIMENSIONLESS),
    # The reserve ramp room of coarse processes, one row per coarse step (core/_ramp.py _eq_ramp,
    # _coarse_flows.reserve_room_rows).  Explicit, with the ramp family's type.
    **{f"ramp_{side}_{dir_}_reserve_coarse": CstrFamily(QuantityType.DIMENSIONLESS)
       for side in ("sink", "source") for dir_ in ("up", "down")},
    # The flow change of an arc with a ramp cost, split into v_ramp_up / v_ramp_down (core/_ramp.py _eq_ramp_cost).
    # Exact entry: the "ramp" prefix above would otherwise catch it.
    "ramp_change_eq": CstrFamily(QuantityType.DIMENSIONLESS),

    # ── Investment caps — entity scope.  v_invest ≤ max_units: a count of units (of unitsize /
    # state_unitsize), not MW or MWh, so DIMENSIONLESS like the invest columns themselves.
    # flextool/engine/model/core/_invest.py _eq_invest_max_units
    "maxInvest_var_bound": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/core/_invest.py _eq_invest_max_units
    "maxInvest_var_bound_n": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_whole_units.py add_constraints: units of the decision = its whole units
    "wholeInvest_p": CstrFamily(QuantityType.DIMENSIONLESS),
    "wholeDivest_p": CstrFamily(QuantityType.DIMENSIONLESS),
    "wholeDivest_built_p": CstrFamily(QuantityType.DIMENSIONLESS),
    "wholeExtend_p": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/core/_invest.py _eq_invest_period_caps
    "maxInvest_entity_period_p": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/core/_invest.py _eq_invest_period_caps
    "maxInvest_entity_period_n": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_invest.py _eq_invest_period_caps
    "maxDivest_entity_period_p": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/core/_invest.py _eq_invest_period_caps
    "maxDivest_entity_period_n": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_invest.py _eq_invest_total_caps
    "maxInvest_entity_total": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/core/_invest.py _eq_invest_total_caps
    "maxInvest_entity_total_n": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_invest.py _eq_invest_total_caps
    "maxDivest_entity_total": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/core/_invest.py _eq_invest_total_caps
    "maxDivest_entity_total_n": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/core/_invest.py _eq_retired_existing
    "maxRetired_existing_p": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/core/_invest.py _eq_retired_existing
    "maxRetired_existing_n": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/_retire_built.py add_constraints: a cohort retires at most what it has (MW / MWh)
    "maxDivest_cohort_p": CstrFamily(QuantityType.POWER),
    "maxDivest_cohort_n": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/_retire_built.py add_constraints: the units retired so far, a count (RHS 0)
    "divestedBuilt_p": CstrFamily(QuantityType.DIMENSIONLESS),
    "divestedBuilt_n": CstrFamily(QuantityType.DIMENSIONLESS),
    # Energy and flow of a built-in storage invested / retired / extended together: equal counts.
    # flextool/engine/model/_storage_ties.py
    "storageInvestTie": CstrFamily(QuantityType.DIMENSIONLESS),
    "storageDivestTie": CstrFamily(QuantityType.DIMENSIONLESS),
    "storageDivestBuiltTie": CstrFamily(QuantityType.DIMENSIONLESS),
    "storageExtendTie": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_extend.py add_constraints: a cohort extends at most what it has in service at its end
    # of life (MW / MWh); the extended units in service, a count (RHS 0)
    "maxExtend_cohort_p": CstrFamily(QuantityType.POWER),
    "maxExtend_cohort_n": CstrFamily(QuantityType.ENERGY),
    "extendedCapacity_p": CstrFamily(QuantityType.DIMENSIONLESS),
    "extendedCapacity_n": CstrFamily(QuantityType.DIMENSIONLESS),

    # Per-path total caps — one cap row per
    # (entity, scenario-leaf).  Emitted by
    # ``_eq_invest_total_caps`` (model/core/_invest.py) when >1 scenario leaf exists
    # (recourse); the leaf-suffixed sums replace the cross-scenario
    # ``over=("d",)`` total.  Registered EXACTLY (``_path`` is not a
    # known ``lookup_cstr`` suffix, so a missing row silently reverts to
    # an un-scaled LP under STRICT).
    "maxInvest_entity_total_path": CstrFamily(QuantityType.POWER),
    "maxInvest_entity_total_path_n": CstrFamily(QuantityType.ENERGY),
    "maxDivest_entity_total_path": CstrFamily(QuantityType.POWER),
    "maxDivest_entity_total_path_n": CstrFamily(QuantityType.ENERGY),

    # min-invest / min-divest entity totals — group_capacity resolved
    # via _p / _n suffix in _cumulative_invest.py.  Always named
    # _path (one row per (entity, leaf), required even with a single
    # scenario leaf — see _eq_min_invest_total's EQ. header); the bare
    # (no-_path) names are no longer emitted.
    # _cumulative_invest._eq_min_invest_total (minInvest_entity_total_path_{p,n})
    "minInvest_entity_total_path": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    # _cumulative_invest._eq_min_divest_total (minDivest_entity_total_path_{p,n})
    "minDivest_entity_total_path": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),

    # min-invest / min-divest entity period (prefix-matched _p/_n) —
    # POWER for _p, ENERGY for _n.
    # _cumulative_invest._eq_min_entity_period (min{Invest,Divest}_entity_period_{p,n})
    "minInvest_entity_period": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    "minDivest_entity_period": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),

    # Group invest / divest variants — `[MW or MWh]` resolved at
    # apply time.
    # _cumulative_invest._eq_group_entity_period ({max,min}{Invest,Divest}Group_entity_period_{p,n})
    "maxInvestGroup_entity_period": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    "minInvestGroup_entity_period": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    "maxDivestGroup_entity_period": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    "minDivestGroup_entity_period": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    # _cumulative_invest._eq_group_invest_total / _eq_group_divest_total.
    # The min side (both invest and divest) is always named _path
    # (one row per (group, leaf), required even with a single scenario leaf
    # -- same reason as the entity min-total families); the bare
    # (no-_path) min names are no longer emitted.  The max side keeps the
    # bare name for the deterministic (single-leaf) case and only uses
    # _path under recourse, like the entity max-total families.
    "maxInvestGroup_entity_total": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    "maxDivestGroup_entity_total": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    # Per-path total caps (extended
    # to the invest side and to both min families):
    # ``{max,min}{Invest,Divest}Group_entity_total_path_{p,n}`` emitted by
    # ``_cumulative_invest._eq_group_invest_total`` / ``_eq_group_divest_total``.  The
    # ``_p`` / ``_n`` member-class suffix resolves POWER vs ENERGY off
    # this key (``lookup_cstr`` strips it since the resolver is set).
    "maxInvestGroup_entity_total_path": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    "minInvestGroup_entity_total_path": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    "maxDivestGroup_entity_total_path": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    "minDivestGroup_entity_total_path": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    # _cumulative_invest._eq_group_invest_cumulative ({max,min}InvestGroup_entity_cumulative).
    # Mixed MW (process members) + MWh (storage-node members) row with no ``_p``/``_n`` suffix to
    # resolve a quantity type from — ``resolve_cstr_rhs_type`` raises on an unsuffixed
    # "group_capacity" name, so Layer 2 must skip this family (plain row scaling only).
    "maxInvestGroup_entity_cumulative": CstrFamily(None),
    "minInvestGroup_entity_cumulative": CstrFamily(None),

    # Cumulative capacity per-entity — `_p` / `_n` suffix.
    # _cumulative_invest._eq_cumulative_capacity ({max,min}Cumulative_capacity_{p,n})
    "maxCumulative_capacity": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),
    "minCumulative_capacity": CstrFamily(
        None, member_class_resolver="group_capacity"
    ),

    # Group-level cumulative / period / instant flow — POWER.
    # _cumulative_invest._eq_cumulative_flow_solve / _eq_cumulative_flow_period.  The solve family
    # gets a per-leaf _path row under recourse (leaf_rows), same RHS quantity as the legacy row.
    "maxCumulative_flow_solve": CstrFamily(QuantityType.POWER),
    "minCumulative_flow_solve": CstrFamily(QuantityType.POWER),
    "maxCumulative_flow_solve_path": CstrFamily(QuantityType.POWER),
    "minCumulative_flow_solve_path": CstrFamily(QuantityType.POWER),
    "maxCumulative_flow_period": CstrFamily(QuantityType.POWER),
    "minCumulative_flow_period": CstrFamily(QuantityType.POWER),
    # _cumulative_invest._eq_instant_flow ({max,min}Instant_flow)
    "maxInstant_flow": CstrFamily(QuantityType.POWER),
    "minInstant_flow": CstrFamily(QuantityType.POWER),
    # The row rule on coarse steps (every member coarse: one averaged row per coarse step) —
    # _coarse_flows.add_row_rule_cstr (f"{name}_coarse").  Explicit: the fine-family prefixes would otherwise
    # resolve them silently.
    "maxInstant_flow_coarse": CstrFamily(QuantityType.POWER),
    "minInstant_flow_coarse": CstrFamily(QuantityType.POWER),
    # model/_window_rows.py add_window_flow ({max,min}Window_flow): the net flow over a window, MWh.
    "maxWindow_flow": CstrFamily(QuantityType.ENERGY),
    "minWindow_flow": CstrFamily(QuantityType.ENERGY),

    # ── User-defined constraints: composite LHS, RHS in caller's
    # coordinates.  Layer 2 skips per-row scaling.
    # flextool/engine/model/core/_user_constraints.py _eq_user_constraints (process_constraint_equal / _less_than / _greater_than;
    # the _period variants are the one-row-per-period rows of constraints without flow or state terms)
    "process_constraint_equal": CstrFamily(None),
    "process_constraint_less_than": CstrFamily(None),
    "process_constraint_greater_than": CstrFamily(None),
    "process_constraint_equal_period": CstrFamily(None),
    "process_constraint_less_than_period": CstrFamily(None),
    "process_constraint_greater_than_period": CstrFamily(None),
    # constraint_period_method period_total: one row per (cn, d) over the period's annualised terms.
    "process_constraint_equal_period_total": CstrFamily(None),
    "process_constraint_less_than_period_total": CstrFamily(None),
    "process_constraint_greater_than_period_total": CstrFamily(None),
    # constraint_period_method window_total: one row per window (model/_window_rows.py add_window_total).
    "process_constraint_equal_window_total": CstrFamily(None),
    "process_constraint_less_than_window_total": CstrFamily(None),
    "process_constraint_greater_than_window_total": CstrFamily(None),
    # The row rule on coarse steps — _coarse_flows.add_row_rule_cstr (f"{name}_coarse").
    "process_constraint_equal_coarse": CstrFamily(None),
    "process_constraint_less_than_coarse": CstrFamily(None),
    "process_constraint_greater_than_coarse": CstrFamily(None),
    # The rows whose free side carries a compliance fee become equalities in their own family
    # (_user_constraints._fee_row_split, model/_priced_limits.family_with_fee).
    **{f"process_constraint_{sense}{level}_with_fee_{side}{coarse}": CstrFamily(None)
       for sense, side in (("less_than", "below"), ("greater_than", "above"))
       for level, coarse in (("", ""), ("", "_coarse"), ("_period", ""), ("_period_total", ""))},

    # ── Node-balance fix (used by manual demand patching).  Zero RHS
    # in the most common case; treat as DIMENSIONLESS so the row
    # coefficient is the rescaled quantity.
    # flextool/engine/model/core/_node_balance.py _eq_node_balance_fix_quantity
    "node_balance_fix_quantity_eq_lower": CstrFamily(None),
    # flextool/engine/model/core/_node_balance.py _eq_storage_follow_quantity
    "storage_follow_quantity_ge": CstrFamily(None),
    "storage_follow_quantity_floor": CstrFamily(None),
    # flextool/engine/model/core/_node_balance.py _eq_storage_usage_fix
    "node_storage_usage_fix_le": CstrFamily(None),

    # ── Conversion (efficiency-balanced flow row).
    # flextool/engine/model/core/_conversion.py _eq_conversion
    "conversion_indirect": CstrFamily(QuantityType.ENERGY),
    # Coarse processes, averaged over each coarse step — flextool/engine/model/_coarse_flows.py add_cstr.
    "conversion_indirect_coarse": CstrFamily(QuantityType.ENERGY),
    # Part-load curve of piecewise_linear units (input ≥ each line) — core/_conversion.py _eq_conversion_piecewise.
    "conversion_piecewise": CstrFamily(QuantityType.ENERGY),
    "conversion_piecewise_coarse": CstrFamily(QuantityType.ENERGY),

    # ── CO2 caps — EMISSION_MASS.
    # flextool/engine/model/core/_co2.py _eq_co2_max_annual
    "co2_max_annual": CstrFamily(QuantityType.EMISSION_MASS),
    # flextool/engine/model/core/_co2.py _eq_co2_max_cumulative
    "co2_max_cumulative": CstrFamily(QuantityType.EMISSION_MASS),
    # Q16 (#52) per-path row: _eq_co2_max_cumulative passes the constraint name as a variable (legacy vs
    # "_path"), so the literal-grep test cannot see it.  Registered EXACTLY, same reason as the
    # entity/group total-cap _path families above.
    "co2_max_cumulative_path": CstrFamily(QuantityType.EMISSION_MASS),
    # The same over the steps that the solve realizes itself.
    "co2_max_cumulative_realized": CstrFamily(QuantityType.EMISSION_MASS),
    "co2_max_cumulative_realized_path": CstrFamily(QuantityType.EMISSION_MASS),

    # ── Unit-commitment (online / startup / shutdown / minimum times).
    # All DIMENSIONLESS — they bound counts.
    # flextool/engine/model/_online.py (maxOnline_<sfx>)
    "maxOnline": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py (maxStartup_<sfx>)
    "maxStartup": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py (maxShutdown_<sfx>)
    "maxShutdown": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py (online_change_<sfx>): the equality that replaced
    # online__startup_<sfx> / online__shutdown_<sfx> (two >= rows).
    "online_change": CstrFamily(QuantityType.DIMENSIONLESS),
    # The units online a roll of a market stage holds (_online.py
    # online_fix_eq_<linear|integer>; the resolver strips the UC suffix to
    # this base).  Pins the dimensionless unit-count v_online to the fixed
    # schedule.
    "online_fix_eq": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py (maxFlow_online_<sfx>)
    "maxFlow_online": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py
    # (maxOutputSum_online_<sfx>)
    "maxOutputSum_online": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py (maxInputFlow_online_<sfx>: an indirect
    # unit's input arc carrying downward reserve at its source, unit-count flow)
    "maxInputFlow_online": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py (maxFlow_online_shutdown_<sfx> /
    # maxInputFlow_online_shutdown_<sfx>: the pre-shutdown twin of the online
    # capacity rows with the startup / shutdown capacity reduction).  Registered
    # explicitly: the "maxFlow_online" prefix would otherwise resolve them silently.
    "maxFlow_online_shutdown": CstrFamily(QuantityType.DIMENSIONLESS),
    "maxInputFlow_online_shutdown": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py (maxFlow_online_shutdown_branch_<sfx> /
    # maxInputFlow_online_shutdown_branch_<sfx>): the pre-shutdown twin's per-successor rows at a branch point
    # (several mid-horizon branches continuing from the same trunk step).  Registered explicitly: the
    # "maxFlow_online_shutdown" / "maxInputFlow_online_shutdown" prefixes would otherwise resolve them silently.
    "maxFlow_online_shutdown_branch": CstrFamily(QuantityType.DIMENSIONLESS),
    "maxInputFlow_online_shutdown_branch": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py (maxFlow_back_online_<sfx>: the reverse flow of an online one-variable
    # connection ≤ online capacity).  Explicit: the "maxFlow_back" prefix would otherwise resolve it silently.
    "maxFlow_back_online": CstrFamily(QuantityType.DIMENSIONLESS),
    # _unit_floors.py (minFlow_minload_<sfx>: per-unit floor)
    "minFlow_minload": CstrFamily(QuantityType.DIMENSIONLESS),
    # _unit_floors.py (minFlow_output_floor_<sfx>: per-output
    # floor of a multi-output unit; unit-count flow units)
    "minFlow_output_floor": CstrFamily(QuantityType.DIMENSIONLESS),
    # Coarse online processes, averaged over each coarse step — flextool/engine/model/_coarse_flows.py add_cstr
    # (f"{family}{sfx}_coarse").  Explicit: the fine-family prefixes would otherwise resolve them silently.
    **{f"{fam}_{kind}_coarse": CstrFamily(QuantityType.DIMENSIONLESS)
       for fam in ("maxFlow_online", "maxFlow_back_online", "maxOutputSum_online", "minFlow_minload",
                   "minFlow_output_floor", "maxFlow_online_shutdown", "maxFlow_online_shutdown_branch",
                   "maxInputFlow_online", "maxInputFlow_online_shutdown", "maxInputFlow_online_shutdown_branch")
       for kind in ("linear", "integer")},
    # _unit_floors.py: downward-reserve headroom rows (zero
    # floor) per unit / per arc; unit-count flow units
    "minFlow_reserve": CstrFamily(QuantityType.DIMENSIONLESS),
    "minFlow_reserve_arc": CstrFamily(QuantityType.DIMENSIONLESS),
    # Coarse reserve providers, averaged over each coarse step — flextool/engine/model/_coarse_flows.py add_cstr
    # (_unit_floors.py, _reserve.py).  Explicit: the fine-family prefixes would otherwise resolve them silently.
    "minFlow_reserve_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    "minFlow_reserve_arc_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    # model/core/_conversion.py _eq_min_input_share: homogeneous input-mixing row
    # (input_share_min) in unit-count flow units
    "minInputShare": CstrFamily(QuantityType.DIMENSIONLESS),
    # Coarse processes, averaged over each coarse step — flextool/engine/model/_coarse_flows.py add_cstr.
    "minInputShare_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    # model/core/_flows.py _eq_fixed_flow_share, model/_reserve.py: flows and reserves in fixed shares, unit-count flow units
    "fixed_flow_share": CstrFamily(QuantityType.DIMENSIONLESS),
    "fixed_flow_share_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    "fixed_reserve_share": CstrFamily(QuantityType.DIMENSIONLESS),
    "fixed_reserve_share_coarse": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py add_constraints (minimum_uptime_<sfx>)
    "minimum_uptime": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_online.py add_constraints (minimum_downtime_<sfx>)
    "minimum_downtime": CstrFamily(QuantityType.DIMENSIONLESS),

    # ── DC PF.
    # flextool/engine/model/_dc_power_flow.py _eq_dc_flow — RHS=0, skip.
    "dc_flow_eq": CstrFamily(None),
    # The row rule on coarse steps (a coarse line between coarse-angle nodes) — _coarse_flows.add_row_rule_cstr.
    "dc_flow_eq_coarse": CstrFamily(None),
    # The same for a line in whole units that can be out of the network, with the bound M (MW) on the right-hand side.
    "dc_flow_switched_max": CstrFamily(QuantityType.POWER),
    "dc_flow_switched_max_coarse": CstrFamily(QuantityType.POWER),
    "dc_flow_switched_min": CstrFamily(QuantityType.POWER),
    "dc_flow_switched_min_coarse": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_dc_power_flow.py _eq_line_in_service: units in service against 0 or 1
    "line_in_service_max": CstrFamily(QuantityType.DIMENSIONLESS),
    "line_in_service_min": CstrFamily(QuantityType.DIMENSIONLESS),
    # flextool/engine/model/_dc_power_flow.py _eq_reference_angle — fixed-zero angle
    # at the reference node; RHS=0, skip per-row scaling.
    "dc_reference_angle_eq": CstrFamily(None),
    # flextool/engine/model/_n_1_security.py add_constraints (and the row rule on coarse steps)
    "n_1_rating_forward": CstrFamily(QuantityType.POWER),
    "n_1_rating_forward_coarse": CstrFamily(QuantityType.POWER),
    "n_1_rating_back": CstrFamily(QuantityType.POWER),
    "n_1_rating_back_coarse": CstrFamily(QuantityType.POWER),
    "n_1_injection_rating_forward": CstrFamily(QuantityType.POWER),
    "n_1_injection_rating_back": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_n_1_switched.py add_constraints
    "n_1_switched_in_service_forward": CstrFamily(QuantityType.POWER),
    "n_1_switched_in_service_back": CstrFamily(QuantityType.POWER),
    "n_1_switched_angle_max": CstrFamily(QuantityType.POWER),
    "n_1_switched_angle_min": CstrFamily(QuantityType.POWER),
    "n_1_area_balance": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_n_1_injection.py add_constraints
    "n_1_deployment_limit": CstrFamily(QuantityType.POWER),
    "n_1_replacement": CstrFamily(QuantityType.POWER),
    "n_1_replaced_upper": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_free_capacity.py add_constraints
    "reserve_free_capacity": CstrFamily(QuantityType.POWER),

    # ── Reserve.
    # flextool/engine/model/_reserve.py add_constraints
    "reserveBalance_timeseries_eq": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_reserve.py add_constraints
    "reserveBalance_dynamic_eq": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_reserve.py add_constraints (reserveBalance_up_n_1_eq / _down_n_1_eq)
    "reserveBalance_up_n_1_eq": CstrFamily(QuantityType.POWER),
    "reserveBalance_down_n_1_eq": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_reserve.py add_constraints (reserve_failure_{share,full}_{up,down}, reserve_failure_any_online)
    "reserve_failure_share_up": CstrFamily(QuantityType.POWER),
    "reserve_failure_share_down": CstrFamily(QuantityType.POWER),
    "reserve_failure_any_online": CstrFamily(QuantityType.DIMENSIONLESS),
    "reserve_failure_full_up": CstrFamily(QuantityType.POWER),
    "reserve_failure_full_down": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_reserve.py add_constraints.  RHS 0, but typed POWER so its
    # v_reserve · unitsize entries bucket as POWER like in the n-1 rows.
    "reserve_total_upper": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_reserve.py add_constraints (reserve_process_upward / _downward)
    "reserve_process_upward": CstrFamily(QuantityType.POWER),
    "reserve_process_downward": CstrFamily(QuantityType.POWER),
    # Connection reserve by its net position, in units of unitsize like maxFlow
    # (flextool/engine/model/_reserve_connection.py _add_connection_reserve_constraints).  Registered explicitly (the
    # suffixed online / exact names too): no prefix of another family may resolve them silently.
    "connection_reserve_up": CstrFamily(QuantityType.DIMENSIONLESS),
    "connection_reserve_down": CstrFamily(QuantityType.DIMENSIONLESS),
    "connection_reserve_up_online": CstrFamily(QuantityType.DIMENSIONLESS),
    "connection_reserve_down_online": CstrFamily(QuantityType.DIMENSIONLESS),
    "connection_reserve_up_exact": CstrFamily(QuantityType.DIMENSIONLESS),
    "connection_reserve_down_exact": CstrFamily(QuantityType.DIMENSIONLESS),
    # Storage energy-adequacy coupling for reserve_duration (#322).  Both
    # framed in MWh: v_state·unitsize (± E) vs a stored-energy bound.
    # flextool/engine/model/_reserve.py _add_storage_energy_constraints
    "reserve_storage_up_floor": CstrFamily(QuantityType.ENERGY),
    "reserve_storage_down_headroom": CstrFamily(QuantityType.ENERGY),
    # Coarse reserve providers, averaged over each coarse step — flextool/engine/model/_coarse_flows.py add_cstr
    # (f"{name}_coarse"; the storage rows by the row rule).  Explicit: the fine-family prefixes would otherwise
    # resolve them silently.
    "reserve_process_upward_coarse": CstrFamily(QuantityType.POWER),
    "reserve_process_downward_coarse": CstrFamily(QuantityType.POWER),
    **{f"connection_reserve_{ud}{sfx}_coarse": CstrFamily(QuantityType.DIMENSIONLESS)
       for ud in ("up", "down") for sfx in ("", "_online_linear", "_online_integer", "_exact")},
    "reserve_storage_up_floor_coarse": CstrFamily(QuantityType.ENERGY),
    "reserve_storage_down_headroom_coarse": CstrFamily(QuantityType.ENERGY),

    # ── Group slack constraints.
    # flextool/engine/model/_group_slack.py _eq_capacity_margin
    "capacityMargin": CstrFamily(QuantityType.POWER),
    # flextool/engine/model/_group_slack.py _eq_slack_energy
    "capacityMargin_slack_energy": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/_group_slack.py _eq_inertia
    "inertia_constraint": CstrFamily(QuantityType.INERTIA),
    # flextool/engine/model/_group_slack.py _eq_non_sync
    "non_sync_constraint": CstrFamily(QuantityType.POWER),
    # The row rule on coarse steps — _coarse_flows.add_row_rule_cstr (f"{name}_coarse").
    "capacityMargin_coarse": CstrFamily(QuantityType.POWER),
    "inertia_constraint_coarse": CstrFamily(QuantityType.INERTIA),
    "non_sync_constraint_coarse": CstrFamily(QuantityType.POWER),

    # ── Commodity ladder.  ENERGY (MWh).
    # flextool/engine/model/_commodity_ladder.py _eq_ladder_balance
    "commodity_ladder_balance": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/_commodity_ladder.py _eq_tier_cap_annual
    "ladder_tier_cap_annual_roll": CstrFamily(QuantityType.ENERGY),
    # flextool/engine/model/_commodity_ladder.py _eq_tier_cap_cumulative
    "ladder_tier_cap_cumulative_roll": CstrFamily(QuantityType.ENERGY),
    # Q16 (#58) per-path row: _eq_tier_cap_cumulative passes the constraint name as a variable
    # (legacy vs "_path"), so the literal-grep test cannot see it.  Registered EXACTLY, same reason
    # as the entity/group total-cap _path families.
    "ladder_tier_cap_cumulative_roll_path": CstrFamily(QuantityType.ENERGY),

    # ── Non-anticipativity (cross-branch equality).  RHS = 0; skip.
    # flextool/engine/model/_non_anticipativity.py:add_dispatch_constraints
    "non_anticipativity_storage_use": CstrFamily(None),
    # The row rule on coarse steps (a node whose processes are all coarse) — _coarse_flows.add_row_rule_cstr.
    "non_anticipativity_storage_use_coarse": CstrFamily(None),
    "non_anticipativity_storage_state_first": CstrFamily(None),
    "non_anticipativity_rp_block_start": CstrFamily(None),
    "non_anticipativity_online_integer": CstrFamily(None),
    "non_anticipativity_online_linear": CstrFamily(None),
    "non_anticipativity_reserve": CstrFamily(None),
    # The flows a roll of a stochastic planning stage of a market design fixes (role market).
    "non_anticipativity_flow": CstrFamily(None),

    # ── Investment non-anticipativity (cross-branch invest/divest
    # equality). RHS = 0; skip per-row.
    # flextool/engine/model/_non_anticipativity.py:add_invest_constraints
    "non_anticipativity_invest_p": CstrFamily(None),
    "non_anticipativity_invest_n": CstrFamily(None),
    "non_anticipativity_divest_p": CstrFamily(None),
    "non_anticipativity_divest_n": CstrFamily(None),
    # flextool/engine/model/_retire_built.py add_non_anticipativity (RHS = 0)
    "non_anticipativity_divest_built_p": CstrFamily(None),
    "non_anticipativity_divest_built_n": CstrFamily(None),
    # flextool/engine/model/_extend.py add_non_anticipativity (RHS = 0)
    "non_anticipativity_extend_p": CstrFamily(None),
    "non_anticipativity_extend_n": CstrFamily(None),

    # ── Profile constraints (per timestep).
    # Node profiles emit in model._eq_state_profiles with names
    # ``profile_state_upper_limit`` / ``_lower_limit`` / ``_fixed``;
    # process profiles in model._eq_profiles with ``profile_flow_*``.  Per
    # the autoscaler handoff, profile state is POWER for unit /
    # connection, ENERGY for node.  Node-side rows go through one
    # call site (``_eq_state_profiles``) so we register the names
    # here without a member_class_resolver — they are exclusively
    # ENERGY-typed.  Process-side ``profile_flow_*`` rows are POWER.
    "profile_state_upper_limit": CstrFamily(QuantityType.ENERGY),
    "profile_state_lower_limit": CstrFamily(QuantityType.ENERGY),
    "profile_state_fixed": CstrFamily(QuantityType.ENERGY),
    "profile_flow_upper_limit": CstrFamily(QuantityType.POWER),
    "profile_flow_lower_limit": CstrFamily(QuantityType.POWER),
    "profile_flow_fixed": CstrFamily(QuantityType.POWER),
    # Coarse processes, averaged over each coarse step — flextool/engine/model/_coarse_flows.py add_cstr.
    "profile_flow_upper_limit_coarse": CstrFamily(QuantityType.POWER),
    "profile_flow_lower_limit_coarse": CstrFamily(QuantityType.POWER),
    "profile_flow_fixed_coarse": CstrFamily(QuantityType.POWER),
    # A built-in storage's net reserve within its charge or discharge profile — core/_profiles.py.
    "profile_flow_upper_limit_reserve": CstrFamily(QuantityType.POWER),
    "profile_flow_lower_limit_reserve": CstrFamily(QuantityType.POWER),
    "profile_flow_upper_limit_reserve_coarse": CstrFamily(QuantityType.POWER),
    "profile_flow_lower_limit_reserve_coarse": CstrFamily(QuantityType.POWER),
    **{f"profile_flow_lower_limit_reserve_online_{kind}{coarse}": CstrFamily(QuantityType.POWER)
       for kind in ("linear", "integer") for coarse in ("", "_coarse")},
    **{f"storage_profiles_reserve_{ud}{coarse}": CstrFamily(QuantityType.POWER)
       for ud in ("up", "down") for coarse in ("", "_coarse")},
    **{f"unit_profiles_reserve_{change}{coarse}": CstrFamily(QuantityType.POWER)
       for change in ("more", "less") for coarse in ("", "_coarse")},
    # The deviation rows of the profile compliance fees — core/_profile_fees.py add_constraints.
    **{f"profile_flow_fee_{side}{soft}{coarse}": CstrFamily(QuantityType.POWER)
       for side in ("above", "below") for soft in ("", "_soft") for coarse in ("", "_coarse")},
    **{f"profile_state_fee_{side}{soft}": CstrFamily(QuantityType.ENERGY)
       for side in ("above", "below") for soft in ("", "_soft")},

}


def lookup_var(name: str) -> VarFamily:
    """Return the :class:`VarFamily` registered for ``name``.

    Raises :class:`KeyError` for any unregistered variable; Layer 2
    must refuse to silently treat unknown variables as DIMENSIONLESS,
    which would hide drift between this registry and the LP build.
    """
    return VARIABLE_FAMILIES[name]


def lookup_cstr(name: str) -> CstrFamily:
    """Return the :class:`CstrFamily` registered for ``name`` (the entry of :func:`resolve_cstr_key`).

    Raises :class:`KeyError` if no registration matches.
    """
    return CONSTRAINT_FAMILIES[resolve_cstr_key(name)]


def resolve_cstr_key(name: str) -> str:
    """Return the ``CONSTRAINT_FAMILIES`` key that the constraint name ``name`` resolves to.

    Exact match wins.  Otherwise we strip a trailing ``_linear``,
    ``_integer``, ``_p``, ``_n`` suffix and retry (covers
    ``maxOnline_linear`` → ``maxOnline``, ``maxInvest_entity_total_n``
    is already exact, ``minInvest_entity_total_p`` →
    ``minInvest_entity_total``).  Suffix stripping is conservative:
    only the known UC and member-class suffixes are removed.

    Raises :class:`KeyError` if no registration matches.
    """
    if name in CONSTRAINT_FAMILIES:
        return name
    # Strip UC suffixes first.
    for sfx in ("_linear", "_integer"):
        if name.endswith(sfx):
            base = name[: -len(sfx)]
            if base in CONSTRAINT_FAMILIES:
                return base
    # Then member-class suffix (_p / _n).  This is the prefix that
    # member_class_resolver entries cover.  We only strip when the
    # *unsuffixed* name matches an entry whose resolver is set, so a
    # row that happens to end with ``_p`` but is registered with an
    # explicit suffix (e.g. ``maxInvest_entity_period_p``) stays on
    # the exact-match path.
    for sfx in ("_p", "_n"):
        if name.endswith(sfx):
            base = name[: -len(sfx)]
            if (base in CONSTRAINT_FAMILIES
                    and CONSTRAINT_FAMILIES[base].member_class_resolver):
                return base
    # Prefix dispatch (the contract documented in this module's header and
    # in test_registry_coverage): a registry key ``K`` matches a dynamic
    # constraint name when ``name.startswith(K + "_")``.  This is what the
    # ``"ramp"`` entry relies on — the ramp family
    # (``ramp_{side}_{dir}_constraint``, model._eq_ramp) carries middle and
    # suffix tokens (``_sink_up_constraint``) that neither the exact-match
    # nor the UC / member-class suffix-strip paths above can resolve.
    # Longest matching key wins so a more specific registration is never
    # shadowed by a shorter prefix.  Runs last, after exact + suffix-strip,
    # so it can only resolve names those paths leave unresolved — never
    # change an existing resolution.
    prefix_match: Optional[str] = None
    for key in CONSTRAINT_FAMILIES:
        if name.startswith(key + "_") and (
                prefix_match is None or len(key) > len(prefix_match)):
            prefix_match = key
    if prefix_match is not None:
        return prefix_match
    raise KeyError(name)


def resolve_cstr_rhs_type(name: str) -> Optional[QuantityType]:
    """Final per-name rhs_type after suffix resolution.

    For ``member_class_resolver="group_capacity"`` families, the
    constraint name's ``_p`` / ``_n`` suffix selects POWER vs ENERGY
    (via :func:`resolve_group_capacity_type`).  Returns ``None`` for
    families that opt out of per-row scaling.
    """
    fam = lookup_cstr(name)
    if fam.member_class_resolver == "group_capacity":
        if name.endswith("_p"):
            return QuantityType.POWER
        if name.endswith("_n"):
            return QuantityType.ENERGY
        # Unsuffixed (shouldn't happen for group-capacity registered
        # entries) — fall through.  Surface as KeyError so we don't
        # silently misclassify.
        raise KeyError(
            f"{name!r}: group_capacity resolver requires _p / _n suffix"
        )
    return fam.rhs_type


__all__ = [
    "VarFamily",
    "CstrFamily",
    "VARIABLE_FAMILIES",
    "CONSTRAINT_FAMILIES",
    "lookup_var",
    "lookup_cstr",
    "resolve_cstr_key",
    "resolve_cstr_rhs_type",
]
