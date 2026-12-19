"""The Direct Param passes: :func:`apply_direct_params_a` (dt-independent), :func:`apply_direct_params_b`
(dt-dependent) and :func:`apply_direct_params` (both).

Part of :mod:`flextool.engine.preprocess.params._direct` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from flextool.engine.input._limit_coverage import without_no_limit_rows, PeriodNeed
from flextool.engine.preprocess.emit._leaf_sets import _CO2_MAX_TOTAL_METHOD
from flextool.engine.preprocess.params._existing import _construction_lag_configured
from flextool.engine.preprocess.params._projection import p_ramp_cost_arc_from_source
from flextool.engine.preprocess.params._direct._common import _periods_of, _filter_param_by_periods
from flextool.engine.preprocess.params._direct._constraints import (
    p_constraint_constant_from_source,
    apply_constraint_no_limit,
    apply_constraint_fees,
    constraint_period_total_from_source,
    check_period_total_state_terms,
    _node_constraint_coef,
    _process_constraint_coef,
)
from flextool.engine.preprocess.params._direct._entities import (
    p_state_self_discharge_from_source,
    p_state_start_from_source,
    _storage_behaviour_notices,
    p_state_end_from_source,
    p_connection_susceptance_from_source,
    p_node_availability_from_source,
    p_storage_state_reference_value_from_source,
)
from flextool.engine.preprocess.params._direct._groups import (
    pdGroup_capacity_margin_from_source,
    pdGroup_capacity_margin_relative_from_source,
    pdGroup_penalty_capacity_margin_from_source,
    pdtGroup_inertia_limit_from_source,
    pdGroup_penalty_inertia_from_source,
    pdtGroup_non_synchronous_limit_from_source,
    check_energy_margin_adder_shape,
    pdGroup_penalty_non_synchronous_from_source,
    pd_max_cumulative_flow_from_source,
    pd_min_cumulative_flow_from_source,
    p_group_max_cumulative_flow_from_source,
    p_group_min_cumulative_flow_from_source,
    pdt_max_instant_flow_from_source,
    pdt_min_instant_flow_from_source,
    apply_flowgroup_fees,
)
from flextool.engine.preprocess.params._direct._invest import (
    _e_total_param,
    p_group_invest_max_period_from_source,
    p_group_invest_min_period_from_source,
    p_group_retire_max_period_from_source,
    p_group_retire_min_period_from_source,
    p_group_invest_max_total_from_source,
    p_group_invest_min_total_from_source,
    p_group_retire_max_total_from_source,
    p_group_retire_min_total_from_source,
    pd_group_cumulative_max_capacity_from_source,
    pd_group_cumulative_min_capacity_from_source,
    ed_invest_max_period_from_source,
    ed_divest_max_period_from_source,
    ed_invest_min_period_from_source,
    ed_divest_min_period_from_source,
    ed_cumulative_max_capacity_from_source,
    ed_cumulative_min_capacity_from_source,
    _with_label_steps,
    _invest_period_need,
)
from flextool.engine.preprocess.params._direct._process import (
    p_ramp_speed_up_sink_from_source,
    p_ramp_speed_down_sink_from_source,
    p_ramp_speed_up_source_from_source,
    p_ramp_speed_down_source_from_source,
    p_process_sink_min_capacity_coef_from_source,
    p_process_sink_max_capacity_coef_from_source,
    p_process_source_input_share_max_from_source,
    p_process_source_input_share_min_from_source,
    p_process_sink_inertia_constant_from_source,
    p_process_source_inertia_constant_from_source,
    p_startup_cost_from_source,
    p_pdt_varCost_source_from_source,
    p_pdt_varCost_sink_from_source,
    p_pdt_varCost_process_from_source,
    apply_varcost_params,
    p_process_availability_from_source,
)
from flextool.engine.preprocess.params._direct._reserves import (
    pdtReserve_upDown_group_reservation_from_source,
    p_reserve_upDown_group_penalty_reserve_from_source,
    p_reserve_upDown_group_reserve_duration_from_source,
    p_reserve_upDown_group_increase_reserve_ratio_from_source,
    p_process_reserve_upDown_node_reliability_from_source,
    p_process_reserve_upDown_node_max_share_from_source,
    p_process_reserve_upDown_node_large_failure_ratio_value_from_source,
    p_process_reserve_upDown_node_increase_reserve_ratio_value_from_source,
)
from flextool.engine.preprocess.params._direct._commodity_co2 import (
    p_co2_content_from_source,
    p_commodity_unitsize_from_source,
    p_co2_price_from_source,
    p_co2_max_period_from_source,
    require_co2_cap_values,
    p_commodity_price_from_source,
    _ladder_split,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


def apply_direct_params_a(source: "InputSource",
                            flex_data: object) -> None:
    """Pass 1a of Direct Params — the dt-independent assignments.

    Δ.28 — split from the legacy single-pass ``apply_direct_params``
    so the dispatcher can run :func:`apply_derived_a` (which populates
    ``flex_data.dt``) BEFORE the broadcast-needing assignments in
    :func:`apply_direct_params_b` execute.  See module docstring on the
    bug Δ.28 fixes (fast path's ``flex_data.dt`` is empty when
    ``apply_direct_params`` runs, so scalar / 1d_map[period] /
    1d_map[time] values authored on the source can't broadcast across
    the active solve's ``(d, t)`` axis and the Param ends up empty —
    e.g. ``p_commodity_price`` on ``work_lh2_three_region`` was empty
    on the fast path even though Spine carries a scalar 30 for coal).

    The slow path still calls these passes in sequence and the legacy
    behaviour is preserved exactly — slow-path ``flex_data.dt`` is
    already populated from CSVs by ``_load_*`` before
    ``_apply_db_overrides`` runs, so pass-1a / pass-1b ordering is a
    no-op there.

    This pass writes:
        * §5.2.1 scalar Params (``p_co2_content`` etc.).
        * §5.2.3 relationship 1d_map (constraint coefficients).
        * §5.2.1 invest/divest total caps.
        * §1.16 second-wave scalars.

    All of these consume ``source`` only — no ``flex_data.dt``
    dependency.

    Δ.12b — assignment is unconditional for the scalar / 1d_map and
    relationship-1d_map helpers (these read the source unchanged and
    return None only when no upstream row exists, which is a
    legitimate "feature inactive" outcome).
    """
    # ─── §5.2.1 scalar Params with FlexData fields — Δ.12b unconditional
    flex_data.p_co2_content = p_co2_content_from_source(source)

    # ─── §5.2.3 relationship 1d_map (constraint coefficients) ───────────
    flex_data.p_node_constraint_invested_capacity_coeff = (
        _node_constraint_coef(source, "constraint_invested_capacity_coeff"))
    flex_data.p_process_constraint_invested_capacity_coeff = (
        _process_constraint_coef(source, "constraint_invested_capacity_coeff"))
    flex_data.p_node_constraint_state_coeff = (
        _node_constraint_coef(source, "constraint_state_coeff"))
    # constraint_period_method period_total: (cn,) set; a state coefficient on such a constraint is an error.
    flex_data.constraint_period_total = constraint_period_total_from_source(source)
    check_period_total_state_terms(flex_data.constraint_period_total, flex_data.p_node_constraint_state_coeff)
    flex_data.p_node_constraint_prebuilt_capacity_coeff = (
        _node_constraint_coef(source,
                              "constraint_cumulative_pre_built_capacity_coeff"))
    flex_data.p_process_constraint_prebuilt_capacity_coeff = (
        _process_constraint_coef(source,
                                 "constraint_cumulative_pre_built_capacity_coeff"))
    for kind in ("capacity", "retired_capacity", "in_construction_capacity"):
        setattr(flex_data, f"p_node_constraint_{kind}_coeff",
                _node_constraint_coef(source, f"constraint_{kind}_coeff"))
        setattr(flex_data, f"p_process_constraint_{kind}_coeff",
                _process_constraint_coef(source, f"constraint_{kind}_coeff"))
    # Units online (count of unitsize) — constant per (p, cn); no (d,t) axis.
    flex_data.p_process_constraint_online_coeff = (
        _process_constraint_coef(source, "constraint_online_coeff"))

    # ─── §5.2.1 invest/divest total caps (entity-unioned) ───────────────
    # Max variants: keyed on entityInvest (resp. entityDivest), one row
    # per entity with value defaulting to 0 — mirrors
    # ``entity_total_caps.py:_compute_entity_total`` and
    # the former ``_e_total_param`` of the flex_data loaders.
    flex_data.e_invest_max_total = _e_total_param(
        source, "invest_max_total", kind="invest")
    flex_data.e_divest_max_total = _e_total_param(
        source, "retire_max_total", kind="divest")
    # Min variants: CSV path filters out zero rows (the former ``_read_e_param``)
    # — None when no entity has an explicit non-zero min cap.
    flex_data.e_invest_min_total = _e_total_param(
        source, "invest_min_total", kind="invest", filter_zero=True)
    flex_data.e_divest_min_total = _e_total_param(
        source, "retire_min_total", kind="divest", filter_zero=True)

    # ─── Δ.4 second wave — node scalars (storage feature) ───────────────
    flex_data.p_state_start = p_state_start_from_source(source)
    flex_data.p_state_end = p_state_end_from_source(source)
    _storage_behaviour_notices(source, flex_data)

    # ─── Δ.4 second wave — process scalars (online / UC feature) ────────
    # ``p_min_load`` is produced authoritatively as a shape-correct
    # (p, d, t) Param by ``_derived.apply_derived_b`` (via
    # ``p_min_load_pdt_from_source``), so a period/time Map isn't summed in
    # the minFlow_minload constraint.  The synthetic / rolling sub-solve
    # early-return in ``flex_data/_db_overrides.py`` re-wires it (passes 3-10 are skipped
    # there).  See ``specs/fix_map_reading.md`` §5.  It is the floor's field
    # only (no unit authoring min_load leaves it None; the online feature does
    # not need it).  NB: ``p_min_load`` is a
    # per-unit floor — the ``minFlow_minload`` constraint (``model/core/``) sums
    # flow over all of a unit's outputs — and the (p, d, t) shape lets that
    # per-unit floor vary over time; the two compose.
    # Per-output ``capacity_min_coeff`` — the optional per-output floor of
    # multi-output units (minFlow_output_floor).  Assigned in pass 1a so it is
    # present on the synthetic / rolling
    # sub-solve path too (passes 3-10 are skipped there).
    flex_data.p_process_sink_min_capacity_coef = (
        p_process_sink_min_capacity_coef_from_source(source))
    # Per-edge capacity factors (output capacity_max_coeff, input
    # input_share_max) — scale the ramp limits.  Pass 1a for the same
    # reason as the min coefficient.
    flex_data.p_process_sink_max_capacity_coef = (
        p_process_sink_max_capacity_coef_from_source(source))
    flex_data.p_process_source_input_share_max = (
        p_process_source_input_share_max_from_source(source))
    # input_share_min — the minInputShare mixing minimum.  Pass 1a so the
    # rolling / synthetic sub-solve path carries it too.
    flex_data.p_process_source_input_share_min = (
        p_process_source_input_share_min_from_source(source))

    # ─── Δ.4 second wave — connection scalars (DC power flow feature) ───
    # Δ.16 — preserve the CSV-loaded value when the source has no rows.
    # Some fixtures (e.g. ``work_dc_power_flow`` / ``case14.sqlite``)
    # ship a pre-computed CSV but don't carry the parameter on the
    # ``connection`` class in the DB.
    _pcs_src = p_connection_susceptance_from_source(source)
    if _pcs_src is not None:
        flex_data.p_connection_susceptance = _pcs_src

    # ─── Δ.4 second wave — commodity scalars (price ladder feature) ─────
    flex_data.p_commodity_unitsize = p_commodity_unitsize_from_source(source)


def apply_direct_params_b(source: "InputSource",
                            flex_data: object,
                            *,
                            active_solve: str | None = None) -> None:
    """Pass 1b of Direct Params — the dt-dependent assignments.

    Δ.28 — runs AFTER :func:`apply_derived_a` populates
    ``flex_data.dt`` for the active solve.  Every helper here is a
    broadcast-needing Direct Param (scalar / 1d_map[period] /
    1d_map[time] values authored on the source need ``dt`` to fan out
    across the per-(d, t) axis).

    Helpers in this pass either:
        * consume ``period_filter=dt`` directly (scalar broadcast inside
          ``broadcast_to_period_time`` / ``broadcast_to_period`` /
          ``_entity_period_scalar`` / ``_entity_period_time_param``), or
        * pass ``dt`` to ``_filter_param_by_periods`` to restrict
          authored Map(period→…) values to the active periods.

    On the fast path ``apply_direct_params_a`` runs first (with empty
    ``dt``), then ``apply_derived_a`` populates ``dt`` from the source's
    timeset / period structure, then this pass runs — every broadcast
    helper sees a non-empty ``dt`` and produces the per-(d, t) frame.

    On the slow path ``flex_data.dt`` is already populated by ``_load_*``
    before ``_apply_db_overrides`` runs, so pass-A then pass-B is
    behaviourally equivalent to the legacy single pass.
    """
    # ─── Δ.4b — period filter (mirrors flextool's per-solve preprocessing) ─
    # Spine Map(period→…) parameters cover ALL declared periods, but the
    # CSV path's pd_group.csv / pdtNode.csv etc. is pre-filtered to the
    # active solve's periods via flextool's preprocessing.  We mirror by
    # restricting period-keyed Params to the active dt's periods.
    dt = getattr(flex_data, "dt", None)
    # Period-level investment limits also hold at a period label (the original name of a period that opens a
    # stochastic fan): it has no dispatch, so it is not in dt, but it carries the here-and-now investment.  Their
    # period filter is dt plus the steps the labels had before the expansion (the same periods and steps as the
    # forecast branches of the fan, so the period / timestep vocabulary of the shape resolver is unchanged).
    dt_invest = _with_label_steps(dt, getattr(flex_data, "label_steps", None))
    # Periods a period-map limit must cover (``require_period_coverage``; ``active_solve`` names the solve in
    # the error): the operational limits every period of dt (look-ahead periods included); the capacity margin
    # and the investment limits the solve's investment periods (period_invest, which already has the branch
    # periods) that their period filter keeps.  No check of the investment families when the solve has no
    # investment periods.  The per-period investment limits (invest_max/min_period) apply in the period an
    # investment starts to operate; with a construction lead time that is known only once the lead-time sets
    # are built, so a model with a lead time checks them there (:func:`require_invest_period_coverage`).
    need_dispatch = PeriodNeed(frozenset(_periods_of(dt)), "solve", active_solve)
    # A per-period existing capacity (a schedule) must give every period of the solve.
    from flextool.engine.preprocess.params._existing import check_existing_period_coverage
    check_existing_period_coverage(source, need_dispatch)
    need_invest = _invest_period_need(flex_data, dt, dt_invest, active_solve)
    need_margin = PeriodNeed(need_invest.periods & need_dispatch.periods, "invest", active_solve)
    need_online = None if _construction_lag_configured(source) else need_invest

    # ─── Δ.4b — group capacity_margin_absolute (period) and the inertia / nonSync limits (period + time) ─
    # Δ.12c-fix gap #3: pass ``dt`` as ``period_filter`` so the values restrict to the active solve's
    # periods (capacity_margin_absolute: (g, d)); the inertia / non-synchronous limits keep their authored dims
    # ⊆ (g, d, t) (broadcast_to_period_time).
    for fn, field, need in (
        (pdGroup_capacity_margin_from_source, "pdGroup_capacity_margin", need_margin),
        (pdGroup_capacity_margin_relative_from_source, "pdGroup_capacity_margin_relative", need_margin),
        (pdtGroup_inertia_limit_from_source, "pdtGroup_inertia_limit", need_dispatch),
        (pdtGroup_non_synchronous_limit_from_source,
            "pdtGroup_non_synchronous_limit", need_dispatch),
    ):
        setattr(flex_data, field,
                _filter_param_by_periods(fn(source, period_filter=dt, need_periods=need), dt))
    check_energy_margin_adder_shape(source, dt)
    for fn, field in (
        (pdGroup_penalty_capacity_margin_from_source,
            "pdGroup_penalty_capacity_margin"),
        (pdGroup_penalty_inertia_from_source, "pdGroup_penalty_inertia"),
        (pdGroup_penalty_non_synchronous_from_source,
            "pdGroup_penalty_non_synchronous"),
    ):
        setattr(flex_data, field,
                _filter_param_by_periods(fn(source, period_filter=dt), dt))

    # ─── Δ.4b — group 1d_map(period) (invest/divest/cumulative) ──────────
    # Δ.17c-Tier1 — helpers now accept ``period_filter`` (consumed by
    # ``resolve_param_shape`` for silent-default disambiguation and by
    # ``broadcast_to_period`` for the active-solve period restriction).
    for fn, field, need in (
        (p_group_invest_max_period_from_source, "p_group_invest_max_period", need_online),
        (p_group_invest_min_period_from_source, "p_group_invest_min_period", need_online),
        (p_group_retire_max_period_from_source, "p_group_retire_max_period", need_invest),
        (p_group_retire_min_period_from_source, "p_group_retire_min_period", need_invest),
        (pd_group_cumulative_max_capacity_from_source, "pd_group_cumulative_max_capacity", need_invest),
        (pd_group_cumulative_min_capacity_from_source, "pd_group_cumulative_min_capacity", need_invest),
    ):
        setattr(flex_data, field,
                _filter_param_by_periods(fn(source, period_filter=dt_invest, need_periods=need), dt_invest))
    # Cumulative flow limits are operational: dispatch periods only.
    for fn, field in (
        (pd_max_cumulative_flow_from_source, "pd_max_cumulative_flow"),
        (pd_min_cumulative_flow_from_source, "pd_min_cumulative_flow"),
    ):
        setattr(flex_data, field,
                _filter_param_by_periods(fn(source, period_filter=dt, need_periods=need_dispatch), dt))

    # User-constraint constant: scalar, or a period map over the dispatch periods (rows are (cn, d, t)).
    flex_data.p_constraint_constant = p_constraint_constant_from_source(source, period_filter=dt,
                                                                        active_solve=active_solve)
    apply_constraint_no_limit(source, flex_data)
    apply_constraint_fees(source, flex_data, dt)
    apply_flowgroup_fees(source, flex_data, dt)
    # The window flow limits and the window_total user constraints (lengths, limits, the per-window constant).
    from flextool.engine.preprocess.params._window_limits import apply_window_limits
    apply_window_limits(source, flex_data, dt, need_dispatch)
    from flextool.engine.preprocess.params._profile_fees import apply_profile_fees
    apply_profile_fees(source, flex_data, dt)
    from flextool.engine.preprocess.params._co2_fees import apply_co2_fees
    apply_co2_fees(source, flex_data, dt)

    # ─── Δ.4b — group scalar (no period) ─────────────────────────────────
    for fn, field in (
        (p_group_invest_max_total_from_source, "p_group_invest_max_total"),
        (p_group_invest_min_total_from_source, "p_group_invest_min_total"),
        (p_group_retire_max_total_from_source, "p_group_retire_max_total"),
        (p_group_retire_min_total_from_source, "p_group_retire_min_total"),
        (p_group_max_cumulative_flow_from_source, "p_group_max_cumulative_flow"),
        (p_group_min_cumulative_flow_from_source, "p_group_min_cumulative_flow"),
    ):
        setattr(flex_data, field, fn(source))

    # ─── Δ.4b — group Map(period→time) instant flow caps ─────────────────
    # Δ.12c-fix gap #1: helpers now broadcast scalar / 1d_map(time) /
    # 1d_map(period) shapes across the active solve's (d, t) axis when
    # ``period_filter=dt`` is supplied.  Conditional assignment retained
    # for fixtures with no Spine rows at all (helper returns None) where
    # the seed-side preprocessing produces an empty/zero-broadcast Param.
    v = _filter_param_by_periods(
        pdt_max_instant_flow_from_source(source, period_filter=dt, need_periods=need_dispatch), dt)
    if v is not None:
        flex_data.pdt_max_instant_flow = v
    v = _filter_param_by_periods(
        pdt_min_instant_flow_from_source(source, period_filter=dt, need_periods=need_dispatch), dt)
    if v is not None:
        flex_data.pdt_min_instant_flow = v

    # ─── Δ.4b — multi-class union 1d_map(period): invest / divest ────────
    # Δ.17c-Tier2 — helpers now accept ``period_filter`` (consumed by
    # ``resolve_param_shape`` for silent-default disambiguation and by
    # ``broadcast_to_period`` for the active-solve period restriction and
    # scalar-to-(e,d) cross-join).
    for fn, field, need in (
        (ed_invest_max_period_from_source, "ed_invest_max_period", need_online),
        (ed_divest_max_period_from_source, "ed_divest_max_period", need_invest),
        (ed_invest_min_period_from_source, "ed_invest_min_period", need_online),
        (ed_divest_min_period_from_source, "ed_divest_min_period", need_invest),
        (ed_cumulative_max_capacity_from_source, "ed_cumulative_max_capacity", need_invest),
        (ed_cumulative_min_capacity_from_source, "ed_cumulative_min_capacity", need_invest),
    ):
        setattr(flex_data, field,
                _filter_param_by_periods(fn(source, period_filter=dt_invest, need_periods=need), dt_invest))

    # ─── Δ.4b — relationship scalars (ramp + inertia, sink/source) ───────
    for fn, field in (
        (p_ramp_speed_up_sink_from_source, "p_ramp_speed_up_sink"),
        (p_ramp_speed_down_sink_from_source, "p_ramp_speed_down_sink"),
        (p_ramp_speed_up_source_from_source, "p_ramp_speed_up_source"),
        (p_ramp_speed_down_source_from_source, "p_ramp_speed_down_source"),
        # The ramp cost per arc (Σ of its sides with ramp_method ramp_cost / both), read by ramp_change_eq.
        (p_ramp_cost_arc_from_source, "p_ramp_cost_arc"),
        (p_process_sink_inertia_constant_from_source,
            "p_process_sink_inertia_constant"),
        (p_process_source_inertia_constant_from_source,
            "p_process_source_inertia_constant"),
    ):
        setattr(flex_data, field, fn(source))

    # ─── Δ.4b — UC: startup_cost (1d_map period) ─────────────────────────
    # Δ.12c-fix gap #3: ``_entity_period_scalar`` handles 1d_map(period)
    # AND scalar shapes when ``period_filter=dt`` is supplied.
    v = _filter_param_by_periods(
        p_startup_cost_from_source(source, period_filter=dt), dt)
    if v is not None:
        flex_data.p_startup_cost = v

    # ─── Δ.4b — storage Map(period→time) ─────────────────────────────────
    # Δ.12c-fix gap #1: helpers broadcast non-Map shapes via period_filter.
    v = _filter_param_by_periods(
        p_node_availability_from_source(source, period_filter=dt), dt)
    if v is not None:
        flex_data.p_node_availability = v
    v = _filter_param_by_periods(
        p_storage_state_reference_value_from_source(source, period_filter=dt),
        dt)
    if v is not None:
        flex_data.p_storage_state_reference_value = v
    # Self-discharge per (n, d, t) (scalar or period / time map); None when no node authors one.
    flex_data.p_state_self_discharge = _filter_param_by_periods(
        p_state_self_discharge_from_source(source, period_filter=dt), dt)
    # The window lengths of storage_balance_window (n, d) / (g, d) and the storages of those groups.
    from flextool.engine.preprocess.params._windows import apply_window_lengths
    apply_window_lengths(source, flex_data, dt)

    # ─── Δ.4b — CO2 (price + cap) ────────────────────────────────────────
    v = _filter_param_by_periods(
        p_co2_price_from_source(source, period_filter=dt), dt)
    if v is not None:
        flex_data.p_co2_price = v
    v = _filter_param_by_periods(
        p_co2_max_period_from_source(source, period_filter=dt, need_periods=need_dispatch), dt)
    if v is not None:
        flex_data.p_co2_max_period = v
        # A period with co2_max_period = inf has no cap: its (g, d) leaves the cap's row domain, so neither the
        # row nor the rolling carry of that period is built.
        capped = getattr(flex_data, "group_d_co2_capped", None)
        if capped is not None:
            flex_data.group_d_co2_capped = without_no_limit_rows(capped, v, "upper")
    # co2_max_total has no period axis (read from the emitted pdGroup slice); a total method without a value
    # would leave the group without its cap.
    require_co2_cap_values(source, "co2_max_total", _CO2_MAX_TOTAL_METHOD)

    # ─── Δ.4b — variable cost (Map period→time) ──────────────────────────
    # Δ.17c-Tier3 — the three per-side helpers below route through the resolver
    # cascade (resolve_param_shape + broadcast_to_period_time).  Each
    # accepts the active solve's (d, t) frame as ``period_filter`` so
    # SCALAR / MAP_PERIOD / MAP_TIME shapes broadcast up to (p, d, t).
    v = _filter_param_by_periods(
        p_pdt_varCost_source_from_source(source, period_filter=dt), dt)
    if v is not None:
        flex_data.p_pdt_varCost_source = v
    v = _filter_param_by_periods(
        p_pdt_varCost_sink_from_source(source, period_filter=dt), dt)
    if v is not None:
        flex_data.p_pdt_varCost_sink = v
    v = _filter_param_by_periods(
        p_pdt_varCost_process_from_source(source, period_filter=dt), dt)
    if v is not None:
        flex_data.p_pdt_varCost_process = v
    # The four index sets and p_pssdt_varCost the objective's variable-cost terms join on (#74); the cost of a
    # one-variable connection is ignored (W-0590, once per solve).
    dropped = apply_varcost_params(flex_data)
    if dropped:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0590", dropped, solve=active_solve)

    # ─── Δ.4b — reserves ─────────────────────────────────────────────────
    # Δ.17c-Tier3 — pdtReserve_upDown_group_reservation routes through
    # the resolver cascade with a per-source-column rename dict (3-dim
    # relationship class).  The relationship-scalar reserves below
    # (penalty / reliability / max_share / failure-ratio /
    # increase-reserve-ratio) stay direct — they're SCALAR-only.
    v = _filter_param_by_periods(
        pdtReserve_upDown_group_reservation_from_source(
            source, period_filter=dt), dt)
    if v is not None:
        flex_data.pdtReserve_upDown_group_reservation = v
    flex_data.p_reserve_upDown_group_penalty_reserve = (
        p_reserve_upDown_group_penalty_reserve_from_source(source))
    flex_data.p_reserve_upDown_group_reserve_duration = (
        p_reserve_upDown_group_reserve_duration_from_source(source))
    flex_data.p_reserve_upDown_group_increase_reserve_ratio = (
        p_reserve_upDown_group_increase_reserve_ratio_from_source(source))
    flex_data.p_process_reserve_upDown_node_reliability = (
        p_process_reserve_upDown_node_reliability_from_source(source))
    flex_data.p_process_reserve_upDown_node_max_share = (
        p_process_reserve_upDown_node_max_share_from_source(source))
    flex_data.p_process_reserve_upDown_node_large_failure_ratio_value = (
        p_process_reserve_upDown_node_large_failure_ratio_value_from_source(source))
    flex_data.p_process_reserve_upDown_node_increase_reserve_ratio_value = (
        p_process_reserve_upDown_node_increase_reserve_ratio_value_from_source(source))

    # ``process_delayed__duration`` is produced together with the delay
    # weights by ``_derived.apply_delay_params`` (same td labels);
    # ``dtt__delay_duration`` by ``_derived.apply_delay_shifts`` at the end
    # of the load.

    # ─── Δ.4b — additional Map(period→time) on object classes ───────────
    # Δ.12c-fix gap #1: helpers broadcast non-Map shapes via period_filter.
    v = _filter_param_by_periods(
        p_process_availability_from_source(source, period_filter=dt), dt)
    if v is not None:
        flex_data.p_process_availability = v
    v = _filter_param_by_periods(
        p_commodity_price_from_source(source, period_filter=dt), dt)
    if v is not None:
        flex_data.p_commodity_price = v

    # ─── Δ.4b — commodity ladder split (price / quantity) ────────────────
    # _ladder_split returns (price, quantity) — both can be None.
    # The annual ladder is authored per period: a period label keeps its curve so that the forecast branch periods
    # inherit it (_commodity_ladder.inherit_branch_periods); the label itself buys nothing (no dispatch).
    p_ann_price, p_ann_qty = _ladder_split(source, "price_ladder_annual",
                                              period_filter=dt_invest)
    if p_ann_price is not None:
        flex_data.p_ladder_ann_price = _filter_param_by_periods(p_ann_price, dt_invest)
    if p_ann_qty is not None:
        flex_data.p_ladder_ann_quantity = _filter_param_by_periods(p_ann_qty, dt_invest)
    p_cum_price, p_cum_qty = _ladder_split(source, "price_ladder_cumulative",
                                              period_filter=None)
    if p_cum_price is not None:
        flex_data.p_ladder_cum_price = p_cum_price
    if p_cum_qty is not None:
        flex_data.p_ladder_cum_quantity = p_cum_qty


def apply_direct_params(source: "InputSource",
                          flex_data: object) -> None:
    """Apply the full Direct Param wave in two phases.

    Δ.28 — kept as a single back-compat entry point.  The dispatcher in
    :func:`flextool.engine.preprocess.flex_data._db_overrides._apply_db_overrides` does NOT
    call this function any more; it calls
    :func:`apply_direct_params_a` / :func:`apply_direct_params_b`
    around :func:`apply_derived_a` so the dt-dependent broadcasts in
    pass 1b see a populated ``flex_data.dt``.

    External callers that want the legacy single-pass behaviour (with
    pre-populated ``flex_data.dt``) keep this entry point.  In the slow
    path ``flex_data.dt`` is loaded by ``_load_*`` before this runs;
    in the fast path the dispatcher's two-phase ordering is the only
    correct sequence.
    """
    apply_direct_params_a(source, flex_data)
    apply_direct_params_b(source, flex_data)
