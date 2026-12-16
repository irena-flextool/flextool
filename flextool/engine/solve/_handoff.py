"""In-memory carrier of state passed between solves.

Home of the canonical :class:`SolveHandoff` dataclass — the typed
record of "what one solve produced that the next solve(s) consume".
Built post-solve by :func:`flextool.engine.preprocess.flex_data.build_handoff_from_solution`
directly from the polar_high ``Solution`` object; consumed by the next
sub-solve via the orchestrator's iteration-start translator
(:func:`_provider_translators.translate_handoff_to_provider`) which
fans each field into the Provider under a ``handoff/<field>`` key.

Phase 3 of ``specs/provider_consolidation.md`` retired the legacy
``capture_post_solve()`` disk-read constructor — the cascade was
already using ``build_handoff_from_solution`` exclusively; the
capture-from-disk function was dead code and has been removed,
together with the three carrier fields it was the only populator
for (``plan_timesteps``, ``ed_history_realized_first``,
``edd_history``).  Consumers of those fields already fell through
to Provider/CSV reads when the carrier was ``None`` (the universal
state in the cascade path).

Carrier schemas (each is the on-disk equivalent's columns, renamed
for in-memory uniformity — string keys + ``value`` for single-value
carriers, named metric columns for multi-value):

    realized_commission    [entity, period, commission_period, value]
    divest_cumulative      [entity, value]
    realized_cohort        [entity, cohort, kind, method, eol_method, period_decided, period_online, y_on, age,
                            y_life, y_end, y_first_life_end, y_eol, period_eol, a_cap, pay, n_pay,
                            r_loan, a_salv, nsv_eol, root, parent, size]
    realized_retire        [entity, cohort, period, value]
    roll_end_state         [node, value]
    roll_end_online        [process, value]
    roll_end_flow          [process, source, sink, period, step, duration, value]
    roll_end_step          [period, step, duration]  (+ end_rank, end_root, end_index, end_branch once routed)
    online_history         [process, period, step, startup, shutdown, duration, hours_to_end]
    fix_storage_quantity   [node, period, step, p_fix_storage_quantity]
    fix_storage_price      [node, period, step, p_fix_storage_price]
    fix_storage_usage      [node, period, step, p_fix_storage_usage]
    cumulative_co2         [group, period, value, represented]
    cumulative_commodity   [commodity, tier, period, p_ladder_cum_realized_mwh]
    cum_sim_hours          [period, p_ladder_cum_sim_hours]
    cumulative_flowgroup   [group, period, flow, hours, weight]
    window_start_state     [kind, entity, period, start, value]
    window_realized        [kind, entity, period, start, value, hours, limit]
    holding_history        [node, period, start, duration, q_in, q_out, baseline]

Phase 4.1a moved ``cumulative_commodity`` and ``cum_sim_hours`` to their
canonical column names (matching the ``solve_data/`` Provider key
schemas) so the iteration-start handoff translator can route the
frames straight through to ``handoff/cumulative_commodity`` /
``handoff/cum_sim_hours`` without a per-iteration rename.

(Δ.1 — ``periods_already_emitted`` was previously listed here; it
moved to ``_writer.OutputWriterState`` since it gates writer-
side emission and isn't a true solver-handoff carrier.)

The three ``fix_storage_*`` narrow carriers replaced the legacy
single wide ``fix_storage`` field (retired in Phase 4.1l).  Each
metric is independent, so a separate per-metric carrier matches the
producer/consumer reality without NULL-padding columns.

``realized_cohort`` / ``realized_retire`` carry the capacity a later solve starts from: each investment realized
by the run as a cohort (its start of operation and end of life placed once, by the deciding solve) and the
retirements per cohort; the existing capacity is the run's existing cohort with the user's ``existing`` of each
period (``_cohort_handoff.existing_capacity``).
"""
from __future__ import annotations

from dataclasses import dataclass

import polars as pl



@dataclass
class SolveHandoff:
    """Per-solve output → dependent-solve input carrier.

    Each field is a polars DataFrame in the schema documented in this
    module's docstring, or ``None`` when that carrier kind isn't active
    for this handoff.  Solves are identified by full solve name; the
    handoff represents the *output* of one solve becoming the *input*
    to its dependent (child / next-roll) solves.
    """

    # Realized investments with a construction lead time, chain-cumulative: decision period, the period the
    # capacity starts to operate in (found by the deciding solve on the run calendar) and the capacity
    # (post-unitsize): a later solve knows what comes online and what is in construction in its periods.
    # Producer: ``build_handoff_from_solution``.  Consumer: ``apply_existing_chain``
    # (``p_entity_carried_commission`` / ``p_entity_carried_in_construction``).  In-memory only.
    realized_commission: pl.DataFrame | None = None

    # Cumulative divested capacity per entity (scalar, not per-period).
    # Carries pre-existing decay forward across solves.
    # File equivalent: solve_data/p_entity_divested.csv.
    divest_cumulative: pl.DataFrame | None = None

    # The investments realized by this solve and the earlier solves of the run, one row per cohort (an investment
    # decision), chain-cumulative: the cohort's row of the cohort table of the solve that decided it (run years,
    # never recomputed: ``y_on`` / ``y_eol`` place it in a later solve's periods) and its ``size`` (MW, MWh for
    # storage).  Columns: ``_cohort_handoff.realized_cohort_schema``.  Producer: ``build_handoff_from_solution``
    # (``_cohort_handoff.realized_cohorts``).  Consumer: the later solves' existing capacity (emit
    # ``_chain_params.emit_existing_capacity``).  In-memory only.
    realized_cohort: pl.DataFrame | None = None

    # Capacity retired (post-unitsize) per cohort and realized, non-branch decision period, chain-cumulative
    # ``[entity, cohort, period, value]``: a later solve subtracts a retirement from the periods it still counts in
    # (from its decision period while the cohort is in service).  Producer / consumer as ``realized_cohort``.
    realized_retire: pl.DataFrame | None = None

    # End-of-roll storage state for ``bind_forward_only`` carry-over.
    # Producer: prior roll's v_state at its last (d, t).
    # Consumer: next roll's nodeBalance_eq first-timestep term.
    # File equivalent: solve_data/p_roll_continue_state.csv.
    roll_end_state: pl.DataFrame | None = None

    # Upward feedback carrier: nested dispatch sub-solve's realized
    # end-of-horizon v_state routed UPWARD to its parent storage
    # solve's next roll.  When a dispatch sub-solve completes, the
    # parent storage solve's next roll prefers this realized state
    # over its own previously-predicted state — closing the loop
    # between the lower-information storage plan and the higher-
    # information dispatch result.  Always-on for any storage→dispatch
    # nesting; no opt-in flag (per specs/feature_fixes.md §1).
    # Schema mirrors ``roll_end_state``: ``[node, value]``.
    # Producer: dispatch sub-solve's roll_end_state (copy at handoff
    # capture; no separate v_state extraction needed).
    # Consumer: parent storage's continuation-roll
    # ``p_roll_continue_state`` (preferred over sequential prior when
    # available).
    # No file equivalent (in-memory only).
    upward_roll_end_state: pl.DataFrame | None = None

    # End-of-roll committed online commitment for rolling unit-commitment
    # carry-over — the online analog of ``roll_end_state``.  Carries the
    # realized committed-jump-end ``v_online`` (unit-count space, NOT
    # ×unitsize) per online process so the next roll's ``online_change``
    # first-step row (``dt_online_carry``) sees the
    # prior roll's commitment as its predecessor instead of the free start
    # of a step without a carry.  Without it the roll's first step could
    # choose its units online freely, with no start-up even when the unit
    # was offline at the end of the previous roll.
    # Producer: prior roll's v_online_{linear,integer} at its last
    # realized (d, t).
    # Consumer: next roll's ``p_roll_continue_online`` overlay (applied at
    # the continuation roll's first step by ``_online.add_constraints``).
    # Schema: ``[process, value]``.  No file equivalent (in-memory only).
    roll_end_online: pl.DataFrame | None = None

    # End-of-roll flow for the ramp carry-in: v_flow (units of unitsize) of every ramp-limited arc at the
    # roll's last realized step, with that step and its duration.  The next roll's first step of a period
    # ramps from it when that step precedes it, adjacent, in the un-rolled solve (``_load_ramp_carry``).
    # Producer: ``flex_data._handoff_inputs._roll_end_flow``.  Consumer: next roll's ``p_roll_continue_flow`` /
    # ``dt_ramp_carry`` (``model.core._ramp._eq_ramp``).  In-memory only.
    # The carry is keyed on ``roll_end_step``: an override of ``roll_end_flow`` without ``roll_end_step`` is
    # ignored, and one whose step differs from ``roll_end_step`` raises (``params._ramp_links.ramp_roll_carry``).
    roll_end_flow: pl.DataFrame | None = None

    # The roll's last realized step in time (with its duration): the step the next roll's first step ramps
    # from (``_load_ramp_carry`` → ``dt_ramp_carry``, also read by the ramp output without ramp limits).
    # Producer: ``flex_data._handoff_inputs._last_realized_step``.  In-memory only.  The carry routing
    # (``solve._carry_routing.with_end_position``) adds where the step ends on the base timeline (``end_rank``,
    # ``end_root``, ``end_index``, ``end_branch``), so a solve with other step lengths continues it by position; an
    # override without those columns is matched by the step name only.
    roll_end_step: pl.DataFrame | None = None

    # The realized ``v_startup`` / ``v_shutdown`` per ``(process, period, step)`` that a minimum up / down time
    # still covers after this solve: the last realized step and its predecessors on the timeline (along
    # ``dt_ramp_link``), each with ``hours_to_end`` = hours from the start of the step to the end of the last
    # realized step, kept while ``hours_to_end <`` the process's authored max min-up/down time.  Inside a
    # forecasts-only fan the steps are those of the tied forecast.  The history this solve started from is extended
    # when the solve continued from it.  Consumer: the next solve's ``uptime_carry`` / ``downtime_carry``
    # (``_derived.online_mintime_carry_from_source``) at the steps that follow its ``dt_ramp_carry`` (the first steps
    # that continue from this solve's last realized step); ``period`` / ``step`` are for inspection only.  Routed
    # together with ``roll_end_step`` (solve._carry_routing); the consumer raises when the history does not end at
    # the carried step.  Schema: ``[process, period, step, startup, shutdown, duration, hours_to_end]``.
    # No file equivalent (in-memory only).
    online_history: pl.DataFrame | None = None

    # OC1 #1 sub-slice (b) — a separate_dispatch PARENT's committed v_online
    # over the JUMP (the whole realized window), pinned into the realized-
    # dispatch SIBLING so the sibling dispatches realized conditions under
    # the plan's commitment instead of re-deciding it from scratch.  Unlike
    # ``roll_end_online`` (a single jump-end scalar per process for the next
    # ROLL), this carries the FULL per-(process, period, step) committed
    # schedule for the sibling of the SAME solve.  Read from a FORECAST
    # branch (the NA-tied, well-defined value), NOT the degenerate weight-0
    # realized branch.  Unit-count space (NOT ×unitsize).  Only the processes
    # with startup_method linear_fix_in_uc or integer_fix_in_uc (the latter
    # also with relaxed integers): the units online of linear and integer
    # processes are not pinned, the realization re-decides them.
    # Producer: parent's committed v_online_linear / v_online_integer of the
    # process_online_fix_in_uc processes over the jump, rounded
    # (``flex_data.snap_carried_online``: integer columns to whole units,
    # continuous ones within the solve's feasibility tolerance of 0 to 0), as
    # are roll_end_online, online_history (whole-unit start-ups / shut-downs
    # together: ``round_whole_unit_events``) and the roll_end_flow of a unit
    # whose roll_end_online went to 0.
    # Consumer: sibling's ``p_fix_online`` overlay (``online_fix_eq``).
    # Schema: ``[process, period, step, value]``.  No file equivalent.
    fix_online: pl.DataFrame | None = None

    # Storage quota imposed by parent solve on child solve — narrow
    # per-metric carriers in canonical column schema.  The trio is
    # independent (parent may set quantity-only, price-only, or any
    # combination); each metric travels in its own field.
    # Producer: parent solve's v_state + cost duals.
    # Consumer: child's fix_storage_* constraints.
    # File equivalents: solve_data/fix_storage_{quantity,price,usage}.csv
    # Each schema: ``[node, period, step, p_fix_storage_<metric>]``.
    fix_storage_quantity: pl.DataFrame | None = None
    fix_storage_price: pl.DataFrame | None = None
    fix_storage_usage: pl.DataFrame | None = None

    # Running CO2 totals carried across rolls for cumulative-cap constraint.
    # File equivalent: solve_data/co2_cum_realized_tonnes.csv.  ``value`` is physical tonnes;
    # ``represented`` the same tonnes × years_represented / period_share of the realizing solve.
    cumulative_co2: pl.DataFrame | None = None

    # Running per-tier commodity consumption for cumulative ladder pricing.
    # File equivalent: solve_data/commodity_ladder_cumulative.csv (per-tier mwh).
    cumulative_commodity: pl.DataFrame | None = None

    # Running simulated-hour total per period.  Independent 1-D
    # carrier shared by ladder + CO2-cap constraints.
    # File equivalent: solve_data/ladder_cum_sim_hours.csv.
    cum_sim_hours: pl.DataFrame | None = None

    # Running realized net flow and hours per (flow group, period) for the max/min_cumulative_flow carry:
    # ``flow`` = Σ F·step_duration·timestep_weight and ``hours`` = Σ step_duration·timestep_weight over the realized
    # steps; ``weight`` years_represented / period_share of the latest solve that realized steps of the period.
    # Producer: ``preprocess/emit/_flowgroup_accumulators.py``.
    cumulative_flowgroup: pl.DataFrame | None = None

    # The state (MWh) at the start of the window that holds the last realized step, for every storage node (kind
    # ``node``) and storage group (kind ``group``, the summed state of its storages) with a storage_balance_window:
    # ``period`` the period (a branch period's: the period it branches from), ``start`` the window's start in hours
    # after the period start.  A later solve that starts inside that window ends it at this state.  Routed per entity
    # with the storage state (``solve._carry_routing.CarryRouter.window_start_state``).  Producer:
    # ``model/core/_storage_windows.window_start_handoff``.
    window_start_state: pl.DataFrame | None = None

    # The realised part of the window that holds the last realized step, for every flow group with a window flow
    # limit (kind ``max_window_flow`` / ``min_window_flow``) and user constraint with constraint_period_method
    # window_total (kind ``window_total``), when the window does not end there: ``period`` / ``start`` as
    # window_start_state, ``value`` the realised net flow (MWh) or the realised flow and online terms of the
    # constraint (its unit times hours), ``hours`` the realised hours of the window and ``limit`` the value at the
    # window's first step (MW, the constraint's constant; inf / -inf: no limit).  Routed per entity like
    # window_start_state (``CarryRouter.window_realized``).  Producer: ``model/_window_rows_handoff``.
    window_realized: pl.DataFrame | None = None
    # What entered (``q_in``) and left (``q_out``) the state of each storage node a max holding time acts on (its own
    # storage_max_advance_time / storage_max_delay_time or a group's) in the realised steps that end less than the
    # longest holding time before the end of the last realized step (and the carried rows of earlier solves still
    # inside it), MWh as at that end (decayed by the self-discharge since): ``period`` the base period, ``start`` /
    # ``duration`` the step's hours on the step clock.  A later solve adds the part of them inside each step's
    # holding window.  ``baseline``: the storage's baseline energy (MWh) in the period of the last realized step; a
    # later solve that starts in another period moves the state by the change of the baseline (the seam).  Routed per
    # node (``solve._carry_routing.CarryRouter.holding_history``).  Producer:
    # ``model/core/_storage_holding_handoff.holding_history_handoff``.
    holding_history: pl.DataFrame | None = None

    # The producing solve's ``reduce_unit_detail_method`` (``"none"`` when not reduced) and the processes it left
    # without online variables (every online process under ``online*``, those without a use under ``integers*``;
    # ``preprocess._reduce_detail.online_gone``).  Routed with the roll-forward carriers
    # (``solve._carry_routing.CarryRouter.step_carriers``): a solve that keeps online variables and continues from
    # this producer gets a ramp-carry flow without an online carry for those processes, and starts only their ramp
    # and commitment cold instead of raising (``preprocess._reduce_detail.cold_start_online_flow_carry``).  Not
    # carriers: not in ``_FIELDS``.
    unit_detail: str = "none"
    online_left_out: frozenset = frozenset()

    # A roll of a planning stage of a market design: the decisions its ``fixes`` select on every step of the roll,
    # ``{decision type: frame}`` (``solve._fix_ledger.stage_schedule``: units online, flows in MW).  The cascade
    # writes the part in the roll's delivery window to the fix ledger of the design (``_run_model``).  ``None`` for
    # every other solve.  Not a carrier: not in ``_FIELDS``.
    stage_schedule: dict | None = None

    # The storage level (MWh) each storage node's first step starts from: the carried state, the fix_start energy
    # (storage_state_start × capacity in service), the state of a cyclic node's wrap target, the free first state
    # of an open chain, or the start of a representative-period node's base-period chain.  ``[node, value]``.  Read by the cascade
    # (``solve._run_model``): the start of a rolling instance that its closing rolls return to, and the start a
    # nested lower level borrows from this solve.  Producer: ``build_handoff_from_solution``.  Not a carrier: not in
    # ``_FIELDS``.
    cycle_start_state: pl.DataFrame | None = None

    # The planned storage level (v_state × state_unitsize, MWh, the end of each step) of the nodes this solve hands a
    # nested fix to (any storage_nested_method), at every step of the solve: ``[node, period, step, value]``.
    # The start a nested lower level that first appears after this solve's first step borrows.  None for a
    # representative-period solve (its states are relative to each block: ``storage_level_plan`` instead).  Producer
    # and consumer as ``cycle_start_state``.  Not a carrier.
    storage_level: pl.DataFrame | None = None

    # The chronological level plan (MWh) of a representative-period solve, on the base timeline, for the
    # blended-weight storage nodes with a plan method (fix_quantity, follow_quantity) and the periods of its
    # plans_to_lower_solve_periods: ``[node, period, step, start, value]``; ``start`` true: the level at the start
    # of ``step`` (the period's first step: where its base-period chain starts), else at its end (the rebuilt level
    # of every base-period step the blocks cover).  Replaces fix_storage_quantity and storage_level of such a
    # solve, whose block states are relative to each block.  Producer: ``build_handoff_from_solution``
    # (``_handoff_storage._storage_level_plan``); consumer: ``solve._run_model._nested_storage`` (the target at each
    # horizon end of a lower solve, the start it borrows).  Not a carrier.
    storage_level_plan: pl.DataFrame | None = None

    # The CO2 plan of the groups with co2_max_nested_method cap_from_upper_level for the periods of this solve's
    # plans_to_lower_solve_periods: the cumulative tonnes from the start of the period to the end of each step
    # ``[group, period, step, value]`` (start 0), and the unused allowance ``[group, period, unused, carried, weight,
    # years]`` (a null period: the co2_max_total row).  Producer: ``build_handoff_from_solution``
    # (``_handoff_co2.co2_plan``); consumer: ``solve._run_model._nested_co2`` (the CO2 limits of each roll of a
    # solve this solve contains).  Not carriers.
    co2_plan: pl.DataFrame | None = None
    co2_plan_allowance: pl.DataFrame | None = None

    # The energy (MWh) each storage node with storage_nested_method follow_quantity ended this solve's horizon below
    # the upper solve's plan (vq_follow_quantity_short): ``[node, value]``.  Logged by the cascade
    # (``solve._run_model._nested_storage.log_plan_shortfall``).  Producer: ``build_handoff_from_solution``.  Not a
    # carrier.
    plan_shortfall: pl.DataFrame | None = None

    # The storage nodes of a representative-period solve without a plan method whose existing energy is at least
    # 168 h of their largest existing charge or discharge capacity: ``[node, hours]``.  The cascade names them once
    # per run (note W-0649) when a rolling solve runs below this solve.  Producer: ``build_handoff_from_solution``
    # (``_handoff_storage.long_duration_storages``).  Not a carrier.
    long_duration: pl.DataFrame | None = None

    # The level (MWh) each cyclic scope that starts in this solve starts from: every period of a bind_within_period
    # node, every timeblock of a bind_within_timeblock node (the state of its first step's wrap target) and every
    # period a rolling roll holds only in part of a bind_intraperiod_blocks node, keyed by the scope's first step:
    # ``[node, period, step, value]``.  Read by the cascade
    # (``solve._run_model._rolling_storage._anchor_cyclic_in_rolling``): the
    # level a later roll that continues the scope closes it to.  Producer and consumer as ``cycle_start_state``.
    # Not a carrier.
    scope_start_state: pl.DataFrame | None = None

    # The net energy (MWh) this solve drew in its realised steps from each storage node an upper-level solve caps by
    # fix_usage: ``[node, period, value]``.  The cascade sums it over the rolls of a solve instance, so that a roll's
    # cap is the upper solve's usage from the start of the period less what the earlier rolls used
    # (``solve._run_model._nested_storage._record_usage``, ``_nested_end_rows``).  Producer:
    # ``build_handoff_from_solution``.  Not a carrier.
    realised_storage_usage: pl.DataFrame | None = None

    _FIELDS = (
        "realized_commission", "divest_cumulative", "realized_cohort", "realized_retire",
        "roll_end_state", "upward_roll_end_state", "roll_end_online", "roll_end_flow",
        "roll_end_step", "online_history", "fix_online",
        "fix_storage_quantity", "fix_storage_price", "fix_storage_usage",
        "cumulative_co2", "cumulative_commodity", "cum_sim_hours", "cumulative_flowgroup", "window_start_state",
        "window_realized",
        "holding_history",
    )

    def is_empty(self) -> bool:
        """True when no carrier is populated."""
        return all(getattr(self, f) is None for f in self._FIELDS)


# Phase 4.1i — ``write_fix_storage_files_from_handoff`` was retired
# once all readers of ``solve_data/fix_storage_*`` migrated to the
# per-metric ``handoff/*`` Provider keys seeded by the
# iteration-start translator (Phases 4.1f–4.1h).  The wide → narrow
# CSV fan-out has no consumers.


__all__ = [
    "SolveHandoff",
]
