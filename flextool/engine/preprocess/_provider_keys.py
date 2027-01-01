"""Canonical Provider key constants.

Centralises the parent-qualified Provider keys
(``"solve_data/<basename>"``, ``"input/<basename>"``, etc.) used by
emit_* writers, cascade readers, and orchestration code.

Why this module exists
----------------------

Every frame lives
under exactly one Provider key — the parent-qualified form.  Stringly-
typed lookups (``provider.get("solve_data/active_timelines")``) are
typo-prone: a rename in one site without the other becomes a silent
``None`` return that the cascade tolerates by emitting an empty frame,
which then surfaces as wrong numbers downstream.

This module defines named Python constants for every key the cascade
emits or consumes.  Producers do ``provider.put(K.SOLVE_DATA_ACTIVE_TIMELINES, df)``;
consumers do ``provider.get(K.SOLVE_DATA_ACTIVE_TIMELINES)``.  IDE
rename / Find-Usages stays sound; a typo is a ``NameError`` at import
time, not a silent runtime miss.

Naming convention
-----------------

* The canonical form is **``"<parent>/<basename>"``** — no ``.csv``
  suffix.  A ``.csv`` suffix in key names would reinforce a misleading
  "this is a file" mental model, even though the Provider stores frames
  in memory and strips ``.csv`` at lookup time anyway.  ``snapshot_processed_inputs`` adds the ``.csv``
  suffix on disk dump.
* Constant names are uppercased, underscore-separated, prefixed with
  the parent: ``SOLVE_DATA_ACTIVE_TIMELINES``, ``INPUT_TIMELINE``,
  ``HANDOFF_REALIZED_COHORT``.
* Group constants by parent dir, then alphabetically within the group.
* New keys: add the constant here first, then use it from the call sites.

Coverage scope
--------------

This module currently covers the **cross-solve carrier set**, the
**handoff carriers** (the handoff translator), and other high-traffic keys
touched by orchestration and the ``_solve_context`` loaders.  The
single-use ``solve_data/*`` emit-and-forget keys (most of
``tests/engine/_flex_data_accumulator.expected_basenames()``) still appear as
inline string literals at their producer call sites — migrating them
to constants is a mechanical follow-up that can land in batches
without changing semantics.
"""
from __future__ import annotations


# The complete (un-rolled) solve's step_previous rows of the first step of each period of the current
# sub-solve (_run_model): the adjacency gate of the ramp carry-in.
SOLVE_DATA_ROLL_FIRST_STEP_LINK = "solve_data/roll_first_step_link"
SOLVE_DATA_P_ENTITY_PRE_EXISTING = "solve_data/p_entity_pre_existing"
# The fixes a roll of a market stage holds, read from the fix ledger of its design (solve._fix_ledger):
# units online [process, period, step, value] (p_fix_online) and flows in MW [process, source, sink, period, step,
# value] (p_fix_flow) and reserve awards in MW [process, reserve, upDown, node, period, step, value]
# (p_fix_reserve).  Put for every sub-solve of a run with a market design (empty when it holds none).
SOLVE_DATA_MARKET_FIX_ONLINE = "solve_data/market_fix_online"
SOLVE_DATA_MARKET_FIX_FLOW = "solve_data/market_fix_flow"
SOLVE_DATA_MARKET_FIX_RESERVE = "solve_data/market_fix_reserve"
# A roll of a stochastic planning stage: the label cells it ties and the decision types (with groups) its stage fixes
# (emit_market_ties; m4/spec.md).
SOLVE_DATA_MARKET_TIE_CELLS = "solve_data/market_tie_cells"
SOLVE_DATA_MARKET_TIES = "solve_data/market_ties"
# [period, step]: the realized steps of a roll of a market design's realization stage, where a reserve with
# realization_release_method release is released (reserve_released_dt); empty for any other sub-solve.
SOLVE_DATA_MARKET_RESERVE_RELEASE = "solve_data/market_reserve_release"
SOLVE_DATA_P_ENTITY_INVESTED = "solve_data/p_entity_invested"
# (period, whole) of a rolling_window sub-solve: whether the roll holds every step the complete solve has in the
# period (_run_model); header-only for a sub-solve that is not a roll.  The bind_intraperiod_blocks blocks of a
# period loop when the roll holds the whole period and chain forward otherwise.
SOLVE_DATA_ROLL_PERIOD_WHOLE = "solve_data/roll_period_whole"
# (period, value) the periods that the solves of the run split (two or more complete solves realize parts of them)
# and that this sub-solve's complete solve realizes a part of, with the hours the run realizes of each: the period's
# length (_realized_overlap.split_period_hours; read by emit/_period_calc and _derived/_time).  Where the solve has the
# weights of earlier solves (_step_weights.StepWeights.share), also a stochastic solve that only plans the period, with the
# solve's own weighted hours.  The forecasts of a period in the frame are in it too, with its length.  Header-only for a
# sub-solve without such a period (written for every sub-solve, the level Provider is shared).
SOLVE_DATA_SPLIT_PERIOD_HOURS = "solve_data/split_period_hours"
# (solve, period) the periods that each complete solve of the run holds, in the order of the solve, look-ahead included
# (_realized_overlap.run_solve_periods; read by _total_periods).  Written for every sub-solve.
SOLVE_DATA_RUN_SOLVE_PERIODS = "solve_data/run_solve_periods"
# (period, run, before, window, length, left, planned, realizes, again) the hours of every period of the run in this sub-solve
# (_period_reach.PeriodHours, from _realized_overlap.period_hours).  Written for every sub-solve; header-only in a run
# without a limit that reads it (a commodity bought on a cumulative price ladder).
SOLVE_DATA_PERIOD_HOURS = "solve_data/period_hours"
# (period, step) the steps of this sub-solve that neither it nor another roll of its solve realizes
# (_realized_overlap.look_ahead_steps); written as period_hours is.
SOLVE_DATA_LOOK_AHEAD_STEPS = "solve_data/look_ahead_steps"
# (period, step, hour, duration, calendar, piece_start, piece_end) where each step of the sub-solve lies in time, the
# base of the time windows (solve._run_model._step_clock; read by model/_windows.py).  Written for every sub-solve.
SOLVE_DATA_STEP_CLOCK = "solve_data/step_clock"
# (value) one Boolean row for a roll of a rolling_window solve: whether its horizon holds the last step of its solve
# instance (_carry_routing.reaches_solve_end; the time windows need every other roll to see the end of each window
# it realises a part of); header-only for a sub-solve that does not roll.
SOLVE_DATA_ROLL_CLOSES = "solve_data/roll_closes"
# (value) one Boolean row: whether the sub-solve's horizon holds the last step of the entire model (_run_model);
# fix_end / fix_start_end pin the end state there only.
SOLVE_DATA_STORAGE_SOLVE_AT_MODEL_END = "solve_data/storage_solve_at_model_end"
# (value) one Boolean row: whether the sub-solve is a representative-period solve whose base-period storage chain ends
# at the end of the model (it holds the model's last period, _run_model._rp_methods._rp_chain_reaches_model_end), or
# holds the
# model's last step; fix_end pins the chain end there (rp_inter_period_end_fix).
SOLVE_DATA_STORAGE_RP_CHAIN_AT_MODEL_END = "solve_data/storage_rp_chain_at_model_end"
# (value) the solve's representative_period_storage_window in hours: one Float64 row, none when not authored (the
# representative-period storage bounds take each block whole; model/core/_rp_storage.rp_block_steps).
SOLVE_DATA_RP_STORAGE_WINDOW = "solve_data/rp_storage_window"
# (node, kind, value) the horizon-end condition of the bind_within_solve storage nodes of a rolling_window roll
# that the cascade continues from a carried state (_run_model._rolling_storage._anchor_cyclic_in_rolling): kind
# ``anchor`` (end ≥
# the carried level, value MWh), ``close`` (end = the instance's start level, value MWh), ``anchor_share`` /
# ``close_share`` (end ≥ / = storage_state_start × capacity, value null) and ``wrap_end`` (the first roll's wrap
# pinned at storage_state_end); header-only when none.
SOLVE_DATA_STORAGE_ROLL_END = "solve_data/storage_roll_end"
# (period, step, upper_step) all-Utf8: a nested child's steps matched to its parent's steps (_run_model); read by
# the fix_quantity / fix_usage rows (FlexData dtt_timeline_matching) and by the fix_price reference-price derive.
SOLVE_DATA_TIMELINE_MATCHING_MAP = "solve_data/timeline_matching_map"
SOLVE_DATA_CO2_CUM_REALIZED_TONNES = "solve_data/co2_cum_realized_tonnes"
# (group, period, value, total, realized, above, rounding) the CO2 limit (tonnes) of each roll from the upper solve's plan
# (co2_max_nested_method cap_from_upper_level; _run_model._nested_co2): a row per capped (group, period) of co2_max_annual, and
# with total true a row per co2_max_cumulative (represented tonnes), period the one at whose end the total stands, realized the
# limit of what the solve realizes itself (at least what is left of the cap); above: the part of the plan above the cap, in
# the unit of the cap's fee ladder; rounding: what the solver's tolerance leaves open in the plan.  Header-only when none.
SOLVE_DATA_CO2_PLAN_QUOTA = "solve_data/co2_plan_quota"
SOLVE_DATA_LADDER_CUM_SIM_HOURS = "solve_data/ladder_cum_sim_hours"
SOLVE_DATA_LADDER_CUM_REALIZED_MWH = "solve_data/ladder_cum_realized_mwh"


# ---------------------------------------------------------------------------
# Frequently-referenced solve_data/ keys — touched by multiple cascade
# modules.  Add to this section as call sites accumulate.
# ---------------------------------------------------------------------------

SOLVE_DATA_ACTIVE_TIMELINES = "solve_data/active_timelines"
SOLVE_DATA_INVEST_PERIODS_OF_CURRENT_SOLVE = (
    "solve_data/invest_periods_of_current_solve"
)
SOLVE_DATA_PROCESS_SOURCE_TOSINK = "solve_data/process_source_toSink"
SOLVE_DATA_STOCHASTIC_INVEST_METHOD = "solve_data/stochastic_invest_method"


# ---------------------------------------------------------------------------
# RP-blended-weights keys — populated by ``_solve_writers._compute_rp_frames``
# (the six derived sets/params) plus the node-state RP subset (``_leaf_sets``)
# and the per-solve base-period set (``_per_solve``).  Consumed by the
# storage-binding-method machinery once the model-side wiring lands.
# ---------------------------------------------------------------------------

SOLVE_DATA_NODE_STATE_RP = "solve_data/nodeState_rp"
SOLVE_DATA_RP_BASE_CHAIN = "solve_data/rp_base_chain"
SOLVE_DATA_RP_BASE_FIRST = "solve_data/rp_base_first"
SOLVE_DATA_RP_BASE_LAST = "solve_data/rp_base_last"
SOLVE_DATA_RP_BASE_PERIOD_SET = "solve_data/rp_base_period_set"
SOLVE_DATA_RP_BASE_STEP = "solve_data/rp_base_step"
SOLVE_DATA_RP_BLOCK_FIRST = "solve_data/rp_block_first"
SOLVE_DATA_RP_BLOCK_START_LAST = "solve_data/rp_block_start_last"
SOLVE_DATA_RP_PERIOD_PREVIOUS = "solve_data/rp_period_previous"
SOLVE_DATA_RP_WEIGHTS = "solve_data/rp_weights"
# (period, time, weight) as ``timestep_weight``, but over the steps of the complete solve: the same in all its rolls.
# The inflow scaling sums the complete solve's inflow with it (_run_model._step_weights).
SOLVE_DATA_COMPLETE_TIMESTEP_WEIGHT = "solve_data/complete_timestep_weight"
# (period, time, hours) the weighted hours of the sub-solve's steps in the periods with unequal timeset_weights: what a step
# counts for in the share of its period (_run_model._step_weights; read by _period_reach.counted_hours).  Header-only
# without them.
SOLVE_DATA_STEP_HOURS = "solve_data/step_hours"


# ---------------------------------------------------------------------------
# input/ keys — populated by the DB-direct input writers and the
# input_derivation modules.  Subset listed; expand as call sites grow.
# ---------------------------------------------------------------------------

INPUT_COMMODITY_LADDER_ANNUAL = "input/commodity_ladder_annual"
INPUT_COMMODITY_LADDER_CUMULATIVE = "input/commodity_ladder_cumulative"
INPUT_CONNECTION_DC_POWER_FLOW = "input/connection_dc_power_flow"
INPUT_GROUP__CO2_METHOD = "input/group__co2_method"
INPUT_NODE_DC_POWER_FLOW = "input/node_dc_power_flow"
INPUT_NODE_REFERENCE_ANGLE = "input/node_reference_angle"
INPUT_NODE_REFERENCE_ORDER = "input/node_reference_order"
INPUT_P_CONNECTION_SUSCEPTANCE = "input/p_connection_susceptance"
INPUT_PERIODS_AVAILABLE = "input/periods_available"
INPUT_PROCESS_METHOD = "input/process_method"
INPUT_PROCESS_WHOLE_UNITS = "input/process_whole_units"


# ---------------------------------------------------------------------------
# handoff/ keys — populated by ``_provider_translators.translate_handoff_to_provider``
# at iteration start, from the previous sub-solve's ``SolveHandoff``.
# One key per consumed handoff field; empty header-only frame written
# when the corresponding handoff field is ``None`` (first sub-solve, or
# carrier not active for the previous solve).  Consumers should treat
# ``provider.get(K.HANDOFF_X).height == 0`` as the "no prior carrier"
# signal instead of checking the SolveHandoff object directly.
# ---------------------------------------------------------------------------

HANDOFF_REALIZED_COMMISSION = "handoff/realized_commission"
HANDOFF_DIVEST_CUMULATIVE = "handoff/divest_cumulative"
HANDOFF_REALIZED_COHORT = "handoff/realized_cohort"
HANDOFF_REALIZED_RETIRE = "handoff/realized_retire"
HANDOFF_ROLL_END_STATE = "handoff/roll_end_state"
HANDOFF_UPWARD_ROLL_END_STATE = "handoff/upward_roll_end_state"
HANDOFF_ROLL_END_ONLINE = "handoff/roll_end_online"
# The previous roll's v_flow of the ramp-limited arcs at its last realized step (ramp carry-in).
HANDOFF_ROLL_END_FLOW = "handoff/roll_end_flow"
# The previous roll's last realized step [period, step, duration] (ramp carry-in and ramp output).
HANDOFF_ROLL_END_STEP = "handoff/roll_end_step"
HANDOFF_ONLINE_HISTORY = "handoff/online_history"
HANDOFF_CUMULATIVE_CO2 = "handoff/cumulative_co2"
# The part of its represented tonnes that the earlier rolls of the reading solve instance realized (co2_max_cumulative).
HANDOFF_OWN_CO2 = "handoff/own_co2"
# What the solvers' tolerance leaves open in the realized tonnes (the rows of the CO2 caps count it as nothing).
HANDOFF_CO2_ROUNDING = "handoff/co2_rounding"
HANDOFF_CUMULATIVE_COMMODITY = "handoff/cumulative_commodity"
HANDOFF_CUM_SIM_HOURS = "handoff/cum_sim_hours"
# The realized net flow and hours of each flow group with a cumulative flow limit (max/min_cumulative_flow carry).
HANDOFF_CUMULATIVE_FLOWGROUP = "handoff/cumulative_flowgroup"
# The realized flow and online terms and hours of each period_total user constraint (its carry in partial rolls).
HANDOFF_CUMULATIVE_USER_CONSTRAINT = "handoff/cumulative_user_constraint"
# The state (MWh) at the start of each window that an earlier solve began (storage_balance_window carry).
HANDOFF_WINDOW_START_STATE = "handoff/window_start_state"
# The realised flow / terms and hours of each window an earlier solve began (window flow limits, window_total).
HANDOFF_WINDOW_REALIZED = "handoff/window_realized"
# What entered and left each holding-time storage in the realised steps of earlier solves (max holding time carry).
HANDOFF_HOLDING_HISTORY = "handoff/holding_history"
# The realized input flows of the delayed units before the solve's first step (the delay's inflow from earlier solves).
HANDOFF_DELAY_HISTORY = "handoff/delay_history"
HANDOFF_FIX_STORAGE_QUANTITY = "handoff/fix_storage_quantity"
HANDOFF_FIX_STORAGE_PRICE = "handoff/fix_storage_price"
HANDOFF_FIX_STORAGE_USAGE = "handoff/fix_storage_usage"

# produced_handoff/ keys — the solve's own SolveHandoff, written after the solve
# (``_provider_translators.translate_produced_handoff_to_provider``) beside the
# consumed ``handoff/*`` keys, which stay what the solve was built from.  Read by
# nothing in the cascade; the csv dump materialises them as
# ``produced_handoff/<field>.csv`` (e.g. the final cumulative totals of a roll).
PRODUCED_HANDOFF_PREFIX = "produced_handoff/"


def produced_handoff_key(handoff_key: str) -> str:
    """``handoff/<field>`` → ``produced_handoff/<field>``."""
    return PRODUCED_HANDOFF_PREFIX + handoff_key.split("/", 1)[1]


# ---------------------------------------------------------------------------
# override/ keys — parallel to handoff/* and populated by
# ``_provider_translators.translate_overrides_to_provider`` from an
# external overrides dict.
# When present, ``read_handoff_frame`` returns the override frame in
# preference to the natural handoff carrier, so existing consumers pick
# up overrides without code changes.  Each override key shadows the
# correspondingly-named ``HANDOFF_*`` key; only the existing handoff
# carriers are overridable.
# ---------------------------------------------------------------------------

OVERRIDE_DIVEST_CUMULATIVE = "override/divest_cumulative"
OVERRIDE_REALIZED_COHORT = "override/realized_cohort"
OVERRIDE_REALIZED_RETIRE = "override/realized_retire"
OVERRIDE_ROLL_END_STATE = "override/roll_end_state"
OVERRIDE_UPWARD_ROLL_END_STATE = "override/upward_roll_end_state"
OVERRIDE_ROLL_END_ONLINE = "override/roll_end_online"
OVERRIDE_ROLL_END_FLOW = "override/roll_end_flow"
OVERRIDE_ROLL_END_STEP = "override/roll_end_step"
OVERRIDE_ONLINE_HISTORY = "override/online_history"
OVERRIDE_CUMULATIVE_CO2 = "override/cumulative_co2"
OVERRIDE_CUMULATIVE_COMMODITY = "override/cumulative_commodity"
OVERRIDE_CUM_SIM_HOURS = "override/cum_sim_hours"
OVERRIDE_FIX_STORAGE_QUANTITY = "override/fix_storage_quantity"
OVERRIDE_FIX_STORAGE_PRICE = "override/fix_storage_price"
OVERRIDE_FIX_STORAGE_USAGE = "override/fix_storage_usage"
