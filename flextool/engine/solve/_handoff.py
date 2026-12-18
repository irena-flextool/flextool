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
    fix_storage_quantity   [node, period, step, p_fix_storage_quantity]
    fix_storage_price      [node, period, step, p_fix_storage_price]
    fix_storage_usage      [node, period, step, p_fix_storage_usage]

The running totals (``handoff/cumulative_co2``, ``cumulative_commodity``, ``cum_sim_hours``,
``cumulative_flowgroup``) and the end states (``handoff/roll_end_state``, ``roll_end_online``, ``roll_end_flow``,
``roll_end_step``, ``online_history``, ``window_start_state``, ``window_realized``, ``holding_history``) are not
carried by the handoff: the run's realized timeline (``solve._realized_timeline``) holds them and the cascade reads
what was realized before each sub-solve.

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
    # are the carried units online, start-ups / shut-downs (whole-unit
    # together: ``round_whole_unit_events``) and the ramp flow of a unit whose
    # carried units online went to 0 (``RealizedEnd``).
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

    _FIELDS = (
        "realized_commission", "divest_cumulative", "realized_cohort", "realized_retire",
        "fix_online", "fix_storage_quantity", "fix_storage_price", "fix_storage_usage",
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
