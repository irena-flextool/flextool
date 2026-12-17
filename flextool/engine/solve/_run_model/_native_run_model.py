"""The per-solve cascade loop, :func:`native_run_model`."""
from __future__ import annotations

import copy
import csv
import os
import re
import time
from collections import defaultdict

import polars as pl

# ---------------------------------------------------------------------------
# Imports.  Per Phase 3 scope, we depend on legacy preprocessing /
# solve_writer modules directly — Phase 2 covers the override hook that
# intercepts the already-ported helpers.  Phases 4+ will retire the
# remaining writers.
# ---------------------------------------------------------------------------

from flextool import run_record
from flextool.engine.preprocess.emit._blocks import emit_block_data_for_solve
# Step 2.5 — legacy preprocessing package deleted (item 15).  The per-
# solve orchestrator now lives natively at
# :mod:`flextool.engine.preprocess.emit._solve_time`.
from flextool.engine.preprocess.emit import _solve_time as preprocessing_solve_time
from flextool.engine.input._solve_state import (
    FlexToolConfigError,
    FlexToolSolveError,
)
# Step 2.5 — solve_writers calls now resolve to the native polars
# implementations.  The legacy disk-writing module remains in the tree
# but is no longer called from the cascade.
from flextool.engine.preprocess.emit import _solve_writers as solve_writers
from flextool.engine.preprocess.emit._pdt_lookup import READ_FIRST_FLAT
from flextool.engine.preprocess import _provider_keys
from flextool.engine.preprocess import _provider_translators

from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.preprocess.params._run_calendar import (
    RUN_CALENDAR_KEY,
    RUN_EXISTING_COHORT_KEY,
    build_run_calendar,
)
from flextool.engine.solve._co2_total_scope import (
    check_co2_total_sees_all_periods,
    co2_total_groups,
    solve_period_views,
    weightless_periods,
)
from flextool.engine.solve._realized_overlap import (
    check_dispatch_after_investments,
    check_period_total_on_split_periods,
    effective_realized_invest_periods,
    find_realized_invest_overlaps,
    resolve_realized_dispatch_overlap,
    split_period_hours,
    warn_realized_dispatch_overlaps,
    warn_realized_invest_overlaps,
)
from flextool.engine.input._solve_state import compute_level_key
from flextool.engine.input._market_config import designs_in_run, is_planning_stage, market_stage
from flextool.engine.solve._fix_ledger import (
    FixLedger,
    forecast_labels,
    on_realized_cells,
    on_timeline,
    put_market_fixes,
    realized_steps,
    schedule_on_timeline,
    spread_to_periods,
)
from flextool.engine.solve._run_model._market_clock import active_time, clock_hours, clock_steps, tie_cells, tie_end

# Native solve-tree expansion + stochastic branching + timeline helpers.
from flextool.engine.solve._recursive_solve import (
    ParentSolveInfo,
    RecursiveSolveBuilder,
)
from flextool.engine.solve._stochastic import StochasticSolver, realized_analysis_times
from flextool.engine.solve import _carry_routing
from flextool.engine.solve import _realization
from flextool.engine.solve import _realization_tail
from flextool.engine.input._timeline import (
    get_active_time,
    make_step_jump,
    make_period_block,
    separate_period_and_timeseries_data,
)

from flextool.engine.solve._run_model._storage_frames import _RollingStorage, _frame_nodes, _restore_methods
from flextool.engine.solve._run_model._step_clock import StepClock
from flextool.engine.solve._run_model._nested_co2 import (
    check_co2_plan_sources,
    co2_plan_exempt_instances,
    co2_plan_quota,
)
from flextool.engine.solve._run_model._rp_methods import (
    _check_rp_solve,
    _downgrade_rp_methods_for_non_rp_solve,
    _fix_start_end_chains_forward,
    _reject_plain_forward_in_rp_solve,
    _reject_rolling_rp,
    _check_nested_storage_plan,
    _rp_chain_reaches_model_end,
    _rp_period_previous,
    _warn_plain_cyclic_in_rp_solve,
)
from flextool.engine.solve._run_model._rolling_storage import (
    _anchor_cyclic_in_rolling,
    _record_roll_starts,
    _record_scope_starts,
    _reject_rolling_with_gaps,
    _roll_period_whole,
    _timeblock_binds_within_period_in_roll,
    _warn_rolling_blocks_chained,
)
from flextool.engine.solve._run_model._nested_storage import (
    _borrow_upper_start,
    _check_borrowed_start,
    _nested_end_rows,
    check_plan_periods,
    follow_nodes,
    log_plan_shortfall,
    note_long_duration,
    plan_nodes,
    _record_model_start,
    _record_usage,
    _sequence_match_rows,
)
from flextool.engine.solve._run_model._run_timelines import (
    _roll_tail_plans,
    _run_existing_cohort,
    _solve_timelines,
    project_realized_branch_time_branch_rows,
    run_time_steps,
)


def native_run_model(state, solver) -> int:
    """Drive the per-solve cascade natively.

    Walks the solve tree, applies stochastic branching, writes the
    per-solve inputs the solver needs (via ``solve_writers`` /
    ``preprocessing.solve_time`` — both intercepted where native ports
    exist by the override hook in ``_orchestration._cascade._drive_cascade``),
    and invokes the per-solve callback ``solver.run(complete_solve_name)``.

    Args:
        state: ``RunnerState`` carrier — paths, solve config, timeline,
            handoffs, logger.  Either the flextool ``RunnerState`` or
            the native :class:`flextool.engine.input._solve_state.RunnerState`
            shape; optional fields (``timing_recorder``, ``auto_scale``)
            are tolerated via ``getattr``.
        solver: A :class:`SolverRunner` subclass.  In the native cascade
            this is ``_PolarHighCascadeSolver`` defined inside
            :func:`._orchestration._cascade._drive_cascade`.

    Returns:
        0 on success.

    Raises:
        FlexToolConfigError: configuration errors.
        FlexToolSolveError:  any per-solve non-zero exit status.
    """
    active_time_lists: dict = {}
    jump_lists: dict = {}
    solve_period_history: defaultdict[str, list] = defaultdict(list)
    plan_time_lists: dict = {}
    realized_time_lists: dict = {}
    complete_solve: dict = {}
    parent_roll: dict = {}
    period__branch_lists: dict = {}
    branch_start_time_lists: defaultdict = defaultdict()
    all_solves: list = []

    timer = time.perf_counter()

    wf = state.paths.work_folder
    for sub in ("solve_data", "output_raw", "output_plots"):
        try:
            os.mkdir(wf / sub)
        except FileExistsError:
            state.logger.debug(f"{sub} folder existed")

    if not state.solve.model_solve:
        message = (
            "No model. Make sure the 'model' class defines solves [Array]."
        )
        state.logger.error(message)
        raise FlexToolConfigError(message)
    solves = next(iter(state.solve.model_solve.values()))
    if not solves:
        message = "No solves in model."
        state.logger.error(message)
        raise FlexToolConfigError(message)

    # ------------------------------------------------------------------
    # 1. Expand the solve tree (rolling / nested / stochastic).
    # ------------------------------------------------------------------
    solve_builder = RecursiveSolveBuilder(state)
    for solve in solves:
        parent_info = ParentSolveInfo(solve=None, roll=None)
        result = solve_builder.define_solve_recursive(
            solve, parent_info, None, None, -1,
        )
        all_solves += result.solves
        complete_solve.update(result.complete_solves)
        parent_roll.update(result.parent_roll_lists)
        active_time_lists.update(result.active_time_lists)
        plan_time_lists.update(result.plan_time_lists)
        realized_time_lists.update(copy.deepcopy(result.realized_time_lists))
    # A period_total user constraint must hold in some solve of the run (rolls that split periods leave it out).
    solve_builder.check_period_total_enforced()

    # ------------------------------------------------------------------
    # 1b. OC1 rolling separate_dispatch — INTERLEAVE the dispatch sibling's
    # rolls with its UC parent's rolls so the run order is
    # ``[uc_roll_0, disp_roll_0, uc_roll_1, disp_roll_1, ...]``.  The sibling
    # was spawned ROLLING (mirroring the parent — spawn_realized_dispatch_
    # sibling), so expansion produced two parallel per-roll sequences
    # concatenated (``[uc_0, uc_1, uc_2, disp_0, disp_1, disp_2]``); zip them
    # by roll index.  This gives, via the linear last_captured_solve chain:
    # uc_k's predecessor = disp_{k-1} (uc rolls forward on the realized
    # dispatch), disp_k's predecessor = uc_k (the commitment pin).  Also
    # record the PER-ROLL realized_dispatch_parent so the W4c projection +
    # the fix_online producer key off the specific UC roll.  No-op for
    # single-shot separate_dispatch (no ``_roll_`` names) and for plain
    # rolling (no realized_dispatch_parent).
    _rdp = getattr(state.solve, "realized_dispatch_parent", {})
    if _rdp:
        _roll_re = re.compile(r"^(?P<base>.+)_roll_(?P<idx>\d+)$")
        _by_base: dict = {}
        for _nm in all_solves:
            _m = _roll_re.match(_nm)
            if _m:
                _by_base.setdefault(_m.group("base"), {})[
                    int(_m.group("idx"))] = _nm
        _uc_to_disp: dict = {}
        for _sib_base, _par_base in list(_rdp.items()):
            _sib_rolls = _by_base.get(_sib_base)
            _par_rolls = _by_base.get(_par_base)
            # A realization roll (``_realization_tail``) keeps the UC roll's whole horizon: it realizes the jump and
            # looks ahead after it with the forecasts made at the jump end.
            _rolls_ahead = (
                _realization_tail.realization_roll_method(state.solve, _sib_base) == "separate_dispatch")
            if _sib_rolls and _par_rolls:
                for _idx, _uc in _par_rolls.items():
                    _dp = _sib_rolls.get(_idx)
                    if _dp is not None:
                        _uc_to_disp[_uc] = _dp
                        _rdp[_dp] = _uc           # per-roll parent map
                        # A realized-dispatch roll that is no realization roll
                        # (``_rolls_ahead`` False: delayed units, recourse, ...,
                        # ``_realization_tail.realization_roll_method``) realizes
                        # ONLY its JUMP.  Its SOLVE
                        # window is the realized (jump) time list instead of the
                        # parent's full roll horizon: without forecasts after the
                        # jump, the look-ahead has no realized data and no online
                        # pin, so solving it forced spurious unserved load.
                        # ``realized_time_lists[_dp]`` here is the start→next-jump
                        # slice (untrimmed at this point); copy it as the active
                        # window.  The fix_online pin and the disp→disp realized
                        # carry already align on the jump.  A realization roll
                        # keeps the horizon and looks ahead with the forecasts
                        # made at the end of its jump (its plan, step 2.9).
                        if _dp in realized_time_lists and not _rolls_ahead:
                            active_time_lists[_dp] = copy.deepcopy(
                                realized_time_lists[_dp])
        if _uc_to_disp:
            _rebuilt: list = []
            _emitted: set = set()
            _disp_set = set(_uc_to_disp.values())
            for _nm in all_solves:
                if _nm in _emitted or _nm in _disp_set:
                    continue
                _rebuilt.append(_nm)
                _emitted.add(_nm)
                _dp = _uc_to_disp.get(_nm)
                if _dp is not None:
                    _rebuilt.append(_dp)
                    _emitted.add(_dp)
            # append any disp rolls not yet emitted (defensive; shouldn't happen)
            for _dp in _disp_set:
                if _dp not in _emitted:
                    _rebuilt.append(_dp)
                    _emitted.add(_dp)
            all_solves = _rebuilt

    # The periods of each sub-solve, before the stochastic pass names the periods of a fan by their branches.
    _sub_solve_periods = {_s: list(active_time_lists.get(_s) or {}) for _s in all_solves}

    # NOTE: the realized-dispatch overlap resolution (last-wins) runs
    # AFTER the stochastic pass below (step 3.5), where
    # ``realized_time_lists`` is authoritative — the stochastic pass
    # re-derives it.

    # ------------------------------------------------------------------
    # 2. Per-real-solve period history accumulation (O(N) instead of O(N²)).
    # ------------------------------------------------------------------
    cumulative_contributions: list[tuple[str, float]] = []
    cumulative_period_names: set[str] = set()

    for solve in state.solve.real_solves:
        timeset_periods = {
            pt[0] for pt in state.solve.timesets_used_by_solves[solve]
        }
        state.solve.solve_period_years_represented[solve] = [
            py for py in state.solve.solve_period_years_represented[solve]
            if py[0] in timeset_periods
        ]
        history_period_names: set[str] = set()
        for period_name, years in cumulative_contributions:
            if period_name not in history_period_names:
                solve_period_history[solve].append((period_name, years))
                history_period_names.add(period_name)
        for period__year in state.solve.solve_period_years_represented[solve]:
            if period__year[0] not in history_period_names:
                solve_period_history[solve].append(
                    (period__year[0], period__year[1])
                )
                history_period_names.add(period__year[0])
        # Default to one year per period when years_represented is empty.
        if not state.solve.solve_period_years_represented[solve]:
            for period__timeset in state.solve.timesets_used_by_solves[solve]:
                if period__timeset[0] not in history_period_names:
                    solve_period_history[solve].append(
                        (period__timeset[0], 1)
                    )
                    history_period_names.add(period__timeset[0])
        # The period of each ``(key, period)`` tuple: the key is the row name of a solve split by a 2-D period
        # map (any name), so reading it lost the history of a split solve whose rows are not period names.
        period_dict_names = {
            t[1] for t in (
                state.solve.realized_periods.get(solve, [])
                + state.solve.invest_periods.get(solve, [])
                + state.solve.plans_to_lower_solve_periods.get(solve, [])
                + state.solve.realized_invest_periods.get(solve, [])
            )
        }
        for period in state.solve.solve_period_years_represented[solve]:
            if (
                period[0] in period_dict_names
                and period[0] not in cumulative_period_names
            ):
                cumulative_contributions.append((period[0], period[1]))
                cumulative_period_names.add(period[0])

    # The run calendar: the year of every period of the run (the start of operation of an investment with a
    # construction lead time is rounded on it).  The same frame goes to every sub-solve.
    run_calendar = build_run_calendar(solve_period_history, state.solve.real_solves)
    # The existing cohorts of the run: fixed when the run starts (the run start, the lifetime there, the end of life
    # rounded on the run calendar), the same frame for every sub-solve.
    run_existing_cohort = _run_existing_cohort(state, run_calendar)
    # The reported costs of a run of several solves count from the start of the run, each once.
    if len(state.solve.real_solves) > 1:
        from flextool.engine import _behaviour_changes
        _behaviour_changes.notice("chained_solve_costs_from_run_start", "solves", state.solve.real_solves)

    # ------------------------------------------------------------------
    # 2.9 Realization-roll plans (``_realization_tail``): per roll of a gated solve, from the authored rows (never
    # changed), before the expansion reads them.
    # ------------------------------------------------------------------
    _tail_rolls = _realization_tail.realization_rolls(
        state.solve, all_solves, complete_solve, active_time_lists, realized_time_lists)
    _tail_timelines = _solve_timelines(state, all_solves, complete_solve, active_time_lists, set(_tail_rolls))
    state.solve.roll_tail_plan = _roll_tail_plans(state.solve, _tail_rolls, _tail_timelines)
    state.solve.roll_branch_rows = _realization_tail.roll_branch_rows(
        state.solve, _tail_rolls, state.solve.roll_tail_plan)

    # ------------------------------------------------------------------
    # 3. Stochastic branching expansion.
    # ------------------------------------------------------------------
    stochastic_solver = StochasticSolver(state)
    (
        period__branch_lists,
        solve_branch__time_branch_lists,
        active_time_lists,
        jump_lists,
        plan_time_lists,
        realized_time_lists,
        branch_start_time_lists,
        fan_label_time_lists,
    ) = stochastic_solver.create_stochastic_periods(
        state.solve.stochastic_branches,
        all_solves,
        complete_solve,
        active_time_lists,
        plan_time_lists,
        realized_time_lists,
    )
    # The plans (2.9) and the expansion have passed their checks: the realization notices of the listed solves.
    _realization_tail.announce_realization_notices(state.solve)

    # ------------------------------------------------------------------
    # 3.1 Realization plan per sub-solve.  A period label has no dispatch, so
    # the cells a sub-solve commits inside its fan (its pre-stochastic
    # realized and fix-storage cells of the labels) are kept as
    # ``committed_in_fan``: the non-anticipativity window of a dispatch solve
    # and the trigger of the committed-window check.  The labels'
    # pre-stochastic steps are kept as ``label_steps``.
    # ------------------------------------------------------------------
    _rdp_registry = getattr(state.solve, "realized_dispatch_parent", {}) or {}
    committed_in_fan_frames: dict[str, pl.DataFrame] = {}
    label_step_frames: dict[str, pl.DataFrame] = {}
    market_tie_frames: dict[str, pl.DataFrame] = {}
    _clock_hours: dict[str, dict] = {}
    for _s in all_solves:
        _times = fan_label_time_lists.get(_s)
        if _times is None:
            continue
        _cs = complete_solve[_s]
        committed_in_fan_frames[_s] = pl.concat([
            solve_writers.derive_realized_dispatch(
                _times.realized, _cs, state.solve.realized_periods.get(_cs, [])),
            solve_writers.derive_plan_timesteps(
                _times.plan, _cs, state.solve.plans_to_lower_solve_periods.get(_cs, [])),
        ]).unique(maintain_order=True)
        label_step_frames[_s] = solve_writers.derive_periods_steps(_times.active)
        # A roll of a stochastic planning stage ties its forecasts from its decision time to the later of the end
        # of its jump and the end of its fixing window (_market_clock.tie_end): what it fixes, all its forecasts
        # share; a stage that fixes nothing ties nothing.
        _roll = state.solve.market_rolls.get(_s)
        _stage = market_stage(state.solve, _cs) if _roll is not None and not _roll.realization else None
        if _stage is not None and _stage.fixes:
            if _roll.design not in _clock_hours:
                _clock_hours[_roll.design] = clock_hours(active_time(state, _roll.design))[0]
            market_tie_frames[_s] = pl.DataFrame(
                tie_cells(_times.active, _clock_hours[_roll.design], tie_end(_roll, _stage.jump)),
                schema={"period": pl.Utf8, "step": pl.Utf8}, orient="row")
    realization_plans = {
        _s: _realization.build_realization_plan(
            _s, period__branch_lists.get(_s, []), _rdp_registry,
            committed_in_fan=committed_in_fan_frames.get(_s))
        for _s in all_solves
    }

    # ------------------------------------------------------------------
    # 3.5 Resolve realized-dispatch overlap across solves (LAST-WINS).
    #
    # ``realized_time_lists`` is authoritative only HERE — the stochastic
    # pass above re-derives it.  When two solves realize the same
    # (period, timestep), the LATER solve in cascade order wins: it keeps
    # the cell and the earlier solve's claim is dropped.  This is the
    # maintainer-directed resolution ("the lower level / later solve
    # wins") and makes each solve's persisted realized slice disjoint, so
    # the downstream multi-solve output union stays a clean concat.
    #
    # Only the timesteps a later solve actually claims are dropped; the
    # rest of the earlier solve's window is kept in order (it may become
    # non-contiguous — every downstream consumer of
    # ``solve_data/realized_dispatch`` is set/membership based, and the
    # roll-end storage state reads the last step the solve still
    # realizes).  Only periods a solve really
    # realizes (its ``realized_periods`` — the same filter
    # ``derive_realized_dispatch`` applies) take part.  The resolved
    # lists flow into ``solve_data/realized_dispatch.csv`` and thus each
    # roll's ``flex_data.realized_dispatch`` that drives per-roll
    # persistence.  See :mod:`._realized_overlap`.
    #
    # Each drop is reported as one warning per (earlier solve, later
    # solve, period).  Within-solve rolls realize disjoint jump windows
    # and never overlap.  The auto-spawned realized-dispatch sibling
    # (``realized_dispatch_parent``) re-realizes its parent's window by
    # design, so that pair is silent.
    # ------------------------------------------------------------------
    _realized_period_names = {
        _s: {
            t[1]
            for t in state.solve.realized_periods.get(complete_solve[_s], [])
        }
        for _s in realized_time_lists
    }
    _dispatch_overlaps = resolve_realized_dispatch_overlap(
        realized_time_lists, _realized_period_names,
    )
    _rdp_map = getattr(state.solve, "realized_dispatch_parent", {}) or {}
    warn_realized_dispatch_overlaps(
        _dispatch_overlaps,
        silent_pairs={(_par, _sib) for _sib, _par in _rdp_map.items()},
    )
    # The periods that the solves of the run split, with the hours the run realizes of each: the period's length in
    # every solve that realizes a part of it (``solve_data/split_period_hours``, item 1071).
    _split_hours = split_period_hours(realized_time_lists, complete_solve, _realized_period_names)
    check_period_total_on_split_periods(state.solve, _split_hours, complete_solve, {
        _cs: get_active_time(_cs, state.solve.timesets_used_by_solves, state.timeline.timeset_durations,
                             state.timeline.timelines, state.timeline.timesets__timeline)
        for _cs in _split_hours})

    # Investment-period overlap: a period's investments should be
    # realized by one solve only.  Warning only (the maintainer decides
    # whether to escalate).  One entry per distinct complete solve, in
    # cascade order — rolls of one solve share its configuration and are
    # not compared with each other.
    _invest_claims: list[tuple[str, list[str]]] = []
    _seen_complete: set[str] = set()
    for _s in all_solves:
        _cs = complete_solve[_s]
        if _cs in _seen_complete:
            continue
        _seen_complete.add(_cs)
        _invest_claims.append((_cs, effective_realized_invest_periods(
            _cs,
            realized_invest_periods=state.solve.realized_invest_periods,
            invest_periods=state.solve.invest_periods,
            realized_periods=state.solve.realized_periods,
        )))
    warn_realized_invest_overlaps(find_realized_invest_overlaps(_invest_claims))
    # A period is dispatched only after its investments are realized, per sub-solve (a nested solve renamed for one
    # period has that period), each under its complete solve: an error before anything solves.
    check_dispatch_after_investments(state.solve, [
        (complete_solve[_s], _sub_solve_periods.get(_s, [])) for _s in all_solves])
    # A total CO2 limit needs every solve that has it to see all the model's periods (D54): an error before anything
    # solves.
    # A solve with representative periods or a rolling solve cannot hand a CO2 plan (co2_max_nested_method).
    check_co2_plan_sources(state.solve, getattr(state, "cascade_input_provider", None), state.timeline.rp_weights,
                           getattr(state, "input_source", None))
    # A solve instance whose total-capped groups all follow the plan of the solve that contains it, and which gets
    # that plan for every period it sees, is exempt: that solve still sees every period.
    _co2_views = solve_period_views(all_solves, complete_solve, parent_roll, _sub_solve_periods, _rdp_map)
    _co2_total = co2_total_groups(getattr(state, "cascade_input_provider", None), getattr(state, "input_source", None))
    check_co2_total_sees_all_periods(
        _co2_views, _co2_total, weightless_periods(state.solve.solve_period_years_represented),
        exempt=co2_plan_exempt_instances(_co2_views, _co2_total, state.solve, complete_solve,
                                         getattr(state, "cascade_input_provider", None)))

    # ------------------------------------------------------------------
    # 3.6 W4c — project each stochastic parameter onto the REALIZED branch
    # for auto-spawned realized-dispatch siblings.
    #
    # A W4b realized-dispatch sibling (``<solve>__realized_dispatch``) is
    # deterministic and drops ``stochastic_branches``, so the stochastic
    # pass above leaves its ``solve_branch__time_branch_lists`` EMPTY.  The
    # per-solve folds that collapse a stochastic 3d_map
    # ``(branch, time_start, time) -> (d, t)`` — ``_profiles``'s
    # ``_profile_stochastic_lf`` and ``_pdt_lookup.PdtLookup.get`` — then
    # find no branch rows, drop the 3d_map, and the zero-fallback fills 0
    # (wind -> 0 -> garbage).  Re-populate the sibling's branch rows from
    # the parent's ALREADY-materialized realized-branch rows: the
    # ``(p, p) in period__branch_lists[parent]`` predicate selects the
    # realized self-rows (the SAME predicate ``derive_solve_branch_weight``
    # uses at ``_solve_writers.py``) and excludes synthetic forecast
    # rows (``<p>_high`` ...).  A MULTI-period realized window carries one
    # realized-branch row per realized period (the continuation loop in
    # ``_stochastic.py`` appends ``(period, realized_branch)`` for each), so
    # the filter keeps each — the folds then select the realized branch
    # unchanged, in every realized period.
    #
    # This is purely a scaffolding injection: no new var/cstr/param, no
    # ``_param_shapes`` routing change, and the sibling stays
    # NON-genuinely-stochastic (``is_genuinely_stochastic`` keys on
    # ``period_branch_full`` / ``period_in_use_set``, which are unchanged
    # here, NOT ``solve_branch__time_branch``) -> zero branch LP variables.
    # Gated on ``realized_dispatch_parent`` so it is a strict no-op when no
    # sibling is spawned (byte-parity on deterministic 2d-profile fixtures);
    # parent-absent / parent-empty cases are handled gracefully.
    # ------------------------------------------------------------------
    realized_dispatch_parent = getattr(
        state.solve, "realized_dispatch_parent", {}
    ) or {}
    # A planned realization roll (``roll_tail_plan``) gets its realized branch from its plan (3.8) and keeps the
    # forecast rows of its tail.
    _planned = getattr(state.solve, "roll_tail_plan", None) or {}
    for sibling, parent in realized_dispatch_parent.items():
        if sibling not in solve_branch__time_branch_lists or sibling in _planned:
            continue
        if (
            parent not in solve_branch__time_branch_lists
            or parent not in period__branch_lists
        ):
            continue
        # Cut to the sibling's own periods: a single solve's realization solve
        # dispatches its realized periods only, a realization roll its jump
        # (item 255).  The NA-tied online pin needs no cut: the model pins
        # only the sibling's declared cells (online_fix_eq).
        _sibling_periods = set(active_time_lists.get(sibling, {}))
        solve_branch__time_branch_lists[sibling] = [
            row for row in project_realized_branch_time_branch_rows(
                solve_branch__time_branch_lists[parent],
                period__branch_lists[parent],
            )
            if row[0] in _sibling_periods
        ]

    # 3.7 ``dispatch_realization_method`` deterministic: the stochastic pass
    # above solved the solve as a deterministic one (its stochastic_branches
    # rows are set aside, ``SolveConfig.apply_deterministic_realization``).
    # It reads its realized branch flattened into one timeline: every period
    # of every roll reads the realized branch (``solve_branch__time_branch``)
    # through one analysis-time tier per ``realized: yes`` row, the one
    # nearest to the roll's start first (``branch_time_start`` rows with
    # ``read_first`` = ``flat``, ``_pdt_lookup.ts_tiers``), so each step reads
    # the nearest realized series that covers it; a step none covers is an
    # input error (``_check_pre_reveal_reads_have_forecast``).  Rolls only cut
    # that timeline.  No fan: no fan start, no branch weight but the self row's.
    # Distance to the roll's start is counted on each period's full timeline
    # (every step of the timeline of the period's timeset, also those the
    # solve does not use), so a realized series made before the solve's
    # first step is read; a step it does not cover is left to the coverage
    # check.
    deterministic_branches = getattr(state.solve, "deterministic_branches", None) or {}
    flat_time_start_lists: dict[str, list[tuple[str, str, str]]] = {}

    def _read_realized_flat(s: str, periods: list, branch: str, times) -> None:
        # Periods *periods* of sub-solve *s* read *branch* through one ``flat`` tier per analysis time of *times*.
        solve_branch__time_branch_lists[s] = [
            *(row for row in solve_branch__time_branch_lists[s] if row[0] not in periods),
            *((d, branch) for d in periods)]
        flat_time_start_lists[s] = [(d, ts, READ_FIRST_FLAT) for d in periods for ts in times]

    _det_timelines = _solve_timelines(state, all_solves, complete_solve, active_time_lists, deterministic_branches)
    for _s in all_solves:
        _info = deterministic_branches.get(complete_solve[_s])
        _steps = [(_p, _e.timestep) for _p, _ats in active_time_lists[_s].items() for _e in _ats]
        if not _info or not _steps:
            continue
        _times = realized_analysis_times(_info, _det_timelines[complete_solve[_s]], _steps[0])
        if not _times:
            _name = state.solve.map2d_duplicate_of.get(complete_solve[_s], (complete_solve[_s],))[0]
            raise FlexToolConfigError(
                f"Solve '{_name}' has stochastic_branches and dispatch_realization_method deterministic, but no "
                "realized: yes row of its stochastic_branches starts at a time step of the timeline of its "
                "periods, so it has no realized series to read. Give the realized: yes rows the analysis_time "
                "of a time step of that timeline, or set dispatch_realization_method within_solve or "
                "separate_dispatch.")
        branch_start_time_lists[_s] = None
        _read_realized_flat(_s, list(active_time_lists[_s]), next(row[1] for row in _info if row[3] == "yes"),
                            _times)
    # 3.8 A realization roll (``roll_tail_plan``) reads its realized branch flattened in the same way over its jump
    # periods (every period of a ``deterministic`` roll): one source, the plan (``RollTail.realized`` /
    # ``realized_times``).  Its tail keeps the forecast rows of the expansion.
    for _s, _tail in (getattr(state.solve, "roll_tail_plan", None) or {}).items():
        _read_realized_flat(_s, list(dict.fromkeys(_d for _d, _t in _tail.jump_steps)), _tail.realized,
                            _tail.realized_times)

    # The fan start of each solve (``solve_data/branch_time_start``): a branch
    # period whose own first step authors no stochastic-time value for a cell
    # reads the forecast authored at the fan start.  A realization-dispatch
    # sibling reads the parent's realized branch, so it takes the parent's
    # rows of the real period names.
    # Rows (period, time) here; the flat merge below adds (period, time, read_first) triples, so the W4c projection
    # (which unpacks pairs) runs before it.
    branch_time_start_lists: dict[str, list[tuple[str, str] | tuple[str, str, str]]] = {
        s: solve_writers.branch_time_start_rows(
            period__branch_lists[s], branch_start_time_lists.get(s))
        for s in period__branch_lists
    }
    for sibling, parent in realized_dispatch_parent.items():
        if sibling not in branch_time_start_lists or parent not in branch_time_start_lists or sibling in _planned:
            continue
        _sibling_periods = set(active_time_lists.get(sibling, {}))
        branch_time_start_lists[sibling] = [
            row for row in solve_writers.project_branch_time_start_rows(
                branch_time_start_lists[parent], period__branch_lists[parent])
            if row[0] in _sibling_periods
        ]
    # The flat rows replace the fan rows of the periods that read the realized branch (3.7, 3.8).
    for _s, _flat in flat_time_start_lists.items():
        _periods = {row[0] for row in _flat}
        branch_time_start_lists[_s] = [
            *_flat, *(row for row in branch_time_start_lists.get(_s, []) if row[0] not in _periods)]

    for solve in active_time_lists.keys():
        for period in active_time_lists[solve]:
            if (period, period) in period__branch_lists[solve] and not any(
                period == sublist[0]
                for sublist in solve_period_history[complete_solve[solve]]
            ):
                message = (
                    f"The years_represented is defined, but not to all "
                    f"of the periods ({period}) in the solve"
                )
                state.logger.error(message)
                raise FlexToolConfigError(message)

    timing = time.perf_counter() - timer
    state.logger.debug(f"--- Pre-processing of data: {timing:.4f} seconds ---")
    timing_recorder = getattr(state, "timing_recorder", None)
    if timing_recorder is not None:
        timing_recorder.record(
            "preprocessing_global",
            seconds=timing,
            t_start=time.perf_counter() - timing,
        )
    timer = timer + timing

    # Step 2.5-E Phase A — Provider-routed pdt -> {pd, pt} split.  The
    # cascade-input Provider on ``state`` already carries the seeded
    # ``input/pdt_commodity`` / ``input/pdt_group`` frames; the two
    # derived shards land back on the Provider under the same parent-
    # qualified keys (``input/pd_*``, ``input/pt_*``).
    cascade_input_provider_seed: "FlexDataProvider | None" = getattr(
        state, "cascade_input_provider", None,
    )
    if cascade_input_provider_seed is None:
        cascade_input_provider_seed = FlexDataProvider()
        state.cascade_input_provider = cascade_input_provider_seed
    separate_period_and_timeseries_data(
        state.timeline.timelines,
        state.solve.timesets_used_by_solves,
        provider=cascade_input_provider_seed,
        work_folder=wf,
    )

    # Step 1-f — cascade-wide Provider seeded once and re-used for every
    # sub-solve's pre-populated frames.  Captures the
    # ``solve_writers.emit_timesets`` output (``input/timesets_in_use.csv``
    # + ``input/timesets__timeline.csv``) so the per-sub-solve preprocessing
    # readers can find them via ``provider.get`` without touching disk.
    cascade_input_provider: "FlexDataProvider | None" = getattr(
        state, "cascade_input_provider", None,
    )
    if cascade_input_provider is None:
        cascade_input_provider = FlexDataProvider()
        state.cascade_input_provider = cascade_input_provider

    # Solve-loop-invariant timesets — hoisted out of the per-solve loop.
    solve_writers.emit_timesets(
        state.solve.timesets_used_by_solves,
        state.timeline.timesets__timeline,
        state.timeline.original_timeline,
        provider=cascade_input_provider,
    )

    # ------------------------------------------------------------------
    # 4b. Storage carry routing (run-scoped): each sub-solve continues from the latest state realised before it at
    # its nesting level or deeper (_carry_routing).
    # ------------------------------------------------------------------
    _time_args = dict(
        complete_solve=complete_solve,
        timesets_used_by_solves=state.solve.timesets_used_by_solves,
        timesets__timeline=state.timeline.timesets__timeline,
        timelines=state.timeline.timelines,
        original_timeline=state.timeline.original_timeline,
    )
    _siblings = getattr(state.solve, "realized_dispatch_parent", {}) or {}
    _time_index = _carry_routing.make_time_index(all_solves, active_time_lists, period__branch_lists, **_time_args)
    _step_clock = StepClock(all_solves, active_time_lists, complete_solve, _time_index)
    carry_router = _carry_routing.CarryRouter(
        parent_roll,
        siblings=_siblings,
        position=_time_index.position,
        end_of=_time_index.end_of,
    )

    # The sub-solves whose horizon holds the last step of the entire model (fix_end / fix_start_end pin the end
    # state in each of them, owner decision Q-c15f-D).
    storage_solve_at_model_end = _carry_routing.reaches_model_end(
        all_solves, active_time_lists, period__branch_lists, siblings=_siblings, **_time_args)
    # The representative-period solves whose base-period chain ends at the end of the model (fix_end pins the chain
    # end there, rp_inter_period_end_fix).
    storage_rp_chain_at_model_end = _rp_chain_reaches_model_end(
        state, all_solves, complete_solve, storage_solve_at_model_end, _time_index)
    # The sub-solves whose horizon holds the last step of their solve instance (the closing rolls of a rolling solve:
    # bind_within_solve ends there at the level the instance started from), whether an instance reaches the model end,
    # and where the model starts (the first step of the run: an explicit fix_start applies there).
    storage_solve_at_solve_end = _carry_routing.reaches_solve_end(
        all_solves, active_time_lists, period__branch_lists, parent_roll=parent_roll, **_time_args)
    _instance_of = {s: (complete_solve.get(s, s), parent_roll.get(s)) for s in all_solves}
    _instance_at_model_end: dict = {}
    for _s, _at_end in zip(all_solves, storage_solve_at_model_end):
        _instance_at_model_end[_instance_of[_s]] = _instance_at_model_end.get(_instance_of[_s], False) or _at_end
    _first_positions = [p for p in (_time_index.position(*f) for f in
                                    (_carry_routing.first_step(active_time_lists.get(s) or {}) for s in all_solves)
                                    if f is not None) if p is not None]
    _model_start = min(_first_positions) if _first_positions else None
    _rolling_storage = _RollingStorage()

    # ------------------------------------------------------------------
    # 4c. Input checks against every time step of the run, before the first solve: a rolling run stops before
    # its first roll, not at the roll that reaches a gap (a time map of a group limit that leaves out a step).
    # ------------------------------------------------------------------
    _check_run_inputs = getattr(solver, "check_run_inputs", None)
    if _check_run_inputs is not None:
        _check_run_inputs(lambda: run_time_steps(all_solves, active_time_lists, complete_solve, state.solve,
                                                 state.timeline, period__branch_lists))

    # ------------------------------------------------------------------
    # 5. Per-solve loop.
    # ------------------------------------------------------------------
    first = True
    previous_complete_solve = None
    last_captured_solve: str | None = None
    cached_complete_active_time_lists: dict = {}
    cached_complete_step_jumps: dict = {}
    _warned_rolling_blocks: set = set()
    # The once-per-solve notices of the CO2 plan of an upper solve (_nested_co2.co2_plan_quota).
    _co2_plan_warned: set = set()
    _logged_fix_start_end_blocks: set = set()
    # The fix ledger of each market design in the run (solve._fix_ledger): its planning rolls write their fixes,
    # every roll of its stages reads them.  None without a market design (no market keys are put).
    _ledgers: "dict[str, FixLedger] | None" = (
        {d: FixLedger(clock_steps(active_time(state, d))) for d in designs_in_run(state.solve)}
        if designs_in_run(state.solve) else None)

    # Pre-compute per-iter level keys.  Same-key consecutive iters are
    # rolling continuations of one base solve; a key change marks a
    # sequential / nested level transition.  Used to gate phase-progress
    # output: within-group rolling iters emit only the "Solve start"
    # marker, while the last iter of each group emits the four phase
    # checkpoints whose deltas aggregate across the whole group.
    level_keys = [
        compute_level_key(
            solve_name=s,
            complete_solve_name=complete_solve[s],
            solve_config=state.solve,
            timeline_config=state.timeline,
        )
        for s in all_solves
    ]
    # Phase 2 — expose the full pre-planned sequence of level_keys onto
    # ``state`` so the per-solve callback (``_PolarHighCascadeSolver.run``)
    # can answer the "is there another solve of THIS level coming?"
    # question used by the warm-path per-level retention slim.  Empty
    # tuple is safe (no upcoming iter exists for the empty case).
    state._all_level_keys = tuple(level_keys)
    # Each complete solve's last sub-solve in the run (the order is final here): a rolling solve's gathered
    # solver-outcome note (W-0540) prints after that one.
    state._last_sub_solve_index = {complete_solve[s]: i for i, s in enumerate(all_solves)}

    for i, solve in enumerate(all_solves):
        timer_in_solve = time.perf_counter()

        # Between-solves memory snapshot — fires before every roll/solve
        # (i > 0).  The previous iter now always emits the four phase
        # checkpoints (ending in ``Outputs written``), so this shows
        # what's left in memory at each solve boundary and cross-solve
        # retention is visible per roll in the standard log.  The Δ
        # columns are taken vs. the previous emitted line (``Outputs
        # written``), so positive Δrss here is memory the previous
        # solve's outputs phase did not release.
        _memrec_iter = getattr(state, "_memory_recorder", None)
        if (
            i > 0
            and _memrec_iter is not None
        ):
            try:
                _memrec_iter.checkpoint(
                    "solve_cleanup", state.logger,
                    user_label="Solve cleanup",
                )
            except Exception:
                pass

        # Per-sub-solve marker — plain text line (no timer/memory).
        # Always printed so the user can see roll progression even
        # when the four phase checkpoints are suppressed for within-
        # group rolling iters.
        # The run record keeps the marker text as the solve's log anchor.
        _log_anchor = None
        if _memrec_iter is not None and getattr(_memrec_iter, "verbose", True):
            _log_anchor = (
                f"Solve start: {complete_solve[solve]}, "
                f"{i + 1}/{len(all_solves)}"
            )
            try:
                print(_log_anchor, flush=True)
            except OSError:
                pass

        state.logger.debug(
            f"Creating timelines for solve {solve} ({i})"
        )
        cs = complete_solve[solve]

        # Per-level Provider detection (Design A, step A2).  Below we
        # reuse a single FlexDataProvider per distinct level_key so
        # iters at the same level share one Provider instance.
        _level_key = level_keys[i]
        # level_key is debug-only output (verbose mem mode):
        # ``runner.state.logger`` is forced to ERROR level by the
        # orchestration driver, so the regular ERROR-level print would
        # always escape.  Gate behind the same env var that surfaces
        # the full mem-checkpoint trace.
        if os.environ.get("FLEXTOOL_MEMORY_VERBOSE") == "1":
            state.logger.error(
                "level_key for solve %r (complete=%r): %r",
                solve, complete_solve[solve], _level_key,
            )

        # Per-level boundary (Design A, step A3): when the level_key
        # changes from the previous iter, drop any warm-LP carry-over
        # on the cascade solver so we don't accidentally reuse
        # structures keyed on the prior level's matrix shape.  The
        # warm-LP fingerprint check inside ``_PolarHighCascadeSolver.run``
        # will ALSO null these on shape change (a level transition
        # always changes the FlexData shape in practice), but doing
        # it explicitly at the level boundary makes the intent
        # explicit and gives subprocess-per-chain work a clean
        # lifecycle hook.
        _last_level_key = getattr(state, "_last_level_key_seen", None)
        if _last_level_key is not None and _last_level_key != _level_key:
            if hasattr(solver, "_warm_problem"):
                solver._warm_problem = None
            if hasattr(solver, "_prior_data"):
                solver._prior_data = None
        state._last_level_key_seen = _level_key

        if cs not in cached_complete_active_time_lists:
            cached_complete_active_time_lists[cs] = get_active_time(
                cs,
                state.solve.timesets_used_by_solves,
                state.timeline.timeset_durations,
                state.timeline.timelines,
                state.timeline.timesets__timeline,
            )
        complete_active_time_lists = cached_complete_active_time_lists[cs]
        if cs not in cached_complete_step_jumps:
            # The un-rolled solve's own step_previous (every period an anchor): which step precedes the
            # first step of each roll's periods, and whether it is adjacent (ramp carry-in gate).
            cached_complete_step_jumps[cs] = make_step_jump(
                complete_active_time_lists,
                [(p, p) for p in complete_active_time_lists],
                [],
            )

        # Combined period/timeset list including history periods.
        period__timesets_with_history = list(
            state.solve.timesets_used_by_solves[complete_solve[solve]]
        )
        current_periods = {pt[0] for pt in period__timesets_with_history}
        current_timeset = (
            period__timesets_with_history[0][1]
            if period__timesets_with_history else None
        )
        for history_period, _ in solve_period_history[complete_solve[solve]]:
            if history_period not in current_periods:
                if current_timeset:
                    period__timesets_with_history.append(
                        (history_period, current_timeset)
                    )
                    current_periods.add(history_period)

        # Per-level Provider (Design A, step A2).  Two consecutive
        # iters with the same ``_level_key`` reuse the same Provider —
        # e.g. the 72 dispatch rolls on the multi-invest fixture all
        # share one Provider, while each of the 4 invest sub-solves
        # (distinct period windows -> distinct keys) gets its own.
        # On level transition, build a fresh Provider seeded from the
        # cascade-input frames; per-iter writers below overwrite their
        # own keys in place across iters at the same level.
        if not hasattr(state, "_level_providers"):
            state._level_providers = {}
        sub_solve_provider = state._level_providers.get(_level_key)
        if sub_solve_provider is None:
            sub_solve_provider = FlexDataProvider()
            # Axis-Enum mode (FLEXTOOL_AXIS_ENUMS=1) is run-wide: every sub-solve loads with the cascade
            # provider's vocabulary (None in production, so the sub-solve stays Utf8).
            sub_solve_provider.axis_enums = cascade_input_provider.axis_enums
            sub_solve_provider.contract = cascade_input_provider.contract
            # Seed cascade-wide ``input/*.csv`` frames so per-iter
            # readers find them via ``provider.get``
            # (e.g. ``input/timesets_in_use.csv``).
            for _key, _frame in cascade_input_provider.items():
                sub_solve_provider.put(_key, _frame)
            state._level_providers[_level_key] = sub_solve_provider
        # else: existing Provider — already seeded; per-iter writers
        # below will overwrite their own keys in place.
        # Resolve nesting parent's complete-solve name; reused below by
        # the parent-handoff translator call (see Phase 4.1e).
        _parent_solve_for_carriers = parent_roll.get(solve)
        _parent_complete_for_carriers = (
            complete_solve.get(_parent_solve_for_carriers)
            if _parent_solve_for_carriers else None
        )

        # S1-g-3 — expose the per-sub-solve Provider to writer entry
        # points BEFORE preprocessing runs, so native writers threaded
        # with ``provider=`` (via :func:`_solve_time.run`) can
        # fetch it from ``state.current_provider``.  Writers not yet
        # threaded still resolve their reads via the Provider-as-seed
        # bridge installed above; Step 2 deletes both paths.
        state.current_provider = sub_solve_provider

        # Memory checkpoints — fire only on the first sub-solve so the
        # output stays readable on multi-roll scenarios.  Used to
        # attribute the pre-load_flextool preprocessing-chain memory
        # spike across writer groups.
        _mem_cp = None
        if i == 0:
            _memrec_native = getattr(state, "_memory_recorder", None)
            if _memrec_native is not None:
                def _mem_cp(label: str, user_label: str,
                            _rec=_memrec_native, _log=state.logger) -> None:
                    _rec.checkpoint(label, _log, user_label=user_label)
        if _mem_cp is not None:
            _mem_cp("prep_seeded",
                    "prep: provider seeded")

        solve_writers.emit_full_timelines(
            state.timeline.stochastic_timesteps[solve],
            period__timesets_with_history,
            state.timeline.timesets__timeline,
            state.timeline.timelines,
            str(wf / "solve_data/steps_in_timeline.csv"),
            provider=sub_solve_provider,
        )
        solve_writers.emit_active_timelines(
            active_time_lists[solve],
            str(wf / "solve_data/steps_in_use.csv"),
            provider=sub_solve_provider,
        )
        solve_writers.emit_active_timelines(
            complete_active_time_lists,
            str(wf / "solve_data/steps_complete_solve.csv"),
            complete=True,
            provider=sub_solve_provider,
        )
        solve_writers.emit_step_jump(
            jump_lists[solve],
            provider=sub_solve_provider,
        )
        # A period label has no steps, but its first step is where a roll's fan continues from the previous
        # roll: its forecast branch periods start there (the carry matches the label, then its branches).
        _label_times = fan_label_time_lists.get(solve)
        # Each predecessor also carries where it ends on the base timeline: a solve continues the previous one's
        # last realized step by position in time when their step lengths differ.
        solve_writers.emit_roll_first_step_link(
            {**_label_times.active, **active_time_lists[solve]} if _label_times is not None
            else active_time_lists[solve],
            cached_complete_step_jumps[cs],
            provider=sub_solve_provider,
            complete_active_time_list=complete_active_time_lists,
            end_of=_time_index.end_of,
        )
        # Which periods a roll holds whole (bind_intraperiod_blocks loop there and chain elsewhere); written for
        # every sub-solve (header-only when not rolling): the level Provider is shared by the iters of a level.
        sub_solve_provider.put(
            _provider_keys.SOLVE_DATA_ROLL_PERIOD_WHOLE,
            _roll_period_whole(active_time_lists[solve], complete_active_time_lists, period__branch_lists[solve])
            if state.solve.solve_modes.get(cs) == "rolling_window"
            else _roll_period_whole({}, {}, []))
        sub_solve_provider.put(_provider_keys.SOLVE_DATA_STEP_CLOCK,
                               _step_clock.frame(solve, active_time_lists[solve], complete_active_time_lists))
        sub_solve_provider.put(_provider_keys.SOLVE_DATA_ROLL_CLOSES,
                               pl.DataFrame({"value": [bool(storage_solve_at_solve_end[i])]
                                             if state.solve.solve_modes.get(cs) == "rolling_window" else []},
                                            schema={"value": pl.Boolean}))
        _split = _split_hours.get(cs, {})
        sub_solve_provider.put(_provider_keys.SOLVE_DATA_SPLIT_PERIOD_HOURS,
                               pl.DataFrame({"period": list(_split), "value": list(_split.values())},
                                            schema={"period": pl.Utf8, "value": pl.Float64}))
        # Written for every sub-solve, as the level Provider is shared by the iters of a level.
        sub_solve_provider.put(RUN_CALENDAR_KEY, run_calendar)
        sub_solve_provider.put(RUN_EXISTING_COHORT_KEY, run_existing_cohort)
        # Whether this sub-solve leaves the period_total user constraints out (a roll of a rolling solve that
        # does not realize whole periods in one roll); written for every sub-solve, the Provider is shared.
        sub_solve_provider.put(_provider_keys.SOLVE_DATA_USER_CONSTRAINT_PERIOD_TOTAL_OFF,
                               pl.DataFrame({"value": [solve in state.solve.period_total_off_solves]},
                                            schema={"value": pl.Boolean}))
        sub_solve_provider.put(_provider_keys.SOLVE_DATA_STORAGE_SOLVE_AT_MODEL_END,
                               pl.DataFrame({"value": [storage_solve_at_model_end[i]]}, schema={"value": pl.Boolean}))
        sub_solve_provider.put(_provider_keys.SOLVE_DATA_STORAGE_RP_CHAIN_AT_MODEL_END,
                               pl.DataFrame({"value": [storage_rp_chain_at_model_end[i]]},
                                            schema={"value": pl.Boolean}))
        _rp_window = state.solve.rp_storage_window_for(cs)
        sub_solve_provider.put(_provider_keys.SOLVE_DATA_RP_STORAGE_WINDOW,
                               pl.DataFrame({"value": [] if _rp_window is None else [_rp_window]},
                                            schema={"value": pl.Float64}))
        pb_time, pb_succ = make_period_block(active_time_lists[solve])
        solve_writers.emit_period_block(
            pb_time, pb_succ,
            provider=sub_solve_provider,
        )

        if _mem_cp is not None:
            _mem_cp("prep_timeline_writers_done",
                    "prep: timeline writers done")

        state.logger.debug("Creating period data")
        solve_writers.emit_period_years(
            period__branch_lists[solve],
            solve_period_history[complete_solve[solve]],
            str(wf / "solve_data/period_with_history.csv"),
            provider=sub_solve_provider,
        )
        # realized_invest_periods, or (when it is empty and the solve has
        # both invest_periods and realized_periods) the realized_periods
        # that are also invest_periods (#319).  One source with the
        # investment-overlap warning: ``effective_realized_invest_periods``.
        _cs_name = complete_solve[solve]
        solve_writers.emit_periods(
            _cs_name,
            {_cs_name: [
                (p, p) for p in effective_realized_invest_periods(
                    _cs_name,
                    realized_invest_periods=state.solve.realized_invest_periods,
                    invest_periods=state.solve.invest_periods,
                    realized_periods=state.solve.realized_periods,
                )
            ]},
            str(wf / "solve_data/realized_invest_periods_of_current_solve.csv"),
            provider=sub_solve_provider,
        )
        sub_solve_provider.put(
            _provider_keys.SOLVE_DATA_INVEST_PERIODS_OF_CURRENT_SOLVE,
            solve_writers.derive_periods(
                complete_solve[solve], state.solve.invest_periods,
            ),
        )
        # The recourse switch (investments branch after the reveal: SolveConfig.recourse_invest), so the
        # derived/model layers can gate the recourse feature through the provider/workdir (they hold no
        # SolveConfig).  Absent CSV == flag-off.
        solve_writers.emit_stochastic_invest_method(
            "recourse" if state.solve.recourse_invest(complete_solve[solve]) else "none",
            str(wf / "solve_data/stochastic_invest_method.csv"),
            provider=sub_solve_provider,
        )

        years_rep = state.solve.solve_period_years_represented[
            complete_solve[solve]
        ]
        if not years_rep:
            years_rep = [
                (pt[0], 1)
                for pt in state.solve.timesets_used_by_solves[
                    complete_solve[solve]
                ]
            ]
        solve_writers.emit_years_represented(
            period__branch_lists[solve],
            years_rep,
            str(wf / "solve_data/p_years_represented.csv"),
            provider=sub_solve_provider,
        )
        solve_writers.emit_period_years(
            period__branch_lists[solve],
            years_rep,
            str(wf / "solve_data/p_discount_years.csv"),
            provider=sub_solve_provider,
        )
        solve_writers.emit_current_solve(
            solve, str(wf / "solve_data/solve_current.csv"),
            provider=sub_solve_provider,
        )

        if _mem_cp is not None:
            _mem_cp("prep_period_writers_done",
                    "prep: period writers done")

        # ---- LP scaling: emit user-set row-scaling state.  The objective
        # scale (``solve_data/scale_the_objective``) is emitted by the
        # orchestrator when it resolves the value the LP is built with
        # (``_orchestration._steps._emit_provider_obj_scale``).
        solve_writers.emit_p_use_row_scaling(
            solve,
            state.solve.use_row_scaling,
            str(wf / "solve_data/p_use_row_scaling.csv"),
            provider=sub_solve_provider,
        )

        if _mem_cp is not None:
            _mem_cp("prep_scaling_done", "prep: scaling done")

        solve_writers.emit_first_steps(
            active_time_lists[solve],
            str(wf / "solve_data/first_timesteps.csv"),
            provider=sub_solve_provider,
        )
        solve_writers.emit_last_steps(
            active_time_lists[solve],
            str(wf / "solve_data/last_timesteps.csv"),
            provider=sub_solve_provider,
        )

        state.logger.debug("Create realized timeline")
        solve_writers.emit_realized_dispatch(
            realized_time_lists[solve],
            complete_solve[solve],
            state.solve.realized_periods.get(complete_solve[solve], []),
            provider=sub_solve_provider,
        )
        solve_writers.emit_fan_label_steps(
            committed_in_fan_frames.get(solve),
            label_step_frames.get(solve),
            provider=sub_solve_provider,
        )
        # A roll of a stochastic planning stage ties across its forecasts what its stage fixes (m4/spec.md).
        solve_writers.emit_market_ties(
            market_tie_frames.get(solve), (market_stage(state.solve, complete_solve[solve]).fixes
                                           if solve in market_tie_frames else None),
            provider=sub_solve_provider)
        # Solve (1) of separate_dispatch (single or rolling: the stochastic solve a realization solve follows) ties
        # across its forecasts only the units online of the _fix_in_uc units (``_non_anticipativity.na_role``).
        _plan = realization_plans.get(solve)
        solve_writers.emit_na_online_fix_in_uc(
            _plan is not None and _plan.realization_solve is not None
            and state.solve.dispatch_realization_method_for(complete_solve[solve]) == "separate_dispatch",
            provider=sub_solve_provider,
        )
        solve_writers.emit_plan_timesteps(
            plan_time_lists[solve],
            complete_solve[solve],
            state.solve.plans_to_lower_solve_periods.get(complete_solve[solve], []),
            provider=sub_solve_provider,
        )
        solve_writers.emit_delayed_durations(
            active_time_lists[solve],
            complete_solve[solve],
            state.solve.delay_durations,
            provider=sub_solve_provider,
        )

        if _mem_cp is not None:
            _mem_cp("prep_step_writers_done",
                    "prep: step + realized + fix_storage + delayed writers done")

        state.logger.debug("Possible stochastics")
        solve_writers.emit_branch__period_relationship(
            period__branch_lists[solve],
            str(wf / "solve_data/period__branch.csv"),
            provider=sub_solve_provider,
        )
        _branch_weights = solve_writers.emit_branch_weights_and_map(
            complete_solve[solve],
            active_time_lists[solve],
            solve_branch__time_branch_lists[solve],
            branch_start_time_lists[solve],
            period__branch_lists[solve],
            state.solve.stochastic_branches,
            provider=sub_solve_provider,
            branch_rows=_realization_tail.plan_branch_rows(state.solve, solve),
        )
        _tail = state.solve.roll_tail_plan.get(solve)
        if _tail is not None:
            # G2b: every forecast of a realization roll has its own branch weight.
            _realization_tail.check_tail_weights(
                solve, _tail, solve_branch__time_branch_lists[solve], _branch_weights)
        # Every period from the fan onwards reads the forecast made at the
        # fan's analysis time, in a single solve and in a roll alike, never a
        # forecast made later (``_pdt_lookup`` "Which forecast a branch
        # period reads").
        # The periods that read a realized branch flattened (3.7, 3.8) have ``flat`` rows.
        solve_writers.emit_branch_time_start(
            branch_time_start_lists.get(solve, []),
            provider=sub_solve_provider,
        )
        solve_writers.emit_first_and_last_periods(
            active_time_lists[solve],
            state.solve.timesets_used_by_solves[complete_solve[solve]],
            period__branch_lists[solve],
            provider=sub_solve_provider,
        )

        if _mem_cp is not None:
            _mem_cp("prep_branch_writers_done",
                    "prep: branch + first_and_last_periods writers done")

        # ---- Storage fixing from upper level ----
        storage_fix_values_exist = parent_roll.get(solve) is not None and bool(
            state.solve.plan_periods_handed(complete_solve[parent_roll[solve]], complete_solve[solve]))

        matching_rows: list[tuple[str, str, str]] = []
        if storage_fix_values_exist:
            state.logger.info("Nested timeline matching")
            matching_map = stochastic_solver.write_timeline_matching_map(
                active_time_lists[parent_roll[solve]],
                active_time_lists[solve],
                complete_solve[parent_roll[solve]],
                complete_solve[solve],
                period__branch_lists[solve],
            )
            with open(
                wf / "solve_data/timeline_matching_map.csv", "w", encoding="utf-8", newline=""
            ) as realfile:
                writer = csv.writer(realfile)
                writer.writerow(["period", "step", "upper_step"])
                for (period, step), upper_step in matching_map.items():
                    writer.writerow([period, step, upper_step])
                    matching_rows.append((str(period), str(step), str(upper_step)))
        else:
            with open(wf / "solve_data/timeline_matching_map.csv", "w", encoding="utf-8") as realfile:
                realfile.write("period,step,upper_step\n")
        # The same rows in the Provider: the fix_price reference-price derive reads the Provider only (the disk file
        # stays for the csv dump); written every iter, the level Provider being shared by the iters of a level.
        sub_solve_provider.put(
            _provider_keys.SOLVE_DATA_TIMELINE_MATCHING_MAP,
            pl.DataFrame(matching_rows, schema={"period": pl.Utf8, "step": pl.Utf8, "upper_step": pl.Utf8},
                         orient="row"))

        # Aggregate timeseries when step size changes between solves.
        if previous_complete_solve != complete_solve[solve]:
            state.logger.debug(
                "Aggregating timeline and parameters for the new step size"
            )
            # Step 2.5-E Phase C — route averaged-timeseries reads /
            # writes through the cascade-input Provider so the
            # ``solve_data/pt_*`` frames persist across every sub-solve
            # belonging to the same ``complete_solve``.  Legacy code
            # relied on the on-disk ``solve_data/pt_*.csv`` files
            # remaining valid for all rolls of one ``complete_solve``;
            # in Provider-land the equivalent is keeping the frames on
            # the cascade-input Provider so each fresh sub-solve
            # Provider seeds them at the top of its iter (line 444).
            aggregated_keys = state.timeline.create_averaged_timeseries(
                complete_solve[solve], state.solve, state.logger,
                provider=cascade_input_provider,
                work_folder=wf,
            )
            # Mirror every frame the aggregation wrote (pt_* / pbt_* /
            # pdt_* / the energy-margin adder / the base steps / the
            # full-timeline inflow) onto the current sub-solve Provider
            # too: this iter's readers must find them, and a level
            # Provider seeded before this aggregation (or cached from an
            # earlier iter) would otherwise keep the earlier frames.
            for _key in aggregated_keys:
                sub_solve_provider.put(_key, cascade_input_provider.get(_key))
        previous_complete_solve = complete_solve[solve]

        # ---- Block data (node -> new_stepduration group) ----
        # Δ.31: thread the per-sub-solve Provider so the reads find the ``input/*.csv`` frames in memory.  The
        # model's coarse-group frames are built from this layout, so a failure here is an error.
        emit_block_data_for_solve(
            solve=complete_solve[solve],
            solve_config=state.solve,
            timeline_config=state.timeline,
            work_folder=wf,
            active_time_list=active_time_lists[solve],
            default_jump_list=jump_lists[solve],
            provider=sub_solve_provider,
            emit_provider=sub_solve_provider,
        )

        first_of_nested_level = solve in state.solve.first_of_complete_solve
        last_of_nested_level = solve in state.solve.last_of_solve

        # Phase 4.1j — the parent-to-child fix_storage hand-off is now
        # carried exclusively by the typed ``handoff/*`` Provider keys
        # seeded at iteration start by the parent-handoff translator
        # (Phase 4.1e).  The legacy shutil.copy archive path and the
        # in-memory carrier fallback that wrote to the now-dead
        # ``solve_data/fix_storage_*`` Provider keys have been deleted;
        # all downstream consumers (preprocess/flex_data/, params/_derived/,
        # _arc_unions.py, _per_solve.py) consult ``handoff/*``.

        solve_writers.emit_solve_status(
            first_of_nested_level, last_of_nested_level,
            nested=True,
            provider=sub_solve_provider,
        )
        last = i == len(solves) - 1
        solve_writers.emit_solve_status(
            first, last,
            provider=sub_solve_provider,
        )
        if i == 0:
            first = False
            solve_writers.emit_empty_investment_file(
                provider=sub_solve_provider,
            )
            solve_writers.emit_empty_storage_fix_file(
                provider=sub_solve_provider,
            )
            solve_writers.emit_headers_for_empty_output_files(
                str(wf / "solve_data/costs_discounted.csv"),
                "param_costs,costs_discounted",
                provider=sub_solve_provider,
            )
            solve_writers.emit_headers_for_empty_output_files(
                str(wf / "solve_data/co2.csv"),
                "param_co2,model_wide",
                provider=sub_solve_provider,
            )
            solve_writers.emit_headers_for_empty_output_files(
                str(wf / "solve_data/period_capacity.csv"),
                "period",
                provider=sub_solve_provider,
            )

        # ---- Representative-period / timeset weights ----
        timesets_used = state.solve.timesets_used_by_solves.get(
            complete_solve[solve], []
        )
        active_timeset_names = [ts for _, ts in timesets_used]
        # Phase C — silent degrade.  Replaces the Phase 5 strict check.
        # When the active timeset has no representative_period_weights,
        # rewrite the per-solve provider's node__storage_binding_method
        # so the three ``*_blended_weights`` variants degrade to their
        # non-RP equivalents for THIS solve only.  Same storage entity
        # can now legitimately drive both an RP-active investment solve
        # and a chronological dispatch solve back-to-back.
        _downgrade_rp_methods_for_non_rp_solve(
            solve=solve,
            complete_solve_name=complete_solve[solve],
            roll_index=i,
            active_timeset_names=active_timeset_names,
            rp_weights=state.timeline.rp_weights,
            provider=sub_solve_provider,
            logger=state.logger,
        )
        # Rolling over representative periods is not supported; cycles that link the representative periods
        # without their weights are warned about.
        _reject_rolling_rp(state=state, complete_solve_name=complete_solve[solve],
                           active_timeset_names=active_timeset_names)
        _reject_rolling_with_gaps(state=state, complete_solve_name=complete_solve[solve],
                                  complete_active_time_list=complete_active_time_lists)
        _warn_plain_cyclic_in_rp_solve(complete_solve_name=complete_solve[solve],
                                       active_timeset_names=active_timeset_names,
                                       rp_weights=state.timeline.rp_weights, provider=sub_solve_provider)
        _reject_plain_forward_in_rp_solve(complete_solve_name=complete_solve[solve],
                                          active_timeset_names=active_timeset_names,
                                          rp_weights=state.timeline.rp_weights, provider=sub_solve_provider)
        # fix_start_end ignores a cyclic binding method: after the downgrades, on the same frame.
        _fix_start_end_chains_forward(solve=solve, provider=sub_solve_provider, logger=state.logger,
                                      complete_solve_name=complete_solve[solve], logged=_logged_fix_start_end_blocks,
                                      rp=any(ts in state.timeline.rp_weights for ts in active_timeset_names),
                                      mixed=not all(ts in state.timeline.rp_weights for ts in active_timeset_names))
        # A rolling solve uses bind_within_timeblock as bind_within_period (each period is one timeblock there).
        _timeblock_binds_within_period_in_roll(state=state, complete_solve_name=complete_solve[solve],
                                               active_timeset_names=active_timeset_names,
                                               provider=sub_solve_provider)
        for ts_name in active_timeset_names:
            if (
                ts_name in state.timeline.rp_weights
                and ts_name in state.timeline.timeset_weights
            ):
                message = (
                    f"Timeset '{ts_name}' has both "
                    "representative_period_weights and timeset_weights set. "
                    "Pick one: use representative_period_weights for RP "
                    "scenarios and timeset_weights for non-RP per-step "
                    "weighting."
                )
                state.logger.error(message)
                raise FlexToolConfigError(message)

        # Representative periods: every period of the solve whose timeset has representative_period_weights
        # gets its own rp data (weights, blocks, base-period chain), in the solve's period order; periods
        # without representative periods keep their timeset_weights.  The across-solve blended variants chain
        # the periods in the order of the solve's step jumps (rp_period_previous), like bind_within_solve /
        # bind_forward_only chain v_state.
        # A forecast branch period has the timeset of the period it branches from (one shared rp mapping for
        # every branch); a fan's period label has no steps, is not in the period order and gets no rp data.
        _period_order = list(active_time_lists[solve])
        _timeset_of = dict(solve_writers._with_branch_period_timesets(
            timesets_used, period__branch_lists.get(solve, [])))
        rp_periods = [p for p in _period_order if _timeset_of.get(p) in state.timeline.rp_weights]
        # The storage plans this solve hands to the solves it contains, checked before it is solved.
        _check_nested_storage_plan(state=state, complete_solve_name=complete_solve[solve], rp_periods=rp_periods,
                                   provider=sub_solve_provider)
        if rp_periods:
            _check_rp_solve(
                complete_solve_name=complete_solve[solve],
                rp_periods=rp_periods,
                period_order=_period_order,
                provider=sub_solve_provider,
            )
            per_period_inputs = []
            for period_name in rp_periods:
                ts_name = _timeset_of[period_name]
                timeline_name = state.timeline.timesets__timeline[ts_name]
                timeline_steps = [step for step, _dur in state.timeline.timelines.get(timeline_name, [])]
                per_period_inputs.append((
                    period_name,
                    state.timeline.rp_weights[ts_name],
                    state.timeline.timeset_durations[ts_name],
                    timeline_steps,
                ))
            non_rp_time = {p: active_time_lists[solve][p] for p in _period_order if p not in rp_periods}
            extra_weight_rows, _ = solve_writers._compute_timeset_cost_weight_rows(
                non_rp_time, timesets_used, state.timeline.timeset_weights,
                period__branch_lists.get(solve, []),
            )
            solve_writers.emit_rp_data(
                per_period_inputs,
                provider=sub_solve_provider,
                period_previous=_rp_period_previous(
                    jump_lists[solve], active_time_lists[solve], rp_periods, _period_order),
                extra_timestep_weight_rows=extra_weight_rows,
            )
        else:
            # The per-solve downgrade above has already rewritten any blended-weights node to its non-RP
            # equivalent in this solve's provider.  Emit the empty RP scaffolding so downstream consumers
            # don't see missing keys.
            solve_writers.emit_empty_rp_data(
                provider=sub_solve_provider,
            )
            solve_writers.emit_timeset_cost_weight(
                active_time_list=active_time_lists[solve],
                timesets_used_by_solve=timesets_used,
                timeset_weights=state.timeline.timeset_weights,
                provider=sub_solve_provider,
                period__branch=period__branch_lists.get(solve, []),
            )

        state.logger.debug("Starting model creation")

        if timing_recorder is not None:
            roll_setup_seconds = time.perf_counter() - timer_in_solve
            timing_recorder.record(
                "roll_setup",
                solve=solve,
                roll_index=i,
                seconds=roll_setup_seconds,
                t_start=timer_in_solve,
            )

        # Per-roll diagnostics handles.
        state.current_scale_solve_name = solve
        state.current_roll_index = i

        # Per-solve preprocessing chain (still authoritative — the
        # override hook intercepts already-ported helpers).  The prior
        # SolveHandoff is fanned into ``handoff/<field>`` Provider keys
        # via :func:`_provider_translators.translate_handoff_to_provider`
        # so cascade consumers go through ``provider.get(K.HANDOFF_X)``
        # — no ``prior_handoff`` parameter is threaded through the
        # cascade (Phase 2 of specs/provider_consolidation.md).
        prior_handoff = (
            state.handoffs.get(last_captured_solve)
            if state.handoffs is not None and last_captured_solve is not None
            else None
        )
        # OC1 rolling separate_dispatch — a dispatch roll takes TWO sources:
        # its PIN (commitment + fixed capacity) from its UC roll (the
        # sequential predecessor), and its ROLL-FORWARD (realized trajectory)
        # from the PREVIOUS dispatch roll.  The handoff dict is keyed by the
        # COMPLETE name, and each roll overwrites its base slot, so the
        # sibling's own complete-name slot still holds disp_{k-1}'s handoff
        # until THIS roll overwrites it at solve end — that is the
        # roll-forward source (None on the first dispatch roll).  Two PARTIAL
        # translates (PIN_FIELDS / ROLL_FORWARD_FIELDS) compose without
        # clobbering.  uc_k itself rolls forward on disp_{k-1} for free
        # (its sequential predecessor IS disp_{k-1} in the interleaved order).
        _rdp_map = getattr(state.solve, "realized_dispatch_parent", {}) or {}
        _is_dispatch_roll = solve in _rdp_map
        if _is_dispatch_roll:
            _provider_translators.translate_handoff_to_provider(
                prior_handoff, sub_solve_provider,
                fields=_provider_translators.PIN_FIELDS,
            )
            _rf_handoff = (
                state.handoffs.get(complete_solve[solve])
                if state.handoffs is not None else None
            )
            _provider_translators.translate_handoff_to_provider(
                _rf_handoff, sub_solve_provider,
                fields=_provider_translators.ROLL_FORWARD_FIELDS,
            )
        else:
            _provider_translators.translate_handoff_to_provider(
                prior_handoff, sub_solve_provider,
            )
        # When nested, the parent solve's handoff supplies what the parent imposes on this sub-solve
        # (PIN_FIELDS: realised investment / existing / divest, fixed online, the nested storage fix): a partial
        # translate that lands after the sequential one.  The roll-forward carriers are not the parent's (a storage
        # or investment parent realises no dispatch, so its frames are empty or stale): they are routed below.
        parent_handoff = (
            state.handoffs.get(_parent_complete_for_carriers)
            if state.handoffs is not None and _parent_complete_for_carriers is not None
            else None
        )
        if parent_handoff is not None and not _is_dispatch_roll:
            _provider_translators.translate_handoff_to_provider(
                parent_handoff, sub_solve_provider,
                fields=_provider_translators.PIN_FIELDS,
            )
        # The roll-forward carriers tied to the realised end are routed, not taken from the sequential / parent
        # handoff: the latest state realised before this sub-solve at its nesting level or deeper (_carry_routing;
        # none → the sub-solve is the first of its level: storage starts from fix_start, units online start free
        # and ramps have no row at the first step).  Both storage keys hold the same frame; the override translate below still wins.  The
        # running totals (cumulative_*) stay with the sequential predecessor, which passes them on.
        carry_router.start(solve)
        _first_step = _carry_routing.first_step(active_time_lists[solve])
        # A nested level starts the nodes its upper solve fixes from the upper plan (borrowed end ⇒ borrowed start):
        # the shallower-state warning of the router does not name them.
        _upper_fixed = set()
        # The periods the upper solve hands its plans for to this solve (plans_to_lower_solve_periods, D20).
        _handed = (state.solve.plan_periods_handed(complete_solve[parent_roll[solve]], complete_solve[solve])
                   if parent_roll.get(solve) is not None else frozenset())
        if parent_handoff is not None:
            _upper_fixed = {str(n) for _f in ("fix_storage_quantity", "fix_storage_usage", "fix_storage_price")
                            for n in (_frame_nodes(getattr(parent_handoff, _f, None)))} | plan_nodes(parent_handoff)
            _upper_fixed |= follow_nodes(parent_handoff, sub_solve_provider, _handed)
            note_long_duration(state=state, complete_solve_name=complete_solve[solve],
                               parent_complete=complete_solve.get(parent_roll.get(solve)),
                               parent_handoff=parent_handoff, store=_rolling_storage)
            check_plan_periods(state=state, solve=solve, complete_solve_name=complete_solve[solve],
                               parent=parent_roll.get(solve),
                               parent_complete=complete_solve.get(parent_roll.get(solve)),
                               parent_handoff=parent_handoff, active_time_lists=active_time_lists)
        _routed_state = carry_router.roll_end_state(solve, _first_step, quiet=_upper_fixed)
        _is_rp_solve = any(ts in state.timeline.rp_weights for ts in active_timeset_names)
        if state.solve.solve_modes.get(complete_solve[solve]) == "rolling_window" and not _is_rp_solve:
            _restore_methods(_rolling_storage, _level_key, sub_solve_provider)
        _routed_state = _borrow_upper_start(
            state=state, solve=solve, complete_solve_name=complete_solve[solve], parent=parent_roll.get(solve),
            parent_handoff=parent_handoff, provider=sub_solve_provider, routed_state=_routed_state,
            active_time_lists=active_time_lists, time_index=_time_index, model_start=_model_start,
            is_rp=_is_rp_solve, store=_rolling_storage, handed=_handed,
            period_branch=period__branch_lists[solve])
        # An upper-level fix restated at the horizon end: the level interpolated inside an upper step, the fix_usage
        # cap cumulative over the instance.
        _nested_rows = _nested_end_rows(
            solve=solve, parent=parent_roll.get(solve), parent_handoff=parent_handoff,
            active_time_lists=active_time_lists, time_index=_time_index, instance=_instance_of[solve],
            store=_rolling_storage, period_branch=period__branch_lists[solve],
            rolling=state.solve.solve_modes.get(complete_solve[solve]) == "rolling_window",
            provider=sub_solve_provider, complete_active_time_list=complete_active_time_lists,
            at_model_end=storage_solve_at_model_end[i], handed=_handed)
        # The CO2 limits of this roll from the plan of the solve that contains it (co2_max_nested_method).
        co2_plan_quota(
            state=state, solve=solve, complete_solve_name=complete_solve[solve], parent=parent_roll.get(solve),
            parent_complete=complete_solve.get(parent_roll.get(solve)), parent_handoff=parent_handoff,
            active_time_lists=active_time_lists, complete_active_time_list=complete_active_time_lists,
            period_branch=period__branch_lists[solve], time_index=_time_index, provider=sub_solve_provider,
            warned=_co2_plan_warned)
        # A later solve of a sequence that reaches the end of the model returns the free start the model began
        # forward chains at (the rolls of a rolling solve do so in _anchor_cyclic_in_rolling).
        if state.solve.solve_modes.get(complete_solve[solve]) != "rolling_window":
            _nested_rows += _sequence_match_rows(
                provider=sub_solve_provider, routed_state=_routed_state, store=_rolling_storage,
                at_model_end=storage_solve_at_model_end[i] or storage_rp_chain_at_model_end[i],
                upper_fixed=_upper_fixed, solve=complete_solve[solve], level=carry_router.nesting_level(solve))
        # Rolling bind_within_solve: carry from roll to roll, the horizon-end anchor and the closing rolls' closure.
        _anchor_cyclic_in_rolling(
            state=state, solve=solve, complete_solve_name=complete_solve[solve], instance=_instance_of[solve],
            level_key=_level_key, provider=sub_solve_provider, routed_state=_routed_state,
            closing=storage_solve_at_solve_end[i], instance_at_model_end=_instance_at_model_end[_instance_of[solve]],
            nested_fixed=(_frame_nodes(getattr(parent_handoff, "fix_storage_quantity", None))
                          | _frame_nodes(getattr(parent_handoff, "fix_storage_usage", None))
                          | plan_nodes(parent_handoff) | follow_nodes(parent_handoff, sub_solve_provider, _handed))
            if parent_handoff is not None else set(),
            store=_rolling_storage, is_rp=_is_rp_solve, active_time_list=active_time_lists[solve],
            complete_active_time_list=complete_active_time_lists, period_branch=period__branch_lists[solve],
            extra_rows=_nested_rows, nested_any=_upper_fixed, level=carry_router.nesting_level(solve))
        for _key in (_provider_keys.HANDOFF_ROLL_END_STATE, _provider_keys.HANDOFF_UPWARD_ROLL_END_STATE):
            sub_solve_provider.put(
                _key, _routed_state if _routed_state is not None
                else _provider_translators._empty_handoff_frame(_key))
        _windows = carry_router.window_start_state(solve, _first_step, quiet=_upper_fixed)
        sub_solve_provider.put(_provider_keys.HANDOFF_WINDOW_START_STATE, _windows if _windows is not None else
                               _provider_translators._empty_handoff_frame(_provider_keys.HANDOFF_WINDOW_START_STATE))
        _realized = carry_router.window_realized(solve, _first_step, quiet=_upper_fixed)
        sub_solve_provider.put(_provider_keys.HANDOFF_WINDOW_REALIZED, _realized if _realized is not None else
                               _provider_translators._empty_handoff_frame(_provider_keys.HANDOFF_WINDOW_REALIZED))
        _history = carry_router.holding_history(solve, _first_step, quiet=_upper_fixed)
        sub_solve_provider.put(_provider_keys.HANDOFF_HOLDING_HISTORY, _history if _history is not None else
                               _provider_translators._empty_handoff_frame(_provider_keys.HANDOFF_HOLDING_HISTORY))
        _step_carriers = carry_router.step_carriers(solve, _first_step)
        _provider_translators.translate_handoff_to_provider(
            _carry_routing.RoutedCarriers(_step_carriers), sub_solve_provider,
            fields=frozenset(_carry_routing.STEP_FIELDS),
        )
        # The processes the routed carriers' producer left without online variables: a solve that keeps online
        # variables starts the ramp and the commitment of those units cold (preprocess._reduce_detail).
        state.current_carry_online_left_out = _step_carriers["online_left_out"]
        # A roll of a market stage holds the unexpired fixes of the earlier planning rolls that cover its steps.
        _market_roll = state.current_market_roll = state.solve.market_rolls.get(solve)
        # A stochastic roll reads the realized timeline of its design at its steps and holds each fix in every
        # forecast (_fix_ledger.on_timeline / spread_to_periods).
        _labels = forecast_labels(period__branch_lists.get(solve, []))
        _held_fixes = None
        if _ledgers is not None:
            _fixes = None
            if _market_roll is not None:
                _ledgers[_market_roll.design].expire(_market_roll.decision)
                _held_fixes = _ledgers[_market_roll.design].read(on_timeline(active_time_lists[solve], _labels))
                _fixes = spread_to_periods(_held_fixes, active_time_lists[solve], _labels)
            # A realization roll releases the reserves with realization_release_method release at its realized steps.
            put_market_fixes(sub_solve_provider, _fixes, realized_steps(realized_time_lists.get(solve, {}))
                             if _market_roll is not None and _market_roll.realization else None)
        # Phase 5b — external overrides shadow handoff via the
        # ``override/*`` Provider layer.  The callable is set by
        # external code wrapping the runner (file-watch / ZeroMQ /
        # etc.); default is None (no overrides).  Lands AFTER the
        # sequential + parent handoff translators so override values
        # take precedence in ``read_handoff_frame`` consumers
        # (Phase 5a infrastructure).  If the callable raises, the
        # exception propagates — external code owns clean error
        # reporting.
        _override_provider = getattr(state, "override_provider", None)
        if _override_provider is not None:
            overrides = _override_provider()
            if overrides:
                _provider_translators.translate_overrides_to_provider(
                    overrides, sub_solve_provider,
                )
                state.logger.info(
                    f"[override] applied {len(overrides)} keys at "
                    f"iter={i} solve={complete_solve[solve]}"
                )
                state.logger.debug(
                    f"[override] keys: {sorted(overrides.keys())}"
                )
        _phase_timing = (
            os.environ.get("FLEXTOOL_PHASE_TIMING") == "1"
            and timing_recorder is not None
        )
        _t_preproc_start = time.perf_counter() if _phase_timing else 0.0
        if _mem_cp is not None:
            _mem_cp("prep_before_solve_time_dispatcher",
                    "prep: block + rp/timeset + status + empty writers done")
        # Step 1-f — preprocessing emits directly into
        # ``sub_solve_provider`` via the threaded ``provider=`` keyword;
        # the Provider is the sole in-memory carrier.
        preprocessing_solve_time.run(
            state, complete_solve[solve],
            provider=sub_solve_provider,
        )
        if _mem_cp is not None:
            _mem_cp("prep_solve_time_dispatcher_done",
                    "prep: _solve_time.run (per-solve sets + params dispatcher) done")
        _warn_rolling_blocks_chained(state, complete_solve[solve], solve, active_time_lists[solve],
                                     complete_active_time_lists, sub_solve_provider, _warned_rolling_blocks)
        # Step 1-f — Provider stash on state.  Read by
        # ``_PolarHighCascadeSolver.run`` to thread through into
        # ``load_flextool`` / ``write_outputs_for_solve`` /
        # ``build_handoff_from_solution``.  Replaces any prior
        # sub-solve's Provider (per-sub-solve memory discipline).
        state.current_provider = sub_solve_provider
        if _phase_timing:
            timing_recorder.record(
                "per_iter",
                subphase="preprocessing",
                solve=complete_solve[solve],
                roll_index=i,
                seconds=time.perf_counter() - _t_preproc_start,
                t_start=_t_preproc_start,
            )

        # Phase 6b — opt-in source-tagging audit dump.  When
        # ``FLEXTOOL_AUDIT_SOURCES=1`` is set in the environment, append
        # every Provider key carrying a non-None source tag to
        # ``<work_folder>/audit_sources.log``.  The override translator
        # tags its writes with ``source="external_override"`` (Phase 6a);
        # other writes leave the source slot empty, so the log captures
        # exactly the externally-injected entries for the just-completed
        # preprocessing pass.  Append mode accumulates across sub-solves.
        if os.environ.get("FLEXTOOL_AUDIT_SOURCES") == "1":
            _provider_translators.dump_provider_sources(
                sub_solve_provider,
                wf / "audit_sources.log",
                complete_solve[solve],
            )

        # Phase 4 (Gap F) — expose the upper-level (nesting) parent's
        # complete solve name so ``_PolarHighCascadeSolver.run`` can look the
        # parent's :class:`SolveHandoff` up out of ``state.handoffs`` and
        # pass it to ``build_handoff_from_solution`` (which uses it to skip
        # the workdir's ``fix_storage_{price,usage}.csv`` reads).  Resets
        # to None for top-level solves.
        _parent_solve = parent_roll.get(solve)
        state.current_parent_complete = (
            complete_solve.get(_parent_solve) if _parent_solve else None
        )

        # Tell the solver to emit the four per-iter phase checkpoints
        # (FlexData built / Matrix built / Solver / Outputs written) on
        # EVERY iter, so each roll/solve reports its own deltas rather
        # than aggregating across the whole level group.  This makes the
        # per-roll time/memory breakdown visible between solves (the
        # ``Solve cleanup`` snapshot above closes each boundary).
        state.emit_phase_checkpoints_this_iter = True
        # Phase 2 — expose the current iter's position in the level_keys
        # sequence so the per-solve callback can decide whether to retain
        # or drop this level's ``Solution.highs`` / ``flex_data_provider``
        # after the per-iter writers run.
        state._current_iter_index = i
        state._current_level_key = _level_key
        # A committed window reaching into a forecasts-only fan must be realized by some solve when a later solve
        # continues from it (checked on the built FlexData, before the LP).
        state.current_committed_window_check = (solve, realization_plans.get(solve), i < len(all_solves) - 1)
        _run_record = run_record.active()
        _run_record.solve_started(solve, complete_solve[solve], i, _log_anchor)
        exit_status = solver.run(complete_solve[solve])
        _run_record.solve_finished(exit_status)
        state.current_committed_window_check = None
        state.emit_phase_checkpoints_this_iter = False
        state.current_parent_complete = None
        state.current_scale_solve_name = None
        state.current_roll_index = None

        if exit_status == 0:
            state.logger.debug("Success!")
            state.logger.debug(
                "------------------------------------------------------------"
                "-------------------------------"
            )
        else:
            message = f"Error: {exit_status}"
            state.logger.error(message)
            raise FlexToolSolveError(message)

        # ---- mod-phase timing ingest (legacy diagnostic) ----
        if timing_recorder is not None:
            mod_phases_path = wf / "solve_data" / "mod_phases.csv"
            if mod_phases_path.exists():
                try:
                    with open(mod_phases_path, encoding="utf-8") as _mp:
                        _reader = csv.DictReader(_mp)
                        for _row in _reader:
                            try:
                                _seconds = float(
                                    _row.get("seconds", "") or 0.0
                                )
                            except ValueError:
                                continue
                            _phase_name = (_row.get("phase") or "").strip()
                            if not _phase_name:
                                continue
                            timing_recorder.record(
                                "solve",
                                subphase=f"mod_{_phase_name}",
                                solve=complete_solve[solve],
                                roll_index=i,
                                seconds=_seconds,
                            )
                except Exception as _exc:  # diagnostic only
                    state.logger.debug(
                        f"mod_phases ingest failed for "
                        f"{complete_solve[solve]}: {_exc}"
                    )

        # In-memory handoff bookkeeping.  ``solver.run`` deposits a
        # polar_high-derived ``SolveHandoff`` into ``state.handoffs`` via
        # ``build_handoff_from_solution``.  Phase 3 of
        # specs/provider_consolidation.md deleted the legacy
        # ``capture_post_solve`` constructor — nothing reads from disk
        # to overwrite that handoff.
        if state.handoffs is not None:
            _own_handoff = state.handoffs.get(complete_solve[solve])
            # A roll of a planning stage of a market design (not its realization) is never a predecessor: the next
            # sub-solves continue from the realized state (the sequential handoff and the routed carriers of the
            # realization rolls, _market_clock).
            _planning = is_planning_stage(state.solve, complete_solve[solve])
            if not _planning:
                last_captured_solve = complete_solve[solve]
                state.last_captured_solve = last_captured_solve
                carry_router.record(solve, _own_handoff)
            if _market_roll is not None:
                # The fixes this roll lowered stay lowered (_fix_ledger.FixLedger.lower), those it released for the
                # rest of their window go (FixLedger.release), then a planning roll writes its own.
                # A forecast's own lowering is not written back (_fix_ledger.on_realized_cells).
                _yielded = state.current_fix_lowered or {}
                _timeline = on_timeline(active_time_lists[solve], _labels)
                _ledgers[_market_roll.design].lower(on_realized_cells(_yielded.get("lowered"), _labels), _timeline)
                _ledgers[_market_roll.design].release(on_realized_cells(_yielded.get("released"), _labels), _timeline)
                state.current_fix_lowered = None
            if _planning:
                # A stochastic planning roll writes its reference forecast under the fan's label (tied over the
                # delivery window), not the cells an earlier fix held (each forecast may have lowered its own copy).
                _ledgers[_market_roll.design].write(
                    _market_roll, schedule_on_timeline(getattr(_own_handoff, "stage_schedule", None),
                                                       active_time_lists[solve], _labels, _held_fixes), _timeline)
            _record_roll_starts(_rolling_storage, solve, _own_handoff)
            _record_scope_starts(_rolling_storage, solve, _own_handoff, period__branch_lists[solve])
            _record_usage(_rolling_storage, _instance_of[solve], _own_handoff, period__branch_lists[solve])
            if (not _planning and _first_step is not None
                    and _time_index.position(*_first_step) == _model_start):
                _record_model_start(_rolling_storage, _own_handoff, _routed_state,
                                    level=carry_router.nesting_level(solve))
            _check_borrowed_start(_rolling_storage, solve, complete_solve[solve], _own_handoff)
            log_plan_shortfall(solve=solve, complete_solve_name=complete_solve[solve],
                               parent_complete=complete_solve.get(parent_roll.get(solve)),
                               handoff=_own_handoff)
            # The solve's own (produced) handoff goes to the ``produced_handoff/*`` keys: the ``handoff/*`` keys
            # keep the carriers this solve consumed, so a LP rebuilt from the post-solve Provider (or from its csv
            # dump) is the LP that was solved — not one that starts from the solve's own end state.  The dump still
            # shows the final cumulative totals of the roll (``produced_handoff/cumulative_commodity.csv``).  The
            # next iteration's translator reads ``state.handoffs`` directly.
            if _own_handoff is not None:
                _provider_translators.translate_produced_handoff_to_provider(
                    _own_handoff, sub_solve_provider,
                )

        # ---- Scaling report — handled by the orchestrator.
        # The scale output is written by
        # ``_orchestration._steps._write_scale_csv`` (called from
        # the cascade post-solve path in ``_orchestration._cascade``).
        # The duplicate native call site was removed in Tier 4
        # Commit 4 since the orchestrator's call uses the modern
        # ``flex_data`` / ``Solution`` API and emits the same
        # ``solve_data/scaling_report.txt`` artifact with identical
        # base-name deduplication.

        # Phase 4.1l — the post-solve fix_storage carrier refresh that
        # used to fan the wide ``SolveHandoff.fix_storage`` frame into
        # per-metric ``solve_data/fix_storage_*`` Provider keys is
        # retired.  The narrow ``handoff/fix_storage_{quantity,price,
        # usage}`` keys are seeded directly by the iteration-start
        # parent-handoff translator from the three narrow SolveHandoff
        # fields; no post-solve fan-out is required.

        # Phase 4.1a — the ladder rolling accumulators
        # (``cumulative_commodity`` / ``cum_sim_hours``) cross sub-solves
        # via the iteration-start handoff translator
        # (``translate_handoff_to_provider``).  No fan-out needed here:
        # the next iteration reads ``handoff/cumulative_commodity`` /
        # ``handoff/cum_sim_hours`` directly from the typed SolveHandoff.

    if len(state.solve.model_solve) > 1:
        message = (
            "Trying to run more than one model - not supported. The results "
            "of the first model are retained."
        )
        state.logger.error(message)
        raise FlexToolConfigError(message)
    return 0
