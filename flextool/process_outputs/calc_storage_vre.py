import logging

import numpy as np
import pandas as pd

from flextool.process_outputs._annualize import annualize_dt_to_d
from flextool.process_outputs._solver_noise import snap_within

_logger = logging.getLogger(__name__)


def node_state_change_dt(s, v, unitsize, start=None) -> pd.DataFrame:
    """``(v_state[t] − v_state[t⁻]) · unitsize`` per storage node over ``s.dt_realize_dispatch``; t⁻ is the
    state-change lag of the node's storage_binding_method in the model (``_self_discharge.state_links``).

    A bind_forward_only / bind_within_solve step whose t⁻ is not a realized step (a split realization roll: the
    label's first step keeps the solve's wrap to the last forecast's last step, which the outputs drop) starts from
    the level its solve starts it from (``start``, ``par.node_state_start`` in MWh: the storage start or the roll
    carry).  A step with neither stays NaN."""
    current_idx = s.dtt.droplevel('t_previous')
    # bind_within_period: the previous step in the same period, the first step wrapping to the period's own
    # last step (the model's lag, dtt_within_period; it also continues a split realization roll's seam).
    # Built only when a node uses the method; later sub-solves win on a shared step, as in drop_levels.
    prev_period_idx = current_idx
    methods = s.node__storage_binding_method
    wp_lag = getattr(s, "dtt_within_period", None)
    if (len(current_idx) and wp_lag is not None and len(wp_lag)
            and (methods.get_level_values('method') == 'bind_within_period').any()):
        lag = pd.Series(
            wp_lag.get_level_values('t_previous_within_period'),
            index=pd.MultiIndex.from_arrays(
                [wp_lag.get_level_values('period'), wp_lag.get_level_values('time')], names=['period', 'time']),
        )
        lag = lag[~lag.index.duplicated(keep='last')]
        prev_time = lag.reindex(current_idx).to_numpy(dtype=object)
        times = current_idx.get_level_values('time').to_numpy(dtype=object)
        prev_period_idx = pd.MultiIndex.from_arrays(
            [current_idx.get_level_values('period'), np.where(pd.isna(prev_time), times, prev_time)],
            names=['period', 'time'],
        )
    prev_timeset_idx = (
        s.dtttdt
        .droplevel(['time', 't_previous', 'd_previous', 't_previous_within_solve'])
        .set_names(['period', 'time'])
    )
    prev_forward_only_idx = (
        s.dtttdt
        .droplevel(['period', 'time', 't_previous', 't_previous_within_timeset'])
        .set_names(['period', 'time'])
    )
    # bind_within_solve: dtttdt's predecessor, except where the model's lag differs (dtt_within_solve: with a
    # stochastic fan in the solve's first period, the first step of each root forecast continues from the last step
    # of its own path).  ws_relinked marks those steps of current_idx; ws_prev_idx is their predecessors.
    ws_prev_idx = ws_relinked = None
    ws_lag = getattr(s, "dtt_within_solve", None)
    if (len(current_idx) and ws_lag is not None and len(ws_lag)
            and (methods.get_level_values('method') == 'bind_within_solve').any()):
        ws_key = pd.MultiIndex.from_arrays(
            [ws_lag.get_level_values('period'), ws_lag.get_level_values('time')], names=['period', 'time'])
        keep = ~ws_key.duplicated(keep='last')
        ws_prev = pd.MultiIndex.from_arrays(
            [ws_lag.get_level_values('d_previous')[keep], ws_lag.get_level_values('t_previous_within_solve')[keep]],
            names=['period', 'time'])
        position = ws_key[keep].get_indexer(current_idx)
        if (position >= 0).any():
            ws_relinked = position >= 0
            ws_prev_idx = ws_prev[position[ws_relinked]]
    exclude_idx = s.period__time_first[
        s.period__time_first.get_level_values('period').isin(s.period_first_of_solve)
    ]

    r_state_change = pd.DataFrame(0.0, index=s.dt_realize_dispatch, columns=s.node_state, dtype=float)
    for n in s.node_state:
        if n not in v.state.columns:
            continue

        state_change = pd.Series(0.0, index=current_idx)
        # ``v.state[n]`` is keyed by every (period, time) that appears in
        # any sub-solve's parquet (after the drop_levels dedup), whereas
        # ``current_idx`` is filtered to ``dt_realize_dispatch``.  Align
        # v_current to current_idx so the arithmetic below has the same
        # shape as ``mask`` — otherwise pandas raises
        # "Array conditional must be same shape as self" on rolling /
        # nested-multi-invest scenarios.
        v_current = pd.Series(v.state[n].reindex(current_idx).values, index=current_idx)
        v_prev_period = pd.Series(v.state[n].reindex(prev_period_idx).values, index=current_idx)
        v_prev_timeblock = pd.Series(v.state[n].reindex(prev_timeset_idx).values, index=current_idx)
        v_forward = pd.Series(v.state[n].reindex(prev_forward_only_idx).values, index=current_idx)
        v_start = None
        if start is not None and n in start.columns:
            v_start = pd.Series(start[n].reindex(current_idx).to_numpy(dtype=float) / unitsize[n], index=current_idx)

        # After the single-valued migration (v54), each node appears in
        # ``s.node__storage_binding_method`` with exactly one method string,
        # so at most one of these branches fires per node.  Pre-v54 DBs
        # with array-valued methods were rejected at ingestion
        # (spinedb_backend/_backend.py).  The four if-blocks are left as
        # independent membership checks for readability; their additive
        # form is functionally equivalent to a switch under single-valued
        # semantics.
        if (n, 'bind_forward_only') in s.node__storage_binding_method:
            mask = ~current_idx.isin(exclude_idx)
            v_prev = v_forward if v_start is None else v_forward.fillna(v_start)
            state_change += ((v_current - v_prev) * unitsize[n]).where(mask, 0)

        if (n, 'bind_within_solve') in s.node__storage_binding_method:
            v_within_solve = v_forward
            if ws_prev_idx is not None:
                v_within_solve = v_forward.copy()
                v_within_solve[ws_relinked] = v.state[n].reindex(ws_prev_idx).to_numpy()
            if v_start is not None:
                v_within_solve = v_within_solve.fillna(v_start)
            state_change += (v_current - v_within_solve) * unitsize[n]

        if (n, 'bind_within_period') in s.node__storage_binding_method:
            state_change += (v_current - v_prev_period) * unitsize[n]

        if (n, 'bind_within_timeblock') in s.node__storage_binding_method:
            state_change += (v_current - v_prev_timeblock) * unitsize[n]

        r_state_change[n] = state_change

    return r_state_change


def compute_storage_and_vre(par, s, v, r) -> None:
    """Compute storage state changes, self-discharge, node inflow, VRE potential, and storage usage."""
    step_duration = par.step_duration
    unitsize = par.entity_unitsize

    r.node_state_change_dt = node_state_change_dt(s, v, unitsize, getattr(par, "node_state_start", None))
    # A step whose start is unknown (NaN) makes its period total NaN instead of being skipped by the sum.
    unknown = r.node_state_change_dt.isna()
    if unknown.to_numpy().any():
        cells = unknown.stack()
        _logger.warning(
            "The storage state change is not known at %s: the step continues from a step that is not in the "
            "results, and its solve gives no start level for it.  The period total of the node is left empty.",
            ", ".join(f"node {n} {d}/{t}" for (d, t, n), x in cells.items() if x))
    r.node_state_change_d = r.node_state_change_dt.groupby(level='period').sum().mask(
        unknown.groupby(level='period').any())

    # self_discharge_loss — the loss the balance rows used, per step in MWh (v.self_discharge, written by the
    # engine writer write_v_self_discharge from each solve's own solution).  The dt column is MW (÷ step
    # duration; a coarse step's / block's loss is spread evenly over its steps); the period value is the plain
    # sum over the period's steps (MWh, not annualised).
    sd = getattr(v, "self_discharge", None)
    sd_cols = sd.columns.intersection(v.state.columns) if sd is not None else pd.Index([])
    if len(sd_cols) > 0:
        energy = sd[sd_cols].reindex(v.state.index).fillna(0.0)
        r.self_discharge_loss_dt = energy.div(step_duration, axis=0)
        r.self_discharge_loss_d = energy.groupby('period').sum()
    else:
        lossy = par.node_self_discharge_loss.columns.intersection(v.state.columns)
        if len(lossy) > 0 and (par.node_self_discharge_loss[lossy] != 0).any().any():
            _logger.warning(
                "self-discharge outputs are empty: no v_self_discharge output was written for nodes %s",
                ", ".join(str(c) for c in lossy))
        r.self_discharge_loss_dt = pd.DataFrame(0.0, index=v.state.index, columns=[])
        r.self_discharge_loss_d = r.self_discharge_loss_dt.groupby('period').sum()

    # node_inflow_d — weight each (d, t) by par.timestep_weight (=1.0 with
    # no/uniform timeset_weights → byte-identical) before the period sum,
    # matching the cost-weighted annualisation.  par.node_inflow is already
    # MWh/step, so no step_duration.
    r.node_inflow_d = annualize_dt_to_d(par.node_inflow, par.timestep_weight, par.complete_period_share_of_year)

    # potentialVREgen
    vre_with_sink = s.process_VRE[s.process_VRE.isin(s.process_sink)]
    vre_node_profile = vre_with_sink.join(s.process__node__profile__profile_method)
    vre_node_profile_upper = vre_node_profile[
        vre_node_profile.get_level_values('profile_method').isin(['upper_limit'])
    ]
    vre_profiles_in_use = par.profile[vre_node_profile_upper.get_level_values('profile').unique()]
    profile_level_of_vre_node_profile_upper = vre_node_profile_upper.get_level_values('profile')
    vre_processes_in_use = vre_profiles_in_use[profile_level_of_vre_node_profile_upper]
    vre_processes_in_use.columns = vre_node_profile_upper
    # par.process_availability only carries processes that authored
    # unit/connection.availability.  A profile-driven VRE process typically
    # leaves the availability *parameter* at its 1.0 default and is therefore
    # absent from the frame.  A plain ``.mul`` aligns on the shared 'process'
    # level and drops those columns to NaN, silently zeroing VRE potential /
    # curtailment.  The engine applies availability=1.0 to every unauthored
    # process (model/core/: left-join + fill_null(1.0)); reproduce that here by
    # densifying availability to 1.0 over the VRE process set before the mul.
    vre_procs = vre_processes_in_use.columns.get_level_values('process').unique()
    availability_dt = par.process_availability.reindex(columns=vre_procs).fillna(1.0)
    r.potentialVREgen_dt = (
        vre_processes_in_use
        .mul(availability_dt, level='process')
        .mul(r.entity_all_capacity, axis=1, level=0)
        .droplevel(axis=1, level=['profile', 'profile_method'])
    )
    # A (process, node) flow may carry more than one ``upper_limit`` profile
    # (e.g. an availability profile plus a scheduling upper bound under a
    # ``free_schedule`` alternative).  The engine enforces flow ≤ profile ×
    # capacity for each, so the achievable potential is the tightest (min)
    # cap; collapsing to the min also keeps curtailment = potential − actual
    # ≥ 0.  Only rewrite when duplicates exist so single-profile models stay
    # byte-identical (min-collapse preserves first-seen column order).
    # The floor of the potential (_solver_noise): profile × availability × the floor of the capacity.
    r.potentialVREgen_floor_dt = (
        vre_processes_in_use.abs()
        .mul(availability_dt.abs(), level='process')
        .mul(r.capacity_floor_d, axis=1, level=0)
        .droplevel(axis=1, level=['profile', 'profile_method'])
    )
    if r.potentialVREgen_dt.columns.duplicated().any():
        r.potentialVREgen_dt = (
            r.potentialVREgen_dt.T.groupby(level=['process', 'node'], sort=False).min().T
        )
        r.potentialVREgen_floor_dt = (
            r.potentialVREgen_floor_dt.T.groupby(level=['process', 'node'], sort=False).max().T
        )
    # potentialVREgen_dt is MW (profile × availability × capacity); multiply
    # by step_duration to get MWh per step before summing to MWh per period.
    r.potentialVREgen_d = (
        r.potentialVREgen_dt.mul(step_duration, axis=0).groupby('period').sum()
    )

    # storage_usage_dt: the net use of each fix_usage storage node (storage_nested_method) in each realised step,
    # MWh = (flows out of the node − flows into it) × step_duration, the quantity an upper-level fix_usage caps.
    # Over the realised dispatch steps: the steps of an upper solve's own plans_to_lower_solve_periods
    # (s.dt_plan_timesteps) are reported by the lower solves that realise the same steps (the later solve
    # wins), so the upper solve's planned usage does not reach the outputs; the lower solves' realised usage does.
    usage_nodes = [n for n in s.node if (n, 'fix_usage') in s.node__storage_nested_method]
    flow_cols = r.flow_dt.columns
    sources = flow_cols.get_level_values('source')
    sinks = flow_cols.get_level_values('sink')
    duration = par.step_duration.reindex(r.flow_dt.index, fill_value=0.0).to_numpy(dtype=float)
    r_storage_usage = {}
    for n in usage_nodes:
        out = r.flow_dt.loc[:, sources == n].fillna(0.0).sum(axis=1)
        into = r.flow_dt.loc[:, sinks == n].fillna(0.0).sum(axis=1)
        floor = r.flow_floor_dt.loc[:, (sources == n) | (sinks == n)].fillna(0.0).sum(axis=1)
        r_storage_usage[n] = snap_within(out - into, floor) * duration   # 0 within the flows' floors (_solver_noise)
    r.storage_usage_dt = pd.DataFrame(r_storage_usage, index=r.flow_dt.index, columns=usage_nodes, dtype=float)
    r.storage_usage_dt.columns.name = 'node'
