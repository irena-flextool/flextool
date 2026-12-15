import numpy as np
import pandas as pd

from flextool.process_outputs._solver_noise import capacity_floor, snap_within, step_threshold, step_thresholds

#: Sink label of the start-up draws when they join the flows of a node (calc_costs): a draw is not an arc.
STARTUP_SINK = "__startup__"


def startup_draw_dt(par, s, v, index: pd.Index, *, floor: bool = False) -> pd.DataFrame:
    """The start-up input energy of the units (``unit__inputNode.startup_input_method`` startup_and_input /
    startup_only), per step and (process, node), as the step's average power [MW]: × step_duration gives the MWh
    the step's start-ups take from the node.

        draw[p,n,d,t] = v_startup[p,d,t] · startup_energy[p,n,d] · unitsize[p] / step_duration[d,t]

    The same measure as the model's term (core._conversion._startup_draw), an event at the first fine step of a coarse step.
    It is not a flow: ``r.flow_dt`` (ramps, capacity factors, flow groups, variable costs) leaves it out; the
    consumers that report the energy taken from a node add it (commodity cost, CO2, node balance, unit inputs).
    A step of a solve whose reduce_unit_detail_method left out the online variables has no start-up (NaN): 0
    there, as the section term of ``flow_dt``.  No columns without start-up inputs.  With *floor*: the floor of
    each draw instead (_solver_noise: the start-ups' noise threshold in place of the start-ups)."""
    se = getattr(par, 'process_node_startup_energy', None)
    empty = pd.DataFrame(index=index, columns=pd.MultiIndex.from_tuples([], names=['process', 'node']), dtype=float)
    if se is None or se.empty or len(se.columns) == 0:
        return empty
    starts = v.startup_linear.add(v.startup_integer, fill_value=0)
    cols = se.columns[se.columns.get_level_values('process').isin(starts.columns)]
    if len(cols) == 0:
        return empty
    procs = cols.get_level_values('process')
    su = starts.reindex(index=index, columns=procs)
    if floor:
        threshold = step_threshold(v, 'v_startup_linear', index) + step_threshold(v, 'v_startup_integer', index)
        su = pd.DataFrame(np.repeat(threshold[:, None], len(procs), axis=1), index=index, columns=su.columns)
    left_out = getattr(s, 'reduced_cells', None)
    if left_out:
        su = su.mask(pd.DataFrame(np.repeat(left_out.step_mask('online', index)[:, None], len(procs), axis=1),
                                  index=index, columns=su.columns) & su.isna(), 0.0)
    energy = se[cols].reindex(index.get_level_values('period')).to_numpy()
    if floor:
        energy = np.abs(energy)
    unitsize = par.entity_unitsize.reindex(procs).to_numpy()
    duration = par.step_duration.reindex(index).to_numpy()[:, None]
    out = pd.DataFrame(su.to_numpy() * energy * unitsize / duration, index=index, columns=cols, dtype=float)
    out.columns.names = ['process', 'node']
    return out


def startup_draw_by_node(r) -> pd.DataFrame:
    """``r.startup_draw_dt`` summed per node [MW]: the start-up input taken from each node."""
    draw = getattr(r, 'startup_draw_dt', None)
    if draw is None or draw.empty or len(draw.columns) == 0:
        return pd.DataFrame(index=getattr(draw, 'index', None))
    return draw.T.groupby(level='node').sum().T


def flows_with_startup(r, *, floor: bool = False) -> pd.DataFrame:
    """``r.flow_dt`` with the start-up draws as extra (process, node, ``STARTUP_SINK``) columns: everything a
    process takes from a node (the commodity cost and the CO2 of the inputs).  ``r.flow_dt`` itself without
    start-up draws.  With *floor*: their floors (``r.flow_floor_dt``, ``r.startup_draw_floor_dt``)."""
    flows = r.flow_floor_dt if floor else r.flow_dt
    draw = getattr(r, 'startup_draw_floor_dt' if floor else 'startup_draw_dt', None)
    if draw is None or draw.empty or len(draw.columns) == 0:
        return flows
    extra = draw.reindex(flows.index).copy()
    extra.columns = pd.MultiIndex.from_tuples([(p, n, STARTUP_SINK) for p, n in draw.columns],
                                              names=flows.columns.names)
    return pd.concat([flows, extra], axis=1)


#: The per-step variable families whose noise thresholds ``r.step_thresholds_dt`` holds.
STEP_FAMILIES = ('v_flow', 'v_online_linear', 'v_startup_linear', 'v_shutdown_linear', 'v_reserve', 'v_state')
#: The per-step variables of a process (column level 0 ``process``) that its capacity bounds.
_OPERATION_VARIABLES = ('flow', 'flow_back', 'ramp_up', 'ramp_down', 'reserve', 'online_linear', 'online_integer',
                        'startup_linear', 'startup_integer', 'shutdown_linear', 'shutdown_integer')


def zero_capacity_operation(v, capacity: pd.DataFrame) -> None:
    """In place: the flows, reserves, ramps, units online, start-ups and shut-downs of a process are 0 in a period
    where its capacity (``r.entity_all_capacity``, 0 within its floor) is 0.  ``flow ≤ capacity`` (and online ≤ the units
    that exist) leaves them nothing but solver noise there, which an interior-point solution without crossover can
    hold above its noise floor (dual-degenerate columns).  Empty cells stay empty."""
    if capacity.empty:
        return
    zero = capacity.eq(0.0)
    if not zero.to_numpy().any():
        return
    for name in _OPERATION_VARIABLES:
        frame = getattr(v, name, None)
        if frame is None or frame.empty or 'period' not in (frame.index.names or ()):
            continue
        mask = (zero.reindex(index=frame.index.get_level_values('period'),
                             columns=frame.columns.get_level_values(0))
                .fillna(False).to_numpy(dtype=bool))
        if mask.any():
            setattr(v, name, frame.mask(mask & frame.notna().to_numpy(), 0.0))


def compute_capacity_and_flows(par, s, v, r) -> None:
    """Compute capacity, process online state, and flow-related quantities."""
    step_duration = par.step_duration
    unitsize = par.entity_unitsize

    # hours_in_realized_period
    hours_in_realized_period = step_duration.groupby(level='period').sum()
    hours_in_realized_period = hours_in_realized_period.reindex(s.d_realized_period)
    r.hours_in_realized_period = hours_in_realized_period
    r.realized_period_share_of_year = hours_in_realized_period / 8760

    s.nb = s.node_balance.union(s.node_balance_period)

    # entity_all_capacity: read directly from model output (existing + cumulative invest - divest)
    # The model uses edd_invest set to correctly track which investments apply to which periods,
    # handling both single-solve and multi-solve scenarios.
    r.entity_all_capacity = par.entity_all_capacity.copy()
    # Drop solve level from index — downstream code expects (period,) only.
    # For rolling scenarios, keep only the last solve per period.
    if r.entity_all_capacity.index.nlevels > 1:
        r.entity_all_capacity = r.entity_all_capacity.droplevel('solve')
        r.entity_all_capacity = r.entity_all_capacity[~r.entity_all_capacity.index.duplicated(keep='last')]
    r.entity_all_capacity.columns.name = 'process'  # Required for level=0 matching in VRE calculations
    # The floor of each capacity (its investment decisions' noise, _solver_noise) for the differences built on it;
    # the capacity (existing + invested − retired + extended) is itself 0 within it.
    r.capacity_floor_d = capacity_floor(v, r.entity_all_capacity, unitsize, getattr(s, 'node', ()))
    r.entity_all_capacity = snap_within(r.entity_all_capacity, r.capacity_floor_d)
    zero_capacity_operation(v, r.entity_all_capacity)

    # process_online_dt
    r.process_online_dt = v.online_linear.add(v.online_integer, fill_value=0)

    # flow_dt: applies unit-size scaling and slope/section transformations
    s.process_source_sink_alwaysProcess = s.process_method_sources_sinks.droplevel(['method', 'orig_source', 'orig_sink'])
    s.process_source_sink_alwaysProcess.names = ['process', 'source', 'sink']

    r.flow_dt = pd.DataFrame(
        index=s.dt_realize_dispatch,
        columns=s.process_source_sink_alwaysProcess,
        dtype=float
    )
    slope = par.process_slope
    section = par.process_section
    # The floor of each flow in its reported units (MW): the noise thresholds of the variables that build it times
    # their multipliers (_solver_noise).
    r.flow_floor_dt = pd.DataFrame(index=r.flow_dt.index, columns=r.flow_dt.columns, dtype=float)
    flow_threshold = pd.Series(step_threshold(v, 'v_flow', r.flow_dt.index), index=r.flow_dt.index)
    back_threshold = pd.Series(step_threshold(v, 'v_flow_back', r.flow_dt.index), index=r.flow_dt.index)
    online_threshold = pd.Series(step_threshold(v, 'v_online_linear', r.flow_dt.index), index=r.flow_dt.index)

    # No realized dispatch step (a run whose only solve is a Benders solve without its final solve result, which
    # has no flow variables at all): the flows stay an empty frame.
    for row in (s.process_method_sources_sinks if len(s.dt_realize_dispatch) else ()):
        p = row[0]
        method = row[1]
        orig_source, orig_sink = row[2], row[3]
        always_source, always_sink = row[4], row[5]

        flow_val = v.flow[[(p, orig_source, orig_sink)]] * unitsize[p]
        floor_val = flow_threshold * unitsize[p]

        # method_2way_1var_off arcs carry a single signed flow
        # ``v_flow - v_flow_back``: the forward variable ``v_flow >= 0``
        # plus a non-negative reverse auxiliary ``v_flow_back``.  Subtract
        # the back auxiliary so the reported flow is the true signed net
        # (negative = sink->source), matching the engine's nodeBalance.
        flow_back = getattr(v, "flow_back", None)
        if (flow_back is not None and not flow_back.empty
                and (p, orig_source, orig_sink) in flow_back.columns):
            # ``flow_back`` shares ``v.flow``'s (solve, period, time) row
            # index, so its column lines up element-wise with ``flow_val``
            # (which is ``v.flow[[col]] * unitsize``).  Subtract by raw
            # values to stay agnostic to row-index level differences.
            # A net flow within the floors of the two directions is 0 (_solver_noise).
            back_vals = (flow_back[(p, orig_source, orig_sink)] * unitsize[p]).to_numpy()
            floor_val = floor_val + back_threshold * unitsize[p]
            flow_val = pd.DataFrame(snap_within(flow_val.to_numpy() - back_vals[:, None],
                                                floor_val.reindex(flow_val.index).to_numpy()[:, None]),
                                    index=flow_val.index, columns=flow_val.columns)

        # A direct unit's single v_flow is its output; the input it draws is output × slope (+ online × section),
        # as in nodeBalance_eq (balance_flow_terms: source_eff / source_section).  A profile on the unit limits that
        # same v_flow, so a unit with a profile converts like any other.
        if (method in s.method_1var_per_way and
                orig_source == always_source and orig_sink != always_sink):
            # ``slope[p]`` already carries the direct unit's output/input conversion_flow_coeff
            # ratio (#10 / Q12 — folded at the source by ``p_slope_from_source`` /
            # ``_derive_conversion_trio``), so no separate coefficient division is applied here.
            flow_val = flow_val.mul(slope[p], axis=0)
            floor_val = floor_val.mul(slope[p].abs(), axis=0)
            if (p, 'min_load_efficiency') in s.process__ct_method:
                online_p = r.process_online_dt[p]
                # A solve whose reduce_unit_detail_method left out online variables has no units online (NaN)
                # and a section folded to 0 (_reduce_detail): its fuel is output × slope alone.  Only its steps
                # are filled; a missing online cell of any other solve stays NaN.
                left_out = getattr(s, 'reduced_cells', None)
                if left_out:
                    online_p = online_p.reindex(flow_val.index)
                    online_p = online_p.mask(left_out.step_mask('online', online_p.index) & online_p.isna(), 0.0)
                flow_val = flow_val.add(online_p * section[p] * unitsize[p], axis=0)
                floor_val = floor_val.add(online_threshold * section[p].abs() * unitsize[p], fill_value=0.0)
        r.flow_dt[p, always_source, always_sink] = flow_val
        r.flow_floor_dt[p, always_source, always_sink] = floor_val.reindex(r.flow_dt.index).to_numpy()

    r.startup_draw_dt = startup_draw_dt(par, s, v, r.flow_dt.index)
    r.startup_draw_floor_dt = startup_draw_dt(par, s, v, r.flow_dt.index, floor=True)
    # The noise thresholds of the per-step variables the later differences use (_solver_noise), model units.
    r.step_thresholds_dt = step_thresholds(v, r.flow_dt.index, STEP_FAMILIES)

    # ramp_dt: flow change from the step each step's ramp is measured from (s.ramp_link: the adjacent
    # predecessor, or the previous roll's last realized step at a roll boundary) — on the realized flows, so
    # the change is in the reported flow's own units.  Empty (NaN) at steps without one.
    r.ramp_dt = pd.DataFrame(index=r.flow_dt.index, columns=r.flow_dt.columns, dtype=float)
    if len(s.ramp_link) > 0:
        current_idx = s.ramp_link.droplevel(['period_previous', 'time_previous'])
        previous_idx = s.ramp_link.droplevel(['period', 'time']).set_names(['period', 'time'])
        # A change within the floors of the two flows is 0 (_solver_noise).
        floor = (r.flow_floor_dt.reindex(current_idx).to_numpy(dtype=float)
                 + r.flow_floor_dt.reindex(previous_idx).to_numpy(dtype=float))
        change = pd.DataFrame(
            snap_within(r.flow_dt.reindex(current_idx).to_numpy(dtype=float)
                        - r.flow_dt.reindex(previous_idx).to_numpy(dtype=float), floor),
            index=current_idx, columns=r.flow_dt.columns, dtype=float)
        r.ramp_dt = change.reindex(r.flow_dt.index)

    # flow_d (with step_duration), process_source_flow_d, process_sink_flow_d
    r.flow_d = r.flow_dt.mul(step_duration, axis=0).groupby('period').sum()
    r.process_source_flow_d = (
        r.flow_d.T.groupby(level=['process', 'source']).sum().T
        .reindex(columns=s.process_source, fill_value=0.0)
    )
    r.process_sink_flow_d = (
        r.flow_d.T.groupby(level=['process', 'sink']).sum().T
        .reindex(columns=s.process_sink, fill_value=0.0)
    )
