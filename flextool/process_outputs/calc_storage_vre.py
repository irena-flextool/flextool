"""The state changes, losses and use of the storages, and the potential of the VRE units."""
from __future__ import annotations

import logging

import numpy as np
import polars as pl

from flextool.result_table import ResultTable, places_of

_logger = logging.getLogger(__name__)
_STEP = ["period", "time"]


def _steps_before(s, steps: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """For each storage_binding_method the step (period, time) that each of *steps* continues from: the state-change lag of the
    method in the model (``_self_discharge.state_links``); null for a step without one.  Of several solves with a step the last, as in
    ``drop_levels``."""
    def lag(links: pl.DataFrame, period: str, time: str) -> pl.DataFrame:
        links = links.select(*_STEP, pl.col(period).alias("period_before"), pl.col(time).alias("time_before")).unique(_STEP, keep="last", maintain_order=True)
        return steps.join(links, on=_STEP, how="left", maintain_order="left")

    def instead(first: pl.DataFrame, second: pl.DataFrame) -> pl.DataFrame:
        """The steps of *first*, those of *second* where it has none."""
        known = first["time_before"].is_not_null()
        return pl.select(pl.when(known).then(first[c]).otherwise(second[c]).alias(c) for c in first.columns)

    in_solve = lag(s.dtttdt, "d_previous", "t_previous_within_solve")
    itself = steps.with_columns(period_before="period", time_before="time")
    links = {
        "bind_forward_only": in_solve,
        # dtttdt's predecessor, except where the model's lag differs (dtt_within_solve: with a stochastic fan in the solve's first period,
        # the first step of each root forecast continues from the last step of its own path).
        "bind_within_solve": instead(lag(s.dtt_within_solve, "d_previous", "t_previous_within_solve"), in_solve),
        # The previous step in the same period, the first step wrapping to the period's own last step (the model's lag,
        # dtt_within_period; it also continues a split realization roll's seam).
        "bind_within_period": instead(lag(s.dtt_within_period, "period", "t_previous_within_period"), itself),
        "bind_within_timeblock": lag(s.dtttdt, "period", "t_previous_within_timeset")}
    return {method: link.select(pl.col("period_before").alias("period"), pl.col("time_before").alias("time")) for method, link in links.items()}


def node_state_change_dt(s, v, unitsize: ResultTable, start: ResultTable) -> ResultTable:
    """``(v_state[t] − v_state[t⁻]) · unitsize`` per storage node over ``s.dt_realize_dispatch``; t⁻ is the
    state-change lag of the node's storage_binding_method (:func:`_steps_before`).

    A bind_forward_only / bind_within_solve step whose t⁻ is not a realized step (a split realization roll: the
    label's first step keeps the solve's wrap to the last forecast's last step, which the outputs drop) starts from
    the level its solve starts it from (*start*, ``par.node_state_start`` in MWh: the storage start or the roll
    carry).  A step with neither stays empty.  bind_forward_only has no change at the first step of the run's first solve.  0 for a node without a state
    variable."""
    steps, nodes = s.dt_realize_dispatch, s.node_state
    change = np.zeros((nodes.height, steps.height))
    methods = nodes.with_row_index("__place").join(s.node__storage_binding_method, on="node", maintain_order="left").join(v.state.columns, on="node", how="semi", maintain_order="left")
    first = (steps.join(s.period__time_first.join(s.period_first_of_solve, on="period", how="semi"), on=_STEP, how="left", maintain_order="left", coalesce=False)
             ["period_right"].is_not_null().to_numpy())
    now, at_start = places_of(steps, v.state.rows), places_of(steps, start.rows)
    for method, before in _steps_before(s, steps).items():
        own = methods.filter(pl.col("method") == method)
        labels = own.select("node")
        columns = places_of(labels, v.state.columns)
        size = unitsize.numbers(places_of(labels.rename({"node": unitsize.rows.columns[0]}), unitsize.rows))[:, 0]
        previous = v.state.numbers(places_of(before, v.state.rows), columns)
        if method in ("bind_forward_only", "bind_within_solve"):
            level = start.numbers(at_start, places_of(labels, start.columns)) / size
            previous = np.where(np.isnan(previous), level, previous)
        of_method = (v.state.numbers(now, columns) - previous) * size
        if method == "bind_forward_only":
            of_method[first] = 0.0
        change[own["__place"].to_numpy()] = of_method.T
    return ResultTable.of_matrix(steps, nodes, change)


def _self_discharge(par, v) -> ResultTable:
    """The loss the balance rows used, as power (MW): v.self_discharge, written by the engine writer write_v_self_discharge from each solve's own
    solution in MWh per step (a coarse step's / block's loss is spread evenly over its steps), over the duration of the step.  0 at a step without a loss."""
    loss = v.self_discharge
    loss = loss.where(columns=pl.col("node").is_in(v.state.columns["node"].to_list()))
    if not loss.columns.height:
        lossy = par.node_self_discharge_loss
        lossy = lossy.where(columns=pl.col("node").is_in(v.state.columns["node"].to_list())).filled(0.0).without_zero_columns()
        if lossy.columns.height:
            _logger.warning(
                "self-discharge outputs are empty: no v_self_discharge output was written for nodes %s",
                ", ".join(lossy.columns["node"]))
    return loss.on_rows(v.state.rows, missing="empty").filled(0.0).ratio(par.step_duration, missing="empty")


def _vre_potential(par, s, r) -> tuple[ResultTable, ResultTable]:
    """``(potential, its floor)`` of the VRE units at each node, MW: the smallest of profile × availability × capacity over the ``upper_limit`` profiles.

    A (process, node) flow may carry more than one such profile (e.g. an availability profile plus a scheduling upper bound under a
    ``free_schedule`` alternative).  The engine enforces flow ≤ profile × capacity for each, so the achievable potential is the tightest
    cap; taking it also keeps curtailment = potential − actual ≥ 0.

    ``par.process_availability`` only carries processes that authored unit/connection.availability; the engine applies 1.0 to every other
    process (model/core/: left-join + fill_null(1.0)), and so does this.  The floor (_solver_noise): |profile × availability| × the floor of the
    capacity, the largest of them."""
    limits = (s.process_VRE.join(s.process_sink, left_on=["process", "node"], right_on=["process", "sink"], how="semi", maintain_order="left")
              .join(s.process__node__profile__profile_method.filter(pl.col("profile_method") == "upper_limit"), on=["process", "node"], maintain_order="left_right"))
    profiles = par.profile.pick(limits.select("profile", "process", "node"))
    availability = (par.process_availability.pick(limits.select("process").unique(maintain_order=True), missing="empty")
                    .on_rows(profiles.rows, missing="empty").filled(1.0))
    share = profiles.times(availability)
    by = ["process", "node"]
    return (share.times(r.entity_all_capacity, missing="empty").min_columns(by),
            share.absolute().times(r.capacity_floor_d, missing="empty").max_columns(by))


def compute_storage_and_vre(par, s, v, r) -> None:
    """Compute storage state changes, self-discharge, VRE potential, and storage usage."""
    r.node_state_change_dt = node_state_change_dt(s, v, par.entity_unitsize, par.node_state_start)
    # A step whose start is unknown (empty) makes its period total empty instead of being skipped by the sum.
    unknown = np.isnan(r.node_state_change_dt.numbers())
    if unknown.any():
        nodes, steps = s.node_state["node"], s.dt_realize_dispatch.rows()
        _logger.warning(
            "The storage state change is not known at %s: the step continues from a step that is not in the "
            "results, and its solve gives no start level for it.  The period total of the node is left empty.",
            ", ".join(f"node {nodes[n]} {'/'.join(steps[t])}" for t, n in np.argwhere(unknown).tolist()))
    r.node_state_change_d = r.node_state_change_dt.sum_rows(["period"], spread=True)
    r.self_discharge_loss_dt = _self_discharge(par, v)
    r.potentialVREgen_dt, r.potentialVREgen_floor_dt = _vre_potential(par, s, r)

    # storage_usage_dt: the net use of each fix_usage storage node (storage_nested_method) in each realised step,
    # MWh = (flows out of the node − flows into it) × step_duration, the quantity an upper-level fix_usage caps.
    # Over the realised dispatch steps: the steps of an upper solve's own plans_to_lower_solve_periods are reported by the lower solves that realise the same steps (the later solve
    # wins), so the upper solve's planned usage does not reach the outputs; the lower solves' realised usage does.
    usage = s.node.join(s.node__storage_nested_method.filter(pl.col("method") == "fix_usage"), on="node", how="semi", maintain_order="left")

    def through(flows: ResultTable, side: str) -> ResultTable:
        of_nodes = flows.where(columns=pl.col(side).is_in(usage["node"].to_list())).sum_columns([side])
        return of_nodes.with_levels(node=side).pick(usage, missing=0)

    floor = through(r.flow_floor_dt, "source").plus(through(r.flow_floor_dt, "sink"))   # 0 within the flows' floors (_solver_noise)
    r.storage_usage_dt = through(r.flow_dt, "source").minus(through(r.flow_dt, "sink")).zero_within(floor).times(par.step_duration, missing=0)
