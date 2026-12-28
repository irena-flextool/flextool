"""The parameters of a solve that vary by solve, as :class:`~._solve_tables.SolveTable` s.

One list for both of its readers: :func:`.read_parameters.read_parameters` makes the frames of the whole solve from it,
:func:`.persist_realized_slice.write_all_params_realized_slice` writes the part that the solve realizes.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import filter_isin
from flextool.process_outputs._derived_params import entity_capacity_long
from flextool.process_outputs._solve_tables import PERIOD, STEP, SolveTable
from flextool.process_outputs.calc_piecewise import piecewise_input_and_excess

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData

_ARC = (("p", "process"), ("source", "source"), ("sink", "sink"))
_ENTITY = (("e", "entity"),)
_GROUP = (("g", "group"),)
_NODE = (("n", "node"),)
_PROCESS = (("p", "process"),)


def _frame(param) -> "pl.DataFrame | None":
    return None if param is None or param.frame.height == 0 else param.frame


def entity_universe(flex_data: "FlexData") -> list[str]:
    """The entities that every (entity, period) table has as columns (``entity_fixed_cost``, ``entity_annuity``, ...).

    The cost calculations index those tables by ``v.invest.columns`` / ``v.divest.columns``, the entities of all
    solves, so every one must be there, 0 where the solve has nothing of it.  In order, each once: the nodes with a
    balance; the processes, their sources and their sinks (commodity nodes too); every entity that can be invested in
    or retired (also one without an arc); and all entities of the model (``p_all_entity_unitsize``), since an entity
    that is an investment option in another solve only is in none of this solve's sets."""
    frames = [(flex_data.nodeBalance, ("n",)), (flex_data.process_source_sink, ("p", "source", "sink")),
              (flex_data.ed_invest_set, ("e",)), (flex_data.ed_divest_set, ("e",)),
              (getattr(getattr(flex_data, "p_all_entity_unitsize", None), "frame", None), ("e",))]
    names = [frame.get_column(c).cast(pl.String) for frame, columns in frames if frame is not None and frame.height > 0
             for c in columns]
    return pl.concat(names).unique(maintain_order=True).to_list() if names else []


def solve_parameters(flex_data: "FlexData", solution: "Solution") -> list[SolveTable]:
    """The solve-keyed parameters of the solve (module docstring)."""
    dt = flex_data.dt if flex_data.dt is not None and flex_data.dt.height > 0 else None
    periods = None if dt is None else dt.select("d").unique(maintain_order=True)

    def on_steps(param) -> "pl.DataFrame | None":
        """The cells of *param* per step: one authored as a constant or a map of one level applies to all steps."""
        frame = _frame(param)
        if frame is None or ("d" in param.dims and "t" in param.dims):
            return frame
        from flextool.engine.input._param_shapes import promote_param_to_dt
        return None if dt is None else promote_param_to_dt(param, dt).collect()

    def per_step(name: str, param, columns: tuple) -> SolveTable:
        # Without a value the table still has the solve's steps: sums of it with a variable need its rows.
        return SolveTable(name, on_steps(param), STEP, columns, empty_rows=dt)

    def per_period(name: str, param, columns: tuple, first: "list[str] | None" = None) -> SolveTable:
        return SolveTable(name, _frame(param), PERIOD, columns, empty_rows=periods,
                          first_columns=None if first is None else [(e,) for e in first])

    def found(name: str, frame: "pl.DataFrame | None", columns: tuple, rows: tuple = STEP) -> SolveTable:
        """A table of the cells that a calculation found; no rows without one.  The joins of those calculations change
        their order from run to run: sorted by the keys, the columns come in the same order on every run."""
        if frame is not None:
            frame = frame.sort([*(c for c, _ in columns), *(r for r, _ in rows)])
        return SolveTable(name, frame, rows, columns)

    entities = entity_universe(flex_data)
    tables = [
        SolveTable("step_duration", _frame(flex_data.p_step_duration), STEP),
        SolveTable("timestep_weight", _frame(flex_data.p_timestep_weight), STEP),
        per_step("process_slope", flex_data.p_slope, _PROCESS),
        per_step("process_section", flex_data.p_section, _PROCESS),
        per_step("process_availability", flex_data.p_process_availability, _PROCESS),
        *_ramp_envelope(flex_data, periods, found),
        SolveTable("process_source_sink_varCost", _variable_cost(flex_data, dt), STEP, _ARC),
        per_step("node_self_discharge_loss", flex_data.p_state_self_discharge, _NODE),
        SolveTable("node_state_start", _node_state_start(flex_data, solution), STEP, _NODE, empty_rows=dt),
        per_step("node_penalty_up", flex_data.p_penalty_up, _NODE),
        per_step("node_penalty_down", flex_data.p_penalty_down, _NODE),
        per_step("node_inflow", flex_data.p_inflow, _NODE),
        per_step("commodity_price", flex_data.p_commodity_price, (("c", "commodity"),)),
        per_step("group_co2_price", flex_data.p_co2_price, _GROUP),
        # The tier prices of the commodity price ladders, priced from v_trade, not the flat commodity_price term.
        SolveTable("ladder_price", _ladder_price(flex_data), PERIOD, (("c", "commodity"), ("i", "tier"))),
        _shortfall_scale(flex_data, on_steps),
        per_step("profile", flex_data.p_profile_value, (("f", "profile"),)),
        SolveTable("years_represented_d", _years_represented(flex_data), PERIOD),
    ]

    # The existing capacity column of the capacity tables: the user's existing capacity in service in the period
    # (``p_entity_pre_existing``: its lifetime and a period-varying ``existing``), before any retirement, also one an
    # earlier solve of a chain realized (retirements are the divested column of their period), and without the carried
    # investments and life extensions (a carried life extension is an extension cohort of its own).  So every solve
    # holding a period gives it the same value.  The reported fixed cost of existing capacity is charged on the same:
    # the capacity carried from earlier solves is charged in the lump of the solve that invested in it, a
    # retirement's saving in the lump of the retirement.
    pre_existing = _pre_existing(flex_data)
    piecewise = piecewise_input_and_excess(flex_data, solution)
    capacity = entity_capacity_long(flex_data, solution)
    cap_margin_groups = ([] if flex_data.groupCapacityMargin is None else
                         flex_data.groupCapacityMargin.get_column("g").cast(pl.String).unique().sort().to_list())
    existing_lines = [f for f in (getattr(flex_data, "edl_existing_credit_lines", None),
                                  getattr(flex_data, "edl_existing_replacement_lines", None)) if f is not None]
    ops_run = _run_field(flex_data, "p_inflation_op")
    inv_run = getattr(flex_data, "p_inflation_inv_run", None)
    tables += [
        per_period("entity_pre_existing", pre_existing, _ENTITY, entities),
        per_period("entity_user_existing", pre_existing, _ENTITY, entities),
        SolveTable("entity_all_capacity", capacity.rename({"total": "value"}), PERIOD, _ENTITY),
        # The weighted input of each multi-line piecewise_linear unit and its part above the curve [MW], post-solve
        # (calc_piecewise; the post-solve warning W5).
        *(found(f"process_piecewise_{what}_dt",
                None if piecewise is None else piecewise.select("p", "d", "t", pl.col(what).alias("value")), _PROCESS)
          for what in ("input", "excess")),
        per_period("process_startup_cost", flex_data.p_startup_cost, _PROCESS),
        # MWh per MW started that a unit's start-up takes from its start-up input node.
        SolveTable("process_node_startup_energy", _frame(getattr(flex_data, "p_startup_energy", None)), PERIOD,
                   (("p", "process"), ("n", "node"))),
        # The ramp cost of each arc (CUR/MW of change), constant over the periods.
        SolveTable("process_ramp_cost", _on_periods(_frame(getattr(flex_data, "p_ramp_cost_arc", None)), periods), PERIOD,
                   _ARC),
        per_period("entity_fixed_cost", flex_data.p_ed_fixed_cost, _ENTITY, entities),
        per_period("group_penalty_inertia", flex_data.pdGroup_penalty_inertia, _GROUP),
        per_period("group_penalty_non_synchronous", flex_data.pdGroup_penalty_non_synchronous, _GROUP),
        # An explicit ``penalty_capacity_margin = 0`` drops the group's rows (the violation is free); calc_slacks reads
        # the penalty of every group with a capacity margin: 0 there, as in the LP.
        per_period("group_penalty_capacity_margin", flex_data.pdGroup_penalty_capacity_margin, _GROUP, cap_margin_groups or None),
        per_step("group_inertia_limit", flex_data.pdtGroup_inertia_limit, _GROUP),
        # Read with --debug only; the discounted value stands in for the undiscounted one.
        per_period("entity_annuity", flex_data.ed_entity_annual_discounted, _ENTITY, entities),
        # The cost lines (CUR per MW, ``_npv`` / ``params._cost_lines``) of a MW of each investment decision (the run
        # lump split by event) and of each retirement of existing capacity, and of a MW of existing capacity in a
        # period (the pre-existing constants): the reported investment-type costs, each line in the period it happens.
        _lines("entity_invest_lines", getattr(flex_data, "edl_invest_lines_run", None), flex_data, "period_decision"),
        _lines("entity_divest_lines", getattr(flex_data, "edl_divest_lines", None), flex_data, "period_decision"),
        _lines("entity_existing_lines", pl.concat(existing_lines, how="vertical_relaxed") if existing_lines else None,
               flex_data, "period"),
        # The reported costs discount from the start of the run (``p_inflation_*_run``); the solve's own factor is the
        # one its objective and duals carry (the CO2 price of a period is its dual ÷ this factor of the realizing solve).
        SolveTable("inflation_factor_operations_yearly", _frame(ops_run), PERIOD),
        SolveTable("inflation_factor_investment_yearly", _frame(inv_run if inv_run is not None else flex_data.p_inflation_op),
                   PERIOD),
        SolveTable("inflation_factor_operations_solve", _frame(flex_data.p_inflation_op), PERIOD),
        SolveTable("complete_period_share_of_year", _frame(flex_data.p_period_share), PERIOD),
    ]
    return tables


# ---------------------------------------------------------------------------
# The parameters made of several fields
# ---------------------------------------------------------------------------


def _run_field(flex_data: "FlexData", name: str):
    """The run-level field ``<name>_run`` of the reported costs, or the solve's own ``<name>`` when the run field
    is not set (a FlexData built by hand)."""
    run = getattr(flex_data, f"{name}_run", None)
    return run if run is not None else getattr(flex_data, name, None)


def _on_periods(frame: "pl.DataFrame | None", periods: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """*frame*, which has no period, repeated over *periods* (the period key keeps it solve-keyed)."""
    return None if frame is None or periods is None else frame.join(periods, how="cross", maintain_order="left_right")


def _ramp_envelope(flex_data: "FlexData", periods: "pl.DataFrame | None", found) -> list[SolveTable]:
    """The per-solve inputs of the ramp envelope (``calc_ramp_envelope``, ``_ramp_inputs``), solve-keyed so that they
    are those of the solve that realized each step:

    * ``process_arc_cap_coef_dt`` / ``process_arc_floor_share_dt``: the capacity multiplier of each unit arc's maxFlow
      row and its floor per unit online (the cells that differ from 1 / 0); ``process_arc_online_cap_coef_dt`` the
      same multiplier in the online rows of a unit with online variables (without availability);
    * ``process_ramp_limit``: the ramp speeds of the solve's ramp-limit sets (no time axis: one row per period of the
      solve, the same values); the envelope reads the row of the solve that realized each step;
    * ``process_ramp_cap_coef_dt``: the ramp row's capacity factor c (the cells that differ from 1);
    * ``process_coarse_step_duration_dt`` / ``process_coarse_step_last_dt``: the coarse steps of the coarse processes.
    """
    from flextool.process_outputs import _ramp_inputs

    limit = (*_ARC, ("limit", "limit"))
    speed, coef = _ramp_inputs.ramp_limits(flex_data)
    coarse_duration, coarse_last = _ramp_inputs.coarse_steps(flex_data)
    return [
        found("process_arc_cap_coef_dt", _ramp_inputs.arc_capacity_factor(flex_data), _ARC),
        found("process_arc_online_cap_coef_dt", _ramp_inputs.arc_online_capacity_factor(flex_data), _ARC),
        found("process_arc_floor_share_dt", _ramp_inputs.arc_floor_share(flex_data), _ARC),
        found("process_ramp_limit", _on_periods(speed if speed is not None and speed.height else None, periods), limit, PERIOD),
        found("process_ramp_cap_coef_dt", coef, limit),
        found("process_coarse_step_duration_dt", coarse_duration, _PROCESS),
        found("process_coarse_step_last_dt", coarse_last, _PROCESS),
    ]


def _variable_cost(flex_data: "FlexData", dt: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """``other_operational_cost`` per arc and step, ``[p, source, sink, d, t, value]``; no arc without a cost.

    calc_costs multiplies it with ``r.flow_dt``, whose columns are the ``process_source_sink_alwaysProcess`` arcs: a unit
    with a direct method has a source-side arc ``(p, source, p)`` and a sink-side one ``(p, p, sink)``.  So the cost has
    the same arcs, not the LP's ``(p, source, sink)``.  The cost of an arc is that of its input node, of its output
    node, and of the process: the last on the arcs into (or, reversed, out of) a node of the process, for a built-in
    storage's connection only on the arcs into its paying nodes (``connection_cost_sink``; the objective's
    ``_paying_arcs`` in ``params/_direct/_process.py``).  The same algebra as ``_period_params._derive_varCost_pair``."""
    pss = flex_data.process_source_sink
    costs = [(flex_data.p_pdt_varCost_source, "source"), (flex_data.p_pdt_varCost_sink, "sink"),
             (flex_data.p_pdt_varCost_process, None)]
    if dt is None or pss is None or pss.height == 0 or all(_frame(param) is None for param, _ in costs):
        return None

    def names(frame: "pl.DataFrame | None", *columns: str) -> pl.DataFrame:
        if frame is None or frame.height == 0:
            return pl.DataFrame(schema=dict.fromkeys(columns, pl.String))
        return frame.select(pl.col(c).cast(pl.String) for c in columns)

    direct = (pl.col("source") != pl.col("p")) & (pl.col("sink") != pl.col("p"))
    arcs = names(pss, "p", "source", "sink").with_row_index("arc")
    arcs = (pl.concat([arcs.with_columns(half=pl.lit(0), sink=pl.when(direct).then("p").otherwise("sink")),
                       arcs.filter(direct).with_columns(half=pl.lit(1), source=pl.col("p"))])
              .sort("arc", "half").select("p", "source", "sink").unique(maintain_order=True))
    sources = names(flex_data.process_source_canonical, "p", "source")
    sinks = names(flex_data.process_sink_canonical, "p", "sink")
    either = pl.concat([sinks, sources.rename({"source": "sink"})]).unique()
    paying = names(getattr(flex_data, "connection_cost_sink", None), "p", "n").rename({"n": "sink"})
    of_process = arcs.join(either, on=["p", "sink"], how="semi")
    of_process = pl.concat([of_process.join(paying, on="p", how="anti"), of_process.join(paying, on=["p", "sink"], how="semi")])
    charged = [arcs.join(sources, on=["p", "source"], how="semi"), arcs.join(sinks, on=["p", "sink"], how="semi"), of_process]

    keys = ["p", "source", "sink"]
    steps = names(dt, "d", "t")
    parts = []
    for i, ((param, side), on_arcs) in enumerate(zip(costs, charged)):
        frame = _frame(param)
        if frame is None or on_arcs.height == 0:
            continue
        dims = [c for c in ("p", side, "d", "t") if c in param.dims]
        values = names(frame, *dims).with_columns(frame["value"].cast(pl.Float64).alias("value"))
        # Each arc at each step where the authored map has a value.
        time = [c for c in dims if c in ("d", "t")]
        at = values.join(steps, on=time, how="inner") if time else values.join(steps, how="cross")
        node = [c for c in dims if c not in ("d", "t")]
        parts.append((on_arcs.join(at, on=node, how="inner") if node else on_arcs.join(at, how="cross"))
                     .select(*keys, "d", "t", pl.col("value").alias(f"v{i}")))
    if not parts:
        return None
    grid = (arcs.join(pl.concat([p.select(keys) for p in parts]).unique(), on=keys, how="semi", maintain_order="left")
                .join(steps, how="cross", maintain_order="left_right"))
    for part in parts:
        grid = grid.join(part, on=[*keys, "d", "t"], how="left", maintain_order="left")
    total = pl.lit(0.0)
    for name in (c for c in grid.columns if c.startswith("v")):
        total = total + pl.col(name).fill_null(0.0)
    grid = grid.select(*keys, "d", "t", total.alias("value"))
    return grid.filter((pl.col("value") != 0.0).any().over(keys))


def _node_state_start(flex_data: "FlexData", solution: "Solution") -> "pl.DataFrame | None":
    """``[n, d, t, value]`` (MWh): the level each storage node's first step in the solve starts from
    (``model._self_discharge.start_levels``, as the solve's handoff ``cycle_start_state``: the fix_start state, the roll
    carry, ...), at the node's first steps (``nodeState_first_dt``).  None without storage or without a solved v_state."""
    from flextool.engine.preprocess.flex_data._handoff_storage import _storage_start_and_level

    first = getattr(flex_data, "nodeState_first_dt", None)
    if first is None or first.height == 0:
        return None
    start = _storage_start_and_level(solution, flex_data, None, {})[0]
    if start is None:
        return None
    return (first.select(pl.col(c).cast(pl.String) for c in ("n", "d", "t")).unique(maintain_order=True)
                 .join(start.select(pl.col("node").cast(pl.String).alias("n"), "value"), on="n", how="inner"))


def _ladder_price(flex_data: "FlexData") -> "pl.DataFrame | None":
    """The price of each tier of the price ladder that a commodity's ``price_method`` selects (it may have both
    ladders), ``[c, i, d, value]``."""
    frames = [filter_isin(price.frame, "c", commodities["c"]).select("c", "i", "d", "value")
              for price, commodities in ((flex_data.p_ladder_ann_price, flex_data.commodity_with_ladder_annual),
                                         (flex_data.p_ladder_cum_price, flex_data.commodity_with_ladder_cumulative))
              if price is not None and commodities is not None]
    return pl.concat(frames) if frames else None


def _shortfall_scale(flex_data: "FlexData", on_steps) -> SolveTable:
    """The ``vq_reserve`` multiplier the LP uses in the reserve balances and the penalty (the largest possible
    requirement; the reservation for timeseries groups): the reserve shortfall in MW and its penalty cost are rebuilt with
    it, for every reserve group."""
    from flextool.engine.model._reserve import reserve_shortfall_scale

    groups = getattr(flex_data, "reserve_upDown_group", None)
    return SolveTable("reserve_upDown_group_shortfall_scale", on_steps(reserve_shortfall_scale(flex_data)), STEP,
                      (("r", "reserve"), ("ud", "upDown"), ("g", "node_group")),
                      first_columns=None if groups is None else
                      groups.select(pl.col(c).cast(pl.String) for c in groups.columns[:3]).sort(pl.all()).rows())


def _years_represented(flex_data: "FlexData") -> "pl.DataFrame | None":
    """The years each period stands for (``solve.years_represented``), ``[d, value]``; 1 without a value."""
    share, years = _frame(flex_data.p_period_share), _frame(flex_data.p_years_represented_d)
    if share is None:
        return None
    periods = share.select(pl.col("d").cast(pl.String))
    if years is None:
        return periods.with_columns(value=pl.lit(1.0))
    years = years.select(pl.col("d").cast(pl.String), pl.col("value").cast(pl.Float64)).unique("d", keep="last")
    return periods.join(years, on="d", how="left", maintain_order="left").with_columns(pl.col("value").fill_null(1.0))


def _pre_existing(flex_data: "FlexData"):
    """``p_entity_pre_existing``; without it (a FlexData built by hand) all existing capacity minus the carried
    investments in service, net of their own carried retirements."""
    param = getattr(flex_data, "p_entity_pre_existing", None)
    if param is not None:
        return param
    everything, carried = flex_data.p_entity_all_existing, _frame(flex_data.p_entity_previously_invested_capacity)
    if carried is None:
        return everything
    if _frame(everything) is None:
        return SimpleNamespace(frame=carried.select("e", "d", "value"))
    return SimpleNamespace(frame=everything.frame.join(carried.select("e", "d", carried=pl.col("value")), on=["e", "d"],
                                                       how="left", maintain_order="left")
                           .select("e", "d", pl.col("value") - pl.col("carried").fill_null(0.0)))


def _lines(name: str, frame: "pl.DataFrame | None", flex_data: "FlexData", decision: str) -> SolveTable:
    """A cost-line frame ``[e, d, line, d_report, value]``: rows ``(<decision>, line, period_report)``, columns entity.
    Inside a stochastic fan the lines are at the fan's label: a recourse branch's decision rows also at the label
    (:mod:`._fan_labels`), every report period of a branch at its label."""
    from flextool.process_outputs._fan_labels import fan_branch_labels, recourse_branch_labels, with_label_rows

    if frame is not None and frame.height > 0:
        branch_of = fan_branch_labels(flex_data)
        if branch_of:
            frame = (frame.with_columns(pl.col("d_report").replace(branch_of))
                          .group_by("e", "d", "line", "d_report", maintain_order=True).agg(pl.col("value").sum()))
        frame = with_label_rows(frame, recourse_branch_labels(flex_data), ("d",))
    return SolveTable(name, frame, (("d", decision), ("line", "line"), ("d_report", "period_report")), _ENTITY)
