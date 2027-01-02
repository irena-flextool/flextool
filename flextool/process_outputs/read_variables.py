"""Read the solver variables of a run into a namespace: the variables, duals and reports that its solves wrote to
``output_raw/rolls.arrows`` (:mod:`flextool.process_outputs.roll_store`), over all solves in run order.
"""
from types import SimpleNamespace
from typing import TYPE_CHECKING, Sequence

import polars as pl

from flextool.process_outputs._no_duals import own_integers, solves_without_duals
from flextool.result_table import ResultTable

if TYPE_CHECKING:
    from flextool.process_outputs.roll_store import StoredRolls


def read_variables(rolls: "StoredRolls", *, group_entity_invest: pl.DataFrame, dispatch_required: bool = True):
    """Read all variable outputs into a :class:`SimpleNamespace`.

    Raises ``FileNotFoundError`` when no solve of *rolls* has flows (unless not *dispatch_required*).

    ``group_entity_invest`` (item 163 addendum) is the caller-supplied
    ``(group, entity)`` frame — the sub-solve's FlexDataProvider never
    reads ``input/group_entity_invest.csv`` from disk, because no
    normal run writes it (see :func:`flextool.process_outputs.write_outputs._group_entity_invest`).
    It is set on the returned namespace.
    """
    if dispatch_required and not rolls.solves_with("v_flow"):
        raise FileNotFoundError(f"no results of a solve in {rolls.path}")
    v = SimpleNamespace(group_entity_invest=group_entity_invest)
    without_duals = solves_without_duals(rolls)

    def _read(name: str, col_names: Sequence[str], *, has_period: bool = True, has_time: bool = True, zero_fill: bool = True) -> ResultTable:
        # No rounding: that belongs only at the final user-facing CSV write.  Prices keep their empty cells (a step the
        # objective does not weigh has no price): ``zero_fill=False``.
        table = rolls.table(name, empty_cells=not zero_fill)
        if table is None:
            # The writer was never called for this variable: no row and no column, but the levels that the calculations ask for.
            levels = ["solve", *["period"] * has_period, *["time"] * (has_period and has_time)]
            table = ResultTable(pl.DataFrame(schema=dict.fromkeys(levels, pl.String)),
                                pl.DataFrame(schema=dict.fromkeys(col_names, pl.String)), pl.DataFrame(), name)
        # The duals of a solve that has none are not known, also where it lacks a column that another solve has.
        return table.emptied(table.rows["solve"].is_in(without_duals)) if name.startswith("v_dual") else table

    v.obj = _read("v_obj", ("objective",), has_period=False, has_time=False)
    v.flow = _read("v_flow", ("process", "source", "sink"))
    # Reverse-flow auxiliary for method_2way_1var_off arcs (empty frame
    # when no such arc is present).  Folded into the signed net flow by
    # calc_capacity_flows.
    v.flow_back = _read("v_flow_back", ("process", "source", "sink"))
    # The ramp-cost split of the flow change (empty frames without a ramp cost); read by calc_costs.
    v.ramp_up = _read("v_ramp_up", ("process", "source", "sink"))
    v.ramp_down = _read("v_ramp_down", ("process", "source", "sink"))
    v.reserve = _read("v_reserve", ("process", "reserve", "updown", "node"))
    v.state = _read("v_state", ("node",))
    # Self-discharge per step (MWh) as the balance rows used it (engine writer write_v_self_discharge); empty
    # frame without it.
    v.self_discharge = _read("v_self_discharge", ("node",))
    # The stored level of the blended-weight storage nodes rebuilt on the timeline steps of their base periods
    # (state units; engine writer write_v_state_rp_level); empty frame without representative periods.
    v.state_rp_level = _read("v_state_rp_level", ("node",))
    # What an upper solve's plan set for the storages at the horizon ends and period ends of each sub-solve, and
    # how it was met (MWh; engine writer write_v_storage_plan); empty frame without a plan.
    v.storage_plan = _read("v_storage_plan", ("node", "parameter"), zero_fill=False)
    v.online_linear = _read("v_online_linear", ("process",))
    v.startup_linear = _read("v_startup_linear", ("process",))
    v.shutdown_linear = _read("v_shutdown_linear", ("process",))
    v.online_integer = _read("v_online_integer", ("process",))
    v.startup_integer = _read("v_startup_integer", ("process",))
    v.shutdown_integer = _read("v_shutdown_integer", ("process",))
    v.q_state_up = _read("vq_state_up", ("node",))
    v.q_state_down = _read("vq_state_down", ("node",))
    v.q_reserve = _read("vq_reserve", ("reserve", "updown", "node_group"))
    v.q_inertia = _read("vq_inertia", ("group",))
    v.q_non_synchronous = _read("vq_non_synchronous", ("group",))
    v.q_capacity_margin = _read("vq_capacity_margin", ("group",), has_time=False)
    v.invest = _read("v_invest", ("entity",), has_time=False)
    v.own_integers = own_integers(rolls, v.invest)
    v.divest = _read("v_divest", ("entity",), has_time=False)
    # The retirements of model-built capacity (empty frames without retirable built capacity): units retired in a
    # period, units retired so far counting in it and their objective term by cost line and report period (CUR;
    # read_highs_solution write_v_divest_built).
    v.divest_built = _read("v_divest_built", ("entity",), has_time=False)
    v.divested_built = _read("v_divested_built", ("entity",), has_time=False)
    v.divest_built_lines = _read("v_divest_built_lines", ("entity", "line", "period_report"), has_time=False)
    # The life extensions (empty frames without an extension option): units extended in a period (starting to
    # operate there), extended units in service, and their objective term by cost line and report period (CUR;
    # read_highs_solution write_v_extend).
    v.extend = _read("v_extend", ("entity",), has_time=False)
    v.extended = _read("v_extended", ("entity",), has_time=False)
    v.extend_lines = _read("v_extend_lines", ("entity", "line", "period_report"), has_time=False)
    # The branch-weighted investment of a stochastic fan's branch periods at its label (recourse; empty frame
    # without it): the reported investment costs inside a fan.
    v.invest_fan = _read("v_invest_fan", ("entity",), has_time=False)
    v.divest_fan = _read("v_divest_fan", ("entity",), has_time=False)
    # Commodity price ladder (#57): tier purchase, period-only (no time).  Column order matches the
    # VariableSpec's ``col_names + trailing_col_names`` (commodity, node, tier).
    v.trade = _read("v_trade", ("commodity", "node", "tier"), has_time=False)
    v.dual_node_balance = _read("v_dual_node_balance", ("node",), zero_fill=False)
    # The period price of the balance_within_period nodes, (solve, period) × node (engine writer
    # write_v_dual_node_balance_period); an empty frame without such nodes.
    v.dual_node_balance_period = _read("v_dual_node_balance_period", ("node",), has_time=False, zero_fill=False)
    v.dual_reserve_balance = _read(
        "v_dual_reserve__upDown__group__period__t",
        ("reserve", "updown", "node_group"),
        zero_fill=False,
    )
    v.angle = _read("v_angle", ("node",))
    # The noise threshold of each variable family on each realized step / investment period (engine writer
    # write_v_noise_floor): what the derived results build their floors from (_solver_noise); empty frames
    # without them.
    v.noise_floor = _read("v_noise_floor", ("variable",))
    v.noise_floor_d = _read("v_noise_floor_d", ("variable",), has_time=False)
    v.dual_invest_unit = _read("v_dual_invest_unit", ("unit",), has_time=False)
    v.dual_invest_connection = _read("v_dual_invest_connection", ("connection",), has_time=False)
    v.dual_invest_node = _read("v_dual_invest_node", ("node",), has_time=False)
    v.dual_maxInvest_period = _read("v_dual_maxInvest_period", ("entity",), has_time=False)
    v.dual_maxInvest_total = _read("v_dual_maxInvest_total", ("entity",), has_time=False)
    v.dual_maxInvest_units = _read("v_dual_maxInvest_units", ("entity",), has_time=False)
    # Empty where a solve decides the investment of the line, or of none, in any size.
    v.dual_wholeInvest = _read("v_dual_wholeInvest", ("entity",), has_time=False, zero_fill=False)
    v.dual_maxCumulative = _read("v_dual_maxCumulative", ("entity",), has_time=False)
    v.dual_maxInvestGroup_period = _read("v_dual_maxInvestGroup_period", ("group",), has_time=False)
    v.dual_maxInvestGroup_total = _read("v_dual_maxInvestGroup_total", ("group",), has_time=False)
    v.dual_maxInvestGroup_cumulative = _read("v_dual_maxInvestGroup_cumulative", ("group",), has_time=False)
    # Investment-floor (min-side) duals — mirror the max-side readers above.
    v.dual_minInvest_period = _read("v_dual_minInvest_period", ("entity",), has_time=False)
    v.dual_minInvest_total = _read("v_dual_minInvest_total", ("entity",), has_time=False)
    v.dual_minCumulative = _read("v_dual_minCumulative", ("entity",), has_time=False)
    v.dual_minInvestGroup_period = _read("v_dual_minInvestGroup_period", ("group",), has_time=False)
    v.dual_minInvestGroup_total = _read("v_dual_minInvestGroup_total", ("group",), has_time=False)
    v.dual_minInvestGroup_cumulative = _read("v_dual_minInvestGroup_cumulative", ("group",), has_time=False)
    v.dual_co2_max_annual = _read("v_dual_co2_max_annual", ("group",), has_time=False)
    v.dual_co2_max_cumulative = _read("v_dual_co2_max_cumulative", ("group",), has_time=False)
    # The capacity margin of each solve with investment periods (engine.output._capacity_margin): long polars
    # frames, one solve after the other with no dedup (an invest solve keeps its rows under its own name); None
    # without a capacity margin.
    from flextool.engine.output._capacity_margin import ENTITY_PREFIX, REPORT_PREFIX, read_capacity_margin_parts

    v.capacity_margin_report = read_capacity_margin_parts(rolls, REPORT_PREFIX)
    v.capacity_margin_entity = read_capacity_margin_parts(rolls, ENTITY_PREFIX)
    # The CO2 plan of an upper solve and the limits of the rolls that follow it (engine.output._co2_plan): a long
    # polars frame, one solve after the other; None without co2_max_nested_method cap_from_upper_level.
    from flextool.engine.output._co2_plan import REPORT_PREFIX as CO2_PLAN_PREFIX

    v.co2_plan_report = read_capacity_margin_parts(rolls, CO2_PLAN_PREFIX)
    # The capacity of each cohort per period (engine.output._cohort_capacity): a long polars frame, each period
    # from the last solve that holds it; None without a cohort table.
    from flextool.engine.output._cohort_capacity import read_cohort_capacity

    v.cohort_capacity = read_cohort_capacity(rolls)
    # The reserve requirement of each reserve group (engine.output._reserve_report): long polars frames over the
    # realized steps, a step from the last solve that realizes it; None without a reserve requirement.
    from flextool.engine.output._reserve_report import PROVIDER_PREFIX, REPORT_PREFIX as RESERVE_PREFIX
    from flextool.engine.output._reserve_report import read_reserve_report_parts

    v.reserve_group = read_reserve_report_parts(rolls, RESERVE_PREFIX)
    v.reserve_group_provider = read_reserve_report_parts(rolls, PROVIDER_PREFIX)
    # N-1 security (engine.output._n_1_report): each protected line after its worst outage, the losses that no reserve covers,
    # what the outages that split the network lose and the unserved energy that it can be the cause of, a step from the last solve that realizes it; None without.
    from flextool.engine.output._n_1_report import LINE_PREFIX, LOST_PREFIX, UNCOVERED_PREFIX, UNSERVED_PREFIX

    v.n_1_line = read_reserve_report_parts(rolls, LINE_PREFIX)
    v.n_1_uncovered = read_reserve_report_parts(rolls, UNCOVERED_PREFIX)
    v.n_1_lost = read_reserve_report_parts(rolls, LOST_PREFIX)
    v.n_1_unserved = read_reserve_report_parts(rolls, UNSERVED_PREFIX)
    # The compliance fees of the priced limits (engine.output._priced_limits_report): a long polars frame over the
    # realized rows, a row from the last solve that has it; None without a fee.
    from flextool.engine.output._priced_limits_report import read_priced_limits_parts

    v.priced_limits = read_priced_limits_parts(rolls)
    # The stages of a market design (engine.output._market_report): schedules, stage prices and imbalance (each None
    # without a market design) and the cost of the fixes' last-resort slacks (None without a slack used).
    from flextool.engine.output._market_report import read_fix_slack_parts, read_market_parts

    v.market = read_market_parts(rolls)
    v.market_fix_slack = read_fix_slack_parts(rolls)

    return v
