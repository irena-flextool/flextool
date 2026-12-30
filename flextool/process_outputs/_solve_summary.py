"""The solve summary of a run: the text of ``summary_solve.csv`` (costs, period factors, emissions, slacks), its
console lines between the GUI's fold markers, and the CSV file.
"""
import io
import re
from datetime import datetime, timezone

import polars as pl

# The lines around the solve summary printed at the end of a run (the GUI folds similar rows between them).
from flextool.console_markers import SOLVE_SUMMARY_END, SOLVE_SUMMARY_START

from flextool.lean_parquet import full_disk_names
from flextool.process_outputs._annualize import periods_of
from flextool.process_outputs.out_costs import realized_leaf_periods, shown_lines
from flextool.result_table import ResultTable


#: The first line of ``summary_solve.csv`` (followed by the UTC time of the output).
SUMMARY_TITLE = "Diagnostic results from all solves. Output at (UTC): "


def _by_label(total: ResultTable) -> dict[str, float]:
    return dict(zip(total.row_labels, total.values["c0"], strict=True))


def _sum(total: ResultTable) -> float:
    """The sum of the total *total* over its rows."""
    return total.values["c0"].sum()


def _slack_rows(name: str, slack: ResultTable, periods: pl.DataFrame) -> str:
    """A row for each slack above 0 of a column of the period table *slack* in the realized *periods*."""
    cells = slack.on_rows(periods, missing="empty").values
    return "".join(f"{name}, {label}, {period}, {value:.5g}\n"
                   for column, label in zip(cells.columns, slack.column_labels, strict=True) if (cells[column] > 0.0).any()
                   for period, value in zip(periods["period"], cells[column], strict=True) if value is not None and value > 0.0)


def summary_solve_text(par, s, v, r, timestamp=None, *, investment_only: bool = False) -> str:
    """The content of ``summary_solve.csv`` (the GNU MathProg format): the run's costs, period factors,
    emissions and slacks.  Its first line is :data:`SUMMARY_TITLE` and *timestamp* (default: now, UTC).

    *par*, *s*, *v*, *r*: as the output functions take them.  *investment_only*: the run has no dispatch (its only
    solve is a Benders solve without its final solve result).  The objective row is the Benders upper bound; only the investment-type and fixed cost lines and the
    period factors follow (no calculated totals, operation, penalty, emission or slack rows, which need a
    dispatch)."""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not.
    from flextool.engine.preprocess.params._cost_lines import PRE_EXISTING_LINES

    share_of_year = _by_label(par.complete_period_share_of_year)

    # Get period sets (in the run's order)
    from flextool.process_outputs._run_order import RunOrder

    period_in_use = RunOrder(s).periods(share_of_year)

    f = io.StringIO()
    # Header with timestamp
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)
    f.write(f'"{SUMMARY_TITLE}{timestamp}"\n\n')

    # Total cost from solver (M CUR).  Iterate solve names in
    # natural-sort order (so ``roll_0, roll_1, ..., roll_10, ...``
    # not ``roll_1, roll_10, ...``), whatever order ``v.obj.index``
    # carries (that of the parquet concat), as v3.32.0 ordered them.
    f.write('\n')
    if investment_only:
        f.write('"Solve","Objective","The Benders upper bound (investment, operation and penalty costs); the run '
                'has no dispatch, so only the investment and fixed costs are reported below"\n')
    else:
        f.write('"Solve","Objective","Total cost from solver, includes all penalty costs"\n')
    objectives = v.obj.pick(pl.DataFrame({v.obj.columns.columns[0]: ["objective"]}))
    by_solve = zip(objectives.rows["solve"], objectives.values["c0"], strict=True)
    for solve, objective in sorted(by_solve, key=lambda row: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", row[0])]):
        f.write(f'{solve},{objective / 1000000:.12g}\n')

    # Total cost (calculated) full horizon (M CUR).  Mirrors the LP
    # objective: oper + penalty + invest + divest + fixed (pre-existing
    # + invested + divested).  Fixed-cost terms are in the LP obj at
    # flextool.mod:2107-2126; omitting them here would under-report
    # the objective for any scenario with non-zero existing capacity
    # or a non-zero lifetime_fixed_cost on invest/divest entities.
    lines_d = r.costLinesByCause_d
    # A part without a value in a period counts 0 there.
    parts = (r.costOper_and_penalty_d, lines_d.sum_columns([]), r.costFixedPreExisting_d, r.costFixedInvested_d, r.costFixedDivested_d)
    periods = periods_of(*parts)
    total_cost_d = parts[0].on_rows(periods, missing=0)
    for part in parts[1:]:
        total_cost_d = total_cost_d.plus(part.on_rows(periods, missing=0), missing=0)
    total_cost_full = _sum(total_cost_d) / 1000000
    # Realized periods: the rows of the periods some solve realizes (dispatch or investment), each once and
    # from the start of the run (persist_realized_slice / drop_levels).  The full horizon adds the rows no solve
    # realizes: the fixed cost of existing capacity in the last solve's look-ahead periods.
    realized = pl.col("period").is_in(periods_of(s.d_realized_period, s.d_realize_invest)["period"].to_list())
    total_cost_realized = _sum(total_cost_d.where(rows=realized)) / 1000000
    of_line = _by_label(lines_d.column_sums())

    if not investment_only:
        f.write(f'"Total cost (calculated) full horizon (M CUR)",{total_cost_full:.12g},"Discounted total of operational, penalty, fee, investment and fixed costs"\n')
        f.write(f'"Total cost (calculated) realized periods (M CUR)",{total_cost_realized:.12g}\n')
        # The total the objectives count: the calculated total without the constants of existing capacity (its fixed
        # cost, the replacement of reinvest_automatic capacity and its salvage credits), which they leave out.
        constants = (_sum(r.costFixedPreExisting_d) + sum(of_line[line] for line in PRE_EXISTING_LINES)) / 1000000
        f.write(f'"Total cost counted in the objective (M CUR)",{total_cost_full - constants:.12g},'
                '"The solver objective for one deterministic solve that realizes every period it optimises; with '
                'look-ahead periods, the realized part of it (the look-ahead operation is in the solver objective '
                'only); for several solves or a stochastic solve, the realized run total priced as the objectives '
                'price it"\n')

        # Operational costs for realized periods (M CUR)
        operational_costs = _sum(r.costOper_d) / 1000000
        f.write(f'"Operational costs for realized periods (M CUR)",{operational_costs:.12g}\n')

    # The investment-type costs by cost line (M CUR), each counted in the period its event is reported in.
    # A positive salvage value shows as a negative cost.  The pre-existing lines only where they are not 0.
    shown = shown_lines(lines_d)
    for line in (c for c in shown if c not in PRE_EXISTING_LINES):
        f.write(f'"{line[0].upper()}{line[1:]} (M CUR)",{of_line[line] / 1000000:.12g}\n')

    # Fixed costs for existing entities (M CUR)
    fixed_costs_pre_existing = _sum(r.costFixedPreExisting_d) / 1000000
    fixed_costs_invested = _sum(r.costFixedInvested_d) / 1000000
    fixed_costs_divested = _sum(r.costFixedDivested_d) / 1000000

    f.write(f'"Fixed costs for pre-existing entities (M CUR)",{fixed_costs_pre_existing:.12g}\n')
    for line in (c for c in shown if c in PRE_EXISTING_LINES):
        # The replacement of existing reinvest_automatic capacity and the salvage credits of existing capacity.
        f.write(f'"{line[0].upper()}{line[1:]} (M CUR)",{of_line[line] / 1000000:.12g}\n')
    f.write(f'"Fixed costs for invested entities (M CUR)",{fixed_costs_invested:.12g}\n')
    f.write(f'"Fixed cost removal due to divested entities (M CUR)",{fixed_costs_divested:.12g}\n')

    # Penalty (slack) costs for realized periods (M CUR)
    if not investment_only:
        penalty_costs = _sum(r.costPenalty_d) / 1000000
        f.write(f'"Penalty (slack) costs for realized periods (M CUR)",{penalty_costs:.12g}\n')
        # The compliance fees of every priced-limit family (in the total cost above, not in the operational costs
        # line nor in the slack penalties); a line only in a run with a fee, so the summaries of the other runs
        # keep their lines.
        fee_d = getattr(r, "costFee_d", None)
        if fee_d is not None and fee_d.rows.height:
            f.write(f'"Compliance fees for realized periods (M CUR)",{_sum(fee_d) / 1000000:.12g}\n')

    # Period information table
    f.write('\nPeriod')
    for d in period_in_use:
        f.write(f',{d}')
    f.write('\n')

    # Time in use in years
    f.write('"Time in use in years"')
    for d in period_in_use:
        f.write(f',{share_of_year[d]:.12g}')
    f.write('\n')

    # Operational discount factor
    f.write('"Operational discount factor"')
    operations = _by_label(par.inflation_factor_operations_yearly)
    for d in period_in_use:
        f.write(f',{operations[d]:.12g}')
    f.write('\n')

    # Investment discount factor — iterate ``period_in_use`` (the
    # same axis as the "Operational discount factor" / "Time in use
    # in years" rows above) so the per-period values align under
    # the period header.  Earlier HEAD iterated ``s.d_realize_invest``
    # which (a) emits no values for scenarios without realized
    # invest decisions (e.g. ``capacity_margin``, where v3.32.0
    # still wrote ``,1`` against the single p2020 period) and
    # (b) carries a different period order on multi-period invest
    # scenarios than the surrounding rows.  v3.32.0 wrote one
    # value per period in ``period_in_use``.
    f.write('"Investment discount factor"')
    investments = _by_label(par.inflation_factor_investment_yearly)
    for d in period_in_use:
        f.write(f',{investments[d]:.12g}')
    f.write('\n\n')
    if investment_only:
        return f.getvalue()

    # Emissions section
    f.write('Emissions\n')
    # Per scenario path only when the realized periods differ between
    # paths (out_costs.realized_leaf_periods); otherwise one line.
    leaf_periods = realized_leaf_periods(s)
    if len(leaf_periods) > 1:
        for leaf, periods in leaf_periods.items():
            leaf_total = _sum(r.emissions_co2_d.where(rows=pl.col("period").is_in(periods))) / 1000000
            f.write(f'"CO2 [Mt] ({leaf})",{leaf_total:.6g},'
                    f'"System-wide annualized CO2 emissions for realized periods, scenario path {leaf}"\n')
    else:
        co2_total = _sum(r.emissions_co2_d) / 1000000
        f.write(f'"CO2 [Mt]",{co2_total:.6g},"System-wide annualized CO2 emissions for realized periods"\n')

    # Slack variables section
    f.write('\n"Slack variables multiplied by timestep duration and timestep weight, summed over the solved '
            'time steps of each period (creating or removing energy/matter, creating inertia, adding '
            'synchronous generation, creating reserve); capacity margin per period"\n')

    # What the node state slacks create or remove, the inertia, the synchronous generation, the capacity margin, the
    # reserve that is missing and the flow above the ratings of lines after an outage (N-1 security).  The capacity margin's too in every realized period, not only those with an investment decision: the
    # constraint does not depend on them.
    for name, slack in (("Created", r.upward_node_slack_d_sample), ("Removed", r.downward_node_slack_d_sample), ("Inertia", r.q_inertia_d_sample),
                        ("NonSync", r.q_non_synchronous_d_sample), ("CapMargin", r.q_capacity_margin_d_not_annualized),
                        ("Reserve", r.q_reserves_d_sample), ("N1Overload", r.n_1_overload_d_sample)):
        f.write(_slack_rows(name, slack, s.d_realized_period))
    return f.getvalue()


def solve_summary_lines(text: str) -> list[str]:
    """The console lines of the solve summary *text* (:func:`summary_solve_text`): its rows between
    :data:`SOLVE_SUMMARY_START` and :data:`SOLVE_SUMMARY_END`, without the title line (the time of the output)
    and the blank lines around it."""
    rows = text.splitlines()
    if rows and rows[0].startswith(f'"{SUMMARY_TITLE}'):
        rows = rows[1:]
    while rows and not rows[0].strip():
        rows = rows[1:]
    while rows and not rows[-1].strip():
        rows = rows[:-1]
    return [SOLVE_SUMMARY_START, *rows, SOLVE_SUMMARY_END]


def print_solve_summary(text: str) -> None:
    """Print the solve summary (:func:`solve_summary_lines`) to stdout."""
    print("\n".join(solve_summary_lines(text)), flush=True)


def write_summary_csv(par, s, v, r, csv_dir, text=None):
    """Write ``summary_solve.csv`` (:func:`summary_solve_text`; *text* when the caller built it already)."""
    import os
    if text is None:
        text = summary_solve_text(par, s, v, r)
    path = os.path.join(csv_dir, 'summary_solve.csv')
    with full_disk_names(path), open(path, 'w', encoding='utf-8') as f:
        f.write(text)
