import pandas as pd

from flextool.process_outputs.calc_costs import lines_by_entity
from flextool.process_outputs.out_fees import fee_cost_lines
from flextool.process_outputs.out_market import fix_slack_cost_lines, fix_slack_process_costs
from flextool.process_outputs._pandas_bridge import by_storage, storage_flows


def shown_lines(lines: pd.DataFrame) -> list[str]:
    """The cost lines of ``lines`` (columns: the lines of a cost table, or of the text summary by cause) a table
    shows, in their order: every line, the two pre-existing ones only where they are not 0 (the objective constants
    of existing capacity, as *fixed cost pre-existing*)."""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not.
    from flextool.engine.preprocess.params._cost_lines import PRE_EXISTING_LINES
    return [c for c in lines.columns
            if c not in PRE_EXISTING_LINES or bool(lines[c].fillna(0.0).ne(0.0).any())]


def generic(par, s, v, r, debug):
    if debug:
        results = []
        df = pd.concat([par.inflation_factor_operations_yearly, par.inflation_factor_investment_yearly], axis=1)
        df.columns = ["operations discount factor","investments discount factor"]
        df.columns.name = "param"
        results.append((df, 'discountFactors_d_p'))

        df = par.entity_annuity
        results.append((df, 'entity_annuity_d_p'))

        return results


def cost_summaries(par, s, v, r, debug):
    """Cost summaries for periods and timesteps"""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not.
    from flextool.engine.preprocess.params._cost_lines import PRE_EXISTING_LINES

    results = []

    # Common calculations
    discount_ops = par.inflation_factor_operations_yearly
    period_share = par.complete_period_share_of_year
    to_millions = 1000000

    # 1. Costs at timestep level (non-annualized)
    costs_dt = pd.DataFrame(index=s.dt_realize_dispatch, dtype=float)
    costs_dt.columns.name = 'category'
    costs_dt['commodity_cost'] = r.cost_commodity_dt.sum(axis=1)
    # Sign convention: store the LP obj contribution.  flextool.mod's
    # commodity term is `+ price × BUY - price × SELL` (lines ~1985-2000),
    # so the obj contribution from sales is `-r.sales_commodity_dt`
    # — revenue shows as a negative value, matching costOper_dt's
    # `- r.sales_commodity_dt` (calc_costs.py:158-163).  Without the
    # negation, sum(costs_dt categories) ≠ costOper_dt + costPenalty_dt
    # by 2×|sales|, which propagates into costs_discounted_p_.
    costs_dt['commodity_sales'] = -r.sales_commodity_dt.sum(axis=1)
    costs_dt['co2'] = r.cost_co2_dt
    costs_dt['other operational'] = r.cost_process_other_operational_cost_dt.sum(axis=1)
    costs_dt['starts'] = r.cost_startup_dt.sum(axis=1)
    costs_dt['ramps'] = r.cost_ramp_dt.sum(axis=1)
    # With penalty_method=off on every node, v.q_state_up/down have no
    # columns, so costPenalty_node_state_upDown_dt is empty and the 'up'/
    # 'down' keys never attach to the upDown level (KeyError on .xs).  Guard
    # like the reserve slack terms below and the per-entity path (line ~265).
    try:
        costs_dt['upward slack penalty'] = r.costPenalty_node_state_upDown_dt.xs('up', level='upDown', axis=1).sum(axis=1)
    except KeyError:
        costs_dt['upward slack penalty'] = 0
    try:
        costs_dt['downward slack penalty'] = r.costPenalty_node_state_upDown_dt.xs('down', level='upDown', axis=1).sum(axis=1)
    except KeyError:
        costs_dt['downward slack penalty'] = 0
    costs_dt['inertia slack penalty'] = r.costPenalty_inertia_dt.sum(axis=1)
    costs_dt['non-synchronous slack penalty'] = r.costPenalty_non_synchronous_dt.sum(axis=1)
    try:
        costs_dt['upward reserve slack penalty'] = r.costPenalty_reserve_upDown_dt.xs('up', level='updown', axis=1).sum(axis=1)
    except KeyError:
        costs_dt['upward reserve slack penalty'] = 0.0
    try:
        costs_dt['downward reserve slack penalty'] = r.costPenalty_reserve_upDown_dt.xs('down', level='updown', axis=1).sum(axis=1)
    except KeyError:
        costs_dt['downward reserve slack penalty'] = 0.0
    # The last-resort slacks of the fixes of a market design's stages (out_market): a line only in a run that used
    # one.
    for line, cost in fix_slack_cost_lines(v, costs_dt.index).items():
        costs_dt[line] = cost
    # The compliance fees (out_fees): a line only in a run with a fee, so the tables of the other runs keep their
    # columns.  Not slack penalties: their own lines.
    fee_dt, _fee_period = fee_cost_lines(v, par, costs_dt.index)
    for line, cost in fee_dt.items():
        costs_dt[line] = cost

    results.append((costs_dt, 'costs_dt_p'))

    # 2. Annualized, inflation adjusted and years represented (derived from costs_dt)
    dispatch_costs_pure_period = costs_dt.groupby(level='period').sum()
    dispatch_costs_annualized_period = dispatch_costs_pure_period.div(period_share, axis=0) / to_millions
    # discount_ops = inflation_factor_operations_yearly already sums
    # (1+r)^y × p_years_represented[d,y] over the represented years of d
    # (preprocessing/period_calculated_params.py:287-301), so multiplying
    # by it produces the horizon-weighted NPV directly.  Multiplying by
    # par.years_represented_d on top of that double-counts the year
    # weighting and shows up as sum(costs_discounted) = obj × years_rep.
    dispatch_costs_inflation_adjusted = (
        dispatch_costs_annualized_period
        .mul(discount_ops, axis=0)
    )

    # 3. Discounted and inflation adjusted (with years represented) investment costs.
    # Indexed by d_realize_invest ∪ d_realized_period ∪ period_in_use:
    # invest/divest and fixed_invested/fixed_divested only have rows in
    # d_realize_invest, but fixed-cost-pre-existing applies in every period
    # that the LP objective sees — which is ``period_in_use`` (every period
    # carrying a non-zero ``complete_period_share_of_year``).  Excluding
    # ``period_in_use`` periods that are NOT in d_realized_period dropped
    # fixed_pre_existing rows that the LP DID charge for (e.g. the ``all``
    # scenario realizes p2020 dispatch but charges fixed_pre_existing for
    # p2020+p2025 via ``years_represented``; bare
    # ``d_realize_invest ∪ d_realized_period`` discarded p2025's row on
    # assignment to ``investment_costs``, leaving the per-category sum 1000
    # M-CUR below summary's full-horizon total).
    # The fixed cost of existing capacity is reported in every period of the run (also one no solve realizes,
    # the last solve's look-ahead, which the fixed-cost lumps of new capacity cover too).
    period_in_use = par.complete_period_share_of_year.index
    lines = r.costLines_d
    investment_index = (s.d_realize_invest.union(s.d_realized_period).union(period_in_use)
                        .union(r.costFixedPreExisting_d.index).union(lines.index))
    investment_costs = pd.DataFrame(index=investment_index, dtype=float)
    investment_costs.columns.name = 'category'
    # The investment-type costs by cost line (calc_costs.cost_lines), each in the period its event is reported in;
    # the two pre-existing lines (objective constants, as the fixed cost pre-existing) only where they are not 0.
    shown = shown_lines(lines)
    for line in shown:
        if line in PRE_EXISTING_LINES:
            continue
        investment_costs[line] = lines[line].reindex(investment_index) / to_millions
    investment_costs['fixed cost pre-existing'] = r.costFixedPreExisting_d / to_millions
    for line in (c for c in shown if c in PRE_EXISTING_LINES):
        investment_costs[line] = lines[line].reindex(investment_index) / to_millions
    investment_costs['fixed cost invested'] = r.costFixedInvested_d / to_millions
    investment_costs['fixed cost reduction of divestments'] = r.costFixedDivested_d / to_millions
    investment_costs['capacity margin penalty'] = r.costPenalty_capacity_margin_d / to_millions
    _fee_dt, fee_period = fee_cost_lines(v, par, costs_dt.index, period_index=investment_index)
    for line, cost in fee_period.items():
        # A year's fee of the per-period rows (or of a settled limit), discounted like operations.
        investment_costs[line] = cost.mul(discount_ops.reindex(investment_index)) / to_millions
    investment_costs = investment_costs.fillna(0.0)

    # Annualized: every category is the discounted cost divided by the period's discount factor (investment for the
    # cost lines, operations for the others): an event spread evenly over the period's years, a fixed cost its
    # yearly amount.
    discount_inv = par.inflation_factor_investment_yearly
    annual_invest_costs = pd.DataFrame(index=investment_index, columns=investment_costs.columns, dtype=float)
    annual_invest_costs.columns.name = 'category'
    for line in shown:
        annual_invest_costs[line] = investment_costs[line].div(discount_inv.reindex(investment_index), axis=0)
    for column in ('fixed cost pre-existing', 'fixed cost invested', 'fixed cost reduction of divestments',
                   'capacity margin penalty', *fee_period):
        annual_invest_costs[column] = investment_costs[column].div(discount_ops.reindex(investment_index), axis=0)
    annual_invest_costs = annual_invest_costs.fillna(0.0)

    # 4. Combined summary (investment + dispatch aggregated to period)
    all_periods = s.d_realized_period.union(s.d_realize_invest)
    summary = pd.DataFrame(index=all_periods, dtype=float)
    summary.columns.name = 'parameter'

    # Without inflation and years (so, pure annual results)
    summary_annualized = annual_invest_costs.join(dispatch_costs_annualized_period)
    results.append((summary_annualized, 'annualized_costs_d_p'))

    # With years_represented adjusted with inflation (same as model).
    # Outer join: investment_costs is indexed by d_realize_invest (only
    # periods where invest/divest is realized), but dispatch_costs covers
    # d_realized_period (every realized period).  A left join on
    # investment_costs would silently drop dispatch costs for periods
    # without investment activity (e.g. y2020_2029_2x5y dispatches in
    # both p2020 and p2025 but only realizes invest in p2020).
    summary_inflation_years = investment_costs.join(
        dispatch_costs_inflation_adjusted, how='outer'
    ).fillna(0.0)
    results.append((summary_inflation_years, 'costs_discounted_d_p'))

    # With years_represented adjusted with inflation (same as model).
    # Outer join: investment_costs is indexed by d_realize_invest (only
    # periods where invest/divest is realized), but dispatch_costs covers
    # d_realized_period (every realized period).  A left join on
    # investment_costs would silently drop dispatch costs for periods
    # without investment activity (e.g. y2020_2029_2x5y dispatches in
    # both p2020 and p2025 but only realizes invest in p2020).
    summary_inflation_years = investment_costs.join(
        dispatch_costs_inflation_adjusted, how='outer'
    ).fillna(0.0)
    results.append((summary_inflation_years.sum(axis=0), 'costs_discounted_p_'))

    return results


def cost_breakdown_by_entity(par, s, v, r, debug):
    """Per-entity cost break-down at the PERIOD level (unit / connection / node / storage / group).

    Purely additive over the existing per-entity intermediates in
    ``calc_costs.py`` / ``calc_slacks.py``.  Each table mirrors ``cost_summaries`` arithmetic
    EXACTLY, only collapsed per-entity instead of system-wide, so summing a
    per-entity table over its entities reconciles against the system summary
    (``annualized_costs_d_p`` / ``costs_discounted_d_p``); the compliance fees
    are the exception (their own per-constraint / per-group tables).  Ten tables: unit,
    connection (each with its market fix slack penalties), node (its balance slack penalties), storage (its
    state node's other costs, under the storage's name), group (its reserve, inertia, non-synchronous and
    capacity margin penalties) — in annualized (M CUR/a) and discounted (M CUR) flavours.

    Index = (period, entity) MultiIndex with the entity level named
    'unit'/'connection'/'node'/'storage'/'group'; columns = single level named 'category'.
    PERIOD-LEVEL ONLY — no per-timestep tables (this deliberately avoids the
    CSV writer's positional solve-injection on dt-indexed frames).

    Fuel/commodity cost is attributed to the consuming process; multi-group
    CO2 cost is the sum over every priced group a process touches (matching the
    LP objective).
    """
    results = []

    discount_ops = par.inflation_factor_operations_yearly
    period_share = par.complete_period_share_of_year
    to_millions = 1000000

    # Entity sets for the three entity types.  Operational/startup/fuel/co2
    # process frames are sliced to the processes of the relevant type; the
    # invest/fixed frames (already per-entity) are sliced the same way.
    # The node table holds the node-balance slack penalties only; the costs of a storage (its state node's
    # investment, retirement and fixed-cost lines) are in the storage table, under the storage's name.
    # A built-in storage's internal connection (its flow part) reports in the storage table, summed with
    # its state node in each line.
    storage_processes = list(storage_flows(s).get_level_values('process'))
    internal = set(storage_processes)
    entity_specs = (
        ('unit', list(s.process_unit), 'unit'),
        ('connection', [c for c in s.process_connection if c not in internal], 'connection'),
        ('node', [], 'node'),
        ('storage', list(s.node_state) + storage_processes, 'storage'),
        ('group', [], 'group'),
    )
    # The last-resort slacks of the market stages' fixes, by the process whose fix the slack broke (out_market).
    fix_slack = fix_slack_process_costs(v, s.dt_realize_dispatch)

    def _slice_cols(frame, entities):
        """Columns of ``frame`` restricted to ``entities`` (present only)."""
        return [e for e in entities if e in frame.columns]

    def _op_annualized(frame, entities):
        """Operational dt frame → per-(period, entity) annualized Series
        (M CUR/a).  Matches dispatch_costs_annualized_period."""
        cols = _slice_cols(frame, entities)
        if not cols:
            return None
        per_d = frame[cols].groupby('period').sum().div(period_share, axis=0) / to_millions
        return per_d.stack(future_stack=True)

    def _op_discounted(frame, entities):
        """Operational dt frame → per-(period, entity) discounted Series
        (M CUR).  Matches dispatch_costs_inflation_adjusted."""
        cols = _slice_cols(frame, entities)
        if not cols:
            return None
        per_d = (
            frame[cols].groupby('period').sum()
            .div(period_share, axis=0)
            .mul(discount_ops, axis=0)
            / to_millions
        )
        return per_d.stack(future_stack=True)

    def _inv_discounted(frame, entities):
        """Already-discounted M-path per-entity frame → per-(period, entity)
        Series (M CUR).  Matches investment_costs (/1e6 only)."""
        cols = _slice_cols(frame, entities)
        if not cols:
            return None
        return (frame[cols] / to_millions).stack(future_stack=True)

    def _inv_annualized(frame, entities, *, discount):
        """Already-discounted M-path per-entity frame → per-(period, entity)
        annualized Series (M CUR/a): remove the supplied discount factor.
        Matches annual_invest_costs."""
        cols = _slice_cols(frame, entities)
        if not cols:
            return None
        return (frame[cols].div(discount, axis=0) / to_millions).stack(future_stack=True)

    for kind, entities, level_name in entity_specs:
        # Build (annualized_pieces, discounted_pieces) dicts keyed by category.
        ann_pieces: dict = {}
        dis_pieces: dict = {}

        # --- Operational (process / node-state) ---
        # commodity_sales is NEGATED to match out_costs.py:40 sign convention.
        op_specs = [
            ('commodity_cost', r.cost_commodity_process_dt, 1.0),
            ('commodity_sales', r.sales_commodity_process_dt, -1.0),
            ('co2', r.cost_process_co2_dt, 1.0),
            ('other operational', r.cost_process_other_operational_cost_dt, 1.0),
            ('starts', r.cost_startup_dt, 1.0),
            ('ramps', r.cost_ramp_dt, 1.0),
            *((line, frame, 1.0) for line, frame in fix_slack.items()),
        ]
        for cat, frame, sign in op_specs:
            src = frame if sign == 1.0 else frame.mul(sign)
            a = _op_annualized(src, entities)
            d = _op_discounted(src, entities)
            if a is not None:
                ann_pieces[cat] = a
            if d is not None:
                dis_pieces[cat] = d

        # --- Node-state slack penalties (node table only) ---
        # Same operational annualized/discounted treatment (they flow through
        # costs_dt_p → annualized/discounted in the system path,
        # out_costs.py:44-45).  The slack penalty applies to every balance
        # node carrying a state-slack variable (the frame's own columns) —
        # which is a SUPERSET of s.node_state (storage-state nodes).  Slicing
        # to s.node_state here would drop the penalties of balance-only nodes
        # and break the system reconciliation, so use the frame's own node
        # columns as the entity set instead of ``entities``.
        if kind == 'node':
            slack = r.costPenalty_node_state_upDown_dt
            for cat, ud in (('upward slack penalty', 'up'),
                            ('downward slack penalty', 'down')):
                try:
                    sub = slack.xs(ud, level='upDown', axis=1)
                except KeyError:
                    continue
                slack_nodes = list(sub.columns)
                a = _op_annualized(sub, slack_nodes)
                d = _op_discounted(sub, slack_nodes)
                if a is not None:
                    ann_pieces[cat] = a
                if d is not None:
                    dis_pieces[cat] = d

        # --- Group-level penalties (group table only) ---
        # The reserve, inertia and non-synchronous slack penalties per step like the system lines (costs_dt_p), a
        # group's reserve slacks summed over its reserves; the capacity margin penalty per period, already
        # discounted (its annualized value without the operations discount factor), as in the system path.
        if kind == 'group':
            group_dt = [('inertia slack penalty', r.costPenalty_inertia_dt),
                        ('non-synchronous slack penalty', r.costPenalty_non_synchronous_dt)]
            reserve = r.costPenalty_reserve_upDown_dt
            for cat, ud in (('upward reserve slack penalty', 'up'), ('downward reserve slack penalty', 'down')):
                if ud in reserve.columns.get_level_values('updown'):
                    group_dt.append((cat, reserve.xs(ud, level='updown', axis=1).T.groupby(level='node_group').sum().T))
            for cat, frame in group_dt:
                a = _op_annualized(frame, list(frame.columns))
                d = _op_discounted(frame, list(frame.columns))
                if a is not None:
                    ann_pieces[cat] = a
                if d is not None:
                    dis_pieces[cat] = d
            margin = r.costPenalty_capacity_margin_dg
            d = _inv_discounted(margin, list(margin.columns))
            a = _inv_annualized(margin, list(margin.columns), discount=discount_ops)
            if a is not None:
                ann_pieces['capacity margin penalty'] = a
            if d is not None:
                dis_pieces['capacity margin penalty'] = d

        # --- Investment-type cost lines (already discounted, by event) ---
        # The lines of the class's entities (calc_costs.cost_lines), each in the period its event is reported in;
        # the annualized value is the discounted one divided by the period's investment discount factor.  Only for
        # a class with a line (dispatch-only models have none); the pre-existing lines only where not 0.
        own = lines_by_entity(r.cost_lines, entities)
        if not own.empty:
            factor = par.inflation_factor_investment_yearly.reindex(own.index.get_level_values('period')).to_numpy()
            for line in shown_lines(own):
                dis_pieces[line] = own[line] / to_millions
                ann_pieces[line] = own[line].div(factor) / to_millions

        # --- Fixed costs (already discounted M-path) ---
        # Skip categories whose sliced frame is empty (no capacity of the class in service).  Annualized: the
        # discounted cost without the period's operations discount factor (the yearly fixed cost).
        inv_specs = [
            ('fixed cost pre-existing', r.cost_entity_fixed_pre_existing),
            ('fixed cost invested', r.cost_entity_fixed_invested),
            ('fixed cost reduction of divestments', r.cost_entity_fixed_divested),
        ]
        for cat, frame in inv_specs:
            d = _inv_discounted(frame, entities)
            a = _inv_annualized(frame, entities, discount=discount_ops)
            if a is not None:
                ann_pieces[cat] = a
            if d is not None:
                dis_pieces[cat] = d

        for pieces, flavour in ((ann_pieces, 'annualized'), (dis_pieces, 'discounted')):
            if not pieces:
                # Empty guard: no category pieces — skip the append.
                continue
            df = pd.concat(pieces, axis=1)
            df.columns.name = 'category'
            # After future_stack the entity level is the last index level;
            # name the (period, entity) levels explicitly.
            df.index = df.index.set_names(['period', level_name])
            if kind == 'storage':
                df.index = by_storage(df.index, s, level='storage')
                df = df.fillna(0.0).groupby(level=['period', 'storage'], sort=False).sum()
            df = df.fillna(0.0).sort_index()
            key = f'cost_{kind}_{flavour}_d_ec'
            results.append((df, key))

    return results


def realized_leaf_periods(s) -> dict[str, pd.Index]:
    """``{leaf: realized periods on that scenario path}`` for the per-path CO2 reports.

    ``s.d_leaf`` maps each period of a stochastic solve to the scenario
    path(s) holding it (a pre-reveal trunk period is on every path).  Only
    realized periods reach the outputs, so the map is cut to
    ``s.d_realized_period`` first: forecast-branch periods never count.
    Paths left with the same realized periods are one timeline and collapse
    into one entry; the result has more than one entry only when realized
    periods genuinely differ between paths.  Empty when there is no tree.
    """
    if s.d_leaf.empty:
        return {}
    realized = s.d_realized_period
    if isinstance(realized, pd.MultiIndex):
        realized = realized.get_level_values('period')
    realized = set(realized)
    d_leaf = s.d_leaf[s.d_leaf.get_level_values('period').isin(realized)]
    out: dict[str, pd.Index] = {}
    seen: set[tuple] = set()
    for leaf in d_leaf.get_level_values('leaf').unique():
        periods = d_leaf[d_leaf.get_level_values('leaf') == leaf].get_level_values('period').unique()
        key = tuple(sorted(periods))
        if key not in seen:
            seen.add(key)
            out[leaf] = periods
    return out


def CO2(par, s, v, r, debug):
    """Annualized CO2 Mt for groups by period"""
    results = []

    # Calculate CO2 emissions in Mt, reported per scenario path when the
    # realized periods belong to more than one (see
    # :func:`realized_leaf_periods`); otherwise one "model_wide" column.
    co2_mt = (r.emissions_co2_d * par.years_represented_d) / 1000000
    leaf_periods = realized_leaf_periods(s)
    if len(leaf_periods) > 1:
        totals = {leaf: co2_mt.reindex(periods).sum() for leaf, periods in leaf_periods.items()}
        co2_summary = pd.DataFrame(totals, index=["CO2 [Mt]"])
        co2_summary.index.name = 'param_CO2'
        co2_summary.columns.name = 'path'
    else:
        total_co2 = co2_mt.sum(axis=0)
        co2_summary = pd.DataFrame(index=["CO2 [Mt]"], columns=["model_wide"], data=total_co2)
        co2_summary.index.name = 'param_CO2'
        co2_summary.columns.name = 'scope'
    results.append((co2_summary, 'CO2__'))

    # Whole-model co2 emissions by period (annualized, t/a; summed over the periods with their years represented
    # they give CO2__)
    co2_d = r.emissions_co2_d.to_frame(name='model_wide')
    co2_d.columns.name = 'scope'
    results.append((co2_d, 'CO2_d'))

    # Process co2 emissions (annualized — plot rule 'y' weights by years_represented for horizon totals)
    process_co2 = r.process_emissions_co2_d.groupby(['period']).sum()
    results.append((process_co2, 'process_co2_d_eee'))

    # Group co2 emissions (annualized): every group with node members
    results.append((r.group_co2_d, 'CO2_d_g'))
    return results
