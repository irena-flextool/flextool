import numpy as np
import pandas as pd

from flextool.process_outputs._annualize import annualize_dt_to_d
from flextool.process_outputs._solver_noise import snap_within
from flextool.process_outputs.calc_capacity_flows import flows_with_startup


def _agg_period_or_empty(df: pd.DataFrame, realized_periods, period_level: str = 'period') -> pd.DataFrame:
    """Group-by period sum, or an all-zeros frame when df is empty."""
    if df.empty:
        cols = df.columns if hasattr(df, 'columns') else []
        return pd.DataFrame(0.0, index=realized_periods, columns=cols)
    return df[df.index.get_level_values(period_level).isin(realized_periods)].groupby(period_level).sum()


def _reported_start_periods(s) -> pd.Index:
    """The periods in which the start of operation of new capacity has its investment costs reported: the
    realized periods, and the period labels of the stochastic fans (inside a fan the investment costs are
    reported, weighted by the branch weights, also without a solve that realizes the fan's periods)."""
    return s.d_realized_period.union(s.d_realize_invest).union(s.fan_label_period)


def _with_fan(decided: pd.DataFrame, fan: pd.DataFrame) -> pd.DataFrame:
    """A decision of the reported costs (rows: decision period, columns: entity):

    decided_cost[e,d] = decided[e,d] + fan[e,d]
      fan[e,L] = Σ_b pd_branch_weight[b]·decided[e,b] over the branch periods b of a fan label L (``v_invest_fan`` /
      ``v_divest_fan``, recourse); 0 elsewhere.  A shared fan decision is the label's own (its branch weights sum
      to 1); under recourse each branch's own decision carries its branch weight."""
    if fan.empty or len(fan.columns) == 0:
        return decided
    index = decided.index.union(fan.index, sort=False)
    columns = decided.columns.union(fan.columns, sort=False)
    out = decided.reindex(index=index, columns=columns).add(fan.reindex(index=index, columns=columns),
                                                            fill_value=0.0)
    out.index.name = decided.index.name
    out.columns.name = decided.columns.name
    return out


def _invest_with_fan(v) -> pd.DataFrame:
    """The investment of the reported costs (:func:`_with_fan` of ``v_invest`` and ``v_invest_fan``)."""
    return _with_fan(v.invest, v.invest_fan)


def _decisions_long(amount: pd.DataFrame, decision: str) -> pd.DataFrame:
    """``[<decision>, entity, value]`` of a (decision period × entity) frame, without empty cells."""
    long = amount.stack(future_stack=True).rename('value').rename_axis([decision, 'entity']).reset_index()
    return long[long['value'].notna()]


def _invested_mw_at_start(par, s, v) -> pd.DataFrame:
    """``[period_invest, entity, value, start]``: the capacity of each investment decision (MW, MWh; under recourse
    the branch-weighted investment at a fan label, :func:`_invest_with_fan`) and the period it starts to operate in,
    c(d) (``s.edd_invest_commission``; the decision period without a construction lead time)."""
    columns = v.invest.columns
    mw = _invest_with_fan(v).mul(par.entity_unitsize[columns])
    long = _decisions_long(mw, 'period_invest')
    commission = s.edd_invest_commission
    if len(commission) > 0 and not long.empty:
        start = commission.to_frame(index=False).rename(columns={'period': 'start'})
        long = long.merge(start[['entity', 'period_invest', 'start']], on=['entity', 'period_invest'], how='left')
        long['start'] = long['start'].fillna(long['period_invest'])
    else:
        long = long.assign(start=long['period_invest'])
    return long


def _stack_lines(lines: pd.DataFrame, decision: str) -> pd.DataFrame:
    """``[<decision>, line, period, entity, coef]`` of a cost-line parameter (rows (decision period, line,
    period_report), columns entity; CUR per MW of the decision), without empty cells."""
    if lines.empty or len(lines.columns) == 0:
        return pd.DataFrame(columns=[decision, 'line', 'period', 'entity', 'coef'])
    long = lines.stack(future_stack=True).rename('coef')
    long.index = long.index.set_names([decision, 'line', 'period', 'entity'])
    long = long.reset_index()
    return long[long['coef'].notna()].astype({decision: str, 'line': str, 'period': str, 'entity': str})


def _priced(mw: pd.DataFrame, lines: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """``[period, entity, line, value]``: the MW of each decision (``mw`` ``[*keys, mw]``) times its cost lines
    (``lines`` of :func:`_stack_lines`)."""
    if mw.empty or lines.empty:
        return pd.DataFrame(columns=['period', 'entity', 'line', 'value'])
    joined = mw.astype({k: str for k in keys}).merge(lines, on=keys, how='inner')
    return joined.assign(value=joined['mw'] * joined['coef'])[['period', 'entity', 'line', 'value']]


def _cohort_lines(amounts: pd.DataFrame) -> pd.DataFrame:
    """``[period, entity, line, value]`` of a per-cohort decision's cost lines summed by the writer (rows: decision
    period, columns (entity, line, period_report); CUR, read_highs_solution write_v_divest_built / write_v_extend)."""
    if amounts.empty or len(amounts.columns) == 0:
        return pd.DataFrame(columns=['period', 'entity', 'line', 'value'])
    long = amounts.stack(['entity', 'line', 'period_report'], future_stack=True).rename('value').reset_index()
    long = long[long['value'].notna() & long['value'].ne(0.0)]
    return long.rename(columns={'period': 'decision', 'period_report': 'period'})[
        ['period', 'entity', 'line', 'value']].astype({'period': str, 'entity': str, 'line': str})


def cost_lines(par, s, v) -> pd.DataFrame:
    """``[period, entity, line, value]`` (CUR, discounted from the start of the run): the investment-type costs by
    cost line (:data:`COST_LINES`), each in the period its event is reported in.

    LINE. cost[e,line,d'] = Σ_d MW_invest[e,d]·invest_lines[e,d,line,d']              (c(d) reported)
                          + Σ_d MW_divest[e,d]·divest_lines[e,d,line,d']
                          + Σ_{c,d} MW_divest_built[e,c,d]·divest_built_lines[e,c,d,line,d']
                          + Σ_{c,d} MW_extend[e,c,d]·extend_lines[e,c,d,line,d']
                          + Σ_d existing[e,d]·existing_lines[e,d,line,d']
      MW the realized decisions × unitsize (a fan's branch decisions weighted to its label, ``v_invest_fan`` /
      ``v_divest_fan``); the lines per MW of ``_npv`` (``par.entity_invest_lines`` / ``entity_divest_lines``, the
      writer's ``v.divest_built_lines`` / ``v.extend_lines``), existing the user's existing capacity aged over its
      lifetime (``entity_user_existing``, as the fixed cost pre-existing) with the lines of the objective constants of
      existing capacity (``entity_existing_lines``: investment pre-existing, salvage pre-existing).  The lines of
      one decision add up to its term in the objective (the run's lump for an investment); an investment's lines
      are reported only once a solve realizes the period it starts to operate in, or in a fan
      (:func:`_reported_start_periods`)."""
    invest = _invested_mw_at_start(par, s, v)
    invest = invest[invest['start'].isin(_reported_start_periods(s))].rename(columns={'value': 'mw'})
    divest_mw = _with_fan(v.divest, v.divest_fan)
    divest = _decisions_long(divest_mw.mul(par.entity_unitsize.reindex(divest_mw.columns).fillna(1.0)),
                             'period_divest').rename(columns={'value': 'mw'})
    existing = _decisions_long(par.entity_user_existing, 'period').rename(columns={'value': 'mw'})
    parts = [
        _priced(invest[['period_invest', 'entity', 'mw']].rename(columns={'period_invest': 'period_decision'}),
                _stack_lines(par.entity_invest_lines, 'period_decision'), ['period_decision', 'entity']),
        _priced(divest.rename(columns={'period_divest': 'period_decision'}),
                _stack_lines(par.entity_divest_lines, 'period_decision'), ['period_decision', 'entity']),
        _priced(existing.rename(columns={'period': 'period_existing'}),
                _stack_lines(par.entity_existing_lines, 'period_existing'), ['period_existing', 'entity']),
        _cohort_lines(v.divest_built_lines),
        _cohort_lines(v.extend_lines),
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=['period', 'entity', 'line', 'value']).astype({'value': float})
    long = pd.concat(parts, ignore_index=True).astype({'value': float})
    return long.groupby(['period', 'entity', 'line'], sort=False, as_index=False)['value'].sum()


def _named(lines: pd.DataFrame, by_cause: bool) -> tuple[pd.DataFrame, list[str]]:
    """``lines`` (:func:`cost_lines`) with the line names of a cost table (the salvage causes as one
    :data:`SALVAGE` line, :data:`TABLE_LINES`) or, ``by_cause``, of the text summary (:data:`COST_LINES`)."""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not.
    from flextool.engine.preprocess.params._cost_lines import COST_LINES, SALVAGE, SALVAGE_CAUSES, TABLE_LINES
    if by_cause:
        return lines, list(COST_LINES)
    return lines.assign(line=lines['line'].replace(dict.fromkeys(SALVAGE_CAUSES, SALVAGE))), list(TABLE_LINES)


def lines_by_period(lines: pd.DataFrame, entities=None, *, by_cause: bool = False) -> pd.DataFrame:
    """The cost lines ``lines`` (:func:`cost_lines`) of ``entities`` (all when None) summed per period: rows period,
    columns the lines of a cost table (:data:`TABLE_LINES`; ``by_cause``: :data:`COST_LINES`) (CUR)."""
    if entities is not None:
        lines = lines[lines['entity'].isin(list(entities))]
    lines, names = _named(lines, by_cause)
    out = lines.groupby(['period', 'line'], sort=False)['value'].sum().unstack('line')
    out = out.reindex(columns=names, fill_value=0.0).fillna(0.0)
    out.index.name = 'period'
    out.columns.name = 'category'
    return out


def lines_by_entity(lines: pd.DataFrame, entities) -> pd.DataFrame:
    """The cost lines of ``entities``: rows (period, entity), columns the lines of a cost table
    (:data:`TABLE_LINES`) (CUR)."""
    lines, names = _named(lines[lines['entity'].isin(list(entities))], False)
    out = lines.pivot_table(index=['period', 'entity'], columns='line', values='value', aggfunc='sum')
    out = out.reindex(columns=names, fill_value=0.0).fillna(0.0)
    out.columns.name = 'category'
    return out


def fixed_costs_in_service(par, v) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(fixed cost invested, fixed cost reduction of divestments)`` (rows: period, columns: entity; CUR, discounted
    from the start of the run): the fixed cost of the capacity in service in each period it is paid, from the
    capacity of each cohort (``v.cohort_capacity``, read_variables; each period from the last solve that holds it).

    FIX. fixed_invested[e,d] = Σ_{c built, in service in d} (capacity + retired)[c,d]·fc[e,d]·inflation_op[d]·w[d]
         fixed_divested[e,d] = −Σ_{c in service in d} retired[c,d]·fc[e,d]·inflation_op[d]·w[d]
      built: an investment, a later plant of an invested reinvest_automatic chain or a life extension (not the
      existing capacity, whose fixed cost is the fixed cost pre-existing); retired the capacity of the cohort retired
      so far that still counts in d; fc = ``entity_fixed_cost`` (CUR/MW a year), inflation_op the run's operations
      factor; d a period label (a stochastic fan's branch periods at its label, ``w`` the branch weight; 1
      elsewhere).  In one solve these are the objective's fixed-cost terms of the investments, life extensions and
      retirements (invest_cost_p, extend_cost_p, divest_cost_p, divest_built_cost_p), period by period."""
    # The columns: the entities that may invest or extend / retire, and those with built capacity in service / with
    # retired capacity.
    may_invest = [*v.invest.columns, *v.extended.columns]
    may_retire = [*v.divest.columns, *v.divested_built.columns]
    frame = getattr(v, 'cohort_capacity', None)
    if frame is None or frame.height == 0:
        def empty(columns: list) -> pd.DataFrame:
            out = pd.DataFrame(index=pd.Index([], name='period'), columns=list(dict.fromkeys(columns)), dtype=float)
            out.columns.name = 'entity'
            return out
        return empty(may_invest), empty(may_retire)
    rows = frame.select('e', 'label', 'weight', 'built', 'capacity', 'retired').to_pandas().rename(
        columns={'e': 'entity', 'label': 'period'})
    fc = _decisions_long(par.entity_fixed_cost, 'period').rename(columns={'value': 'fc'})
    factor = par.inflation_factor_operations_yearly.rename('factor').rename_axis('period').reset_index()
    rows = (rows.astype({'entity': str, 'period': str})
                .merge(fc.astype({'entity': str, 'period': str}), on=['period', 'entity'], how='left')
                .merge(factor.astype({'period': str}), on='period', how='left'))
    price = rows['fc'].fillna(0.0) * rows['factor'].fillna(0.0) * rows['weight']
    rows = rows.assign(invested=(rows['capacity'] + rows['retired']).where(rows['built'], 0.0) * price,
                       divested=-rows['retired'] * price)
    wide = rows.groupby(['period', 'entity'], sort=False)[['invested', 'divested']].sum().unstack('entity') + 0.0
    wide = wide.reindex(index=list(dict.fromkeys(rows['period'])))
    wide.index.name = 'period'
    held = rows.assign(retiring=rows['retired'].ne(0.0)).groupby('entity', sort=False)[['built', 'retiring']].any()
    invested = wide['invested'].reindex(columns=list(dict.fromkeys([*may_invest, *held.index[held['built']]])),
                                        fill_value=0.0)
    divested = wide['divested'].reindex(columns=list(dict.fromkeys([*may_retire, *held.index[held['retiring']]])),
                                        fill_value=0.0)
    invested.columns.name = divested.columns.name = 'entity'
    return invested, divested


def _ladder_cost_by_process(cost_node_d: pd.DataFrame, taken: pd.DataFrame, flows: pd.DataFrame,
                            step_x_rp: pd.Series, share: pd.Series) -> pd.DataFrame:
    """The price-ladder cost of each process per (d, t) (CUR, as ``cost_commodity_process_dt``): each node's ladder
    cost of a period ``cost_node_d`` (period × node) split over the processes in proportion to their net draw from
    the node in the period, the measure of ``commodity_ladder_balance``::

        net[p,n,d]  = Σ_t (taken[p,n,·,d,t] − flow[p,·,n,d,t]) · step_duration · timestep_weight
        cost[p,d,t] = Σ_n cost_node[n,d] · net[p,n,d] / Σ_p' net[p',n,d] · share[d,t]

    (the period's average tier price times the process's net purchase; a process selling to the node gets a credit),
    ``share`` the step's part of the period (as the system line).  The processes of a period add up to the system
    ladder cost.  A node with no net purchase in a period (within 1e-9 of the processes' draws) has no ladder cost to
    split."""
    nodes = cost_node_d.columns
    buy = taken[taken.columns[taken.columns.get_level_values(1).isin(nodes)]]
    buy = buy.T.groupby(level=[0, 1]).sum().T
    sell = flows[flows.columns[flows.columns.get_level_values(2).isin(nodes)]]
    sell = sell.T.groupby(level=[0, 2]).sum().T
    buy.columns.names = sell.columns.names = ['process', 'node']
    net = buy.sub(sell, fill_value=0.0).mul(step_x_rp, axis=0).groupby(level='period').sum()
    total = net.T.groupby(level='node').sum().T
    node_of = net.columns.get_level_values('node')
    price = cost_node_d.reindex(index=net.index, columns=nodes).div(total.reindex(columns=nodes))
    # A net purchase within the noise of the gross draws (buy and sell cancel) has no price: 0, not a ratio of noise.
    gross = net.abs().T.groupby(level='node').sum().T.reindex(columns=nodes)
    price = price.where(total.reindex(columns=nodes).abs().gt(1e-9 * gross))
    cost_d = net.mul(price.reindex(columns=node_of).to_numpy()).fillna(0.0)
    cost_d = cost_d.T.groupby(level='process').sum().T
    cost_dt = cost_d.reindex(share.index.get_level_values('period'))
    cost_dt.index = share.index
    return cost_dt.mul(share, axis=0)


def compute_costs(par, s, v, r) -> None:
    """Compute all cost quantities (depends on r.costPenalty_* from compute_slacks).

    Per-timestep cost terms must carry the same step-level scaling set as
    the LP objective in flextool.mod: ``step_duration * p_rp_cost_weight``.
    Period-level scaling (``p_inflation_factor_operations_yearly /
    complete_period_share_of_year``) is applied when aggregating *_dt →
    *_d below.
    """
    # --- Commodity costs ---
    # In-memory ``commodity_node`` is derived from the FlexData flow_*
    # frames (covers every (c, n) referenced by an arc, regardless of
    # whether a price was authored).  ``par.commodity_price`` only
    # carries columns for commodities with a populated ``p_commodity_price``
    # entry — so intersect here to avoid KeyError when an arc references
    # a price-less commodity (e.g. coal_chp where coal has only a
    # co2_content row).  Legacy behaviour: cost contribution is 0.
    # Commodities priced on a price ladder (price_ladder_annual /
    # price_ladder_cumulative) are excluded here and priced from v_trade
    # below instead (#57) — the LP objective skips them in the flat
    # commodity-price term (model/core/_objective.py _obj_commodity), so the flat-price
    # output must too, or the ladder commodity would be double-priced (or,
    # without a flat `price` authored, silently cost nothing at all).
    ladder_commodities = getattr(s, 'commodity_with_ladder', pd.Index([], name='commodity'))
    available_commodities = pd.Index(par.commodity_price.columns).unique().difference(ladder_commodities)
    commodity_node = s.commodity_node[
        s.commodity_node.get_level_values('commodity').isin(available_commodities)
    ]
    # The energy taken from a commodity node: the flows and the start-up input draws (startup_input_method), as
    # the LP's commodity_cost_* terms; a draw is MWh per start-up, its MW-average × step_duration (as a flow).
    taken = flows_with_startup(r)
    flow_from_commodity_node = taken[taken.columns[taken.columns.get_level_values(level=1).isin(commodity_node.get_level_values(level=1))]]
    flow_to_commodity_node = r.flow_dt[r.flow_dt.columns[r.flow_dt.columns.get_level_values(level=2).isin(commodity_node.get_level_values(level=1))]]

    # Per-step scaling factor: step_duration × timestep_weight.  Used by all
    # per-(d, t) cost terms below to match the objective in flextool.mod.
    # The LP also weights these terms by pdt_branch_weight[d, t]; normal outputs hold realized rows only, and a
    # realized (d, t) has branch weight 1, so no branch weight is applied here or below.
    step_x_rp = par.step_duration.mul(par.timestep_weight, axis=0)

    commodity_price = par.commodity_price[commodity_node.get_level_values('commodity').unique()]
    commodity_price.columns = commodity_price.columns.join(commodity_node)
    flow_from_commodity_node.columns.names = ['process', 'node', 'sink']
    flow_from_commodity_node.columns = flow_from_commodity_node.columns.join(commodity_price.columns)
    flow_from_commodity = flow_from_commodity_node.T.groupby('commodity').sum().T
    r.cost_commodity_dt = flow_from_commodity.mul(commodity_price).mul(step_x_rp, axis=0)
    flow_to_commodity_node.columns.names = ['process', 'source', 'node']
    flow_to_commodity_node.columns = flow_to_commodity_node.columns.join(commodity_price.columns)
    flow_to_commodity = flow_to_commodity_node.T.groupby('commodity').sum().T
    r.sales_commodity_dt = flow_to_commodity.mul(commodity_price).mul(step_x_rp, axis=0)

    # --- Commodity price ladder (#57): price the tiers from v_trade ---
    # v_trade[c, n, d, i] is decided once per period (no time axis), so its
    # cost is annualised the way the LP objective annualises it
    # (inflation_op/period_share · the period's branch weight,
    # model/_commodity_ladder.py objective_terms) and then spread across the
    # period's (d, t) rows proportionally to step_x_rp, so it folds into
    # cost_commodity_dt / cost_commodity_d / costOper_dt / costOper_d (and
    # out_costs.py's per-(d, t) commodity_cost output) the same way every
    # other commodity cost does, with no separate annualisation of its own.
    ladder_process_dt = None
    trade = getattr(v, 'trade', None)
    if trade is not None and not trade.empty and len(ladder_commodities) > 0:
        trade = trade.loc[:, trade.columns.get_level_values('commodity').isin(ladder_commodities)]
    if trade is not None and not trade.empty:
        unitsize = par.commodity_unitsize.reindex(trade.columns.get_level_values('commodity')).fillna(1.0)
        unitsize.index = trade.columns
        mwh = trade.mul(unitsize, axis=1)

        # Tier price: the period-varying annual ladder price where authored, else the period-constant
        # cumulative ladder price (broadcast over every period present in mwh).
        tiers = mwh.columns.droplevel('node')
        ann_price = par.ladder_price_ann.reindex(index=mwh.index, columns=tiers)
        cum_price = pd.DataFrame(
            np.tile(par.ladder_price_cum.reindex(tiers).to_numpy(), (len(mwh.index), 1)),
            index=mwh.index, columns=tiers,
        )
        price = ann_price.fillna(cum_price)
        price.columns = mwh.columns

        ladder_cost_d = mwh.mul(price)
        ladder_cost_node_d = ladder_cost_d.T.groupby('node').sum().T
        ladder_cost_d.columns = tiers
        ladder_cost_d = ladder_cost_d.T.groupby('commodity').sum().T

        # Spread each period's ladder cost across its (d, t) rows proportionally to step_x_rp (a pure
        # step_duration x timestep_weight share), which reconciles to ladder_cost_d exactly on re-summing.
        share = step_x_rp.div(step_x_rp.groupby(level='period').transform('sum'))
        ladder_cost_dt = ladder_cost_d.reindex(share.index.get_level_values('period'))
        ladder_cost_dt.index = share.index
        ladder_cost_dt = ladder_cost_dt.mul(share, axis=0)
        r.cost_commodity_dt = r.cost_commodity_dt.add(ladder_cost_dt, fill_value=0.0)
        ladder_process_dt = _ladder_cost_by_process(ladder_cost_node_d, taken, r.flow_dt, step_x_rp, share)

    r.cost_commodity_d = r.cost_commodity_dt.groupby('period').sum()
    r.sales_commodity_d = r.sales_commodity_dt.groupby('period').sum()

    # --- Per-process commodity (fuel) buy & sales (additive output layer) ---
    # Attribute fuel cost to the consuming process.  Same dt-price, step_x_rp
    # scaling and sign convention as the per-commodity totals above; only the
    # collapse axis differs (process, not commodity).  Build a price frame
    # whose columns mirror the flow's full column MultiIndex (price selected
    # by each column's commodity level), then a plain element-wise mul — a
    # level= broadcast raises NotImplementedError on the non-unique commodity
    # key.  Summing these over 'process' reproduces r.cost_commodity_dt /
    # r.sales_commodity_dt exactly (reconciliation invariant).
    _price_by_commodity = commodity_price.droplevel('node', axis=1)
    _price_by_commodity = _price_by_commodity.loc[:, ~_price_by_commodity.columns.duplicated()]

    def _per_process_commodity_cost(flow_frame):
        pf = _price_by_commodity.reindex(
            columns=flow_frame.columns.get_level_values('commodity'))
        pf.columns = flow_frame.columns
        return flow_frame.mul(step_x_rp, axis=0).mul(pf).T.groupby('process').sum().T

    r.cost_commodity_process_dt = _per_process_commodity_cost(flow_from_commodity_node)
    if ladder_process_dt is not None:
        r.cost_commodity_process_dt = r.cost_commodity_process_dt.add(ladder_process_dt, fill_value=0.0)
    r.sales_commodity_process_dt = _per_process_commodity_cost(flow_to_commodity_node)

    # --- CO2 emissions ---
    # Emissions of the energy taken from a CO2 node: the flows and the start-up input draws (co2_price_startup,
    # the start-up terms of the CO2 caps).
    flow_outof_cols = taken.columns.copy()
    flow_outof_cols.names = ['process', 'node', 'sink']
    flow_outof_cols = s.process__commodity__node_co2.join(flow_outof_cols)
    flow_outof_cols = flow_outof_cols[~flow_outof_cols.get_level_values('sink').isna()]

    # Removal credit (#19, Q14; c18a gap): join against the DEDICATED
    # removal set (keyed by the CREDITING process's own sink arc), not
    # ``process__commodity__node_co2`` (the emission-side set, keyed by the
    # EMITTING process's source arc).  The old code joined into-flows
    # against the emission set, which only matched a flow back into the
    # SAME process's SAME node -- a same-process round trip -- and missed
    # the LP's actual removal credit (``flow_to_co2_*``), which any OTHER
    # process can earn by delivering into the group's node (e.g. DAC/BECCS
    # distinct from whatever emits in the group).  Net result below still
    # subtracts by (process, node, commodity): a different crediting
    # process produces its OWN (negative) column instead of cancelling the
    # emitting process's column -- correct, since results.md's per-process
    # CO2 cost attributes a removal flow's credit to the process that
    # delivers it, not to whichever process happens to emit at that node.
    flow_into_cols = r.flow_dt.columns.copy()
    flow_into_cols.names = ['process', 'source', 'node']
    flow_into_cols = s.process__commodity__node_co2_removal.join(flow_into_cols)
    flow_into_cols = flow_into_cols[~flow_into_cols.get_level_values('source').isna()]
    flow_into_cols = flow_into_cols.reorder_levels(order=['process', 'commodity', 'source', 'node'])

    flow_outof_node = taken[flow_outof_cols.droplevel('commodity')]
    flow_outof_node.columns.names = ['process', 'node', 'sink']
    flow_outof_node.columns = flow_outof_node.columns.join(flow_outof_cols)

    flow_into_node = r.flow_dt[flow_into_cols.droplevel('commodity')]
    flow_into_node.columns.names = ['process', 'source', 'node']
    flow_into_node.columns = flow_into_node.columns.join(flow_into_cols)

    flow_into_node_grouped = flow_into_node.T.groupby(level=[0, 2, 3]).sum().T
    flow_outof_node_grouped = flow_outof_node.T.groupby(level=[0, 1, 3]).sum().T

    # Within the floors of its flows the net flow is 0 (_solver_noise).
    taken_floor = flows_with_startup(r, floor=True)
    floor_outof = taken_floor[flow_outof_cols.droplevel('commodity')]
    floor_outof.columns = flow_outof_node.columns
    floor_into = r.flow_floor_dt[flow_into_cols.droplevel('commodity')]
    floor_into.columns = flow_into_node.columns
    net_floor = (floor_outof.T.groupby(level=[0, 1, 3]).sum().T
                 .add(floor_into.T.groupby(level=[0, 2, 3]).sum().T, fill_value=0))
    net_flow = snap_within(flow_outof_node_grouped.sub(flow_into_node_grouped, fill_value=0), net_floor)
    # Emissions are physical MWh, so only step_duration applies here (no
    # timestep_weight).  timestep_weight is added downstream on the monetary
    # group_cost_co2_dt to match the objective's CO2-price term
    # (flextool.mod ~line 2312-2336).
    net_flow_with_duration = net_flow.mul(par.step_duration, axis=0)
    r.process_emissions_co2_dt = net_flow_with_duration.mul(par.commodity_co2_content, axis=1, level='commodity')

    cols_df = r.process_emissions_co2_dt.columns.to_frame(index=False)
    cols_df['type'] = 'unit'
    cols_df.loc[cols_df['process'].isin(s.process_connection), 'type'] = 'connection'
    r.process_emissions_co2_dt.columns = pd.MultiIndex.from_frame(
        cols_df[['type', 'process', 'commodity', 'node']]
    )

    # Reported annual emissions (tonnes) must match the already-weighted CO2
    # cap and CO2 cost: weight each (d, t) by par.timestep_weight (=1.0 with
    # no/uniform timeset_weights → byte-identical) before the period sum.
    # process_emissions_co2_dt carries step_duration but NOT timestep_weight
    # (see net_flow_with_duration above), so this is the only weight applied.
    r.process_emissions_co2_d = annualize_dt_to_d(r.process_emissions_co2_dt, par.timestep_weight, par.complete_period_share_of_year)

    r.emissions_co2_d = r.process_emissions_co2_d.sum(axis=1)
    r.emissions_co2_dt = r.process_emissions_co2_dt.sum(axis=1)

    # Group CO2 is reported for every group with group__node members, priced, capped or neither: the emissions of
    # a fuel are counted at the node it leaves (process_emissions_co2_dt's 'node' level), so a group holds the
    # emissions of the commodity nodes among its members.  Inner join: a process/node in no group is in no group's
    # total (Index.join's default how='left' would keep it with group=NaN); the physical emissions outputs above
    # (process_emissions_co2_d etc.) cover it.
    group_process_co2_columns = r.process_emissions_co2_dt.columns.join(s.group_node, how='inner')
    r.group_process_emissions_co2_dt = pd.DataFrame(
        r.process_emissions_co2_dt[group_process_co2_columns.droplevel('group')].to_numpy(),
        index=r.process_emissions_co2_dt.index, columns=group_process_co2_columns)
    r.group_co2_dt = r.group_process_emissions_co2_dt.T.groupby('group').sum().T
    # Reported annual group emissions (tonnes): weight each (d, t) by
    # par.timestep_weight (=1.0 with no/uniform timeset_weights →
    # byte-identical) before the period sum so it matches the CO2 cap/cost.
    # group_co2_dt derives from process_emissions_co2_dt (step_duration only,
    # no timestep_weight), so this is the only weight applied.
    r.group_co2_d = annualize_dt_to_d(r.group_co2_dt, par.timestep_weight, par.complete_period_share_of_year)

    # The CO2 cost is attributed over the CO2-priced or CO2-capped groups only.  A group outside that set has no
    # price; its price would reindex to NaN, and cost_process_co2_dt's groupby('process').sum() below treats an
    # all-NaN group as 0 (pandas sum() skips NaN) rather than leaving the process out, emitting a spurious all-zero
    # 'co2' cost column/row for every process whose node is only in unpriced groups.
    co2_cost_groups = s.group_co2_limit.union(s.group_co2_price)
    group_cost_co2_columns = group_process_co2_columns[
        group_process_co2_columns.get_level_values('group').isin(co2_cost_groups)]
    group_co2_cost_dt = r.group_co2_dt.loc[:, r.group_co2_dt.columns.isin(co2_cost_groups)]
    # Monetary CO2 cost = emissions × price.  Emissions already carry
    # step_duration; add timestep_weight to match the objective's CO2-price
    # term (flextool.mod ~line 2312-2336 where it has
    # step_duration × timestep_weight).  Per-period cost_co2 is then
    # aggregated from the rp-weighted cost_dt directly (instead of
    # multiplying the annualized physical emissions by price, which would
    # drop the per-step rp weighting).
    r.group_cost_co2_dt = group_co2_cost_dt.mul(par.group_co2_price).mul(par.timestep_weight, axis=0)
    r.group_cost_co2_d = r.group_cost_co2_dt.groupby('period').sum()
    r.cost_co2_dt = r.group_cost_co2_dt.sum(axis=1)
    r.cost_co2_d = r.group_cost_co2_d.sum(axis=1)

    # --- Per-process CO2 cost (additive output layer) ---
    # group_process_emissions_co2_dt replicates per-process emissions once per
    # group the process's node belongs to; the priced/capped groups' columns
    # are multiplied by the dt group price (column-aligned to the 'group'
    # level) and timestep_weight, then groupby('process').sum() — this SUMS
    # the per-group charges over every priced group the process touches,
    # matching the LP objective and calc_costs.py:104-127.  Summing over
    # 'process' reproduces r.cost_co2_dt.
    _co2_price = par.group_co2_price.reindex(columns=group_cost_co2_columns.get_level_values('group'))
    _co2_price.columns = group_cost_co2_columns
    r.cost_process_co2_dt = (
        r.group_process_emissions_co2_dt[group_cost_co2_columns]
        .mul(_co2_price)
        .mul(par.timestep_weight, axis=0)
        .T.groupby('process').sum().T
    )

    # --- Operational costs ---
    # Mod objective (~line 2347-2376): flow × unitsize × varCost ×
    # step_duration × timestep_weight × inflation / period_share ×
    # pdt_branch_weight.
    #
    # The mod splits the ``other_operational_cost`` contribution into
    # three sums keyed by ``pssdt_varCost_noEff``,
    # ``pssdt_varCost_eff_unit_source``/``_sink``, and
    # ``_eff_connection``.  For ``min_load_efficiency`` processes the
    # source-side sum also contains a ``section × online × unitsize``
    # term (flextool.mod line 2358-2364).  In Python this term is
    # folded into ``r.flow_dt`` on the source-side (p, source, p)
    # tuple by ``calc_capacity_flows.compute_capacity_and_flows``
    # (line 58-59): ``flow_val.add(online × section × unitsize)`` when
    # the process uses ``min_load_efficiency``.  Multiplying that
    # pre-aggregated source-side flow by the per-(p, source, sink)
    # varCost here therefore reproduces both the slope and the section
    # contributions in a single matmul, matching the objective.  See
    # ``test_cost_aggregation_semantics.TestMinLoadEfficiencySectionTerm``
    # for the regression guard.
    relevant_flows = r.flow_dt.loc[:, r.flow_dt.columns.intersection(par.process_source_sink_varCost.columns)]
    cost_flows = relevant_flows.mul(step_x_rp, axis=0).mul(par.process_source_sink_varCost, axis=1)
    r.cost_process_other_operational_cost_dt = cost_flows.T.groupby(level=0).sum().T.reindex(columns=s.process, fill_value=0.0)

    # --- Startup costs ---
    # Mod objective (~line 2337-2346): v_startup × startup_cost × unitsize
    # × timestep_weight × inflation / period_share × pdt_branch_weight.
    # No step_duration: startup is a per-event (not per-hour) cost.
    r.process_startup_dt = v.startup_linear.add(v.startup_integer, fill_value=0)
    # Shut-downs per step (unit counts, relative to the step's ramp predecessor as the start-ups): read by the
    # ramp envelope (the output that the stopping units give is forced movement, not ramp room).
    r.process_shutdown_dt = v.shutdown_linear.add(v.shutdown_integer, fill_value=0)
    r.cost_startup_dt = pd.DataFrame(0.0, index=r.process_startup_dt.index, columns=s.process_online, dtype=float)
    valid_processes = s.process_online.intersection(r.process_startup_dt.columns).intersection(par.process_startup_cost.columns)
    if len(valid_processes) > 0:
        cost = r.process_startup_dt[valid_processes].mul(par.entity_unitsize[valid_processes], axis=1)
        periods = cost.index.get_level_values('period')
        period_costs = par.process_startup_cost.loc[periods, valid_processes]
        period_costs.index = cost.index
        r.cost_startup_dt[valid_processes] = cost.mul(period_costs).mul(par.timestep_weight, axis=0)

    # --- Ramp costs ---
    # The LP objective (model/core/_objective.py _obj_ramp_cost): (v_ramp_up + v_ramp_down) × unitsize × ramp_cost
    # × timestep_weight × inflation / period_share × pdt_branch_weight.  No step_duration: a change of the flow is
    # a per-event cost, as a start-up.  Up + down, never |up − down| (the objective's value, also when an
    # interior-point solution leaves both slightly > 0).  A coarse process's change sits at the first fine step of
    # its coarse step (0 at the others).  Columns: the processes with a ramp cost.
    ramp_cost = par.process_ramp_cost
    ramp_procs = pd.Index(ramp_cost.columns.get_level_values(0).unique(), name='process')
    r.cost_ramp_dt = pd.DataFrame(0.0, index=r.flow_dt.index, columns=ramp_procs, dtype=float)
    ramp = v.ramp_up.add(v.ramp_down, fill_value=0)
    ramp_arcs = ramp.columns.intersection(ramp_cost.columns) if len(ramp.columns) else ramp_cost.columns[:0]
    if len(ramp_arcs) > 0:
        cost = ramp[ramp_arcs].mul(
            par.entity_unitsize.reindex(ramp_arcs.get_level_values(0)).to_numpy(), axis=1)
        periods = cost.index.get_level_values('period')
        arc_costs = ramp_cost.loc[periods, ramp_arcs]
        arc_costs.index = cost.index
        cost = cost.mul(arc_costs).mul(par.timestep_weight, axis=0)
        r.cost_ramp_dt = (cost.T.groupby(level=0).sum().T
                          .reindex(index=r.flow_dt.index, columns=ramp_procs, fill_value=0.0))

    # --- Investment costs ---
    # The investment-type costs by cost line, each in the period its event is reported in (cost_lines), discounted
    # from the start of the run; the fixed costs in each period they are paid.
    r.cost_lines = cost_lines(par, s, v)
    # The fixed cost of existing capacity: the user's existing capacity aged over its lifetime, in every period of
    # the run.  The capacity carried from earlier solves and the retirements are in the fixed costs of the capacity
    # in service (fixed_costs_in_service), so neither is charged here (a single solve: the same as
    # p_entity_all_existing, the mod objective term at flextool.mod:2395-2398).
    r.cost_entity_fixed_pre_existing = (par.entity_user_existing * par.entity_fixed_cost).mul(
        par.inflation_factor_operations_yearly, axis=0)
    # The fixed cost of new capacity and the fixed cost retirements save, in each period they are paid / saved.
    r.cost_entity_fixed_invested, r.cost_entity_fixed_divested = fixed_costs_in_service(par, v)

    # Under ``recourse`` the LP weights the decisions' terms by pd_branch_weight[period]: the fan's investments and
    # retirements are the branch-weighted v_invest_fan / v_divest_fan at the label, and the per-cohort decisions'
    # lines the writer's (weighted to the label), whose lines are the label's (a branch period takes its label's
    # years).

    # --- Aggregate operational costs (depends on r.costPenalty_* from compute_slacks) ---
    r.costOper_dt = (r.cost_commodity_dt.sum(axis=1) -
                     r.sales_commodity_dt.sum(axis=1) +
                     r.cost_process_other_operational_cost_dt.sum(axis=1) +
                     r.cost_startup_dt.sum(axis=1) +
                     r.cost_ramp_dt.sum(axis=1) +
                     r.cost_co2_dt
                     )
    r.costPenalty_dt = (r.costPenalty_node_state_upDown_dt.sum(axis=1) +
                        r.costPenalty_inertia_dt.sum(axis=1) +
                        r.costPenalty_non_synchronous_dt.sum(axis=1) +
                        r.costPenalty_reserve_upDown_dt.sum(axis=1))
    # The last-resort slacks of the fixes of a market design's stages (out_market): only in a run that used one.
    from flextool.process_outputs.out_market import fix_slack_cost_lines

    for line in fix_slack_cost_lines(v, s.dt_realize_dispatch).values():
        r.costPenalty_dt = r.costPenalty_dt.add(line, fill_value=0.0)

    r.cost_process_other_operational_cost_d = r.cost_process_other_operational_cost_dt.groupby('period').sum()
    r.cost_variable_d = r.cost_process_other_operational_cost_d.sum(axis=1)

    r.cost_startup_d = _agg_period_or_empty(r.cost_startup_dt, s.d_realized_period)
    r.cost_ramp_d = _agg_period_or_empty(r.cost_ramp_dt, s.d_realized_period)
    r.costPenalty_inertia_d = _agg_period_or_empty(r.costPenalty_inertia_dt, s.d_realized_period)
    r.costPenalty_non_synchronous_d = _agg_period_or_empty(r.costPenalty_non_synchronous_dt, s.d_realized_period)
    r.costPenalty_reserve_upDown_d = _agg_period_or_empty(r.costPenalty_reserve_upDown_dt, s.d_realized_period)

    r.costOper_d = r.costOper_dt.groupby('period').sum() \
                                .mul(par.inflation_factor_operations_yearly, axis=0) \
                                .div(par.complete_period_share_of_year, axis=0)
    r.costPenalty_d = r.costPenalty_dt.groupby('period').sum() \
                                .mul(par.inflation_factor_operations_yearly, axis=0) \
                                .div(par.complete_period_share_of_year, axis=0)
    r.costPenalty_d = r.costPenalty_d.add(r.costPenalty_capacity_margin_d, fill_value=0)
    r.costOper_and_penalty_d = r.costOper_d.add(r.costPenalty_d, fill_value=0)
    # The compliance fees (out_fees): per step annualised and discounted like the operating costs, per period a
    # year's fee discounted like operations.  Not a slack penalty, but part of the total cost.
    from flextool.process_outputs.out_fees import fee_cost_lines

    fee_dt, fee_period = fee_cost_lines(v, par, s.dt_realize_dispatch)
    r.costFee_d = pd.Series(dtype=float)
    for line in fee_dt.values():
        r.costFee_d = r.costFee_d.add(line.groupby(level='period').sum()
                                      .mul(par.inflation_factor_operations_yearly, axis=0)
                                      .div(par.complete_period_share_of_year, axis=0).dropna(), fill_value=0)
    for line in fee_period.values():
        r.costFee_d = r.costFee_d.add(line.mul(par.inflation_factor_operations_yearly).dropna(), fill_value=0)
    if len(r.costFee_d):
        r.costOper_and_penalty_d = r.costOper_and_penalty_d.add(r.costFee_d, fill_value=0)

    r.costFixedPreExisting_d = r.cost_entity_fixed_pre_existing.sum(axis=1)
    r.costFixedInvested_d = r.cost_entity_fixed_invested.sum(axis=1)
    r.costFixedDivested_d = r.cost_entity_fixed_divested.sum(axis=1)
    r.costLines_d = lines_by_period(r.cost_lines)
    r.costLinesByCause_d = lines_by_period(r.cost_lines, by_cause=True)
