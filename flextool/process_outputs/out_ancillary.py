import pandas as pd

from flextool.process_outputs.out_storage import by_storage, processes_by_storage, to_storage_unit


def connection(par, s, v, r, debug):
    """Connection flow for periods and time"""

    results = []

    # Return timestep results
    results.append((r.connection_dt, 'connection_dt_eee'))
    results.append((r.connection_losses_dt, 'connection_losses_dt_eee'))

    # Annualize: r.connection_d / r.connection_losses_d from calc_connections
    # are already in MWh (v_flow × step_duration summed per period); dividing
    # by complete_period_share_of_year scales them to MWh/year.
    r.connection_d = r.connection_d.div(par.complete_period_share_of_year, axis=0)
    r.connection_losses_d = r.connection_losses_d.div(par.complete_period_share_of_year, axis=0)

    # Return period results
    results.append((r.connection_d, 'connection_d_eee'))
    results.append((r.connection_losses_d, 'connection_losses_d_eee'))

    return results


def connection_wards(par, s, v, r, debug):
    """Connection flow to right node and to left node for periods and time"""

    results = []

    # Return timestep results
    results.append((r.connection_to_left_node__dt, 'connection_leftward_dt_eee'))
    results.append((r.connection_to_right_node__dt, 'connection_rightward_dt_eee'))

    # Return period results
    results.append((r.connection_to_right_node__d, 'connection_rightward_d_eee'))
    results.append((r.connection_to_left_node__d, 'connection_leftward_d_eee'))

    return results


def connection_cf(par, s, v, r, debug):
    """Connection capacity factors for periods"""
    complete_hours = par.complete_period_share_of_year * 8760
    connection_cols = r.process_sink_flow_d.columns[r.process_sink_flow_d.columns.get_level_values(0).isin(s.process_connection)]
    connection_capacity = r.entity_all_capacity[connection_cols.droplevel(1).unique()].rename_axis('process', axis=1)
    connection_capacity.columns = connection_capacity.columns.get_level_values(0)
    # v_flow is MW (MWh/h); multiply by step_duration for MWh before the CF ratio.
    results = (
        r.connection_dt.abs()
        .mul(par.step_duration, axis=0)
        .groupby('period').sum()
        .div(connection_capacity, level=0)
        .div(complete_hours, axis=0)
    )
    # CF undefined for zero-capacity connections -> NaN (see unit_cf_outputNode).
    results = results.replace([float('inf'), float('-inf')], float('nan'))
    results.columns.names = ['connection']
    return results, 'connection_cf_d_e'


def reserves(par, s, v, r, debug):
    """Process reserves for timesteps and periods"""
    results = []

    # Timestep-level reserves; a built-in storage's under its name (its internal connection or units summed).
    results.append((processes_by_storage(r.reserves_dt, s), 'process_reserve_upDown_node_dt_eppe'))

    # Period-level reserves (average)
    results.append((processes_by_storage(r.reserves_d, s), 'process_reserve_average_d_eppe'))

    # Reserve price results
    results.append((v.dual_reserve_balance, 'reserve_prices_dt_ppg'))

    return results


def investment_duals(par, s, v, r, debug):
    """The effective investment dual of each unit, connection and storage (by its state node)."""
    results = []

    # Synthesized effective investment dual per entity type.
    # Complete signed marginal value (objective per MW) of one more MW of
    # investment capacity, folding every binding regime (a/b/c).  Positive
    # means more investment in this entity would lower the objective.
    combined = _synthesize_invest_dual(v, par, s)
    if not combined.empty:
        units = [c for c in combined.columns if c in s.process_unit]
        connections = [c for c in combined.columns if c in s.process_connection]
        # Only a storage's state node is invested in among the nodes: its value is reported under the storage.
        nodes = [c for c in combined.columns if c in s.node_state]
        if units:
            results.append((combined[units], 'dual_invest_effective_unit_d_e'))
        if connections:
            results.append((combined[connections], 'dual_invest_effective_connection_d_e'))
        if nodes:
            storages = _with_tied_flows(combined, nodes, par, s)
            storages.columns = by_storage(storages.columns, s, level=storages.columns.name)
            # Per unit of the storage's capacity (a built-in storage's state node is in its node's unit).
            storages = to_storage_unit(storages, s, inverse=True)
            results.append((storages, 'dual_invest_effective_storage_d_e'))

    return results


def _with_tied_flows(combined: "pd.DataFrame", nodes: list, par, s) -> "pd.DataFrame":
    """The effective dual of each state node in *nodes*, with that of the flow processes tied to it added.

    A tied built-in storage (``s.storage_tie``, ``model/_storage_ties.py``) invests one unit of each tied process
    with each unit of energy, so one more unit of the storage is one more unit of all of them: each tied process's
    value per MW times its unit size, per unit of energy (÷ the state node's unit size), is added to the state
    node's value per MWh."""
    out = combined[nodes].copy()
    tie = getattr(s, "storage_tie", None)
    if tie is None or not len(tie):
        return out
    for process, node in tie:
        if node in out.columns and process in combined.columns:
            ratio = float(par.entity_unitsize[process]) / float(par.entity_unitsize[node])
            out[node] = out[node] + combined[process] * ratio
    return out


def _synthesize_invest_dual(v, par, s=None) -> "pd.DataFrame":
    """Complete SIGNED effective investment dual, per (entity, period).

    Returns the full marginal value of one more MW of investment capacity in
    an entity, in objective units per MW.  Sign convention (user-confirmed):
    POSITIVE means more investment in this entity would IMPROVE (lower) the
    objective.

    The value folds every binding investment regime (≤1 nonzero per
    entity-period at a non-degenerate optimum).  Each source is first put in
    objective-per-MW units, then NEGATED, then summed:

    - (b) upper-cap binds — the ``<=`` row duals
      (``maxInvest_period``/``maxInvest_total``/``maxCumulative`` and the
      group ``maxInvestGroup_*`` caps).  Their raw HiGHS dual is NEGATIVE;
      negate → POSITIVE (the cap holds the entity back, so more would help).
      The units cap ``maxInvest_units`` (``maxInvest_var_bound[_n]``: the
      units the period and total limits leave) runs parallel to them, so a
      binding limit's dual may sit on it instead; it is per v_invest unit,
      so it is divided by ``entity_unitsize`` as (a) is.
    - (c) lower-floor binds — the ``>=`` row duals
      (``minInvest_period``/``minInvest_total``/``minCumulative`` and the
      group ``minInvestGroup_*`` floors).  Their raw dual is POSITIVE;
      negate → NEGATIVE (the floor over-forces capacity, so more would hurt).
    - (a) not built — the v_invest COLUMN reduced cost
      (``dual_invest_unit``/``connection``/``node``), correctly scaled by
      ``1/scale_the_objective`` (Increment 2).  It is in objective per
      v_invest-unit, so divide by ``entity_unitsize`` (mirroring the
      standalone path in ``investment_duals``) to reach objective per MW;
      the reduced cost is ≥0, so negate → NEGATIVE (unprofitable to build).
    - (d) interior, binds nothing → 0.

    SOLVE-ONLY BROADCAST (read off ``drop_levels.py``): ``dual_maxInvest_total``,
    ``dual_minInvest_total``, and their group counterparts
    ``dual_maxInvestGroup_total`` / ``dual_minInvestGroup_total`` — the rows
    they mirror are each now one row per entity/group over the whole chain
    horizon, period summed out — are all collapsed to a single-row
    ``RangeIndex(1)`` (period-less) and so must be broadcast across the
    period axis of a sibling before combining.  The group pair is expanded
    to member entities FIRST (still period-less), then broadcast the same
    way as the entity-level pair.

    The broadcast period axis is taken from a per-period sibling dual when
    one is non-empty; otherwise (a binding total cap is the SOLE family, so
    every per-period dual AND every regime-(a) col_dual is empty because
    presolve dropped the fixed columns) it falls back to ``s.ed_invest`` —
    the realized invest (entity, period) set, solution- and
    presolve-independent — broadcasting each capped entity's value over
    only that entity's own invest periods.

    All duals are obj/MW; non-binding constraints contribute 0.
    """
    import pandas as pd

    # Collect all entity-level constraint duals, aligned to the same columns
    # and index.  Every contribution is appended already NEGATED so the final
    # sum carries the signed obj/MW convention documented above.
    entity_duals: list[pd.DataFrame] = []

    # A reference (entity, period) frame to broadcast the period-less
    # ``dual_maxInvest_total`` across.  Prefer a per-period sibling that
    # actually carries the period axis.  The per-period constraint-dual
    # families are each independently emission-gated, so when a per-entity
    # ``maxInvest_total`` cap is the ONLY binding family they are all empty.
    # The regime-(a) column reduced-cost frames
    # (``dual_invest_unit``/``connection``/``node``) usually carry a
    # realized-``period`` index, but a binding total cap FIXES ``v_invest``
    # at its bound, so presolve drops those columns and their col_dual is
    # absent too — leaving all eight candidates empty.  Only
    # ``period_ref.index`` is used for the broadcast, so the differing
    # column axis name on these fallbacks is irrelevant.
    period_ref: pd.DataFrame | None = next(
        (
            df
            for df in (
                v.dual_maxInvest_period,
                v.dual_maxInvest_units,
                v.dual_minInvest_period,
                v.dual_maxCumulative,
                v.dual_minCumulative,
                v.dual_invest_unit,
                v.dual_invest_connection,
                v.dual_invest_node,
            )
            if not df.empty
        ),
        None,
    )

    # Solution-/presolve-INDEPENDENT fallback for the realized invest-period
    # axis: the ``s.ed_invest`` set (entity, period), already restricted to
    # realized invest periods by ``drop_levels`` (joined to
    # ``d_realize_invest``).  When every dual-frame candidate above is empty
    # (sole-binding total cap), broadcast each capped entity's max-total
    # value across ONLY that entity's own invest periods — NOT the union of
    # all model periods, which would fabricate spurious (entity, period)
    # rows for entities not investable in those periods.
    ed_invest_idx = None
    if s is not None and getattr(s, 'ed_invest', None) is not None:
        ei = s.ed_invest
        if getattr(ei, 'names', None) is not None and 'entity' in ei.names \
                and 'period' in ei.names:
            ed_invest_idx = ei

    def _broadcast(df: "pd.DataFrame") -> "pd.DataFrame | None":
        """Broadcast a period-less (single-row ``RangeIndex``) dual frame
        across periods: ``period_ref`` when available, else each column's
        own realized invest periods from ``ed_invest_idx`` (shared by
        ``dual_maxInvest_total``, ``dual_minInvest_total`` and, after their
        member expansion, ``dual_{max,min}InvestGroup_total``).  ``None``
        when neither fallback is available (drop it, don't fabricate 0)."""
        if period_ref is not None:
            out = pd.DataFrame(
                {c: df.iloc[0][c] for c in df.columns},
                index=period_ref.index,
            )
            out.columns.name = df.columns.name
            return out
        if ed_invest_idx is not None:
            row = df.iloc[0]
            cols = {}
            for c in df.columns:
                periods = ed_invest_idx[
                    ed_invest_idx.get_level_values('entity') == c
                ].get_level_values('period').unique()
                if len(periods) == 0:
                    continue
                cols[c] = pd.Series(row[c], index=periods)
            if not cols:
                return None
            out = pd.DataFrame(cols)
            out.index.name = 'period'
            out.columns.name = df.columns.name
            return out
        return None

    # (b) Max-side ``<=`` duals: raw < 0 → negate → POSITIVE.
    #     ``dual_maxInvest_total`` is solve-only → broadcast over periods.
    for df in (v.dual_maxInvest_period, v.dual_maxInvest_total, v.dual_maxCumulative):
        if df.empty:
            continue
        if df is v.dual_maxInvest_total:
            df = _broadcast(df)
            if df is None:
                continue
        entity_duals.append(df.mul(-1.0))
    # The units cap is per v_invest unit: divide by entity_unitsize (obj/v_invest-unit → obj/MW) as in (a).
    if not v.dual_maxInvest_units.empty:
        units_cap = v.dual_maxInvest_units
        entity_duals.append(units_cap.div(par.entity_unitsize[units_cap.columns]).mul(-1.0))

    # (c) Min-side ``>=`` duals: raw > 0 → negate → NEGATIVE.
    for df in (v.dual_minInvest_period, v.dual_minCumulative):
        if df.empty:
            continue
        entity_duals.append(df.mul(-1.0))

    # ``dual_minInvest_total`` is now solve-only (one row per entity
    # over the chain horizon) — broadcast it over periods the same way as
    # ``dual_maxInvest_total`` above, instead of adding it directly.
    if not v.dual_minInvest_total.empty:
        df = _broadcast(v.dual_minInvest_total)
        if df is not None:
            entity_duals.append(df.mul(-1.0))

    # (b)/(c) group caps/floors: expand group → member entities, then negate.
    if not v.group_entity_invest.empty:
        group_map = v.group_entity_invest  # columns: group, entity
        for group_df in (
            v.dual_maxInvestGroup_period, v.dual_maxInvestGroup_cumulative,
            v.dual_minInvestGroup_period, v.dual_minInvestGroup_cumulative,
        ):
            if group_df.empty:
                continue
            for group_name in group_df.columns:
                members = group_map.loc[group_map['group'] == group_name, 'entity'].tolist()
                if not members:
                    continue
                group_series = group_df[group_name]
                expanded = pd.DataFrame(
                    {entity: group_series for entity in members},
                    index=group_series.index,
                )
                expanded.columns.name = 'entity'
                entity_duals.append(expanded.mul(-1.0))

        # dual_{max,min}InvestGroup_total are now solve-only (one row
        # per group over the chain horizon, like the entity-level totals).
        # Expand to member entities FIRST (still period-less), then
        # broadcast the expanded per-entity frame over periods the same way
        # dual_maxInvest_total is broadcast above.
        for group_df in (v.dual_maxInvestGroup_total, v.dual_minInvestGroup_total):
            if group_df.empty:
                continue
            for group_name in group_df.columns:
                members = group_map.loc[group_map['group'] == group_name, 'entity'].tolist()
                if not members:
                    continue
                # Create per-entity columns with the group's (still
                # period-less) dual value, then broadcast over periods.
                group_series = group_df[group_name]
                expanded = pd.DataFrame(
                    {entity: group_series for entity in members},
                    index=group_series.index,
                )
                expanded.columns.name = 'entity'
                expanded = _broadcast(expanded)
                if expanded is None:
                    continue
                entity_duals.append(expanded.mul(-1.0))

    # (a) Not-built regime — v_invest COLUMN reduced cost.  Divide by
    #     entity_unitsize (obj/v_invest-unit → obj/MW), then negate.  These
    #     frames have a period index and a 'unit'/'connection'/'node' column
    #     axis; rename to the common 'entity' axis before combining.
    for col_dual in (v.dual_invest_unit, v.dual_invest_connection, v.dual_invest_node):
        if col_dual.empty:
            continue
        per_mw = col_dual.div(par.entity_unitsize[col_dual.columns])
        per_mw = per_mw.rename_axis('entity', axis=1)
        entity_duals.append(per_mw.mul(-1.0))

    if not entity_duals:
        return pd.DataFrame()

    # Align all DataFrames to a common (index, columns) and sum.
    combined = entity_duals[0]
    for df in entity_duals[1:]:
        combined = combined.add(df, fill_value=0.0)
    combined = combined.fillna(0.0)

    # The synthesized dual is naturally in CUR/MW (units & connections) and
    # CUR/MWh (storage nodes): the LP capacity is in MW(h) and the objective
    # coefficient was lifted ×1000 from the per-kW input invest_cost
    # (_npv.py annuity).  Divide by 1000 so the REPORTED marginal
    # matches the input convention the user types — CUR/kW (units &
    # connections) and CUR/kWh (storage nodes).  Single choke point: every
    # regime flows through `combined`, and the node-vs-process split happens
    # downstream by column membership, so one divide is correct for all.
    return combined.div(1000.0)


def co2_duals(par, s, v, r, debug):
    """CO2 emission-cap shadow prices in Currency / tCO2 (positive = cost).

    Units: the polars ``co2_max_period`` / ``co2_max_total`` constraints
    (``model/core/``) carry the cap RHS in **raw tonnes** (input
    ``co2_max_period`` is ``[tCO2]``) against a tonnes LHS
    (``v_flow·unitsize·p_co2_content``), so the raw dual is already
    **Δobj / Δ(tonnes) = Currency/tCO2** — there is NO ÷1000.  (The legacy
    ``.mod`` divided both sides by 1000 and the dual needed a ÷1000 to undo
    it; the polars port does not, so applying ÷1000 here would under-report
    the price 1000× — see the CO2-units investigation.)  The dual is in NPV
    currency because the objective discounts operational costs; for the
    per-period cap we divide by inflation_factor_operations_solve[d] (the
    factor of the solve that realizes d, which its objective and duals carry;
    not the run-level factor of the reported costs) to recover nominal
    Currency/tCO2 at period d (mirroring
    v_dual_node_balance).  Sign is always flipped so binding caps show as
    positive costs — negatives should ring alarm bells.

    The cumulative (total) cap has no single period to un-discount against
    (it spans all periods in the sum, each weighted by the years it
    represents), so it is reported in NPV currency per horizon tonne (same
    convention as investment duals).  Its scalar per group is broadcast
    across periods for uniform (period × group) shape.  For a stochastic
    solve ``v.dual_co2_max_total`` already holds the sum of its per-path
    ``co2_max_total_path`` duals (read_variables._fold_co2_total_path,
    item 183): the value of one more tonne of the budget in every path.
    """
    import pandas as pd

    results = []
    periods = s.d_realized_period

    # Period-limited shadow price: (period × group) in nominal Currency/tCO2
    if not v.dual_co2_max_period.empty:
        co2_period_price = (-v.dual_co2_max_period).astype(float)
        co2_period_price = co2_period_price.div(
            par.inflation_factor_operations_solve.reindex(co2_period_price.index), axis=0
        )
        # The raw dual of a forecast-branch period carries that branch's probability; normal outputs hold
        # realized periods only, whose branch weight is 1, so the dual needs no un-weighting.
        co2_period_price.columns.name = 'group'
        co2_period_price.index.name = 'period'
        results.append((co2_period_price, 'co2_price_period_d_g'))

    # Cumulative limit shadow price: scalar per group, broadcast across periods.
    # Kept in NPV currency (no single period to un-discount against).
    if not v.dual_co2_max_total.empty:
        total_row = v.dual_co2_max_total.iloc[0]  # Series indexed by group
        total_price = (-total_row).astype(float)
        co2_total_price = pd.DataFrame(
            {g: [total_price[g]] * len(periods) for g in total_price.index},
            index=pd.Index(periods, name='period'),
        )
        co2_total_price.columns.name = 'group'
        results.append((co2_total_price, 'co2_price_total_d_g'))

    return results


def inertia_results(par, s, v, r, debug):
    """Inertia results for groups and individual entities"""

    results = []

    # 1. Calculate unit_inertia for all (process, node) without groups
    unit_inertia = pd.DataFrame(index=s.dt_realize_dispatch, columns=pd.MultiIndex.from_tuples([], names=['process', 'node']), dtype=float)

    # === SOURCE-BASED INERTIA ===
    s.process_source_with_inertia = par.process_source.columns[list(par.process_source.loc['inertia_constant'] > 0)]
    pss_source_inertia = s.process_source_sink_alwaysProcess[
        s.process_source_sink_alwaysProcess.droplevel('sink').isin(s.process_source_with_inertia)
    ]
    s.process_source_with_inertia.names = ['process', 'node']

    # Online processes - group by (process, source) since online_dt is indexed by process only
    pss_source_online_inertia = pss_source_inertia[pss_source_inertia.get_level_values('process').isin(s.process_online)]
    process_online_inertia = pss_source_online_inertia.droplevel('sink').unique()
    process_online_inertia.names = ['process', 'node']
    online_inertia_procs = process_online_inertia.get_level_values('process').unique()

    unit_inertia[process_online_inertia] = ( r.process_online_dt[online_inertia_procs]
        .mul(par.entity_unitsize[online_inertia_procs], axis=1, level=0)
        .mul(par.process_source.loc['inertia_constant'][process_online_inertia]) )

    # Flow processes
    pss_source_flow_inertia = pss_source_inertia[~pss_source_inertia.get_level_values('process').isin(s.process_online)]
    flow_inertia_cols = pss_source_flow_inertia.intersection(r.flow_dt.columns)
    process_flow = flow_inertia_cols.droplevel('sink').unique()
    par_process_source_inertia = par.process_source[process_flow].loc['inertia_constant']
    par_process_source_inertia.index = flow_inertia_cols.join(par_process_source_inertia.index)
    flows_weighted_source = (
        r.flow_dt[flow_inertia_cols]
        .mul(par_process_source_inertia) )

    # Sum across sinks for each (process, source)
    unit_inertia_source_flow = flows_weighted_source.T.groupby(level=['process', 'source']).sum().T
    unit_inertia_source_flow.columns.names = ['process', 'node']
    unit_inertia[unit_inertia_source_flow.columns] = unit_inertia_source_flow

    # === SINK-BASED INERTIA ===
    s.process_sink_with_inertia = par.process_sink.columns[list(par.process_sink.loc['inertia_constant'] > 0)]
    pss_sink_inertia = s.process_source_sink_alwaysProcess[
        s.process_source_sink_alwaysProcess.droplevel('source').isin(s.process_sink_with_inertia)
    ]
    s.process_sink_with_inertia.names = ['process', 'node']

    # Online processes - group by (process, sink) since online_dt is indexed by process only
    pss_sink_online_inertia = pss_sink_inertia[pss_sink_inertia.get_level_values('process').isin(s.process_online)]
    process_online_inertia = pss_sink_online_inertia.droplevel('source').unique()
    process_online_inertia.names = ['process', 'node']
    online_inertia_procs = process_online_inertia.get_level_values('process').unique()

    unit_inertia[process_online_inertia] = ( r.process_online_dt[online_inertia_procs]
        .mul(par.entity_unitsize[online_inertia_procs], axis=1, level=0)
        .mul(par.process_sink.loc['inertia_constant'][process_online_inertia]) )

    # Flow processes
    pss_sink_flow_inertia = pss_sink_inertia[~pss_sink_inertia.get_level_values('process').isin(s.process_online)]
    flow_inertia_cols = pss_sink_flow_inertia.intersection(r.flow_dt.columns)
    process_flow = flow_inertia_cols.droplevel('source').unique()
    par_process_sink_inertia = par.process_sink[process_flow].loc['inertia_constant']
    par_process_sink_inertia.index = flow_inertia_cols.join(par_process_sink_inertia.index)
    flows_weighted_sink = (
        r.flow_dt[flow_inertia_cols]
        .mul(par_process_sink_inertia) )

    # Sum across sources for each (process, sink)
    unit_inertia_sink_flow = flows_weighted_sink.T.groupby(level=['process', 'sink']).sum().T
    unit_inertia_sink_flow.columns.names = ['process', 'node']
    unit_inertia[unit_inertia_sink_flow.columns] = unit_inertia_sink_flow

    # 2. Add group dimension by joining with group_node
    group_unit_inertia = pd.DataFrame(index=s.dt_realize_dispatch, columns=pd.MultiIndex.from_tuples([], names=['group', 'process', 'node']), dtype=float)

    for g in s.groupInertia:
        # The (process, node) columns of unit_inertia whose node is in the group (as in inertia_constraint: the
        # arcs whose inertia side node is in g).
        group_nodes = s.group_node[s.group_node.get_level_values('group') == g].get_level_values('node')
        cols = unit_inertia.columns[unit_inertia.columns.get_level_values('node').isin(group_nodes)]
        # Add group level to columns
        group_cols = pd.MultiIndex.from_arrays(
            [[g] * len(cols), cols.get_level_values(0), cols.get_level_values(1)],
            names=['group', 'process', 'node']
        )
        group_unit_inertia[group_cols] = unit_inertia[cols].values

    results.append((group_unit_inertia, 'nodeGroup_unit_node_inertia_dt_gee'))

    # 3. Group inertia - sum by group
    group_inertia = group_unit_inertia.T.groupby(level='group').sum().T
    results.append((group_inertia, 'nodeGroup_inertia_dt_g'))

    # 4. Largest flow per group
    largest_flow = pd.DataFrame(index=s.dt_realize_dispatch, dtype=float)
    largest_flow.columns.name = 'group'

    for g in s.groupInertia:
        group_nodes = s.group_node[s.group_node.get_level_values('group') == g].get_level_values('node')
        process_sink_in_group = s.process_sink[s.process_sink.get_level_values('sink').isin(group_nodes)]
        pss_sink = s.process_source_sink_alwaysProcess[
            s.process_source_sink_alwaysProcess.droplevel('source').isin(process_sink_in_group)
        ]

        flow_cols = pss_sink.intersection(r.flow_dt.columns)
        largest_flow[g] = r.flow_dt[flow_cols].max(axis=1)

    results.append((largest_flow, 'nodeGroup_inertia_largest_flow_dt_g'))

    return results


def slack_variables(par, s, v, r, debug):
    """Slack variables for reserves, non-synchronous, inertia, and capacity margin"""

    results = []

    # 1. Reserve slack variables
    results.append((r.q_reserves_dt, 'nodeGroup_slack_reserve_dt_eeg'))

    # 2. Non-synchronous slack variables
    results.append((r.q_non_synchronous_dt, 'nodeGroup_slack_nonsync_dt_g'))

    # 3. Inertia slack variables
    results.append((r.q_inertia_dt, 'nodeGroup_slack_inertia_dt_g'))

    # 4. Capacity margin slack variables (for investment periods only)
    results.append((r.q_capacity_margin_d_not_annualized, 'nodeGroup_slack_capacity_margin_d_g'))

    # 5. Period-level slack variables (annualized)
    results.append((r.q_reserves_d, 'nodeGroup_slack_reserve_d_eeg'))
    results.append((r.q_inertia_d, 'nodeGroup_slack_inertia_d_g'))
    results.append((r.q_non_synchronous_d, 'nodeGroup_slack_nonsync_d_g'))

    return results


#: The parameters of ``group_co2_plan_dt_gp``, in column order (engine.output._co2_plan).
CO2_PLAN_PARAMETERS = ("planned", "realised", "limit", "limit_total")


def co2_plan(par, s, v, r, debug):
    """The CO2 plan of an upper solve and the limits of the rolls that follow it (``co2_max_nested_method``
    *cap_from_upper_level*, ``group_co2_plan_dt_gp``, tonnes): rows (solve, period, time), columns (group, parameter):
    ``planned`` the upper solve's cumulative CO2 of the period at the end of each step, ``realised`` the cumulative
    realised CO2 of the period at each realised step, ``limit`` what a roll may have emitted in the period by its
    horizon end (at that step), ``limit_total`` the same for ``co2_max_total`` (represented tonnes).  Each solve
    keeps its own rows.  Nothing without such a group."""
    report = getattr(v, "co2_plan_report", None)
    if report is None or report.height == 0:
        return []
    frame = report.to_pandas()
    wide = frame.pivot_table(index=["solve", "period", "time"], columns=["group", "parameter"], values="value",
                             aggfunc="last", sort=False)
    order = [(g, p) for g in dict.fromkeys(frame["group"]) for p in CO2_PLAN_PARAMETERS if (g, p) in wide.columns]
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(order, names=["group", "parameter"]))
    return [(wide.astype(float), 'group_co2_plan_dt_gp')]


#: The measures of ``nodeGroup_capacity_margin_d_g``, in column order (engine.output._capacity_margin.capacity_margin_report).
CAPACITY_MARGIN_COLUMNS = (
    "margin", "peak_demand", "demand", "requirement", "firm", "vre", "storage_flow", "unit_flow",
    "connections_net", "consumption", "dumped", "counted", "shortfall", "penalty_cost", "capacity_price",
)
_CM_ROWS = ["solve", "period", "group", "binding_time"]


def capacity_margin(par, s, v, r, debug):
    """The capacity margin of every solve with investment periods, at each group's binding step: the
    requirement, what each class counts, the shortfall and its penalty (``nodeGroup_capacity_margin_d_g``), and
    each entity's contribution (``nodeGroup_capacity_margin_entity_d_g``, its columns (class, entity) sum to
    ``counted``).  Rows are per solve (an investment solve keeps its own rows, also for a period a dispatch solve
    realizes), with ``binding_time`` the binding step."""
    summary = getattr(v, "capacity_margin_report", None)
    entity = getattr(v, "capacity_margin_entity", None)
    if summary is None or summary.height == 0:
        return []
    table = summary.to_pandas().set_index(_CM_ROWS)
    table = table[[c for c in CAPACITY_MARGIN_COLUMNS if c in table.columns]].astype(float)
    table.columns = pd.Index(table.columns, name="parameter")
    results = [(table, 'nodeGroup_capacity_margin_d_g')]
    if entity is not None and entity.height > 0:
        e = entity.to_pandas()
        wide = e.pivot_table(index=_CM_ROWS, columns=["class", "entity"], values="value", aggfunc="sum",
                             sort=False)
        wide = wide.reindex(table.index.intersection(wide.index, sort=False))
        results.append((wide.astype(float), 'nodeGroup_capacity_margin_entity_d_g'))
    return results


#: The quantities of ``nodeGroup_reserve_dt_eegp``, in column order (engine.output._reserve_report.reserve_requirement_report).
RESERVE_GROUP_QUANTITIES = (
    "requirement", "requirement_timeseries", "requirement_dynamic", "requirement_n_1",
    "provided", "counted", "shortfall",
)
#: The per-method requirements: a column of a group without the method holds no value and is left out.
_RESERVE_METHOD_QUANTITIES = ("requirement_timeseries", "requirement_dynamic", "requirement_n_1")
_RESERVE_GROUP = ["reserve", "updown", "node_group"]


def _reserve_wide(frame, columns: list[str], values: list[str], dt_index) -> pd.DataFrame:
    """The long frame (period, time, *columns, *values) as a (period, time) × (*columns[, quantity]) table on the
    realized steps ``dt_index``: a step no solve reported (one that left reserves out) is an empty row."""
    long = frame.to_pandas().astype({c: str for c in ("period", "time", *columns)})
    wide = long.set_index(["period", "time", *columns])[values]
    # The column entities in first-appearance order.
    groups = long[columns].drop_duplicates()
    if len(values) > 1:
        wide.columns = pd.Index(values, name="quantity")
        wide = wide.unstack(columns)
        wide = wide.reorder_levels([*range(1, len(columns) + 1), 0], axis=1)
        order = groups.loc[groups.index.repeat(len(values))].assign(quantity=values * len(groups))
        wide = wide.reindex(columns=pd.MultiIndex.from_frame(order))
    else:
        wide = wide[values[0]].unstack(columns)
        wide = wide.reindex(columns=pd.MultiIndex.from_frame(groups))
    return wide.reindex(dt_index).astype(float)


def reserve_requirement(par, s, v, r, debug):
    """The reserve requirement of each reserve group (#234), from the requirement rows evaluated at the solution
    (``engine.output._reserve_report.reserve_requirement_report``):

    * ``nodeGroup_reserve_dt_eegp`` (period, time) × (reserve, updown, node_group, quantity): the binding row's
      ``requirement`` and ``counted`` reserve (so ``shortfall = requirement − counted`` when there is one), each
      method's requirement, the reserve ``provided`` (Σ v_reserve · unitsize · reliability) and the ``shortfall``;
    * ``nodeGroup_reserve_d_eegp`` period × (…, quantity): ``requirement_avg``, ``provided_avg``,
      ``counted_avg``, ``shortfall_avg`` (Σ_t w·Δt·X / Σ_t w·Δt over the period's steps that have a value) and the plain step
      maxima ``requirement_max``, ``shortfall_max``;
    * ``nodeGroup_reserve_provider_dt_eegee`` (period, time) × (reserve, updown, node_group, process, node): each
      provider's counted reserve (× reliability), summing to ``provided``.

    Rows are the realized steps; a step whose solve left reserves out (``reduce_system_detail_method``) is empty.
    """
    from flextool.process_outputs._annualize import realized_timestep_weight, weighted_period_average

    summary = getattr(v, "reserve_group", None)
    if summary is None or summary.height == 0:
        return []
    dt_index = s.dt_realize_dispatch
    dt = _reserve_wide(summary, _RESERVE_GROUP, list(RESERVE_GROUP_QUANTITIES), dt_index)
    quantity = dt.columns.get_level_values("quantity")
    unused = quantity.isin(_RESERVE_METHOD_QUANTITIES) & dt.isna().all(axis=0).to_numpy()
    dt = dt.loc[:, ~unused]
    results = [(dt, 'nodeGroup_reserve_dt_eegp')]

    weight = realized_timestep_weight(par, dt.index, what='Reserve group results')
    pick = dt.columns.get_level_values("quantity")
    parts = {}
    for q in ("requirement", "provided", "counted", "shortfall"):
        parts[f"{q}_avg"] = weighted_period_average(dt.loc[:, pick == q], weight, par.step_duration)
    for q in ("requirement", "shortfall"):
        parts[f"{q}_max"] = dt.loc[:, pick == q].groupby(level="period", sort=False).max()
    period = pd.concat([p.droplevel("quantity", axis=1) for p in parts.values()], axis=1, keys=list(parts),
                       names=["quantity"])
    period = period.reorder_levels([1, 2, 3, 0], axis=1)
    groups = list(dict.fromkeys(dt.columns.droplevel("quantity")))
    period = period.reindex(columns=pd.MultiIndex.from_tuples(
        [(*g, q) for g in groups for q in parts], names=[*_RESERVE_GROUP, "quantity"]))
    results.append((period, 'nodeGroup_reserve_d_eegp'))

    provider = getattr(v, "reserve_group_provider", None)
    if provider is not None and provider.height > 0:
        wide = _reserve_wide(provider, [*_RESERVE_GROUP, "process", "node"], ["value"], dt_index)
        results.append((processes_by_storage(wide, s), 'nodeGroup_reserve_provider_dt_eegee'))
    return results


def dc_power_flow(par, s, v, r, debug):
    """DC power flow voltage angles and angle differences per connection"""

    results = []

    # Voltage angles per node (may be empty when no DC PF nodes exist)
    if not r.angle_dt.empty:
        results.append((r.angle_dt, 'dc_angle_dt_e'))

    # Angle difference per connection
    if not r.connection_angle_diff_dt.empty:
        results.append((r.connection_angle_diff_dt, 'dc_angle_diff_dt_e'))

    # DC PF structural sets (Index objects become parquet mapping files)
    if not s.node_dc_power_flow.empty:
        results.append((s.node_dc_power_flow, 'node_dc_power_flow'))
    if not s.connection_dc_power_flow.empty:
        results.append((s.connection_dc_power_flow, 'connection_dc_power_flow'))

    return results if results else None


def input_sets(par, s, v, r, debug):
    """Input sets needed for scenario results"""

    results = []
    results.append((s.group_node, 'group_node'))
    results.append((s.group_process, 'group_process'))
    results.append((s.group_process_node, 'group_process_node'))
    results.append((s.nodeGroupIndicators, 'nodeGroupIndicators'))
    results.append((s.flowGroupIndicators, 'flowGroupIndicators'))
    results.append((s.nodeGroupDispatch, 'nodeGroupDispatch'))
    results.append((s.nodeGroupDispatch__connection_Not_in_aggregate, 'nodeGroupDispatch__connection_Not_in_aggregate'))
    results.append((s.nodeGroupDispatch__process__unit__to_node_Not_in_aggregate, 'nodeGroupDispatch__process__unit__to_node_Not_in_aggregate'))
    results.append((s.nodeGroupDispatch__process__node__to_unit_Not_in_aggregate, 'nodeGroupDispatch__process__node__to_unit_Not_in_aggregate'))
    results.append((s.nodeGroupDispatch__process__connection__to_node_Not_in_aggregate, 'nodeGroupDispatch__process__connection__to_node_Not_in_aggregate'))
    results.append((s.nodeGroupDispatch__process__node__to_connection_Not_in_aggregate, 'nodeGroupDispatch__process__node__to_connection_Not_in_aggregate'))
    results.append((s.nodeGroupDispatch__processGroup_Unit_to_group, 'nodeGroupDispatch__processGroup_Unit_to_group'))
    results.append((s.nodeGroupDispatch__processGroup__process__unit__to_node, 'nodeGroupDispatch__processGroup__process__unit__to_node'))
    results.append((s.nodeGroupDispatch__processGroup_Group_to_unit, 'nodeGroupDispatch__processGroup_Group_to_unit'))
    results.append((s.nodeGroupDispatch__processGroup__process__node__to_unit, 'nodeGroupDispatch__processGroup__process__node__to_unit'))
    results.append((s.nodeGroupDispatch__processGroup_Connection, 'nodeGroupDispatch__processGroup_Connection'))
    results.append((s.nodeGroupDispatch__processGroup__process__connection__to_node, 'nodeGroupDispatch__processGroup__process__connection__to_node'))
    results.append((s.nodeGroupDispatch__processGroup__process__node__to_connection, 'nodeGroupDispatch__processGroup__process__node__to_connection'))
    results.append((s.nodeGroupDispatch__process_fully_inside, 'nodeGroupDispatch__process_fully_inside'))
    results.append((par.node_inflow, 'node_inflow__dt'))

    # Per-period years_represented — used by plot rules 'y' and 'z' to convert
    # annualized outputs to horizon totals or years-weighted averages.
    years_d = par.years_represented_d.rename('years_represented').to_frame()
    years_d.index.name = 'period'
    years_d.columns.name = 'param'
    results.append((years_d, 'years_represented__d'))

    results.append((period_share_of_year_d(par, s), 'period_share_of_year__d'))

    return results


def period_share_of_year_d(par, s) -> pd.DataFrame:
    """Per realised period, the share of a year it covers: the ``complete_period_share_of_year`` the annualised
    (``_d``) tables were divided by — the realising solve's share (``drop_levels._reduce_share_per_period``),
    filtered to ``s.d_realized_period``."""
    share = par.complete_period_share_of_year
    share = share[share.index.isin(s.d_realized_period)]
    share_d = share.rename('period_share_of_year').to_frame()
    share_d.index.name = 'period'
    share_d.columns.name = 'param'
    return share_d
