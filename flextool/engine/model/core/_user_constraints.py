"""User-defined constraints (process_constraint_*)."""

import logging
from typing import NamedTuple

import polars as pl
from polar_high import Sum, Where, Param
from polar_high.engine import Expr
from flextool.engine.model import _coarse_flows
from flextool.engine.model import _priced_limits
from flextool.engine.model import _lead_time
from flextool.engine.model import _online
from flextool.engine.model import _extend
from flextool.engine.model import _retire_built
from flextool.engine.input._axis_enums import align_join_dtypes, join_aligned, rename_to_axis
from flextool.engine.model._common import (
    _entity_rows,
    _has_rows,
    _var_view,
    PATH_D,
    d_period_path,
    on_paths,
    branch_periods_inherit,
    path_rows,
    path_values,
    with_share_reached,
)
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model.core._context import _Build, _check_covers_dt
from flextool.engine.model.core._objective import _sum_terms


def _user_constraint_flow_terms(b: _Build, idx: pl.DataFrame, weight: Param | None = None) -> list:
    """The flow terms of the user constraints on the arcs ``idx`` (p, source, sink, cn), open dims (cn, d, t).

    coef[p,s,k,cn]·unitsize[p]·v_flow[p,s,k,d,t], plus on a one-variable two-way arc (``twoway1var_arcs``:
    ``no_losses_no_variable_cost`` without fork, DC power-flow lines) the same coefficient on its reverse flow
    v_flow_back[p,s,k,d,t]: a two-variable connection carries its reverse flow on its own reverse arc, which takes
    the coefficient of (c, n) too (both arcs touch n), so a connection counts by coef·(forward + reverse) whatever
    its transfer method.  ``weight`` (d, t) multiplies both (the period_total row).
    """
    terms = []
    pairs = [(b.v_flow, idx)]
    if b.v_flow_back is not None and _has_rows(b.twoway1var_arcs):
        back = join_aligned(idx, b.twoway1var_arcs.select("p", "source", "sink"),
                            on=["p", "source", "sink"], how="semi")
        if back.height > 0:
            pairs.append((b.v_flow_back, back))
    for var, rows in pairs:
        term = Where(var * b.d.p_unitsize, rows) * b.d.p_flow_constraint_coef
        terms.append(term if weight is None else term * weight)
    return terms


def _eq_user_constraints(b: _Build) -> None:
    """User-defined constraints."""
    if not b.has_user_cstr:
        return
    d = b.d
    v_invest_p, v_invest_n = b.v_invest_p, b.v_invest_n
    lookback = b.cap.prebuilt

    # ─── EQ. ─── process_constraint_{equal,less_than,greater_than}[_period], process_constraint_less_than[_period]_with_fee_below, process_constraint_greater_than[_period]_with_fee_above ──
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{(p,s,k) ∈ flow_constraint[cn]} v_flow[p,s,k,d,t]·unitsize[p]·flow_coef[p,s,k,cn]
    #   + Σ_{(p,s,k) ∈ flow_constraint[cn] ∩ twoway1var_arcs} v_flow_back[p,s,k,d,t]·unitsize[p]·flow_coef[p,s,k,cn]
    #   + Σ_n v_state[n,d,t]·state_unitsize[n]·node_state_coef[n,cn]
    #   + Σ_e inv[e,d]·invested_coef[e,cn]
    #   + Σ_e con[e,d]·in_construction_coef[e,cn]
    #   + Σ_e (v_divest[e,d] + Σ_c v_divest_built[e,c,d])·us[e]·retired_coef[e,cn]
    #   + Σ_e pre[e,d]·prebuilt_coef[e,cn]
    #   + Σ_e cap[e,d]·capacity_coef[e,cn]
    #   + Σ_{p ∈ process_online} v_online[p,d,t]·online_coef[p,cn]
    #   − Σ_tier vq_constraint_above[_period][cn,tier,d,(t)] + Σ_tier vq_constraint_below[_period][cn,tier,d,(t)]
    #   = / ≤ / ≥  constant[cn] (or constant[cn,d] for a period map)
    #   ∀ (cn,d,t) ∈ cdt_{eq,le,ge} with a flow, state or online coefficient   (process_constraint_*)
    #   ∀ (cn,d) of the other constraints of cdt_{eq,le,ge}             (process_constraint_*_period)
    #   cdt_le / cdt_ge leave out the (cn,d) whose constant is inf (less_than) / −inf (greater_than): no
    #   constraint in that period (_direct.apply_constraint_no_limit)
    #   the vq_constraint_* terms only on the rows with fee_above / fee_below in d (compliance fees, priced
    #   limits): a fee on a side the sense makes hard makes it soft; a fee on the free side (fee_below of a
    #   less_than, fee_above of a greater_than row) prices it, and the row becomes an equality in
    #   process_constraint_less_than[_period]_with_fee_below / process_constraint_greater_than[_period]_with_fee_above
    #   (one sense per row family; _priced_limits.plan_sides)
    # where, for e a process p (us = unitsize, existing = capacity = existing_count·unitsize) or a storage node n
    # (us = state_unitsize, existing = capacity, the storage capacity), MW (MWh):
    #   inv[e,d] = Σ_{(e,o,d) ∈ edd_invest_commission} v_invest[e,o]·us[e] + carried_commission[e,d]
    #   con[e,d] = Σ_{(e,o,d) ∈ edd_invest_in_construction} v_invest[e,o]·us[e] + carried_in_construction[e,d]
    #   pre[e,d] = existing[e,d] − carried_commission[e,d] + prebuilt[e,d]·us[e]
    #                            − Σ_{(e,d′,d) ∈ retired, d′ ≠ d} v_divest[e,d′]·us[e]
    #                            − (v_divested_built[e,d] − Σ_c v_divest_built[e,c,d])·us[e]
    #                            + (v_extended[e,d] − Σ_c v_extend[e,c,d])·us[e]
    #   cap[e,d] = existing[e,d] + invested[e,d]·us[e] − retired[e,d]·us[e]
    #   invested, prebuilt, retired: the capacity in service (_capacity; retired includes v_divested_built, the
    #     model-built capacity retired so far, _retire_built, less v_extended, the capacity extended beyond its
    #     end of life, _extend: capacity, never in inv or con)
    # A linear constraint authored by the user over flows (MW), storage states (MWh) and capacities.  The
    # invested term is the capacity that comes online in d (an investment decided in o with a construction
    # lead time comes online in c(o); without one c(o) = o and inv[e,d] = v_invest[e,d]·us[e]); the
    # in-construction term is the capacity decided but not yet online (zero without a lead time); the retired
    # term counts the retirements of d; pre is the capacity in service at the start of d (existing plus earlier
    # investments still alive, minus earlier retirements, also those of the same solve: a single solve and a
    # chain of solves give the same row); cap is the capacity in service in d, the measure of maxFlow and the
    # cumulative-capacity rows.  cap = pre + inv − retired, with or without a lead time.  carried_* are the
    # investments earlier solves of a chain decided with a lead time (constants; existing holds them from their
    # start of operation, so pre subtracts the part coming online in d).
    # flow_coef[p,s,k,cn] is the sum of the constraint_flow_coeff of (p, s) and (p, k): a connection's coefficient
    # at either end lands on both its arcs, so a two-variable connection counts by coef·(forward + reverse).  A
    # one-variable two-way arc (no_losses_no_variable_cost, DC power flow; signed flow = v_flow − v_flow_back) gives
    # its reverse flow v_flow_back the same coefficient: the same row for every transfer method
    # (_user_constraint_flow_terms).  A built-in storage's connection (connection__coeff_sink) takes only the
    # coefficient of (p, k): its charge (into S|state) and its discharge (into its node) are counted apart.
    # The online term counts the units online (of unitsize) in each step; whole units with startup_method integer,
    # continuous with linear.  v_online is the variable of the process's
    # UC class (v_online_linear / v_online_integer).
    # Terms without data are absent.  The existing-capacity terms are constants and enter as Param terms.
    # A constraint without flow, state and online terms is the same in every step of a period, so it gets one row
    # per period (the _period family) instead of one per step.  The constraint axis is cn (c is the commodity
    # axis).  Dims: flow, state and online terms (cn, d, t); every capacity term (cn, d), broadcast over t on the
    # per-step rows.  A row whose terms all vanish in the solve (its entities have no flow, state, investment
    # or retirement there) is left out: a configuration error when the remaining existing-capacity constant
    # sense constant cannot hold, else a warning naming the constraint.
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    # Row rule (coarse steps): a per-step constraint whose flow and online terms are all on coarse processes and
    # whose state terms are on coarse nodes gets one row per coarse step, process_constraint_*_coarse = the row's Δt-weighted
    # mean over the step (_coarse_flows.add_cstr); its coefficients are constant, so it is the per-step row itself
    # on one flow per step (the units online of a coarse process are one level per coarse step).  A constraint
    # with a fine flow, online or state term keeps its rows per solve step and reads the coarse flows and units
    # online at their constant value.
    flow_terms: list = []
    if _has_rows(d.flow_constraint_idx):
        flow_terms.extend(Sum(term, over=("p", "source", "sink"))
                          for term in _user_constraint_flow_terms(b, d.flow_constraint_idx))
    invest_terms: list = []
    lead_time = _lead_time.active(d)
    for axis, has_invest, var, coef in (
        ("n", b.has_invest_n, v_invest_n, d.p_node_constraint_invested_capacity_coeff),
        ("p", b.has_invest_p, v_invest_p, d.p_process_constraint_invested_capacity_coeff),
    ):
        if not has_invest or coef is None:
            continue
        unitsize = d.p_unitsize if axis == "p" else Param(("n",), d.p_state_unitsize.frame)
        if lead_time:
            # The investments coming online in d: v_invest[e,o] with c(o) = d.
            online = (_lead_time.commission_rows(d, var, axis)
                      .join(coef.frame.select(axis, "cn"), on=axis, how="inner"))
            if online.height > 0:
                invest_terms.append(Sum(
                    Where(_var_view(var, "__at_online_uc", {"d": "d_invest"}, to_axis=True) * unitsize, online)
                    * coef,
                    over=(axis, "d_invest"),
                ))
            continue
        invest_terms.append(Sum(
            Where(var * unitsize, coef.frame.select(axis, "cn")) * coef,
            over=(axis,),
        ))
    # In construction in d: v_invest[e,o] with o ≤ d < c(o).
    for axis, has_invest, var, coef in (
        ("n", b.has_invest_n, v_invest_n, d.p_node_constraint_in_construction_capacity_coeff),
        ("p", b.has_invest_p, v_invest_p, d.p_process_constraint_in_construction_capacity_coeff),
    ):
        if not has_invest or coef is None or not lead_time:
            continue
        rows = _lead_time.in_construction_rows(d, var, axis)
        if rows is None:
            continue
        building = rows.join(coef.frame.select(axis, "cn"), on=axis, how="inner")
        if building.height > 0:
            unitsize = d.p_unitsize if axis == "p" else Param(("n",), d.p_state_unitsize.frame)
            invest_terms.append(Sum(
                Where(_var_view(var, "__at_constr_uc", {"d": "d_invest"}, to_axis=True) * unitsize, building) * coef,
                over=(axis, "d_invest"),
            ))
    state_terms: list = []
    state_cns: list = []
    if b.has_storage and d.p_node_constraint_state_coeff is not None:
        coef = d.p_node_constraint_state_coeff
        state_terms.append(Sum(
            Where(b.v_state * Param(("n",), d.p_state_unitsize.frame), coef.frame.select("n", "cn")) * coef,
            over=("n",),
        ))
        state_cns = coef.frame.get_column("cn").cast(pl.Utf8).unique().to_list()

    online_terms: list = []
    online_cns: list = []
    online_by_class: list = []
    online_coef = d.p_process_constraint_online_coeff
    if b.has_online and online_coef is not None:
        coef_frame = online_coef.frame
        for kind, _p_idx, online_set, v_online, _v_su, _v_sd in _online.uc_classes(b):
            # The coefficient covers both UC classes (Utf8 p); each v_online_* carries its own p vocabulary.
            p_dtype = _online.online_rows(b, kind).schema["p"]
            members = online_set.select(pl.col("p").cast(pl.Utf8)).unique()
            coef_k = (coef_frame.with_columns(pl.col("p").cast(pl.Utf8))
                      .join(members, on="p", how="semi")
                      .with_columns(pl.col("p").cast(p_dtype)))
            if coef_k.height == 0:
                continue
            coef_k_param = Param(("p", "cn"), coef_k)
            online_terms.append(Sum(Where(v_online, coef_k.select("p", "cn")) * coef_k_param, over=("p",)))
            online_cns.extend(coef_k.get_column("cn").cast(pl.Utf8).unique().to_list())
            online_by_class.append((v_online, coef_k))

    const_terms: list = []
    node_pre = d.p_node_constraint_prebuilt_capacity_coeff
    proc_pre = d.p_process_constraint_prebuilt_capacity_coeff
    node_cap = d.p_node_constraint_capacity_coeff
    proc_cap = d.p_process_constraint_capacity_coeff
    for coef in (node_pre, proc_pre, node_cap, proc_cap):
        existing = _user_constraint_existing(b, coef, node=coef is node_pre or coef is node_cap)
        if existing is not None:
            const_terms.append(existing)
    # Capacity earlier solves of a chain decided with a construction lead time: coming online in d it is in the
    # invested term, not in pre-built (existing carries it from d on); in construction in d it is in the
    # in-construction term.
    for coef, kind, node, sign in (
        (d.p_node_constraint_invested_capacity_coeff, "commission", True, 1.0),
        (d.p_process_constraint_invested_capacity_coeff, "commission", False, 1.0),
        (node_pre, "commission", True, -1.0),
        (proc_pre, "commission", False, -1.0),
        (d.p_node_constraint_in_construction_capacity_coeff, "in_construction", True, 1.0),
        (d.p_process_constraint_in_construction_capacity_coeff, "in_construction", False, 1.0),
    ):
        carried = _user_constraint_carried(d, coef, kind, node=node, sign=sign)
        if carried is not None:
            const_terms.append(carried)

    capacity_terms: list = []
    if b.has_invest_p and proc_pre is not None and _has_rows(lookback):
        invested = _var_view(v_invest_p, "__at_back_uc", {"d": "d_invest"}, to_axis=True)
        earlier = (lookback.pipe(rename_to_axis, {"e": "p"})
                   .join(proc_pre.frame.select("p", "cn"), on="p", how="inner"))
        if earlier.height > 0:
            capacity_terms.append(Sum(
                Where(invested * d.p_unitsize, earlier) * proc_pre,
                over=("p", "d_invest"),
            ))
    if b.has_invest_n and node_pre is not None and _has_rows(lookback):
        invested = _var_view(v_invest_n, "__at_back_uc", {"d": "d_invest"}, to_axis=True)
        earlier = (lookback.pipe(rename_to_axis, {"e": "n"})
                   .join(node_pre.frame.select("n", "cn"), on="n", how="inner"))
        if earlier.height > 0:
            capacity_terms.append(Sum(
                Where(invested * Param(("n",), d.p_state_unitsize.frame), earlier) * node_pre,
                over=("n", "d_invest"),
            ))
    netted: set[str] = set()
    for axis in ("p", "n"):
        raw_unitsize = d.p_unitsize if axis == "p" else d.p_state_unitsize
        if raw_unitsize is None:
            continue
        unitsize = raw_unitsize if axis == "p" else Param(("n",), raw_unitsize.frame)
        has_invest, has_divest = ((b.has_invest_p, b.has_divest_p) if axis == "p"
                                  else (b.has_invest_n, b.has_divest_n))
        invest, divest = (v_invest_p, b.v_divest_p) if axis == "p" else (v_invest_n, b.v_divest_n)
        active = b.cap.retired_frame(axis)
        pre, cap = (proc_pre, proc_cap) if axis == "p" else (node_pre, node_cap)
        retired = (d.p_process_constraint_retired_capacity_coeff if axis == "p"
                   else d.p_node_constraint_retired_capacity_coeff)
        # Pre-built: the retirements of the earlier periods.
        if has_divest and pre is not None and _has_rows(active):
            earlier = (active.filter(pl.col("d_divest").cast(pl.Utf8) != pl.col("d").cast(pl.Utf8))
                       .join(pre.frame.select(axis, "cn"), on=axis, how="inner"))
            if earlier.height > 0:
                view = _var_view(divest, "__at_div_pre_uc", {"d": "d_divest"}, to_axis=True)
                capacity_terms.append(-Sum(Where(view * unitsize, earlier) * pre, over=(axis, "d_divest")))
                netted.update(earlier.get_column("cn").cast(pl.Utf8).to_list())
        # Capacity in service: the investments alive in d and every retirement up to d.
        if has_invest and cap is not None and _has_rows(b.cap.alive):
            alive = (_entity_rows(b.cap.alive, "e", cap.frame, axis)
                     .join(cap.frame.select(axis, "cn"), on=axis, how="inner"))
            if alive.height > 0:
                view = _var_view(invest, "__at_inv_cap_uc", {"d": "d_invest"}, to_axis=True)
                capacity_terms.append(Sum(Where(view * unitsize, alive) * cap, over=(axis, "d_invest")))
        if has_divest and cap is not None and _has_rows(active):
            gone = active.join(cap.frame.select(axis, "cn"), on=axis, how="inner")
            if gone.height > 0:
                view = _var_view(divest, "__at_div_cap_uc", {"d": "d_divest"}, to_axis=True)
                capacity_terms.append(-Sum(Where(view * unitsize, gone) * cap, over=(axis, "d_divest")))
        # Retired in d.
        if has_divest and retired is not None:
            capacity_terms.append(Sum(
                Where(divest * unitsize, retired.frame.select(axis, "cn")) * retired,
                over=(axis,),
            ))
        capacity_terms.extend(_user_constraint_built_terms(b, axis, unitsize, pre, cap, retired))
        capacity_terms.extend(_user_constraint_extended_terms(b, axis, unitsize, pre, cap))
    if netted:
        from flextool.engine import _behaviour_changes
        _behaviour_changes.notice("user_constraint_prebuilt_nets_retirements", "user constraints", sorted(netted),
                                  detail="Results change only if the model retires capacity.")

    # Term order of the per-step rows: flow, invested, state, pre-built, the newer capacity terms, then online.
    step_terms = flow_terms + invest_terms + state_terms + capacity_terms + online_terms
    period_terms = invest_terms + capacity_terms
    op_cns = set(state_cns) | set(online_cns)
    if flow_terms:
        op_cns.update(d.flow_constraint_idx.get_column("cn").cast(pl.Utf8).unique().to_list())
    # The (cn, d) that keep a variable in this solve; a row elsewhere would read constant sense constant.
    live_period = _user_constraint_live_keys(period_terms)
    live_step = live_period | _user_constraint_live_keys(flow_terms + state_terms + online_terms)
    empty_rows: list[tuple[pl.DataFrame, str]] = []
    # The constant is moved to the right-hand side as constant − Σ const_terms.  A (cn,) constant summed with a
    # (cn, d) existing-capacity term would keep d empty for every constraint without such a term, and those rows
    # would read 0 instead of their constant: give the constant the (cn, d) of the rows first.
    rhs_constant = d.p_constraint_constant
    row_periods = [o.select("d") for o in (d.cdt_eq, d.cdt_le, d.cdt_ge) if _has_rows(o)]
    if const_terms and row_periods and rhs_constant is not None and "d" not in rhs_constant.dims:
        periods = pl.concat(row_periods).unique(maintain_order=True)
        rhs_constant = Param(("cn", "d"), rhs_constant.frame.join(periods, how="cross")
                             .select("cn", "d", "value"))
    uc_members = None
    if b.has_coarse_proc:
        from flextool.engine.preprocess.flex_data import coarse_row_members

        uc_members = coarse_row_members(d, "user_constraint")
    # constraint_period_method period_total: its constraints get the one annualised row per period below instead;
    # window_total: one row per window (model/_window_rows.py).
    period_total = d.constraint_period_total
    pt_cns = (sorted(period_total.get_column("cn").cast(pl.Utf8).unique().to_list())
              if period_total is not None and period_total.height > 0 else [])
    window_total = d.constraint_window_total
    wt_cns = (sorted(window_total.get_column("cn").cast(pl.Utf8).unique().to_list())
              if window_total is not None and window_total.height > 0 else [])
    own_rows = pt_cns + wt_cns
    pending: list[tuple[str, str, pl.DataFrame, list, str]] = []
    unfixed: list[tuple[str, str, pl.DataFrame, list, str]] = []   # rows of constants only, as pending
    fees = _user_constraint_fees(b)
    for over, sense, name in (
        (d.cdt_eq, "==", "process_constraint_equal"),
        (d.cdt_le, "<=", "process_constraint_less_than"),
        (d.cdt_ge, ">=", "process_constraint_greater_than"),
    ):
        if not _has_rows(over):
            continue
        if own_rows:
            over = over.filter(~pl.col("cn").cast(pl.Utf8).is_in(own_rows))
            if over.height == 0:
                continue
        is_op = pl.col("cn").cast(pl.Utf8).is_in(sorted(op_cns))
        # level: "" for the rows per time step (cn, d, t), "_period" for the rows per period (cn, d)
        for rows, terms, live, family, level in (
                (over.filter(is_op), step_terms, live_step, name, ""),
                (over.filter(~is_op).select("cn", "d").unique(maintain_order=True), period_terms, live_period,
                 name + "_period", "_period")):
            if rows.height == 0:
                continue
            has_var = (pl.repeat(True, rows.height, eager=True) if "*" in live
                       else _cn_d_key(rows).is_in(sorted(live)))
            empty_rows.append((rows.filter(~has_var).select("cn", "d"), sense))
            if (~has_var).any():
                unfixed.append((family, sense, rows.filter(~has_var), terms, level))
            rows = rows.filter(has_var)
            if rows.height > 0:
                pending.append((family, sense, rows, terms, level))
    # The rows of constants only that a fee keeps (_check_user_constraints_without_terms) join the others.
    build = _check_user_constraints_without_terms(b, empty_rows, const_terms, fees)
    pending += [(family, sense, rows.filter(_cn_d_key(rows).is_in(sorted(build))), terms, level)
                for family, sense, rows, terms, level in unfixed if build]
    pending = [(family, sense, rows, terms, level,
                None if uc_members is None or level != "" else _coarse_flows.row_partition(b, uc_members, rows))
               for family, sense, rows, terms, level in pending if rows.height > 0]
    slacks = {}
    if fees:
        step = [(s, r, p) for _f, s, r, _t, lvl, p in pending if lvl == ""]
        period = [(s, r, None) for _f, s, r, _t, lvl, _p in pending if lvl == "_period"]
        slacks = {**_declare_fee_slacks(b, fees, step, ""), **_declare_fee_slacks(b, fees, period, "_period")}
    for family, sense, rows, terms, level, partition in pending:
        contribution = _sum_terms(terms)
        # None: the rows of this solve have only constants and a fee's deviation variable (the rows a fee keeps,
        # _check_user_constraints_without_terms).
        lhs: dict = {} if contribution is None else {"contribution": contribution}
        for i, const in enumerate(const_terms):
            lhs[f"prebuilt_const_{i}"] = const
        lhs.update(_fee_slack_terms(slacks, level))
        for row_family, row_sense, part in _fee_row_split(family, sense, rows, fees):
            _coarse_flows.add_row_rule_cstr(
                b, row_family,
                over      = part,
                sense     = row_sense,
                lhs_terms = lhs,
                rhs_terms = {"constant": rhs_constant},
                partition = partition,
            )
    if pt_cns:
        _eq_user_constraints_period_total(b, pt_cns, invest_terms + capacity_terms, online_by_class, const_terms,
                                          rhs_constant)
    if wt_cns:
        from flextool.engine.model import _window_rows

        _window_rows.add_window_total(b, wt_cns, flow_terms + online_terms, invest_terms + capacity_terms,
                                      const_terms)


def _user_constraint_built_terms(b: _Build, axis: str, unitsize: Param, pre: "Param | None", cap: "Param | None",
                                 retired: "Param | None") -> list:
    """The model-built retirement terms of the user constraints on ``axis`` (_retire_built), dims (cn, d):

        pre:     − (v_divested_built[e,d] − Σ_c v_divest_built[e,c,d])·us[e]·prebuilt_coef[e,cn]
        cap:     − v_divested_built[e,d]·us[e]·capacity_coef[e,cn]
        retired: + Σ_c v_divest_built[e,c,d]·us[e]·retired_coef[e,cn]

    the retirements decided before d that still count there, every retirement counting in d, and those decided
    in d (the model-built part of retired[e,d] and of the retirements of d)."""
    built = _retire_built.retired(b, axis)
    if built is None:
        return []
    decided = _retire_built.decided(b, axis)
    counted, options = _retire_built.retired_frame(b, axis), _retire_built.decided_frame(b, axis)
    terms: list = []
    for coef, sign, with_decided in ((pre, -1.0, True), (cap, -1.0, False)):
        if coef is None:
            continue
        rows = counted.join(coef.frame.select(axis, "cn"), on=axis, how="inner")
        if rows.height == 0:
            continue
        terms.append(Sum(Where(built * unitsize, rows) * coef, over=(axis,)) * sign)
        if with_decided:
            now = options.join(coef.frame.select(axis, "cn"), on=axis, how="inner")
            if now.height > 0:
                terms.append(Sum(Where(decided * unitsize, now) * coef, over=(axis,)))
    if retired is not None:
        now = options.join(retired.frame.select(axis, "cn"), on=axis, how="inner")
        if now.height > 0:
            terms.append(Sum(Where(decided * unitsize, now) * retired, over=(axis,)))
    return terms


def _user_constraint_extended_terms(b: _Build, axis: str, unitsize: Param, pre: "Param | None",
                                    cap: "Param | None") -> list:
    """The life-extension terms of the user constraints on ``axis`` (_extend), dims (cn, d):

        pre: + (v_extended[e,d] − Σ_c v_extend[e,c,d])·us[e]·prebuilt_coef[e,cn]
        cap: + v_extended[e,d]·us[e]·capacity_coef[e,cn]

    the extended capacity in service from the start of d (an extension decided in d starts to operate there) and
    every extension in service in d.  An extension is capacity, never an investment: it has no term with
    invested_coef or in_construction_coef."""
    ext = _extend.extended(b, axis)
    if ext is None:
        return []
    decided = _extend.decided(b, axis)
    counted, options = _extend.extended_frame(b, axis), _extend.decided_frame(b, axis)
    terms: list = []
    for coef, with_decided in ((pre, True), (cap, False)):
        if coef is None:
            continue
        rows = counted.join(coef.frame.select(axis, "cn"), on=axis, how="inner")
        if rows.height == 0:
            continue
        terms.append(Sum(Where(ext * unitsize, rows) * coef, over=(axis,)))
        if with_decided:
            now = options.join(coef.frame.select(axis, "cn"), on=axis, how="inner")
            if now.height > 0:
                terms.append(-Sum(Where(decided * unitsize, now) * coef, over=(axis,)))
    return terms


def _eq_user_constraints_period_total(b: _Build, pt_cns: list[str], capacity_terms: list, online_by_class: list,
                                      const_terms: list, rhs_constant: "Param | None") -> None:
    """The rows of the user constraints with ``constraint_period_method`` ``period_total``: one per (cn, d)."""
    d = b.d

    # ─── EQ. ─── process_constraint_{equal,less_than,greater_than}_period_total, process_constraint_less_than_period_total_with_fee_below, process_constraint_greater_than_period_total_with_fee_above ──
    # ─────────────────────────────────────────────────────────────────────────────
    # Σ_t w[d,t]·( Σ_{(p,s,k) ∈ flow_constraint[cn]} v_flow[p,s,k,d,t]·unitsize[p]·flow_coef[p,s,k,cn]
    #              + Σ_{(p,s,k) ∈ flow_constraint[cn] ∩ twoway1var_arcs} v_flow_back[p,s,k,d,t]·unitsize[p]
    #                                                                   ·flow_coef[p,s,k,cn]
    #              + Σ_{p ∈ process_online} v_online[p,d,t]·online_coef[p,cn] )
    #   + H[d]·( Σ_e inv[e,d]·invested_coef[e,cn] + Σ_e con[e,d]·in_construction_coef[e,cn]   (H as below, + Hr/share)
    #            + Σ_e v_divest[e,d]·us[e]·retired_coef[e,cn] + Σ_e pre[e,d]·prebuilt_coef[e,cn]
    #            + Σ_e cap[e,d]·capacity_coef[e,cn] )
    #   + (H[d] + Hr[cn,α(d)]/period_share[d])·( Σ_e inv[e,d]·invested_coef[e,cn] + … )   (the capacity terms below)
    #   − f[d]·Σ_tier vq_constraint_above_period_total[cn,tier,d] + f[d]·Σ_tier vq_constraint_below_period_total[cn,tier,d]
    #   = / ≤ / ≥  constant[cn]·f[d] − R[cn,α(d)]/period_share[d]   (constant[cn,d] for a period map)
    #   ∀ (cn,d) ∈ cdt_{eq,le,ge}, cn ∈ constraint_period_total
    #   f[d] = f_d_k[α(d)]: the share of the period's hours reached by the end of this solve's horizon (realized hours of
    #     earlier solves + this solve's hours of d, over the period's hours, step durations weighted by unequal timeset_weights;
    #     1 for a solve that holds d whole)
    #   R[cn,d] / Hr[cn,d] = Σ sd·tw·(flow and online terms) / Σ sd·tw over the realized steps of d in earlier rolls and
    #     solves of the run (user_constraint_realized); α(d) = the period label of a forecast branch period d, else d
    #   the vq terms and the _with_fee_<side> families as in process_constraint_* (compliance fees); the
    #   deviation is in the constraint's unit per year
    #   split realization roll (d_period_path): the row on a branch period p_f sums the cells d ∈ {p, p_f} (p its
    #   base period: the jump, then the tail), each at its own weight; no row on p; H[p_f]
    #   and window_fraction[p_f] are the path's (Σ over p, p_f), the capacity terms stay on p_f
    # w[d,t] = step_duration[d,t]·timestep_weight[d,t] / period_share[d];   H[d] = Σ_t w[d,t]
    # inv, con, pre, cap, us, the v_flow_back term and the existing / carried constants as in process_constraint_*
    # (_eq_user_constraints).
    # One row per period over the period's time-integrated, annualised terms (per year: flows in MWh, units online
    # in unit-hours, the constant in the constraint's unit per year), the weighting of co2_max_annual.  H is the
    # number of hours the period's modelled steps stand for in a year (8760 for a full year, also with
    # representative periods, whose weights are normalised); computed, not 8760, so a roll window or a varying step
    # duration gets its own.  Every capacity term, and the existing / carried capacity constants, are multiplied by
    # H: each term is its per-step quantity integrated over the period, so a coefficient keeps its per-step meaning
    # (flow − 0.3·capacity ≤ 0 caps the annual capacity factor at 0.3).  State terms are rejected by the reader
    # (a state summed over steps is not an energy).  A solve that holds a period in part (a roll, its look-ahead part,
    # a solve of a chain that splits the period) writes the row for the part reached by the end of its horizon, less
    # what earlier rolls and solves realized (the co2_max_annual / cumulative-flow carry): the constant pro rata to
    # the hours reached (f), the realized terms R a constant, the capacity terms over the hours of its own steps and of
    # the realized ones; a priced deviation is per year of the part reached (× f, as co2_max_annual).  A whole period
    # without history (f = 1, R = Hr = 0) is the plain row; f, R and Hr enter only where they differ from that, so such
    # a row is unchanged.  Stochastic branch periods are their own d (no
    # probability weight: each forecast meets the limit).  Coarse flows and units online enter through their alias
    # on the fine steps (exact: Σ_t v·Δt).  Dims: flow and online terms (cn, d, t) summed over t; capacity terms
    # and constants (cn, d).
    rows_by_sense = [(rows.filter(pl.col("cn").cast(pl.Utf8).is_in(pt_cns)).select("cn", "d")
                      .unique(maintain_order=True), sense, name)
                     for rows, sense, name in ((d.cdt_eq, "==", "process_constraint_equal_period_total"),
                                               (d.cdt_le, "<=", "process_constraint_less_than_period_total"),
                                               (d.cdt_ge, ">=", "process_constraint_greater_than_period_total"))
                     if _has_rows(rows)]
    rows_by_sense = [(rows, sense, name) for rows, sense, name in rows_by_sense if rows.height > 0]
    if not rows_by_sense:
        return
    feature = "constraint_period_method period_total"
    _check_covers_dt(d, "p_period_share", feature, positive=True)
    _check_covers_dt(d, "p_timestep_weight", feature)
    _check_covers_dt(d, "p_step_duration", feature)
    w = d.p_step_duration * d.p_timestep_weight / d.p_period_share
    w_frame = w.frame.sort("d", "t")
    hours = Param(("d",), w_frame.group_by("d", maintain_order=True).agg(pl.col("value").sum()))
    path = d_period_path(b, *(name for _rows, _sense, name in rows_by_sense),
                         "process_constraint_less_than_period_total_with_fee_below",
                         "process_constraint_greater_than_period_total_with_fee_above")
    if path is not None:
        hours = Param(("d",), path_values(hours.frame, (), path))
    # A roll's window can never exceed the period (the row would be over-annualised).
    if d.p_window_fraction is not None:
        frac = d.p_window_fraction.frame
        if path is not None:
            frac = path_values(frac.select("d", pl.col("value").cast(pl.Float64)), (), path)
        over = frac.filter(pl.col("value").cast(pl.Float64) > 1.0 + 1e-9)
        if over.height > 0:
            raise ValueError(f"{feature}: window_fraction above 1 for period(s) "
                             f"{sorted(over.get_column('d').cast(pl.Utf8).unique().to_list())}: the solve's "
                             "period_share and its step durations disagree (the row would be over-annualised)")
    row_keys = pl.concat([(path_rows(rows, path) if path is not None else rows).select("cn", "d")
                          for rows, _sense, _name in rows_by_sense], how="vertical_relaxed").unique(maintain_order=True)
    carry = _period_total_carry(d, row_keys, rhs_constant)
    if carry is not None:
        hours = Param(("d",), join_aligned(hours.frame, carry.hours, on="d", how="left")
                      .select("d", value=pl.col("value") + pl.col("extra").fill_null(0.0)))
        rhs_constant = carry.rhs

    terms: list = []
    if _has_rows(d.flow_constraint_idx):
        idx = d.flow_constraint_idx.filter(pl.col("cn").cast(pl.Utf8).is_in(pt_cns))
        if idx.height > 0:
            terms.extend(Sum(term, over=("p", "source", "sink", "t"))
                         for term in _user_constraint_flow_terms(b, idx, w))
    capacity_at = len(terms) if capacity_terms else None
    if capacity_terms:
        terms.append(_sum_terms(capacity_terms) * hours)
    for v_online, coef_k in online_by_class:
        coef_pt = coef_k.filter(pl.col("cn").cast(pl.Utf8).is_in(pt_cns))
        if coef_pt.height == 0:
            continue
        terms.append(Sum(Where(v_online, coef_pt.select("p", "cn")) * Param(("p", "cn"), coef_pt) * w,
                         over=("p", "t")))
    consts = [const * hours for const in const_terms]
    live = _user_constraint_live_keys(terms)
    if path is not None:
        # The time sums of each path's cells on its row period (capacity terms are per row period already); a row
        # is live when a cell of its path is.
        terms = [term if i == capacity_at else on_paths(term, path) for i, term in enumerate(terms)]
        rows_of: dict = {}
        for cell, row in path.select(pl.col("d", PATH_D).cast(pl.Utf8)).rows():
            rows_of.setdefault(cell, []).append(row)
        if "*" not in live:
            live = {f"{cn}\x1f{row}" for cn, cell in (k.split("\x1f") for k in live) for row in rows_of.get(cell, ())}
    empty_rows: list[tuple[pl.DataFrame, str]] = []
    pending: list[tuple[str, str, pl.DataFrame]] = []
    unfixed: list[tuple[str, str, pl.DataFrame]] = []
    fees = _user_constraint_fees(b)
    for rows, sense, name in rows_by_sense:
        if path is not None:
            rows = path_rows(rows, path)
        has_var = (pl.repeat(True, rows.height, eager=True) if "*" in live
                   else _cn_d_key(rows).is_in(sorted(live)))
        empty_rows.append((rows.filter(~has_var), sense))
        if (~has_var).any():
            unfixed.append((name, sense, rows.filter(~has_var)))
        rows = rows.filter(has_var)
        if rows.height > 0:
            pending.append((name, sense, rows))
    build = _check_user_constraints_without_terms(b, empty_rows, consts, fees, rhs_constant)
    pending += [(name, sense, kept) for name, sense, rows in unfixed if build
                for kept in (rows.filter(_cn_d_key(rows).is_in(sorted(build))),) if kept.height > 0]
    slacks = (_declare_fee_slacks(b, fees, [(s, r, None) for _n, s, r in pending], "_period_total")
              if fees else {})
    contribution = _sum_terms(terms)
    # None: the rows of this solve have only constants and a fee's deviation variable (the rows a fee keeps,
    # _check_user_constraints_without_terms).
    lhs: dict = {} if contribution is None else {"contribution": contribution}
    for i, const in enumerate(consts):
        lhs[f"prebuilt_const_{i}"] = const
    lhs.update(_fee_slack_terms(slacks, "_period_total", None if carry is None else carry.fdk))
    for name, sense, rows in pending:
        for row_family, row_sense, part in _fee_row_split(name, sense, rows, fees):
            b.m.add_cstr(
                row_family,
                over      = part,
                sense     = row_sense,
                lhs_terms = lhs,
                rhs_terms = {"constant": rhs_constant},
            )


class _PeriodTotalCarry(NamedTuple):
    """The terms of the period_total rows of a solve that holds periods in part (:func:`_period_total_carry`)."""
    hours: pl.DataFrame     # [d, extra]: Hr[α(d)]/period_share[d], the realized hours the capacity terms add
    rhs: Param              # (cn, d): constant·f[d] − R[cn,α(d)]/period_share[d]
    fdk: "Param | None"     # (d,): f[d] where some f differs from 1, else None


def period_total_share(d, periods: pl.DataFrame) -> "Param | None":
    """``(d,)`` f of the periods ``periods`` (``d``): the share of each period's hours reached by the end of the solve's
    horizon (``with_share_reached``); None when it is 1 for every one of them (nothing to scale)."""
    rows = with_share_reached(d, periods.select("d").unique(maintain_order=True))
    if rows.height == 0 or (rows.get_column("fdk") == 1.0).all():
        return None
    return Param(("d",), rows.select("d", value="fdk"))


def _period_total_carry(d, row_keys: pl.DataFrame, constant: "Param | None") -> "_PeriodTotalCarry | None":
    """The carry of the period_total rows ``row_keys`` (cn, d): f, the realized terms R and hours Hr of earlier rolls
    and solves (``user_constraint_realized``, copied to the forecast branch periods of their period) and the
    constraint's ``constant``; None for a solve that holds its row periods whole with no history (f = 1, no R): the
    plain row."""
    keys = with_share_reached(d, row_keys.select("cn", "d"))
    hist = getattr(d, "user_constraint_realized", None)
    has_hist = hist is not None and hist.height > 0
    if not has_hist and (keys.get_column("fdk") == 1.0).all():
        return None
    share = branch_periods_inherit(d, d.p_period_share.frame.select("d", "value"), ())
    keys = join_aligned(keys, share.select("d", share="value"), on="d", how="left")
    if has_hist:
        held = branch_periods_inherit(d, hist.select("cn", "d", R="value", Hr="hours"), ("cn",))
        keys = join_aligned(keys, held, on=["cn", "d"], how="left")
    else:
        keys = keys.with_columns(R=pl.lit(None, dtype=pl.Float64), Hr=pl.lit(None, dtype=pl.Float64))
    keys = keys.with_columns(pl.col("R").fill_null(0.0), pl.col("Hr").fill_null(0.0))
    if constant is None:
        keys = keys.with_columns(C=pl.lit(0.0))
    else:
        frame = constant.frame.select(*constant.dims, C="value")
        if "d" in constant.dims:
            frame = branch_periods_inherit(d, frame, ("cn",))
        keys = join_aligned(keys, frame, on=list(constant.dims), how="left").with_columns(pl.col("C").fill_null(0.0))
    rhs = Param(("cn", "d"), keys.select("cn", "d", value=pl.col("C") * pl.col("fdk")
                                         - pl.col("R") / pl.col("share")))
    hours = (keys.select("d", extra=pl.col("Hr") / pl.col("share"))
             .group_by("d", maintain_order=True).agg(pl.col("extra").max()))
    fdk = (Param(("d",), keys.select("d", value="fdk").unique(subset="d", maintain_order=True))
           if (keys.get_column("fdk") != 1.0).any() else None)
    return _PeriodTotalCarry(hours, rhs, fdk)


# ---------------------------------------------------------------------------
# Compliance fees (priced limits, model/_priced_limits)


def _user_constraint_fees(b: _Build) -> dict:
    """``{side: (fee, quantity, keys)}`` of the sides with a fee (``p_constraint_fee_<side>``): the fee per tier
    (cn, d, [t], tier), the tier caps (cn, d, tier) and the priced (cn, d) (Utf8); empty without a fee."""
    out = {}
    for side in _priced_limits.SIDES:
        fee = getattr(b.d, f"p_constraint_fee_{side}", None)
        quantity = getattr(b.d, f"p_constraint_fee_{side}_quantity", None)
        if fee is not None and quantity is not None:
            out[side] = (fee, quantity, _priced_limits.fee_keys(quantity, ("cn", "d")))
    return out


def _declare_fee_slacks(b: _Build, fees: dict, entries: list, level: str) -> dict:
    """The deviation variables ``vq_constraint_<side><level>`` of the rows of ``entries`` (``(sense, rows,
    partition)``; level ``""`` per step, ``_period``, ``_period_total``) that have a fee on that side; kept on
    ``b.user_cstr_fee_slacks`` under ``(side, level)`` for the objective and the outputs."""

    out = {}
    for side, (_fee, quantity, keys) in fees.items():
        parts = [(rows.filter(_priced_limits.priced(rows, keys)), partition) for _sense, rows, partition in entries]
        parts = [(rows, partition) for rows, partition in parts if rows.height > 0]
        if not parts:
            continue
        rows = pl.concat([r for r, _p in parts], how="vertical_relaxed")
        steps = [p.select("cn", "d", "b_first", "t") for _r, p in parts if p is not None and p.height > 0]
        var = _priced_limits.add_deviation(b, f"vq_constraint_{side}{level}", rows, quantity,
                                           steps=pl.concat(steps, how="vertical_relaxed") if steps else None)
        out[(side, level)] = var
        b.user_cstr_fee_slacks[(side, level)] = var
    return out


def _fee_slack_terms(slacks: dict, level: str, scale: "Param | None" = None) -> dict:
    """The left-side terms of the deviation variables of ``level``: −Σ_tier vq_above, +Σ_tier vq_below (each only on
    the rows that have it), × ``scale`` (d,) when given (a period_total row's share of the period reached)."""
    out = {}
    for side, sign in (("above", -1.0), ("below", 1.0)):
        var = slacks.get((side, level))
        if var is not None:
            term = _priced_limits.deviation(var)
            out[f"fee_{side}"] = (term if scale is None else term * scale) * sign
    return out


def _fee_row_split(family: str, sense: str, rows: pl.DataFrame, fees: dict) -> list:
    """``[(family, sense, rows)]`` of the rows of ``family``: the rows whose free side (``below`` of a less_than,
    ``above`` of a greater_than row) has a fee become equalities in ``<family>_with_fee_<side>``
    (``_priced_limits.plan_sides``); the others stay.  Without such a fee: ``[(family, sense, rows)]``."""
    hard = {"==": ("above", "below"), "<=": ("above",), ">=": ("below",)}[sense]
    free = [s for s in _priced_limits.SIDES if s not in hard]
    if not free or free[0] not in fees:
        return [(family, sense, rows)]
    mask = _priced_limits.priced(rows, fees[free[0]][2])
    plan = _priced_limits.plan_sides(hard, (free[0],))
    out = [(family, sense, rows.filter(~mask)),
           (_priced_limits.family_with_fee(family, plan), plan.sense, rows.filter(mask))]
    return [entry for entry in out if entry[2].height > 0]


def _period_fee(fee: Param, cns: pl.Series) -> Param:
    """``fee`` as (cn, d, tier) for the per-period rows of the constraints ``cns``: a fee given as a time series must
    be the same in every step of the period there (else :class:`FlexToolConfigError`: a row per period has no time
    steps to price).  The fees of the other constraints (rows per time step) are not looked at."""
    if "t" not in fee.dims:
        return fee
    frame = fee.frame.filter(pl.col("cn").cast(pl.Utf8).is_in(cns.cast(pl.Utf8).unique().to_list()))
    per = frame.group_by("cn", "d", "tier").agg(pl.col("value").n_unique().alias("n"), pl.col("value").first())
    varying = per.filter(pl.col("n") > 1)
    if varying.height > 0:
        names = sorted(varying.get_column("cn").cast(pl.Utf8).unique().to_list())
        raise FlexToolConfigError(
            f"User constraints {', '.join(names)}: a compliance fee that varies in time on a constraint whose rows "
            "are per period (constraint_period_method period_total, or only capacity terms). Give a constant, a "
            "period map or a ladder.")
    return Param(("cn", "d", "tier"), per.select("cn", "d", "tier", "value").sort("cn", "d", "tier"))


def _obj_user_constraint_fees(b: _Build) -> "Expr | None":
    """The compliance fees of the user constraints."""
    if not b.user_cstr_fee_slacks:
        return None
    fees = _user_constraint_fees(b)

    # ─── OBJ. ─── user_constraint_fee ────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # + Σ_{(cn,tier,d,t)} vq_constraint_{above,below}[cn,tier,d,t] · fee_{above,below}[cn,d,(t),tier] · w_op[d,t]
    # + Σ_{(cn,tier,d)} vq_constraint_{above,below}_period[_total][cn,tier,d] · fee_{above,below}[cn,d,tier]
    #                                                                      · inflation_op[d] · bw[d] · wf[d]
    #   w_op = b.op_factor;  bw = pd_branch_weight[d], 1 where it has no row
    #   wf = p_window_fraction[d] on the _period rows (the share of the period the solve covers: a row of capacity
    #     terms only is built in every roll, so the rolls of a period share its year's fee), f[d] on the _period_total
    #     rows (the share of the period reached by the end of the solve's horizon, f_d_k: its deviation is per year of
    #     that part, as co2_max_annual's)
    # The compliance fee [CUR per unit of the constraint] of each tier of the deviation: per hour on a row per
    # time step (weighted like an operating cost), per year on a per-period row (an annualised period_total row,
    # or a row of capacity terms only), discounted like operations; a stochastic branch period pays it with its
    # probability.  A coarse row's deviation is a level over its coarse step, priced on every fine step.
    pieces = []
    for (side, level), var in b.user_cstr_fee_slacks.items():
        fee = fees[side][0]
        if level:
            cells = var.frame
            weight = _priced_limits.period_weight(b, cells.select("d"))
            if level == "_period":
                # Built in every roll: each roll pays its window's share of the year (_priced_limits.window_share).
                weight = weight * _priced_limits.window_share(b, cells.select("d"))
            elif (share := period_total_share(b.d, cells.select("d"))) is not None:
                # A period_total row of a part of the period: its deviation is per year of the part reached.
                weight = weight * share
            pieces.append(_priced_limits.fee_cost(var, _period_fee(fee, cells.get_column("cn")), weight))
        else:
            pieces.append(_priced_limits.fee_cost(var, fee, b.op_factor))
    return _sum_terms(pieces)


def _cn_d_key(frame: pl.DataFrame) -> pl.Series:
    """``cn`` and ``d`` of each row joined into one Utf8 key (for membership tests across Enum dtypes)."""
    return frame.select(pl.concat_str([pl.col("cn").cast(pl.Utf8), pl.col("d").cast(pl.Utf8)],
                                      separator="\x1f")).to_series()


def _user_constraint_live_keys(terms: list) -> set[str]:
    """The :func:`_cn_d_key` keys of the (cn, d) where a term of *terms* has a non-zero variable coefficient.

    ``{"*"}`` (every row has a variable) when a term cannot be reduced to (cn, d) here.
    """
    keys: set[str] = set()
    for expr in terms:
        for term in expr.terms:
            if "cn" not in term.dims or "d" not in term.dims or term.where_frames or term.where_map_frames:
                # Not reducible to (cn, d) here: count every row of the family as having a variable.
                return {"*"}
            frame = (term.lazy.filter(pl.col("coef") != 0.0).select("cn", "d").unique().collect())
            keys.update(_cn_d_key(frame).to_list())
    return keys


#: The FlexData coefficients of the user constraints (each has a ``cn`` column).
_COEFFICIENT_FIELDS = (
    "p_flow_constraint_coef", "p_process_constraint_online_coeff", "p_node_constraint_state_coeff",
    *(f"p_{axis}_constraint_{kind}_coeff" for axis in ("node", "process")
      for kind in ("capacity", "prebuilt_capacity", "invested_capacity", "in_construction_capacity",
                   "retired_capacity")),
)


def constraints_with_coefficients(d) -> set[str]:
    """The user constraints that have a coefficient in the data of the solve (*d*, a FlexData): W-0004 names only
    those.  A constraint without any (its coefficients are on entities of other scenarios, or it has none) is left
    out of the solve without a warning: it has nothing to say there."""
    out: set[str] = set()
    for field in _COEFFICIENT_FIELDS:
        param = getattr(d, field, None)
        if param is not None and "cn" in param.dims:
            out.update(param.frame.get_column("cn").cast(pl.Utf8).unique().to_list())
    return out


def warn_constraints_without_variables(b: _Build, holding: dict[str, list[str]]) -> None:
    """W-0004 for the constraints of *holding* (``{constraint: its rows that hold}``) that have a coefficient
    (:func:`constraints_with_coefficients`); the others go to the debug log."""
    with_coefficients = constraints_with_coefficients(b.d)
    named = {cn: cases for cn, cases in holding.items() if cn in with_coefficients}
    silent = sorted(set(holding) - set(named))
    if silent:
        logging.getLogger(__name__).debug("User constraints without a coefficient in solve %r left out: %s",
                                          b.solve_name, ", ".join(silent))
    if named:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0004", sorted(named), solve=b.solve_name or "this solve", per_run=True,
                                  details={cn: "; ".join(cases) for cn, cases in sorted(named.items())})


def _check_user_constraints_without_terms(b: _Build, empty_rows: list[tuple[pl.DataFrame, str]],
                                          const_terms: list, fees: "dict | None" = None,
                                          constant: "Param | None" = None) -> set[str]:
    """User-constraint rows left without a variable in this solve (``constant sense constant``).  Returns the
    :func:`_cn_d_key` keys of the rows that a compliance fee keeps (built with the fee's deviation as their
    variable): a row whose constants break it, with a fee on the side they break (the fee prices the gap), and a
    row that holds, with a fee on either side (a fee on its free side prices the distance to the constant).  The
    other rows are left out: an error where the constants break the row (with no fee on that side), else warning
    W-0004 for a constraint with a coefficient (:func:`warn_constraints_without_variables`; one line per solve, each
    constraint once per run).  ``constant``: the right side when it is not the
    constraint's ``constant`` (a period_total row of a part of a period)."""
    d = b.d
    empty = [(rows, sense) for rows, sense in empty_rows if rows.height > 0]
    if not empty:
        return set()
    fee_sides: dict[str, set[str]] = {}
    for side, (_fee, _quantity, frame) in (fees or {}).items():
        for key in _cn_d_key(frame).to_list():
            fee_sides.setdefault(key, set()).add(side)
    build: set[str] = set()
    keys = ["cn", "d"]

    def by_cn_d(param: "Param | None", alias: str) -> pl.DataFrame | None:
        if param is None:
            return None
        frame = param.frame.with_columns(pl.col(c).cast(pl.Utf8) for c in param.dims)
        return frame.rename({"value": alias}).select(*param.dims, alias)

    rhs = by_cn_d(d.p_constraint_constant if constant is None else constant, "rhs")
    consts = [f for f in (by_cn_d(c, f"lhs_{i}") for i, c in enumerate(const_terms)) if f is not None]
    failing: list[str] = []
    holding: dict[str, list[str]] = {}
    shown = {"==": "=", "<=": "<=", ">=": ">="}
    for rows, sense in empty:
        frame = rows.with_columns(pl.col(c).cast(pl.Utf8) for c in keys).unique(maintain_order=True)
        if rhs is not None:
            frame = frame.join(rhs, on=[c for c in rhs.columns if c in keys], how="left")
        else:
            frame = frame.with_columns(rhs=pl.lit(0.0))
        lhs_cols = []
        for const in consts:
            frame = frame.join(const, on=[c for c in const.columns if c in keys], how="left")
            lhs_cols.append(const.columns[-1])
        frame = frame.with_columns(
            rhs=pl.col("rhs").fill_null(0.0),
            lhs=pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in lhs_cols]) if lhs_cols else pl.lit(0.0))
        for row in frame.select("cn", "d", "lhs", "rhs").iter_rows(named=True):
            lhs, rhs_value = float(row["lhs"]), float(row["rhs"])
            tol = 1e-9 * max(1.0, abs(lhs), abs(rhs_value))
            holds = {"==": abs(lhs - rhs_value) <= tol, "<=": lhs <= rhs_value + tol,
                     ">=": lhs >= rhs_value - tol}[sense]
            text = f"{lhs:g} {shown[sense]} {rhs_value:g}"
            priced = fee_sides.get(f"{row['cn']}\x1f{row['d']}", set())
            broken = None if holds else ("above" if lhs > rhs_value else "below")
            if (holds and priced) or (broken is not None and broken in priced):
                build.add(f"{row['cn']}\x1f{row['d']}")
                continue
            if holds:
                holding.setdefault(row["cn"], []).append(f"period {row['d']}: {text}")
            else:
                failing.append(f"{row['cn']} (period {row['d']}: {text})")
    where = f"solve '{b.solve_name}'" if b.solve_name else "this solve"
    if failing:
        raise FlexToolConfigError(
            f"User constraints without any variable in {where} cannot hold: {', '.join(failing)}. Their "
            "coefficients only refer to flows, storage states, units online, investments or retirements that this "
            "solve does not have. Remove the constraint from the solve, or give it a term that the solve has.")
    if holding:
        warn_constraints_without_variables(b, holding)
    return build


def _user_constraint_carried(d, coef: "Param | None", kind: str, *, node: bool, sign: float) -> "Param | None":
    """``sign · Σ_e carried[e,d]·coef[e,cn]`` as a ``(cn, d)`` Param: the capacity earlier solves of a chain decided
    with a construction lead time that comes online (``kind="commission"``) or is in construction
    (``kind="in_construction"``) in d; None without rows."""
    if coef is None:
        return None
    axis = "n" if node else "p"
    carried = _lead_time.carried(d, kind, axis)
    if carried is None:
        return None
    carried, coef_frame = align_join_dtypes(carried, coef.frame.rename({"value": "coef"}), [axis])
    frame = (carried.join(coef_frame, on=axis, how="inner")
             .with_columns(value=pl.col("value") * pl.col("coef") * sign))
    frame = (frame.sort("cn", "d", axis).group_by(["cn", "d"], maintain_order=True)
             .agg(pl.col("value").sum()).select("cn", "d", "value"))
    return Param(("cn", "d"), frame) if frame.height > 0 else None


def _user_constraint_existing(b: _Build, coef: "Param | None", *, node: bool) -> "Param | None":
    """``Σ_e existing[e,d]·coef[e,cn]`` as a ``(cn, d)`` Param (MW, MWh for nodes); None without rows."""
    if coef is None:
        return None
    d, cap = b.d, b.cap
    if node:
        if cap.existing_state_n is None:
            return None
        frame = (cap.existing_state_n.frame
                 .join(coef.frame.rename({"value": "coef"}), on="n", how="inner")
                 .with_columns(value=pl.col("value") * pl.col("coef")))
    else:
        if cap.existing_count_p is None or d.p_unitsize is None:
            return None
        frame = (cap.existing_count_p.frame.rename({"value": "ec"})
                 .join(d.p_unitsize.frame.rename({"value": "us"}), on="p", how="inner")
                 .with_columns(cap=pl.col("ec") * pl.col("us"))
                 .join(coef.frame.rename({"value": "coef"}), on="p", how="inner")
                 .with_columns(value=pl.col("cap") * pl.col("coef")))
    # Fixed summation order over the members (the joins leave row order unspecified).
    frame = (frame.sort("cn", "d", "n" if node else "p").group_by(["cn", "d"], maintain_order=True)
             .agg(pl.col("value").sum()).select("cn", "d", "value"))
    return Param(("cn", "d"), frame) if frame.height > 0 else None
