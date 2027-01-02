"""Investment floors, cumulative capacity limits, group investment limits and flow-group limits.

Owns the rows that bound investment from below per entity (per period and over the horizon), bound the
cumulative capacity (existing + invested − divested) of an entity, bound what a group of entities invests
or divests (per period, over the horizon, cumulatively), and bound the flow into a flow group (over the
solve, per period, per step; per window through model/_window_rows.py).  The per-entity investment maxima are core rows in model/core/.  The module
reads v_invest_*, v_divest_* and v_flow from the build context, and its rows are emitted only when some of its data
is populated (has_feature).  Its own variables and objective terms are the compliance fees of the flow-group limits
(priced limits, model/_priced_limits): the deviation of a limit row that has a fee, and the fee it costs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where
from polar_high.engine import Expr, Var

from flextool.engine.input._axis_enums import align_join_dtypes, join_aligned, rename_to_axis
from flextool.engine.input._limit_coverage import drop_no_limit_rows, without_no_limit_rows
from flextool.engine.model import (
    _capacity,
    _coarse_flows,
    _extend,
    _lead_time,
    _priced_limits,
    _retire_built,
    _window_rows,
)
from flextool.engine.model._common import (
    _entities_of_kind,
    _entity_rows,
    _has_rows,
    _period_branch_pairs,
    _var_view,
    branch_periods_inherit,
    chain_prior,
    check_max_cap,
    d_period_path,
    group_prior,
    group_scale,
    group_scaled,
    leaf_rows,
    minus_prior,
    net_flow,
    on_paths,
    path_rows,
    path_values,
)

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build


# ---------------------------------------------------------------------------
# Feature flag (set on the build context by model._prepare)

# Any of these fields populated and non-empty turns the module on; each family is further gated on its
# own data.
_GATE_FIELDS: tuple[str, ...] = (
    "e_invest_min_total", "e_divest_min_total",
    "ed_invest_min_period", "ed_divest_min_period",
    "ed_invest_cumulative", "ed_cumulative_max_capacity", "ed_cumulative_min_capacity",
    "g_invest_period", "g_divest_period",
    "g_invest_total", "g_divest_total", "g_invest_cumulative",
    "group_entity",
    "p_group_max_cumulative_flow", "p_group_min_cumulative_flow",
    "pd_max_cumulative_flow", "pd_min_cumulative_flow",
    "pdt_max_instant_flow", "pdt_min_instant_flow",
    "pdt_max_window_flow", "pdt_min_window_flow",
    "group_process_node",
)


def has_feature(d) -> bool:
    """True when any of the module's data fields (sets or Params) is populated and non-empty."""
    for f in _GATE_FIELDS:
        v = getattr(d, f, None)
        if v is None:
            continue
        frame = getattr(v, "frame", v)           # a Param carries its rows in .frame
        if getattr(frame, "height", 0) > 0:
            return True
    return False


# ---------------------------------------------------------------------------
# Helpers


def _unitsize(d, axis: str) -> Param | None:
    """unitsize[p] for the process axis ``p``, state_unitsize[n] for the node axis ``n``; None when missing."""
    if axis == "p":
        return d.p_unitsize
    return None if d.p_state_unitsize is None else Param(("n",), d.p_state_unitsize.frame)


def _group_unitsize(d, axis: str) -> Param | None:
    """:func:`_unitsize` as a group's investment, retirement and cumulative limits count it: a built-in
    storage's state node in the storage's own unit (``group_scaled``)."""
    unitsize = _unitsize(d, axis)
    if unitsize is None or axis == "p" or not group_scale(d):
        return unitsize
    return Param(("n",), group_scaled(unitsize.frame, d, "n"))


def _on_var_axis(frame: pl.DataFrame, axis: str, var: "Var | pl.DataFrame") -> pl.DataFrame:
    """``frame`` (keyed on the entity-union axis e) renamed to ``axis`` and restricted to the entities of ``var``
    (a variable, or the ``[axis, d]`` cells of the retirement columns, _retire_built.retirement_cells).

    The entity-union Enum is cast to the narrower process / node Enum of ``var`` first, so that the
    membership test compares matching dtypes.
    """
    cells = var if isinstance(var, pl.DataFrame) else var.frame
    out = frame.rename({"e": axis})
    dtype = cells.schema[axis]
    if out.schema[axis] != dtype:
        out = out.with_columns(pl.col(axis).cast(dtype, strict=False))
    return out.filter(pl.col(axis).is_in(cells[axis].unique()))


def _group_member_cells(group_entity: pl.DataFrame, groups: pl.DataFrame, axis: str,
                        cells: "Var | pl.DataFrame") -> pl.DataFrame:
    """``[g, axis, d]``: the members (processes ``axis="p"`` or storage nodes ``"n"``) of the groups ``groups``
    (``[g]``) with a cell of ``cells`` (a variable, or ``[axis, d]`` cells) in d.  The domain of the group capacity
    rows: a (group, period) gets a row where some member has a term — the variable's own cells for the per-period
    limits, the cells whose capacity carries a decision (``_capacity.decision_cells``) for the cumulative limits —
    whatever the members' own methods (an investment variable is not needed)."""
    frame = cells if isinstance(cells, pl.DataFrame) else cells.frame.select(axis, "d")
    members = _on_var_axis(group_entity, axis, frame)
    members, grp = align_join_dtypes(members, groups.select("g").unique(), ["g"])
    return members.join(grp, on="g", how="semi").join(frame.select(axis, "d").unique(maintain_order=True), on=axis,
                                                          how="inner")


def _group_flow(b: _Build) -> Expr | None:
    """Net flow into each flow group, MW, indexed (g, d, t); None when no group sees a flow.

    F[g,d,t] = Σ_{(p,s,k,n) ∈ flow_to_n, (g,p,n) ∈ gpn} net[p,s,k,d,t] · unitsize[p]
             − Σ_{(p,s,k,n) ∈ flow_from_n ∩ pss_eff, (g,p,n) ∈ gpn}
                 (net[p,s,k,d,t]·unitsize[p]·slope[p,d,t]
                  + v_online[p,d,t]·section[p,d,t]·unitsize[p])   [min_load_efficiency units only]
             − Σ_{(p,s,k,n) ∈ flow_from_n ∩ pss_noEff, (g,p,n) ∈ gpn} v_flow[p,s,k,d,t] · unitsize[p]
      net = v_flow − v_flow_back on the arc of a one-variable connection, v_flow on any other arc (_common.net_flow)
      gpn = group_process_node;  flow_to_n / flow_from_n carry the sink / source node as n
    The eff-source term is the same fuel measure as ``nodeBalance_eq`` and the CO2/commodity cost
    terms (``_eff_fuel_input``): eff sources carry no ``conversion_flow_coeff``, and a
    min_load_efficiency unit's section fuel (the units online, linear or integer) is drawn too.
    A one-variable connection (``no_losses_no_variable_cost`` and DC power flow) counts by its net flow at the
    member node, as a two-variable connection does through its reverse arc: f at the sink and
    f · slope at the source in both directions, as in nodeBalance_eq.  It cannot model
    losses: its ``efficiency`` ≠ 1 is a unit conversion between nodes in different units, else not used, and its
    ``other_operational_cost`` is not used.  With both ends of the arc in g and slope 1
    the terms cancel.
    """
    d, v_flow = b.d, b.v_flow
    gpn = d.group_process_node
    if v_flow is None or not _has_rows(gpn):
        return None
    parts: list[Expr] = []
    if d.process_source_sink is not None and _has_rows(d.flow_to_n):
        arcs = d.flow_to_n.join(gpn, on=["p", "n"], how="inner")
        if arcs.height > 0:
            parts.append(Sum(Where(net_flow(b, arcs) * d.p_unitsize, arcs), over=("p", "source", "sink", "n")))
    if d.process_source_sink_eff is not None and _has_rows(d.flow_from_n):
        arcs = (d.flow_from_n.join(d.process_source_sink_eff, on=["p", "source", "sink"], how="inner")
                .join(gpn, on=["p", "n"], how="inner"))
        if arcs.height > 0:
            from flextool.engine.model.core._conversion import _eff_fuel_input

            for _key, term in _eff_fuel_input(b, arcs):
                parts.append(-Sum(term, over=("p", "source", "sink", "n")))
    if d.process_source_sink_noEff is not None and _has_rows(d.flow_from_n):
        arcs = (d.flow_from_n.join(d.process_source_sink_noEff, on=["p", "source", "sink"], how="inner")
                .join(gpn, on=["p", "n"], how="inner"))
        if arcs.height > 0:
            parts.append(-Sum(Where(v_flow * d.p_unitsize, arcs), over=("p", "source", "sink", "n")))
    if not parts:
        return None
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def _instant_flow_support(cap_frame: pl.DataFrame, dt: pl.DataFrame) -> pl.DataFrame:
    """The (g, d, t) rows of an instant-flow limit: the cap's own axes, the missing ones filled from ``dt``.

    The cap comes from ``resolve_param_shape`` / ``broadcast_to_period_time`` keyed by the authored axes:
    a scalar gives (g,), a period map (g, d), a time map (g, t), a period-time map (g, d, t).  Deriving
    the rows from the resolved cap keeps them in step with the RHS, so the limit binds at every active
    step of every authored shape (including Spine's default ``"x"`` index name and constant maps).
    """
    has_d = "d" in cap_frame.columns
    has_t = "t" in cap_frame.columns
    if has_d and has_t:
        over = cap_frame.select("g", "d", "t")
    elif has_d:
        over = cap_frame.select("g", "d").unique().join(dt, on="d", how="inner")
    elif has_t:
        over = cap_frame.select("g", "t").unique().join(dt, on="t", how="inner")
    else:
        over = cap_frame.select("g").unique().join(dt, how="cross")
    return over.select("g", "d", "t").unique()


# ---------------------------------------------------------------------------
# Constraints


def add_constraints(b: _Build) -> None:
    """Every family of the module, in emit order, when some of its data is populated."""
    if not b.has_cumulative_invest:
        return
    _eq_min_entity_period(b)
    _eq_min_invest_total(b)
    _eq_min_divest_total(b)
    _eq_cumulative_capacity(b)
    _check_group_retire_minimums(b)
    _eq_group_entity_period(b)
    _eq_group_invest_total(b)
    _eq_group_divest_total(b)
    _eq_group_invest_cumulative(b)
    _eq_cumulative_flow_solve(b)
    _eq_cumulative_flow_period(b)
    if b.d.pdt_max_window_flow is not None or b.d.pdt_min_window_flow is not None:
        _window_rows.add_window_flow(b, _group_flow(b))
    _eq_instant_flow(b)


def _check_group_retire_minimums(b: _Build) -> None:
    """A group's minimum retirement (``retire_min_total`` / ``retire_min_period``) must fit in what its members can
    retire: their pre-existing capacity (``maxRetired_existing_{p,n}``) and their retirable model-built capacity
    (``maxDivest_cohort_{p,n}``, up to its cohorts' bounds), so a larger minimum is a configuration error, not an
    infeasible LP."""
    d = b.d
    if (getattr(d, "p_group_retire_min_total", None) is None
            and getattr(d, "p_group_retire_min_period", None) is None):
        return
    from flextool.engine.preprocess.params._retire_built import check_minimums_inputs
    from flextool.engine.preprocess.params._retire_existing import (
        active_windows,
        check_group_retirement_minimums,
        ed_values,
    )
    _, built_total, built_alive = check_minimums_inputs(getattr(d, "cohort_divest_built", None),
                                                        getattr(d, "cd_divest_built", None))
    check_group_retirement_minimums(
        group_entity=d.group_entity,
        min_total=d.p_group_retire_min_total,
        min_period=d.p_group_retire_min_period,
        windows=active_windows([b.cap.retired_frame("p"), b.cap.retired_frame("n")]),
        pre=ed_values(b.cap.existing_cohort_size_e),
        prior=chain_prior(d, "divest"),
        carried=ed_values(getattr(d, "p_entity_retired_carried", None)),
        built_total=built_total, built_alive=built_alive, scale=group_scale(d))


def _eq_min_entity_period(b: _Build) -> None:
    """min{Invest,Divest}_entity_period_{p,n}: capacity built or retired per period, from below."""
    d = b.d
    if d.ed_invest_min_period is None and d.ed_divest_min_period is None:
        return

    # ─── EQ. ─── min{Invest,Divest}_entity_period_{p,n} ──────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{(p,o,d) ∈ edd_invest_commission} v_invest_p[p,o] · unitsize[p] + carried_commission[p,d]
    #                                      ≥ invest_min_period[p,d]   ∀ (p,d) with a decision coming online in d,
    #                                                                   p ∈ ed_invest_period_set
    # (n: v_invest_n with state_unitsize[n], n ∈ ed_invest_period_set ∩ nd_invest_set)
    # R_p[p,d] · unitsize[p]        ≥ divest_min_period[p,d]   ∀ (p,d) ∈ ed_divest_period_set ∩ (pd_divest_set ∪ B_p)
    # R_n[n,d] · state_unitsize[n]  ≥ divest_min_period[n,d]   ∀ (n,d) ∈ ed_divest_period_set ∩ (nd_divest_set ∪ B_n)
    #   R[e,d] = v_divest[e,d] + Σ_c v_divest_built[e,c,d] (existing and model-built capacity retired in d);
    #   B = the (e,d) of cd_divest_built (_retire_built)
    # Forces a minimum capacity to come online or be retired in a period; the floor twin of
    # max{Invest,Divest}_entity_period in model/core/_invest.py.  Capacity in MW (MWh for storage nodes).  Without a
    # construction lead time c(o) = o: v_invest_p[p,d] · unitsize[p] ≥ invest_min_period[p,d] over
    # ed_invest_period_set ∩ pd_invest_set.  With one, a period of an entity with a lead time where nothing can
    # come online (no decision early enough in the solve) and the carried capacity is below the floor is a
    # configuration error.
    for name, period_set, cap, var, axis, kind in (
        ("minInvest_entity_period_p", d.ed_invest_period_set, d.ed_invest_min_period, b.v_invest_p, "p", "invest"),
        ("minInvest_entity_period_n", d.ed_invest_period_set, d.ed_invest_min_period, b.v_invest_n, "n", "invest"),
        ("minDivest_entity_period_p", d.ed_divest_period_set, d.ed_divest_min_period, b.v_divest_p, "p", "divest"),
        ("minDivest_entity_period_n", d.ed_divest_period_set, d.ed_divest_min_period, b.v_divest_n, "n", "divest"),
    ):
        unitsize = _unitsize(d, axis)
        # A retirement floor also counts the retirements of model-built capacity (_retire_built).
        built = _retire_built.decided(b, axis) if kind == "divest" else None
        if not _has_rows(period_set) or cap is None or (var is None and built is None) or unitsize is None:
            continue
        if kind == "invest" and _lead_time.active(d):
            entities = _on_var_axis(period_set, axis, var).join(var.frame.select(axis, "d"), on=[axis, "d"], how="semi")
            _lead_time.period_limit(b, name, axis, var, unitsize, entities, cap, ">=", "invest_min_period")
            continue
        if built is None:
            over = _on_var_axis(period_set, axis, var).join(var.frame.select(axis, "d"), on=[axis, "d"], how="inner")
            lhs: dict = {kind: var * unitsize}
        else:
            cells = _retire_built.retirement_cells(b, axis, var)
            over = _on_var_axis(period_set, axis, cells).join(cells, on=[axis, "d"], how="inner")
            lhs = {kind: var * unitsize} if var is not None else {}
            lhs["divest_built"] = built * unitsize
        if over.height == 0:
            continue
        b.m.add_cstr(
            name,
            over      = over,
            sense     = ">=",
            lhs_terms = lhs,
            rhs_terms = {"cap": Param((axis, "d"), cap.frame.rename({"e": axis}))},
        )


def _eq_min_invest_total(b: _Build) -> None:
    """minInvest_entity_total_path_{p,n}: capacity invested over the chain, from below."""
    d = b.d
    e_set, cap = d.e_invest_total, d.e_invest_min_total
    if not _has_rows(e_set) or cap is None:
        return
    d_leaf = getattr(d, "d_leaf", None)
    prior = chain_prior(d, "invest")

    # ─── EQ. ─── minInvest_entity_total_path_{p,n} ───────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{d ∈ D(leaf)} v_invest_p[p,d] · unitsize[p]  ≥  max(0, invest_min_total[p] − prior_inv[p])
    #   ∀ p ∈ e_invest_total ∩ P(v_invest_p) with invest_min_total (, leaf)
    #   prior_inv[p] = p_entity_invested[p]  (capacity realized by all earlier solves of the chain)
    #   _n: the node analogue with v_invest_n and state_unitsize[n]
    # The part of the minimum not met by earlier solves of the chain must be met in this solve.
    # One row per entity over the chain horizon, replacing the old per-period "invested and
    # still alive" row; the capacity in service is not read.  Always named _path, even with one
    # scenario leaf: a single row summed over alternative branches would let one branch meet the
    # minimum for all, so the per-leaf row shape is load-bearing, not cosmetic.
    for name, var, axis in (("minInvest_entity_total_path_p", b.v_invest_p, "p"),
                            ("minInvest_entity_total_path_n", b.v_invest_n, "n")):
        unitsize = _unitsize(d, axis)
        if var is None or unitsize is None:
            continue
        members = _entities_of_kind(d, e_set, axis).pipe(rename_to_axis, {"e": axis})
        if members.height == 0:
            continue
        over_e = members.join(var.frame.select(axis).unique(), on=axis, how="semi")
        if over_e.height == 0:
            continue
        cap_param = Param((axis,), minus_prior(cap.frame.pipe(rename_to_axis, {"e": axis}), axis, prior))
        terms = over_e.join(var.frame.select(axis, "d").unique(), on=axis, how="inner")
        _, over, mask = leaf_rows(terms, axis, var, d_leaf)
        b.m.add_cstr(
            name,
            over      = over,
            sense     = ">=",
            lhs_terms = {"invest_total": Sum(Where(var * unitsize, mask), over=("d",))},
            rhs_terms = {"cap":          cap_param},
        )


def _eq_min_divest_total(b: _Build) -> None:
    """minDivest_entity_total_path_{p,n}: capacity retired over the chain, from below."""
    d = b.d
    e_set, cap = d.e_divest_total, d.e_divest_min_total
    if not _has_rows(e_set) or cap is None:
        return
    d_leaf = getattr(d, "d_leaf", None)
    prior = chain_prior(d, "divest")

    # ─── EQ. ─── minDivest_entity_total_path_{p,n} ───────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{d ∈ D(leaf)} R_p[p,d] · unitsize[p]  ≥  max(0, divest_min_total[p] − prior_div[p])
    #   ∀ p ∈ e_divest_total ∩ P(v_divest_p ∪ v_divest_built_p) with divest_min_total (, leaf)
    #   R[e,d] = v_divest[e,d] + Σ_c v_divest_built[e,c,d] (existing and model-built capacity retired in d)
    #   prior_div[p] = p_entity_divested[p]  (capacity retired by earlier solves of the chain, at
    #     realized non-branch periods only)
    #   _n: the node analogue with v_divest_n and state_unitsize[n]
    # Forces the part of the minimum not retired by earlier solves of the chain to be retired in
    # this solve.  Always named _path, for the same reason as minInvest.
    for name, var, axis in (("minDivest_entity_total_path_p", b.v_divest_p, "p"),
                            ("minDivest_entity_total_path_n", b.v_divest_n, "n")):
        unitsize = _unitsize(d, axis)
        built = _retire_built.decided(b, axis)
        if (var is None and built is None) or unitsize is None:
            continue
        members = _entities_of_kind(d, e_set, axis).pipe(rename_to_axis, {"e": axis})
        if members.height == 0:
            continue
        cells = var.frame if built is None else _retire_built.retirement_cells(b, axis, var)
        over_e = members.join(cells.select(axis).unique(), on=axis, how="semi")
        if over_e.height == 0:
            continue
        cap_param = Param((axis,), minus_prior(cap.frame.pipe(rename_to_axis, {"e": axis}), axis, prior))
        terms = over_e.join(cells.select(axis, "d").unique(), on=axis, how="inner")
        _, over, mask = leaf_rows(terms, axis, var if built is None else cells, d_leaf)
        lhs: dict = {"divest_total": Sum(Where(var * unitsize, mask), over=("d",))} if var is not None else {}
        if built is not None:
            lhs["divest_total_built"] = Sum(Where(built * unitsize, mask), over=("d",))
        b.m.add_cstr(
            name,
            over      = over,
            sense     = ">=",
            lhs_terms = lhs,
            rhs_terms = {"cap":          cap_param},
        )


def _online_only(d, decided: pl.DataFrame) -> pl.DataFrame:
    """``[e, d]``: the periods in which investments of the solve come online and in which it cannot invest (none without a construction lead
    time).

        { (e,d) ∈ edd_invest_commission : e ∈ decided, no (e,δ) ∈ decided with label(δ) = label(d) }

    ``decided`` is ``ed_invest_cumulative``.  A period label whose forecasts are in the set is left out: the decisions, the retirements and the
    capacity are those of the forecasts."""
    online = d.edd_invest_commission
    if not _has_rows(online):
        return decided.clear()
    labels = dict(pairs.select("br", "anchor").iter_rows()) if (pairs := _period_branch_pairs(d)) is not None else {}
    label = pl.col("d").cast(pl.Utf8).replace(labels).alias("label")
    decided, online = align_join_dtypes(decided, online.select("e", "d").unique(maintain_order=True), ["e", "d"])
    online = (online.join(decided, on="e", how="semi").with_columns(label)
              .join(decided.with_columns(label), on=["e", "label"], how="anti"))
    forecasts = online.filter(pl.col("d").cast(pl.Utf8) != pl.col("label")).select("e", "label").unique()
    return (online.join(forecasts.rename({"label": "of"}), left_on=["e", pl.col("d").cast(pl.Utf8)], right_on=["e", "of"], how="anti")
            .select("e", "d").sort("e", "d"))


def _eq_cumulative_capacity(b: _Build) -> None:
    """{max,min}Cumulative_capacity_{p,n}: total capacity of an entity per period, from above and below."""
    d = b.d
    idx, edd = d.ed_invest_cumulative, b.cap.alive
    if not _has_rows(idx) or not _has_rows(edd):
        return
    existing = b.cap.existing_mw_e
    online = _online_only(d, idx)

    # ─── EQ. ─── {max,min}Cumulative_capacity_{p,n} ──────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # invested[p,d] · unitsize[p]
    #   − retired[p,d] · unitsize[p]
    #   ≤ cumulative_max_capacity[p,d] − existing[p,d]                   (maxCumulative_capacity_p, (p,d) ∈ ed_invest_cumulative)
    #   ≤ max(cumulative_max_capacity[p,d] − existing[p,d], 0)           (maxCumulative_capacity_p, (p,d) ∈ online)
    #   ≥ cumulative_min_capacity[p,d] − existing[p,d]                   (minCumulative_capacity_p)
    #   max: ∀ (p,d) ∈ (ed_invest_cumulative ∪ online) ∩ v_invest_p entities, p ∈ authors(cumulative_max_capacity) —
    #        a period the author's own map leaves out is a configuration error (FA-12), not "no limit";
    #        a period whose cumulative_max_capacity is inf has no row (no limit there)
    #   ed_invest_cumulative: the investment periods of the solve
    #   online: the other periods in which its investments with a construction lead time come online (_online_only)
    #   min: ∀ (p,d) ∈ ed_invest_cumulative ∩ v_invest_p entities ∩ cumulative_min_capacity.frame
    #   _n: the node analogue with v_invest_n / v_divest_n and state_unitsize[n].
    # Keeps the capacity of an entity in a period (existing + invested and still alive − every
    # retirement up to and including d, #29, processes and storage nodes) within its cumulative
    # limits, MW (MWh for storage nodes).  Existing capacity is a constant on the right-hand side.
    # In the online periods the solve cannot invest, and what stands there already may be out of its reach (still in construction, or to
    # be retired periods too early): the row holds the new capacity only and is met when nothing is built, and there is no minimum.
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    for name, sense, cap, var, divest, axis, param_name in (
        ("maxCumulative_capacity_p", "<=", d.ed_cumulative_max_capacity, b.v_invest_p, b.v_divest_p, "p",
         "cumulative_max_capacity"),
        ("maxCumulative_capacity_n", "<=", d.ed_cumulative_max_capacity, b.v_invest_n, b.v_divest_n, "n",
         "cumulative_max_capacity"),
        ("minCumulative_capacity_p", ">=", d.ed_cumulative_min_capacity, b.v_invest_p, b.v_divest_p, "p", None),
        ("minCumulative_capacity_n", ">=", d.ed_cumulative_min_capacity, b.v_invest_n, b.v_divest_n, "n", None),
    ):
        unitsize = _unitsize(d, axis)
        if cap is None or var is None or unitsize is None:
            continue
        new_only = _on_var_axis(online, axis, var) if sense == "<=" else online.clear()
        all_rows = _on_var_axis(idx, axis, var)
        if new_only.height > 0:
            new_only = new_only.select(pl.col(c).cast(dtype) for c, dtype in all_rows.schema.items())
            all_rows = pl.concat([all_rows, new_only])
        if all_rows.height == 0:
            continue
        cap_frame = cap.frame.rename({"e": axis})
        rows_src, cap_dt = align_join_dtypes(all_rows, cap_frame, (axis,))
        if sense == "<=":
            # Max rows: entities that author the cap at all (any period), restricted to periods the
            # entity actually has the variable for; FA-12 then catches a period that same entity's
            # own map leaves out.
            rows = rows_src.join(cap_dt.select(axis).unique(), on=axis, how="semi")
            if rows.height == 0:
                continue
            check_max_cap(rows, cap_dt, axis, param_name=param_name)
            # A period with cumulative_max_capacity = inf has no row (no limit there).
            rows = without_no_limit_rows(rows, Param((axis, "d"), cap_frame), "upper")
            if rows.height == 0:
                continue
        else:
            # Min rows: the periods with a value other than 0 (a min of 0 is no floor).  A period
            # map that leaves out an investment period never gets here: pass 1b refuses it
            # (``require_period_coverage``).
            rows = rows_src.join(cap_dt.select(axis, "d").unique(), on=[axis, "d"], how="semi")
            if rows.height == 0:
                continue
        lifetime, rows_aligned = align_join_dtypes(edd.rename({"e": axis}), rows, (axis,))
        lifetime = lifetime.join(rows_aligned, on=[axis, "d"], how="inner")
        invest = _var_view(var, "__cumcap_at", {"d": "d_invest"})
        lhs: dict = {"invest_cum": Sum(Where(invest * unitsize, lifetime), over=("d_invest",))}
        if divest is not None:
            # #29: every earlier divestment still active at d, not just d's own — the maxFlow measure
            # (retired[e,d], _capacity).
            view = _var_view(divest, "__cumcap_div", {"d": "d_divest"}, to_axis=True)
            active = _entity_rows(b.cap.retired_frame(axis), axis, rows, axis)
            active, rows_div = align_join_dtypes(active, rows.select(axis, "d"), (axis, "d"))
            active = active.join(rows_div, on=[axis, "d"], how="semi")
            lhs["divest"] = -Sum(Where(view * unitsize, active), over=("d_divest",))
        built = _retire_built.retired(b, axis)
        if built is not None:
            # The model-built capacity retired so far (_retire_built).
            built_rows, rows_b = align_join_dtypes(_retire_built.retired_frame(b, axis), rows.select(axis, "d"),
                                                   (axis, "d"))
            built_rows = built_rows.join(rows_b, on=[axis, "d"], how="semi")
            if built_rows.height > 0:
                lhs["divest_built"] = -Where(built * unitsize, built_rows)
        ext = _extend.extended(b, axis)
        if ext is not None:
            # The extended capacity in service (_extend) is capacity, not investment.
            ext_rows, rows_e = align_join_dtypes(_extend.extended_frame(b, axis), rows.select(axis, "d"), (axis, "d"))
            ext_rows = ext_rows.join(rows_e, on=[axis, "d"], how="semi")
            if ext_rows.height > 0:
                lhs["extended"] = Where(ext * unitsize, ext_rows)
        rhs: dict = {"cap": drop_no_limit_rows(Param((axis, "d"), cap_frame), "upper")}
        if existing is not None:
            counted = existing.frame.rename({"e": axis})
            if new_only.height > 0:
                counted = _at_most_the_maximum(counted, new_only, cap_frame, axis)
            rhs["minus_existing"] = -Param((axis, "d"), counted)
        b.m.add_cstr(
            name,
            over      = rows,
            sense     = sense,
            lhs_terms = lhs,
            rhs_terms = rhs,
        )


def _at_most_the_maximum(existing: pl.DataFrame, rows: pl.DataFrame, cap: pl.DataFrame, axis: str) -> pl.DataFrame:
    """``existing`` (``[axis, d, value]``) with min(existing, cap) in the ``rows`` (``[axis, d]``), so that cap − existing is not below 0 there."""
    keys = [axis, "d"]
    rows, most = align_join_dtypes(rows.select(keys), cap.select(*keys, most="value"), keys)
    existing, most = align_join_dtypes(existing, rows.join(most, on=keys, how="inner"), keys)
    return (existing.join(most, on=keys, how="left", maintain_order="left")
            .with_columns(value=pl.min_horizontal("value", "most")).drop("most"))


def _eq_group_entity_period(b: _Build) -> None:
    """{max,min}{Invest,Divest}Group_entity_period_{p,n}: what a group builds or retires per period."""
    d = b.d
    group_entity = d.group_entity
    if not _has_rows(group_entity):
        return

    # ─── EQ. ─── {max,min}{Invest,Divest}Group_entity_period_{p,n} ───────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{p : (g,p) ∈ group_entity} v_invest_p[p,d] · unitsize[p]  ≤ group_invest_max_period[g,d]   (max…_p)
    #                                                             ≥ group_invest_min_period[g,d]   (min…_p)
    #   ∀ g ∈ g_invest_period (an invest …_period group method), d where some member of g has the variable (the
    #   members' own methods decide only which variables exist); a max row is left out where the group's limit is
    #   inf (no limit in that period)
    #   Divest: R_p[p,d] = v_divest_p[p,d] + Σ_c v_divest_built_p[p,c,d] (existing and model-built capacity retired
    #   in d) with group_retire_{max,min}_period, ∀ g ∈ g_divest_period (a retire …_period group method), d where
    #   some member of g has a retirement column (a retire-only group too)
    #   _n: the node analogues with v_invest_n / v_divest_n and state_unitsize[n] · σ[n] (σ: see _eq_group_invest_cumulative)
    # With a construction lead time the invest rows count capacity coming online in d:
    #   Σ_{p : (g,p) ∈ group_entity} (Σ_{(p,o,d) ∈ edd_invest_commission} v_invest_p[p,o] · unitsize[p]
    #                                 + carried_commission[p,d])  ≤ / ≥ group_invest_{max,min}_period[g,d]
    #   over the (g,d) where a member's decision comes online, g with a per-period limit (c(o) = o without a lead
    #   time: the form above).
    # Bounds the capacity a group of entities builds or retires in one period, MW (MWh for storage
    # nodes); processes and storage nodes of a group get separate rows.  The row periods are the members'
    # variable cells, so under recourse a branch period gets its row where a member has the variable there
    # (#67), and a branch period with no member eligible there (e.g. a branch's own 0 beating the anchor's
    # cost, #82) gets no row, not a vacuous 0 ≥ a positive floor.
    for kind, sense, groups, cap, sides in (
        ("invest", "<=", d.g_invest_period, d.p_group_invest_max_period,
         (("maxInvestGroup_entity_period_p", b.v_invest_p, "p"),
          ("maxInvestGroup_entity_period_n", b.v_invest_n, "n"))),
        ("invest", ">=", d.g_invest_period, d.p_group_invest_min_period,
         (("minInvestGroup_entity_period_p", b.v_invest_p, "p"),
          ("minInvestGroup_entity_period_n", b.v_invest_n, "n"))),
        ("divest", "<=", d.g_divest_period, d.p_group_retire_max_period,
         (("maxDivestGroup_entity_period_p", b.v_divest_p, "p"),
          ("maxDivestGroup_entity_period_n", b.v_divest_n, "n"))),
        ("divest", ">=", d.g_divest_period, d.p_group_retire_min_period,
         (("minDivestGroup_entity_period_p", b.v_divest_p, "p"),
          ("minDivestGroup_entity_period_n", b.v_divest_n, "n"))),
    ):
        if not _has_rows(groups) or cap is None:
            continue
        for name, var, axis in sides:
            unitsize = _group_unitsize(d, axis)
            # A group's retirement also counts the retirements of model-built capacity (_retire_built).
            built = _retire_built.decided(b, axis) if kind == "divest" else None
            if (var is None and built is None) or unitsize is None:
                continue
            cells = var.frame.select(axis, "d") if built is None else _retire_built.retirement_cells(b, axis, var)
            # The row domain is the (g, d) of the members' cells: a (g, d) without a member cell would be vacuous
            # on the LHS (empty sum) while the RHS min still carries the cap, turning an unconstrained period
            # into an infeasible one for the ">=" (min) sense (e.g. a member whose no_reinvestment lifetime window
            # has ended).
            terms = _group_member_cells(group_entity, groups, axis, cells)
            if terms.height == 0:
                continue
            if kind == "invest" and _lead_time.active(d):
                _group_period_limit_online(b, name, axis, var, unitsize, terms.select("g", axis).unique(), cap,
                                           sense)
                continue
            if sense == "<=":
                # A period with the group limit inf has no row (no limit there).
                terms = without_no_limit_rows(terms, cap, "upper")
                if terms.height == 0:
                    continue
            lhs: dict = ({kind: Sum(Where(var * unitsize, terms.select("g", axis, "d")), over=(axis,))}
                         if var is not None else {})
            if built is not None:
                lhs["divest_built"] = Sum(Where(built * unitsize, terms.select("g", axis, "d")), over=(axis,))
            b.m.add_cstr(
                name,
                over      = terms.select("g", "d").unique(),
                sense     = sense,
                lhs_terms = lhs,
                rhs_terms = {"cap": drop_no_limit_rows(cap, "upper")},
            )


def _group_period_limit_online(b: _Build, name: str, axis: str, var, unitsize, members: pl.DataFrame,
                               cap: Param, sense: str) -> None:
    """The group per-period invest row with a construction lead time: the members' capacity coming online in d
    (decisions of this solve and capacity carried from earlier solves) against the group limit, over the (g, d)
    where a member's decision comes online; ``members`` (``[g, axis]``) are those of the groups with a per-period
    limit.  The row period is where the capacity comes online, which need not be an investment period."""
    d = b.d
    rows = _lead_time.commission_rows(d, var, axis)
    rows, mem = align_join_dtypes(rows, members.select("g", axis), [axis])
    rows = rows.join(mem, on=axis, how="inner")
    if rows.height == 0:
        return
    over = rows.select("g", "d").unique().sort("g", "d")
    if sense == "<=":
        over = without_no_limit_rows(over, cap, "upper")
        if over.height == 0:
            return
        cap = drop_no_limit_rows(cap, "upper")
    lhs: dict = {"invest": _lead_time.decided_sum(var, unitsize, rows.select("g", axis, "d_invest", "d"),
                                                  "__at_online_g", (axis, "d_invest"))}
    car = _lead_time.carried(d, "commission", axis, members.select(axis).unique())
    if car is not None:
        car = group_scaled(car, d, axis)
        car, mem = align_join_dtypes(car, members.select("g", axis), [axis])
        # Fixed summation order over the members (the join leaves row order unspecified).
        car_g = (car.join(mem, on=axis, how="inner").sort("g", "d", axis)
                 .group_by("g", "d", maintain_order=True).agg(pl.col("value").sum()))
        car_g, over_k = align_join_dtypes(car_g, over, ["g", "d"])
        car_g = car_g.join(over_k, on=["g", "d"], how="semi")
        if car_g.height > 0:
            lhs["carried"] = Param(("g", "d"), car_g.select("g", "d", "value"))
    b.m.add_cstr(
        name,
        over      = over,
        sense     = sense,
        lhs_terms = lhs,
        rhs_terms = {"cap": cap},
    )


def _eq_group_invest_total(b: _Build) -> None:
    """maxInvestGroup_entity_total[_path]_{p,n} / minInvestGroup_entity_total_path_{p,n}: capacity a group has
    invested over the chain."""
    d = b.d
    group_entity, g_set = d.group_entity, d.g_invest_total
    if not _has_rows(group_entity) or not _has_rows(g_set):
        return
    d_leaf = getattr(d, "d_leaf", None)
    prior = chain_prior(d, "invest")

    # ─── EQ. ─── maxInvestGroup_entity_total[_path]_{p,n} / minInvestGroup_entity_total_path_{p,n} ───
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{p:(g,p)∈group_entity} Σ_{d∈D(leaf)} v_invest_p[p,d]·unitsize[p]
    #   ≤ max(0, group_invest_max_total[g] − Σ_{p∈g} prior_inv[p])   (maxInvestGroup_entity_total[_path]_p)
    #   ≥ max(0, group_invest_min_total[g] − Σ_{p∈g} prior_inv[p])   (minInvestGroup_entity_total_path_p)
    #   ∀ g ∈ g_invest_total (, leaf)
    #   prior_inv[p] = p_entity_invested[p]  (capacity realized by all earlier solves of the
    #     chain); the group's prior sums every member of the axis kind, not only those with the
    #     variable in THIS solve — their earlier investment still counts
    #   _n: storage-node members, state_unitsize[n] · σ[n], prior_inv[n] · σ[n]
    #   max: _path (one row per (g, leaf)) only under recourse, like the entity max side.
    #   min: always _path — a plain per-group row, summed across alternative branches, would let
    #     one branch meet the floor for every branch (same reason as the entity min side)
    # Changed from per-(g,d) "invested and still alive" rows to one row per group (per leaf);
    # processes and storage nodes of a group get separate rows.
    for sense, cap, var, axis, legacy_name, path_name, always_path in (
        ("<=", d.p_group_invest_max_total, b.v_invest_p, "p",
         "maxInvestGroup_entity_total_p", "maxInvestGroup_entity_total_path_p", False),
        ("<=", d.p_group_invest_max_total, b.v_invest_n, "n",
         "maxInvestGroup_entity_total_n", "maxInvestGroup_entity_total_path_n", False),
        (">=", d.p_group_invest_min_total, b.v_invest_p, "p",
         None, "minInvestGroup_entity_total_path_p", True),
        (">=", d.p_group_invest_min_total, b.v_invest_n, "n",
         None, "minInvestGroup_entity_total_path_n", True),
    ):
        unitsize = _group_unitsize(d, axis)
        if cap is None or var is None or unitsize is None:
            continue
        members = (_entities_of_kind(d, group_entity, axis).pipe(rename_to_axis, {"e": axis})
                   .filter(pl.col("g").is_in(g_set["g"].unique())))
        if members.height == 0:
            continue
        terms = members.join(var.frame.select(axis, "d").unique(), on=axis, how="inner")
        if terms.height == 0:
            continue
        cap_g = Param(("g",), minus_prior(cap.frame, "g", group_prior(group_entity, prior, d, axis)))
        is_path, over, mask = leaf_rows(terms, "g", var, d_leaf)
        name = path_name if (always_path or is_path) else legacy_name
        b.m.add_cstr(
            name,
            over      = over,
            sense     = sense,
            lhs_terms = {"invest_grp": Sum(Where(var * unitsize, mask), over=(axis, "d"))},
            rhs_terms = {"cap":        cap_g},
        )


def _eq_group_divest_total(b: _Build) -> None:
    """maxDivestGroup_entity_total[_path]_{p,n} / minDivestGroup_entity_total_path_{p,n}: capacity a group
    retires over the chain."""
    d = b.d
    group_entity, g_set = d.group_entity, d.g_divest_total
    if not _has_rows(group_entity) or not _has_rows(g_set):
        return
    d_leaf = getattr(d, "d_leaf", None)
    prior = chain_prior(d, "divest")

    # ─── EQ. ─── maxDivestGroup_entity_total[_path]_{p,n} / minDivestGroup_entity_total_path_{p,n} ───
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{p:(g,p)∈group_entity} Σ_{d∈D(leaf)} R_p[p,d]·unitsize[p]
    #   R[e,d] = v_divest[e,d] + Σ_c v_divest_built[e,c,d] (existing and model-built capacity retired in d)
    #   ≤ max(0, group_retire_max_total[g] − Σ_{p∈g} prior_div[p])   (maxDivestGroup_entity_total[_path]_p)
    #   ≥ max(0, group_retire_min_total[g] − Σ_{p∈g} prior_div[p])   (minDivestGroup_entity_total_path_p)
    #   ∀ g ∈ g_divest_total (, leaf)
    #   prior_div[p] = p_entity_divested[p]  (capacity retired by earlier solves of the chain, at
    #     realized non-branch periods only); the group's prior sums every member of the axis kind
    #   _n: storage-node members, state_unitsize[n] · σ[n], prior_div[n] · σ[n]
    #   max: _path (one row per (g, leaf)) only under recourse, as before — the cap applies to
    #     each scenario path instead of adding up divestments of alternative branches.
    #   min: always _path (same reason as every other min-total family: a plain
    #     per-group row, summed across alternative branches, would let one branch meet the floor
    #     for every branch)
    # Bounds the capacity a group retires over the chain; processes and storage nodes of a group
    # get separate rows.
    for sense, cap, var, axis, legacy_name, path_name, always_path in (
        ("<=", d.p_group_retire_max_total, b.v_divest_p, "p",
         "maxDivestGroup_entity_total_p", "maxDivestGroup_entity_total_path_p", False),
        ("<=", d.p_group_retire_max_total, b.v_divest_n, "n",
         "maxDivestGroup_entity_total_n", "maxDivestGroup_entity_total_path_n", False),
        (">=", d.p_group_retire_min_total, b.v_divest_p, "p",
         None, "minDivestGroup_entity_total_path_p", True),
        (">=", d.p_group_retire_min_total, b.v_divest_n, "n",
         None, "minDivestGroup_entity_total_path_n", True),
    ):
        unitsize = _group_unitsize(d, axis)
        built = _retire_built.decided(b, axis)
        if cap is None or (var is None and built is None) or unitsize is None:
            continue
        members = (_entities_of_kind(d, group_entity, axis).pipe(rename_to_axis, {"e": axis})
                   .filter(pl.col("g").is_in(g_set["g"].unique())))
        if members.height == 0:
            continue
        cells = var.frame if built is None else _retire_built.retirement_cells(b, axis, var)
        terms = members.join(cells.select(axis, "d").unique(), on=axis, how="inner")
        if terms.height == 0:
            continue
        cap_g = Param(("g",), minus_prior(cap.frame, "g", group_prior(group_entity, prior, d, axis)))
        is_path, over, mask = leaf_rows(terms, "g", var if built is None else cells, d_leaf)
        name = path_name if (always_path or is_path) else legacy_name
        lhs: dict = {"divest_grp": Sum(Where(var * unitsize, mask), over=(axis, "d"))} if var is not None else {}
        if built is not None:
            lhs["divest_grp_built"] = Sum(Where(built * unitsize, mask), over=(axis, "d"))
        b.m.add_cstr(
            name,
            over      = over,
            sense     = sense,
            lhs_terms = lhs,
            rhs_terms = {"cap":        cap_g},
        )


def _eq_group_invest_cumulative(b: _Build) -> None:
    """{max,min}InvestGroup_entity_cumulative: existing plus invested capacity of a group per period."""
    d = b.d
    group_entity, g_set, edd = d.group_entity, d.g_invest_cumulative, b.cap.alive
    if not _has_rows(group_entity) or not _has_rows(g_set):
        return
    in_groups = pl.col("g").is_in(g_set["g"].unique())
    # (g, d): the periods in which the capacity of some member of the group carries a decision of the solve (an
    # investment alive, a retirement counted, an extension) — a retire-only group too.
    parts = [_group_member_cells(group_entity, g_set, axis, _capacity.decision_cells(b, axis)).select("g", "d")
             for axis in ("p", "n")]
    parts[0], parts[1] = align_join_dtypes(parts[0], parts[1], ["g", "d"])
    base_over = pl.concat(parts).unique()
    # Investment periods only (D20): a later period, where an investment or retirement is still in service but
    # nothing is decided, has no row.  ``period_invest`` holds the branch periods of a stochastic fan too.
    invest_periods = d.period_invest
    if invest_periods is None or invest_periods.height == 0:
        return
    base_over, invest_periods = align_join_dtypes(base_over, invest_periods.select("d").unique(), ["d"])
    base_over = base_over.join(invest_periods, on="d", how="semi")
    if base_over.height == 0:
        return

    # ─── EQ. ─── {max,min}InvestGroup_entity_cumulative ──────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{p : (g,p) ∈ group_entity} invested[p,d] · unitsize[p]
    #   + Σ_{n : (g,n) ∈ group_entity} invested[n,d] · state_unitsize[n] · σ[n]
    #   − Σ_{p : (g,p) ∈ group_entity} retired[p,d] · unitsize[p]
    #   − Σ_{n : (g,n) ∈ group_entity} retired[n,d] · state_unitsize[n] · σ[n]
    #   ≤ cumulative_max_capacity[g,d] − Σ_{e : (g,e) ∈ group_entity} existing[e,d] · σ[e]   (max…)
    #   ≥ cumulative_min_capacity[g,d] − Σ_{e : (g,e) ∈ group_entity} existing[e,d] · σ[e]   (min…)
    #   σ[e] = 1 / unit_conversion for the state node of a built-in storage in its own unit of measure
    #     (storage_group_scale: its state node is in its node's unit, a group counts each storage in its own
    #     unit), else 1; every group capacity row (per period, total, cumulative) and its existing, prior
    #     and carried capacity take it
    #   ∀ g ∈ g_invest_cumulative (invest_method = cumulative_limits), d ∈ period_invest with a cap value
    #   and some member whose capacity in d carries a decision (_capacity.decision_cells: an investment alive, a
    #   retirement counted, an extension; a retire-only group too); a max row is left out where
    #   cumulative_max_capacity is inf (no limit in that period).  A period with only fixed existing capacity
    #   has no row (the row would be a constant).
    # Keeps the capacity of a group in a period (existing + invested and still alive − every
    # retirement up to and including d) within its cumulative limits (schema
    # "[MW or MWh]"); processes and storage nodes share one row.  The limits apply in the investment periods
    # of the solve only (period_invest, with the branch periods of a stochastic fan; the periods in which the
    # members' investments and retirements are decided): a later period, where capacity decided earlier is
    # still in service, has no row, as for the entity rows.  "A cap value": a period map must cover the
    # investment periods (pass 1b refuses it otherwise, ``require_period_coverage``).  A min of 0 has no row
    # (no floor; the reader drops it).  Capacity invested by earlier solves of a chain is not counted
    # (pre-existing, separate item).
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    for name, sense, cap in (
        ("maxInvestGroup_entity_cumulative", "<=", d.pd_group_cumulative_max_capacity),
        ("minInvestGroup_entity_cumulative", ">=", d.pd_group_cumulative_min_capacity),
    ):
        if cap is None:
            continue
        cap_frame, over = align_join_dtypes(cap.frame, base_over, ("g",))
        # The periods with a value: a period map gives every investment period one (pass 1b,
        # ``require_period_coverage``); a group without this side's parameter (or with a min of 0) has none.
        over = over.join(cap_frame.select("g", "d").unique(), on=["g", "d"], how="semi")
        if over.height == 0:
            continue
        if sense == "<=":
            # A period with cumulative_max_capacity = inf has no row (no limit there).
            over = without_no_limit_rows(over, cap, "upper")
            if over.height == 0:
                continue
            cap = drop_no_limit_rows(cap, "upper")
        lhs: dict = {}
        for key, var, divest, axis in (("invest_p", b.v_invest_p, b.v_divest_p, "p"),
                                        ("invest_n", b.v_invest_n, b.v_divest_n, "n")):
            unitsize = _group_unitsize(d, axis)
            if unitsize is None:
                continue
            if var is not None:
                terms = (_on_var_axis(group_entity, axis, var).filter(in_groups)
                         .join(_on_var_axis(edd, axis, var), on=axis, how="inner"))
                if terms.height > 0:
                    invest = _var_view(var, "__grp_cum_at", {"d": "d_invest"})
                    lhs[key] = Sum(Where(invest * unitsize, terms), over=(axis, "d_invest"))
            active_frame = b.cap.retired_frame(axis)
            if divest is not None:
                div_members = _on_var_axis(group_entity, axis, divest).filter(in_groups)
                active_axis = _entity_rows(active_frame, axis, div_members, axis)
                active_axis, div_members = align_join_dtypes(active_axis, div_members, (axis,))
                div_terms = div_members.join(active_axis, on=axis, how="inner")
                if div_terms.height > 0:
                    view = _var_view(divest, "__grp_cum_div", {"d": "d_divest"}, to_axis=True)
                    lhs[f"{key}_divest"] = -Sum(Where(view * unitsize, div_terms), over=(axis, "d_divest"))
            built = _retire_built.retired(b, axis)
            if built is not None:
                # The model-built capacity retired so far (_retire_built).
                counted = _retire_built.retired_frame(b, axis)
                built_members = _on_var_axis(group_entity, axis, counted).filter(in_groups)
                built_terms = built_members.join(counted, on=axis, how="inner")
                if built_terms.height > 0:
                    lhs[f"{key}_divest_built"] = -Sum(Where(built * unitsize, built_terms), over=(axis,))
            ext = _extend.extended(b, axis)
            if ext is not None:
                # The extended capacity in service (_extend): capacity, not investment.
                counted = _extend.extended_frame(b, axis)
                ext_members = _on_var_axis(group_entity, axis, counted).filter(in_groups)
                ext_terms = ext_members.join(counted, on=axis, how="inner")
                if ext_terms.height > 0:
                    lhs[f"{key}_extended"] = Sum(Where(ext * unitsize, ext_terms), over=(axis,))
        if not lhs:
            continue
        rhs: dict = {"cap": cap}
        if b.cap.existing_mw_e is not None:
            group_existing = (group_scaled(b.cap.existing_mw_e.frame, d, "e")
                              .join(group_entity, on="e", how="inner")
                              # Fixed summation order over the members.
                              .sort("g", "d", "e")
                              .group_by(["g", "d"], maintain_order=True).agg(pl.col("value").sum())
                              .filter(in_groups))
            if group_existing.height > 0:
                rhs["minus_existing"] = -Param(("g", "d"), group_existing.select("g", "d", "value"))
        b.m.add_cstr(
            name,
            over      = over,
            sense     = sense,
            lhs_terms = lhs,
            rhs_terms = rhs,
        )


def _with_carry(rhs: pl.DataFrame, carry: pl.DataFrame | None, keys: list[str]) -> pl.DataFrame:
    """*rhs* (``value``) plus the ``carry`` of its *keys*; a row without a carry keeps its value unchanged."""
    if carry is None or carry.height == 0:
        return rhs
    return (join_aligned(rhs, carry.select(*keys, pl.col("value").alias("carry")), on=keys, how="left")
            .with_columns(value=pl.when(pl.col("carry").is_null()).then(pl.col("value"))
                          .otherwise(pl.col("value") + pl.col("carry")))
            .drop("carry"))


def _period_history(d) -> pl.DataFrame | None:
    """``[g, d, R, H]``: the realized flow and hours of each (group, period) in earlier rolls and solves
    (``flowgroup_realized`` columns ``flow`` and ``hours``), copied to the forecast branch periods of their period
    (α(d)); None without a history."""
    hist = getattr(d, "flowgroup_realized", None)
    if hist is None or hist.height == 0:
        return None
    return branch_periods_inherit(d, hist.select("g", "d", R="flow", H="hours"), ("g",))


def _period_carry(d, cap: Param) -> pl.DataFrame | None:
    """``[g, d, value]`` = limit[g,d]·H[g,α(d)] − R[g,α(d)] for the (g,d) of *cap* with a realized history (the
    {max,min}Cumulative_flow_period carry over the rolls and solves, :func:`_period_history`); None without one."""
    hist = _period_history(d)
    if hist is None:
        return None
    return (join_aligned(cap.frame.select("g", "d", "value"), hist, on=["g", "d"], how="inner")
            .select("g", "d", value=pl.col("value") * pl.col("H") - pl.col("R")))


# ---------------------------------------------------------------------------
# Compliance fees of the flow-group limits (priced limits)

#: The fee of each flow-group limit row family: ``row family -> (fee parameter, the side it prices)`` (FlexData
#: ``p_flowgroup_<parameter>[_quantity]``, params/_direct.apply_flowgroup_fees).  A fee prices the side the limit
#: makes hard; the other side stays free (no use case, so not offered).
_FEES: dict[str, tuple[str, str]] = {
    "maxCumulative_flow_period": ("fee_above_max_cumulative_flow", "above"),
    "minCumulative_flow_period": ("fee_below_min_cumulative_flow", "below"),
    "maxInstant_flow": ("fee_above_max_instant_flow", "above"),
    "minInstant_flow": ("fee_below_min_instant_flow", "below"),
}
#: The side priced by the fee of each cumulative-flow solve row's period rows (a priced side has no solve row).
_SOLVE_ROW_SIDE = {"maxCumulative_flow_solve": "above", "minCumulative_flow_solve": "below"}


def _fee_of(b: _Build, family: str) -> "tuple[Param, Param, pl.DataFrame] | None":
    """``(fee, quantity, keys)`` of the fee on the rows of ``family`` (:data:`_FEES`): the fee per tier (g, d, [t],
    tier), the tier caps (g, d, tier) and the priced (g, d) (Utf8); None without a fee."""
    name = _FEES[family][0]
    fee = getattr(b.d, f"p_flowgroup_{name}", None)
    quantity = getattr(b.d, f"p_flowgroup_{name}_quantity", None)
    if fee is None or quantity is None:
        return None
    return fee, quantity, _priced_limits.fee_keys(quantity, ("g", "d"))


def _priced_rows(rows: pl.DataFrame, fee) -> pl.DataFrame:
    """The rows of ``rows`` (with ``g``, ``d``) that have a fee in their period (none without a fee)."""
    if fee is None:
        return rows.clear()
    return rows.filter(_priced_limits.priced(rows.select("g", "d"), fee[2]))


def _fee_deviation(b: _Build, family: str, rows: pl.DataFrame, fee, *, steps: "pl.DataFrame | None" = None,
                   weight: "Param | None" = None) -> "tuple[str, Expr] | None":
    """The deviation variable of the priced rows ``rows`` of ``family`` (:func:`_priced_limits.add_deviation`) and
    its left-side term ``(name, ∓ Σ_tier vq [· weight])`` (− above, + below); kept on ``b.flowgroup_fee_slacks``
    for the objective and the outputs.  None without a priced row."""
    if rows.height == 0:
        return None
    side = _FEES[family][1]
    plan = _priced_limits.plan_sides((side,), (side,))
    assert plan.variables == (side,) and plan.moved is None   # a priced hard side keeps the row's sense
    kind = "cumulative_flow" if "Cumulative" in family else "instant_flow"
    # ─── VAR. ─── vq_cumulative_flow_above, vq_cumulative_flow_below ─────────
    # ─────────────────────────────────────────────────────────────────────────
    # vq_cumulative_flow_{above,below}[g,tier,d] ∈ [0, quantity[g,d,tier]]
    #   ∀ (g,d) a row of {max,min}Cumulative_flow_period with fee_above_max / fee_below_min_cumulative_flow in d,
    #   tier its fee's tiers (a constant or period fee: one unlimited tier "1"; quantity inf: no upper bound)
    # The average flow into the group over the row's hours above its max (below its min), MW, split into the tiers
    # of the fee ladder.
    # ─── VAR. ─── vq_instant_flow_above, vq_instant_flow_below ───────────────
    # vq_instant_flow_{above,below}[g,tier,d,t] ∈ [0, quantity[g,d,tier]]
    #   ∀ (g,d,t) a row of {max,min}Instant_flow with fee_above_max / fee_below_min_instant_flow in d
    # The net flow into the group above its max (below its min) in the step, MW.  Coarse rows
    # ({max,min}Instant_flow_coarse): one column per coarse step, held over its fine steps (_coarse_flows.alias).
    var = _priced_limits.add_deviation(b, f"vq_{kind}_{side}", rows, fee[1], steps=steps)
    b.flowgroup_fee_slacks[family] = var
    term = _priced_limits.deviation(var)
    if weight is not None:
        term = term * weight
    return f"fee_{side}", term * (-1.0 if side == "above" else 1.0)


def _solve_carry(d, cap: Param, ratio: pl.DataFrame, r_max: float) -> pl.DataFrame | None:
    """``[g, value]`` = Σ_d w_d·(limit[g]·H[g,d] − R[g,d]) / r_max for the groups of *cap* with a realized history
    (the {max,min}Cumulative_flow_solve carry; ``flowgroup_realized`` columns ``flow``, ``hours`` and
    ``weight``); None without one.  w_d = this solve's years_represented / period_share of d (*ratio*) for a period it
    holds, else the carried weight of the solve that last realized d: one weight per period, so the row is the
    weighted sum of the period rows also when the solves of a chain hold unequal parts of a period.  The history of
    every period of the run counts once (no copy to forecast branch periods)."""
    hist = getattr(d, "flowgroup_realized", None)
    if hist is None or hist.height == 0:
        return None
    own = ratio.select("d", own=pl.col("ratio"))
    hist = (join_aligned(hist.select("g", "d", "flow", "hours", "weight"), own, on="d", how="left")
            .with_columns(w=pl.col("own").fill_null(pl.col("weight"))))
    hist = (join_aligned(hist, cap.frame.select("g", L="value"), on="g", how="inner")
            .sort("g", "d")  # fixed summation order over the periods
            .group_by("g", maintain_order=True)
            .agg((pl.col("w") * (pl.col("L") * pl.col("hours") - pl.col("flow"))).sum().alias("carry")))
    return hist.select("g", value=pl.col("carry") / r_max)


def _without_priced_groups(b: _Build, name: str, cap: Param) -> Param:
    """``cap`` without the groups that give a cumulative-flow fee on the row's side, in any period of the run
    (``flowgroup_cumulative_fee_groups``): no solve row there in any solve, so a violation a period paid is not made
    up in another, whichever periods a solve holds."""
    groups = getattr(b.d, "flowgroup_cumulative_fee_groups", None)
    if groups is None or groups.height == 0:
        return cap
    priced = groups.filter(pl.col("side") == _SOLVE_ROW_SIDE[name]).get_column("g").unique().to_list()
    if not priced:
        return cap
    return Param(cap.dims, cap.frame.filter(~pl.col("g").cast(pl.Utf8).is_in(priced)))


def _eq_cumulative_flow_solve(b: _Build) -> None:
    """{max,min}Cumulative_flow_solve[_path]: net flow into a flow group, weighted like an
    operational cost, summed over the solve (or, under recourse, over each scenario path)."""
    d = b.d
    flow = _group_flow(b)
    if flow is None:
        return
    caps = [(name, sense, _without_priced_groups(b, name, cap)) for name, sense, cap in
            (("maxCumulative_flow_solve", "<=", d.p_group_max_cumulative_flow),
             ("minCumulative_flow_solve", ">=", d.p_group_min_cumulative_flow))
            if cap is not None and cap.frame.height > 0]
    caps = [(name, sense, cap) for name, sense, cap in caps if cap.frame.height > 0]
    if not caps:
        return
    from flextool.engine.model.core._context import _check_covers_dt

    _check_covers_dt(d, "p_timestep_weight", "flow-group cumulative flow limits")
    _check_covers_dt(d, "p_period_share", "flow-group cumulative flow limits", positive=True)
    _check_covers_dt(d, "p_years_represented_d", "flow-group cumulative flow limits")

    # r[d] = (years_represented[d] / period_share[d]), normalised to 1.0 at its own maximum, so
    # equal periods (tw=1, one years_represented per period) give r=1 and the row stays
    # byte-identical to the legacy unweighted-hours measure (co2_max_cumulative uses the same ratio,
    # without the normalisation it does not need: its RHS is per-g already, this one isn't).
    ratio = (d.p_years_represented_d.frame.rename({"value": "years"})
             .join(d.p_period_share.frame.rename({"value": "share"}), on="d", how="inner")
             .with_columns(ratio=pl.col("years") / pl.col("share")))
    r_max = float(ratio["ratio"].max())
    r_frame = ratio.with_columns(value=pl.col("ratio") / r_max).select("d", "value")
    r_param = Param(("d",), r_frame)
    w_y_frame = (d.p_step_duration.frame.rename({"value": "sd"})
                 .join(d.p_timestep_weight.frame.rename({"value": "tw"}), on=["d", "t"], how="inner")
                 .join(r_frame.rename({"value": "r"}), on="d", how="inner")
                 .with_columns(value=pl.col("sd") * pl.col("tw") * pl.col("r"))
                 .select("d", "t", "value"))
    d_leaf = getattr(d, "d_leaf", None)
    dt_periods = d.p_step_duration.frame.select("d").unique()

    # ─── EQ. ─── {max,min}Cumulative_flow_solve[_path] ───────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{d,t} F[g,d,t]·w_y[d,t]  ≤ max_cumulative_flow[g] · Σ_{d,t} w_y[d,t] + carry_max[g]   (max…)
    #                            ≥ min_cumulative_flow[g] · Σ_{d,t} w_y[d,t] + carry_min[g]   (min…)
    #   ∀ g with a max / min_cumulative_flow (, per leaf under recourse) — an inf max / −inf min is no limit (no row);
    #   no row on a side for which the group gives a compliance fee (fee_above_max / fee_below_min_cumulative_flow,
    #   in any period)
    #   F = net flow into the group (_group_flow; a one-variable connection by v_flow − v_flow_back)
    #   w_y[d,t] = step_duration[d,t]·timestep_weight[d,t]·r[d]
    #   r[d] = (years_represented[d]/period_share[d]) / r_max,  r_max = max_d′(years_represented[d′]/period_share[d′])
    #   carry[g] = Σ_d w[d] · (limit[g] · H[g,d] − R[g,d]) / r_max   (no term without history), Σ over every period
    #   of the run;  R[g,d] / H[g,d] = Σ F·step_duration·timestep_weight / Σ step_duration·timestep_weight over the
    #   realized steps of d in earlier rolls and solves of the run (flowgroup_realized: flow, hours)
    #   w[d] = years_represented[d]/period_share[d] of this solve for a period it holds, else of the solve that last
    #   realized d (flowgroup_realized: weight): one weight per period, so the row is Σ_d w[d]·(period row d)
    # Limits the energy flowing into a flow group over the solve to an average power times the
    # weighted hours of the solve — the same weighting every operational cost term already
    # carries (op_factor), so a representative period or an unequal roll window does not
    # under/over-count its hours.  Under recourse each scenario path gets its own row (_path, one
    # per (g, leaf), leaf_rows): a plain per-group row, summed across branches, would let one
    # branch's surplus cover another's deficit.  Constraints carry no stochastic branch weight —
    # each branch must respect the limit on its own, unlike the objective (owner decision).
    # The carry makes the limit one over the run: limit × (the hours realized so far + this solve's own) −
    # the flow realized so far, in the raw years_represented/period_share weight, so the realized flow stays within
    # the limit across rolls and solves.  Every path of a stochastic solve continues from the same realized history.
    # A compliance fee prices each period's row; the solve row, the weighted sum of the period rows, is left out on
    # that side for the group: priced as well it would charge one violation twice, kept hard it would undo the fee.
    for name, sense, cap in caps:
        terms = cap.frame.select("g").unique().join(dt_periods, how="cross").select("g", "d")
        is_path, over, mask = leaf_rows(terms, "g", b.v_flow, d_leaf)
        row_name = f"{name}_path" if is_path else name
        leaf_cols = ["g", "leaf"] if is_path else ["g"]
        mask_cols = ["g", "d", "leaf"] if is_path else ["g", "d"]
        rhs_hours = (mask.select(mask_cols).join(w_y_frame, on="d", how="inner")
                     # Fixed summation order (the join leaves row order unspecified).
                     .sort(*mask_cols, "t")
                     .group_by(leaf_cols, maintain_order=True).agg(pl.col("value").sum()))
        cap_rhs = Param(
            tuple(leaf_cols),
            cap.frame.select("g", "value").rename({"value": "cap_v"})
               .join(rhs_hours, on="g", how="inner")
               .with_columns(value=pl.col("cap_v") * pl.col("value"))
               .pipe(_with_carry, _solve_carry(d, cap, ratio, r_max), ["g"])
               .select(*leaf_cols, "value"))
        b.m.add_cstr(
            row_name,
            over      = over,
            sense     = sense,
            lhs_terms = {"flow_int": Sum(Where(flow * d.p_step_duration * d.p_timestep_weight * r_param, mask),
                                         over=("d", "t"))},
            rhs_terms = {"cap":      cap_rhs},
        )


def _eq_cumulative_flow_period(b: _Build) -> None:
    """{max,min}Cumulative_flow_period: net flow into a flow group, weighted like an operational
    cost, summed over each period."""
    d = b.d
    flow = _group_flow(b)
    if flow is None:
        return
    caps = [cap for cap in (d.pd_max_cumulative_flow, d.pd_min_cumulative_flow)
            if cap is not None and cap.frame.height > 0]
    if not caps:
        return
    from flextool.engine.model.core._context import _check_covers_dt

    _check_covers_dt(d, "p_timestep_weight", "flow-group cumulative flow limits")

    hours_in_period = (d.p_step_duration.frame.rename({"value": "sd"})
                       .join(d.p_timestep_weight.frame.rename({"value": "tw"}), on=["d", "t"], how="inner")
                       .sort("d", "t")  # fixed summation order
                       .group_by("d", maintain_order=True)
                       .agg((pl.col("sd") * pl.col("tw")).sum().alias("hours_in_period")))

    # ─── EQ. ─── {max,min}Cumulative_flow_period ─────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_t F[g,d,t]·sd[d,t]·tw[d,t] − H_row[g,d]·Σ_tier vq_cumulative_flow_above[g,tier,d]
    #                               ≤ max_cumulative_flow[g,d] · Σ_t sd[d,t]·tw[d,t] + carry_max[g,d]   (max…)
    # Σ_t F[g,d,t]·sd[d,t]·tw[d,t] + H_row[g,d]·Σ_tier vq_cumulative_flow_below[g,tier,d]
    #                               ≥ min_cumulative_flow[g,d] · Σ_t sd[d,t]·tw[d,t] + carry_min[g,d]   (min…)
    #   ∀ (g,d) with a max / min_cumulative_flow (the reader leaves out an inf max / −inf min: no limit in d)
    #   the vq term only on the (g,d) with fee_above_max_cumulative_flow / fee_below_min_cumulative_flow in d;
    #   H_row[g,d] = Σ_t sd·tw over the row's cells + H[g,α(d)]: the hours the row covers, realized ones included
    #   carry[g,d] = limit[g,d] · H[g,α(d)] − R[g,α(d)]   (no term without history)
    #   R[g,d] / H[g,d] = Σ F·sd·tw / Σ sd·tw over the realized steps of d in earlier rolls and solves of the run
    #   (flowgroup_realized: flow, hours); α(d) = the period label of a forecast branch period d, d otherwise
    #   split realization roll (d_period_path): the row on a branch period p_f sums the cells d ∈ {p, p_f} (p its
    #   base period: the jump, then the tail), each at its own weight; no row on p; Σ_t sd·tw on the RHS over the same cells
    #   F = net flow into the group (_group_flow; a one-variable connection by v_flow − v_flow_back)
    #   sd = step_duration, tw = timestep_weight
    # Limits the energy flowing into a flow group in each period to an average power times the
    # weighted hours of the period — the same timestep_weight every operational cost term already
    # carries (op_factor), so a representative-period step does not count as a full unweighted
    # hour.  A branch period that authors no value of its own reads its anchor's value
    # (broadcast_to_period's branch-period inheritance); it still gets its own (g,d) row here.  A split
    # realization roll is the one solve that splits a period: its base period p holds the jump and each
    # branch period p_f the tail, so the row of p_f sums the path p + p_f (flow and hours, d_period_path) and
    # p has no row.  In every other solve a fan starts at the solve's first step: each period is its own path.
    # The carry: a roll may use the limit times the hours of d realized so far plus its own, minus the flow
    # realized so far in d, so the realized flow of a period stays within the limit across the rolls and solves
    # that split it; every forecast continues from its period's realized history.  It assumes that the realized
    # steps of one period come from solves with the same time weighting (a rolling solve, a sequence, or the
    # dispatch of a nested chain: an investment solve realizes no dispatch).
    # A compliance fee makes the hard side priced (model/_priced_limits): the deviation is the average flow over the
    # row's hours above the max / below the min [MW], so a ladder's tiers are average MW in every roll; with the
    # carry it is the projected violation of the period so far, the realized part a sunk constant that sets the tier.
    for name, sense, cap in (("maxCumulative_flow_period", "<=", d.pd_max_cumulative_flow),
                             ("minCumulative_flow_period", ">=", d.pd_min_cumulative_flow)):
        if cap is None or cap.frame.height == 0:
            continue
        over, hours = cap.frame.select("g", "d").unique(), hours_in_period
        flow_int = Sum(flow * d.p_step_duration * d.p_timestep_weight, over=("t",))
        if (path := d_period_path(b, name)) is not None:
            over, flow_int = path_rows(over, path), on_paths(flow_int, path)
            hours = path_values(hours.rename({"hours_in_period": "value"}), (), path).rename(
                {"value": "hours_in_period"})
        rhs = (cap.frame.join(hours, on="d", how="inner")
               .with_columns(value=pl.col("value") * pl.col("hours_in_period"))
               .pipe(_with_carry, _period_carry(d, cap), ["g", "d"])
               .select("g", "d", "value"))
        lhs = {"flow_int": flow_int}
        fee = _fee_of(b, name)
        priced = _priced_rows(over, fee)
        if priced.height > 0:
            h_row = _row_hours(d, priced, hours)
            b.flowgroup_fee_hours[name] = h_row
            lhs.update([_fee_deviation(b, name, priced, fee, weight=h_row)])
        b.m.add_cstr(
            name,
            over      = over,
            sense     = sense,
            lhs_terms = lhs,
            rhs_terms = {"cap":      Param(("g", "d"), rhs)},
        )


def _row_hours(d, rows: pl.DataFrame, hours: pl.DataFrame) -> Param:
    """``H_row[g,d]`` of the cumulative period rows ``rows`` (g, d): the row's own weighted hours ``hours``
    (d, hours_in_period; path-summed under a split realization roll) plus the realized hours H[g,α(d)] of the carry
    (:func:`_period_history`)."""
    frame = join_aligned(rows.select("g", "d"), hours.select("d", own="hours_in_period"), on="d", how="left")
    hist = _period_history(d)
    if hist is not None:
        frame = join_aligned(frame, hist.select("g", "d", "H"), on=["g", "d"], how="left")
    else:
        frame = frame.with_columns(H=pl.lit(None, dtype=pl.Float64))
    return Param(("g", "d"), frame.select("g", "d", value=pl.col("own") + pl.col("H").fill_null(0.0)))


def _eq_instant_flow(b: _Build) -> None:
    """{max,min}Instant_flow: net flow into a flow group in every step."""
    d = b.d
    flow = _group_flow(b)
    if flow is None:
        return
    dt = d.p_step_duration.frame.select("d", "t").unique()

    # ─── EQ. ─── {max,min}Instant_flow ───────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # F[g,d,t] − Σ_tier vq_instant_flow_above[g,tier,d,t]  ≤ max_instant_flow[g,d,t]   (maxInstant_flow)
    # F[g,d,t] + Σ_tier vq_instant_flow_below[g,tier,d,t]  ≥ min_instant_flow[g,d,t]   (minInstant_flow)
    #   ∀ (g,d,t) ∈ _instant_flow_support(cap, dt); the reader leaves out an inf max / −inf min (no limit there)
    #   F = net flow into the group (_group_flow; a one-variable connection by v_flow − v_flow_back), MW
    #   the vq term only on the (g,d) with fee_above_max_instant_flow / fee_below_min_instant_flow in d
    # Limits the net power flowing into a flow group in every step.  The cap may be authored as a
    # scalar, period map, time map or period-time map; the rows cover every active step of its shape.
    # Row rule (coarse steps): a flow group whose processes are all coarse gets one row per coarse step,
    # {max,min}Instant_flow_coarse = the row's Δt-weighted mean over the step (_coarse_flows.add_cstr): the step's
    # constant net flow against the step-mean cap (named in the coarse-flow behaviour notice when the cap varies
    # within a step).  A group with a fine process keeps its rows per solve step.  A compliance fee makes the hard
    # side priced (model/_priced_limits): the deviation in MW per step (a coarse row's: one level per coarse step).
    members = None
    if b.has_coarse_proc:
        from flextool.engine.preprocess.flex_data import coarse_row_members

        members = coarse_row_members(d, "instant_flow")
    for name, sense, cap in (("maxInstant_flow", "<=", d.pdt_max_instant_flow),
                             ("minInstant_flow", ">=", d.pdt_min_instant_flow)):
        if cap is None or cap.frame.height == 0:
            continue
        over = _instant_flow_support(cap.frame, dt)
        if over.height == 0:
            continue
        partition = None if members is None else _coarse_flows.row_partition(b, members, over)
        lhs = {"flow": flow}
        fee = _fee_of(b, name)
        priced = _priced_rows(over, fee)
        if priced.height > 0:
            # One column per coarse step only where the row is a coarse row (its step fully covered); the rows of a
            # partly covered step stay per solve step and get a column each.
            steps = (_coarse_flows.covered_steps(over, partition) if partition is not None and b.has_coarse_proc
                     else None)
            lhs.update([_fee_deviation(b, name, priced.select("g", "d", "t"), fee, steps=steps)])
        _coarse_flows.add_row_rule_cstr(
            b, name,
            over      = over,
            sense     = sense,
            lhs_terms = lhs,
            rhs_terms = {"cap":  cap},
            partition = partition,
        )


def objective_terms(b: _Build) -> "Expr | None":
    """The compliance fees of the flow-group limits."""
    if not b.flowgroup_fee_slacks:
        return None

    # ─── OBJ. ─── flow_group_fee ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # + Σ_{(g,tier,d)} vq_cumulative_flow_{above,below}[g,tier,d] · fee_{above_max,below_min}_cumulative_flow[g,d,tier]
    #                                         · H_row[g,d] · inflation_op[d] / period_share[d] · bw[d]
    # + Σ_{(g,tier,d,t)} vq_instant_flow_{above,below}[g,tier,d,t] · fee_{above_max,below_min}_instant_flow[g,d,(t),tier]
    #                                         · w_op[d,t]
    #   H_row = the hours of the cumulative row ({max,min}Cumulative_flow_period);  w_op = b.op_factor
    #   bw = pd_branch_weight[d], 1 where it has no row
    # The compliance fee [CUR/MWh] of each tier of the deviation.  A cumulative row's deviation [MW of average flow]
    # times its hours is the violation in MWh, weighted as an operating cost of the period (a rolling solve's roll
    # prices the violation projected for the period so far; the cost tables report the settled one).  An instant
    # row's deviation [MW] is priced in each step like an operating cost; a coarse row's level on every fine step.
    pieces = []
    for family, var in b.flowgroup_fee_slacks.items():
        fee = _fee_of(b, family)[0]
        if family in b.flowgroup_fee_hours:
            cells = var.frame.select("g", "d").unique(maintain_order=True)
            pieces.append(_priced_limits.fee_cost(var, fee, _cumulative_fee_weight(b, cells,
                                                                                   b.flowgroup_fee_hours[family])))
        else:
            pieces.append(_priced_limits.fee_cost(var, fee, b.op_factor))
    total = pieces[0]
    for piece in pieces[1:]:
        total = total + piece
    return total


def _cumulative_fee_weight(b: _Build, cells: pl.DataFrame, h_row: Param) -> Param:
    """``(g, d)`` weight of a cumulative row's fee: H_row[g,d] · inflation_op[d] · bw[d] / period_share[d] over the
    priced ``cells`` (:func:`_priced_limits.period_weight` gives inflation_op · bw)."""
    from flextool.engine.model.core._context import _check_covers_dt

    _check_covers_dt(b.d, "p_period_share", "flow-group compliance fees", positive=True)
    per = _priced_limits.period_weight(b, cells.select("d")).frame
    share = b.d.p_period_share.frame
    frame = join_aligned(cells, h_row.frame.select("g", "d", H="value"), on=["g", "d"], how="left")
    frame = join_aligned(frame, per.select("d", w="value"), on="d", how="left")
    frame = join_aligned(frame, share.select("d", ps="value"), on="d", how="left")
    return Param(("g", "d"), frame.select("g", "d", value=pl.col("H") * pl.col("w") / pl.col("ps")))
