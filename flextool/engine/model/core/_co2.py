"""CO2 emission caps per period and over all periods."""

import math
from collections.abc import Iterable
from typing import NamedTuple

import polars as pl
from polar_high import Sum, Where, Param
from flextool.engine.input._axis_enums import join_aligned
from flextool.engine.preprocess._step_relations import in_solve_order
from flextool.engine.preprocess._total_periods import stretch_shares
from flextool.engine.model._common import (
    _has_rows,
    _period_branch_pairs,
    branch_periods_inherit,
    d_period_path,
    net_flow,
    on_paths,
    path_rows,
    with_share_reached,
)
from flextool.engine.model._run_totals import RunTotal, branch_anchors, by_period, represented_weights, run_totals, total_rows
from flextool.engine.model.core._context import _Build
from flextool.engine.model.core._conversion import _eff_fuel_input, _startup_draw


def _with_rounding(limit: float, covered: float, rounding: float) -> float:
    """The right side *limit* of a cap: looser by *rounding* where it asks for removal beyond the tonnes *covered* by a fee
    ladder, but no looser than nothing left (-*covered*).

    *rounding*: the tonnes that the solvers' tolerance leaves open in what the limit is computed from, that is what was
    realized and the plan of the solve above (``_co2_accumulators.rounding_of``).  A roll that removes at full power, or that
    cannot remove, could not make up for them."""
    return min(limit + rounding, -covered) if limit < -covered else limit


def _used_tiers(above: "float | None", quantity: float, ladder: bool, part: float) -> float:
    """What the plan of the solve above has used of a fee's tiers, for a roll that reaches *part* of the time: a *ladder* (a fee
    with a limited tier) goes on at the tier where the plan ended.  *above*: the plan above the cap, *quantity*: all the
    tiers, both in the unit of the ladder.  0 with a constant fee: the rolls may emit the plan and pay for what is beyond."""
    return part * min(above or 0.0, quantity) if ladder else 0.0


def _co2_annual_cap_with_carry(d) -> Param:
    """co2_max_annual's remaining budget (Q22): allocated up to the end of this roll's horizon minus
    what earlier rolls already realized -- the commodity ladder's realized-based carried-budget pattern
    (#89/#143), reused here because, unmodified, ``co2_max_annual`` has the exact bug #38 names for
    ``co2_max_cumulative``: a period that straddles several overlapping rolling windows (e.g. a 30h window on
    a 6h jump) gets the FULL per-window cap again on every one of those rolls, since nothing carries
    what was already realized -- over-allowing roughly by the number of rolls touching the period.

    cap[g,d] = co2_max_annual[g,d]·f_d_k[d] − co2_cum_realized_tonnes[g,α(d)] / period_share[d]

    Under ``co2_max_nested_method`` *cap_from_upper_level* with a plan from the containing solve, the first term is
    Q_per[g,α(d)] / period_share[d] instead (``p_co2_plan_quota_annual``, tonnes: what was realized in the period before
    the upper solve, plus the upper solve's planned CO2 up to this roll's horizon end, plus its unused allowance spread by hours;
    ``solve._run_model._nested_co2``), less the tiers of a fee ladder that a plan above the cap has used (:func:`_used_tiers`).

    α(d) is the period label of a forecast branch period d (d itself otherwise): the realization solve carries
    the realized tonnes under the label, and share, f_d_k and the realized tonnes of a forecast come from α(d)
    unless it has its own row (``branch_periods_inherit``), so every forecast continues from its period's
    realized emissions.

    f_d_k[d] -- ``p_co2_f_d_k``, the raw ``solve_data/f_d_k.csv`` Param, 1.0 when it has no row for
    ``d`` or is absent entirely (the old, full-cap-every-roll behaviour) -- is the per-period "share of
    d's hours reached by the end of this roll's horizon": CUMULATIVE across rolls (folds a finished
    period in at 1.0, #143), unlike ``p_window_fraction`` (not used here), which only measures this roll's OWN window and is not safe to subtract a
    cross-roll realized carrier against (it can shrink roll-to-roll independent of what was realized,
    driving the remainder negative). Dividing the realized carrier by period_share clears the same
    /period_share the EQ's own LHS carries, so the row is, after that cancels, "this roll's own raw
    window emissions ≤ rate[g,d]·(hours reached so far) − realized tonnes" — feasible by construction for a
    hard cap: an earlier roll could only realize part of its own, smaller, earlier allocation.  With a compliance fee
    (``fee_above_co2_max_annual``) an earlier roll may have realized more than its allocation, so the remainder can be
    negative; the row's priced deviation keeps it feasible, and the realized excess stays in the carry (no
    forgiveness: the excess is paid once, at settlement, ``output/_co2_fee_settlement``).

    A remainder that asks for removal is looser by the rounding of the solvers (:func:`_with_rounding`).
    """
    def with_value(rows: pl.DataFrame, name: str, field: str) -> pl.DataFrame:
        """*rows* with the column *name*: the values of the ``(g, d)`` Param *field*, null where it has no row."""
        param = getattr(d, field, None)
        if param is None:
            return rows.with_columns(pl.lit(None, dtype=pl.Float64).alias(name))
        return rows.join(branch_periods_inherit(d, param.frame, ("g",)).rename({"value": name}), on=["g", "d"], how="left")

    keys = d.group_d_co2_capped.select("g", "d").unique()
    cap = with_share_reached(d, keys.join(d.p_co2_max_annual.frame.rename({"value": "cap"}), on=["g", "d"],
                                           how="left"))
    cap = cap.join(branch_periods_inherit(d, d.p_period_share.frame, ()).rename({"value": "share"}),
                   on="d", how="left")
    for name, field in (("realized", "p_co2_cum_realized_tonnes"), ("rounding", "p_co2_cum_rounding_tonnes"),
                        ("quota", "p_co2_plan_quota_annual"), ("above", "p_co2_plan_above_annual"),
                        ("plan_rounding", "p_co2_plan_rounding_annual")):
        cap = with_value(cap, name, field)
    # co2_max_nested_method cap_from_upper_level: the upper solve's plan replaces the hours share where it has a row
    # (solve._run_model._nested_co2).
    cap = cap.with_columns(value=pl.when(pl.col("quota").is_null()).then(pl.col("cap") * pl.col("fdk"))
                           .otherwise(pl.col("quota") / pl.col("share"))
                           - pl.col("realized").fill_null(0.0) / pl.col("share"))
    if (fee := getattr(d, "p_co2_fee_above_max_annual_quantity", None)) is not None:
        cap = join_aligned(cap, fee.frame.group_by("g", "d").agg(quantity=pl.col("value").sum(), ladder=pl.col("value").is_finite().any()),
                           on=["g", "d"], how="left").with_columns(pl.col("quantity").fill_null(0.0), pl.col("ladder").fill_null(False))
    else:
        cap = cap.with_columns(quantity=pl.lit(0.0), ladder=pl.lit(False))
    rounding = (pl.col("rounding").fill_null(0.0) + pl.col("plan_rounding").fill_null(0.0)) / pl.col("share")
    limits = [_with_rounding(value - _used_tiers(above, quantity, ladder, part), part * quantity if part > 0.0 else 0.0, off)
              for value, above, quantity, ladder, part, off in cap.select("value", "above", "quantity", "ladder", "fdk", rounding).iter_rows()]
    return Param(("g", "d"), cap.select("g", "d").with_columns(value=pl.Series(limits, dtype=pl.Float64)))


def _eq_co2_max_annual(b: _Build) -> None:
    """CO2 emission cap per period."""
    # A group whose co2_max_annual is inf in every period of the solve has no (g, d) left (_direct: an inf period
    # leaves group_d_co2_capped).
    if not b.has_co2_cap or not _has_rows(b.d.group_d_co2_capped):
        return
    m, d = b.m, b.d
    v_flow = b.v_flow

    # ─── EQ. ─── co2_max_annual ──────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{(p,s,k,c,g) ∈ flow_from_co2_capped, t}
    #     (net[p,s,k,d,t]·unitsize[p]·slope[p,d,t] + v_online[p,d,t]·section[p,d,t]·unitsize[p])
    #     · co2_content[c]·w[d,t]
    #   + Σ_{(p,s,k,c,g) ∈ flow_from_co2_capped_noEff, t} v_flow[p,s,k,d,t]·unitsize[p]·co2_content[c]·w[d,t]
    #   − Σ_{(p,s,k,c,g) ∈ flow_to_co2_capped, t} net[p,s,k,d,t]·unitsize[p]·co2_content[c]·w[d,t]
    #   + Σ_{(p,n,c,g) ∈ startup_from_co2_capped, t} v_startup[p,d,t]·startup_energy[p,n,d]·unitsize[p]
    #       · co2_content[c]·w[d,t]/step_duration[d,t]   (start-up energy: an event, no step_duration)
    #   ≤ co2_max_annual[g,d] · f_d_k[d]  −  co2_cum_realized_tonnes[g,α(d)] / period_share[d]
    #     (a right side that asks for removal, below −f_d_k[d] · Σ_tier quantity[g,d,tier], is looser by the rounding of the
    #      solvers, up to that value: _with_rounding, _co2_accumulators.rounding_of)
    #     (co2_max_nested_method cap_from_upper_level with a plan:  ≤ Q_per[g,α(d)] / period_share[d]
    #      −  f_d_k[d] · X[g,α(d)]  −  co2_cum_realized_tonnes[g,α(d)] / period_share[d];  X = 0 but with a fee ladder: the tonnes
    #      a year of U's plan above its own right side / f_d_k,U[d], at most Σ_tier quantity: the roll gets the rest of the ladder)
    #   − f_d_k[d] · Σ_tier vq_co2_max_annual[g,tier,d]   on the left, on the (g,d) with fee_above_co2_max_annual in d
    #   ∀ (g,d) ∈ group_d_co2_capped;   w = step_duration · timestep_weight / period_share
    #   net = v_flow − v_flow_back on the arc of a one-variable connection, v_flow on any other arc (_common.net_flow)
    #   Q_per[g,d] = R_U[g,d] + P_U[g,d](h) + M_per[g,d]·f_U[d](h): the tonnes realized in d before the containing
    #     solve U, plus U's cumulative planned tonnes of d, from its own first step of d, at
    #     this roll's horizon end h (linear by hours inside a U step), plus U's unused allowance
    #     M_per = max(0, RHS_U[g,d]·period_share_U[d] − P_U[g,d](end of d)) times the share of U's hours of d reached
    #   group_d_co2_capped = the capped groups × the periods of dt, without the (g,d) where co2_max_annual = inf
    #   (no cap in that period: no row and no carry)
    #   split realization roll (d_period_path): the row on a branch period p_f sums the cells d ∈ {p, p_f} (p its
    #   base period: the jump, then the tail), each at its own weight; no row on p
    #   f_d_k[d] = (realized hours of α(d) from earlier solves + this solve's hours of d) / complete hours of α(d)
    #     hours: step durations, weighted by unequal timeset_weights as the use on the left; they add up to the hours of d
    #     (+ the jump hours of p for a branch period d = p_f of a split realization roll: the path's hours)
    #   α(d) = the period label of a forecast branch period d, d itself otherwise; period_share, f_d_k and the
    #   realized carry of a forecast come from α(d) unless it has its own row: every forecast continues from
    #   its period's realized history (the realization solve's carry)
    # Caps the annualised CO2 emissions of a group in each period (tonnes per year): dividing by
    # period_share, the LHS is the emissions of the solve's own steps of d annualised over their hours.
    # The RHS (_co2_annual_cap_with_carry) is this period's remaining budget as of this roll: f_d_k[d]
    # (1 outside rolling / chained solves) is the cumulative share of d's hours reached by the end of
    # this roll's horizon, and the realized carrier (0 on the first solve of a chain) is what earlier
    # rolls / solves already emitted for this exact period, net of removal credits (#19) — never
    # negative by construction for a hard cap (#38, Q22; see the helper's own docstring; with a compliance fee a
    # realized overshoot can make it negative, and the priced deviation keeps the row feasible).  Emissions come from
    # the fuel that processes draw from the group's nodes when it carries a CO2-emitting commodity c,
    # measured as in co2_price_eff (_eff_fuel_input): on eff processes the output flow times slope plus,
    # for min_load_efficiency units (linear and integer v_online), the section fuel of the units online.
    # noEff processes take neither slope nor section (applying them would over-count).  The removal term
    # (#19, Q14) subtracts flows into the same group's node(s) — e.g. DAC/BECCS — unsplit, no slope, same
    # measure as flow_to_co2_priced; it only loosens the cap, but for a one-variable connection: the flow that
    # it takes from the node (net < 0) emits, and that alone keeps the row.
    # Path rows (split realization roll, d_period_path): the row of a branch period p_f sums the cells of its base
    # period p (the jump) and of p_f (the tail), each at its own w; p has no row.  f_d_k[p_f] counts the jump
    # hours, so the RHS is the path's budget.
    # A compliance fee makes the cap's above side priced (model/_priced_limits): the deviation is in tonnes per year
    # of the part of the period reached (the cap's unit, scaled by f_d_k like the cap), so a ladder's tiers are the
    # same rate in every roll; with the carry it is the projected excess of the period so far.
    lhs: dict = {}
    if b.has_co2_cap_eff:
        for key, term in _eff_fuel_input(b, d.flow_from_co2_capped):
            lhs[f"emissions_{key}"] = Sum(
                term
                * d.p_co2_content
                * d.p_step_duration * d.p_timestep_weight / d.p_period_share,
                over=("p", "source", "sink", "c", "t"),
            )
    if b.has_co2_cap_noEff:
        lhs["emissions_noEff"] = Sum(
            Where(v_flow * d.p_unitsize, d.flow_from_co2_capped_noEff)
            * d.p_co2_content
            * d.p_step_duration * d.p_timestep_weight / d.p_period_share,
            over=("p", "source", "sink", "c", "t"),
        )
    if _has_rows(getattr(d, "flow_to_co2_capped", None)):
        lhs["removal"] = -Sum(
            Where(net_flow(b, d.flow_to_co2_capped) * d.p_unitsize, d.flow_to_co2_capped)
            * d.p_co2_content
            * d.p_step_duration * d.p_timestep_weight / d.p_period_share,
            over=("p", "source", "sink", "c", "t"),
        )
    if b.has_startup_draw:
        for key, term in _startup_draw(b, getattr(d, "startup_from_co2_capped", None)):
            lhs[f"emissions_startup_{key}"] = Sum(
                term * d.p_co2_content * d.p_timestep_weight / d.p_period_share,
                over=("p", "n", "c", "t"),
            )
    over = d.group_d_co2_capped
    if (path := d_period_path(b, "co2_max_annual")) is not None:
        lhs = {key: on_paths(term, path) for key, term in lhs.items()}
        over = path_rows(over, path)
    if (fee := _co2_fee_term(b, "co2_max_annual", over)) is not None:
        lhs["fee_above"] = fee
    m.add_cstr(
        "co2_max_annual",
        over      = over,
        sense     = "<=",
        lhs_terms = lhs,
        rhs_terms = {"cap": _co2_annual_cap_with_carry(d)},
    )


class TotalLimits(NamedTuple):
    """The limits of ``co2_max_cumulative`` in a solve (:func:`co2_cumulative_limits`)."""

    right: dict[RunTotal, float]     # the right side of each row
    realized: dict[RunTotal, float]  # the same of the rows over the hours that the solve realizes itself, where it needs them
    spans: dict[str, tuple[str, ...]]    # per group the periods of the run up to its last total
    reached: dict[str, float]        # F per group: the part reached of the years of its span
    counted: dict[str, float]        # the periods of the solve whose emissions count, with their weight
    order: dict[str, list[str]]      # per group the periods of the run in the order of time


def _by_group(param: "Param | pl.DataFrame | None") -> dict[tuple[str, ...], dict[str, float]]:
    """``{(g,): {period: value}}`` of a ``(g, d)`` Param or frame."""
    out: dict[tuple[str, ...], dict[str, float]] = {}
    if param is not None:
        frame = param.frame if isinstance(param, Param) else param
        for g, p, value in frame.select(pl.col("g", "d").cast(pl.Utf8), "value").sort("g", "d").iter_rows():
            out.setdefault((g,), {})[p] = value
    return out


def falling_total(key: tuple[str, ...], before: tuple[str, float], after: tuple[str, float]) -> str:
    """The message of a cap that falls from one period to a later one."""
    return (f"group '{key[0]}', parameter 'co2_max_cumulative': the total falls from {before[1]:g} ({before[0]}) to {after[1]:g} "
            f"({after[0]}). A total per period counts from the start of the model to the end of that period, so it cannot "
            "fall. For a limit per year use co2_max_annual.")


def co2_totals(d) -> tuple[dict[tuple[str, ...], dict[str, float]], dict[str, list[str]]]:
    """``({(g,): {period: total up to its end}}, {g: the periods of the run in the order of time})``: the finite totals.  A
    forecast branch period has its period's total unless it has its own."""
    order: dict[str, list[str]] = {}
    for g, period in d.co2_period_order.select(pl.col("g", "d").cast(pl.Utf8)).iter_rows():
        order.setdefault(g, []).append(period)
    totals = {key: finite for key, given in _by_group(branch_periods_inherit(d, d.p_co2_max_cumulative.frame, ("g",))).items()
              if (finite := {p: q for p, q in given.items() if math.isfinite(q)})}
    return totals, order


def _groups_with_removal(d) -> set[str]:
    """The groups of ``co2_max_cumulative`` whose emissions can be negative: a flow into their commodity nodes (also the reverse
    flow of a one-variable connection), or a commodity with a negative ``co2_content``."""
    from flextool.engine.model.core._prepare import _two_way_one_var_arcs

    out = set() if d.flow_to_co2_capped_cumulative is None else set(d.flow_to_co2_capped_cumulative["g"].cast(pl.Utf8))
    two_way = _two_way_one_var_arcs(d)
    if two_way is not None and d.flow_from_co2_capped_cumulative is not None:
        out |= set(join_aligned(d.flow_from_co2_capped_cumulative, two_way, on=["p", "source", "sink"], how="semi")["g"].cast(pl.Utf8))
    negative = d.p_co2_content.frame.filter(pl.col("value") < 0.0) if d.p_co2_content is not None else None
    if negative is not None and negative.height:
        for flows in (d.flow_from_co2_capped_cumulative, d.flow_from_co2_capped_cumulative_noEff):
            if flows is not None:
                out |= set(join_aligned(flows, negative.select("c"), on="c", how="semi")["g"].cast(pl.Utf8))
    return out


def _own_steps(d, periods: Iterable[str]) -> tuple[pl.DataFrame, set[str], set[str]]:
    """The steps of *periods* that this solve realizes itself, in this roll or in another one, ``(d, t)``; the periods of the
    run that hold such steps, and those that hold others (``look_ahead_steps``)."""
    anchor = branch_anchors(d)
    steps = d.dt.select("d", "t").filter(pl.col("d").cast(pl.Utf8).is_in(sorted(periods))).with_columns(
        __d=pl.col("d").cast(pl.Utf8).replace(anchor), __t=pl.col("t").cast(pl.Utf8))
    if d.look_ahead_steps is None:
        return steps.select("d", "t"), set(steps["__d"]), set()
    ahead = d.look_ahead_steps.select(__d=pl.col("d").cast(pl.Utf8), __t=pl.col("t").cast(pl.Utf8))
    own, others = (steps.join(ahead, on=["__d", "__t"], how=how) for how in ("anti", "semi"))
    return own.select("d", "t"), set(own["__d"]), set(others["__d"])


def co2_cumulative_limits(d) -> TotalLimits:
    """What each ``co2_max_cumulative`` row of this solve allows (the EQ. headers of :func:`_eq_co2_max_cumulative`), in represented
    tonnes: the part of each total that belongs to the time reached, less what is realized.

    What other solves emitted is taken off down to *nothing left*: 0, or with a compliance fee whose ladder ends what the ladder
    covers.  Then the emissions of this solve's own earlier rolls are taken off in full: a roll may emit more than its part
    because it planned to remove CO2 in a later roll, and that roll must keep to the plan.  The part never shrinks for a roll
    that looks less far ahead than one of its solve before it.  Below a cap for net removal nothing left is the part of the cap.

    A solve does not count on removal that it does not realize itself: ``realized`` limits what it realizes, all its rolls
    together, to the same amount.  So what it leaves to the next solve is never less than 0, and nobody owes for another solve.

    A roll that follows the plan of the solve that contains it gets what that solve planned; below a plan above the cap, a fee
    ladder goes on at the tier where the plan ended.

    A carried row without a represented value (a carrier from outside the cascade without the column, or a period its
    realizing solve had no share for) raises."""
    totals, order = co2_totals(d)
    past, own = _by_group(d.p_co2_cum_realized_represented), _by_group(d.p_co2_own_realized_represented)
    if missing := [f"{key[0]},{p}" for key in totals for p, value in past.get(key, {}).items() if value is None]:
        raise ValueError(
            f"co2_max_cumulative: the realized CO2 carry has no years_represented / period_share weighted value for {missing}; "
            "the carried budget cannot be computed.  The carrier comes from the realizing solve's extraction "
            "(cumulative_co2 'represented' column).")
    counted = represented_weights(d, sorted(d.dt["d"].cast(pl.Utf8).unique()))
    share = {column: by_period(d, column) for column in ("furthest", "reached", "realized")}
    found, now, done = (run_totals(d, totals, order, counted, past, falling_total, reached) for reached in share.values())
    spans = {t.key[0]: max((u.periods for u in found if u.key == t.key), key=len) for t in found}
    reached = {g: stretch_shares([len(span) - 1], span, by_period(d, "years"), share["furthest"])[0] for g, span in spans.items()}
    counts = {t.key for t in found if t.counted}
    plan, plan_realized, above = map(_by_group, (d.p_co2_plan_quota_cumulative, d.p_co2_plan_quota_realized, d.p_co2_plan_above_cumulative))
    left_open, plan_rounding = _by_group(d.p_co2_cum_rounding_represented), _by_group(d.p_co2_plan_rounding_cumulative)
    fee = d.p_co2_fee_above_max_cumulative_quantity
    covered = {} if fee is None else dict(fee.frame.group_by(pl.col("g").cast(pl.Utf8)).agg(pl.col("value").sum()).iter_rows())
    ladders = set() if fee is None else set(fee.frame.filter(pl.col("value").is_finite())["g"].cast(pl.Utf8).to_list())
    # Tonnes that the fee ladder covers in this solve (inf: it has no end).
    covers = {g: reached[g] * quantity if reached[g] > 0.0 else 0.0 for g, quantity in covered.items() if g in reached}
    removes = _groups_with_removal(d)
    _steps, own_periods, ahead = _own_steps(d, counted)
    right: dict[RunTotal, float] = {}
    realized: dict[RunTotal, float] = {}
    for t, t_now, t_done in zip(found, now, done):
        g, used = t.key[0], past.get(t.key, {})
        planned = plan.get(t.key, {}).get(t.last)
        # With a fee, a total that was exceeded before this solve's periods sets which tier the next tonne falls on.
        if not (t.counted and (t.adds or planned is not None)
                or t.key in counts and g in covered and any(p in used for p in t.periods)):
            continue
        before, ladder = sum(used.get(p, 0.0) for p in t.periods), covers.get(g, 0.0)
        by_rolls = sum(own.get(t.key, {}).get(p, 0.0) for p in t.periods)
        rounding = (sum(left_open.get(t.key, {}).get(p, 0.0) for p in t.periods)
                    + plan_rounding.get(t.key, {}).get(t.last, 0.0))

        def at_least(limit: float, nothing: float) -> float:
            return _with_rounding(limit, ladder, rounding) if g in removes else max(limit, nothing)

        def limit_of_part(part: float) -> float:
            nothing = min(part, 0.0) - ladder
            return at_least(max(part - (before - by_rolls), nothing) - by_rolls, nothing)

        def limit_of_plan(planned: float) -> float:
            used_tiers = _used_tiers(above.get(t.key, {}).get(t.last), covered.get(g, 0.0), g in ladders, reached[g])
            return at_least(planned - used_tiers - before, -ladder)

        # A cap for net removal asks for more the further a solve looks: then the smallest share counts.
        part = max(t.allowed, t_now.allowed)
        right[t] = limit_of_part(part) if planned is None else limit_of_plan(planned)
        if g in removes and own_periods.intersection(t.periods) and ahead.intersection(t.periods):
            realized[t] = (limit_of_part(max(part, t_done.allowed)) if planned is None
                           else limit_of_plan(plan_realized[t.key][t.last]))
    return TotalLimits(right, realized, spans, reached, counted, order)


def _eq_co2_max_cumulative(b: _Build) -> None:
    """CO2 emission cap from the start of the run to the end of a period, one row per scenario path under recourse."""
    if not b.has_co2_cap_cumulative:
        return
    m, d = b.m, b.d
    v_flow = b.v_flow
    limits = co2_cumulative_limits(d)
    if not limits.right:
        return
    found = {t.key: sorted(limits.counted) for t in limits.right}
    of_group = {"g": d.group_co2_max_cumulative.schema["g"]}
    is_path, dims, cells, cap = total_rows(d, v_flow, of_group, limits.order, found, limits.right, every_path=True)

    # ─── EQ. ─── co2_max_cumulative[_path] ───────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{(p,s,k,c,g) ∈ flow_from_co2_capped_cumulative, d ≤ D (, d ∈ leaf), t}
    #     (net[p,s,k,d,t]·unitsize[p]·slope[p,d,t] + v_online[p,d,t]·section[p,d,t]·unitsize[p])
    #     · co2_content[c]·w_y[d,t]
    #   + Σ_{(p,s,k,c,g) ∈ flow_from_co2_capped_cumulative_noEff, d ≤ D (, d ∈ leaf), t}
    #     v_flow[p,s,k,d,t]·unitsize[p]·co2_content[c]·w_y[d,t]
    #   − Σ_{(p,s,k,c,g) ∈ flow_to_co2_capped_cumulative, d ≤ D (, d ∈ leaf), t} net[p,s,k,d,t]·unitsize[p]·co2_content[c]·w_y[d,t]
    #   + Σ_{(p,n,c,g) ∈ startup_from_co2_capped_cumulative, d ≤ D (, d ∈ leaf), t}
    #     v_startup[p,d,t]·startup_energy[p,n,d]·unitsize[p]·co2_content[c]·w_y[d,t]/step_duration[d,t]
    #   − F[g] · Σ_tier vq_co2_max_cumulative[_path][g,(leaf),tier]   with fee_above_co2_max_cumulative
    #   ≤ left[g,D] − Σ_{d ≤ D} R_own[g,d]
    #   ∀ (g,D) with a finite total Q[g,D] (co2_max_cumulative; one number stands at the last period of the run) after a period of
    #     this solve that counts (, leaf ∈ d_leaf when v_flow spans >1 leaf)
    #   net = v_flow − v_flow_back on the arc of a one-variable connection, v_flow on any other arc (_common.net_flow)
    #   w_y[d,t] = step_duration · timestep_weight / period_share[d] · years_represented[d] · weight[d]
    #   weight[d], reached[d], furthest[d] (run_periods; _period_reach.share_reached): weight 0, so no term, in a period that is
    #     finished or of which this solve holds realized hours again; reached the part of its hours that this solve and the
    #     earlier ones have reached; furthest: the largest reached of the rolls of this solve so far
    #   A[g,D_k] = Σ_{j ≤ k} (Q[g,D_j] − Q[g,D_{j−1}]) · F_j;  F_j = Σ_d years[d] · furthest[d] / Σ_d years[d] over the periods
    #     of the run after D_{j−1} up to D_j (1 when the years add up to 0);  F[g] the same over all of them up to the last D;
    #     for net removal (Q < 0) the larger of this and the same with reached[d]
    #   R[g,d] = realized tonnes of d from earlier rolls / solves · years_represented[d] / period_share[d], with the share and
    #     years of the solve that realized them (the w_y its own row gave them);  R_own: the part of this solve's own rolls
    #   left[g,D] = max(A[g,D] − Σ_{d ≤ D} (R − R_own)[g,d], N[g,D]);  N[g,D] = min(0, A[g,D]) − F[g] · Σ_tier quantity[g,tier]:
    #     nothing left (0 without a fee and with a cap ≥ 0; −inf with an unlimited last tier).  The right side is N where it is
    #     below it in a group that cannot remove CO2
    #   A right side that asks for removal (below −F[g] · Σ_tier quantity) is looser by the rounding of the solvers, up to that
    #     value:  Σ_{d ≤ D} tolerance · gross tonnes (emissions + removal) realized in d, and of the plan of U
    #     (_co2_accumulators.rounding_of)
    #   co2_max_nested_method cap_from_upper_level with a plan for every period of the solve:
    #     left − Σ R_own = Q_plan[g,D] − F[g] · X[g,D] − Σ R;  X = 0 but with a fee ladder: the tonnes of U's plan above its own right
    #     side / F_U, so the plan fills the tiers that it filled in U, and the roll gets the rest of the ladder, not all of it
    #   Q_plan[g,D] = R_U + Σ_{d ∈ U, d ≤ D} w_U[d]·P_U[g,d](h_d) + M[g,D]·G(h);  G(h) = Σ_d y_d·f_U[d](h_d) / Σ_d y_d
    #     over the planned periods of the containing solve U that count in its row (a period before the roll's periods: its plan
    #     end and f = 1; a later one: 0);  w_U = years_represented / period_share · weight of U;  M = max(0, U's right side −
    #     U's emissions up to D);  R_U the represented carry U's own row subtracted;  above E = R_U + max(U's right side,
    #     U's emissions up to D) (for net removal, E < R_U: R_U + G(h)·(E − R_U)) only as far as this solve itself removes that
    #     again by the end of its last hour (solve._run_model._nested_co2)
    # Caps the CO2 emissions of a group from the start of the model to the end of period D (tonnes): each period's
    # annualised emissions (as in co2_max_annual, section fuel included) times the years the period
    # represents, summed over the periods — the measure of the model CO2 output.  years_represented is not
    # discounted.  Every period of the run has a part of the cap, by the years it represents, whether or not this solve holds
    # it: a solve or a roll may use the part of the time reached so far, less what was really emitted (R, net of removal
    # credits, #19), so what is left unused moves on (#38).  A plan in hours that an earlier solve realized is never carried
    # out: neither its emissions nor its removal count.
    # Earlier solves emitted within their own part.  Where one looked further ahead and used more than the time reached
    # allows, nothing is left until the share catches up (N).  With removal a roll can emit more than its part, counting on a
    # removal in a later roll of the same solve; the later rolls stay bound to that (R_own).  With a compliance fee the priced
    # deviation covers what is realized above the cap; it stays in the row, so the next tonne falls on the right tier.
    # The removal term (#19, Q14) mirrors co2_max_annual's: flows into the same group's node(s), unsplit, no slope;
    # it only loosens the cap, but for what a one-variable connection takes from the node there.
    # A compliance fee makes the above side priced: one deviation per group (and path), in tonnes over the horizon (the
    # cap's unit), scaled by F like the cap.  It stands in the row of every total: the excess is the largest one, and a tonne
    # that was paid at one total is not paid again at the next.
    # _path (Q16, #52): under recourse one row per (g, D, leaf), over the leaf's own periods and the shared ones before
    # the reveal, each with the same remaining budget: the stochastic fan is parallel futures, not N consecutive years.
    share = d.p_period_share
    weight, anchor = by_period(d, "weight"), branch_anchors(d)
    part = {p: weight[anchor.get(p, p)] for p in limits.counted}
    if any(w != 1.0 for w in part.values()):
        period = pl.col("d").cast(pl.Utf8)
        share = Param(("d",), share.frame.filter(period.is_in(sorted(part))).with_columns(
            value=pl.col("value") / period.replace_strict(part, return_dtype=pl.Float64)))
    over = ("p", "source", "sink", "c", "d", "t")

    def emissions(cells: pl.DataFrame, step_weight: Param) -> dict:
        """The terms of the rows with the periods *cells* ``(*dims, d)`` over the steps of *step_weight* ``(d, t)``."""
        def counted(arcs: "pl.DataFrame | None") -> "pl.DataFrame | None":
            """``arcs`` (p, source, sink, c, g) on the periods that each row counts: (…, d_last, (leaf,) d)."""
            return None if arcs is None else arcs.join(cells, on="g", how="inner")

        lhs: dict = {}
        if b.has_co2_cap_cumulative_eff:
            for key, term in _eff_fuel_input(b, counted(d.flow_from_co2_capped_cumulative)):
                lhs[f"emissions_{key}"] = Sum(
                    term * d.p_co2_content * d.p_step_duration * step_weight / share * d.p_years_represented_d, over=over)
        if b.has_co2_cap_cumulative_noEff:
            lhs["emissions_noEff"] = Sum(
                Where(v_flow * d.p_unitsize, counted(d.flow_from_co2_capped_cumulative_noEff))
                * d.p_co2_content * d.p_step_duration * step_weight / share * d.p_years_represented_d, over=over)
        if _has_rows(getattr(d, "flow_to_co2_capped_cumulative", None)):
            lhs["removal"] = -Sum(
                Where(net_flow(b, d.flow_to_co2_capped_cumulative) * d.p_unitsize, counted(d.flow_to_co2_capped_cumulative))
                * d.p_co2_content * d.p_step_duration * step_weight / share * d.p_years_represented_d, over=over)
        if b.has_startup_draw:
            for key, term in _startup_draw(b, counted(getattr(d, "startup_from_co2_capped_cumulative", None))):
                lhs[f"emissions_startup_{key}"] = Sum(
                    term * d.p_co2_content * step_weight / share * d.p_years_represented_d, over=("p", "n", "c", "d", "t"))
        return lhs

    lhs = emissions(cells, d.p_timestep_weight)
    name = "co2_max_cumulative_path" if is_path else "co2_max_cumulative"
    lead = [c for c in dims if c != "d_last"]
    if (fee := _co2_fee_term(b, name, cap.select(lead).unique(maintain_order=True), limits=limits)) is not None:
        lhs["fee_above"] = fee * Param(dims, cap.select(*dims, value=pl.lit(1.0)))
    m.add_cstr(
        name,
        over      = cap.select(dims),
        sense     = "<=",
        lhs_terms = lhs,
        rhs_terms = {"cap": Param(dims, cap)},
    )
    if not limits.realized:
        return

    # ─── EQ. ─── co2_max_cumulative_realized[_path] ──────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # the left side of co2_max_cumulative[_path][g,D(,leaf)] over the steps (d,t) ∉ look_ahead_steps
    #   ≤ its right side, with the largest of the three shares A[g,D] in place of the first two
    #   ∀ (g,D) (, leaf) with a row of co2_max_cumulative[_path] where flows of g can remove CO2 and the periods up to D that count hold
    #     steps that this solve realizes itself (in this roll or in another one, or its realization solve does) and others
    #   co2_max_nested_method cap_from_upper_level with a plan:  the larger of Q_plan[g,D] and E, in place of Q_plan[g,D]
    # What a solve realizes stays within the cap that is left when it starts, net of the removal that it realizes itself.  A
    # removal that it only plans, in hours that another solve realizes, gives no room for emissions that are final: nobody
    # could make sure that it comes.  The planned hours may still use it for their own emissions.  So no solve leaves a debt
    # to a later one.  One solve over all periods, single or rolling, can emit early and remove later.
    steps, own_periods, _ahead = _own_steps(d, limits.counted)
    rows = pl.DataFrame({"g": [t.key[0] for t in limits.realized], "d_last": [t.last for t in limits.realized]}).unique().with_columns(
        pl.col("g").cast(cap.schema["g"]), pl.col("d_last").cast(cap.schema["d_last"]))
    _path, _dims, _cells, cap = total_rows(d, v_flow, of_group, limits.order, found, {**limits.right, **limits.realized}, every_path=True)
    cap = cap.join(rows, on=["g", "d_last"], how="semi")
    step_weight = Param(("d", "t"), join_aligned(d.p_timestep_weight.frame, steps, on=["d", "t"], how="semi"))
    lhs = emissions(cells.join(rows, on=["g", "d_last"], how="semi").join(steps.select("d").unique(), on="d", how="semi"), step_weight)
    if fee is not None:
        lhs["fee_above"] = fee * Param(dims, cap.select(*dims, value=pl.lit(1.0)))
    m.add_cstr(
        "co2_max_cumulative_realized_path" if is_path else "co2_max_cumulative_realized",
        over      = cap.select(dims),
        sense     = "<=",
        lhs_terms = lhs,
        rhs_terms = {"cap": Param(dims, cap)},
    )


# ---------------------------------------------------------------------------
# Compliance fees of the CO2 caps (priced limits)

#: ``row family -> FlexData fee field`` (``p_co2_fee_above_max_<cap>[_quantity]``, params/_co2_fees).
_FEE_FIELDS: dict[str, str] = {
    "co2_max_annual": "p_co2_fee_above_max_annual",
    "co2_max_cumulative": "p_co2_fee_above_max_cumulative",
    "co2_max_cumulative_path": "p_co2_fee_above_max_cumulative",
}


def _co2_fee_term(b: _Build, family: str, over: pl.DataFrame, *, limits: "TotalLimits | None" = None):
    """The left-side term ``− scale · Σ_tier vq`` of the rows ``over`` of ``family`` that have a compliance fee (scale:
    f_d_k[d] on a period row, F[g] on the rows of a total, *limits*); None without one.  The deviation variable
    (:func:`_priced_limits.add_deviation`), its fee and its objective weight are kept on ``b.co2_fee_slacks``."""
    from flextool.engine.model import _priced_limits

    d = b.d
    fee = getattr(d, _FEE_FIELDS[family], None)
    quantity = getattr(d, f"{_FEE_FIELDS[family]}_quantity", None)
    if fee is None or quantity is None:
        return None
    keys = ("g", "d") if family == "co2_max_annual" else ("g",)
    rows = over.filter(_priced_limits.priced(over.select(*keys), _priced_limits.fee_keys(quantity, keys)))
    if rows.height == 0:
        return None
    plan = _priced_limits.plan_sides(("above",), ("above",))
    assert plan.variables == ("above",) and plan.moved is None   # a priced hard side keeps the row's sense
    # ─── VAR. ─── vq_co2_max_annual ──────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # vq_co2_max_annual[g,tier,d] ∈ [0, quantity[g,d,tier]]
    #   ∀ (g,d) a row of co2_max_annual with fee_above_co2_max_annual in d, tier its fee's tiers (a constant or period
    #   fee: one unlimited tier "1"; quantity inf: no upper bound)
    # The annual CO2 emissions of the group above its cap, tCO2/a of the part of the period reached (f_d_k[d] of it
    # counts in the row), split into the tiers of the fee ladder.
    # ─── VAR. ─── vq_co2_max_cumulative, vq_co2_max_cumulative_path ──────────
    # vq_co2_max_cumulative[g,tier], vq_co2_max_cumulative_path[g,leaf,tier] ∈ [0, quantity[g,tier]]
    #   ∀ g (g, leaf) with a row of co2_max_cumulative[_path] and fee_above_co2_max_cumulative
    # The CO2 emissions above the cap, tCO2 of the whole horizon (F[g], the part of the years reached, of it counts in
    # the row); with a total per period the largest excess over any of them.
    if family == "co2_max_annual":
        rows = with_share_reached(d, rows.select("g", "d"))
        scale = Param(("g", "d"), rows.select("g", "d", value="fdk"))
        var = _priced_limits.add_deviation(b, "vq_co2_max_annual", rows.select("g", "d"), quantity)
        weight = _co2_annual_fee_weight(b, rows)
    else:
        rows = rows.with_columns(value=pl.col("g").cast(pl.Utf8).replace_strict(limits.reached, return_dtype=pl.Float64))
        scale = Param(("g",), rows.select("g", "value").unique())
        var = _priced_limits.add_deviation(b, f"vq_{family}", rows.drop("value"), quantity)
        weight = _co2_cumulative_fee_weight(b, rows, limits)
    b.co2_fee_slacks[family] = (var, fee, weight)
    return -(_priced_limits.deviation(var) * scale)


def _co2_annual_fee_weight(b: _Build, rows: pl.DataFrame) -> Param:
    """``(g, d)`` weight of a period row's fee: f_d_k[d] · inflation_op[d] · bw[d] (``rows``: g, d, fdk)."""
    from flextool.engine.model import _priced_limits

    per = _priced_limits.period_weight(b, rows.select("d")).frame
    frame = join_aligned(rows, per.select("d", w="value"), on="d", how="left")
    return Param(("g", "d"), frame.select("g", "d", value=pl.col("fdk") * pl.col("w")))


def _co2_cumulative_fee_weight(b: _Build, rows: pl.DataFrame, limits: TotalLimits) -> Param:
    """``(g[, leaf])`` weight of a total's fee on *rows* ``(g[, leaf], value)``, value = F[g]: F · P_row · Σ_{d∈D'}
    inflation_op[d] / Σ_{d∈D'} years_represented[d] (D = the periods with time steps up to the group's last total: the
    leaf's under recourse, else the solve's; D' = those of D with years, one period per period label; P_row = the smallest
    branch weight of D, the leaf's probability, 1 without recourse).  The excess over the horizon is spread over these periods
    by their represented years, each part discounted like an operating cost of its period."""
    d = b.d
    lead = [c for c in rows.columns if c != "value"]
    # The periods with time steps in the solve (a stochastic fan's period label has none: no emissions, weight 0).
    anchor = branch_anchors(d)
    stepped = d.p_step_duration.frame.select("d").unique()
    before_end = [(g, p) for g, span in limits.spans.items() for p in stepped["d"].cast(pl.Utf8).to_list()
                  if anchor.get(p, p) in span]
    ends = pl.DataFrame(before_end, schema={"g": pl.Utf8, "d": pl.Utf8}, orient="row").with_columns(
        pl.col("g").cast(rows.schema["g"]), pl.col("d").cast(stepped.schema["d"]))
    periods = rows.join(ends, on="g", how="inner")
    if "leaf" in lead:
        periods = join_aligned(periods, d.d_leaf.select("d", "leaf").unique(), on=["d", "leaf"], how="semi")
    if d.p_inflation_op is None:
        raise ValueError("priced limits: a cumulative CO2 cap fee needs p_inflation_op")
    frame = join_aligned(periods, d.p_inflation_op.frame.select("d", infl="value"), on="d", how="left")
    missing = frame.filter(pl.col("infl").is_null())
    if missing.height > 0:
        raise ValueError("priced limits: no inflation_op for period(s) "
                         f"{sorted(missing.get_column('d').cast(pl.Utf8).unique().to_list())} of a cumulative CO2 cap fee")
    bw = getattr(d, "pd_branch_weight", None)
    if bw is not None:
        frame = join_aligned(frame, bw.frame.select("d", bw="value"), on="d", how="left")
        frame = frame.with_columns(pl.col("bw").fill_null(1.0))
    else:
        frame = frame.with_columns(bw=pl.lit(1.0))
    years = getattr(d, "p_years_represented_d", None)
    if years is not None:
        frame = join_aligned(frame, years.frame.select("d", y="value"), on="d", how="left")
        frame = frame.with_columns(pl.col("y").fill_null(1.0))
    else:
        frame = frame.with_columns(y=pl.lit(1.0))
    # Each calendar period once: a split realization roll's base period (the jump) and its branch period (the tail)
    # are one period of the leaf, whose LHS counts its represented years once.  The first of them in solve order
    # (the base period) gives infl and y; a branch period reads its anchor's years and factors, so they are equal.
    pairs = _period_branch_pairs(d)
    label = pl.col("d").cast(pl.Utf8)
    if pairs is not None:
        label = label.replace_strict(dict(zip(pairs["br"].to_list(), pairs["anchor"].to_list())), default=label)
    frame = frame.with_columns(label.alias("__label"))
    prob = frame.group_by(*lead).agg(pl.col("bw").min().alias("p"))
    # A period of 0 years has inflation_op 1 (its costs count once) but no part of the excess.
    per_row = (in_solve_order(frame.filter(pl.col("y") > 0.0), d.dt, by=(*lead, "__label"))
               .unique(subset=[*lead, "__label"], keep="first", maintain_order=True)
               .group_by(*lead, maintain_order=True).agg(pl.col("infl").sum(), pl.col("y").sum()))
    per_row = join_aligned(per_row, prob, on=lead, how="left")
    per_row = join_aligned(per_row, rows, on=lead, how="left")
    return Param(tuple(lead), per_row.select(*lead, value=pl.col("value") * pl.col("p") * pl.col("infl") / pl.col("y")))


def objective_terms(b: _Build):
    """The compliance fees of the CO2 caps."""
    if not b.co2_fee_slacks:
        return None
    from flextool.engine.model import _priced_limits

    # ─── OBJ. ─── co2_fee ────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # + Σ_{(g,tier,d)} vq_co2_max_annual[g,tier,d] · fee_above_co2_max_annual[g,d,tier] · f_d_k[d] · inflation_op[d]
    #                                                                                  · bw[d]
    # + Σ_{(g,(leaf),tier)} vq_co2_max_cumulative[_path][g,(leaf),tier] · fee_above_co2_max_cumulative[g,tier]
    #       · F · P_row · Σ_{d∈D'} inflation_op[d] / Σ_{d∈D'} years_represented[d]
    #   F = F[g], the part of the years up to the group's last total that is reached;  D = the periods up to it with time
    #   steps (the leaf's under recourse, else the solve's); D' = those of D with years_represented > 0, one per period label
    #   (a split realization roll's jump p and tail p_f are one);
    #   P_row = min_{d∈D} bw[d] (the leaf's probability);  bw = pd_branch_weight[d], 1 where it has no row
    # The compliance fee [CUR/tCO2] of each tier of the excess.  A period row's excess [tCO2/a of the part reached]
    # times f_d_k is the annual excess so far, priced as a year's cost of the period discounted like operations (a
    # rolling solve's roll prices the excess projected for the period so far; the cost tables report the settled
    # one).  A total row's excess [tCO2 over the horizon] is spread over its periods by their represented years.
    pieces = [_priced_limits.fee_cost(var, fee, weight) for var, fee, weight in b.co2_fee_slacks.values()]
    total = pieces[0]
    for piece in pieces[1:]:
        total = total + piece
    return total
