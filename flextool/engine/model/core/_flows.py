"""Capacity limits on process flows (maxFlow, maxOutputSum) and the maxFlow capacity terms."""

import polars as pl
from polar_high import Sum, Where, Param
from flextool.engine.model import _coarse_flows
from flextool.engine.model import _fixed_shares
from flextool.engine.model import _online
from flextool.engine.model._common import _availability_factor, _has_rows, _indirect_sum_arcs, _utf8_keys, _var_view
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model.core._context import _Build


def _arcs_semi(frame: pl.DataFrame, arcs: pl.DataFrame) -> pl.DataFrame:
    """Rows of ``frame`` whose ``(p, source, sink)`` is in ``arcs`` (Utf8 keys; ``frame``'s columns kept)."""
    keys = ["p", "source", "sink"]
    return (_utf8_keys(frame.lazy(), keys)
            .join(_utf8_keys(arcs.lazy().select(keys), keys).select([f"_{k}" for k in keys]).unique(),
                  on=[f"_{k}" for k in keys], how="semi")
            .select(frame.columns).collect())


def _without_no_limit_rows(over: pl.DataFrame, rhs: "Param | None") -> pl.DataFrame:
    """``over`` without the rows whose ``rhs`` is +inf: a capacity of inf is no limit, so such a row is left
    out (the Benders splitter gives a cross-region half-flow an inf capacity; the master holds the real one).
    Keys are matched as Utf8 on the dims ``rhs`` and ``over`` share; ``over`` comes back unchanged (same object)
    when ``rhs`` has no inf value."""
    if rhs is None or over.height == 0:
        return over
    inf = rhs.frame.filter(pl.col("value") == float("inf"))
    if inf.height == 0:
        return over
    keys = [k for k in rhs.dims if k in over.columns]
    return (_utf8_keys(over.lazy(), keys)
            .join(_utf8_keys(inf.lazy().select(keys), keys).select([f"_{k}" for k in keys]).unique(),
                  on=[f"_{k}" for k in keys], how="anti")
            .select(over.columns).collect())


def _combined_limit_arcs(b: _Build, over: pl.DataFrame) -> pl.DataFrame | None:
    """The rows of *over* (maxFlow's) on the charge arcs of the ``combined_limit`` connections of built-in storages
    (``storage_combined_limit``): the arc of each such connection into its own storage's state node
    (``storage_state_node``); None without."""
    combined = getattr(b.d, "storage_combined_limit", None)
    state = getattr(b.d, "storage_state_node", None)
    if not _has_rows(combined) or not _has_rows(state) or over.height == 0:
        return None
    pairs = (combined.select(pl.col("storage").cast(pl.Utf8), pl.col("p").cast(pl.Utf8).alias("__p"))
             .join(state.select(pl.col("storage").cast(pl.Utf8), pl.col("n").cast(pl.Utf8).alias("__k")),
                   on="storage", how="inner").select("__p", "__k").unique())
    rows = (over.with_columns(pl.col("p").cast(pl.Utf8).alias("__p"), pl.col("sink").cast(pl.Utf8).alias("__k"))
            .join(pairs, on=["__p", "__k"], how="semi").drop("__p", "__k"))
    return rows if rows.height > 0 else None


def _eq_max_flow(b: _Build) -> None:
    """Capacity limits on process flows."""
    if not b.has_proc:
        return
    d = b.d
    pss_dt = b.pss_dt
    invest_mult = (_invest_capacity_multiplier(pss_dt, b.flow_cap_mult, b.invest_procs)
                   if b.invest_procs is not None else None)

    def _scaled(term):
        return term * invest_mult if invest_mult is not None else term

    # ─── EQ. ─── maxFlow ─────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_flow[p,s,k,d,t] + Σ_r v_reserve_up[p,r,k,d,t] + Σ_r v_reserve_down[p,r,s,d,t] · φ[p,s,k,d,t]
    #   − M·invested[p,d]
    #   + M·retired[p,d]
    #   ≤ M · existing_count[p,d]
    #   ∀ (p,s,k,d,t) ∈ pss_dt, (p,s,k) ∉ flow_bound_arcs or (p,s,k) ∈ reserve_down_input_arcs
    #   M = max_share_of_capacity[p,s,k] · availability[p,d,t] on capped / uncapped arcs
    #   φ = 1 where v_flow is the input (k = p), 1/slope[p,d,t] on a direct unit's input→output arc
    #       (s ≠ p ≠ k); both reserve terms only for units (connections: connection_reserve_*, _reserve)
    # Caps every flow by the built capacity of its process (units of unitsize).
    # The arcs with a fixed_flow_share D: one row, at the node k* with the largest share, divided by it (_fixed_shares.limits_at_one_node):
    #   v_flow[p,s,k*,d,t] / D[k*] + reserves / D[k*]  ≤  M / D[k*] · (existing_count + invested − retired),   M / D[k*] = the limit of the sum
    #   and one at another node with a reserve that k* does not hold.  So in maxFlow_negCap, _online, _ramp, _profiles, _unit_floors and _conversion.
    # existing_count[p,d] = existing_mw[p,d] / unitsize[p]: existing_mw from the cohorts (engine.md "Capacity
    # symbols": the existing cohort with the user's existing of d, the investments earlier solves realized, minus
    # their carried retirements).
    # On indirect-unit input arcs M = input_share_max · full-load input · a, a = x(availability) =
    # (slope·W(a₀) + section)/(slope·W(1) + section) (a₀ = availability, W(y) the output-side fuel width
    # filled to y, section only for a unit with an online variable); a ≥ availability (never tighter than
    # the physical derated input), = availability when every output shares one conversion_flow_coeff (#102).
    # Uncapped arcs (conversion_flow_coeff = 0) have M = 1 and RHS = p_flow_upper.  Input arcs of units
    # without invest/divest are bounded on v_flow instead (flow_bound_arcs).  The reserve terms are the
    # reserve that raises the flow: upward reserve held at the sink, and
    # downward reserve held at the source of a unit (it consumes more),
    # converted to the arc's flow.  A bound input arc gets this row as well
    # when it carries such a reserve (its v_flow bound stays, redundant).
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    # A row whose RHS is inf (existing capacity inf: no limit; the Benders splitter's cross-region half-flows)
    #   is left out, here and in maxFlow_back.
    lhs: dict = {"flow": b.v_flow}
    if b.reserve_up_to_sink_units is not None:
        lhs["reserve_up"] = b.reserve_up_to_sink_units
    lhs.update(b.reserve_down_at_source)
    if b.cap.retired_p is not None:
        lhs["divest"] = _scaled(b.cap.retired_p)
    if b.cap.invested_p is not None:
        lhs["invest_neg"] = -_scaled(b.cap.invested_p)
    over = (pss_dt.join(b.flow_bound_arcs, on=["p", "source", "sink"], how="anti")
            if b.flow_bound_arcs is not None else pss_dt)
    if b.flow_bound_arcs is not None and b.reserve_down_input_arcs is not None:
        bound_with_reserve = _arcs_semi(b.flow_bound_arcs, b.reserve_down_input_arcs)
        if bound_with_reserve.height > 0:
            over = pl.concat([over, _arcs_semi(pss_dt, bound_with_reserve)])
    over = _without_no_limit_rows(over, b.flow_upper_rhs)
    if over.height > 0:
        rows, flow_and_capacity, upper = _fixed_shares.limits_at_one_node(b, over, lhs, {"upper": b.flow_upper_rhs})
        _coarse_flows.add_cstr(b, "maxFlow", over=rows, sense="<=", lhs_terms=flow_and_capacity, rhs_terms=upper)

    # ─── EQ. ─── combinedFlowLimit ───────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_flow[p,s,k,d,t] + v_flow[p,k,s,d,t]
    #   − M·invested[p,d] + M·retired[p,d]  ≤  M · existing_count[p,d]
    #   ∀ (p,s,k,d,t) ∈ pss_dt, (S,p) ∈ storage_combined_limit, (S,k) ∈ storage_state_node (the charge arc)
    #   M, invested, retired, existing_count as in maxFlow
    # A built-in storage with storage_method round_trip_combined_limit: charge (measured into the storage) plus
    # discharge (measured at the node) share the flow capacity, so the storage cannot charge and discharge at once
    # at full power to burn energy through its losses.  The arcs' own maxFlow rows stay (implied).
    combined = _combined_limit_arcs(b, over)
    if combined is not None:
        reverse = _var_view(b.v_flow, "__reverse", {"source": "sink", "sink": "source"})
        lhs_c: dict = {"flow": b.v_flow, "flow_reverse": reverse}
        for key in ("divest", "invest_neg"):
            if key in lhs:
                lhs_c[key] = lhs[key]
        _coarse_flows.add_cstr(
            b, "combinedFlowLimit",
            over      = combined,
            sense     = "<=",
            lhs_terms = lhs_c,
            rhs_terms = {"upper": b.flow_upper_rhs},
        )

    # ─── EQ. ─── maxFlow_negCap ──────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # (maxFlow LHS)  ≥  M · existing_count[p,d]
    #   ∀ (p,s,k,d,t) ∈ pss_dt, (p,d) ∈ pd_neg_cap
    # Negative-capacity processes (unitsize < 0 and existing < 0): dividing
    # v_flow·unitsize ≤ capacity by the negative unitsize flips the sense, so
    # the capacity becomes a minimum output.  maxFlow keeps the ≤ side.
    pd_neg_cap = getattr(d, "pd_neg_cap", None)
    if _has_rows(pd_neg_cap):
        neg_over = pss_dt.join(pd_neg_cap, on=("p", "d"), how="inner")
        if neg_over.height > 0:
            neg_over, neg_lhs, upper = _fixed_shares.limits_at_one_node(b, neg_over, lhs, {"upper": b.flow_upper_rhs})
            _coarse_flows.add_cstr(b, "maxFlow_negCap", over=neg_over, sense=">=", lhs_terms=neg_lhs, rhs_terms=upper)

    # ─── EQ. ─── maxFlow_back ────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_flow_back[p,s,k,d,t] − M·Σ v_invest_p[p,d′] + M·Σ v_divest_p[p,d′]
    #   ≤ M · existing_count[p,d]
    #   ∀ (p,s,k,d,t) ∈ pss_dt, (p,s,k) ∈ twoway1var_arcs
    # Caps the reverse flow of two-way one-variable arcs by the same built
    # capacity, so |v_flow − v_flow_back| ≤ capacity.  No reserve term.
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    if b.v_flow_back is not None and b.twoway1var_arcs is not None:
        back_over = _without_no_limit_rows(
            pss_dt.join(b.twoway1var_arcs, on=("p", "source", "sink"), how="inner"), b.flow_upper_rhs)
        if back_over.height > 0:
            back_lhs: dict = {"flow_back": b.v_flow_back}
            back_lhs.update({k: lhs[k] for k in ("invest_neg", "divest") if k in lhs})
            _coarse_flows.add_cstr(
                b, "maxFlow_back",
                over      = back_over,
                sense     = "<=",
                lhs_terms = back_lhs,
                rhs_terms = {"upper": b.flow_upper_rhs},
            )


def _eq_max_output_sum(b: _Build) -> None:
    """Output-sum capacity limit of indirect (multi-flow) units."""
    if not b.has_proc or b.pss_dt.height == 0:
        return
    d = b.d
    flow_upper_existing = getattr(d, "p_flow_upper_existing", None)
    if flow_upper_existing is None:
        return
    arcs = _indirect_sum_arcs(d)
    if arcs is None:
        return

    # ─── EQ. ─── maxOutputSum / maxOutputSum_negCap ──────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_k v_flow[p,p,k,d,t] + Σ_k Σ_r v_reserve_up[p,r,k,d,t]
    #   − av·Σ v_invest_p[p,d′] + av·Σ v_divest_p[p,d′]
    #   ≤ av · existing_count[p,d]
    #   ∀ p ∈ process_indirect with an output arc k, (d,t);   av = availability[p,d,t]
    # The capacity of an indirect (multi-flow) unit is the maximum sum of its
    # outputs; maxFlow caps each output arc alone.  max_share_of_capacity is not
    # applied.  Negative-capacity (p,d) rows get only the ≥ twin
    # maxOutputSum_negCap: with both, a k-output unit would need Σ out = c
    # while maxFlow pins every arc to c.
    # existing_count[p,d] is the value maxFlow's output arcs of p carry
    # (all equal; max collapses them); a unit without an existing row gets 0.
    # Availability defaults to 1.0 for processes without availability data.
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    over = (b.pss_dt.join(arcs, on=["p", "source", "sink"], how="semi")
            .select("p", "d", "t")
            .unique(maintain_order=True))
    if over.height == 0:
        return

    lhs: dict = {"flow": Sum(Where(b.v_flow, arcs), over=("source", "sink"))}
    if b.reserve_up_sink_parts is not None:
        reserve_at_sink, up_sink = b.reserve_up_sink_parts
        up_sink = up_sink.join(arcs.select("p", "sink").unique(), on=["p", "sink"], how="semi")
        if up_sink.height > 0:
            lhs["reserve_up"] = Sum(Where(reserve_at_sink, up_sink), over=("r", "ud", "sink"))
    avail = _availability_factor(d, over) if d.p_process_availability is not None else None
    if b.cap.invested_p is not None:
        lhs["invest_neg"] = -(b.cap.invested_p * avail if avail is not None
                              else b.cap.invested_p)
    if b.cap.retired_p is not None:
        lhs["divest"] = (b.cap.retired_p * avail if avail is not None
                         else b.cap.retired_p)

    existing = (flow_upper_existing.frame
                .join(arcs, on=["p", "source", "sink"], how="semi")
                .group_by("p", "d")
                .agg(pl.col("value").max().alias("__ex")))
    rhs_lf = (over.lazy()
              .join(existing.lazy(), on=["p", "d"], how="left")
              .with_columns(pl.col("__ex").fill_null(0.0)))
    if d.p_process_availability is not None:
        avail_lf = promote_param_to_dt(d.p_process_availability, d.dt)
        rhs_lf = (rhs_lf
                  .join(avail_lf, on=["p", "d", "t"], how="left", suffix="__a")
                  .with_columns(pl.col("value").fill_null(1.0).alias("__av")))
    else:
        rhs_lf = rhs_lf.with_columns(pl.lit(1.0).alias("__av"))
    rhs = Param(("p", "d", "t"),
                rhs_lf.select("p", "d", "t", value=pl.col("__ex") * pl.col("__av")).collect())

    pd_neg_cap = getattr(d, "pd_neg_cap", None)
    if _has_rows(pd_neg_cap):
        neg_over = over.join(pd_neg_cap.select("p", "d"), on=["p", "d"], how="semi")
        pos_over = over.join(pd_neg_cap.select("p", "d"), on=["p", "d"], how="anti")
    else:
        neg_over = over.head(0)
        pos_over = over
    if pos_over.height > 0:
        _coarse_flows.add_cstr(
            b, "maxOutputSum",
            over      = pos_over,
            sense     = "<=",
            lhs_terms = lhs,
            rhs_terms = {"upper": rhs},
        )
    if neg_over.height > 0:
        _coarse_flows.add_cstr(
            b, "maxOutputSum_negCap",
            over      = neg_over,
            sense     = ">=",
            lhs_terms = lhs,
            rhs_terms = {"upper": rhs},
        )


def _eq_fixed_flow_share(b: _Build) -> None:
    """Flows of a unit that keep fixed shares of their sum (``fixed_flow_share``)."""
    shares = getattr(b.d, "p_arc_fixed_flow_share", None)
    if not b.has_proc or shares is None:
        return
    # ─── EQ. ─── fixed_flow_share ────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # (D[a*] / D[a]) · v_flow[a,d,t] − v_flow[a*,d,t]  =  0      D[a] > 0
    #                  v_flow[a,d,t]                   =  0      D[a] = 0
    #   ∀ arc a = (p,source,sink) ≠ a* with a share D, (d,t) ∈ dt
    #   a*: the arc with the largest share of the same side of p, the outputs (source = p) or the inputs (sink = p); the first
    #   by node name of equal ones
    # The flows of a unit with a fixed_flow_share keep their shares of the sum of these flows; its other flows are free beside
    # them.  Outputs and inputs have shares of their own.  The rows are homogeneous, so they hold for any capacity, with units
    # online, delays and efficiency curves, and in every solve; the factor is at least 1, so small_number_threshold drops none.
    keys = ["p", "source", "sink"]
    arcs = _arcs_semi(shares.frame, b.d.process_source_sink)
    first = (arcs.with_columns(__out=pl.col("source").cast(pl.Utf8) == pl.col("p").cast(pl.Utf8))
             .sort("value", *keys, descending=[True, False, False, False])
             .with_columns(__of=pl.struct(keys).first().over("p", "__out"), __most=pl.col("value").first().over("p", "__out")))
    rows = first.filter(pl.struct(keys) != pl.col("__of")).sort(keys)
    if rows.height == 0:
        return
    factor = pl.when(pl.col("value") > 0.0).then(pl.col("__most") / pl.col("value")).otherwise(1.0)
    lhs: dict = {"flow": b.v_flow * Param(tuple(keys), rows.select(*keys, value=factor))}
    tied = rows.filter(pl.col("value") > 0.0)
    if tied.height > 0:
        ends = {"source": "source_largest", "sink": "sink_largest"}
        minus = tied.select(*keys, *(pl.col("__of").struct.field(c).alias(name) for c, name in ends.items()), value=pl.lit(-1.0))
        lhs["largest"] = Sum(_var_view(b.v_flow, "", ends) * Param((*keys, *ends.values()), minus), over=tuple(ends.values()))
    _coarse_flows.add_cstr(b, "fixed_flow_share", over=rows.select(keys).join(b.d.dt.select("d", "t"), how="cross"), sense="==",
                           lhs_terms=lhs, rhs_terms={"zero": 0.0})


def _eq_flow_fix(b: _Build) -> None:
    """The flows a roll of a market stage holds (``p_fix_flow``), each with its last-resort slack."""
    # ─── EQ. ─── flow_fix_eq ─────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_flow[p,s,k,d,t] − v_flow_back[p,s,k,d,t] + sign(F)·vq_flow_fix[p,s,k,d,t] = F[p,s,k,d,t] / unitsize[p]
    #   ∀ (p,s,k,d,t) ∈ pss_dt with a p_fix_flow value F (MW; a coarse process: the first fine step of each coarse
    #   step)
    # v_flow_back only on the 2-way 1-variable arcs (twoway1var_arcs): their signed flow is fixed; vq_flow_fix only
    # where F ≠ 0 and the node the arc feeds has a penalty on that side (VAR. vq_flow_fix).
    # In a roll of a market stage, holds the flows (MW) an earlier planning roll of its design fixed for this step
    # (solve._fix_ledger: the arcs into a node of the units and connections its fixes select — a unit's outputs, every
    # arc of a connection — or a unit's arcs from a node when it has no output; the duration-weighted mean of the
    # fixed flows over the step).  Only declared v_flow cells are fixed.  A coarse process keeps the solve's step
    # where its fix covers part of a coarse step or changes within it (flex_data.coarse_pin_varies), so one row per
    # coarse step holds.  Before the build each fix is lowered to what the roll's own data allow (capacity ×
    # availability, profile limits, an indirect unit's output sum, the capacity of the fixed units online after min
    # load and per-output floors, a storage's level followed forward from its realized start; flex_data._fix_caps,
    # flex_data._fix_storage) and released below a lower-limit or fixed profile or where a storage cannot follow
    # its fixes.  What those rules do not see (user constraints, flow-group limits, connection couplings, storage
    # end rows) the slack takes: it can only bring the flow from the fix towards 0, never past it or across 0.
    # The outputs with a fixed_flow_share have one row and one slack, at the node k* with the largest share, divided by it
    #   (_fixed_shares.limits_at_one_node): the flows that a solve found keep the shares only within its tolerance, so a second
    #   equality could ask for another sum.
    d = b.d
    fix = getattr(d, "p_fix_flow", None)
    if not b.has_proc or fix is None or fix.frame.height == 0:
        return
    keys = ["p", "source", "sink", "d", "t"]
    fixed = fix.frame.select(*(pl.col(k).cast(pl.Utf8).alias(f"_{k}") for k in keys),
                             pl.col("value").cast(pl.Float64).alias("__mw"))
    unitsize = d.p_unitsize.frame.select(pl.col("p").cast(pl.Utf8).alias("_p"),
                                         pl.col("value").cast(pl.Float64).alias("__us"))
    rows = (_utf8_keys(_coarse_flows.domain(b, b.pss_dt.select(keys)).lazy(), keys)
            .join(fixed.lazy(), on=[f"_{k}" for k in keys], how="inner")
            .join(unitsize.lazy(), on="_p", how="left")
            .select(*keys, (pl.col("__mw") / pl.col("__us").fill_null(1.0)).alias("value"))
            .collect())
    if rows.height == 0:
        return
    over = rows.select(keys)
    lhs: dict = {"flow": Where(b.v_flow, over)}
    if b.v_flow_back is not None and b.twoway1var_arcs is not None:
        back = over.join(b.twoway1var_arcs, on=("p", "source", "sink"), how="semi")
        if back.height > 0:
            lhs["flow_back_neg"] = -Where(b.v_flow_back, back)
    one_row = _fixed_shares.limits_at_one_node(b, over)[0]
    lhs.update(_flow_fix_slack(b, rows if one_row is over else rows.join(one_row, on=keys, how="semi", maintain_order="left")))
    over, lhs, target = _fixed_shares.limits_at_one_node(b, over, lhs, {"target": Param(tuple(keys), rows)})
    b.m.add_cstr("flow_fix_eq", over=over, sense="==", lhs_terms=lhs, rhs_terms=target)


def flow_fix_penalty(d, rows: pl.DataFrame) -> pl.DataFrame:
    """``(p, source, sink, d, t, value, __price)`` of the cells of ``rows`` (``flow_fix_eq`` cells, ``value`` the fix in
    unitsize units) that get a slack (VAR. vq_flow_fix): ``__price`` = penalty_σ[n,d,t] · unitsize[p] of the node n and
    side σ the fixed arc feeds (OBJ. flow_fix_slack).  The model and the cost report (``engine.output.
    _market_report``) price the slack with it.  Of an output with a ``fixed_flow_share`` Σ over the nodes of the split of
    their price × (share there / share at n): the slack lowers all of them."""
    keys = ["p", "source", "sink", "d", "t"]
    slack = rows.filter(pl.col("value").abs() > 1e-12)
    empty = slack.head(0).with_columns(__price=pl.lit(None, pl.Float64))
    if slack.height == 0:
        return empty
    # The node the fixed arc feeds and the penalty side: the sink of an arc into a node (up: less flow there is a
    # shortfall), the source of a negative fix (a 2-way flow from the sink); a unit with no output (k = p) takes from
    # s: down (less taken is a surplus there).
    feed = slack.with_columns(
        pl.when(pl.col("sink").cast(pl.Utf8) == pl.col("p").cast(pl.Utf8)).then(pl.col("source").cast(pl.Utf8))
        .when(pl.col("value") < 0.0).then(pl.col("source").cast(pl.Utf8))
        .otherwise(pl.col("sink").cast(pl.Utf8)).alias("__n"),
        pl.when(pl.col("sink").cast(pl.Utf8) == pl.col("p").cast(pl.Utf8)).then(pl.lit("down"))
        .otherwise(pl.lit("up")).alias("__side"))
    split = getattr(d, "p_arc_fixed_flow_share", None) is not None
    if split:
        outputs = pl.col("source").cast(pl.Utf8) == pl.col("p").cast(pl.Utf8)
        named = feed.with_columns(__p=pl.col("p"), p=pl.col("p").cast(pl.Utf8))
        feed = pl.concat([_fixed_shares.at_all_nodes(d, named.filter(outputs), "__n", "output"), named.filter(~outputs).with_columns(__weight=pl.lit(1.0))])
        feed = feed.with_columns(p=pl.col("__p")).drop("__p")
    prices = []
    for side in ("up", "down"):
        penalty = getattr(d, f"p_penalty_{side}", None)
        if penalty is None:
            continue
        frame = penalty.frame.select(pl.col("n").cast(pl.Utf8).alias("__n"), pl.col("d").cast(pl.Utf8).alias("_d"),
                                     pl.col("t").cast(pl.Utf8).alias("_t"), pl.col("value").cast(pl.Float64)
                                     .alias("__pen"))
        off = getattr(d, f"nodeBalance_penalty_{side}_off", None)
        if off is not None and off.height > 0:
            frame = frame.join(off.select(pl.col("n").cast(pl.Utf8).alias("__n")), on="__n", how="anti")
        prices.append(frame.with_columns(__side=pl.lit(side)))
    if not prices:
        return empty
    unitsize = d.p_unitsize.frame.select(pl.col("p").cast(pl.Utf8).alias("_p"),
                                         pl.col("value").cast(pl.Float64).alias("__us"))
    out = (_utf8_keys(feed.lazy(), keys)
           .join(pl.concat(prices).lazy(), on=["__n", "_d", "_t", "__side"], how="inner")
           .join(unitsize.lazy(), on="_p", how="left")
           .select(*keys, "value", (pl.col("__pen") * pl.col("__us").fill_null(1.0)).alias("__price"), *(["__weight"] if split else []))
           .collect())
    return out if not split else out.group_by(*keys, "value", maintain_order=True).agg((pl.col("__price") * pl.col("__weight")).sum().alias("__price"))


def _flow_fix_slack(b: _Build, rows: pl.DataFrame) -> dict:
    """The ``vq_flow_fix`` terms of ``flow_fix_eq`` over ``rows`` (its cells with the fix in unitsize units); sets
    ``b.vq_flow_fix`` (on every fine step: ``_coarse_flows.alias``) and ``b.flow_fix_price``."""
    keys = ["p", "source", "sink", "d", "t"]
    priced = flow_fix_penalty(b.d, rows)
    if priced.height == 0:
        return {}
    cells = priced.select(keys)
    # Every fine step of a coarse process's fixed coarse step (the alias index): the cost sums its fine steps.
    fine = cells
    if b.has_coarse_proc:
        arcs = cells.select("p", "source", "sink").unique()
        with_b = _coarse_flows._step_of(b, b.pss_dt.select(keys).join(arcs, on=["p", "source", "sink"], how="semi"))
        t_dtype = cells.schema["t"]
        fine = (with_b.with_columns(pl.coalesce(pl.col("b_first").cast(t_dtype, strict=False), pl.col("t"))
                                    .alias("__t"))
                .join(cells.rename({"t": "__t"}), on=["p", "source", "sink", "d", "__t"], how="semi")
                .select(keys))
    # ─── VAR. ─── vq_flow_fix ────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # 0 ≤ vq_flow_fix[p,s,k,d,t] ≤ |F[p,s,k,d,t]| / unitsize[p]
    #   ∀ (p,s,k,d,t) a flow_fix_eq row with F ≠ 0 whose fed node n has a penalty on side σ (penalty_method not off
    #   there): n = k, σ = up on an arc into a node with F > 0; n = s, σ = up for F < 0 (a 2-way 1-variable arc's flow
    #   from k to s); n = s, σ = down on the arc of a unit with no output (k = p)
    # The part of a market stage's flow fix the roll cannot hold, in units of unitsize: the last resort after the
    # lowering rules (flex_data._fix_caps).  A coarse process has one column per coarse step, held over its fine
    # steps (_coarse_flows.alias), as its flow.
    bound = Param(tuple(keys), priced.select(*keys, pl.col("value").abs().alias("value")))
    var = b.m.add_var("vq_flow_fix", tuple(keys), _coarse_flows.domain(b, fine), lower=0.0, upper=bound)
    b.vq_flow_fix = _coarse_flows.alias(b, var, fine)
    price_rows = fine.join(priced.select("p", "source", "sink", "d", "t", "__price")
                           if not b.has_coarse_proc else
                           _price_on_fine(b, priced, keys), on=keys, how="inner")
    b.flow_fix_price = Param(tuple(keys), price_rows.rename({"__price": "value"}))
    positive = priced.filter(pl.col("value") > 0.0).select(keys)
    negative = priced.filter(pl.col("value") < 0.0).select(keys)
    terms: dict = {}
    if positive.height > 0:
        terms["fix_slack"] = Where(var, positive)
    if negative.height > 0:
        terms["fix_slack_neg"] = -Where(var, negative)
    return terms


def _price_on_fine(b: _Build, priced: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """``priced`` (the slack's price on each first fine step of a coarse step) on every fine step of its step."""
    t_dtype = priced.schema["t"]
    with_b = _coarse_flows._step_of(b, b.pss_dt.select(keys).join(priced.select("p", "source", "sink").unique(),
                                                                  on=["p", "source", "sink"], how="semi"))
    return (with_b.with_columns(pl.coalesce(pl.col("b_first").cast(t_dtype, strict=False), pl.col("t")).alias("__t"))
            .join(priced.select(*keys[:4], pl.col("t").alias("__t"), "__price"),
                  on=["p", "source", "sink", "d", "__t"], how="inner")
            .select(*keys, "__price"))


# ---------------------------------------------------------------------------
# Helpers


def _max_flow_rhs(d, inv_procs: "pl.DataFrame | None" = None,
                  ) -> "tuple[Param, pl.DataFrame | None, Param | None, pl.DataFrame | None]":
    """maxFlow RHS per (p, source, sink, d, t), the capacity multiplier of its invest/divest terms, and the
    per-element v_flow upper bound that replaces the row of constant-capacity input arcs.

    Arc classes:

    * **uncapped**: conversion_flow_coeff = 0 arcs (``process_source_sink_uncapped``, e.g. a hydro
      pass-through).  No per-arc capacity applies; the RHS is the raw ``p_flow_upper`` value, without
      availability or capacity coefficient.
    * **input**: input arcs of indirect (multi-flow) units.  Their capacity is the maximum sum of the
      outputs (maxOutputSum) and conversion_indirect ties the inputs to the outputs.  An input arc s is
      limited to M_s · (existing_count + Σ v_invest − Σ v_divest), M_s = p_indirect_input_cap · a
      (input_share_max times the full-load input per unit of capacity; with the default share 1 the
      input alone could run the unit at full output, so the limit is a loose bound).  ``a`` is
      ``x(availability)`` (:func:`flextool.engine.model._online._fuel_share`), the input drawn at derated
      full output per unit of full-load input — the min-load section is drawn per unit online, so plain
      availability would cap the derated full output of a min_load_efficiency unit (fed the ``__av``
      column computed below, the section credited only where the unit has an online variable; #102).
      Processes without invest/divest variables in this solve (``inv_procs``) have a constant capacity:
      M_s · existing_count becomes a v_flow upper bound and the arc gets no maxFlow row.  Processes
      with them keep the row, their invest/divest terms carrying M_s.
    * **capped**: direct arcs and indirect output arcs:
      v_flow ≤ coef · availability · (existing_count + Σ v_invest − Σ v_divest), RHS =
      existing_count · coef · availability.  ``p_flow_upper_existing`` is filled with 0 for greenfield
      arcs, ``p_arc_max_cap_coef`` and ``p_process_availability`` with their default 1 (a Param · Param
      product is an inner join and would drop the unauthored rows, giving RHS = 0).

    Returns ``(rhs, cap_mult, var_upper, bound_arcs)``: ``rhs`` covers every arc (maxFlow_negCap and
    maxFlow_back read it too); ``cap_mult`` (p, source, sink, d, t, value) holds the invest/divest
    multiplier of capped and input arcs where it is not 1 (None when there is none); ``var_upper`` is the
    v_flow upper-bound Param and ``bound_arcs`` its (p, source, sink) arcs (both None when no arc is
    bounded on the variable).

    Without ``p_flow_upper_existing`` (hand-built data) every arc that is not uncapped reads
    ``p_flow_upper`` as its existing capacity.

    Indirect units without an output arc would bind their capacity on a source arc, which this split does
    not route; they raise instead of getting free capacity.
    """
    keys = ["p", "source", "sink"]
    fue = getattr(d, "p_flow_upper_existing", None)
    fu = getattr(d, "p_flow_upper", None)
    pss = d.process_source_sink.select(keys).unique()
    indirect = getattr(d, "process_indirect", None)
    out_arcs = getattr(d, "process_output_flows", None)

    # ── uncapped arcs (need p_flow_upper for their unconstrained value) ──
    unc = getattr(d, "process_source_sink_uncapped", None)
    if fu is not None and unc is not None and unc.height > 0:
        unc = (_utf8_keys(pss.lazy(), keys)
               .join(_utf8_keys(unc.lazy(), keys).select(
                         [f"_{k}" for k in keys]),
                     on=[f"_{k}" for k in keys], how="semi")
               .select(keys).collect())
    else:
        unc = pss.head(0)

    # ── input arcs: indirect arcs that are neither outputs nor uncapped ──
    split_indirect = (fue is not None and fu is not None
                      and indirect is not None and indirect.height > 0)
    if split_indirect:
        indir_ps = indirect.select("p").unique()
        out_ps = (out_arcs.select("p").unique()
                  if out_arcs is not None else indir_ps.head(0))
        sinkless = indir_ps.join(out_ps, on="p", how="anti")
        if sinkless.height > 0:
            names = sorted(str(x) for x in sinkless.get_column("p").to_list())
            raise NotImplementedError(
                "Indirect (multi-flow) process(es) without an output "
                f"arc are not supported: {names}. Such sink-less units "
                "bind their capacity on a source arc (maxFromSource), "
                "which the maxFlow existing-capacity RHS does not yet "
                "cover; emitting them would grant free (unpaid) "
                "capacity. Add an output node or extend the indirect "
                "maxFlow RHS to route source arcs through the "
                "existing-only bound.")
        inputs = pss.join(indir_ps, on="p", how="semi")
        if out_arcs is not None and out_arcs.height > 0:
            inputs = inputs.join(out_arcs.select(keys), on=keys, how="anti")
        inputs = inputs.join(unc, on=keys, how="anti")
        in_arcs = getattr(d, "process_input_flows", None)
    else:
        inputs = pss.head(0)
        in_arcs = None
    capped = (pss.join(inputs, on=keys, how="anti")
                 .join(unc, on=keys, how="anti"))
    if in_arcs is not None and in_arcs.height > 0:
        # No indirect input arc may take the existing-only RHS of a capped
        # arc (it would force the input flow to 0).
        leaked = capped.join(in_arcs.select(keys), on=keys, how="semi")
        assert leaked.height == 0, (
            "indirect input arc leaked into the existing-only maxFlow "
            f"slice (would force v_flow_in ≤ 0): {leaked}")

    avail = getattr(d, "p_process_availability", None)
    avail_lf = (_utf8_keys(promote_param_to_dt(avail, d.dt), ["p"])
                .select("_p", "d", "t", pl.col("value").alias("__av"))
                if avail is not None else None)

    def _with_existing(lf: "pl.LazyFrame") -> "pl.LazyFrame":
        if fue is not None:
            return (lf
                    .join(_utf8_keys(fue.frame.lazy(), keys)
                          .select("_p", "_source", "_sink", "d",
                                  pl.col("value").alias("__ex")),
                          on=["_p", "_source", "_sink", "d"], how="left")
                    .with_columns(pl.col("__ex").fill_null(0.0)))
        if fu is not None:
            return (lf
                    .join(_utf8_keys(fu.frame.lazy(), keys)
                          .select("_p", "_source", "_sink", "d", "t",
                                  pl.col("value").alias("__ex")),
                          on=["_p", "_source", "_sink", "d", "t"], how="left")
                    .with_columns(pl.col("__ex").fill_null(0.0)))
        return lf.with_columns(pl.lit(0.0).alias("__ex"))

    def _with_availability(lf: "pl.LazyFrame") -> "pl.LazyFrame":
        if avail_lf is None:
            return lf.with_columns(pl.lit(1.0).alias("__av"))
        return (lf.join(avail_lf, on=["_p", "d", "t"], how="left")
                  .with_columns(pl.col("__av").fill_null(1.0)))

    # ── capped: existing/us × coef × availability ───────────────────────
    cap_lf = _with_existing(_utf8_keys(capped.join(d.dt, how="cross").lazy(),
                                       keys))
    if d.p_arc_max_cap_coef is not None:
        cap_lf = (cap_lf
                  .join(_utf8_keys(d.p_arc_max_cap_coef.frame.lazy(), keys)
                        .select("_p", "_source", "_sink",
                                pl.col("value").alias("__coef")),
                        on=["_p", "_source", "_sink"], how="left")
                  .with_columns(pl.col("__coef").fill_null(1.0)))
    else:
        cap_lf = cap_lf.with_columns(pl.lit(1.0).alias("__coef"))
    cap_frame = (_with_availability(cap_lf)
                 .with_columns(
                     # The order (existing × coef) × availability fixes
                     # the rounding of the RHS.
                     value=pl.col("__ex") * pl.col("__coef") * pl.col("__av"),
                     __mult=pl.col("__coef") * pl.col("__av"))
                 .select("p", "source", "sink", "d", "t", "value", "__mult")
                 .collect())
    mult_parts = [cap_frame.select("p", "source", "sink", "d", "t",
                                   pl.col("__mult").alias("value"))]
    slices = [cap_frame.select("p", "source", "sink", "d", "t", "value")]

    # ── input: M × existing/us, M = input cap × a, a = x(availability) ──
    var_upper = None
    bound_arcs = None
    if inputs.height > 0:
        in_cap = getattr(d, "p_indirect_input_cap", None)
        if in_cap is None:
            raise ValueError(
                "FlexData.p_indirect_input_cap is missing but the model has "
                "indirect-unit input arcs: "
                f"{sorted(map(str, inputs.get_column('p').unique().to_list()))}."
                " It is produced with p_flow_upper by the input cascade "
                "(_derived.p_indirect_input_cap_from_source / "
                "wire_arc_capacity_params).")
        in_lf = _with_existing(_utf8_keys(
            inputs.join(d.dt, how="cross").lazy(), keys))
        in_lf = (in_lf
                 .join(_utf8_keys(in_cap.frame.lazy(), keys)
                       .select("_p", "_source", "_sink", "d", "t",
                               pl.col("value").alias("__m")),
                       on=["_p", "_source", "_sink", "d", "t"], how="left"))
        in_lf = _utf8_keys(_with_availability(in_lf), ["d", "t"])
        if avail is not None:
            # a = x(availability) on every indirect unit's input arc (not only online units, #102); feed
            # _fuel_share the __av already joined above as its level.  The section is credited only to units
            # with an online variable (_online.add_variables): every unit online draws it, also when
            # availability derates the output (the online rows carry no availability), while a non-online
            # min_load_efficiency unit's balance equation applies no section.
            online_frames = [f for f in (getattr(d, "process_online_linear", None),
                                         getattr(d, "process_online_integer", None))
                             if _has_rows(f)]
            online_p = (pl.concat([_utf8_keys(f.lazy().select("p"), ["p"]).select("_p")
                                   for f in online_frames]).unique()
                        if online_frames else pl.LazyFrame(schema={"_p": pl.Utf8}))
            levels = in_lf.select("_p", "_d", "_t", pl.col("__av").alias("__y")).unique()
            x = _online._fuel_share(d, levels, online_p)
            in_lf = (in_lf
                     .join(x, on=["_p", "_d", "_t"], how="left")
                     .with_columns(__av=pl.coalesce(pl.col("__x"), pl.col("__av"))))
        in_frame = (in_lf
                    .with_columns(__mult=pl.col("__m") * pl.col("__av"))
                    .with_columns(value=pl.col("__ex") * pl.col("__mult"))
                    .select("p", "source", "sink", "d", "t", "value",
                            "__mult")
                    .collect())
        missing = in_frame.filter(pl.col("__mult").is_null())
        if missing.height > 0:
            raise ValueError(
                "p_indirect_input_cap has no value for indirect input "
                "arc(s) "
                f"{missing.select(keys).unique().head(10).to_dicts()} — "
                "the input-arc limit would be silently dropped.")
        mult_parts.append(in_frame.select("p", "source", "sink", "d", "t",
                                          pl.col("__mult").alias("value")))
        slices.append(in_frame.select("p", "source", "sink", "d", "t",
                                      "value"))
        # Constant-capacity processes: the limit is a v_flow bound.
        bnd = in_frame.lazy()
        if inv_procs is not None and inv_procs.height > 0:
            bnd = (_utf8_keys(bnd, ["p"])
                   .join(inv_procs.lazy().select(
                             pl.col("p").cast(pl.Utf8).alias("_p")),
                         on="_p", how="anti"))
        bnd_frame = (bnd.select("p", "source", "sink", "d", "t", "value")
                     .collect())
        if bnd_frame.height > 0:
            var_upper = Param(("p", "source", "sink", "d", "t"), bnd_frame)
            bound_arcs = bnd_frame.select(keys).unique(maintain_order=True)

    # ── uncapped: raw p_flow_upper ──────────────────────────────────────
    if unc.height > 0:
        slices.append(_utf8_keys(fu.frame.lazy(), keys)
                      .join(_utf8_keys(unc.lazy(), keys)
                            .select([f"_{k}" for k in keys]),
                            on=[f"_{k}" for k in keys], how="semi")
                      .select("p", "source", "sink", "d", "t", "value")
                      .collect())

    ref = slices[0].schema
    aligned = [slices[0]] + [
        sl.with_columns([pl.col(c).cast(ref[c], strict=False)
                         for c in ("p", "source", "sink", "d", "t")
                         if sl.schema[c] != ref[c]])
        for sl in slices[1:]]
    rhs = Param(("p", "source", "sink", "d", "t"), pl.concat(aligned))
    mult_ref = mult_parts[0].schema
    cap_mult = pl.concat([mult_parts[0]] + [
        mp.with_columns([pl.col(c).cast(mult_ref[c], strict=False)
                         for c in ("p", "source", "sink", "d", "t")
                         if mp.schema[c] != mult_ref[c]])
        for mp in mult_parts[1:]]).filter(pl.col("value") != 1.0)
    return (rhs, (cap_mult if cap_mult.height > 0 else None),
            var_upper, bound_arcs)


def _invest_capacity_multiplier(pss_dt: "pl.DataFrame | None",
                                cap_mult: "pl.DataFrame | None",
                                procs: "pl.DataFrame",
                                ) -> "Param | None":
    """Per-``(p, source, sink, d, t)`` multiplier for the maxFlow
    invest/divest terms, covering EVERY ``pss_dt`` row of the invest /
    divest processes ``procs`` — ``cap_mult`` (coef × availability) on
    capped arcs, 1.0 elsewhere (the multiply is an inner join, so a row
    missing here would silently drop the invest term from that row).

    ``None`` when no invest/divest process has a non-unit multiplier: the
    caller then keeps the bare ``Σ v_invest`` term.
    """
    if pss_dt is None or cap_mult is None or procs.height == 0:
        return None
    keys = ["p", "source", "sink", "d", "t"]
    procs_u = _utf8_keys(procs.lazy(), ["p"]).select("_p")
    mult_sel = (_utf8_keys(cap_mult.lazy(), keys)
                .join(procs_u, on="_p", how="semi")
                .select([f"_{k}" for k in keys] + ["value"])
                .collect())
    if mult_sel.height == 0:
        return None
    frame = (_utf8_keys(pss_dt.lazy().select(keys), keys)
             .join(procs_u, on="_p", how="semi")
             .join(mult_sel.lazy(), on=[f"_{k}" for k in keys], how="left")
             .with_columns(pl.col("value").fill_null(1.0))
             .select(*keys, "value")
             .collect())
    return Param(tuple(keys), frame)
