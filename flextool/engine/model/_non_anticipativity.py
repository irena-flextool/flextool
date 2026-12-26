"""Non-anticipativity: decisions taken before a forecast is revealed are equal in every forecast branch.

Owns the dispatch ties non_anticipativity_storage_use, _storage_state_first, _rp_block_start,
_online_{integer,linear}, _reserve and _flow (the last only for a roll of a stochastic planning stage of a market
design), which hold over the tied steps dt_non_anticipativity between the forecast
branches of each anchor period (which of them a solve has is its role, :func:`na_role`), and the investment ties
non_anticipativity_{invest,divest}_{p,n}, which hold over the window pd_non_anticipativity of a recourse-investment
solve (the ties of the retirements of model-built capacity, non_anticipativity_divest_built_{p,n}, are
_retire_built's).  The module declares no variables.
"""

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Where

from flextool.engine.input._axis_enums import align_join_dtypes, cast_dim
from flextool.engine.model import _balance_terms, _coarse_flows, _extend, _retire_built
from flextool.engine.model._common import _has_rows, _utf8_keys, _var_view
from flextool.engine.model._online import online_rows
from flextool.engine.preprocess.params._branch import forecast_star_pairs
from flextool.engine.preprocess._step_relations import first_steps, period_position

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build



def reference_forecasts(d) -> "list[tuple[str, list[str]]]":
    """``[(anchor, forecasts)]``: per anchor period (the period label that opens a fan), its forecast branch periods
    in solve order (``dt``, :func:`_step_relations.period_position`; never by name).

    period_branch_full pairs every anchor period ``d`` with the branch periods ``b`` of its fan; the self-pair
    ``b == d`` and branches not in period_in_use (metadata-only rows such as a realized marker) are dropped.
    Anchors are listed in sorted order; the first forecast of an anchor is its reference forecast ``d_ref``.
    """
    if not _has_rows(d.period_branch_full):
        return []
    # d (period axis) and b (branch axis) are different Enum vocabularies: compare and join them as Utf8.
    db_pairs = (d.period_branch_full
                .with_columns(pl.col("d").cast(pl.Utf8), pl.col("b").cast(pl.Utf8))
                .filter(pl.col("d") != pl.col("b")))
    if d.period_in_use_set is not None:
        piu = d.period_in_use_set.rename({"d": "b"}).with_columns(pl.col("b").cast(pl.Utf8))
        db_pairs = db_pairs.join(piu, on="b", how="inner")
    order = {p: i for i, p in enumerate(period_position(d.dt)["d"].to_list())}

    def in_order(forecasts: list[str]) -> list[str]:
        return sorted(forecasts, key=lambda f: (order.get(f, len(order)), f))

    return [(d_anchor, in_order(db_pairs.filter(pl.col("d") == d_anchor).select("b").unique().to_series().to_list()))
            for d_anchor in sorted(db_pairs.select("d").unique().to_series().to_list())]


def online_tie_cells(d) -> "pl.DataFrame | None":
    """``(anchor, d_ref, t)`` Utf8: the steps over which units online are tied, at each anchor's reference forecast.

    The steps are those of non_anticipativity_online: the tied steps dt_non_anticipativity of the anchors.  Units
    online are tied only where committed: with no tied step they are free in every forecast.  An anchor with a
    single forecast has no tie rows but the same committed steps (its one forecast is the tied value).  None when
    there is no anchor or no tied step.
    """
    refs = [(a, f[0]) for a, f in reference_forecasts(d) if f]
    if not refs:
        return None
    ref = pl.DataFrame({"anchor": [a for a, _ in refs], "d_ref": [r for _, r in refs]})
    if not _has_rows(d.dt_non_anticipativity):
        return None
    tie = (d.dt_non_anticipativity
           .select(pl.col("d").cast(pl.Utf8).alias("anchor"), pl.col("t").cast(pl.Utf8))
           .unique())
    cells = ref.join(tie, on="anchor", how="inner")
    return cells.select("anchor", "d_ref", "t").sort("anchor", "t") if cells.height > 0 else None


def _forecast_star(d) -> "tuple[pl.DataFrame | None, pl.DataFrame | None]":
    """``(star, tie_dt)``: the forecast pairs ``(d, b)`` to tie and the tied steps ``(d, t)``.

    Per anchor period (:func:`reference_forecasts`) the first forecast is the reference forecast ``d_ref``; the
    star is {(d_ref, b) : b another forecast of that anchor}.  An anchor with fewer than two forecasts has nothing
    to tie.  The tie is between forecasts only, never to the period label, so it holds with no realized branch at all.
    A single global ``d_ref`` would be wrong: it would couple different anchor periods at mismatched steps.
    dt_non_anticipativity is re-keyed the same way (anchor ``d`` → that anchor's ``d_ref``, same ``t``),
    because every family joins the star and the tied steps on ``d``.  Both ``d`` and ``b`` hold period labels
    and are typed on the period axis: every family joins ``b`` to a period-keyed frame renamed to ``b``
    (``_var_view(..., {"d": "b"})``).  ``tie_dt`` is None when
    dt_non_anticipativity has no rows.  ``star`` is None when there is nothing to tie.
    """
    anchors = reference_forecasts(d)
    if not anchors:
        return None, None

    tie_raw = d.dt_non_anticipativity
    tie_u = tie_raw.with_columns(pl.col("d").cast(pl.Utf8)) if _has_rows(tie_raw) else None
    pairs = forecast_star_pairs(dict(anchors))
    if not pairs:
        return None, None
    ties: list[pl.DataFrame] = []
    if tie_u is not None:
        for d_anchor, forecasts in anchors:
            if len(forecasts) >= 2:
                ties.append(tie_u.filter(pl.col("d") == d_anchor).with_columns(pl.lit(forecasts[0]).alias("d")))
    star = (pl.DataFrame({"d": [a for a, _ in pairs], "b": [b for _, b in pairs]}, schema={"d": pl.Utf8, "b": pl.Utf8})
            .with_columns(cast_dim(pl.col("d"), None, "d"), cast_dim(pl.col("b"), None, "d")))
    tie_dt = pl.concat(ties).with_columns(cast_dim(pl.col("d"), None, "d")) if ties else None
    return star, tie_dt


def na_role(d) -> str:
    """The non-anticipativity role of the solve: ``"market"`` or ``"full"``.

    ``"full"``: every dispatch tie.  ``"market"`` (``d.na_market_ties``, from ``solve_data/market_ties``): a roll of a
    stochastic planning stage of a market design ties what its stage fixes for the later stages (``fixes``): the
    units online, reserve awards and signed flows of the fixed arcs of the processes of each fixed decision type,
    except where the roll holds a fix of an earlier stage already (that fix holds every forecast).  It ties no
    storage use, first state or block start and no other reserve (a later stage decides them again).  The free start
    level of a ``bind_forward_only`` stochastic node is the present state, so ``storage_state_fan_start`` still ties
    it; a cyclic node's level (``bind_within_period`` / ``bind_within_solve``) is part of its cycle and stays per
    forecast.  The investment ties (:func:`add_invest_constraints`) do not depend on the role.
    """
    return "market" if getattr(d, "na_market_ties", None) is not None else "full"


def _stochastic_nodes(d) -> "pl.DataFrame | None":
    """Nodes ``n`` in a group of groupStochastic (a built-in storage's state node with its node:
    ``structural_group_node``); None when there are none."""
    from flextool.engine.preprocess.flex_data import structural_group_node

    gn, gs = structural_group_node(d), d.groupStochastic
    if not _has_rows(gn) or not _has_rows(gs):
        return None
    nodes = gn.join(gs, on="g", how="inner").select("n").unique()
    return nodes if nodes.height > 0 else None


def _balance_nodes(d, nodes: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """The rows of ``nodes`` that are balance nodes (``d.nodeBalance``); None when none are."""
    if nodes is None or not _has_rows(d.nodeBalance):
        return None
    names = [str(n) for n in d.nodeBalance["n"].to_list()]
    out = nodes.filter(pl.col("n").cast(pl.Utf8).is_in(names))
    return out if out.height > 0 else None


def _storage_use_partition(b: "_Build", over: pl.DataFrame) -> "pl.DataFrame | None":
    """The coarse steps ``(n, d, b, b_first, t, w)`` of the tie rows ``over`` ``(n, d, b, t)`` whose node has only
    coarse processes (``flex_data.coarse_row_members``, :func:`_coarse_flows.row_partition`): forecast d's coarse
    steps, carried to each of its reference forecasts b.  None without such a node."""
    if not b.has_coarse_proc:
        return None
    from flextool.engine.preprocess.flex_data import coarse_row_members

    part = _coarse_flows.row_partition(b, coarse_row_members(b.d, "storage_use"), over.select("n", "d", "t"))
    if part is None:
        return None
    pairs = over.select("n", "d", "b").unique()
    return (part.join(pairs, on=["n", "d"], how="inner")
            .select("n", "d", "b", "b_first", "t", "w"))


def _state_first_cells(star, tie_dt, stoch_nodes, v_state, dt) -> "pl.DataFrame | None":
    """``(n, d, b, t)``: the rows of non_anticipativity_storage_state_first (forecast d tied to its reference b at
    the first tied step t of d in solve order (``dt``, :func:`_step_relations.first_steps`), only where the tied
    steps of d are fewer than the v_state steps of (n, d), and with a v_state column on both sides); None when there
    are none."""
    if v_state is None or stoch_nodes is None:
        return None
    vstate_dt = v_state.frame.select("n", "d", "t").unique()
    tied_steps = tie_dt.select("d", "t").unique()
    # In solve order, among the steps of dt (a tied step without a dt row has no v_state column).
    first_per_d = first_steps(tied_steps, dt)
    tied_counts = tied_steps.group_by("d").agg(pl.len().alias("tied_count"))
    full_counts = vstate_dt.group_by("n", "d").agg(pl.len().alias("full_count"))
    nd_keep = (stoch_nodes
               .join(tie_dt.select("d").unique(), how="cross")
               .join(tied_counts, on="d", how="inner")
               .join(full_counts, on=["n", "d"], how="inner")
               .filter(pl.col("tied_count") < pl.col("full_count"))
               .select("n", "d").unique())
    if nd_keep.height == 0:
        return None
    over = (nd_keep
            .join(first_per_d, on="d", how="inner")
            .join(star, on="d", how="inner")
            .select("n", "d", "b", "t").unique())
    # Keep only cells with a v_state column on both sides (the star's b is on the period axis).
    over = (over
            .join(vstate_dt, on=["n", "d", "t"], how="inner")
            .join(vstate_dt.rename({"d": "b"}), on=["n", "b", "t"], how="inner")
            .select("n", "d", "b", "t").unique())
    return over if over.height > 0 else None


def storage_state_first_cells(b: "_Build") -> "pl.DataFrame | None":
    """``(n, d, b, t)``: the rows non_anticipativity_storage_state_first has in this build (the same guards as
    :func:`add_dispatch_constraints`); None when it has none (always under the ``market`` role).
    ``model.core._storage_state._eq_storage_state_fan_start`` leaves the root pairs these rows tie out."""
    d = b.d
    if na_role(d) != "full":
        return None
    if not _has_rows(d.period_branch_full) or not _has_rows(d.dt_non_anticipativity):
        return None
    star, tie_dt = _forecast_star(d)
    if star is None or not _has_rows(tie_dt):
        return None
    return _state_first_cells(star, tie_dt, _stochastic_nodes(d), b.v_state, d.dt)


def _add_online_ties(b: "_Build", star: pl.DataFrame, tie_dt: pl.DataFrame,
                     only: "pl.DataFrame | None" = None, fixed: "pl.DataFrame | None" = None) -> None:
    """The units-online ties non_anticipativity_online_{integer,linear}: of every online process when ``only`` is
    None, else (``(p,)`` with rows, the ``market`` role's fixed processes) of just those processes; without the cells
    ``(p, d, t)`` of ``fixed`` on either side."""
    d, m = b.d, b.m

    # ─── EQ. ─── non_anticipativity_online_{integer,linear} ──────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_online[p,d,t] − v_online[p,b,t] = 0
    #   ∀ p ∈ process_online_{integer,linear}, (d,b) ∈ forecast star, (d,t) ∈ tied steps,
    #     (p,d,t) and (p,b,t) ∈ p_online_dt
    #   role market (na_role, a roll of a stochastic planning stage): only p the stage fixes the units online of,
    #     (p,d,t) and (p,b,t) ∉ p_fix_online
    # Units online are the same in every forecast over the tied steps, the committed section decided before the
    # forecast is known (inside a fan: the committed cells of its period label, solve_data/committed_in_fan).
    # With no tied step (an investment solve, whose forecasts operate each on their own from the reveal, or a rolling
    # fan only in the look-ahead) they are free.
    # A roll of a stochastic planning stage of a market design ties only the units online it fixes for the later stages, over its jump or its fixing window, whichever ends later
    # (solve_data/market_tie_cells); a cell it holds by an earlier stage's fix is held in every forecast by that fix
    # (online_fix_eq), which may be lowered per forecast.
    # A coarse process (processCoarse) is tied once per coarse step, at its first fine step: it is coarse only where
    # each of its coarse steps is wholly tied or wholly untied and both forecasts have the same coarse steps
    # (flex_data.coarse_tie_straddles).
    for kind, v_online, online_set in (("integer", b.v_online_integer, d.process_online_integer),
                                       ("linear", b.v_online_linear, d.process_online_linear)):
        if v_online is None or not _has_rows(online_set):
            continue
        if only is not None:
            online_set, keep = align_join_dtypes(online_set, only.select("p"), ["p"])
            online_set = online_set.join(keep, on="p", how="semi")
            if online_set.height == 0:
                continue
        over = (online_set
                .join(star, how="cross")
                .join(tie_dt, on="d", how="inner")
                .select("p", "d", "b", "t").unique())
        if d.p_online_dt is not None:
            pdt = d.p_online_dt.select("p", "d", "t").unique()
            over = (over
                    .join(pdt, on=["p", "d", "t"], how="inner")
                    .join(pdt.rename({"d": "b"}), on=["p", "b", "t"], how="inner")
                    .select("p", "d", "b", "t").unique())
        if b.has_coarse_proc:
            # A coarse process: one row per wholly tied coarse step, at its first fine step (the rows of the other
            # fine steps tie the same two columns).
            over = over.join(online_rows(b, kind).select("p", "d", "t"), on=["p", "d", "t"], how="semi")
        over = _without_fixed(over, fixed, ("p",))
        if over.height > 0:
            m.add_cstr(
                f"non_anticipativity_online_{kind}",
                over      = over,
                sense     = "==",
                lhs_terms = {"v_d":  v_online,
                             "v_b": -_var_view(v_online, "__nab", {"d": "b"})},
                rhs_terms = {},
            )


def add_dispatch_constraints(b: "_Build") -> None:
    """Tie storage use, units online and reserves across the forecast branches of each anchor period; under the
    ``market`` role (:func:`na_role`) only what the stage fixes."""
    d = b.d
    if not _has_rows(d.period_branch_full) or not _has_rows(d.dt_non_anticipativity):
        return
    star, tie_dt = _forecast_star(d)
    if star is None or not _has_rows(tie_dt):
        return
    if na_role(d) == "market":
        _add_market_ties(b, star, tie_dt)
        return
    m = b.m
    v_state = b.v_state
    stoch_nodes = _stochastic_nodes(d)

    # ─── EQ. ─── non_anticipativity_storage_use ──────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # net[n,d,t] − net[n,b,t] = 0
    #   net[n,d,t] = Σ_{(p,s,n) ∈ flow_to_n} v_flow[p,s,n,d,t] · unitsize[p] · Δt[d,t]
    #              − Σ_{(p,n,k) ∈ flow_from_nodeBalance_eff}
    #                  (v_flow[p,n,k,d,t] · slope[p,d,t] + v_online[p,d,t] · section[p,d,t]) · unitsize[p] · Δt[d,t]
    #              − Σ_{(p,n,k) ∈ flow_from_nodeBalance_noEff} v_flow[p,n,k,d,t] · unitsize[p] · Δt[d,t]
    #              − Σ_{(p,s,n) ∈ twoway1var_arcs} v_flow_back[p,s,n,d,t] · unitsize[p] · Δt[d,t]
    #              + Σ_{(p,n,k) ∈ twoway1var_arcs} v_flow_back[p,n,k,d,t] · unitsize[p] · Δt[d,t]
    #              − Σ_{(p,n) ∈ startup_to_balance} v_startup[p,d,t] · startup_energy[p,n,d] · unitsize[p]
    #   ∀ n ∈ nodes of groupStochastic (structural_group_node: a built-in storage's state node with its node)
    #     ∩ nodeBalance, (d,b) ∈ forecast star, (d,t) ∈ tied steps
    #   section only for p ∈ process_min_load_eff (v_online = v_online_linear or v_online_integer)
    #   role full only (na_role; not in a roll of a stochastic planning stage)
    # The net flow into a stochastic node is the same in every forecast over the tied steps: exactly the flow
    # terms of nodeBalance_eq, built by the same helper (_balance_terms.balance_flow_terms).  It ties the flows,
    # not v_state, and leaves out the balance slacks: they could otherwise absorb a flow difference.  The
    # section input counts because efficiency and min_load may differ between forecasts.  A node of the group
    # without an energy balance (e.g. a commodity node) has no balance flow terms to tie.  A coarse process has
    # one flow column per coarse step, so a tie at one of its steps holds the whole step; it is coarse only where
    # each of its coarse steps is wholly tied or wholly untied (flex_data.coarse_tie_straddles).
    # Row rule (coarse steps): a node whose processes are all coarse gets one tie per wholly tied coarse step,
    # non_anticipativity_storage_use_coarse = the row's Δt-weighted mean over the step (_coarse_flows.add_cstr,
    # the weights of forecast d's coarse step, which the reference forecast b shares over the tied steps): the
    # forecasts' net energy into n over the step is the same, with a forecast-specific slope or section through its
    # step mean.  A node with a fine process keeps its ties per solve step, reading the coarse flows constant.
    tie_nodes = _balance_nodes(d, stoch_nodes)
    if b.v_flow is not None and tie_nodes is not None and d.p_unitsize is not None \
            and d.p_step_duration is not None:
        flow_d = _balance_terms.balance_flow_terms(b, nodes=tie_nodes)
        flow_b = _balance_terms.balance_flow_terms(b, at_branch=True, nodes=tie_nodes)
        if flow_d and flow_b:
            over = (tie_nodes
                    .join(star, how="cross")
                    .join(tie_dt, on="d", how="inner")
                    .select("n", "d", "b", "t").unique())
            if over.height > 0:
                lhs_terms = {f"d_{k}": e for k, e in flow_d.items()}
                lhs_terms.update({f"b_{k}": -e for k, e in flow_b.items()})
                _coarse_flows.add_row_rule_cstr(
                    b, "non_anticipativity_storage_use",
                    over      = over,
                    sense     = "==",
                    lhs_terms = lhs_terms,
                    rhs_terms = {},
                    partition = _storage_use_partition(b, over),
                )

    # ─── EQ. ─── non_anticipativity_storage_state_first ──────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_state[n,d,t_first(d)] − v_state[n,b,t_first(d)] = 0
    #   ∀ n ∈ nodes of groupStochastic (structural_group_node), (d,b) ∈ forecast star, t_first(d) = first tied step of d,
    #     only where the tied steps of d are fewer than the v_state steps of (n,d); role full only (na_role)
    # The net-charge tie above fixes the shape of the state over the tied
    # steps but leaves a constant offset between forecasts; this row removes
    # it.  Where the tied steps cover the whole horizon the state is already
    # bound at both ends (start and reference value) and the row is
    # redundant, so it is emitted only when untied steps follow (rolling).
    # The offset is pinned at the optimum, not by construction: interior
    # drift stays feasible where balance slack or forecast-specific inflow
    # absorbs it.  v_online and v_reserve need no analogue: their ties pin
    # the variable itself at every tied step.
    state_first_over = _state_first_cells(star, tie_dt, stoch_nodes, v_state, d.dt)
    if state_first_over is not None:
        m.add_cstr(
            "non_anticipativity_storage_state_first",
            over      = state_first_over,
            sense     = "==",
            lhs_terms = {"v_d":  v_state,
                         "v_b": -_var_view(v_state, "__nab_first", {"d": "b"})},
            rhs_terms = {},
        )

    # ─── EQ. ─── non_anticipativity_rp_block_start ───────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_state_rp_start[n,d,t] − v_state_rp_start[n,b,t] = 0
    #   ∀ n ∈ nodes of groupStochastic (structural_group_node) ∩ nodeState_rp, (d,b) ∈ forecast star, (d,t) ∈ tied steps,
    #     (d,t) and (b,t) ∈ rp_block_first, (n,d,b,t) ∉ the rows of non_anticipativity_storage_state_first;
    #     role full only (na_role)
    # A representative block starts from a free level; inside the tie window it
    # is a decision taken before the forecast is known, so it is the same in
    # every forecast (the net-flow tie fixes only the shape of the state within
    # the block).  A block whose first step already has a
    # non_anticipativity_storage_state_first row is left out: there v_state at
    # t_first (the end of the block's first step) is tied, so its start is tied
    # up to the forecasts' difference in balance slack (and inflow) over that
    # step; the net flows of the step are tied already.  The base-period
    # levels v_state_inter need no tie of their own: inside the window they
    # follow from the tied net flows, these block starts and the shared chain
    # start (the trunk period's end level, or rp_inter_period_fan_start).
    v_rp_start = b.v_state_rp_start
    if v_rp_start is not None and stoch_nodes is not None and _has_rows(d.nodeState_rp):
        rp_names = [str(n) for n in d.nodeState_rp["n"].to_list()]
        rp_nodes = stoch_nodes.filter(pl.col("n").cast(pl.Utf8).is_in(rp_names))
        start_cells = v_rp_start.frame.select("n", "d", "t").unique()
        if rp_nodes.height > 0 and start_cells.height > 0:
            u = [pl.col(c).cast(pl.Utf8) for c in ("n", "d", "t")]
            cells_u = start_cells.select(u)
            over = (rp_nodes.select(pl.col("n").cast(pl.Utf8))
                    .join(star.select(pl.col("d").cast(pl.Utf8), pl.col("b").cast(pl.Utf8)), how="cross")
                    .join(tie_dt.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)).unique(),
                          on="d", how="inner")
                    .join(cells_u, on=["n", "d", "t"], how="inner")
                    .join(cells_u.rename({"d": "b"}), on=["n", "b", "t"], how="inner"))
            if state_first_over is not None:
                over = over.join(state_first_over.select([pl.col(c).cast(pl.Utf8) for c in ("n", "d", "b", "t")]),
                                 on=["n", "d", "b", "t"], how="anti")
            schema = start_cells.schema
            over = (over.select("n", "d", "b", "t").unique()
                    .with_columns(pl.col("n").cast(schema["n"]), pl.col("d").cast(schema["d"]),
                                  pl.col("b").cast(schema["d"]), pl.col("t").cast(schema["t"])))
            if over.height > 0:
                m.add_cstr(
                    "non_anticipativity_rp_block_start",
                    over      = over,
                    sense     = "==",
                    lhs_terms = {"v_d":  v_rp_start,
                                 "v_b": -_var_view(v_rp_start, "__nab_rp", {"d": "b"})},
                    rhs_terms = {},
                )

    _add_online_ties(b, star, tie_dt)

    _add_reserve_ties(b, star, tie_dt)


def _without_fixed(over: pl.DataFrame, fixed: "pl.DataFrame | None", keys: "tuple[str, ...]") -> pl.DataFrame:
    """The tie rows ``over`` (``keys``, ``d``, ``b``, ``t``) without those whose forecast ``d`` or reference
    forecast ``b`` holds a fix at the step (``fixed``: ``keys``, ``d``, ``t``)."""
    if fixed is None or fixed.height == 0 or over.height == 0:
        return over
    cols = [*keys, "d", "t"]
    held = fixed.select([pl.col(c).cast(pl.Utf8).alias(f"__{c}") for c in cols]).unique()
    tagged = over.with_columns([pl.col(c).cast(pl.Utf8).alias(f"__{c}") for c in (*keys, "d", "b", "t")])
    free = (tagged.join(held, on=[f"__{c}" for c in cols], how="anti")
            .join(held.rename({"__d": "__b"}), on=[f"__{c}" for c in (*keys, "b", "t")], how="anti"))
    return free.select(over.columns)


def _market_selection(ties: pl.DataFrame, kind: str) -> "tuple[bool, pl.DataFrame | None]":
    """``(tied, only)`` of decision type *kind* under the ``market`` role (``d.na_market_ties``): not tied, tied for
    every process (``only`` None) or for the processes ``only`` ``(p,)``."""
    rows = ties.filter(pl.col("kind") == kind)
    if rows.height == 0:
        return False, None
    if rows["p"].null_count() > 0:
        return True, None
    return True, rows.select(pl.col("p").cast(pl.Utf8)).unique()


def _add_market_ties(b: "_Build", star: pl.DataFrame, tie_dt: pl.DataFrame) -> None:
    """The ties of a roll of a stochastic planning stage of a market design (role ``market``, :func:`na_role`): the
    units online, reserve awards and flows of what its stage fixes, without the cells held by an earlier fix."""
    d = b.d

    def fixed(name: str) -> "pl.DataFrame | None":
        param = getattr(d, name, None)
        return param.frame if param is not None else None

    tied, only = _market_selection(d.na_market_ties, "online")
    if tied:
        _add_online_ties(b, star, tie_dt, only if only is not None else None, fixed("p_fix_online"))
    tied, only = _market_selection(d.na_market_ties, "reserve")
    if tied:
        _add_reserve_ties(b, star, tie_dt, only, fixed("p_fix_reserve"))
    tied, only = _market_selection(d.na_market_ties, "flow")
    if tied:
        _add_flow_ties(b, star, tie_dt, only, fixed("p_fix_flow"))


def _arcs_with_a_floor(b: "_Build") -> pl.DataFrame:
    """``(p, source, sink)`` (Utf8) of the arcs whose profile asks for flow: a fixed or lower-limit profile, and on the arc
    of a one-variable connection, whose flow has a sign, a lower limit above 0 or an upper limit below 0 at some step."""
    d, keys = b.d, ["p", "source", "sink"]

    def arcs(kind: str) -> pl.DataFrame:
        frame = getattr(d, f"process_profile_{kind}", None)
        if not _has_rows(frame):
            return pl.DataFrame(schema=dict.fromkeys([*keys, "f"], pl.Utf8))
        return frame.select(pl.col(c).cast(pl.Utf8) for c in (*keys, "f"))

    lower, upper = arcs("lower"), arcs("upper")
    if lower.height + upper.height > 0 and b.v_flow_back is not None and _has_rows(b.twoway1var_arcs):
        signed = b.twoway1var_arcs.select(pl.col(c).cast(pl.Utf8) for c in keys)
        value = d.p_profile_value.frame.select(pl.col("f").cast(pl.Utf8), "value")
        lower = pl.concat([lower.join(signed, on=keys, how="anti"),
                           lower.join(signed, on=keys, how="semi").join(value.filter(pl.col("value") > 0.0), on="f", how="semi"),
                           upper.join(signed, on=keys, how="semi").join(value.filter(pl.col("value") < 0.0), on="f", how="semi")])
    return pl.concat([arcs("fixed"), lower]).select(keys).unique()


def _add_flow_ties(b: "_Build", star: pl.DataFrame, tie_dt: pl.DataFrame,
                   only: "pl.DataFrame | None", fixed: "pl.DataFrame | None") -> None:
    """The flow ties non_anticipativity_flow of the ``market`` role."""
    from flextool.engine.preprocess.flex_data._fix_caps import fixed_arcs

    d, m = b.d, b.m
    if b.v_flow is None or not _has_rows(d.process_source_sink) or b.pss_dt is None:
        return

    # ─── EQ. ─── non_anticipativity_flow ─────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_flow[p,s,k,d,t] − v_flow_back[p,s,k,d,t] − (v_flow[p,s,k,b,t] − v_flow_back[p,s,k,b,t]) = 0
    #   ∀ (p,s,k) fixed arcs (the arcs into a node; a unit with no output: its arcs from a node) of the processes the
    #     stage fixes the flows of, (d,b) ∈ forecast star, (d,t) ∈ tied steps, (p,s,k,d,t) and (p,s,k,b,t) declared
    #     v_flow cells (a coarse process: the first fine step of each coarse step), (p,s,k,d,t) and (p,s,k,b,t) ∉
    #     p_fix_flow, (p,s,k) ∉ process_profile_fixed ∪ process_profile_lower; v_flow_back only on the 2-way
    #     1-variable arcs (twoway1var_arcs), and of these arcs only the ones whose limit asks for flow are left out:
    #     (p,s,k,f) ∈ process_profile_lower with profile[f,d,t] > 0, or ∈ process_profile_upper with profile[f,d,t] < 0, at
    #     some (d,t) ∈ dt
    #   role market only (na_role: a roll of a stochastic planning stage of a market design)
    # The flows a stage fixes for the later stages are the same in every forecast over its jump or its fixing
    # window, whichever ends later (solve_data/market_tie_cells): the signed flow, as flow_fix_eq holds it.  A cell
    # an earlier stage's fix holds already is held in every forecast by that fix (flow_fix_eq).  An arc with a
    # lower-limit or fixed profile is not tied: its forecasts' floors differ (a tie could be infeasible), and a later
    # stage releases a fix below its own floor anyway (flex_data._fix_caps).  The flow of a one-variable connection has a
    # sign, so its floor is a lower limit above 0 or, for the reverse flow, an upper limit below 0; its other limits only
    # cap a direction, as the upper limit of any other arc does.
    keys = ["p", "source", "sink", "d", "t"]
    arcs = fixed_arcs(d.process_source_sink)
    if only is not None:
        arcs = arcs.filter(pl.col("p").is_in(only["p"].to_list()))
    arcs = arcs.join(_arcs_with_a_floor(b), on=["p", "source", "sink"], how="anti")
    if arcs.height == 0:
        return
    cells = (_utf8_keys(_coarse_flows.domain(b, b.pss_dt.select(keys)).lazy(), ("p", "source", "sink"))
             .join(arcs.lazy().select(pl.col("p").alias("_p"), pl.col("source").alias("_source"),
                                      pl.col("sink").alias("_sink")), on=["_p", "_source", "_sink"], how="semi")
             .select(keys).collect())
    if cells.height == 0:
        return
    over = (cells.join(star, on="d", how="inner")
            .join(tie_dt, on=["d", "t"], how="inner")
            .join(cells.rename({"d": "b"}), on=["p", "source", "sink", "b", "t"], how="semi")
            .select("p", "source", "sink", "d", "b", "t").unique())
    over = _without_fixed(over, fixed, ("p", "source", "sink"))
    if over.height == 0:
        return
    lhs: dict = {"f_d": b.v_flow, "f_b": -_var_view(b.v_flow, "__naf", {"d": "b"})}
    if b.v_flow_back is not None and _has_rows(b.twoway1var_arcs):
        arcs_back = b.twoway1var_arcs.select("p", "source", "sink")
        lhs["k_d"] = -Where(b.v_flow_back, arcs_back)
        lhs["k_b"] = Where(_var_view(b.v_flow_back, "__nafk", {"d": "b"}), arcs_back)
    m.add_cstr("non_anticipativity_flow", over=over.sort("p", "source", "sink", "d", "b", "t"), sense="==",
               lhs_terms=lhs, rhs_terms={})


def _add_reserve_ties(b: "_Build", star: pl.DataFrame, tie_dt: pl.DataFrame,
                      only: "pl.DataFrame | None" = None, fixed: "pl.DataFrame | None" = None) -> None:
    """The reserve ties non_anticipativity_reserve: of every provider when ``only`` is None, else (``(p,)``, the
    ``market`` role's fixed processes) of just those; without the cells of ``fixed`` on either side."""
    # ─── EQ. ─── non_anticipativity_reserve ──────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_reserve[p,r,ud,n,d,t] − v_reserve[p,r,ud,n,b,t] = 0
    #   ∀ (p,r,ud,n) ∈ process_reserve_upDown_node_active, (d,b) ∈ forecast star, (d,t) ∈ tied steps;
    #     role full; role market (na_role): only p the stage fixes the reserve awards of, (p,r,ud,n,d,t) and
    #     (p,r,ud,n,b,t) ∉ p_fix_reserve
    # Reserve offered is the same in every forecast over the tied steps.  A coarse process is tied once per coarse step,
    # at its first fine step (coarse only where each coarse step is wholly tied or untied, as the units online).
    d, m, v_reserve = b.d, b.m, b.v_reserve
    providers = d.process_reserve_upDown_node_active
    if only is not None and _has_rows(providers):
        providers, keep = align_join_dtypes(providers, only.select("p"), ["p"])
        providers = providers.join(keep, on="p", how="semi")
    if v_reserve is not None and _has_rows(providers) \
            and _has_rows(d.reserve_upDown_group):
        over = (providers
                .join(star, how="cross")
                .join(tie_dt, on="d", how="inner")
                .select("p", "r", "ud", "n", "d", "b", "t").unique())
        if b.has_coarse_proc:
            # A coarse process: one row per wholly tied coarse step, at its first fine step.
            keys = ["p", "r", "ud", "n", "d", "t"]
            over = over.join(b.prundt_rows.select(keys), on=keys, how="semi")
        over = _without_fixed(over, fixed, ("p", "r", "ud", "n"))
        if over.height > 0:
            m.add_cstr(
                "non_anticipativity_reserve",
                over      = over,
                sense     = "==",
                lhs_terms = {"v_d":  v_reserve,
                             "v_b": -_var_view(v_reserve, "__nab", {"d": "b"})},
                rhs_terms = {},
            )


def add_invest_constraints(b: "_Build") -> None:
    """Tie investment and divestment across the branches of the shared-investment window."""
    d = b.d
    window = d.pd_non_anticipativity                       # (d, b)
    if not _has_rows(window):
        return
    window = window.with_columns(cast_dim(pl.col("b"), None, "d"))
    if not getattr(d, "recourse_invest", False):
        # Without branching investments there is one investment per period for all branches: nothing to tie
        # (SolveConfig.invest_tie_periods_for gives tie periods only to investments_after_reveal_period).
        return
    m = b.m

    # ─── EQ. ─── non_anticipativity_{invest,divest}_{p,n} ────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_invest[e,d] − v_invest[e,b] = 0,   v_divest[e,d] − v_divest[e,b] = 0
    #   ∀ (d,b) ∈ pd_non_anticipativity, (e,d) and (e,b) ∈ {pd,nd}_{invest,divest}_set,
    #     e = process (p) or node (n); the divest sets hold the periods with pre-existing capacity only
    # Investment and divestment inside the window are the same in every
    # branch.  Divestment must be tied too: under recourse it has a column
    # per branch like investment, and a free divestment would let the net
    # capacity existing + invest − divest differ across branches.
    # pd_non_anticipativity.b holds period labels typed on the branch axis;
    # it is re-typed on the period axis, the axis of the invest sets' d and of
    # the variable view's b.  The (e,b) check drops every pair when the
    # branches have no invest column of their own.
    for name, v, inv_set, ent in (
        ("non_anticipativity_invest_p", b.v_invest_p, d.pd_invest_set, "p"),
        ("non_anticipativity_invest_n", b.v_invest_n, d.nd_invest_set, "n"),
        ("non_anticipativity_divest_p", b.v_divest_p, d.pd_divest_set, "p"),
        ("non_anticipativity_divest_n", b.v_divest_n, d.nd_divest_set, "n"),
    ):
        if v is None or not _has_rows(inv_set):
            continue
        cells = inv_set.select(ent, "d").unique()
        over = cells.join(window, on="d", how="inner")
        if over.height == 0:
            continue
        over = (over
                .join(cells.rename({"d": "b"}), on=[ent, "b"], how="inner")
                .select(ent, "d", "b").unique())
        if over.height == 0:
            continue
        m.add_cstr(
            name,
            over      = over,
            sense     = "==",
            lhs_terms = {"v_d":  v,
                         "v_b": -_var_view(v, "__nab", {"d": "b"})},
            rhs_terms = {},
        )
    # The retirements of model-built capacity inside the window (non_anticipativity_divest_built_{p,n}).
    _retire_built.add_non_anticipativity(b, window)
    # The life extensions inside the window (non_anticipativity_extend_{p,n}).
    _extend.add_non_anticipativity(b, window)
