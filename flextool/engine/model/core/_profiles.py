"""Profile limits of process flows."""

import polars as pl
from polar_high import Param, Sum, Where
from flextool.engine.model import _coarse_flows, _exact, _reserve
from flextool.engine.input._axis_enums import join_aligned, rename_to_axis
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model._common import (
    _availability_factor,
    _connection_procs,
    _entity_rows,
    _has_rows,
    _var_view,
    net_flow,
)
from flextool.engine.model.core import _profile_fees
from flextool.engine.model.core._context import _Build


def _storage_connections(d) -> list[str]:
    """The internal connections of the built-in storages: their charge or discharge profile is kept to one arc
    (``connection__profile_sink``), and their reserve at the node is a net position over both arcs."""
    internal = getattr(d, "storage_internal_entity", None)
    conns = _connection_procs(d)
    if not _has_rows(internal) or conns is None:
        return []
    return sorted(set(internal["e"].cast(pl.Utf8).to_list()) & set(conns["p"].to_list()))


def _of(frame: pl.DataFrame, names: list[str], keep: bool) -> pl.DataFrame:
    """The rows of *frame* whose process is (*keep*) or is not in *names*."""
    inside = pl.col("p").cast(pl.Utf8).is_in(names)
    return frame.filter(inside if keep else ~inside)


def _node_reserve(b: _Build, ud: str, side: str, names: list[str], keep: bool):
    """Σ_r v_reserve[p,r,ud,n] of the processes in (*keep*) or out of *names*, with the reserve node n on the arc's
    *side* (``sink`` / ``source``); None without such reserve."""
    pruna = getattr(b.d, "process_reserve_upDown_node_active", None)
    if b.v_reserve is None or not _has_rows(pruna):
        return None
    sel = _of(pruna.filter(pl.col("ud") == ud), names, keep)
    if sel.height == 0:
        return None
    sel = sel.pipe(rename_to_axis, {"n": side}).select("p", "r", "ud", side)
    return Sum(Where(_var_view(b.v_reserve, f"__prof_{ud}_{side}", {"n": side}, to_axis=True), sel),
               over=("r", "ud"))


def _far_reserves(b: _Build) -> "pl.DataFrame | None":
    """``(p, r, ud, n, source, sink, at_input, conv)``: the active reserves of a unit with an arc for each input and output that a
    profile on the arc (p, source, sink) at its other end holds too, as nothing but the profiled flow can supply or take what
    they change: with *at_input* the arc of the unit's only energy input and n any output, else the arc of its only output and n
    its only input.  ``conv`` = conv_out / conv_in of the two.  Not for a delayed unit, whose input is of other steps."""
    d = b.d
    active = getattr(d, "process_reserve_upDown_node_active", None)
    if b.v_reserve is None or not _has_rows(active):
        return None
    pairs = _reserve._indirect_pairs(d, None)
    if pairs is None:
        return None
    if _has_rows(getattr(d, "process_delayed", None)):
        pairs = join_aligned(pairs, d.process_delayed, on="p", how="anti")
    pairs = pairs.filter(pl.col("source").n_unique().over("p") == 1)
    p_as = {side: pl.col("p").cast(pairs.schema[side]).alias(side) for side in ("source", "sink")}
    one_output = pl.col("sink").n_unique().over("p") == 1
    ends = pl.concat([pairs.select("p", "source", p_as["sink"], n=pl.col("sink"), at_input=True, conv="__conv"),
                      pairs.filter(one_output).select("p", p_as["source"], "sink", n=pl.col("source"), at_input=False,
                                                      conv="__conv")])
    profiled = [idx.select("p", "source", "sink") for idx in (d.process_profile_upper, d.process_profile_lower,
                                                              d.process_profile_fixed) if _has_rows(idx)]
    ends = join_aligned(ends, pl.concat(profiled).unique(), on=["p", "source", "sink"], how="semi")
    far = join_aligned(active.select("p", "r", "ud", "n"), ends, on=["p", "n"], how="inner")
    return far if far.height > 0 else None


def _far_reserve_terms(b: _Build, far: "pl.DataFrame | None", raising: bool) -> dict:
    """The reserves *far* (:func:`_far_reserves`) that raise (*raising*) or lower the profiled flow, in its units: at an output ×
    slope·conv, at an input ÷ (slope·conv), with the curve line that changes the flow most."""
    terms: dict = {}
    if far is None:
        return terms
    for at_input in (True, False):
        rows = far.filter((pl.col("at_input") == at_input) & (pl.col("ud") == ("up" if raising == at_input else "down")))
        if rows.height == 0:
            continue
        grid = _reserve.with_unit_slope(b.d, rows.drop("r", "ud", "at_input").unique().join(b.d.dt, how="cross"),
                                        smallest=not at_input)
        change = pl.col("value") * pl.col("conv")
        dims = ("p", "n", "source", "sink", "d", "t")
        factor = Param(dims, grid.with_columns(value=change if at_input else 1.0 / change).select(*dims, "value"))
        held = Where(b.v_reserve, rows.select("p", "r", "ud", "n").unique())
        terms[f"reserve_{'output' if at_input else 'input'}_end"] = Sum(held * factor, over=("r", "ud", "n"))
    return terms


def _row_arcs(b: _Build, far: "pl.DataFrame | None"
              ) -> "tuple[pl.DataFrame | None, pl.DataFrame | None, pl.DataFrame | None]":
    """``(upper, lower, fixed)``: the arcs ``(p, source, sink, f)`` of the rows profile_flow_upper_limit, _lower_limit and
    _fixed.  A fixed profile is both limits at once, for the flow and its reserve: a fixed arc with an active reserve at one of
    its nodes, or one of *far* (:func:`_far_reserves`), is in the rows of both limits, any other keeps its one equality."""
    d = b.d
    upper, lower, fixed = d.process_profile_upper, d.process_profile_lower, d.process_profile_fixed
    active = getattr(d, "process_reserve_upDown_node_active", None)
    if b.v_reserve is None or not _has_rows(active) or not _has_rows(fixed):
        return upper, lower, fixed
    held = [join_aligned(fixed, active.pipe(rename_to_axis, {"n": side}).select("p", side).unique(), on=["p", side], how="semi")
            for side in ("source", "sink")]
    if far is not None:
        held.append(join_aligned(fixed, far, on=["p", "source", "sink"], how="semi"))
    held = pl.concat(held).unique()
    if held.height == 0:
        return upper, lower, fixed
    upper, lower = (pl.concat([idx, held.select(idx.columns)]) if _has_rows(idx) else held for idx in (upper, lower))
    return upper, lower, join_aligned(fixed, held, on=fixed.columns, how="anti")


def flow_in_service(b: _Build) -> tuple:
    """``(invested, retired)`` of the profile rows: the cached sums of ``_capacity`` (``invested_p`` /
    ``retired_p``), each None where no profiled process has such a term in service."""
    d = b.d
    invested = divested = None
    if b.has_invest_p and _entity_rows(b.cap.alive, "e", d.process_source_sink, "p").height > 0:
        invested = b.cap.invested_p
    if b.has_divest_p or b.has_divest_built_p or b.has_extend_p:
        # The retirements and process_source_sink carry different p vocabularies: cast to the former.
        retired_p = b.cap.retired_frame("p")
        procs = d.process_source_sink.select(pl.col("p").cast(retired_p.schema["p"], strict=False)).unique()
        if (retired_p.join(procs, on="p", how="semi").height > 0 or b.has_divest_built_p
                or b.has_extend_p):
            divested = b.cap.retired_p
    return invested, divested


def flow_limit_terms(b: _Build, idx: pl.DataFrame, invested, divested) -> tuple[dict, object]:
    """``(lhs, rhs)`` of the profile rows over the arcs ``idx`` (``(p, source, sink, f)``) × dt, without the flow
    and the reserve terms: ``lhs`` −profile·av·invested (``invest_neg``) and profile·av·retired (``divest``), ``rhs``
    profile·av·existing_count (``profile_flow_*`` EQ header; av only with availability data)."""
    d = b.d
    rhs = d.p_profile_value * b.cap.existing_count_p
    avail = _availability_factor(d, idx) if d.p_process_availability is not None else None
    if avail is not None:
        rhs = rhs * avail
    lhs: dict = {}
    if invested is not None or divested is not None:
        # Hand-built data may name the profile column "profile" instead of f.
        process_profile_pairs = idx.select("p", "f" if "f" in idx.columns else "profile").unique()
        if "profile" in process_profile_pairs.columns and "f" not in process_profile_pairs.columns:
            process_profile_pairs = process_profile_pairs.pipe(rename_to_axis, {"profile": "f"})
    if invested is not None:
        term = invested * d.p_profile_value
        if avail is not None:
            term = term * avail
        lhs["invest_neg"] = -Where(term, process_profile_pairs)
    if divested is not None:
        term = divested * d.p_profile_value
        if avail is not None:
            term = term * avail
        lhs["divest"] = Where(term, process_profile_pairs)
    return lhs, rhs


def _eq_profiles(b: _Build) -> None:
    """Profile limits of process flows."""
    if not b.has_profile:
        return
    d = b.d

    # ─── EQ. ─── profile_flow_{upper_limit,lower_limit,fixed} ────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # net[p,s,k,d,t] ± (Σ_r v_reserve[p,r,k,d,t] + Σ_r v_reserve[p,r,s,d,t] · φ[p,s,k,d,t])
    #   − profile[f,d,t]·av[p,d,t]·invested[p,d]
    #   + profile[f,d,t]·av[p,d,t]·retired[p,d]
    #   ≤ / ≥ / =  profile[f,d,t] · av[p,d,t] · existing_count[p,d]
    #   ± Σ_r Σ_o v_reserve[p,r,o,d,t] · φ_o   on the left where (p,s,k) is an arc of a unit with an arc for each input and output:
    #     o its outputs, φ_o = slope[p,d,t] · conv_out[p,o] / conv_in[p,s]     (p,s,k) = (p,s,p) its only energy input
    #     o its input,   φ_o = conv_in[p,o] / (slope[p,d,t] · conv_out[p,k])   (p,s,k) = (p,p,k) its only output, one input
    #   ∀ (p,s,k,f) ∈ process_profile_{upper,lower,fixed}, (d,t) ∈ dt;  an arc of process_profile_fixed with one of these
    #     reserves active: in the ≤ and the ≥ rows instead of the = row
    #   net = v_flow − v_flow_back on the arc of a one-variable connection, v_flow on any other arc (_common.net_flow)
    # Bounds a flow by a profile times the built capacity, in units of unitsize.  A connection profile is on every arc
    # of the connection (the one arc of a one-variable connection carries both directions: the profile bounds the net
    # flow from its first node to its second), except a built-in storage's charge or discharge profile: only the arc into S|state or into
    # its node (connection__profile_sink).  av = availability, 1 for
    # processes without availability data.  The upper limit adds the reserve that raises the arc's flow
    # (up at the sink; down at a unit's source), the lower limit subtracts the reserve that lowers it (down
    # at the sink; up at a unit's source); a source-side reserve is converted to the arc's flow by φ (1
    # where v_flow is the input, 1/slope on a direct unit's input→output arc).  A fixed profile is both limits at once: a
    # fixed flow has no headroom, so without a fee its reserve is 0 in both directions, and with one the reserve beyond the
    # profile pays it.  An equality beside the two rows would charge that reserve a second time on the other side.
    # The reserve at the other end of a unit counts where nothing but the profiled flow can supply or take what it changes
    # (_far_reserves; slope: the curve line of a piecewise_linear unit that changes the flow most; not for a delayed unit).  A
    # second input could replace the profiled one, and other outputs give what a cut of the input takes.
    # The invest/divest terms are restricted to the (p,f) pairs of the method's set.
    # A connection's row has the reserve at the arc's sink; its reserve at the source, and every reserve of a built-in
    # storage's connection, is in profile_flow_*_limit_reserve.  On a two-way connection's arc the row is conservative: it
    # does not count the opposite flow that the reserve can stop.
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    # A compliance fee on a hard side (fee_above of an upper_limit or fixed row, fee_below of a lower_limit or fixed
    # row) adds − Σ_tier vq_profile_flow_above / + Σ_tier vq_profile_flow_below to the row (_profile_fees, its EQ
    # header); without a fee the rows are as above.
    # The cached sums of _capacity, present only where a period is in service (no term over an empty domain).
    invested, divested = flow_in_service(b)
    far = _far_reserves(b)
    upper, lower, fixed = _row_arcs(b, far)
    relax = _profile_fees.flow_plan(b).relax_terms
    storage_conns = _storage_connections(d)
    up_to_sink, down_to_sink = b.reserve_up_to_sink, b.reserve_down_to_sink
    if storage_conns and any(_has_rows(idx) and _of(idx, storage_conns, True).height > 0
                             for idx in (upper, lower)):
        # A built-in storage's profile rows hold no reserve: its net reserve gets rows of its own below.
        up_to_sink = _node_reserve(b, "up", "sink", storage_conns, False)
        down_to_sink = _node_reserve(b, "down", "sink", storage_conns, False)
    reserve_down = -down_to_sink if down_to_sink is not None else None
    source_terms = {
        "profile_flow_upper_limit": {**b.reserve_down_at_source, **_far_reserve_terms(b, far, True)},
        "profile_flow_lower_limit": {f"{k}_neg": -v for k, v in {**b.reserve_up_at_source,
                                                                 **_far_reserve_terms(b, far, False)}.items()},
    }
    for idx, name, sense, reserve_label, reserve in (
        (upper, "profile_flow_upper_limit", "<=", "reserve",     up_to_sink),
        (lower, "profile_flow_lower_limit", ">=", "reserve_neg", reserve_down),
        (fixed, "profile_flow_fixed",       "==", None,          None),
    ):
        if not _has_rows(idx):
            continue
        over = idx.join(d.dt, how="cross")
        cap_lhs, rhs = flow_limit_terms(b, idx, invested, divested)
        lhs: dict = {"flow": net_flow(b, idx), **cap_lhs}
        if reserve is not None:
            lhs[reserve_label] = reserve
        lhs.update(source_terms.get(name, {}))
        lhs.update(relax(name))
        _coarse_flows.add_cstr(
            b, name,
            over      = over,
            sense     = sense,
            lhs_terms = lhs,
            rhs_terms = {"limit": rhs},
        )
    _eq_connection_profile_reserve(b, storage_conns, invested, divested, upper, lower)


def _eq_connection_profile_reserve(b: _Build, storage_conns: list[str], invested, divested, upper, lower) -> None:
    """profile_flow_{upper,lower}_limit_reserve over the arcs *upper* and *lower* (:func:`_row_arcs`): the net reserve of a
    connection within its profile, at the arc's source and for a built-in storage (*storage_conns*) at its node (EQ. header in
    :func:`_add_profile_reserve_rows`)."""
    d = b.d
    conns = _connection_procs(d)
    if conns is None:
        return
    names = conns["p"].to_list()
    reverse = d.process_source_sink.select("p", pl.col("sink").alias("source"), pl.col("source").alias("sink"))

    for idx, name, sense in ((upper, "profile_flow_upper_limit_reserve", "<="),
                             (lower, "profile_flow_lower_limit_reserve", ">=")):
        if not _has_rows(idx):
            continue
        for side in ("sink", "source"):
            ud = "up" if (side == "sink") == (sense == "<=") else "down"
            holders = storage_conns if side == "sink" else names
            reserve = _node_reserve(b, ud, side, holders, True)
            if reserve is None:
                continue
            at_node = (d.process_reserve_upDown_node_active.filter(pl.col("ud") == ud).pipe(rename_to_axis, {"n": side})
                       .select("p", side).unique())
            rows = join_aligned(_of(idx, holders, True), at_node, on=["p", side], how="semi")
            for two_way in (True, False):
                part = join_aligned(rows, reverse, on=["p", "source", "sink"], how="semi" if two_way else "anti")
                if two_way and sense == ">=" and b.v_exact_forward is not None:
                    switched = join_aligned(part, b.exact_arcs, on=["p", "source", "sink"], how="inner")
                    if switched.height > 0:
                        _add_profile_reserve_rows(b, name, sense, switched, side, two_way, reserve, invested, divested)
                        part = join_aligned(part, switched, on=["p", "source", "sink"], how="anti")
                if part.height > 0:
                    _add_profile_reserve_rows(b, name, sense, part, side, two_way, reserve, invested, divested)


def _add_profile_reserve_rows(b: _Build, name: str, sense: str, part: pl.DataFrame, side: str, two_way: bool, reserve,
                              invested, divested) -> None:
    """The rows *name* of the arcs *part* with the *reserve* at their *side*; *two_way*: each has an opposite arc.  With a column
    ``forward`` (``_exact.exact_arcs``) the arcs are of connections set to one direction per step."""
    d = b.d

    # ─── EQ. ─── profile_flow_{upper,lower}_limit_reserve ────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # A connection p with a profile f on its arc (p,s,k) and a reserve at the node n of one side of the arc:  x = net[p,s,k]
    # (as in profile_flow_*), y = v_flow[p,k,s] the flow of the opposite arc where p has one, slope = slope[p,d,t] on an
    # efficiency arc, else 1 (an arc draws slope · flow at its source).
    # K·P = profile[f,d,t]·av[p,d,t]·(existing_count[p,d] + invested[p,d] − retired[p,d]) as in profile_flow_*.
    #   n = s:  x − y/slope + Σ_r v_reserve[p,r,down,s]/slope  ≤ K·P              (upper)
    #           x − y/slope − Σ_r v_reserve[p,r,up,s]/slope    ≥ K·P − K/slope    (lower)
    #   n = k:  x − slope·y + Σ_r v_reserve[p,r,up,k]          ≤ K·P              (upper)
    #           x − slope·y − Σ_r v_reserve[p,r,down,k]        ≥ K·P − slope·K    (lower)
    #   ∀ (p,s,k,f) ∈ process_profile_{upper,lower} with p a connection that holds that reserve at n, (d,t) ∈ dt;  n = k only
    #   for a built-in storage's connection (its reserve is at its node X, never at S|state);  K = av·(existing_count +
    #   invested − retired);  without an opposite arc (one-way, one-variable) no y and no K term on the right;  an exact
    #   connection (one direction per step) has Ū·(1 − v_exact_forward[p,d,t]) for K in the K term where (p,s,k) is its forward
    #   arc and Ū·v_exact_forward[p,d,t] where it is the reverse one, Ū = _exact.exact_bound of (p,k,s)
    #   process_profile_{upper,lower} with the fixed arcs that hold reserve, as in profile_flow_*
    #   a compliance fee on the hard side adds − Σ_tier vq_profile_flow_above (upper) / + Σ_tier vq_profile_flow_below
    #   (lower) to the row, as to the profile row itself (_profile_fees)
    # After the reserve is used the profiled flow stays within its profile.  Drawing more at s (downward reserve) stops the
    # opposite flow and then raises x up to its limit; drawing less there (upward) lowers x to its limit and then raises the
    # opposite flow up to the capacity K.  At k the same with upward and downward exchanged.  One change of the flow serves
    # the upward reserve at one end and the downward one at the other, so each has a row of its own.  The profile rows
    # themselves (profile_flow_*) hold the other connections' reserve at k.  The opposite flow of an exact connection can only
    # rise while the connection is set to that direction (connection_reserve_* holds what is built).

    # The reserve, the opposite arc's flow and its capacity, in units of this arc's flow.
    slope = _source_slope(d, part)
    factor = slope if side == "sink" else Param(slope.dims, slope.frame.with_columns(value=1.0 / pl.col("value")))
    switched = "forward" in part.columns
    pairs = part.select("p", "f" if "f" in part.columns else "profile").unique()
    if "f" not in pairs.columns:
        pairs = pairs.pipe(rename_to_axis, {"profile": "f"})
    avail = _availability_factor(d, part) if d.p_process_availability is not None else None
    lhs: dict = {"flow": net_flow(b, part)}
    if two_way:
        other = _var_view(b.v_flow, "__other_arc", {"source": "sink", "sink": "source"})
        lhs["other_arc_neg"] = -Where(other * factor, part.select("p", "source", "sink"))
    lhs["reserve" if sense == "<=" else "reserve_neg"] = (
        (reserve if side == "sink" else reserve * factor) * (1.0 if sense == "<=" else -1.0))
    rhs = d.p_profile_value * b.cap.existing_count_p
    if avail is not None:
        rhs = rhs * avail
    rhs_terms: dict = {"limit": rhs}
    for key, value, sign in (("profile", d.p_profile_value, 1.0),
                             *((("free_other", factor, -1.0),) if sense == ">=" and two_way and not switched else ())):
        if key == "free_other":
            other_cap = factor * b.cap.existing_count_p
            rhs_terms["other_capacity_neg"] = -(other_cap * avail if avail is not None else other_cap)
        if invested is not None:
            term = invested * value
            if avail is not None:
                term = term * avail
            lhs[f"invest_{key}"] = -sign * Where(term, pairs)
        if divested is not None:
            term = divested * value
            if avail is not None:
                term = term * avail
            lhs[f"divest_{key}"] = sign * Where(term, pairs)
    for forward in (True, False) if switched else ():
        arcs = part.filter(pl.col("forward") == forward).select("p", source="sink", sink="source").unique()
        if arcs.height == 0:
            continue
        bound = _exact.exact_bound(d, arcs)
        other_cap = Param(bound.dims, bound.frame.select("p", "d", "t", "value", source="sink", sink="source")) * factor
        lhs[f"switch_{'forward' if forward else 'reverse'}"] = b.v_exact_forward * other_cap * (-1.0 if forward else 1.0)
        if forward:
            rhs_terms["other_capacity_neg"] = -other_cap
    lhs.update(_profile_fees.flow_plan(b).relax_terms(name))
    _coarse_flows.add_cstr(b, name, over=part.drop("forward", strict=False).join(d.dt, how="cross"), sense=sense, lhs_terms=lhs,
                           rhs_terms=rhs_terms)


def _source_slope(d, rows: pl.DataFrame) -> Param:
    """``[p, d, t]``: the power that each connection of *rows* draws at an arc's source per unit of the arc's flow (its slope
    on an efficiency arc, else 1)."""
    procs = rows.select(pl.col("p").cast(pl.Utf8)).unique()
    eff = getattr(d, "process_source_sink_eff", None)
    grid = procs.join(d.dt.select("d", "t"), how="cross")
    if d.p_slope is not None and _has_rows(eff):
        slope = (promote_param_to_dt(d.p_slope, d.dt).collect()
                 .select(pl.col("p").cast(pl.Utf8), pl.col("d"), pl.col("t"), pl.col("value").alias("__s"))
                 .filter(pl.col("p").is_in(eff["p"].cast(pl.Utf8).unique().to_list())))
        grid = grid.join(slope, on=["p", "d", "t"], how="left")
    else:
        grid = grid.with_columns(pl.lit(None, pl.Float64).alias("__s"))
    frame = grid.select("p", "d", "t", value=pl.col("__s").fill_null(1.0))
    dtype = rows.schema["p"]
    return Param(("p", "d", "t"), frame.with_columns(pl.col("p").cast(dtype)))
