"""Profile limits of process flows."""

from itertools import product
from typing import NamedTuple

import polars as pl
from polar_high import Param, Sum, Where
from flextool import run_warnings
from flextool.engine.model import _coarse_flows, _exact, _fixed_shares, _online, _reserve, _unit_floors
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
from flextool.engine.preprocess.params._coarse import ordered_sum
from flextool.engine.preprocess.params._profile_fees import fixed_arcs_without_fee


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


FLATTEST, STEEPEST = "flattest", "steepest"


class _UnitRow(NamedTuple):
    """A row of ``unit_profiles_reserve_more`` or ``_less`` (their EQ header) at every step: its unit and label, its line of the
    unit's curve (:data:`FLATTEST`, :data:`STEEPEST` or a segment; the slope of a unit without a curve in the first two), and its
    coefficients.  Those of an output are times the slope of the row."""

    p: str
    case: str
    line: str
    flows: "dict[tuple[str, str], float]"          # (side of the arc, node) -> coefficient
    held: "dict[tuple[str, str], float]"           # (ud, node) -> coefficient
    limits: "dict[tuple[str, str, str], float]"    # (side of the arc, node, profile) -> coefficient
    capacity: float                                # of the unit's capacity, 0: not in the row
    online: bool                                   # the capacity is that of the units online


def unit_ends(d) -> "dict[str, dict[str, dict[str, float]]]":
    """``{unit: {"source": {input node: conversion_flow_coeff}, "sink": {output node: …}}}`` of the units with an arc for each
    input and output (``_reserve._indirect_flows``: the flows that the conversion counts), without the delayed ones, whose input is
    of other steps, and those with a negative coefficient."""
    flows = _reserve._indirect_flows(d, None)
    if flows is None:
        return {}
    delayed = getattr(d, "process_delayed", None)
    left_out = set(delayed["p"].cast(pl.Utf8).to_list()) if _has_rows(delayed) else set()
    ends: dict = {}
    for side, frame, coef in (("source", flows[0], "__in"), ("sink", flows[1], "__out")):
        for p, n, value in frame.select("_p", f"_{side}", coef).unique().collect().iter_rows():
            ends.setdefault(p, {"source": {}, "sink": {}})[side][n] = value
            if value < 0.0:
                left_out.add(p)
    return {p: ends[p] for p in sorted(ends.keys() - left_out)}


def reserve_holders(d) -> pl.DataFrame:
    """``(p, r, ud, n)`` (Utf8): the active reserve relationships that may hold reserve, those with a ``max_share`` above 0."""
    active, share = getattr(d, "process_reserve_upDown_node_active", None), d.p_process_reserve_upDown_node_max_share
    keys = ["p", "r", "ud", "n"]
    if not _has_rows(active) or share is None:
        return pl.DataFrame(schema=dict.fromkeys(keys, pl.Utf8))
    some = share.frame.filter(pl.col("value") > 0.0).select(pl.col(k).cast(pl.Utf8) for k in keys)
    return active.select(pl.col(k).cast(pl.Utf8) for k in keys).join(some, on=keys, how="semi").unique().sort(keys)


def links_without_headroom(d, fixed: pl.DataFrame) -> "list[tuple[str, str, str, str]]":
    """``(r, ud, p, n)``: the reserve links that the profile rows leave at 0, as nothing that their reserve would change can change.
    ``fixed`` ``(p, source, sink)``: the arcs with a fixed profile and no fee.  The flow at the node is one (of a connection: all its
    flows), or all flows at the other end of a unit are, and at an input the other inputs without that reserve."""
    still = set(fixed.iter_rows())
    links = reserve_holders(d).join(fixed.select("p").unique(), on="p", how="semi").select("p", "r", "ud", "n").rows()
    if not links:
        return []
    arcs: dict = {}
    for arc in d.process_source_sink.select(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink")).iter_rows():
        arcs.setdefault(arc[0], []).append(arc)
    ends, held_at = unit_ends(d), {(p, ud, n) for p, _r, ud, n in links}

    def tied(p: str, ud: str, n: str) -> bool:
        inputs, outputs = (ends.get(p, {}).get(side, {}) for side in ("source", "sink"))
        if n in outputs and inputs and all((p, i, p) in still for i in inputs):
            return True
        others = [(p, i, p) for i in inputs if (p, ud, i) not in held_at]
        return n in inputs and bool(outputs) and all(arc in still for arc in (*((p, p, o) for o in outputs), *others))

    def dead(p: str, ud: str, n: str) -> bool:
        own = [arc for arc in arcs.get(p, ()) if n in arc[1:]]
        return bool(own) and all(arc in still for arc in own) or tied(p, ud, n)

    return [(r, ud, p, n) for p, r, ud, n in links if dead(p, ud, n)]


def warn_links_without_headroom(d, source) -> None:
    """Name (W-0113, each link once per run) the reserve links that can hold nothing because of a fixed profile without a fee
    (:func:`links_without_headroom`), a storage's as the user's own."""
    if not _has_rows(d.process_profile_fixed) or not _has_rows(getattr(d, "process_reserve_upDown_node_active", None)):
        return
    internal = getattr(d, "storage_internal_entity", None)
    owner = dict(internal.select(pl.col("e", "storage").cast(pl.Utf8)).iter_rows()) if _has_rows(internal) else {}
    names = [(r, ud, owner[p]) if p in owner else (r, ud, p, n) for r, ud, p, n in links_without_headroom(d, fixed_arcs_without_fee(source))]
    run_warnings.warn_grouped("W-0113", sorted(names), per_run=True)


def _unit_reserve_rows(b: _Build) -> "dict[bool, list[_UnitRow]]":
    """The rows of ``unit_profiles_reserve_more`` (True) and ``_less`` (False)."""
    d, rows = b.d, {True: [], False: []}
    profiles = {upper: [idx for idx in (idx, d.process_profile_fixed) if _has_rows(idx)]
                for upper, idx in ((True, d.process_profile_upper), (False, d.process_profile_lower))}
    if b.v_reserve is None or not (profiles[True] or profiles[False]):
        return rows
    held_at: dict = {}
    for p, ud, n in reserve_holders(d).select("p", "ud", "n").iter_rows():
        held_at.setdefault((p, ud), set()).add(n)
    ends = {p: sides for p, sides in unit_ends(d).items() if (p, "up") in held_at or (p, "down") in held_at}
    if not ends:
        return rows

    def by_flow(frames) -> dict:
        """``{(unit, side of the arc, node): [profiles]}`` of the arcs ``(p, source, sink, f)``."""
        out: dict = {}
        for frame in frames:
            of = frame.select(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink", "f")).filter(pl.col("p").is_in(list(ends)))
            for p, source, sink, f in of.unique().sort("p", "source", "sink", "f").iter_rows():
                out.setdefault((p, "source", source) if sink == p else (p, "sink", sink), []).append(f)
        return out

    limit = {upper: by_flow(frames) for upper, frames in profiles.items()}
    fee_below = getattr(d, "p_process_profile_fee_below", None)
    paid = by_flow([fee_below.frame]) if fee_below is not None else {}
    segments = d.p_piecewise_slope.frame.select(pl.col("p", "seg").cast(pl.Utf8)).unique().sort("p", "seg") if b.has_piecewise else None
    lines = {} if segments is None else {p: part["seg"].to_list() for (p,), part in segments.group_by("p")}
    online = {str(p) for _kind, _idx, of, *_vars in _online.uc_classes(b) for p in of["p"].cast(pl.Utf8).to_list()}

    def choices(more: bool, p: str, side: str, flows: "dict[str, float]") -> list:
        """Per flow with its coefficient, the limits that it may be at: its profiles, and None for a lower limit that is 0 instead.
        They are upper limits where the coefficient is positive in a row of *more*, or negative in one of less."""
        out = []
        for n, coef in sorted(flows.items()):
            upper = (coef > 0.0) == more
            own = limit[upper].get((p, side, n), [])
            at_0 = not upper and (not own or bool(set(own) & set(paid.get((p, side, n), []))))
            out.append([*(((side, n, f), coef) for f in own), *([None] if at_0 else [])])
        return out

    for (p, ud), nodes in sorted(held_at.items()):
        for end, other in (("sink", "source"), ("source", "sink")):
            held = {n: c for n, c in ends.get(p, {}).get(end, {}).items() if n in nodes}
            if not held:
                continue
            more, there = (end == "sink") == (ud == "up"), ends[p][other]
            # The inputs without this reserve can give way or take over; the outputs without it are kept.
            free = {n: -c for n, c in ends[p]["source"].items() if n not in held} if end == "source" else {}
            sign = 1.0 if more else -1.0
            base = ({("source", n): c for n, c in there.items()} if end == "sink" else
                    {**{("sink", n): c for n, c in there.items()}, **{("source", n): c for n, c in free.items()}})
            row = dict(p=p, line=FLATTEST if more or end == "source" else STEEPEST, flows=base, held={(ud, n): sign * c for n, c in sorted(held.items())})
            count = 0
            for level in (0.0, *(sorted(set(there.values())) if more and end == "source" else ())):
                beyond = {n: c - level for n, c in there.items() if c != level}
                for picks in product(*choices(more, p, other, beyond), *choices(more, p, "source", free)):
                    limits = dict(pick for pick in picks if pick is not None)
                    if not limits or (level == 0.0 and not any(side == other for side, *_rest in limits)):
                        continue
                    count += 1
                    row.update(limits=limits, capacity=level)
                    label = f"{'output' if end == 'sink' else 'input'}_{count}"
                    rows[more].append(_UnitRow(case=label, online=False, **row))
                    if level and p in online:
                        rows[more].append(_UnitRow(case=f"{label}_online", online=True, **row))
                    if more and end == "sink":
                        outputs = {("sink", n): c for n, c in ends[p]["sink"].items()}
                        rows[more] += [_UnitRow(case=f"{label}_line_{g}", online=False, **{**row, "line": g, "flows": outputs})
                                       for g in lines.get(p, ())]
    return rows


def _row_arcs(b: _Build, unit_rows: "dict[bool, list[_UnitRow]]"
              ) -> "tuple[pl.DataFrame | None, pl.DataFrame | None, pl.DataFrame | None]":
    """``(upper, lower, fixed)``: the arcs ``(p, source, sink, f)`` of the rows profile_flow_upper_limit, _lower_limit and
    _fixed.  A fixed profile is both limits at once, for the flow and its reserve: a fixed arc with an active reserve at one of
    its nodes, or a limit of one of the *unit_rows*, is in the rows of both limits, any other keeps its one equality."""
    d = b.d
    upper, lower, fixed = d.process_profile_upper, d.process_profile_lower, d.process_profile_fixed
    active = getattr(d, "process_reserve_upDown_node_active", None)
    if b.v_reserve is None or not _has_rows(active) or not _has_rows(fixed):
        return upper, lower, fixed
    held = [join_aligned(fixed, active.pipe(rename_to_axis, {"n": side}).select("p", side).unique(), on=["p", side], how="semi")
            for side in ("source", "sink")]
    used = {(row.p, side, n, f) for rows in unit_rows.values() for row in rows for side, n, f in row.limits}
    if used:
        held.append(join_aligned(fixed, _arc_frame(fixed, sorted(used), ("f",)), on=["p", "source", "sink", "f"], how="semi"))
    held = pl.concat(held).unique()
    if held.height == 0:
        return upper, lower, fixed
    upper, lower = (pl.concat([idx, held.select(idx.columns)]) if _has_rows(idx) else held for idx in (upper, lower))
    return upper, lower, join_aligned(fixed, held, on=fixed.columns, how="anti")


def _arc_frame(like: pl.DataFrame, rows: "list[tuple]", more: "tuple[str, ...]") -> pl.DataFrame:
    """``(p, source, sink, *more)`` in the dtypes of *like* of the *rows* ``(unit, side of the arc, node, *more)``."""
    data = [((p, n, p) if side == "source" else (p, p, n)) + tuple(rest) for p, side, n, *rest in rows]
    return pl.DataFrame(data, schema={c: like.schema[c] for c in ("p", "source", "sink", *more)}, orient="row")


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
    #   ∀ (p,s,k,f) ∈ process_profile_{upper,lower,fixed}, (d,t) ∈ dt;  an arc of process_profile_fixed with one of these
    #     reserves active, or in a row unit_profiles_reserve_*: in the ≤ and the ≥ rows instead of the = row
    #   net = v_flow − v_flow_back on the arc of a one-variable connection, v_flow on any other arc (_common.net_flow)
    # Bounds a flow by a profile times the built capacity, in units of unitsize.  A connection profile is on every arc
    # of the connection (the one arc of a one-variable connection carries both directions: the profile bounds the net
    # flow from its first node to its second), except a built-in storage's charge or discharge profile: only the arc into S|state or into
    # its node (connection__profile_sink).  av = availability, 1 for
    # processes without availability data.  The upper limit adds the reserve that raises the arc's flow
    # (up at the sink; down at a unit's source), the lower limit subtracts the reserve that lowers it (down
    # at the sink; up at a unit's source); a source-side reserve is converted to the arc's flow by φ (1
    # where v_flow is the input, 1/slope on a direct unit's input→output arc).  One change of a unit serves the reserve at both its
    # ends, so where a direct unit holds both that raise (lower) its flow, the one at its source is in
    # profile_flow_*_limit_reserve; the reserve at the other end of a unit with an arc for each input and output is in
    # unit_profiles_reserve_*.  A fixed profile is both limits at once: a
    # fixed flow has no headroom, so without a fee its reserve is 0 in both directions, and with one the reserve beyond the
    # profile pays it.  An equality beside the two rows would charge that reserve a second time on the other side.
    # The invest/divest terms are restricted to the (p,f) pairs of the method's set.
    # A connection's row has the reserve at the arc's sink; its reserve at the source, and every reserve of a built-in
    # storage's connection, is in profile_flow_*_limit_reserve.  On a two-way connection's arc the row is conservative: it
    # does not count the opposite flow that the reserve can stop.
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    # A compliance fee on a hard side (fee_above of an upper_limit or fixed row, fee_below of a lower_limit or fixed
    # row) adds − Σ_tier vq_profile_flow_above / + Σ_tier vq_profile_flow_below to the row (_profile_fees, its EQ
    # header); without a fee the rows are as above.
    # The arcs with a fixed_flow_share: one row, at the node with the largest share, divided by it; a row with a fee stays at its own node
    #   (_fixed_shares.limits_at_one_node).
    # The cached sums of _capacity, present only where a period is in service (no term over an empty domain).
    invested, divested = flow_in_service(b)
    unit_rows = _unit_reserve_rows(b)
    upper, lower, fixed = _row_arcs(b, unit_rows)
    relax = _profile_fees.flow_plan(b).relax_terms
    storage_conns = _storage_connections(d)
    up_to_sink, down_to_sink = b.reserve_up_to_sink, b.reserve_down_to_sink
    if storage_conns and any(_has_rows(idx) and _of(idx, storage_conns, True).height > 0
                             for idx in (upper, lower)):
        # A built-in storage's profile rows hold no reserve: its net reserve gets rows of its own below.
        up_to_sink = _node_reserve(b, "up", "sink", storage_conns, False)
        down_to_sink = _node_reserve(b, "down", "sink", storage_conns, False)
    reserve_down = -down_to_sink if down_to_sink is not None else None
    both_ends = {True: _direct_arcs_with_both(b, upper, "up", "down"), False: _direct_arcs_with_both(b, lower, "down", "up")}
    for idx, name, sense, reserve_label, reserve, at_source, apart in (
        (upper, "profile_flow_upper_limit", "<=", "reserve",     up_to_sink,   b.reserve_down_at_source, both_ends[True]),
        (lower, "profile_flow_lower_limit", ">=", "reserve_neg", reserve_down, b.reserve_up_at_source,   both_ends[False]),
        (fixed, "profile_flow_fixed",       "==", None,          None,         {},                       None),
    ):
        if not _has_rows(idx):
            continue
        over = idx.join(d.dt, how="cross")
        cap_lhs, rhs = flow_limit_terms(b, idx, invested, divested)
        lhs: dict = {"flow": net_flow(b, idx), **cap_lhs}
        if reserve is not None:
            lhs[reserve_label] = reserve
        if apart is not None:
            keep = join_aligned(idx, apart, on=["p", "source", "sink"], how="anti").select("p", "source").unique()
            at_source = {key: Where(term, keep) for key, term in at_source.items()} if keep.height > 0 else {}
        lhs.update(at_source if sense == "<=" else {f"{key}_neg": -term for key, term in at_source.items()})
        lhs.update(relax(name.removeprefix("profile_flow_")))
        over, lhs, limit = _fixed_shares.limits_at_one_node(b, over, lhs, {"limit": rhs})
        _coarse_flows.add_cstr(b, name, over=over, sense=sense, lhs_terms=lhs, rhs_terms=limit)
    _eq_net_profile_reserve(b, storage_conns, both_ends, invested, divested, upper, lower)
    _eq_two_profiles_reserve(b, storage_conns, invested, divested, upper, lower)
    _eq_unit_profiles_reserve(b, unit_rows, invested, divested)


def _direct_arcs_with_both(b: _Build, idx: "pl.DataFrame | None", at_sink: str, at_source: str) -> "pl.DataFrame | None":
    """``(p, source, sink)`` of the arcs of *idx* from an input to an output of a unit that holds reserve *at_sink* at the output
    and *at_source* at the input; None without."""
    units, active = _unit_floors.all_unit_arcs(b.d), getattr(b.d, "process_reserve_upDown_node_active", None)
    if b.v_reserve is None or units is None or not _has_rows(idx) or not _has_rows(active):
        return None
    name = {c: pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink")}
    arcs = idx.select("p", "source", "sink").unique().filter((name["source"] != name["p"]) & (name["sink"] != name["p"]))
    arcs = join_aligned(arcs, units, on=["p", "source", "sink"], how="semi")
    for side, ud in (("sink", at_sink), ("source", at_source)):
        arcs = join_aligned(arcs, _reserve_nodes(b, ud, side), on=["p", side], how="semi")
    return arcs if arcs.height > 0 else None


def _eq_net_profile_reserve(b: _Build, storage_conns: list[str], both_ends: "dict[bool, pl.DataFrame | None]", invested, divested,
                            upper, lower) -> None:
    """profile_flow_{upper,lower}_limit_reserve over the arcs *upper* and *lower* (:func:`_row_arcs`): the net reserve of a
    connection within its profile, at the arc's source and for a built-in storage (*storage_conns*) at its node, and the reserve
    at the source of a unit's arc in *both_ends* (EQ. header in :func:`_add_profile_reserve_rows`)."""
    conns = _connection_procs(b.d)
    names = [] if conns is None else conns["p"].to_list()
    for idx, name, sense in ((upper, "profile_flow_upper_limit_reserve", "<="),
                             (lower, "profile_flow_lower_limit_reserve", ">=")):
        if not _has_rows(idx):
            continue
        parts = []
        for side in ("sink", "source"):
            ud = "up" if (side == "sink") == (sense == "<=") else "down"
            holders = storage_conns if side == "sink" else names
            reserve = _node_reserve(b, ud, side, holders, True)
            if reserve is None:
                continue
            rows = join_aligned(_of(idx, holders, True), _reserve_nodes(b, ud, side), on=["p", side], how="semi")
            parts += [(part, side, opposite, reserve) for opposite, part in _by_opposite_flow(b, rows)]
        units = both_ends[sense == "<="]
        if units is not None:
            reserve = _node_reserve(b, "down" if sense == "<=" else "up", "source", units["p"].cast(pl.Utf8).to_list(), True)
            parts.append((join_aligned(idx, units, on=["p", "source", "sink"], how="semi"), "source", "none", reserve))
        if parts:
            _add_profile_reserve_rows(b, name, sense, parts, invested, divested)
        for kind, _idx, online_set, v_online, *_events in _online.uc_classes(b) if sense == ">=" else ():
            switched_off = [(join_aligned(part, online_set, on="p", how="semi"), side, opposite, reserve)
                            for part, side, opposite, reserve in parts if opposite != "none"]
            switched_off = [part for part in switched_off if part[0].height > 0]
            if switched_off:
                _add_profile_reserve_rows(b, f"{name}_online_{kind}", sense, switched_off, invested, divested, v_online)


def _reserve_nodes(b: _Build, ud: str, side: str) -> pl.DataFrame:
    """``(p, <side>)``: the processes with an active reserve *ud* and its node, as the *side* of an arc."""
    return (b.d.process_reserve_upDown_node_active.filter(pl.col("ud") == ud).pipe(rename_to_axis, {"n": side})
            .select("p", side).unique())


def _by_opposite_flow(b: _Build, rows: pl.DataFrame) -> "list[tuple[str, pl.DataFrame]]":
    """The arcs *rows* of connections by what their opposite flow can do after a reserve is used: ``none`` (no opposite arc),
    ``switched`` (one direction per step), ``shared`` (a storage whose two flows share the capacity) or ``free``."""
    d, on = b.d, ["p", "source", "sink"]
    reverse = d.process_source_sink.select("p", pl.col("sink").alias("source"), pl.col("source").alias("sink"))
    combined = getattr(d, "storage_combined_limit", None)
    names = combined["p"].cast(pl.Utf8).to_list() if _has_rows(combined) else []
    two_way = join_aligned(rows, reverse, on=on, how="semi")
    out = [("none", join_aligned(rows, reverse, on=on, how="anti")), ("shared", _of(two_way, names, True))]
    free = _of(two_way, names, False)
    if b.v_exact_forward is not None:
        out.append(("switched", join_aligned(free, b.exact_arcs, on=on, how="semi")))
        free = join_aligned(free, b.exact_arcs, on=on, how="anti")
    return [(kind, part) for kind, part in (*out, ("free", free)) if part.height > 0]


def _capacity_terms(b: _Build, label: str, coef: Param, arcs: pl.DataFrame, invested, divested,
                    available: bool = True) -> tuple[dict, dict]:
    """``(lhs, rhs)`` of coef · av·(existing_count + invested − retired) on the right side of rows over *arcs*, without av where
    not *available*; *coef* has the dims that tell the rows it is for."""
    d = b.d
    avail = _availability_factor(d, arcs) if available and d.p_process_availability is not None else None
    lhs: dict = {}
    for key, count, sign in (("invest", invested, -1.0), ("divest", divested, 1.0)):
        if count is not None:
            term = count * coef
            lhs[f"{key}_{label}"] = Where(term if avail is None else term * avail, arcs) * sign
    rhs = coef * b.cap.existing_count_p
    return lhs, {label: rhs if avail is None else rhs * avail}


def _on_arcs(param: Param, arcs: pl.DataFrame) -> Param:
    """*param* ``[p, d, t]`` on each of the *arcs* ``(p, source, sink)``."""
    frame = arcs.select("p", "source", "sink").unique().join(param.frame, on="p", how="inner")
    return Param(("p", "source", "sink", "d", "t"), frame.select("p", "source", "sink", "d", "t", "value"))


def _on_every_row(rhs: dict, rows: pl.DataFrame) -> dict:
    """The Params *rhs* of a right side with 0 where the *rows* have no value: a sum holds only the rows that all have."""
    out = {}
    for label, param in rhs.items():
        dims = list(param.dims)
        frame = join_aligned(rows.select(dims).unique(), param.frame, on=dims, how="left")
        out[label] = Param(param.dims, frame.select(*dims, pl.col("value").fill_null(0.0)))
    return out


def _add_profile_reserve_rows(b: _Build, name: str, sense: str, parts: list[tuple], invested, divested, v_online=None) -> None:
    """The rows *name* of the *parts* ``(arcs, side of the reserve, kind of the opposite flow, reserve)``, the kinds of
    :func:`_by_opposite_flow`; with the units online *v_online* those of the online capacity of the opposite flow."""
    d = b.d

    # ─── EQ. ─── profile_flow_{upper,lower}_limit_reserve ────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # ─── EQ. ─── profile_flow_lower_limit_reserve_online_{linear,integer} ────
    # A connection p with a profile f on its arc (p,s,k) and a reserve at the node n of one side of the arc:  x = net[p,s,k]
    # (as in profile_flow_*), y = v_flow[p,k,s] the flow of the opposite arc where p has one, slope = slope[p,d,t] on an
    # efficiency arc, else 1 (an arc draws slope · flow at its source).
    # K·P = profile[f,d,t]·av[p,d,t]·(existing_count[p,d] + invested[p,d] − retired[p,d]) as in profile_flow_*.
    #   n = s:  x − y/slope + Σ_r v_reserve[p,r,down,s]/slope  ≤ K·P               (upper)
    #           x − y/slope − Σ_r v_reserve[p,r,up,s]/slope    ≥ K·P − K′/slope    (lower)
    #   n = k:  x − slope·y + Σ_r v_reserve[p,r,up,k]          ≤ K·P               (upper)
    #           x − slope·y − Σ_r v_reserve[p,r,down,k]        ≥ K·P − slope·K′    (lower)
    #   ∀ (p,s,k,f) ∈ process_profile_{upper,lower} with p a connection that holds that reserve at n, (d,t) ∈ dt;  n = k only
    #   for a built-in storage's connection (its reserve is at its node X, never at S|state);  a fixed arc that holds reserve is
    #   in both, as in profile_flow_*;  also p a unit with one arc from its input s to its output k that holds reserve at both
    #   which raises (upper) / lowers (lower) its flow, n = s, without y and K′
    #   K′ = what the opposite flow can reach:  K = av·(existing_count + invested − retired);  K − K·P for a storage with
    #   combined_limit (one capacity for both flows);  for an exact connection (one direction per step)
    #   Ū·(1 − v_exact_forward[p,d,t]) where (p,s,k) is its forward arc, Ū·v_exact_forward[p,d,t] where it is the reverse one, Ū =
    #   _exact.exact_bound of (p,k,s);  without an opposite arc (one-way, one-variable) no y and no K′ term;
    #   _online rows: the lower rows of a connection with an opposite arc and online variables again, with K′ = v_online[p,d,t]
    #   a compliance fee on the hard side adds − Σ_tier vq_profile_flow_above (upper) / + Σ_tier vq_profile_flow_below
    #   (lower) to the row, as to the profile row itself (_profile_fees);  K·P in K′ then is K·P − Σ_tier vq_profile_flow_below
    # After the reserve is used the profiled flow stays within its profile.  Drawing more at s (downward reserve) stops the
    # opposite flow and then raises x up to its limit; drawing less there (upward) lowers x to its limit and then raises the
    # opposite flow up to K′.  At k the same with upward and downward exchanged.  One change of the flow serves
    # the upward reserve at one end and the downward one at the other, so each has a row of its own.  The profile rows
    # themselves (profile_flow_*) hold the other connections' reserve at k.  connection_reserve_* holds what is built.
    fees = _profile_fees.flow_plan(b).relax_terms("upper_limit" if sense == "<=" else "lower_limit")
    over = pl.concat([part for part, *_rest in parts])
    rows = over.join(d.dt, how="cross")
    lhs, rhs = _capacity_terms(b, "profile", d.p_profile_value, over, invested, divested)
    lhs = {"flow": net_flow(b, over), **lhs, **fees}
    for i, (part, side, opposite, reserve) in enumerate(parts):
        arcs = part.select("p", "source", "sink").unique()
        slope = _source_slope(d, part)
        # The reserve, the opposite arc's flow and its capacity, in units of this arc's flow.
        factor = slope if side == "sink" else Param(slope.dims, slope.frame.with_columns(value=1.0 / pl.col("value")))
        held = reserve if side == "sink" else reserve * factor
        lhs[f"reserve_{i}"] = Where(held, arcs) * (1.0 if sense == "<=" else -1.0)
        if opposite == "none":
            continue
        other = _var_view(b.v_flow, "__other_arc", {"source": "sink", "sink": "source"})
        lhs[f"other_arc_{i}"] = -Where(other * factor, arcs)
        if sense == "<=":
            continue
        factor = _on_arcs(factor, arcs)
        if v_online is not None:
            lhs[f"other_online_{i}"] = Where(v_online * factor, arcs)
            continue
        if opposite == "switched":
            for forward in (True, False):
                back = join_aligned(b.exact_arcs.filter(pl.col("forward") == forward), arcs, on=["p", "source", "sink"], how="semi")
                if back.height == 0:
                    continue
                bound = _exact.exact_bound(d, back.select("p", source="sink", sink="source"))
                most = Param(bound.dims, bound.frame.select("p", "d", "t", "value", source="sink", sink="source")) * factor
                lhs[f"switch_{forward}_{i}"] = b.v_exact_forward * most * (-1.0 if forward else 1.0)
                if forward:
                    rhs[f"other_capacity_{i}"] = -most
            continue
        for label, coef in ((f"other_capacity_{i}", -factor),
                            *(((f"shared_{i}", factor * d.p_profile_value),) if opposite == "shared" else ())):
            more_lhs, more_rhs = _capacity_terms(b, label, coef, part, invested, divested)
            lhs.update(more_lhs)
            rhs.update(more_rhs)
        if opposite == "shared":
            lhs.update({f"{key}_shared_{i}": term * factor for key, term in fees.items()})
    _coarse_flows.add_cstr(b, name, over=rows, sense=sense, lhs_terms=lhs, rhs_terms=_on_every_row(rhs, rows))


def _eq_two_profiles_reserve(b: _Build, storage_conns: list[str], invested, divested, upper, lower) -> None:
    """storage_profiles_reserve_{up,down}: the reserve of a built-in storage whose charge and discharge both have a profile that
    limits it (*upper*, *lower*: :func:`_row_arcs`)."""
    d = b.d

    # ─── EQ. ─── storage_profiles_reserve_up, storage_profiles_reserve_down ──
    # ─────────────────────────────────────────────────────────────────────────
    # x = v_flow[p,S,X] the discharge, y = v_flow[p,X,S] the charge (into the storage), slope = slope[p,d,t] (the charge draws
    # slope · y at X);  K·P as in profile_flow_*
    #   up:    x − slope·y + Σ_r v_reserve[p,r,up,X]    ≤  K·P[f] − slope·K·P[f′]     f an upper limit of x, f′ a lower one of y
    #   down:  x − slope·y − Σ_r v_reserve[p,r,down,X]  ≥  K·P[f] − slope·K·P[f′]     f a lower limit of x, f′ an upper one of y
    #   ∀ (p,S,X,f,f′,d,t), p the connection of a built-in storage that holds that reserve at its node X;  a fixed profile is both
    #   limits;  a compliance fee moves its limit by Σ_tier vq_profile_flow_above / vq_profile_flow_below as in profile_flow_*
    # The rows of one profile (profile_flow_*_limit_reserve) count on all of the other flow.  With a limit on that flow too, the
    # reserve is what both together leave: a storage with a fixed charge and a fixed discharge offers none.
    plan = _profile_fees.flow_plan(b)
    for ud, sense, own, other, side, other_side in (("up", "<=", upper, lower, "above", "below"),
                                                    ("down", ">=", lower, upper, "below", "above")):
        reserve = _node_reserve(b, ud, "sink", storage_conns, True)
        if reserve is None or not _has_rows(own) or not _has_rows(other):
            continue
        rows = join_aligned(_of(own, storage_conns, True), _reserve_nodes(b, ud, "sink"), on=["p", "sink"], how="semi")
        rows = join_aligned(rows, other.select("p", source="sink", sink="source", f_other="f"), on=["p", "source", "sink"],
                            how="inner")
        if rows.height == 0:
            continue
        slope = _source_slope(d, rows)
        value = d.p_profile_value
        other_value = Param(tuple("f_other" if c == "f" else c for c in value.dims), value.frame.rename({"f": "f_other"}))
        lhs, rhs = _capacity_terms(b, "own", value, rows, invested, divested)
        more_lhs, more_rhs = _capacity_terms(b, "other", other_value * slope * -1.0, rows, invested, divested)
        lhs = {"flow": b.v_flow, **lhs, **more_lhs, "reserve": reserve * (1.0 if ud == "up" else -1.0),
               "other_arc": -(_var_view(b.v_flow, "__other_arc", {"source": "sink", "sink": "source"}) * slope)}
        for key, term in (("fee_own", plan.relax_term(side)), ("fee_other", plan.relax_term(other_side, opposite=True))):
            if term is not None:
                lhs[key] = term if key == "fee_own" else -(term * slope)
        rows = rows.join(d.dt, how="cross")
        _coarse_flows.add_cstr(b, f"storage_profiles_reserve_{ud}", over=rows, sense=sense, lhs_terms=lhs,
                               rhs_terms=_on_every_row({**rhs, **more_rhs}, rows))


def _eq_unit_profiles_reserve(b: _Build, unit_rows: "dict[bool, list[_UnitRow]]", invested, divested) -> None:
    """unit_profiles_reserve_{more,less}: the reserve at one end of a unit within the profiles of the flows at its other end."""
    # ─── EQ. ─── unit_profiles_reserve_more, unit_profiles_reserve_less ──────
    # ─────────────────────────────────────────────────────────────────────────
    # A unit p with an arc for each input i and output o, not delayed:  x_i = v_flow[p,i,p], y_o = v_flow[p,p,o], c_i and k_o their
    # conversion_flow_coeff (≥ 0, only those above 0), s = slope[p,d,t];  R_n = Σ_r v_reserve[p,r,ud,n] of one direction ud;  P_n = K·P of a
    # profile f of flow n as in profile_flow_*, P̂_n = P_n + Σ_tier vq_profile_flow_above[…,f,tier] of one that is an upper limit, P̌_n = P_n −
    # Σ_tier vq_profile_flow_below[…,f,tier] of one that is a lower limit (a fixed profile is both; without a fee no vq)
    #   reserve at the outputs (case output_*):
    #   more, up:    Σ_i c_i·x_i + s·Σ_o k_o·R_o ≤ Σ_i c_i·P̂_i
    #   less, down:  Σ_i c_i·x_i − s·Σ_o k_o·R_o ≥ Σ_{i∈L} c_i·P̌_i
    #   reserve at the inputs A, the other inputs B (case input_*):
    #   more, down:  s·Σ_o k_o·y_o + Σ_{i∈A} c_i·R_i − Σ_{i∈B} c_i·x_i ≤ s·λ·C + s·Σ_{o: k_o>λ} (k_o − λ)·P̂_o − s·Σ_{o∈L: k_o<λ} (λ − k_o)·P̌_o
    #                    − Σ_{i∈B∩L} c_i·P̌_i
    #   less, up:    s·Σ_o k_o·y_o − Σ_{i∈A} c_i·R_i − Σ_{i∈B} c_i·x_i ≥ s·Σ_{o∈L} k_o·P̌_o − Σ_{i∈B} c_i·P̂_i
    #   upward reserve at the outputs of a piecewise_linear unit, also for each line g of its curve (case output_*_line_g):
    #   more, up:    pw_slope[p,g,d]·Σ_o k_o·(y_o + R_o) + pw_intercept[p,g,d]·U ≤ Σ_i c_i·P̂_i
    #   ∀ p that holds such reserve and each choice of one profile f per flow of a sum (P̂: every flow has one, or there is no
    #   row;  L: the flows with one, at least one at the other end, and also each smaller L that leaves out flows with a fee_below), (d,t) ∈ dt
    #   s of a piecewise_linear unit in the first four: the steepest line of its curve in the second, the flattest in the others;  U as in
    #   conversion_piecewise
    #   λ = 0, and each k_o in rows with a profile (P̂ or P̌);  C = av·(existing_count + invested − retired), and
    #   for a unit with online variables again with C = v_online (case *_online)
    # A reserve changes no flow.  It needs room: if that of one direction at one end were used in full, there would be flows that keep every
    # profile at the other end, with one excess vq for the flow and all its reserves.  An output without the reserve keeps its flow; an input without it is free, down to
    # its lower limit or 0 and up to its upper limit (without one it can supply everything), and so are all outputs when the
    # inputs hold the reserve.  The profile of a flow with reserve of its own is in profile_flow_*.  Each row follows from the conversion
    # and the limits of the flows when there is no reserve.
    # λ: the most weighted output of outputs between P̌_o and P̂_o each and at most C together, the least over λ of λ·C + Σ_{o: k_o>λ}
    # (k_o − λ)·P̂_o − Σ_{o: k_o<λ} (λ − k_o)·P̌_o.  A smaller L: a flow with a cheap fee cannot give more than all it has.
    # A curve: the rows of its lines are exact (all lines hold after the change), and the first row beside them keeps a unit that burns more
    # than its curve from offering all of that as reserve.  The other three have no such form (the line that the change ends on
    # depends on it); they count the line that is the safe one.
    d = b.d
    plan = _profile_fees.flow_plan(b)
    types = {**d.process_source_sink.schema, **b.v_reserve.frame.select("ud", "n").schema} if any(unit_rows.values()) else {}
    for more, name in ((True, "unit_profiles_reserve_more"), (False, "unit_profiles_reserve_less")):
        rows = unit_rows[more]
        if not rows:
            continue
        types["f"] = d.p_profile_value.frame.schema["f"]

        def table(data: list[tuple], *cols: str) -> pl.DataFrame:
            return pl.DataFrame(data, orient="row", schema={c: {"case": pl.Utf8, "seg": pl.Utf8, "scaled": pl.Boolean}.get(
                c, types.get(c, pl.Float64)) for c in cols})

        # The slope of each row at each step.
        grid = []
        for line in (FLATTEST, STEEPEST):
            whole = table([(r.p, r.case) for r in rows if r.line == line], "p", "case").join(d.dt.select("d", "t"), how="cross")
            grid.append(_reserve.with_unit_slope(d, whole, smallest=line == FLATTEST).select("p", "case", "d", "t", slope="value"))
        of_line = table([(r.p, r.case, r.line) for r in rows if r.line not in (FLATTEST, STEEPEST)], "p", "case", "seg")
        if of_line.height > 0:
            pw = d.p_piecewise_slope.frame.with_columns(pl.col("seg").cast(pl.Utf8))
            grid.append(join_aligned(of_line, pw, on=["p", "seg"]).join(d.dt.select("d", "t"), on="d")
                        .select("p", "case", "d", "t", slope="value"))
        grid = pl.concat(grid)

        def weights(data: list[tuple], *keys: str) -> pl.DataFrame:
            """``(p, case, *keys, d, t, value)`` of the ``(p, case, *keys, coefficient, of an output)`` *data*."""
            return (table(data, "p", "case", *keys, "value", "scaled").join(grid, on=["p", "case"])
                    .with_columns(value=pl.col("value") * pl.when("scaled").then("slope").otherwise(1.0))
                    .select("p", "case", *keys, "d", "t", "value"))

        def arc(p: str, side: str, n: str) -> tuple[str, str]:
            return (n, p) if side == "source" else (p, n)

        def param(frame: pl.DataFrame) -> Param:
            return Param(tuple(c for c in frame.columns if c != "value"), frame)

        flows = weights([(r.p, r.case, *arc(r.p, side, n), c, side == "sink") for r in rows for (side, n), c in r.flows.items()],
                        "source", "sink")
        held = weights([(r.p, r.case, ud, n, c, (ud == "up") == more) for r in rows for (ud, n), c in r.held.items()], "ud", "n")
        lhs = {"flow": Sum(b.v_flow * param(flows), over=("source", "sink")),
               "reserve": Sum(b.v_reserve * param(held), over=("r", "ud", "n"))}
        # The limits: K·P with the capacity as a profile of 1, and the excess that pays the fee.
        limits = {upper: weights([(r.p, r.case, *arc(r.p, side, n), f, c, side == "sink") for r in rows for (side, n, f), c in r.limits.items()
                                  if (c > 0) == (upper == more)], "source", "sink", "f") for upper in (True, False)}
        profile = promote_param_to_dt(d.p_profile_value, d.dt).select("f", "d", "t", share="value").collect()
        parts = [join_aligned(frame, profile, on=["f", "d", "t"], how="inner")
                 .select("p", "case", "d", "t", item=pl.concat_str(pl.col("source", "sink", "f").cast(pl.Utf8), separator="|"),
                         value=pl.col("value") * pl.col("share")) for frame in limits.values()]
        capacity = {on: weights([(r.p, r.case, r.capacity, True) for r in rows if r.capacity and r.online == on]) for on in (False, True)}
        parts.append(capacity[False].select("p", "case", "d", "t", "value", item=pl.lit("")).select(parts[0].columns))
        total = ordered_sum(pl.concat(parts), ["p", "case", "d", "t"], "item")
        cells = grid.select("p", "case").unique()
        more_lhs, rhs = _capacity_terms(b, "limit", param(total), cells, invested, divested)
        lhs.update(more_lhs)
        for upper, side in ((True, "above"), (False, "below")):
            excess = plan.relax_term(side)
            if excess is not None and limits[upper].height > 0:
                lhs[f"fee_{side}"] = Sum(excess * param(limits[upper]), over=("source", "sink", "f"))
        # The capacity of the units online, and the fuel of a line at zero output.
        curve = None
        if of_line.height > 0:
            intercept = d.p_piecewise_intercept.frame.with_columns(pl.col("seg").cast(pl.Utf8))
            curve = param(join_aligned(of_line, intercept, on=["p", "seg"]).select("p", "case", "d", "value"))
        online_p = []
        for kind, _idx, online_set, v_online, *_events in _online.uc_classes(b):
            online_p += online_set["p"].cast(pl.Utf8).to_list()
            if capacity[True].height > 0:
                lhs[f"online_{kind}"] = -(v_online * param(capacity[True]))
            if curve is not None:
                lhs[f"curve_{kind}"] = v_online * curve
        if curve is not None and (built := _of(curve.frame, online_p, False)).height > 0:
            more_lhs, more_rhs = _capacity_terms(b, "curve", param(built) * -1.0, cells, invested, divested, available=False)
            lhs.update(more_lhs)
            rhs.update(more_rhs)
        over = grid.select("p", "case", "d", "t")
        _coarse_flows.add_cstr(b, name, over=over, sense="<=" if more else ">=", lhs_terms=lhs, rhs_terms=_on_every_row(rhs, over))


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
