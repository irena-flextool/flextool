"""The storage forward check of the fixes of a market design (``specs/market_simulation/design.md`` §4 rule 3,
``m2b/spec.md``): a step of :func:`flex_data._fix_caps.market_fixes_yield_to_stage_data`.

A stage starts from the realized storage level, not from the level the fixing stage planned, so the fixed charges and
discharges of a storage may take it below its minimum or above its maximum.  For each storage state node that chains
forward in the roll from a known level (``storage_bind_forward_only``; the carried level ``roll_continue_state`` or
the ``fix_start`` energy) the level is followed step by step with the recursion of ``nodeBalance_eq``
(``model._self_discharge``)::

    S_t = (S_{t⁻} · (1 − β_t) + inflow_t + Σ_a c_a · x_a,t · Δt) / (1 + α_t)          MWh
    c_a = +1 on an arc into n (flow_to_n), −slope[p,d,t] from n with an efficiency, −1 without;
    x_a = the fix F (MW; the signed net flow of a 2-way 1-variable arc), or for a free arc any x in [0, cap]
          ([−cap, cap] on a 2-way 1-variable arc; cap = the maxFlow RHS × unitsize, ∞ without);
    a min_load_efficiency unit drawing from n adds −section · online · unitsize · Δt (its online fixed; else a
    free draw), a start-up draw from n is a free draw (−∞, 0]
    L_t = max(0, lower_limit / fixed state profile × availability × capacity)
    U_t = min(state_upper × state_unitsize, upper_limit / fixed profile × availability × capacity)

The free terms make the reachable level an interval, propagated forward and clipped to [L_t, U_t].  Where it misses
[L_t, U_t], with no free term at the step and one fixed arc discharging (charging), that fix is lowered by the
deficit (excess) / (|c| · Δt), not below 0; otherwise the fixes of every process with an arc at n are released from
that step for the rest of their window (the fix ledger drops them, ``FixLedger.release``) and the node is not checked
further.  Nodes balanced per coarse step or block, representative-period and cyclic nodes are not checked; neither
are the storage end rows (anchor, closure, reference value): the last-resort slack of ``flow_fix_eq`` covers them.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.preprocess.flex_data._handoff_co2 import _utf8

if TYPE_CHECKING:
    from flextool.engine.preprocess.flex_data._container import FlexData
    from flextool.engine.preprocess.flex_data._fix_caps import _Lowering

_TOL = 1e-6
_ARC = ["p", "source", "sink"]
_FLOW = [*_ARC, "d", "t"]


def _names(frame: "pl.DataFrame | None", col: str = "n") -> set[str]:
    return set() if frame is None or frame.height == 0 else {str(x) for x in frame[col].to_list()}


def _checked_nodes(fd: "FlexData") -> dict[str, float]:
    """``{node: start level (MWh)}`` of the storage nodes the check follows (module docstring)."""
    from flextool.engine.model._self_discharge import cyclic_nodes, fix_start_energy, roll_first

    nodes = _names(getattr(fd, "nodeState", None)) & _names(getattr(fd, "storage_bind_forward_only", None))
    for frame in (getattr(fd, "node_coarse_step", None), getattr(fd, "nodeStateBlock", None),
                  getattr(fd, "nodeState_rp", None), cyclic_nodes(fd)):
        nodes -= _names(frame)
    if not nodes or getattr(fd, "nodeState_first_dt", None) is None:
        return {}
    start: dict[str, float] = {}
    carried = roll_first(fd)
    carry = getattr(fd, "p_roll_continue_state", None)
    if carried is not None and carry is not None:
        values = dict(_utf8(carry.frame.select("n", pl.col("value").cast(pl.Float64))).iter_rows())
        start.update({n: values[n] for n in _names(carried) if n in values})
    fixed = fix_start_energy(fd, lambda _var, _dims: None)
    if fixed is not None:
        start.update({n: v for n, v in fixed.select("n", "value").iter_rows() if n not in start})
    return {n: v for n, v in start.items() if n in nodes}


def _chain(fd: "FlexData", node: str) -> list[tuple[str, str]]:
    """The steps of *node* in the roll, from its first step along the forward chain (``dtttdt_forward_only``)."""
    first = _utf8(fd.nodeState_first_dt.select("n", "d", "t")).filter(pl.col("n") == node)
    if first.height != 1:
        return []
    nxt: dict[tuple[str, str], tuple[str, str]] = {}
    lag = getattr(fd, "dtttdt_forward_only", None)
    if lag is not None and lag.height > 0:
        for dd, tt, dp, tp in _utf8(lag.select("d", "t", "d_previous", "t_previous_within_solve")).iter_rows():
            nxt[(dp, tp)] = (dd, tt)
    steps = [(first["d"][0], first["t"][0])]
    while steps[-1] in nxt and len(steps) <= len(nxt):
        steps.append(nxt[steps[-1]])
    return steps


def _cell_map(frame, keys: list[str]) -> dict:
    """``{keys: value}`` of a frame or a Param (``None``: empty)."""
    frame = getattr(frame, "frame", frame)
    if frame is None or frame.height == 0:
        return {}
    return {tuple(row[:-1]): float(row[-1]) for row in _utf8(frame.select(*keys, pl.col("value").cast(pl.Float64)))
            .iter_rows()}


def _bounds(fd: "FlexData", nodes: set[str]) -> tuple[dict, dict]:
    """``({(n, d, t): L}, {(n, d, t): U})`` (MWh, module docstring), only where they are not 0 / ∞."""
    from flextool.engine.model._common import _availability_factor
    from flextool.engine.preprocess.flex_data._fix_caps import _dt_frame

    upper: dict = {}
    lower: dict = {}
    su = _cell_map(getattr(fd, "p_state_unitsize", None), ["n"])
    cap_dt = _dt_frame(getattr(fd, "p_state_upper", None), fd, "value")
    if cap_dt is not None:
        for n, d, t, v in cap_dt.filter(pl.col("n").is_in(sorted(nodes))).iter_rows():
            upper[(n, d, t)] = v * su.get((n,), 1.0)
    prof = getattr(fd, "p_profile_value", None)
    existing = _dt_frame(getattr(fd, "p_state_existing_capacity", None), fd, "cap")
    priced = getattr(fd, "node_profile_priced", None)
    if prof is None or existing is None:
        return lower, upper
    pv = _dt_frame(prof, fd, "pv").rename({k: "f" for k in prof.dims if k not in ("d", "t")})
    for kind in ("upper", "lower", "fixed"):
        idx = getattr(fd, f"node_profile_{kind}", None)
        if idx is None or idx.height == 0:
            continue
        idx = _utf8(idx.select("n", "f")).filter(pl.col("n").is_in(sorted(nodes)))
        if priced is not None and priced.height > 0:
            idx = idx.join(_utf8(priced.select("n", "f")), on=["n", "f"], how="anti")
        if idx.height == 0:
            continue
        cells = idx.join(pv, on="f", how="inner").join(existing, on=["n", "d", "t"], how="inner")
        avail = getattr(fd, "p_node_availability", None)
        if avail is not None:
            av = _utf8(_availability_factor(fd, idx.select("n").unique(), axis="n", avail=avail).frame)
            cells = (cells.join(av.select("n", "d", "t", pl.col("value").alias("av")), on=["n", "d", "t"], how="left")
                     .with_columns(pl.col("pv") * pl.col("av").fill_null(1.0)))
        for n, d, t, v in cells.select("n", "d", "t", pl.col("pv") * pl.col("cap")).iter_rows():
            if kind in ("upper", "fixed"):
                upper[(n, d, t)] = min(upper.get((n, d, t), math.inf), v)
            if kind in ("lower", "fixed"):
                lower[(n, d, t)] = max(lower.get((n, d, t), 0.0), v)
    return lower, upper


def _arcs_at(fd: "FlexData", nodes: set[str]) -> dict[str, list[tuple[tuple[str, str, str], str]]]:
    """``{node: [((p, source, sink), role), …]}``: the balance arcs of each node, role ``in`` (into n), ``eff``
    (from n with an efficiency) or ``noeff``."""
    out: dict[str, list] = {n: [] for n in nodes}
    for field, role in (("flow_to_n", "in"), ("flow_from_nodeBalance_eff", "eff"),
                        ("flow_from_nodeBalance_noEff", "noeff")):
        frame = getattr(fd, field, None)
        if frame is None or frame.height == 0:
            continue
        for p, s, k, n in _utf8(frame.select(*_ARC, "n")).filter(pl.col("n").is_in(sorted(nodes))).iter_rows():
            out[n].append(((p, s, k), role))
    return out


def storage_forward_check(fd: "FlexData", flows: pl.DataFrame, online: pl.DataFrame,
                          log: "_Lowering") -> tuple[pl.DataFrame, pl.DataFrame]:
    """*flows* ``(p, source, sink, d, t, value, __before)`` (MW) with the storage fixes lowered or released
    (module docstring; recorded in *log*), and the released arcs ``(p, source, sink, d, t)`` at their first released
    step."""
    released_schema = dict.fromkeys(_FLOW, pl.Utf8)
    starts = _checked_nodes(fd)
    if not starts or flows.height == 0:
        return flows, pl.DataFrame(schema=released_schema)
    from flextool.engine.model._self_discharge import loss_coefficients
    from flextool.engine.model.core._flows import _max_flow_rhs
    from flextool.engine.model.core._prepare import _two_way_one_var_arcs

    nodes = set(starts)
    arcs_at = _arcs_at(fd, nodes)
    fixed_arcs = set(map(tuple, flows.select(_ARC).unique().iter_rows()))
    nodes = {n for n in nodes if any(arc in fixed_arcs for arc, _role in arcs_at[n])}
    if not nodes:
        return flows, pl.DataFrame(schema=released_schema)
    value = {tuple(r[:5]): r[5] for r in flows.select(*_FLOW, "value").iter_rows()}
    before = {tuple(r[:5]): r[5] for r in flows.select(*_FLOW, "__before").iter_rows()}
    dur = _cell_map(fd.p_step_duration, ["d", "t"])
    inflow = _cell_map(getattr(fd, "p_inflow", None), ["n", "d", "t"])
    slope = _cell_map(getattr(fd, "p_slope", None), ["p", "d", "t"])
    section = _cell_map(getattr(fd, "p_section", None), ["p", "d", "t"])
    unitsize = _cell_map(fd.p_unitsize, ["p"])
    cap = {k: v * unitsize.get((k[0],), 1.0) for k, v in _cell_map(_max_flow_rhs(fd)[0], _FLOW).items()}
    two_way = _two_way_one_var_arcs(fd)
    two_way = set() if two_way is None else set(map(tuple, _utf8(two_way.select(_ARC)).iter_rows()))
    online_fix = {tuple(r[:3]): r[3] for r in online.select("p", "d", "t", "value").iter_rows()}
    mle = _names(getattr(fd, "process_min_load_eff", None), "p")
    startup = getattr(fd, "startup_to_balance", None)
    startup_nodes = _names(startup) if startup is not None else set()
    loss = loss_coefficients(fd, getattr(fd, "nodeState_dt", None))
    ab = ({} if loss is None else
          {(n, d, t): (a, b) for n, d, t, a, b in _utf8(loss.frame.select("n", "d", "t", "alpha", "beta")).iter_rows()})
    lower, upper = _bounds(fd, nodes)
    lowered: list[tuple] = []
    released: list[tuple] = []
    released_lines: list[tuple] = []
    for node in sorted(nodes):
        steps = _chain(fd, node)
        lo_s = hi_s = starts[node]
        for i, (d, t) in enumerate(steps):
            dt = dur.get((d, t), 1.0)
            a, b = ab.get((node, d, t), (0.0, 0.0))
            energy = inflow.get((node, d, t), 0.0)
            free_lo = free_hi = 0.0
            fixed: list[tuple[tuple, float, float]] = []
            for arc, role in arcs_at[node]:
                c = 1.0 if role == "in" else -slope.get((arc[0], d, t), 1.0) if role == "eff" else -1.0
                key = (*arc, d, t)
                if key in value:
                    energy += c * value[key] * dt
                    fixed.append((key, c, value[key]))
                elif c != 0.0:
                    top = cap.get(key, math.inf)
                    ends = (c * (-top) * dt if arc in two_way else 0.0, c * top * dt)
                    free_lo += min(ends)
                    free_hi += max(ends)
                if role == "eff" and arc[0] in mle and section.get((arc[0], d, t), 0.0) != 0.0:
                    units = online_fix.get((arc[0], d, t))
                    if units is None:
                        free_lo = -math.inf
                    else:
                        energy -= section[(arc[0], d, t)] * units * unitsize.get((arc[0],), 1.0) * dt
            if node in startup_nodes:
                free_lo = -math.inf
            has_free = free_lo < -_TOL or free_hi > _TOL
            low, high = lower.get((node, d, t), 0.0), upper.get((node, d, t), math.inf)
            lo = (lo_s * (1.0 - b) + energy + free_lo) / (1.0 + a)
            hi = (hi_s * (1.0 - b) + energy + free_hi) / (1.0 + a)
            short = low - hi if hi < low - _TOL * max(1.0, abs(low)) else 0.0
            over = lo - high if lo > high + _TOL * max(1.0, abs(high)) else 0.0
            if short > 0.0 or over > 0.0:
                # The fixed arcs that move the level the wrong way: discharges when short, charges when over.
                wrong = [f for f in fixed if (f[1] * f[2] < 0.0) == (short > 0.0) and f[1] * f[2] != 0.0]
                if not has_free and len(wrong) == 1:
                    key, c, f = wrong[0]
                    new = math.copysign(max(abs(f) - (short + over) * (1.0 + a) / (abs(c) * dt), 0.0), f)
                    value[key] = new
                    lowered.append((*key, before[key], new, node, "below its minimum" if short > 0.0
                                    else "above its maximum"))
                    lo = hi = (lo_s * (1.0 - b) + energy + c * (new - f) * dt) / (1.0 + a)
                else:
                    procs = {arc[0] for arc, _role in arcs_at[node]}
                    order = {step: j for j, step in enumerate(steps) if j >= i}
                    first: dict[tuple, tuple[int, tuple]] = {}
                    for key in sorted(k for k in value if k[0] in procs and (k[3], k[4]) in order):
                        released_lines.append((*key, before[key], node))
                        del value[key]
                        pos = order[(key[3], key[4])]
                        if key[:3] not in first or pos < first[key[:3]][0]:
                            first[key[:3]] = (pos, key)
                    released += [first[arc][1] for arc in sorted(first)]
                    break
            lo_s, hi_s = min(max(lo, low), high), max(min(hi, high), low)
            hi_s = max(hi_s, lo_s)
    return _result(flows, value, lowered, released, released_lines, log, released_schema)


def _result(flows: pl.DataFrame, value: dict, lowered: list, released: list, released_lines: list,
            log: "_Lowering", released_schema: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    for row in lowered:
        frame = pl.DataFrame([row[:7]], schema=[*_FLOW, "__before", "__after"], orient="row")
        log.record(frame, _FLOW, "MW", f"storage {row[7]} {row[8]}")
    for row in released_lines:
        frame = pl.DataFrame([(*row[:6], None)], schema={**dict.fromkeys(_FLOW, pl.Utf8), "__before": pl.Float64,
                                                         "__after": pl.Float64}, orient="row")
        log.record(frame, _FLOW, "MW", f"storage {row[6]} cannot follow its fixes")
    kept = pl.DataFrame([(*k, v) for k, v in value.items()], schema={**dict.fromkeys(_FLOW, pl.Utf8),
                                                                     "value": pl.Float64}, orient="row")
    out = (flows.select(*_FLOW, "__before").join(kept, on=_FLOW, how="inner")
           .select(*_FLOW, "value", "__before"))
    return out, pl.DataFrame(released, schema=released_schema, orient="row")


__all__ = ["storage_forward_check"]
