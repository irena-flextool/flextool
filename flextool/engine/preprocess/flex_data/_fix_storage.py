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

The input from n of an indirect unit with one undelayed input whose outputs are all fixed follows from
``conversion_indirect``: x_in · conv_in = Σ_k F_k · slope · conv_out_k (+ section · online · unitsize); with one
output it is lowered through that output, with several it is "unclear which to lower".  Any other unfixed input is a
free arc.

The free terms make the reachable level an interval, propagated forward and clipped to [L_t, U_t].  Where it misses
[L_t, U_t], with no free term at the step and one fixed arc (or single-output unit) discharging (charging), that fix
is lowered by the deficit (excess) / (|c| · Δt), not below 0; otherwise the flow and online fixes of every process with
an arc at n are released from that step on (in this roll: to the end of its horizon; in the fix ledger to the end of
their window, ``RealizedTimeline.release``) and the node is not followed further.  A lowering at one node changes another's
flows (a unit between two storages): the nodes are followed again until a pass changes nothing.  Nodes balanced per coarse step or block, representative-period and cyclic nodes are not checked; neither
are the storage end rows (anchor, closure, reference value): the last-resort slack of ``flow_fix_eq`` covers them.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import keys_utf8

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
        values = dict(keys_utf8(carry.frame.select("n", pl.col("value").cast(pl.Float64))).iter_rows())
        start.update({n: values[n] for n in _names(carried) if n in values})
    fixed = fix_start_energy(fd, lambda _var, _dims: None)
    if fixed is not None:
        start.update({n: v for n, v in fixed.select("n", "value").iter_rows() if n not in start})
    return {n: v for n, v in start.items() if n in nodes}


def _chain(fd: "FlexData", node: str) -> list[tuple[str, str]]:
    """The steps of *node* in the roll, from its first step along the forward chain (``dtttdt_forward_only``)."""
    first = keys_utf8(fd.nodeState_first_dt.select("n", "d", "t")).filter(pl.col("n") == node)
    if first.height != 1:
        return []
    nxt: dict[tuple[str, str], tuple[str, str]] = {}
    lag = getattr(fd, "dtttdt_forward_only", None)
    if lag is not None and lag.height > 0:
        for dd, tt, dp, tp in keys_utf8(lag.select("d", "t", "d_previous", "t_previous_within_solve")).iter_rows():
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
    return {tuple(row[:-1]): float(row[-1]) for row in keys_utf8(frame.select(*keys, pl.col("value").cast(pl.Float64)))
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
        idx = keys_utf8(idx.select("n", "f")).filter(pl.col("n").is_in(sorted(nodes)))
        if priced is not None and priced.height > 0:
            idx = idx.join(keys_utf8(priced.select("n", "f")), on=["n", "f"], how="anti")
        if idx.height == 0:
            continue
        cells = idx.join(pv, on="f", how="inner").join(existing, on=["n", "d", "t"], how="inner")
        avail = getattr(fd, "p_node_availability", None)
        if avail is not None:
            av = keys_utf8(_availability_factor(fd, idx.select("n").unique(), axis="n", avail=avail).frame)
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
        for p, s, k, n in keys_utf8(frame.select(*_ARC, "n")).filter(pl.col("n").is_in(sorted(nodes))).iter_rows():
            out[n].append(((p, s, k), role))
    return out


class _Data:
    """The per-cell inputs of the check (``{keys: value}`` maps, Utf8 keys)."""

    def __init__(self, fd: "FlexData", flows: pl.DataFrame, online: pl.DataFrame, nodes: set[str]) -> None:
        from flextool.engine.model._pdt_join import compute_nodeState_dt
        from flextool.engine.model._self_discharge import loss_coefficients
        from flextool.engine.model.core._flows import _max_flow_rhs
        from flextool.engine.model.core._prepare import _two_way_one_var_arcs

        self.dur = _cell_map(fd.p_step_duration, ["d", "t"])
        self.inflow = _cell_map(getattr(fd, "p_inflow", None), ["n", "d", "t"])
        self.slope = _cell_map(getattr(fd, "p_slope", None), ["p", "d", "t"])
        self.section = _cell_map(getattr(fd, "p_section", None), ["p", "d", "t"])
        self.unitsize = _cell_map(fd.p_unitsize, ["p"])
        self.cap = {k: v * self.unitsize.get((k[0],), 1.0) for k, v in _cell_map(_max_flow_rhs(fd)[0], _FLOW).items()}
        two_way = _two_way_one_var_arcs(fd)
        self.two_way = set() if two_way is None else set(map(tuple, keys_utf8(two_way.select(_ARC)).iter_rows()))
        self.mle = _names(getattr(fd, "process_min_load_eff", None), "p")
        self.startup_nodes = _names(getattr(fd, "startup_to_balance", None))
        loss = loss_coefficients(fd, compute_nodeState_dt(fd))
        self.ab = ({} if loss is None else {(n, d, t): (a, b) for n, d, t, a, b in
                                            keys_utf8(loss.frame.select("n", "d", "t", "alpha", "beta")).iter_rows()})
        self.lower, self.upper = _bounds(fd, nodes)
        self.value = {tuple(r[:5]): r[5] for r in flows.select(*_FLOW, "value").iter_rows()}
        self.before = {tuple(r[:5]): r[5] for r in flows.select(*_FLOW, "__before").iter_rows()}
        self.online = {tuple(r[:3]): r[3] for r in online.select("p", "d", "t", "value").iter_rows()}
        self.online_before = {tuple(r[:3]): r[3] for r in online.select("p", "d", "t", "__before").iter_rows()}
        self.derived = _derived_inputs(fd)

    def step_terms(self, node: str, arcs: list, d: str, t: str) -> tuple[float, float, float, list]:
        """``(fixed energy, free low, free high, [(flow keys, c per MW, MW), …])`` of *node* at (d, t), MWh."""
        dt = self.dur.get((d, t), 1.0)
        energy, free_lo, free_hi, fixed = 0.0, 0.0, 0.0, []
        for arc, role in arcs:
            p = arc[0]
            c = 1.0 if role == "in" else -self.slope.get((p, d, t), 1.0) if role == "eff" else -1.0
            key = (*arc, d, t)
            draw = self._derived_draw(arc, c, d, t) if key not in self.value else None
            if key in self.value:
                energy += c * self.value[key] * dt
                fixed.append(([key], c, self.value[key]))
            elif draw is not None:
                constant, outputs = draw
                total = sum(k_c * self.value[k] for k, k_c in outputs)
                energy += (constant + total) * dt
                # One output: lowered as an arc of its own (c per MW of F); several: (c · F) = their total.
                fixed.append(([outputs[0][0]], outputs[0][1], self.value[outputs[0][0]]) if len(outputs) == 1
                             else ([k for k, _c in outputs], total, 1.0))
            elif c != 0.0:
                top = self.cap.get(key, math.inf)
                ends = (c * (-top) * dt if arc in self.two_way else 0.0, c * top * dt)
                free_lo += min(ends)
                free_hi += max(ends)
            if role == "eff" and p in self.mle and self.section.get((p, d, t), 0.0) != 0.0 and draw is None:
                units = self.online.get((p, d, t))
                if units is None:
                    free_lo = -math.inf
                else:
                    energy -= self.section[(p, d, t)] * units * self.unitsize.get((p,), 1.0) * dt
        if node in self.startup_nodes:
            free_lo = -math.inf
        return energy, free_lo, free_hi, fixed

    def _derived_draw(self, arc: tuple, c: float, d: str, t: str) -> "tuple[float, list] | None":
        """The input (MW at the node, × *c*) of an indirect unit with this one undelayed input whose outputs are all
        fixed at (d, t), from ``conversion_indirect``: x_in · conv_in = Σ_k F_k · slope · conv_out_k + section ·
        online · unitsize → ``(constant MW, [(output key, MW at the node per MW of F_k), …])``; ``None`` otherwise."""
        spec = self.derived.get(arc)
        if spec is None:
            return None
        conv_in, outputs = spec
        p = arc[0]
        keys = [((p, p, k, d, t), conv_out) for k, conv_out in outputs]
        if not keys or any(key not in self.value for key, _c in keys):
            return None
        slope = self.slope.get((p, d, t), 1.0)
        constant = 0.0
        if p in self.mle and self.section.get((p, d, t), 0.0) != 0.0:
            units = self.online.get((p, d, t))
            if units is None:
                return None
            constant = c * self.section[(p, d, t)] * units * self.unitsize.get((p,), 1.0) / conv_in
        return constant, [(key, c * slope * conv_out / conv_in) for key, conv_out in keys]


def _derived_inputs(fd: "FlexData") -> dict[tuple, tuple[float, list]]:
    """``{(p, n, p): (conv_in, [(output node, conv_out), …])}`` of the indirect units with one undelayed input."""
    indirect = _names(getattr(fd, "process_indirect", None), "p") - _names(getattr(fd, "process_delayed", None), "p")
    pss = getattr(fd, "process_source_sink", None)
    if not indirect or pss is None:
        return {}
    arcs = keys_utf8(pss.select(_ARC)).filter(pl.col("p").is_in(sorted(indirect))).unique()
    inputs = arcs.filter(pl.col("sink") == pl.col("p"))
    outputs = arcs.filter(pl.col("source") == pl.col("p"))
    conv_in = _cell_map(getattr(fd, "p_process_source_conversion_flow_coeff", None), ["p", "source"])
    conv_out = _cell_map(getattr(fd, "p_process_sink_conversion_flow_coeff", None), ["p", "sink"])
    out: dict[tuple, tuple[float, list]] = {}
    for p, group in inputs.group_by("p"):
        if group.height != 1:
            continue
        p = str(p[0])
        n = group["source"][0]
        cin = conv_in.get((p, n), 1.0)
        if cin == 0.0:
            continue
        sinks = sorted(outputs.filter(pl.col("p") == p)["sink"].to_list())
        out[(p, n, p)] = (cin, [(k, conv_out.get((p, k), 1.0)) for k in sinks])
    return out


def storage_forward_check(fd: "FlexData", flows: pl.DataFrame, online: pl.DataFrame,
                          log: "_Lowering") -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """*flows* ``(p, source, sink, d, t, value, __before)`` (MW) and *online* ``(p, d, t, value, __before)`` with the
    storage fixes lowered or released (module docstring; recorded in *log*), and the released flow ``(p, source,
    sink, d, t)`` and online ``(p, d, t)`` cells at their first released step."""
    flow_schema = dict.fromkeys(_FLOW, pl.Utf8)
    online_schema = dict.fromkeys(["p", "d", "t"], pl.Utf8)
    nothing = (flows, online, pl.DataFrame(schema=flow_schema), pl.DataFrame(schema=online_schema))
    starts = _checked_nodes(fd)
    if not starts or flows.height == 0:
        return nothing
    arcs_at = _arcs_at(fd, set(starts))
    fixed_procs = set(flows["p"].to_list())
    nodes = {n for n in starts if any(arc[0] in fixed_procs for arc, _role in arcs_at[n])}
    if not nodes:
        return nothing
    data = _Data(fd, flows, online, nodes)
    lowered: dict[tuple, tuple[str, str]] = {}
    released_flow: list[tuple] = []
    released_online: list[tuple] = []
    # A lowering at one node changes the flows of another (a unit between two storages): follow every node again
    # until a pass changes nothing; a released node is not followed again.
    for _pass in range(len(nodes) + 1):
        changed = False
        for node in sorted(nodes):
            outcome = _follow(data, node, starts[node], arcs_at[node], _chain(fd, node), lowered)
            if outcome is None:
                continue
            changed = True
            if outcome == "lowered":
                continue
            nodes = nodes - {node}
            flow_rel, online_rel = _release(data, node, arcs_at[node], _chain(fd, node), outcome, log)
            released_flow += flow_rel
            released_online += online_rel
        if not changed:
            break
    for key, (node, why) in sorted(lowered.items()):
        if key in data.value:
            frame = pl.DataFrame([(*key, data.before[key], data.value[key])],
                                 schema=[*_FLOW, "__before", "__after"], orient="row")
            log.record(frame, _FLOW, "MW", f"storage {node} {why}")
    kept = pl.DataFrame([(*k, v) for k, v in data.value.items()], schema={**flow_schema, "value": pl.Float64},
                        orient="row")
    kept_online = pl.DataFrame([(*k, v) for k, v in data.online.items()],
                               schema={**online_schema, "value": pl.Float64}, orient="row")
    return (flows.select(*_FLOW, "__before").join(kept, on=_FLOW, how="inner").select(*_FLOW, "value", "__before"),
            online.select("p", "d", "t", "__before").join(kept_online, on=["p", "d", "t"], how="inner")
            .select("p", "d", "t", "value", "__before"),
            pl.DataFrame(released_flow, schema=flow_schema, orient="row"),
            pl.DataFrame(released_online, schema=online_schema, orient="row"))


def _follow(data: _Data, node: str, start: float, arcs: list, steps: list, lowered: dict) -> "str | int | None":
    """Follow *node*'s level over *steps*: ``None`` when it stays within its bounds, ``"lowered"`` after lowering a
    fix (recorded in *lowered*), or the index of the step from which its fixes are released."""
    lo_s = hi_s = start
    did_lower = False
    for i, (d, t) in enumerate(steps):
        dt = data.dur.get((d, t), 1.0)
        a, b = data.ab.get((node, d, t), (0.0, 0.0))
        energy, free_lo, free_hi, fixed = data.step_terms(node, arcs, d, t)
        energy += data.inflow.get((node, d, t), 0.0)
        has_free = free_lo < -_TOL or free_hi > _TOL
        low, high = data.lower.get((node, d, t), 0.0), data.upper.get((node, d, t), math.inf)
        lo = (lo_s * (1.0 - b) + energy + free_lo) / (1.0 + a)
        hi = (hi_s * (1.0 - b) + energy + free_hi) / (1.0 + a)
        short = low - hi if hi < low - _TOL * max(1.0, abs(low)) else 0.0
        over = lo - high if lo > high + _TOL * max(1.0, abs(high)) else 0.0
        if short > 0.0 or over > 0.0:
            # The fixed terms that move the level the wrong way: discharges when short, charges when over.
            wrong = [f for f in fixed if f[1] * f[2] != 0.0 and (f[1] * f[2] < 0.0) == (short > 0.0)]
            if has_free or len(wrong) != 1 or len(wrong[0][0]) != 1:
                return i
            (key,), c, f = wrong[0]
            new = math.copysign(max(abs(f) - (short + over) * (1.0 + a) / (abs(c) * dt), 0.0), f)
            data.value[key] = new
            lowered[key] = (node, "below its minimum" if short > 0.0 else "above its maximum")
            did_lower = True
            lo = hi = (lo_s * (1.0 - b) + energy + c * (new - f) * dt) / (1.0 + a)
        lo_s, hi_s = min(max(lo, low), high), max(min(hi, high), low)
        hi_s = max(hi_s, lo_s)
    return "lowered" if did_lower else None


def _release(data: _Data, node: str, arcs: list, steps: list, first: int, log: "_Lowering") -> tuple[list, list]:
    """Release, from ``steps[first]`` on, the flow and online fixes of every process with an arc at *node*; returns
    the released flow and online cells at their first released step."""
    procs = {arc[0] for arc, _role in arcs}
    order = {step: j for j, step in enumerate(steps) if j >= first}
    out = []
    for cells, before, keys, unit, width in ((data.value, data.before, _FLOW, "MW", 5),
                                             (data.online, data.online_before, ["p", "d", "t"], "units", 3)):
        first_of: dict[tuple, tuple[int, tuple]] = {}
        for key in sorted(k for k in cells if k[0] in procs and k[width - 2:] in order):
            frame = pl.DataFrame([(*key, before[key], None)],
                                 schema={**dict.fromkeys(keys, pl.Utf8), "__before": pl.Float64,
                                         "__after": pl.Float64}, orient="row")
            log.record(frame, keys, unit, f"storage {node} cannot follow its fixes")
            del cells[key]
            pos = order[key[width - 2:]]
            if key[:-2] not in first_of or pos < first_of[key[:-2]][0]:
                first_of[key[:-2]] = (pos, key)
        out.append([first_of[k][1] for k in sorted(first_of)])
    return out[0], out[1]


__all__ = ["storage_forward_check"]
