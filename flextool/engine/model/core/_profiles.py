"""Profile limits of process flows."""

import polars as pl
from polar_high import Param, Sum, Where
from flextool.engine.model import _coarse_flows
from flextool.engine.input._axis_enums import rename_to_axis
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
    #   ∀ (p,s,k,f) ∈ process_profile_{upper,lower,fixed}, (d,t) ∈ dt
    #   net = v_flow − v_flow_back on the arc of a one-variable connection, v_flow on any other arc (_common.net_flow)
    # Bounds a flow by a profile times the built capacity, in units of unitsize.  A connection profile is on every arc
    # of the connection (the one arc of a one-variable connection carries both directions: the profile bounds the net
    # flow from its first node to its second), except a built-in storage's charge or discharge profile: only the arc into S|state or into
    # its node (connection__profile_sink).  av = availability, 1 for
    # processes without availability data.  The upper limit adds the reserve that raises the arc's flow
    # (up at the sink; down at a unit's source), the lower limit subtracts the reserve that lowers it (down
    # at the sink; up at a unit's source); a source-side reserve is converted to the arc's flow by φ (1
    # where v_flow is the input, 1/slope on a direct unit's input→output arc).  The fixed profile has no
    # reserve term.  The invest/divest terms are restricted to the (p,f) pairs of the method's set.  A built-in
    # storage's connection holds no reserve term here: its net reserve is in profile_flow_*_limit_reserve.
    # Capacity in service: invested[e,d], retired[e,d] (and prebuilt[e,d]) of _capacity, the retirements of
    # existing capacity counting until its end of life (none for reinvest_automatic).
    # A compliance fee on a hard side (fee_above of an upper_limit or fixed row, fee_below of a lower_limit or fixed
    # row) adds − Σ_tier vq_profile_flow_above / + Σ_tier vq_profile_flow_below to the row (_profile_fees, its EQ
    # header); without a fee the rows are as above.
    # The cached sums of _capacity, present only where a period is in service (no term over an empty domain).
    invested, divested = flow_in_service(b)
    relax = _profile_fees.flow_plan(b).relax_terms
    storage_conns = _storage_connections(d)
    up_to_sink, down_to_sink = b.reserve_up_to_sink, b.reserve_down_to_sink
    if storage_conns and any(_has_rows(idx) and _of(idx, storage_conns, True).height > 0
                             for idx in (d.process_profile_upper, d.process_profile_lower)):
        # A built-in storage's profile rows hold no reserve: its net reserve gets rows of its own below.
        up_to_sink = _node_reserve(b, "up", "sink", storage_conns, False)
        down_to_sink = _node_reserve(b, "down", "sink", storage_conns, False)
    reserve_down = -down_to_sink if down_to_sink is not None else None
    source_terms = {
        "profile_flow_upper_limit": dict(b.reserve_down_at_source),
        "profile_flow_lower_limit": {f"{k}_neg": -v for k, v in b.reserve_up_at_source.items()},
    }
    for idx, name, sense, reserve_label, reserve in (
        (d.process_profile_upper, "profile_flow_upper_limit", "<=", "reserve",     up_to_sink),
        (d.process_profile_lower, "profile_flow_lower_limit", ">=", "reserve_neg", reserve_down),
        (d.process_profile_fixed, "profile_flow_fixed",       "==", None,          None),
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
    if storage_conns:
        _eq_storage_profile_reserve(b, storage_conns, invested, divested)


def _eq_storage_profile_reserve(b: _Build, names: list[str], invested, divested) -> None:
    """profile_flow_{upper,lower}_limit_reserve: a built-in storage's net reserve within its charge or discharge
    profile (see the EQ. header)."""
    d = b.d
    state = getattr(d, "storage_state_node", None)
    if not _has_rows(state):
        return
    states = state["n"].cast(pl.Utf8).to_list()

    # ─── EQ. ─── profile_flow_{upper,lower}_limit_reserve ────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # A built-in storage's connection p with a charge or discharge profile f on one arc (connection__profile_sink):
    # the discharge arc (p,S,X) carries d, the charge arc (p,X,S) carries c (measured into S|state, drawing s·c at
    # X; s = slope[p,d,t] on an efficiency arc, else 1); its reserve r is held at its node X (net position).
    # K·P = profile[f,d,t]·av[p,d,t]·(existing_count[p,d] + invested[p,d] − retired[p,d]) as in profile_flow_*.
    #   discharge upper:  d − s·c + r_up                 ≤ K·P
    #   charge upper:     c − d/s + r_down/s             ≤ K·P
    #   discharge lower:  d − s·c − r_down               ≥ K·P − s·K
    #   charge lower:     c − d/s − r_up/s               ≥ K·P − K/s
    #   ∀ (p,source,sink,f) ∈ process_profile_{upper,lower} with p a built-in storage's connection that holds
    #   that reserve at X, (d,t) ∈ dt;  K = av·(existing_count + invested − retired)
    #   a compliance fee on the hard side adds − Σ_tier vq_profile_flow_above (upper) / + Σ_tier vq_profile_flow_below
    #   (lower) to the row, as to the profile row itself (_profile_fees)
    # After the reserve is used the profiled flow stays within its profile: an upward reserve is the charging the
    # storage can stop plus the discharge the profile leaves free, a downward reserve the discharge it can stop plus
    # the charging the profile leaves free (upper limits); a lower limit leaves the profiled flow only what is above
    # it plus the free capacity of the other arc (K, the same connection).  The profile rows themselves
    # (profile_flow_*) carry no reserve for these arcs.
    for idx, name, sense in ((d.process_profile_upper, "profile_flow_upper_limit_reserve", "<="),
                             (d.process_profile_lower, "profile_flow_lower_limit_reserve", ">=")):
        if not _has_rows(idx):
            continue
        rows = _of(idx, names, True)
        if rows.height == 0:
            continue
        slope = _charge_slope(d, rows, states)
        for discharge in (True, False):
            part = rows.filter(pl.col("source" if discharge else "sink").cast(pl.Utf8).is_in(states))
            if part.height == 0:
                continue
            side = "sink" if discharge else "source"
            ud = ("up" if discharge else "down") if sense == "<=" else ("down" if discharge else "up")
            reserve = _node_reserve(b, ud, side, names, True)
            if reserve is None:
                continue
            # The reserve, the other arc's flow and the other arc's capacity, in units of this arc's flow.
            factor = slope if discharge else Param(slope.dims, slope.frame.with_columns(value=1.0 / pl.col("value")))
            other = _var_view(b.v_flow, "__other_arc", {"source": "sink", "sink": "source"})
            pairs = part.select("p", "f" if "f" in part.columns else "profile").unique()
            if "f" not in pairs.columns:
                pairs = pairs.pipe(rename_to_axis, {"profile": "f"})
            avail = _availability_factor(d, part) if d.p_process_availability is not None else None
            lhs: dict = {"flow": b.v_flow,
                         "other_arc_neg": -Where(other * factor, part.select("p", "source", "sink")),
                         "reserve" if sense == "<=" else "reserve_neg": (
                             (reserve if discharge else reserve * factor) * (1.0 if sense == "<=" else -1.0))}
            rhs = d.p_profile_value * b.cap.existing_count_p
            if avail is not None:
                rhs = rhs * avail
            rhs_terms: dict = {"limit": rhs}
            for key, value, sign in (("profile", d.p_profile_value, 1.0),
                                     *((("free_other", factor, -1.0),) if sense == ">=" else ())):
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
            lhs.update(_profile_fees.flow_plan(b).relax_terms(name))
            _coarse_flows.add_cstr(
                b, name,
                over      = part.join(d.dt, how="cross"),
                sense     = sense,
                lhs_terms = lhs,
                rhs_terms = rhs_terms,
            )


def _charge_slope(d, rows: pl.DataFrame, states: list[str]) -> Param:
    """``[p, d, t]``: power drawn at the node per unit of the charge arc's flow of each connection of *rows* (its
    slope on an efficiency arc, else 1)."""
    procs = rows.select(pl.col("p").cast(pl.Utf8)).unique()
    eff = getattr(d, "process_source_sink_eff", None)
    charge_eff = (set() if not _has_rows(eff) else set(
        eff.filter(pl.col("sink").cast(pl.Utf8).is_in(states))["p"].cast(pl.Utf8).to_list()))
    grid = procs.join(d.dt.select("d", "t"), how="cross")
    if d.p_slope is not None and charge_eff:
        slope = (promote_param_to_dt(d.p_slope, d.dt).collect()
                 .select(pl.col("p").cast(pl.Utf8), pl.col("d"), pl.col("t"), pl.col("value").alias("__s"))
                 .filter(pl.col("p").is_in(sorted(charge_eff))))
        grid = grid.join(slope, on=["p", "d", "t"], how="left")
    else:
        grid = grid.with_columns(pl.lit(None, pl.Float64).alias("__s"))
    frame = grid.select("p", "d", "t", value=pl.col("__s").fill_null(1.0))
    dtype = rows.schema["p"]
    return Param(("p", "d", "t"), frame.with_columns(pl.col("p").cast(dtype)))
