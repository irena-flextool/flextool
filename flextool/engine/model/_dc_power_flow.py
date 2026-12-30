"""DC power flow: linearised AC flow on the connections of a DC power-flow network.

Owns the variable v_angle and the rows dc_reference_angle_eq and dc_flow_eq: the flow on each DC arc equals
the connection's susceptance times the voltage-angle difference of its end nodes.  One node per connected
component of the period (node_reference_angle, preprocess/flex_data/_dc_network.py) has its angle pinned to 0.

A line in whole units that the solve can bring into the network or out of it (dc_line_switched) has the binary v_line_in_service: 1 exactly when
it has capacity (line_in_service_{min,max}).  dc_flow_switched_{max,min} in place of dc_flow_eq hold its flow to the angle difference
when it is in service, and leave both free, within a bound that no network reaches, when it is not.

The reverse flow
v_flow_back of the arcs, its capacity row and its node-balance terms belong to model/core/, which shares them
with the other method_2way_1var_off arcs; :func:`nodeBalance_back_flow_terms` builds those balance terms.

Coarse steps (``new_stepduration`` groups): the nodes of a DC network component whose every line is a coarse
process and whose nodes share one set of coarse steps (``flex_data.coarse_angle_steps``) have one angle per coarse
step (an aliased level); every other angle stays per solve step.  dc_flow_eq follows the row rule — a coarse line
between two such nodes gets one row per coarse step (``dc_flow_eq_coarse``), any other line keeps a row per solve
step and reads a coarse flow at its constant value.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param, Sum, Where
from polar_high.engine import Var

from flextool.engine.input._axis_enums import cast_dim, join_aligned
from flextool.engine.model import _capacity, _coarse_flows
from flextool.engine.model._common import _has_rows
from flextool.engine.preprocess._provider_io import _provider_column, _provider_get

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build


# ---------------------------------------------------------------------------
# Feature detection


def has_feature(d) -> bool:
    """True when at least one node is in node_dc_power_flow and one connection in connection_dc_power_flow."""
    nd = getattr(d, "node_dc_power_flow", None)
    cd = getattr(d, "connection_dc_power_flow", None)
    if nd is None or cd is None:
        return False
    return nd.height > 0 and cd.height > 0


# ---------------------------------------------------------------------------
# Loader


def load_data(inp_dir: str | Path, *, provider=None) -> dict:
    """The DC power-flow sets and susceptance, as ``field_name -> DataFrame | Param | None``.

    Fields::

        node_dc_power_flow         (n,)
        connection_dc_power_flow   (p,)
        p_connection_susceptance   Param (p,)
        process_source_toSink_dc   (p, source, sink), one orientation per arc

    Every value is None when the feature is inactive (header-only frames).  Frames are read through
    ``provider``; ``inp_dir`` is accepted for the loaders' uniform call.
    """
    blank = dict(
        node_dc_power_flow       = None,
        connection_dc_power_flow = None,
        p_connection_susceptance = None,
        process_source_toSink_dc = None,
    )

    nd = _provider_column(provider, "input/node_dc_power_flow", "node", "n")
    cd = _provider_column(provider, "input/connection_dc_power_flow", "process", "p")

    pcs_raw = _provider_get(provider, "input/p_connection_susceptance", nonempty=True)
    pcs_param = None
    if pcs_raw is not None:
        df = pcs_raw.rename(
            {c: r for c, r in [
                ("process", "p"),
                ("p_connection_susceptance", "value"),
            ] if c in pcs_raw.columns}
        ).select("p", "value")
        # The provider may carry the value as text.
        if df["value"].dtype == pl.Utf8:
            df = df.with_columns(pl.col("value").cast(pl.Float64))
        pcs_param = Param(("p",), df)

    if nd is None and cd is None and pcs_param is None:
        return blank

    # One orientation per arc: process_source_sink lists a two-way connection in both directions, but
    # dc_flow_eq has one row per arc.
    sst = None
    if provider is not None and provider.has("solve_data/process_source_toSink"):
        sst = provider.get("solve_data/process_source_toSink")
        if sst is not None and sst.height > 0:
            sst = sst.rename({
                c: r for c, r in [
                    ("process", "p"),
                    ("source", "source"),
                    ("sink", "sink"),
                ] if c in sst.columns
            }).select("p", "source", "sink")
        else:
            sst = None

    return dict(
        node_dc_power_flow       = nd,
        connection_dc_power_flow = cd,
        p_connection_susceptance = pcs_param,
        process_source_toSink_dc = sst,
    )


# ---------------------------------------------------------------------------
# Arcs


#: Bound of the non-reference angles: π truncated to 8 digits, the literal the angle bounds have always used
#: (a change would shift the LP's bound values).
ANGLE_BOUND = 3.14159265


def dc_arcs_frame(d) -> pl.DataFrame | None:
    """(p, source, sink) of the DC arcs; None when there are none.

    A DC arc is an arc of a connection_dc_power_flow connection whose both end nodes are in
    node_dc_power_flow, in one orientation (process_source_toSink_dc; process_source_sink, which has both
    orientations, when that set is absent).  model/core/ adds these arcs to the v_flow_back arcs.
    """
    if (d.process_source_sink is None
            or d.connection_dc_power_flow is None
            or d.connection_dc_power_flow.height == 0):
        return None
    # source / sink carry the entity-union Enum, node_dc_power_flow.n the node Enum: widen n to match.
    _dc_n_e = d.node_dc_power_flow.with_columns(cast_dim(pl.col("n"), None, "e"))["n"]
    arcs_src = (getattr(d, "process_source_toSink_dc", None)
                if getattr(d, "process_source_toSink_dc", None) is not None
                else d.process_source_sink)
    if arcs_src is not d.process_source_sink:
        for col in ("p", "source", "sink"):
            target_dtype = d.process_source_sink.schema[col]
            if arcs_src.schema[col] != target_dtype:
                arcs_src = arcs_src.with_columns(pl.col(col).cast(target_dtype, strict=False))
    dc_arcs = (arcs_src
        .join(d.connection_dc_power_flow, on="p", how="inner")
        .filter(pl.col("source").is_in(_dc_n_e))
        .filter(pl.col("sink").is_in(_dc_n_e)))
    return dc_arcs if dc_arcs.height > 0 else None


# ---------------------------------------------------------------------------
# Variables


def add_variables(b: _Build) -> None:
    """Declare v_angle when the DC power-flow network is active, and v_line_in_service."""
    d = b.d
    if not has_feature(d) or d.dt is None or d.dt.height == 0:
        return
    angle_idx = d.node_dc_power_flow.join(d.dt, how="cross").select("n", "d", "t")
    if angle_idx.height == 0:
        return

    # ─── VAR. ─── v_angle ────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # −π ≤ v_angle[n,d,t] ≤ π   ∀ n ∈ node_dc_power_flow, (d,t) ∈ dt
    # Voltage angle of node n, radians (π = 3.14159265).  Variable bounds are
    # scalar, so the reference nodes are pinned to 0 by dc_reference_angle_eq.
    # ─── VAR. ─── v_angle (coarse-angle nodes) ───────────────────────────────
    # −π ≤ v_angle[n,d,b] ≤ π   ∀ n ∈ coarse-angle nodes, (d,b) the coarse steps of n (b = its first fine step)
    #   coarse-angle node = a node of a DC network component whose every line is a coarse process and whose
    #   nodes all have the same coarse steps (flex_data.coarse_angle_steps)
    # One angle per coarse step, held over its fine steps (a level: b.v_angle is indexed on every fine step,
    # _coarse_flows.alias).  Every node of a component with a DC line at the solve's step keeps an angle per solve
    # step, so the fine line keeps its per-step physics.
    b.angle_steps = _angle_steps(b)
    b.v_angle = _coarse_flows.alias(
        b, b.m.add_var("v_angle", ("n", "d", "t"), _coarse_flows.domain(b, angle_idx, b.angle_steps),
                       lower=-ANGLE_BOUND, upper=ANGLE_BOUND),
        angle_idx, b.angle_steps)

    switched = getattr(d, "dc_line_switched", None)
    if not _has_rows(switched):
        return
    # ─── VAR. ─── v_line_in_service ──────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_line_in_service[p,d] ∈ {0, 1}   ∀ (p,d) ∈ dc_line_switched
    #   dc_line_switched = the lines of process_whole_units whose capacity in d the solve can bring up from 0 (an investment, a life
    #   extension) or down to 0 (a retirement, when no part of a unit stays)
    # 1: line p has capacity in period d and is part of the network.  Continuous in [0, 1] with d.relax_whole_units: a line built in part then
    # follows its angles loosely, and the cost is a lower bound.
    b.v_line_in_service = b.m.add_var("v_line_in_service", ("p", "d"), switched.select("p", "d"), lower=0.0, upper=1.0,
                                      integer=not d.relax_whole_units)


def _angle_steps(b: _Build) -> pl.DataFrame:
    """``(n, d, b_first, t)`` of the coarse-angle nodes (``flex_data.coarse_angle_steps``); empty without any."""
    from flextool.engine.preprocess.flex_data import coarse_angle_steps

    if not b.has_coarse_proc:
        return pl.DataFrame(schema={c: pl.Utf8 for c in ("n", "d", "b_first", "t")})
    return coarse_angle_steps(b.d)


# ---------------------------------------------------------------------------
# Constraints


def add_constraints(b: _Build) -> None:
    """dc_reference_angle_eq, line_in_service_{min,max}, dc_flow_eq and dc_flow_switched_{max,min}, when the DC power-flow network is
    active; without it (``reduce_network_detail_method`` with *dc_power_flow*) line_in_service_max of the new lines."""
    if not b.has_proc:
        return
    if b.v_angle is None:
        _eq_line_in_service(b)
        return
    _eq_reference_angle(b)
    _eq_line_in_service(b)
    _eq_dc_flow(b)


def _eq_reference_angle(b: _Build) -> None:
    """dc_reference_angle_eq: the angle of each reference node is 0."""
    d = b.d
    if not _has_rows(d.node_reference_angle):
        return
    ref_idx = d.dt.join(d.node_reference_angle, on="d", how="inner").select("n", "d", "t")
    if ref_idx.height == 0:
        return

    # ─── EQ. ─── dc_reference_angle_eq ───────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_angle[n,d,t] = 0   ∀ (n,d) ∈ node_reference_angle, (d,t) ∈ dt
    #   (a coarse-angle node: (d,b) its coarse steps, b = the step's first fine step)
    # Fixes the angle reference of each connected DC network of the period (the lines of dc_line_period).
    if b.angle_steps is not None:
        ref_idx = _coarse_flows.domain(b, ref_idx, b.angle_steps)
    b.m.add_cstr(
        "dc_reference_angle_eq",
        over      = ref_idx,
        sense     = "==",
        lhs_terms = {"angle": Where(b.v_angle, ref_idx)},
        rhs_terms = {},
    )


def _eq_line_in_service(b: _Build) -> None:
    """line_in_service_{min,max}: a switched line is in service exactly when it has capacity, and a new line has one unit at most."""
    d = b.d
    most = getattr(d, "p_dc_line_most_units", None) if b.v_line_in_service is not None else None
    always = getattr(d, "p_new_line_one_unit", None)
    always = None if always is None else always.frame
    if most is not None and always is not None:
        always = join_aligned(always, d.dc_line_switched, on=["p", "d"], how="anti")
    cells = pl.concat([frame.select("p", "d") for frame in (None if most is None else most.frame, always) if frame is not None and frame.height]
                      or [pl.DataFrame(schema={"p": pl.Utf8, "d": pl.Utf8})])
    if cells.height == 0:
        return
    invested, retired = _capacity.process_in_service(b, cells.select("p").unique(), "_line")
    decided = {name: term for name, term in (("invested", invested), ("retired", None if retired is None else -retired)) if term is not None}
    existing = {} if d.p_process_existing_count is None else {"existing": d.p_process_existing_count}

    # ─── EQ. ─── line_in_service_min / line_in_service_max ───────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_line_in_service[p,d] ≤ cap[p,d]                                      ∀ (p,d) ∈ dc_line_switched   (line_in_service_min)
    # cap[p,d] ≤ most_units[p,d] · v_line_in_service[p,d]                    ∀ (p,d) ∈ dc_line_switched   (line_in_service_max)
    # cap[p,d] ≤ one_unit[p,d]                   ∀ (p,d) ∈ p_new_line_one_unit, ∉ dc_line_switched         (line_in_service_max)
    #   cap[p,d] = existing_count[p,d] + invested[p,d] − retired[p,d]  units in service (model/_capacity.py)
    #   one_unit = max(1, existing_count) of a new line (no existing capacity given in any period)
    #   most_units = one_unit of a new line, else what the line's limits allow and the line can use (_dc_network._most_units)
    # A line is in the network exactly when it has a unit.  A new line has one at most, also when an earlier solve built it and in a solve
    # without the power flow (the last form), because its reactance is that of one unit.
    in_service = {}
    if most is not None:
        b.m.add_cstr("line_in_service_min", over=d.dc_line_switched.select("p", "d"), sense="<=",
                     lhs_terms={"in_service": b.v_line_in_service, **{name: -term for name, term in decided.items()}}, rhs_terms=existing)
        in_service = {"in_service": -(b.v_line_in_service * most)}
    b.m.add_cstr("line_in_service_max", over=cells, sense="<=", lhs_terms={**decided, **in_service},
                 rhs_terms={**({"most": Param(("p", "d"), always)} if always is not None and always.height else {}),
                            **{name: -term for name, term in existing.items()}})


def angles_at_ends(b: _Build, arcs: pl.DataFrame) -> tuple:
    """The angles of the first and the second node of the DC *arcs* ``(p, source, sink)``, radians, open dims (p, source, d, t) and (p, sink, d, t): views of
    v_angle (same columns) indexed by the arc's source and sink node."""
    v_angle = b.v_angle
    return tuple(Where(Var(name=f"{v_angle.name}__as_{side}", dims=(side, "d", "t"), frame=v_angle.frame.rename({"n": side}),
                           lower=v_angle.lower, upper=v_angle.upper), arcs.select("p", side)) for side in ("source", "sink"))


def _eq_dc_flow(b: _Build) -> None:
    """dc_flow_eq, and dc_flow_switched_{max,min} of the switched lines: flow on each DC arc from the angle difference of its end
    nodes."""
    d, v_flow = b.d, b.v_flow
    if v_flow is None or d.p_unitsize is None or d.p_connection_susceptance is None:
        return
    dc_arcs = dc_arcs_frame(d)
    if dc_arcs is None:
        return

    # ─── EQ. ─── dc_flow_eq ──────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # (v_flow[p,s,k,d,t] − v_flow_back[p,s,k,d,t]) · unitsize[p]
    #   = susceptance[p] · (v_angle[s,d,t] − v_angle[k,d,t])
    #   ∀ (p,s,k) ∈ DC arcs (dc_arcs_frame) with (p,d) ∈ dc_line_period, ∉ dc_line_switched, (d,t) ∈ dt with (p,d,t) ∉ dc_line_out
    # A line without capacity in d that the solve cannot give any is not in dc_line_period, and a line with availability
    # 0 in (d,t) is in dc_line_out: its flow is 0, and a row would hold the angles of its nodes equal.
    # Linearised AC flow: the signed flow (MW) on a DC arc follows the angle difference of its end nodes.
    # v_flow_back is absent when the model has no reverse-flow variable.  The rows run over dt.
    # Row rule (coarse steps): a coarse line whose both end nodes are coarse-angle nodes gets one row per coarse
    # step, dc_flow_eq_coarse = the row's mean over the step (_coarse_flows.add_cstr; the susceptance is constant,
    # so it is the row itself on one flow and two angles per step).  Any other line keeps a row per solve step and
    # reads a coarse flow at its constant value (a coarse line in a component with a fine DC line holds the angle
    # difference of its per-step angles constant over the coarse step).
    over = dc_arcs.join(d.dt, how="cross").select("p", "source", "sink", "d", "t")
    if d.dc_line_period is not None:
        over = over.join(d.dc_line_period, on=["p", "d"], how="semi")
    if d.dc_line_out is not None:
        over = over.join(d.dc_line_out, on=["p", "d", "t"], how="anti")
    if over.height == 0:
        return
    switched = getattr(d, "dc_line_switched", None)
    if switched is not None:
        over_switched = over.join(switched, on=["p", "d"], how="semi")
        over = over.join(switched, on=["p", "d"], how="anti")
    flow_signed = Where(v_flow, dc_arcs)
    if b.v_flow_back is not None:
        flow_signed = flow_signed - b.v_flow_back
    at_source, at_sink = angles_at_ends(b, dc_arcs)
    angle_diff = (at_source - at_sink) * d.p_connection_susceptance
    if over.height > 0:
        _coarse_flows.add_row_rule_cstr(
            b, "dc_flow_eq",
            over      = over,
            sense     = "==",
            lhs_terms = {"flow": flow_signed * d.p_unitsize},
            rhs_terms = {"angle_diff": angle_diff},
            partition = _dc_partition(b, dc_arcs, over),
        )
    if switched is None or over_switched.height == 0:
        return

    # ─── EQ. ─── dc_flow_switched_max / dc_flow_switched_min ─────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # ± ((v_flow[p,s,k,d,t] − v_flow_back[p,s,k,d,t]) · unitsize[p] − susceptance[p] · (v_angle[s,d,t] − v_angle[k,d,t]))
    #   ≤ M[p,d,t] · (1 − v_line_in_service[p,d])
    #   ∀ (p,s,k) ∈ DC arcs with (p,d) ∈ dc_line_switched, (d,t) ∈ dt with (p,d,t) ∉ dc_line_out      (+: _max, −: _min)
    #   M (p_dc_line_big_m, MW) = susceptance · the largest angle difference that the ends of the line can have while it is out of service,
    #   whatever else is built (preprocess/flex_data/_dc_network._switched_bounds, at most 2 · the bound of v_angle)
    # A line in service follows the angles, as in dc_flow_eq; one without capacity has flow 0 (maxFlow) and leaves the angles free.
    # Row rule (coarse steps): dc_flow_switched_max_coarse / dc_flow_switched_min_coarse, as dc_flow_eq_coarse, with the mean of M.
    big_m = d.p_dc_line_big_m
    lhs = {"flow": flow_signed * d.p_unitsize, "angle_diff": -angle_diff}
    partition = _dc_partition(b, dc_arcs, over_switched)
    for name, sense, sign in (("dc_flow_switched_max", "<=", 1.0), ("dc_flow_switched_min", ">=", -1.0)):
        _coarse_flows.add_row_rule_cstr(
            b, name,
            over      = over_switched,
            sense     = sense,
            lhs_terms = {**lhs, "in_service": b.v_line_in_service * (big_m * sign)},
            rhs_terms = {"bound": big_m * sign},
            partition = partition,
        )


def _dc_partition(b: _Build, dc_arcs: pl.DataFrame, over: pl.DataFrame) -> "pl.DataFrame | None":
    """The coarse steps ``(p, source, sink, d, b_first, t, w)`` of the DC arcs whose line is a coarse process and
    whose both end nodes are coarse-angle nodes (:func:`_coarse_flows.row_partition`); None without any."""
    steps = b.angle_steps
    if steps is None or steps.height == 0:
        return None
    arcs = dc_arcs.select(*(pl.col(c).cast(pl.Utf8) for c in ("p", "source", "sink"))).unique()
    members = pl.concat([
        arcs.with_columns(kind=pl.lit("p"), e=pl.col("p")),
        arcs.with_columns(kind=pl.lit("n"), e=pl.col("source")),
        arcs.with_columns(kind=pl.lit("n"), e=pl.col("sink")),
    ]).sort("p", "source", "sink", "kind", "e")
    return _coarse_flows.row_partition(b, members, over, node_steps=steps)


# ---------------------------------------------------------------------------
# Node-balance terms of v_flow_back (used by model/core/)


def split_by_slope_at_source(arcs: pl.DataFrame, d, *, p_col: str = "p", source_col: str = "source"
                             ) -> "tuple[pl.DataFrame | None, pl.DataFrame]":
    """``(sloped, plain)``: the ``arcs`` (``p_col``, ``source_col``, sink, ...) whose flow at their source is the flow
    variable ``· slope`` (an arc of process_source_sink_eff with p_slope, as in nodeBalance_eq: the input drawn by
    ``v_flow``, the reverse flow ``v_flow_back`` that arrives, :func:`nodeBalance_back_flow_terms`) and the others (the flow
    variable itself).  ``sloped`` None without any.  The reserve and non-synchronous rows count the reverse infeed
    with it, the inertia row the input of a unit."""
    eff = getattr(d, "process_source_sink_eff", None)
    if getattr(d, "p_slope", None) is None or not _has_rows(eff) or arcs.height == 0:
        return None, arcs
    keys = eff.select(pl.col("p").alias(p_col), pl.col("source").alias(source_col), "sink").unique()
    sloped = join_aligned(arcs, keys, on=[p_col, source_col, "sink"], how="semi")
    if sloped.height == 0:
        return None, arcs
    return sloped, join_aligned(arcs, keys, on=[p_col, source_col, "sink"], how="anti")


def nodeBalance_back_flow_terms(arcs: pl.DataFrame | None, v_flow_back: Var | None, p_unitsize: Param,
                                p_step_duration: Param | None, *, group_nodes: pl.DataFrame | None = None,
                                exclude_arcs: pl.DataFrame | None = None, p_slope: Param | None = None,
                                slope_arcs: pl.DataFrame | None = None) -> dict:
    """The v_flow_back terms of nodeBalance_eq, open dims (n, d, t); {} without reverse flow.

    back_at_sink[n,d,t]   = − Σ_{(p,s,n) ∈ arcs} v_flow_back[p,s,n,d,t] · unitsize[p] · step_duration[d,t]
    back_at_source[n,d,t] = + Σ_{(p,n,k) ∈ arcs} v_flow_back[p,n,k,d,t] · unitsize[p] · σ[p,d,t] · step_duration[d,t]
      σ = slope[p,d,t] (1 / efficiency) for (p,n,k) ∈ slope_arcs (process_source_sink_eff), else 1
    The signed flow of an arc is v_flow − v_flow_back, so the reverse flow leaves the sink node and arrives
    at the source node.  ``arcs`` = every arc with a reverse-flow variable (twoway1var_arcs).  The forward flow
    draws v_flow · slope from the source of an arc with an efficiency, so the reverse flow delivers
    v_flow_back · slope there: one signed flow, f at the sink and f · slope at the source in both directions
    (the efficiency of a one-variable connection is a unit conversion between nodes in different units;
    otherwise it is not used and the slope is 1).
    ``p_step_duration`` None: power terms (no step_duration).  ``group_nodes`` (g, n): each term only at its
    (g, n) pairs, open dims (g, n, d, t); ``exclude_arcs`` (g, p, source, sink): those arcs left out for that g
    (the capacity margin, :func:`flextool.engine.model._balance_terms.balance_flow_terms`).
    """
    if v_flow_back is None or arcs is None or arcs.height == 0:
        return {}
    sink_as_n = arcs.with_columns(n=pl.col("sink")).select("p", "source", "sink", "n")
    src_as_n = arcs.with_columns(n=pl.col("source")).select("p", "source", "sink", "n")
    if group_nodes is not None:
        members = group_nodes.select("g", "n")
        sink_as_n = join_aligned(sink_as_n, members, on="n", how="inner")
        src_as_n = join_aligned(src_as_n, members, on="n", how="inner")
        if exclude_arcs is not None and exclude_arcs.height > 0:
            keys = ["g", "p", "source", "sink"]
            sink_as_n = join_aligned(sink_as_n, exclude_arcs.select(keys).unique(), on=keys, how="anti")
            src_as_n = join_aligned(src_as_n, exclude_arcs.select(keys).unique(), on=keys, how="anti")

    def energy(term):
        return term if p_step_duration is None else term * p_step_duration

    terms: dict = {}
    if sink_as_n.height > 0:
        terms["back_at_sink"] = -Sum(energy(Where(v_flow_back * p_unitsize, sink_as_n)),
                                     over=("p", "source", "sink"))
    if src_as_n.height > 0:
        sloped = None
        if p_slope is not None and slope_arcs is not None and slope_arcs.height > 0:
            sloped = join_aligned(src_as_n, slope_arcs.select("p", "source", "sink").unique(),
                                  on=["p", "source", "sink"], how="semi")
        if sloped is None or sloped.height == 0:
            terms["back_at_source"] = Sum(energy(Where(v_flow_back * p_unitsize, src_as_n)),
                                          over=("p", "source", "sink"))
        else:
            plain = join_aligned(src_as_n, sloped, on=list(src_as_n.columns), how="anti")
            term = Sum(energy(Where(v_flow_back * p_unitsize * p_slope, sloped)), over=("p", "source", "sink"))
            if plain.height > 0:
                term = term + Sum(energy(Where(v_flow_back * p_unitsize, plain)), over=("p", "source", "sink"))
            terms["back_at_source"] = term
    return terms
