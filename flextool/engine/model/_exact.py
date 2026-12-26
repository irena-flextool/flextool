"""The ``exclusive_mip`` transfer method: a connection flows in one direction per time step (a built-in storage with
``storage_method`` ``round_trip_exclusive_mip`` is such a connection: it never charges and discharges in one step).

Owns the variable v_exact_forward (one binary per exact connection and step: set to the forward direction) and the
rows maxFlow_exact_forward / maxFlow_exact_reverse.  The flows' capacity rows (maxFlow,
maxFlow_online) stay in model/core/ and model/_online.py; the connection reserve rows read :func:`exact_arcs` and
:func:`exact_bound` for their direction-switch rows (model/_reserve_connection.py).  A coarse exact connection
(``processCoarse``) has one direction per coarse step (an aliased level, like its flows) and its direction rows are
averaged over the step (``_coarse_flows.add_cstr``).
"""

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model import _coarse_flows
from flextool.engine.model._common import _has_rows, _utf8_keys

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build

# Data fields the exact rows need (checked when process_exact has rows).
EXACT: tuple[str, ...] = ("process_exact", "process_source_canonical", "p_flow_upper")


def has_feature(d) -> bool:
    """True when some connection uses the ``exclusive_mip`` transfer method."""
    return _has_rows(getattr(d, "process_exact", None))


def exact_arcs(d) -> "pl.DataFrame | None":
    """``(p, source, sink, forward)`` of the exact connections' v_flow arcs, in the dtypes of
    ``process_source_sink``; ``forward`` is True on the node_1 → node_2 arc (``process_source_canonical``).

    Only connections with both arcs in process_source_sink (a one-variable arc has no direction to switch).
    None when there is no such connection.
    """
    if not has_feature(d) or not _has_rows(d.process_source_sink):
        return None
    keys = ["p", "source", "sink"]
    pss = _utf8_keys(d.process_source_sink.lazy().select(keys), keys)
    ex = _utf8_keys(d.process_exact.lazy().select("p"), ["p"]).select("_p").unique()
    arcs = pss.join(ex, on="_p", how="semi")
    rev = arcs.select(pl.col("_p"), pl.col("_sink").alias("_source"), pl.col("_source").alias("_sink"))
    arcs = arcs.join(rev, on=["_p", "_source", "_sink"], how="semi")
    canon = (_utf8_keys(d.process_source_canonical.lazy().select("p", "source"), ["p", "source"])
             .select("_p", "_source").unique().with_columns(pl.lit(True).alias("forward")))
    out = (arcs.join(canon, on=["_p", "_source"], how="left")
           .with_columns(pl.col("forward").fill_null(False))
           .select(*keys, "forward").collect())
    # Exactly one forward arc per connection.
    n_fwd = out.filter(pl.col("forward")).select("p").unique().height
    if out.height == 0:
        return None
    if n_fwd != out.select("p").unique().height or out.filter(pl.col("forward")).height != n_fwd:
        raise ValueError(f"_exact: every exact connection needs one forward (node_1 → node_2) arc: {out}")
    return out


def exact_bound(d, arcs: "pl.DataFrame") -> Param:
    """Ū[p,source,sink,d,t] = p_flow_upper · max_share_of_capacity · availability over ``arcs`` × dt (unitsize units;
    max_share_of_capacity and availability default to 1).  p_flow_upper is the structural upper bound of the arc's
    flow (existing + the most the connection can invest by d, max_flow_for_unconstrained_variables for unlimited
    investment), so Ū is a valid big-M for the direction rows; without investment it is the existing capacity."""
    keys = ["p", "source", "sink"]
    grid = _utf8_keys(arcs.select(keys).unique().join(d.dt.select("d", "t"), how="cross").lazy(),
                      [*keys, "d", "t"])
    fu = (_utf8_keys(promote_param_to_dt(d.p_flow_upper, d.dt).select(*keys, "d", "t", "value"),
                     [*keys, "d", "t"])
          .select("_p", "_source", "_sink", "_d", "_t", pl.col("value").alias("__fu")))
    grid = grid.join(fu, on=["_p", "_source", "_sink", "_d", "_t"], how="left")
    coef = getattr(d, "p_arc_max_cap_coef", None)
    if coef is not None:
        grid = grid.join(_utf8_keys(coef.frame.lazy().select(*keys, "value"), keys)
                         .select("_p", "_source", "_sink", pl.col("value").alias("__coef")),
                         on=["_p", "_source", "_sink"], how="left")
    else:
        grid = grid.with_columns(pl.lit(None, pl.Float64).alias("__coef"))
    avail = getattr(d, "p_process_availability", None)
    if avail is not None:
        grid = grid.join(_utf8_keys(promote_param_to_dt(avail, d.dt).select("p", "d", "t", "value"), ["p", "d", "t"])
                         .select("_p", "_d", "_t", pl.col("value").alias("__av")),
                         on=["_p", "_d", "_t"], how="left")
    else:
        grid = grid.with_columns(pl.lit(None, pl.Float64).alias("__av"))
    frame = grid.with_columns(
        value=pl.col("__fu") * pl.col("__coef").fill_null(1.0) * pl.col("__av").fill_null(1.0)).collect()
    missing = frame.filter(pl.col("value").is_null())
    if missing.height > 0:
        raise ValueError("_exact: p_flow_upper has no value for exact arc(s) "
                         f"{missing.select(keys).unique().head(10).to_dicts()}.")
    return Param((*keys, "d", "t"), frame.select(*keys, "d", "t", "value"))


def add_variables(b: "_Build") -> None:
    """Declare v_exact_forward."""
    d = b.d
    if not has_feature(d) or b.v_flow is None:
        return
    for f in EXACT:
        if getattr(d, f, None) is None:
            raise ValueError(f"_exact: the exclusive_mip transfer method is used but {f} is not populated (None).")
    arcs = exact_arcs(d)
    if arcs is None:
        return
    b.exact_arcs = arcs

    # ─── VAR. ─── v_exact_forward ────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_exact_forward[p,d,t] ∈ {0, 1}   ∀ p ∈ process_exact with both arcs, (d,t) ∈ dt
    # 1: the exact connection is set to its forward direction (node_1 → node_2 of connection__node__node) in the
    # step, 0: to the reverse direction.  One binary per connection: the whole connection transfers in one
    # direction.  No cost, no inter-temporal link.  Continuous in [0, 1] when the solve's reduce_unit_detail_method
    # relaxes integers (d.relax_integrality); every such level also clears process_exact, so the variable is then
    # not declared at all.
    # ─── VAR. ─── v_exact_forward (coarse connections) ───────────────────────
    # v_exact_forward[p,d,b] ∈ {0, 1}   ∀ p ∈ processCoarse ∩ process_exact, (d,b) the coarse steps of p
    #   (b = its first fine step b_first)
    # One direction per coarse step, held over its fine steps (a level: b.v_exact_forward is indexed on every fine
    # step, _coarse_flows.alias), as the connection's flows are one value per coarse step.
    idx = arcs.select("p").unique(maintain_order=True).join(d.dt.select("d", "t"), how="cross")
    b.v_exact_forward = _coarse_flows.alias(
        b, b.m.add_var("v_exact_forward", ("p", "d", "t"), _coarse_flows.domain(b, idx), lower=0.0, upper=1.0,
                       integer=not d.relax_integrality), idx)


def add_constraints(b: "_Build") -> None:
    """maxFlow_exact_forward / maxFlow_exact_reverse."""
    if b.v_exact_forward is None:
        return
    d = b.d
    arcs = b.exact_arcs
    fwd = arcs.filter(pl.col("forward")).select("p", "source", "sink")
    rev = arcs.filter(~pl.col("forward")).select("p", "source", "sink")
    y = b.v_exact_forward

    # ─── EQ. ─── maxFlow_exact_forward / maxFlow_exact_reverse ───────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_flow[p,a,b,d,t] − Ū[p,a,b,d,t] · v_exact_forward[p,d,t]  ≤  0                         (forward)
    # v_flow[p,b,a,d,t] + Ū[p,b,a,d,t] · v_exact_forward[p,d,t]  ≤  Ū[p,b,a,d,t]              (reverse)
    #   ∀ p ∈ process_exact, (a,b) = (node_1, node_2), (d,t) ∈ dt
    #   Ū = p_flow_upper · max_share_of_capacity · availability (structural upper bound, units of unitsize)
    # An exact connection does not flow both ways at once (docs: the exact method needs a binary variable): in
    # each step it carries flow in one direction only.  maxFlow and maxFlow_online still bound each direction by
    # the built and the online capacity; with investment Ū is a valid big-M (GMPL used v_online_integer and the
    # unit count as the switch, which fails for a non-integer number of units).
    # A coarse connection: maxFlow_exact_forward_coarse / maxFlow_exact_reverse_coarse, the rows' mean over each
    # coarse step (_coarse_flows.add_cstr): v_flow ≤ Ū_b · v_exact_forward[p,d,b] with Ū_b the step mean of Ū —
    # the flow and the direction are one value per step.
    _coarse_flows.add_cstr(b, "maxFlow_exact_forward", over=fwd.join(d.dt.select("d", "t"), how="cross"),
                           sense="<=", lhs_terms={"flow": b.v_flow, "switch_neg": -(y * exact_bound(d, fwd))},
                           rhs_terms={"zero": 0.0})
    u_rev = exact_bound(d, rev)
    _coarse_flows.add_cstr(b, "maxFlow_exact_reverse", over=rev.join(d.dt.select("d", "t"), how="cross"),
                           sense="<=", lhs_terms={"flow": b.v_flow, "switch": y * u_rev},
                           rhs_terms={"upper": u_rev})
