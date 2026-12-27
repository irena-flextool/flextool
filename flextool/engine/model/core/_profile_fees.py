"""Compliance fees on profile limits (priced limits, family 3; ``model/_priced_limits`` has the shared rule).

A profile row bounds a flow (``profile_flow_*``) or a storage state (``profile_state_*``) by PK = profile·av·capacity
in service; its ``profile_method`` makes sides hard: upper_limit above, lower_limit below, fixed both, none neither
(``preprocess/params/_profile_fees.HARD_SIDES``).  ``fee_above`` / ``fee_below`` make a side priced:

* **a hard side priced** — the existing row (with its reserve terms) gets − Σ_tier vq_above / + Σ_tier vq_below: one
  excess for the flow and its reserve, so a ladder counts them together (a *fixed* flow with reserve has the rows of both
  limits, ``_profiles._row_arcs``);
* **the free side of an upper_limit (lower_limit) flow row priced with one unlimited tier, the other side hard and
  unpriced** — the determined deviation (no variable, no row): the objective gets fee·(PK − net)
  (fee·(net − PK), net = the arc's flow, ``_common.net_flow``), charged on the flow without its reserve terms, so up-reserve held in the headroom counts
  as curtailment (the producer forgoes production to provide it); the constant part fee·profile·av·existing goes
  to ``add_obj_constant``;
* **any other priced free side** — a deviation row on the bare flow (state): an equality when the other side is
  hard and unpriced (a ladder on the curtailment side: the tiers are exact), else an inequality (the other side free
  or priced; a ``none`` row is a soft target such as a storage rule curve).

The deviation variables are in the row's units (unitsize of the process, state_unitsize of the node); their tier
caps are the fee ladder's quantities (MW, MWh) over those units.  :func:`flow_plan` / :func:`state_plan` decide the
rows once per build (they declare the variables); the profile rows read :meth:`_Plan.relax_terms`,
:func:`add_constraints` writes the deviation rows and :func:`objective_terms` the fees.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl
from polar_high import Param, Sum
from polar_high.engine import Expr

from flextool.engine.input._axis_enums import align_join_dtypes
from flextool.engine.model import _coarse_flows
from flextool.engine.model import _priced_limits
from flextool.engine.model._common import _var_view, net_flow
from flextool.engine.model.core._context import _Build
from flextool.engine.preprocess.params._profile_fees import ARC_KEYS, HARD_SIDES, NODE_KEYS, SIDES

TIER = _priced_limits.TIER
#: The relaxed term of each side in a row: − Σ vq_above (the row may go above), + Σ vq_below.
_SIGN = {"above": -1.0, "below": 1.0}


@dataclass
class _Plan:
    """The compliance-fee rows of the flow (``kind`` "flow") or state ("state") profile rows of a build."""

    kind: str
    keys: tuple[str, ...] = ()
    #: side -> (fee, quantity) Params of the FlexData
    fees: dict = field(default_factory=dict)
    #: side -> the deviation variable (indexed on every fine step)
    vars: dict = field(default_factory=dict)
    #: side -> the profile methods whose hard side it relaxes in some cell
    relaxed: dict = field(default_factory=dict)
    #: (family, sense, side, cells (keys…, d, t)) of the deviation rows
    rows: list = field(default_factory=list)
    #: side -> the cells (keys…, d) of a determined deviation (flows only)
    determined: dict = field(default_factory=dict)

    def relax_terms(self, method: str) -> dict:
        """The left-side terms that the profile rows of the ``profile_method`` *method* (``profile_flow_<method>`` and its
        ``_reserve…`` rows, ``profile_state_<method>``) get from the fees on its hard sides; empty without such a fee.  The flow rows of
        a limit also hold the fixed arcs with reserve (``_profiles._row_arcs``), with the fees of the fixed profile.  A *method* without a
        hard side has no such row: ``ValueError``."""
        if not HARD_SIDES.get(method):
            raise ValueError(f"relax_terms: {method!r} is not a profile_method with a hard side")
        methods = {method, "fixed"} if self.kind == "flow" else {method}
        return {f"fee_{side}": self._term(self.vars[side], side) for side in HARD_SIDES[method]
                if methods & set(self.relaxed.get(side, ()))}

    def relax_term(self, side: str, *, opposite: bool = False) -> "Expr | None":
        """The left-side term of a row that holds a flow and its reserve on *side* of its profile; with *opposite* of the profile
        ``f_other`` on the opposite arc.  None when no such profile has a fee there."""
        if not {"upper_limit" if side == "above" else "lower_limit", "fixed"} & set(self.relaxed.get(side, ())):
            return None
        var = self.vars[side]
        return self._term(_var_view(var, "__other_arc", {"source": "sink", "sink": "source", "f": "f_other"}) if opposite else var,
                          side)

    @staticmethod
    def _term(var, side: str) -> "Expr":
        return _priced_limits.deviation(var) * _SIGN[side]


def flow_plan(b: _Build) -> _Plan:
    """The :class:`_Plan` of the flow profile rows (declared on first use)."""
    if "flow" not in b.profile_fee_plans:
        b.profile_fee_plans["flow"] = _plan(b, "flow")
    return b.profile_fee_plans["flow"]


def state_plan(b: _Build) -> _Plan:
    """The :class:`_Plan` of the storage state profile rows (declared on first use)."""
    if "state" not in b.profile_fee_plans:
        b.profile_fee_plans["state"] = _plan(b, "state")
    return b.profile_fee_plans["state"]




def _join(left: pl.DataFrame, right: pl.DataFrame, on: "list[str]", how: str = "inner") -> pl.DataFrame:
    left, right = align_join_dtypes(left, right, on)
    return left.join(right, on=on, how=how)


def fee_groups(d, kind: str) -> "tuple[tuple[str, ...], dict, dict]":
    """``(keys, fees, groups)`` of the flow (``kind`` "flow") or state ("state") profile rows of FlexData ``d``:
    ``fees`` {side: (fee, quantity)}, ``groups`` {(group, side): cells (keys…, d, method)} with the groups
    ``relax`` (a hard side priced), ``eq`` / ``soft`` (a priced free side with a deviation row, equality /
    inequality) and ``det`` (a determined deviation, flows only); empty without a fee (module docstring)."""
    flow = kind == "flow"
    keys = ARC_KEYS if flow else NODE_KEYS
    rows = getattr(d, "process_profile_priced" if flow else "node_profile_priced", None)
    prefix = "p_process_profile_fee_" if flow else "p_node_profile_fee_"
    fees = {side: (getattr(d, f"{prefix}{side}"), getattr(d, f"{prefix}{side}_quantity")) for side in SIDES
            if getattr(d, f"{prefix}{side}", None) is not None}
    if not fees or rows is None or rows.height == 0:
        return keys, fees, {}
    # (keys…, d) of each priced side, whether its fee is one unlimited tier there.
    by_side = {}
    for side, (_fee, quantity) in fees.items():
        by_side[side] = (quantity.frame.group_by(*keys, "d")
                         .agg(((pl.len() == 1) & pl.col("value").is_infinite().all()).alias(f"{side}_single"))
                         .with_columns(pl.lit(True).alias(side)))
    cells = pl.concat([f.select(*keys, "d") for f in by_side.values()], how="vertical_relaxed").unique()
    cells = _join(rows.select(*keys, "method"), cells, list(keys))
    for side in SIDES:
        if side in by_side:
            cells = _join(cells, by_side[side], [*keys, "d"], how="left")
        else:
            cells = cells.with_columns(pl.lit(None, dtype=pl.Boolean).alias(side),
                                       pl.lit(None, dtype=pl.Boolean).alias(f"{side}_single"))
    cells = cells.with_columns(pl.col(c).fill_null(False) for c in ("above", "below", "above_single", "below_single"))
    method, above, below = pl.col("method"), pl.col("above"), pl.col("below")
    up, lo, fx, no = (method == "upper_limit"), (method == "lower_limit"), (method == "fixed"), (method == "none")
    det_below = up & below & ~above & pl.col("below_single") & flow
    det_above = lo & above & ~below & pl.col("above_single") & flow
    groups = {
        # the hard side priced: a term in the profile row
        ("relax", "above"): above & (up | fx),
        ("relax", "below"): below & (lo | fx),
        # the free side priced, the other side hard and unpriced: an equality on the bare flow (state)
        ("eq", "below"): up & below & ~above & ~det_below,
        ("eq", "above"): lo & above & ~below & ~det_above,
        # the free side priced, the other side free or priced: an inequality on the bare flow (state)
        ("soft", "below"): below & ((up & above) | no),
        ("soft", "above"): above & ((lo & below) | no),
        ("det", "below"): det_below,
        ("det", "above"): det_above,
    }
    return keys, fees, {key: cells.filter(mask).select(*keys, "d", "method") for key, mask in groups.items()}


def _plan(b: _Build, kind: str) -> _Plan:
    d = b.d
    keys, fees, parts = fee_groups(d, kind)
    plan = _Plan(kind, keys, fees)
    if not parts or not (b.has_proc if kind == "flow" else b.has_storage):
        return plan
    steps = d.dt.select("d", "t").unique()
    for side in SIDES:
        plan.relaxed[side] = set(parts[("relax", side)].get_column("method").to_list())
        if parts[("det", side)].height > 0:
            plan.determined[side] = parts[("det", side)].select(*keys, "d")
        with_var = pl.concat([parts[(g, side)].select(*keys, "d") for g in ("relax", "eq", "soft")],
                             how="vertical_relaxed")
        if with_var.height == 0:
            continue
        index = _join(with_var, steps, ["d"]).select(*keys, "d", "t")
        plan.vars[side] = _declare(b, kind, side, index, fees[side][1])
        for group, sense in (("eq", "=="), ("soft", ">=" if side == "below" else "<=")):
            part = parts[(group, side)]
            if part.height > 0:
                family = f"profile_{kind}_fee_{side}" + ("_soft" if group == "soft" else "")
                plan.rows.append((family, sense, side, _join(part.select(*keys, "d"), steps, ["d"])
                                  .select(*keys, "d", "t")))
    return plan


def _declare(b: _Build, kind: str, side: str, index: pl.DataFrame, quantity: Param):
    """The deviation variable of ``side`` over ``index`` with the tier caps of ``quantity`` in the row's units."""
    d = b.d
    qty = quantity.frame
    if kind == "flow":
        size, on = d.p_unitsize.frame, ["p"]
    else:
        size, on = d.p_state_unitsize.frame, ["n"]
    qty = (_join(qty, size.select(*on, pl.col("value").alias("__us")), on)
           .with_columns(value=pl.col("value") / pl.col("__us")).drop("__us"))
    caps = Param(quantity.dims, qty.select(*quantity.dims, "value"))
    # ─── VAR. ─── vq_profile_flow_above, vq_profile_flow_below, vq_profile_state_above, vq_profile_state_below ──
    # ─────────────────────────────────────────────────────────────────────────
    # vq_profile_flow_{above,below}[p,source,sink,f,tier,d,t] ∈ [0, quantity[p,source,sink,f,d,tier] / unitsize[p]]
    #   ∀ (p,source,sink,f) a profiled arc with fee_above / fee_below in d whose side needs a variable (a hard side
    #   priced, or a free side priced without the determined deviation), tier its fee's tiers
    # vq_profile_state_{above,below}[n,f,tier,d,t] ∈ [0, quantity[n,f,d,tier] / state_unitsize[n]]
    #   ∀ (n,f) a storage state profile with a fee on that side in d
    # The flow's (state's) deviation above or below the profile, in units of unitsize (state_unitsize), split into
    # the tiers of the fee ladder (a constant, period or time fee: one unlimited tier "1"); a coarse process's flow
    # deviation is one column per coarse step, held over its fine steps (_coarse_flows.alias), as its flow.
    steps = (b.coarse_steps.select("p", "d", "b_first", "t") if kind == "flow" and b.has_coarse_proc
             else None)
    return _priced_limits.add_deviation(b, f"vq_profile_{kind}_{side}", index, caps, steps=steps)


def add_constraints(b: _Build) -> None:
    """The deviation rows of the profile fees (module docstring)."""
    from flextool.engine.model.core._profiles import flow_in_service, flow_limit_terms
    from flextool.engine.model.core._storage_state import state_limit_terms

    flow = flow_plan(b)
    invested, divested = flow_in_service(b) if flow.rows else (None, None)
    # ─── EQ. ─── profile_flow_fee_below, profile_flow_fee_above, profile_flow_fee_below_soft, profile_flow_fee_above_soft ──
    # ─────────────────────────────────────────────────────────────────────────
    # net[p,s,k,d,t] − profile[f,d,t]·av[p,d,t]·invested[p,d] + profile[f,d,t]·av[p,d,t]·retired[p,d]
    #   + Σ_tier vq_profile_flow_below[p,s,k,f,tier,d,t]   (_fee_below rows)
    #   − Σ_tier vq_profile_flow_above[p,s,k,f,tier,d,t]   (_fee_above rows)
    #   = (profile_flow_fee_below, profile_flow_fee_above) / ≥ (profile_flow_fee_below_soft) /
    #   ≤ (profile_flow_fee_above_soft)   profile[f,d,t] · av[p,d,t] · existing_count[p,d]
    #   net = v_flow − v_flow_back on the arc of a one-variable connection, v_flow on any other arc (_common.net_flow)
    #   ∀ (p,s,k,f) of process_profile_priced, (d,t) ∈ dt with the fee on that side in d:
    #     _fee_below: upper_limit, fee_below a ladder (or capped tier), no fee_above
    #     _fee_above: lower_limit, fee_above a ladder (or capped tier), no fee_below
    #     _fee_below_soft: upper_limit with fee_above too, or none;  _fee_above_soft: lower_limit with fee_below too,
    #     or none
    # The deviation of the flow alone from the profile on a side its profile_method leaves free: the profile_flow_*
    # row (with its reserve terms) stays as it is, so on an upper_limit row the up-reserve held in the headroom is
    # part of the deviation below (forgone production).  An equality where the other side is hard and unpriced (the
    # tiers then are the exact deviation, a free first tier included); an inequality where it is free or priced
    # (the fees make it tight; a fee-0 tier may be reported anywhere in its free range).  An upper_limit
    # (lower_limit) row with one unlimited tier and the other side unpriced has no row: its deviation is determined
    # (OBJ. profile_fee).  A coarse process's rows are averaged over its coarse steps (_coarse_flows.add_cstr).
    for family, sense, side, cells in flow.rows:
        cap_lhs, rhs = flow_limit_terms(b, cells.select(*ARC_KEYS).unique(), invested, divested)
        lhs = {"flow": net_flow(b, cells), **cap_lhs, f"fee_{side}": _priced_limits.deviation(flow.vars[side]) * _SIGN[side]}
        _coarse_flows.add_cstr(b, family, over=cells, sense=sense, lhs_terms=lhs, rhs_terms={"limit": rhs})
    state = state_plan(b)
    # ─── EQ. ─── profile_state_fee_below, profile_state_fee_above, profile_state_fee_below_soft, profile_state_fee_above_soft ──
    # ─────────────────────────────────────────────────────────────────────────
    # v_state[n,d,t] − profile[f,d,t]·av[n,d,t]·invested[n,d] + profile[f,d,t]·av[n,d,t]·retired[n,d]
    #   + Σ_tier vq_profile_state_below[n,f,tier,d,t]   (_fee_below rows)
    #   − Σ_tier vq_profile_state_above[n,f,tier,d,t]   (_fee_above rows)
    #   = / ≥ (_fee_below_soft) / ≤ (_fee_above_soft)   profile[f,d,t] · av[n,d,t] · capacity[n,d] / state_unitsize[n]
    #   ∀ (n,f) of node_profile_priced, (d,t) ∈ dt with the fee on that side in d:
    #     _fee_below: upper_limit with fee_below, no fee_above;  _fee_above: lower_limit with fee_above, no fee_below
    #     _fee_below_soft: upper_limit with fee_above too, or none;  _fee_above_soft: lower_limit with fee_below too,
    #     or none
    # The deviation of the storage state from its profile on a side its profile_method leaves free, as for the
    # flows (no determined deviation for a state: every priced side has a variable).  A none profile with fees is a
    # soft target, e.g. a rule curve.
    for family, sense, side, cells in state.rows:
        cap_lhs, rhs = state_limit_terms(b, cells.select(*NODE_KEYS).unique())
        lhs = {"state": b.v_state, **cap_lhs, f"fee_{side}": _priced_limits.deviation(state.vars[side]) * _SIGN[side]}
        b.m.add_cstr(family, over=cells, sense=sense, lhs_terms=lhs, rhs_terms={"limit": rhs})


def objective_terms(b: _Build) -> "Expr | None":
    """The compliance fees of the profile rows (module docstring)."""
    from flextool.engine.model.core._objective import _sum_terms
    from flextool.engine.model.core._profiles import flow_in_service, flow_limit_terms

    d = b.d
    flow, state = flow_plan(b), state_plan(b)
    if not (flow.vars or flow.determined or state.vars):
        return None

    # ─── OBJ. ─── profile_fee ────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # + Σ vq_profile_flow_{above,below}[p,s,k,f,tier,d,t] · unitsize[p] · fee_{above,below}[p,s,k,f,d,(t),tier]
    #     · w_op[d,t]
    # + Σ vq_profile_state_{above,below}[n,f,tier,d,t] · state_unitsize[n] · fee_{above,below}[n,f,d,(t),tier]
    #     · w_op[d,t]
    # + Σ_{(p,s,k,f,d) determined below} fee_below[p,s,k,f,d,(t)] · unitsize[p] · w_op[d,t]
    #     · ( profile[f,d,t]·av[p,d,t]·(existing_count[p,d] + invested[p,d] − retired[p,d]) − net[p,s,k,d,t] )
    # + Σ_{(p,s,k,f,d) determined above} fee_above[p,s,k,f,d,(t)] · unitsize[p] · w_op[d,t]
    #     · ( net[p,s,k,d,t] − profile[f,d,t]·av[p,d,t]·(existing_count[p,d] + invested[p,d] − retired[p,d]) )
    #   net = v_flow − v_flow_back on the arc of a one-variable connection, v_flow on any other arc (_common.net_flow)
    #   w_op = b.op_factor (step duration · timestep weight · branch weight)
    # The fee [CUR/MWh; on a state CUR/MWh per hour] of each tier of the deviation, weighted like an operating
    # cost.  The determined deviation (an upper_limit row's curtailment, a lower_limit row's excess, one unlimited
    # tier) is charged on the flow without its reserve terms and scales with the capacity in service; its part
    # fee·unitsize·w_op·profile·av·existing_count is a constant (Problem.add_obj_constant, scaled like the
    # objective), so the LP differs from the one without the fee only in its objective coefficients.
    pieces = []
    for plan, size in ((flow, d.p_unitsize), (state, d.p_state_unitsize)):
        for side, var in plan.vars.items():
            pieces.append(_priced_limits.fee_cost(var, plan.fees[side][0], b.op_factor * size))
    if flow.determined:
        invested, divested = flow_in_service(b)
        for side, cells in flow.determined.items():
            fee = _join(flow.fees[side][0].frame, cells, [*ARC_KEYS, "d"], how="semi")
            dims = tuple(c for c in flow.fees[side][0].dims if c != TIER)
            weight = Param(dims, fee.select(*dims, "value")) * d.p_unitsize * b.op_factor
            cap_lhs, rhs = flow_limit_terms(b, cells.select(*ARC_KEYS).unique(), invested, divested)
            sign = 1.0 if side == "above" else -1.0      # the deviation is sign·(x − PK)
            for term in (net_flow(b, cells), *cap_lhs.values()):
                pieces.append(Sum(term * weight) * sign)
            constant = (rhs * weight).frame
            total = constant.sort([c for c in constant.columns if c != "value"])["value"].sum()
            if total:
                b.m.add_obj_constant(-sign * float(total) * b.scale_the_objective)
    return _sum_terms(pieces)
