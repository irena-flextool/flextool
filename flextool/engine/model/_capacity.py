"""Capacity in service: the investments and retirements counting in each period, built once per solve.

The capacity of a process ``p`` or a storage node ``n`` in period ``d`` is a linear expression over the existing
``v_invest`` / ``v_divest`` columns (no variable, row or parameter of its own), in units of ``unitsize``
(``state_unitsize`` for a node)::

    cap[e,d]      = existing[e,d] + invested[e,d] − retired[e,d]
    invested[e,d] = Σ_{d′ : (e,d′,d) ∈ alive}    v_invest[e,d′]
    retired[e,d]  = Σ_{d′ : (e,d′,d) ∈ retired}  v_divest[e,d′]  +  v_divested_built[e,d]  −  v_extended[e,d]
    prebuilt[e,d] = Σ_{d′ : (e,d′,d) ∈ prebuilt} v_invest[e,d′]

    alive    = {(e,d′,d) : d in service of the investment cohort (e,d′)}: y_on ≤ y[d] < y_eol, along the scenario
               lineage of a fan (``cohort_alive``)
    prebuilt = {(e,d′,d) ∈ alive : y[d] > y_on}: in service from the start of d, not starting to operate in d
    retired  = {(e,d′,d) : (e,d′) ∈ divest options, (d′,d) ∈ dd_forward (y[d′] ≤ y[d]), d in service of the
               existing cohort of e (y[d] < y_eol)}

``v_divested_built[e,d]`` is the model-built capacity retired so far that still counts in d (``_retire_built``:
the retirements of each model-built cohort while it is in service; absent without retirable model-built capacity,
so every existing-only row keeps its terms).  ``v_extended[e,d]`` is the extended capacity in service in d
(``_extend``: the cohorts kept beyond their end of life), a capacity term of its own that the capacity rows carry
with the retirements (it is never an investment: the investment limits do not read ``cap``); absent without a
life extension.
``y_on`` / ``y_eol`` are the start of operation and the end of life of a cohort (``preprocess/params/_cohorts.py``,
the only lifetime-gate code).  The sets come from :func:`._cohorts.in_service`; the constants ``existing`` are the
solve's existing capacity Params (``existing_count_p`` units of a process, ``existing_state_n`` MWh of a storage
node, ``existing_mw_e`` MW / MWh of an entity, ``existing_cohort_size_e`` the pre-existing capacity that can be
retired).  Each model site keeps its own domain (members, coefficient, joins) and reads the frames and sums here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl
from polar_high import Param, Sum, Where

from flextool.engine.input._axis_enums import align_join_dtypes
from flextool.engine.model import _extend, _retire_built
from flextool.engine.model._common import _entity_rows, _var_view
from flextool.engine.preprocess.params._cohorts import InService, in_service

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build


@dataclass
class CapacityInService:
    """The capacity-in-service frames and sums of a solve (module docstring)."""

    frames: InService
    #: ``invested[p,d]`` / ``retired[p,d]`` of every process with a ``v_invest_p`` / ``v_divest_p`` (or
    #: ``v_divested_built_p``) column, dims ``(p, d)``; ``None`` without the variable.  Read by maxFlow, maxOutputSum, the ramp limits, the
    #: piecewise conversion, the profiles and the connection reserves.
    invested_p: Any = None
    retired_p: Any = None
    existing_count_p: Param | None = None
    existing_state_n: Param | None = None
    existing_mw_e: Param | None = None
    existing_cohort_size_e: Param | None = None

    @property
    def alive(self) -> pl.DataFrame:
        """``[e, d_invest, d]``: the investments in service in ``d``."""
        return self.frames.alive

    @property
    def prebuilt(self) -> pl.DataFrame:
        """``[e, d_invest, d]``: the investments in service from the start of ``d``."""
        return self.frames.prebuilt

    def retired_frame(self, axis: str) -> pl.DataFrame:
        """``[p, d_divest, d]`` (``axis="p"``) / ``[n, d_divest, d]`` (``axis="n"``): the retirements of existing
        capacity counting in ``d``."""
        return self.frames.retired(axis)


def build_capacity(b: "_Build") -> CapacityInService:
    """The :class:`CapacityInService` of ``b``: the frames of the solve's cohorts and the cached process sums."""
    d = b.d
    cap = CapacityInService(
        frames=in_service(d),
        existing_count_p=getattr(d, "p_process_existing_count", None),
        existing_state_n=getattr(d, "p_state_existing_capacity", None),
        existing_mw_e=getattr(d, "p_entity_all_existing", None),
        existing_cohort_size_e=getattr(d, "p_entity_pre_existing", None))
    if not b.has_proc:
        return cap
    if b.has_divest_p:
        divested = _var_view(b.v_divest_p, "__at_divest", {"d": "d_divest"}, to_axis=True)
        cap.retired_p = Sum(Where(divested, cap.retired_frame("p")), over=("d_divest",))
    built = _retire_built.retired(b, "p")
    if built is not None:
        cap.retired_p = built if cap.retired_p is None else cap.retired_p + built
    ext = _extend.extended(b, "p")
    if ext is not None:
        cap.retired_p = -ext if cap.retired_p is None else cap.retired_p - ext
    if b.has_invest_p:
        invested = _var_view(b.v_invest_p, "__at_invest", {"d": "d_invest"}, to_axis=True)
        alive = _entity_rows(cap.alive, "e", d.process_source_sink, "p")
        cap.invested_p = Sum(Where(invested, alive), over=("d_invest",))
    return cap


def process_in_service(b: "_Build", procs: pl.DataFrame, tag: str) -> tuple:
    """``(invested[p,d], retired[p,d])`` of the processes ``procs`` (``[p]``), dims (p, d); each ``None`` without the
    variable or without a period in service.  ``tag`` keeps the variable-view names of different callers apart."""
    invested = retired = None
    if b.has_invest_p:
        alive = _entity_rows(b.cap.alive, "e", procs, "p")
        if alive.height > 0:
            view = _var_view(b.v_invest_p, "__at_invest" + tag, {"d": "d_invest"}, to_axis=True)
            invested = Sum(Where(view, alive), over=("d_invest",))
    if b.has_divest_p:
        active = _entity_rows(b.cap.retired_frame("p"), "p", procs, "p")
        if active.height > 0:
            view = _var_view(b.v_divest_p, "__at_divest" + tag, {"d": "d_divest"}, to_axis=True)
            retired = Sum(Where(view, active), over=("d_divest",))
    built = _retire_built.retired(b, "p")
    if built is not None:
        rows = _entity_rows(_retire_built.retired_frame(b, "p"), "p", procs, "p")
        if rows.height > 0:
            term = Where(built, rows)
            retired = term if retired is None else retired + term
    ext = _extend.capacity_term(b, "p", procs)
    if ext is not None:
        retired = -ext if retired is None else retired - ext
    return invested, retired


def node_in_service(b: "_Build", nodes: pl.DataFrame, tag: str, coef: "Param | None" = None) -> tuple:
    """``(invested[n,d], retired[n,d])`` of the storage nodes ``nodes``, dims (n, d), each multiplied by ``coef``
    inside the sum; each ``None`` without the variable or without a period in service.  ``tag`` keeps the
    variable-view names of different callers apart."""
    invested = retired = None
    if b.has_invest_n:
        view = _var_view(b.v_invest_n, "__at_invest" + tag, {"d": "d_invest"}, to_axis=True)
        alive = _entity_rows(b.cap.alive, "e", nodes, "n")
        if alive.height > 0:
            invested = Sum(Where(view if coef is None else view * coef, alive), over=("d_invest",))
    if b.has_divest_n:
        view = _var_view(b.v_divest_n, "__at_divest" + tag, {"d": "d_divest"}, to_axis=True)
        active = _entity_rows(b.cap.retired_frame("n"), "n", nodes, "n")
        if active.height > 0:
            retired = Sum(Where(view if coef is None else view * coef, active), over=("d_divest",))
    built = _retire_built.retired(b, "n")
    if built is not None:
        rows = _entity_rows(_retire_built.retired_frame(b, "n"), "n", nodes, "n")
        if rows.height > 0:
            term = Where(built if coef is None else built * coef, rows)
            retired = term if retired is None else retired + term
    ext = _extend.capacity_term(b, "n", nodes, coef)
    if ext is not None:
        retired = -ext if retired is None else retired - ext
    return invested, retired


def node_capacity_change_terms(b: "_Build", nodes: pl.DataFrame, tag: str) -> dict:
    """``{"divest": retired[n,d], "invest_neg": −invested[n,d]}`` of the storage nodes ``nodes`` (the terms present)."""
    invested, retired = node_in_service(b, nodes, tag)
    terms: dict = {}
    if retired is not None:
        terms["divest"] = retired
    if invested is not None:
        terms["invest_neg"] = -invested
    return terms


def decision_cells(b: "_Build", axis: str) -> pl.DataFrame:
    """``[axis, d]``: the processes (``axis="p"``) or storage nodes (``"n"``) whose capacity in d carries a decision
    of the solve — an investment in service (``alive``), a counted retirement of existing capacity (``retired``) or
    of model-built capacity (``v_divested_built``), an extension (``v_extended``): the (entity, period) where ``cap``
    has a variable term."""
    parts: list[pl.DataFrame] = []
    invest = getattr(b, f"v_invest_{axis}", None)
    if invest is not None:
        parts.append(_entity_rows(b.cap.alive, "e", invest.frame.select(axis).unique(), axis).select(axis, "d"))
    divest = getattr(b, f"v_divest_{axis}", None)
    if divest is not None:
        parts.append(_entity_rows(b.cap.retired_frame(axis), axis, divest.frame.select(axis).unique(), axis)
                     .select(axis, "d"))
    parts += [_retire_built.retired_frame(b, axis), _extend.extended_frame(b, axis)]
    out = parts[0]
    for part in parts[1:]:
        out, part = align_join_dtypes(out, part, [axis, "d"])
        out = pl.concat([out, part])
    return out.unique(maintain_order=True)


def existing_not_retired(b: "_Build") -> "pl.DataFrame | None":
    """``[e, d, value]``: the existing cohort's capacity in d (``p_entity_pre_existing``, MW, MWh) less its
    retirements realized by earlier solves of a chain that still count in d (``p_entity_retired_carried``); None
    without existing capacity."""
    pre = b.cap.existing_cohort_size_e
    if pre is None:
        return None
    frame = pre.frame
    carried = getattr(b.d, "p_entity_retired_carried", None)
    if carried is not None and carried.frame.height > 0:
        frame, carried_frame = align_join_dtypes(frame, carried.frame.rename({"value": "carried"}), ["e", "d"])
        frame = (frame.join(carried_frame, on=["e", "d"], how="left")
                      .with_columns(value=pl.col("value") - pl.col("carried").fill_null(0.0))
                      .drop("carried"))
    return frame


__all__ = ["CapacityInService", "build_capacity", "decision_cells", "existing_not_retired", "node_capacity_change_terms",
           "node_in_service"]
