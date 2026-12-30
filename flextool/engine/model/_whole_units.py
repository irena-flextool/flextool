"""Capacity decided in whole units: the investments, retirements and extensions of the processes that ask for it.

``connection.capacity_integrality_method`` *integer* (``d.process_whole_units``) makes every capacity decision of the process a
whole number of units of ``virtual_unitsize``.  Each decision column gets an integer column of its own, equal to it: the decision
columns stay continuous (one variable family holds the processes of both kinds), so the costs, limits, cohorts, user constraints
and results read what they always read.

Each decision is whole, not only the capacity in service that they add up to: in the sum 0.4 units given up and 1.4 units built
are one whole unit, as are 2.6 units extended and 0.4 built.  What was in service before stays as it is, so a part of a unit in
``existing`` is kept until its lifetime ends.

A solve whose ``reduce_network_detail_method`` leaves out *whole_units* (``d.relax_whole_units``) has none of this: the LP of *linear*.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool import run_warnings
from flextool.engine.input._axis_enums import keys_utf8
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _extend, _retire_built
from flextool.engine.model._common import _entity_rows, _has_rows
from flextool.engine.preprocess.flex_data._line_capacity import NO_CAPACITY, positive_values

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build

#: Units: a part that differs by less from a whole unit is one (the rounding of the solver).
IN_PART = 1e-6
#: ``{decision family: (its integer family, the row that makes them equal)}``.
FAMILIES: dict[str, tuple[str, str]] = {
    "v_invest_p": ("v_invest_whole_p", "wholeInvest_p"),
    "v_divest_p": ("v_divest_whole_p", "wholeDivest_p"),
    "v_divest_built_p": ("v_divest_built_whole_p", "wholeDivest_built_p"),
    "v_extend_p": ("v_extend_whole_p", "wholeExtend_p"),
}


def _decisions(d) -> dict[str, pl.DataFrame]:
    """``{decision family: its index rows of the processes of d.process_whole_units}``, the families with rows."""
    whole = getattr(d, "process_whole_units", None)
    if not _has_rows(whole):
        return {}
    rows = {"v_invest_p": d.pd_invest_set, "v_divest_p": d.pd_divest_set,
            "v_divest_built_p": _retire_built.options(d, "p"), "v_extend_p": _extend.options(d, "p")}
    out = {name: _entity_rows(frame, "p", whole, "p") for name, frame in rows.items() if _has_rows(frame)}
    return {name: frame for name, frame in out.items() if frame.height > 0}


def deciding(d) -> set[str]:
    """The processes whose capacity the solve of *d* decides in whole units, or would without ``relax_whole_units``."""
    return {str(p) for frame in _decisions(d).values() for p in frame.get_column("p").cast(pl.Utf8).to_list()}


def _check_lines_built_in_part(d) -> None:
    """A new AC line of which an earlier solve without whole units built a part stays as it was built: a whole unit beside the part would be more than the one unit that it can have
    (``line_in_service_max``).  Note W-0420 names such lines, and a minimum of their own above the part is an error, for the solve would only be infeasible."""
    new, count = getattr(d, "p_new_line_one_unit", None), getattr(d, "p_process_existing_count", None)
    if new is None or count is None:
        return
    in_part = (keys_utf8(new.frame.select("p", "d"), ["p", "d"]).join(keys_utf8(count.frame, ["p", "d"]).select("p", "d", units="value"), on=["p", "d"])
               .join(keys_utf8(d.p_unitsize.frame, ["p"]).select("p", size="value"), on="p").with_columns(mw=pl.col("units") * pl.col("size"))
               .filter((pl.col("mw") >= NO_CAPACITY) & (pl.col("units") < 1.0 - IN_PART)).sort("p", "d"))
    if in_part.height == 0:
        return
    minima = [("cumulative_min_capacity", d.ed_cumulative_min_capacity, d.ed_invest_cumulative, pl.col("mw") + IN_PART * pl.col("size"))]
    if not _has_rows(d.edd_invest_commission):         # else the minimum counts what earlier solves decided
        minima.append(("invest_min_period", d.ed_invest_min_period, d.ed_invest_period_set.join(
            d.pd_invest_set.select(pl.col("p").cast(d.ed_invest_period_set.schema["e"], strict=False).alias("e"), "d"), on=["e", "d"], how="semi")
            if _has_rows(d.ed_invest_period_set) and _has_rows(d.pd_invest_set) else None, pl.lit(0.0)))
    errors = [f"connection '{p}' has {name} {least:g} MW in period {period}, but an earlier solve without whole units built {mw:g} MW of it, a part of its one unit of {size:g} MW"
              for name, values, rows, most in minima
              for p, period, least, mw, size in in_part.join(positive_values(values, rows), on=["p", "d"]).filter(pl.col("least") > most).select("p", "d", "least", "mw", "size").iter_rows()]
    if errors:
        raise FlexToolConfigError("Capacity in whole units:\n  " + "\n  ".join(errors) + "\nA new AC line (modelled with the DC power flow) that is built in part stays as it was built in a "
                                  "solve with whole units.  Leave out whole units in this solve too (reduce_network_detail_method), keep them in the earlier one, or lower the minimum.")
    first = in_part.unique("p", keep="first", maintain_order=True)
    run_warnings.note("W-0420", first["p"].to_list(), per_run=True,
                      details={p: f"{mw:g} MW in {period}, one unit is {size:g} MW" for p, period, mw, size in first.select("p", "d", "mw", "size").iter_rows()})


def add_constraints(b: "_Build") -> None:
    """The integer columns and wholeInvest_p, wholeDivest_p, wholeDivest_built_p, wholeExtend_p."""
    if b.d.relax_whole_units:
        return
    _check_lines_built_in_part(b.d)
    for family, rows in _decisions(b.d).items():
        decision = getattr(b, family, None)
        if decision is None:
            continue
        integer_family, name = FAMILIES[family]

        # ─── VAR. ─── v_{invest,divest,divest_built,extend}_whole_p ─────────
        # ─────────────────────────────────────────────────────────────────────
        # v_invest_whole_p[p,d] ∈ {0, 1, 2, …}          ∀ (p,d) ∈ pd_invest_set, p ∈ process_whole_units
        # v_divest_whole_p[p,d] ∈ {0, 1, 2, …}          ∀ (p,d) ∈ pd_divest_set, p ∈ process_whole_units
        # v_divest_built_whole_p[p,c,d] ∈ {0, 1, 2, …}  ∀ (p,c,d) ∈ cd_divest_built, p ∈ process_whole_units
        # v_extend_whole_p[p,c,d] ∈ {0, 1, 2, …}        ∀ (p,c,d) ∈ cd_extend, p ∈ process_whole_units
        # The units built, retired and extended by each decision.  No bound: the limits of the decision hold.
        # None of them exists in a solve that leaves out whole units (d.relax_whole_units).
        # ─── EQ. ─── wholeInvest_p / wholeDivest_p / wholeDivest_built_p / wholeExtend_p ─
        # ─────────────────────────────────────────────────────────────────────
        # v_invest_p[p,d] = v_invest_whole_p[p,d]                     over the index of v_invest_whole_p
        # v_divest_p[p,d] = v_divest_whole_p[p,d]                     over the index of v_divest_whole_p
        # v_divest_built_p[p,c,d] = v_divest_built_whole_p[p,c,d]     over the index of v_divest_built_whole_p
        # v_extend_p[p,c,d] = v_extend_whole_p[p,c,d]                 over the index of v_extend_whole_p
        # Every capacity decision of a process with capacity_integrality_method integer is a whole number of units.
        whole = b.m.add_var(integer_family, decision.dims, rows.select(*decision.dims), lower=0.0, integer=True)
        b.m.add_cstr(
            name,
            over      = rows.select(*decision.dims),
            sense     = "==",
            lhs_terms = {"decision": decision, "whole": -whole},
            rhs_terms = {},
        )


__all__ = ["FAMILIES", "add_constraints", "deciding"]
