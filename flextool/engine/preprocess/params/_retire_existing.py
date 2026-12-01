"""Retirement of pre-existing capacity: the minimum retirements no existing capacity can meet.

Only capacity that existed before the run can be retired (``ed_divest_set`` keeps the periods with pre-existing
capacity, :func:`._derived.retirable_existing_pairs`), and a retirement counts in the periods of its window
``retired`` = {(e, d′, d) : yr[d′] ≤ yr[d] < EOL[e]} (``_cohorts.retire_active``; ``maxRetired_existing_{p,n}``
caps the retired capacity of each such period at the pre-existing capacity).  A minimum retirement the existing
capacity cannot supply would otherwise reach the solver as an infeasible LP; :func:`check_retirement_minimums` names
it instead:

* ``retire_min_period[e, d] > 0`` on a retirement option without pre-existing capacity (none given, or past its
  end of life);
* Σ_{d′ : (e, d′, d) ∈ retired} retire_min_period[e, d′] + carried[e, d] > pre_existing[e, d] for a
  period d (the required retirements still counting in d exceed what exists there);
* retire_min_total[e] − prior[e] > :func:`max_retirable` (e), the largest total the existing capacity allows.

``carried[e, d]`` is the capacity earlier solves of a chain retired that still counts in d, ``prior[e]`` all of
it (``p_entity_divested``).

Model-built capacity of a ``reinvest_choice`` / ``no_reinvestment`` entity can be retired too (``_retire_built``):
its options count as retirement options and the most its cohorts can supply adds to what the existing capacity
allows: over the solve ``built_total[e]`` (the sum of their bounds; +inf with an unknown bound, then there is no
total check), in a period ``built_alive[e, d]`` (the bounds of the cohorts that can retire in d).  For an entity
with such options the per-period check is ``retire_min_period[e, d] ≤ pre_existing[e, d] − carried[e, d] +
built_alive[e, d]`` (a built cohort's retirements stop counting at its end of life, so the cumulative window of the
existing capacity does not bound them).  ``reinvest_automatic`` capacity is renewed and has no retirement of its
own.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from flextool.engine.preprocess.params._cohorts import ExistingEnd

#: Capacities (MW, MWh) closer than this are equal.
_TOL = 1e-6


def _pairs(frame: "pl.DataFrame | None", cols: tuple[str, str] = ("e", "d")) -> list[tuple[str, str]]:
    if frame is None or frame.height == 0:
        return []
    return [(str(a), str(b)) for a, b in frame.select(pl.col(cols[0]).cast(pl.Utf8),
                                                      pl.col(cols[1]).cast(pl.Utf8)).iter_rows()]


def _ed_values(param) -> dict[tuple[str, str], float]:
    if param is None:
        return {}
    frame = param.frame if hasattr(param, "frame") else param
    if frame.height == 0:
        return {}
    return {(str(e), str(d)): float(v) for e, d, v in frame.select(
        pl.col("e").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("value").cast(pl.Float64)).iter_rows()
        if v is not None}


def _e_values(param) -> dict[str, float]:
    if param is None:
        return {}
    frame = param.frame if hasattr(param, "frame") else param
    if frame.height == 0:
        return {}
    return {str(e): float(v) for e, v in frame.select(pl.col("e").cast(pl.Utf8),
                                                      pl.col("value").cast(pl.Float64)).iter_rows()
            if v is not None}


def active_windows(frames: Iterable["pl.DataFrame | None"]) -> dict[tuple[str, str], list[str]]:
    """``{(e, d′): [d, …]}`` of retirement-period frames (:func:`._cohorts.retire_active`; entity column ``p`` /
    ``n``, then ``d_divest``, ``d``): the periods a retirement decided in d′ counts in."""
    parts = [frame.select(pl.col(frame.columns[0]).cast(pl.Utf8).alias("e"), pl.col("d_divest").cast(pl.Utf8),
                          pl.col("d").cast(pl.Utf8))
             for frame in frames if frame is not None and frame.height > 0]
    if not parts:
        return {}
    grouped = pl.concat(parts).group_by("e", "d_divest", maintain_order=True).agg("d")
    return {(e, d_r): list(ds) for e, d_r, ds in grouped.iter_rows()}


def max_retirable(entity: str,
                  windows: Mapping[tuple[str, str], list[str]],
                  pre: Mapping[tuple[str, str], float],
                  carried: Mapping[tuple[str, str], float] | None = None,
                  ) -> tuple[float, str | None]:
    """``(capacity, d′)``: the largest total ``entity`` can retire in the solve, max over its decision periods d′ of
    min over the window of d′ of (pre_existing[e, d] − carried[e, d]) — a retirement counts in every period of its
    window, so the total retired by the last decision is capped by the smallest capacity left over the rest of the
    window.  ``(0.0, None)`` without decision periods."""
    carried = carried or {}
    best, best_d = 0.0, None
    for (e, d_r), window in windows.items():
        if e != entity or not window:
            continue
        cap = max(min(pre.get((e, d), 0.0) - carried.get((e, d), 0.0) for d in window), 0.0)
        if best_d is None or cap > best:
            best, best_d = cap, d_r
    return best, best_d


def _eol_phrase(entity: str, eol: Mapping[str, "ExistingEnd"]) -> str:
    end = eol.get(entity)
    if end is None:
        return ""
    gone = (f"gone from period {end.d_eol}" if end.d_eol is not None
            else "it operates to the end of the horizon")
    life = f"lifetime_technical minus age {end.age:g}" if end.age else "lifetime_technical"
    return f"; its existing capacity ends at year {end.y_end:g} of the run ({life}); {gone}"


def check_retirement_minimums(*,
                              offered: "pl.DataFrame | None",
                              kept: "pl.DataFrame | None",
                              period_method_pairs: "pl.DataFrame | None",
                              total_method_entities: Iterable[str],
                              windows: Mapping[tuple[str, str], list[str]],
                              pre: Mapping[tuple[str, str], float],
                              min_period,
                              min_total,
                              prior,
                              carried: Mapping[tuple[str, str], float] | None,
                              eol: Mapping[str, "ExistingEnd"],
                              built_options: "set[tuple[str, str]] | None" = None,
                              built_total: Mapping[str, float] | None = None,
                              built_alive: Mapping[tuple[str, str], float] | None = None,
                              ) -> None:
    """Raise :class:`FlexToolConfigError` for a minimum retirement the pre-existing capacity cannot supply (the
    three conditions of the module docstring), naming the entity, the period and the existing capacity.

    ``offered`` / ``kept`` are the retirement options ``[e, d]`` before and after keeping only those with
    pre-existing capacity; ``period_method_pairs`` the offered pairs of entities with a per-period retirement
    limit (``retire_min_period`` applies); ``total_method_entities`` those with a total limit; ``windows`` is
    :func:`active_windows`; ``pre`` the pre-existing capacity ``{(e, d): MW}``; ``min_period`` /
    ``min_total`` / ``prior`` the Params ``ed_divest_min_period`` / ``e_divest_min_total`` /
    ``p_entity_divested``; ``eol`` the end of life of the bounded-lifetime entities (:func:`._cohorts.existing_ends`);
    ``built_options`` / ``built_total`` / ``built_alive`` the retirement options ``(e, d)`` of model-built capacity
    and the most it can supply per entity and per period (module docstring)."""
    from flextool.engine.input._solve_state import FlexToolConfigError
    carried = carried or {}
    built_options = built_options or set()
    built_total = built_total or {}
    built_alive = built_alive or {}
    with_built = {e for e, _ in built_options}
    mins = {k: v for k, v in _ed_values(min_period).items() if v > _TOL}
    kept_set = set(_pairs(kept))
    errors: list[str] = []
    for e, d in sorted(set(_pairs(period_method_pairs)) - kept_set - built_options):
        if (e, d) in mins:
            errors.append(f"{e} must retire at least {mins[(e, d)]:g} (retire_min_period) in {d}, but it has no "
                          f"capacity there that can be retired (existing capacity, or capacity the model builds "
                          f"with lifetime_method reinvest_choice or no_reinvestment)" + _eol_phrase(e, eol))
    period_method = set(_pairs(period_method_pairs))
    for (e, d), m in sorted(mins.items()):
        if e not in with_built or (e, d) not in period_method:
            continue
        have = pre.get((e, d), 0.0) - carried.get((e, d), 0.0) + built_alive.get((e, d), 0.0)
        if m > have + _TOL:
            errors.append(f"{e} must retire at least {m:g} (retire_min_period) in {d}, more than its existing "
                          f"capacity and the capacity the model can build and retire there allow ({have:g})"
                          + _eol_phrase(e, eol))
    needed: dict[tuple[str, str], float] = {}
    for (e, d_r), window in windows.items():
        m = mins.get((e, d_r), 0.0)
        if m <= _TOL or (e, d_r) not in period_method or e in with_built:
            continue
        for d in window:
            needed[(e, d)] = needed.get((e, d), 0.0) + m
    for (e, d), need in sorted(needed.items()):
        have = pre.get((e, d), 0.0) - carried.get((e, d), 0.0)
        if need > have + _TOL:
            errors.append(f"{e} must have retired at least {need:g} (retire_min_period of this and earlier periods) "
                          f"by {d}, more than its existing capacity there ({have:g})" + _eol_phrase(e, eol))
    totals = _e_values(min_total)
    prior_e = _e_values(prior)
    offered_e = {e for e, _ in _pairs(offered)}
    for e in sorted(set(total_method_entities) & offered_e):
        required = totals.get(e, 0.0) - prior_e.get(e, 0.0)
        if required <= _TOL:
            continue
        cap, at = max_retirable(e, windows, pre, carried)
        if e in with_built:
            built = built_total.get(e, 0.0)
            if required > cap + built + _TOL:
                errors.append(f"{e} must retire at least {required:g} (retire_min_total) in this solve, more than its "
                              f"existing capacity ({cap:g}) and the capacity the model can build and retire "
                              f"({built:g}) allow" + _eol_phrase(e, eol))
            continue
        if required > cap + _TOL:
            where = f" (at most {cap:g}, retiring in {at})" if at is not None else " (it has no existing capacity "\
                "in the retirement periods)"
            errors.append(f"{e} must retire at least {required:g} (retire_min_total) in this solve, more than its "
                          f"existing capacity allows{where}" + _eol_phrase(e, eol))
    if errors:
        raise FlexToolConfigError("Minimum retirement cannot be met: " + "; ".join(errors) + ".")


def check_group_retirement_minimums(*,
                                    group_entity: "pl.DataFrame | None",
                                    min_total,
                                    min_period,
                                    windows: Mapping[tuple[str, str], list[str]],
                                    pre: Mapping[tuple[str, str], float],
                                    prior,
                                    carried: Mapping[tuple[str, str], float] | None,
                                    built_total: Mapping[str, float] | None = None,
                                    built_alive: Mapping[tuple[str, str], float] | None = None,
                                    scale: Mapping[str, float] | None = None,
                                    ) -> None:
    """Raise :class:`FlexToolConfigError` when a group's minimum retirement exceeds what its members' pre-existing
    capacity allows: ``retire_min_total[g] − Σ_{e ∈ g} prior[e] > Σ_{e ∈ g} max_retirable(e)``, or
    ``retire_min_period[g, d] > Σ_{e ∈ g} (pre_existing[e, d] − carried[e, d])``.  ``group_entity`` is ``[g, e]``,
    ``min_total`` / ``min_period`` the group Params ``[g, value]`` / ``[g, d, value]``.  Model-built capacity that
    can be retired adds ``built_total[e]`` to the total and ``built_alive[(e, d)]`` (the bounds of its cohorts with
    a retirement option in d) to the period capacity (module docstring).  ``scale[e]`` counts a member in the
    group's unit (a ``round_trip`` storage's state node in its storage's unit; 1 for every other member)."""
    from flextool.engine.input._solve_state import FlexToolConfigError
    if group_entity is None or group_entity.height == 0:
        return
    members: dict[str, list[str]] = {}
    for g, e in group_entity.select(pl.col("g").cast(pl.Utf8), pl.col("e").cast(pl.Utf8)).iter_rows():
        members.setdefault(g, []).append(e)
    carried = carried or {}
    built_total = built_total or {}
    built_alive = built_alive or {}
    scale = scale or {}
    prior_e = _e_values(prior)
    errors: list[str] = []
    totals = {} if min_total is None else {str(g): float(v) for g, v in min_total.frame.select(
        pl.col("g").cast(pl.Utf8), pl.col("value").cast(pl.Float64)).iter_rows() if v is not None}
    for g, need in sorted(totals.items()):
        required = need - sum(prior_e.get(e, 0.0) * scale.get(e, 1.0) for e in members.get(g, []))
        cap = sum((max_retirable(e, windows, pre, carried)[0] + built_total.get(e, 0.0)) * scale.get(e, 1.0)
                  for e in members.get(g, []))
        if required > cap + _TOL:
            errors.append(f"group {g} must retire at least {required:g} (retire_min_total) in this solve, more than "
                          f"the existing capacity of its members allows ({cap:g})")
    if min_period is not None:
        for g, d, need in min_period.frame.select(pl.col("g").cast(pl.Utf8), pl.col("d").cast(pl.Utf8),
                                                  pl.col("value").cast(pl.Float64)).iter_rows():
            if need is None or need <= _TOL or g not in members:
                continue
            have = sum((pre.get((e, d), 0.0) - carried.get((e, d), 0.0) + built_alive.get((e, d), 0.0))
                       * scale.get(e, 1.0) for e in members[g])
            if need > have + _TOL:
                errors.append(f"group {g} must retire at least {need:g} (retire_min_period) in {d}, more than the "
                              f"existing capacity of its members there ({have:g})")
    if errors:
        raise FlexToolConfigError("Minimum retirement cannot be met: " + "; ".join(errors) + ".")


def ed_values(param) -> dict[tuple[str, str], float]:
    """``{(e, d): value}`` of an ``[e, d, value]`` Param (or frame)."""
    return _ed_values(param)


def retired_carried(rows: Iterable[tuple[str, str, str, float]],
                    years: Mapping[str, float],
                    periods: Iterable[str],
                    dead: "set[tuple[str, str, str]]",
                    ) -> dict[tuple[str, str], float]:
    """``{(e, d): MW}`` of the retirements earlier solves of a chain realized (``rows``: entity, cohort, decision
    period d′, capacity; the handoff ``realized_retire``) that still count in the solve's periods:
    Σ_{c, d′ : yr[d′] ≤ yr[d], cohort c of e in service in d} retired[e, c, d′] (``dead``: the (e, c, d) where the
    cohort is not in service).  A decision period without a year in ``years`` lies before the solve (its history),
    so it counts."""
    from flextool.engine.preprocess.params._run_calendar import YEAR_TOL
    retired = (pl.DataFrame([(str(e), str(c), str(d_r), float(v or 0.0)) for e, c, d_r, v in rows],
                            schema={"e": pl.Utf8, "c": pl.Utf8, "d_r": pl.Utf8, "v": pl.Float64}, orient="row")
                 .with_row_index("_row").filter(pl.col("v") != 0.0))
    periods = [str(d) for d in periods]
    if retired.height == 0 or not periods:
        return {}
    decided = pl.DataFrame({"d_r": [str(d) for d in years], "y_r": [float(y) for y in years.values()]},
                           schema={"d_r": pl.Utf8, "y_r": pl.Float64})
    counted = pl.DataFrame({"d": periods, "y": [float(years.get(d, 0.0)) for d in periods]},
                           schema={"d": pl.Utf8, "y": pl.Float64}).with_row_index("_col")
    past = pl.DataFrame(sorted((str(e), str(c), str(d)) for e, c, d in dead),
                        schema={"e": pl.Utf8, "c": pl.Utf8, "d": pl.Utf8}, orient="row")
    out = (retired.join(decided, on="d_r", how="left")
                  .join(counted, how="cross")
                  .filter(pl.col("y_r").is_null() | (pl.col("y_r") <= pl.col("y") + YEAR_TOL))
                  .join(past, on=["e", "c", "d"], how="anti")
                  .sort("_row", "_col")  # the rows' order, then the periods' (the sums add in that order)
                  .group_by("e", "d", maintain_order=True).agg(pl.col("v").sum()))
    return {(e, d): v for e, d, v in out.iter_rows()}


__all__ = ["active_windows", "check_group_retirement_minimums", "check_retirement_minimums", "ed_values",
           "max_retirable", "retired_carried"]
