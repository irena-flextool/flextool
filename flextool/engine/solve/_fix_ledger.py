"""The fixes of a market design (``specs/market_simulation/design.md`` §4, ``m1c/spec.md``).

A planning stage of a market design fixes decisions for the later stages: after each of its rolls solves, the units
online and the flows of the entities its ``fixes`` select are written to the run's realized timeline
(``solve._realized_timeline``, *Fixes*: the fix ledger) over the roll's delivery window (``StageRoll.delivery_start``
.. ``delivery_end``, on the design's clock, ``_market_clock.DesignClock``); every later roll of any stage reads the
fixes that cover its steps and holds them as equalities (``p_fix_online`` → ``online_fix_eq_*``, ``p_fix_flow`` →
``flow_fix_eq``).  Fixes outlive the rolls of faster stages; the physical carriers still come from the realization.

The store keeps the fixes on the cells of the design solve's steps, in physical units (units online; MW).  A stage
step covers the cells inside it (stages may have their own ``new_stepduration``):

* **writing** gives each cell of the delivery window the value of the step it lies in (a power or a count holds over
  its step); a later write of the same key and cell replaces the earlier one;
* **reading** fixes a step only when every cell inside it holds a fix, to the duration-weighted mean
  ``Σ value · Δ_cell / Δ_step`` (the energy of a flow, the unit-hours of the units online).

``native_run_model`` expires and reads them at the start of a roll (``put_market_fixes``); the cascade closes the roll
(:func:`close_market_roll`): the lowered and released fixes, the market report, the planning roll's write.

Decision types: ``online`` (``[process, …]``: the processes of the group with units online in the planning roll),
``flow`` (``[process, source, sink, …]``: the arcs into a node of the group's units and connections — a unit's outputs,
every arc of a connection — or, for a unit with no output, its arcs from a node; the signed flow of a 2-way 1-variable
arc) and ``reserve`` (``[process, reserve, upDown, node, …]``: the reserve awards ``v_reserve`` of the group's units and
connections, MW; ``p_fix_reserve`` → ``reserve_fix_eq``, ``model._reserve_market``).  A group selects through
``group__unit`` and ``group__connection`` (``input/group__process``).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._market_config import ALL, market_design, market_stage
from flextool.engine.preprocess import _provider_keys as K
from flextool.engine.preprocess.flex_data._fix_caps import fixed_arcs
from flextool.engine.solve._realized_timeline import FIXES

if TYPE_CHECKING:
    from flextool.engine.solve._realized_timeline import Cell

ONLINE, FLOW, RESERVE = "online", "flow", "reserve"
#: The entity key of each decision type (the store's :data:`~flextool.engine.solve._realized_timeline.FIXES`).
KEYS: dict[str, tuple[str, ...]] = FIXES
#: The provider key each decision type reaches a roll through.
PROVIDER_KEYS: dict[str, str] = {ONLINE: K.SOLVE_DATA_MARKET_FIX_ONLINE, FLOW: K.SOLVE_DATA_MARKET_FIX_FLOW,
                                 RESERVE: K.SOLVE_DATA_MARKET_FIX_RESERVE}


def _schema(kind: str) -> dict:
    return {**dict.fromkeys(KEYS[kind], pl.Utf8), "period": pl.Utf8, "step": pl.Utf8, "value": pl.Float64}


def empty_fixes(kind: str) -> pl.DataFrame:
    """The frame of no fixes of decision type *kind* (``[keys…, period, step, value]``)."""
    return pl.DataFrame(schema=_schema(kind))


def _utf8(frame: pl.DataFrame, cols: tuple[str, ...]) -> pl.DataFrame:
    return frame.with_columns(pl.col(c).cast(pl.Utf8) for c in cols)


def _members(group_process: "pl.DataFrame | None", group: str) -> "list[str] | None":
    """The units and connections of *group* in *group_process* (``input/group__process``: ``group__unit`` ∪
    ``group__connection``; ``group__node`` and ``group__storage`` select nothing, also where a node has the name of a
    process), ``None`` for ``all``."""
    if group == ALL:
        return None
    if group_process is None or group_process.height == 0:
        return []
    frame = group_process.select(pl.all().cast(pl.Utf8))
    return frame.filter(pl.col(frame.columns[0]) == group)[frame.columns[1]].to_list()


def stage_schedule(sol, flex_data, fixes: dict[str, str],
                   group_process: "pl.DataFrame | None") -> dict[str, pl.DataFrame]:
    """``{decision type: frame}`` of a solved planning roll's decisions that its *fixes* (decision type → group or
    ``all``; members from *group_process*, ``input/group__process``) select, on every step of the roll: ``online`` ``[process, period, step, value]`` (units online, rounded
    as the realization pins are: ``snap_carried_online``) and ``flow`` ``[process, source, sink, period, step,
    value]`` (MW: ``(v_flow − v_flow_back) · unitsize``) and ``reserve`` ``[process, reserve, upDown, node, period,
    step, value]`` (MW: ``v_reserve · unitsize``).  A decision type it does not fix is absent."""
    from flextool.engine.output._coarse_flows import var_is_integer, var_values
    from flextool.engine.preprocess.flex_data._handoff_inputs import snap_carried_online

    out: dict[str, pl.DataFrame] = {}
    if ONLINE in fixes:
        members = _members(group_process, fixes[ONLINE])
        parts = []
        for name in ("v_online_linear", "v_online_integer"):
            values = var_values(sol, flex_data, name)
            if values is None or values.height == 0:
                continue
            values = _utf8(snap_carried_online(values, var_is_integer(sol, name), 0.0), ("p", "d", "t"))
            if members is not None:
                values = values.filter(pl.col("p").is_in(members))
            parts.append(values.select(pl.col("p").alias("process"), pl.col("d").alias("period"),
                                       pl.col("t").alias("step"), pl.col("value").cast(pl.Float64)))
        out[ONLINE] = pl.concat(parts) if parts else empty_fixes(ONLINE)
    if FLOW in fixes:
        out[FLOW] = _flow_schedule(sol, flex_data, _members(group_process, fixes[FLOW]), var_values)
    if RESERVE in fixes:
        out[RESERVE] = _reserve_schedule(sol, flex_data, _members(group_process, fixes[RESERVE]), var_values)
    return out


def _reserve_schedule(sol, flex_data, members: "list[str] | None", var_values) -> pl.DataFrame:
    awards = var_values(sol, flex_data, "v_reserve")
    if awards is None or awards.height == 0:
        return empty_fixes(RESERVE)
    awards = _utf8(awards, ("p", "r", "ud", "n", "d", "t"))
    if members is not None:
        awards = awards.filter(pl.col("p").is_in(members))
    unitsize = _utf8(flex_data.p_unitsize.frame.select("p", pl.col("value").alias("__us")), ("p",))
    return (awards.join(unitsize, on="p", how="left")
            .select(pl.col("p").alias("process"), pl.col("r").alias("reserve"), pl.col("ud").alias("upDown"),
                    pl.col("n").alias("node"), pl.col("d").alias("period"), pl.col("t").alias("step"),
                    (pl.col("value").cast(pl.Float64) * pl.col("__us").fill_null(1.0)).alias("value")))


def _flow_schedule(sol, flex_data, members: "list[str] | None", var_values) -> pl.DataFrame:
    arc_cols = ("p", "source", "sink")
    flows = var_values(sol, flex_data, "v_flow")
    pss = getattr(flex_data, "process_source_sink", None)
    if flows is None or flows.height == 0 or pss is None or pss.height == 0:
        return empty_fixes(FLOW)
    arcs = fixed_arcs(pss)
    if members is not None:
        arcs = arcs.filter(pl.col("p").is_in(members))
    keys = (*arc_cols, "d", "t")
    net = _utf8(flows, keys).join(arcs, on=list(arc_cols), how="semi")
    back = var_values(sol, flex_data, "v_flow_back")
    if back is not None and back.height > 0:
        net = (net.join(_utf8(back, keys).select(*keys, pl.col("value").alias("__back")), on=list(keys), how="left")
               .with_columns(pl.col("value") - pl.col("__back").fill_null(0.0)))
    unitsize = _utf8(flex_data.p_unitsize.frame.select("p", pl.col("value").alias("__us")), ("p",))
    return (net.join(unitsize, on="p", how="left")
            .select(pl.col("p").alias("process"), "source", "sink", pl.col("d").alias("period"),
                    pl.col("t").alias("step"),
                    (pl.col("value").cast(pl.Float64) * pl.col("__us").fill_null(1.0)).alias("value")))


def report_fix_slack(sol, flex_data, roll: str, stage: str) -> None:
    """Note W-0700 (``run_log`` details) for each fixed flow of the solved market roll *roll* of the stage *stage*
    that its last-resort slack broke (``vq_flow_fix`` above its noise floor): the fix, what the roll held and the
    node whose penalty priced the difference; note W-0701 for each reserve award its slack broke
    (``vq_reserve_fix``).  A broken fix is not written back to the ledger (the next roll judges it again)."""
    from flextool import run_warnings
    from flextool.engine.output._coarse_flows import var_values
    from flextool.engine.output._solution_noise import family_threshold

    _report_reserve_slack(sol, flex_data, roll, stage)
    values = var_values(sol, flex_data, "vq_flow_fix")
    fix = getattr(flex_data, "p_fix_flow", None)
    if values is None or values.height == 0 or fix is None:
        return
    keys = ("p", "source", "sink", "d", "t")
    unitsize = _utf8(flex_data.p_unitsize.frame.select("p", pl.col("value").cast(pl.Float64).alias("__us")), ("p",))
    used = (_utf8(values.select(*keys, pl.col("value").cast(pl.Float64)), keys)
            .join(unitsize, on="p", how="left")
            .with_columns((pl.col("value") * pl.col("__us").fill_null(1.0)).alias("__mw"),
                          (family_threshold(sol, "vq_flow_fix") * pl.col("__us").fill_null(1.0)).alias("__floor"))
            .filter(pl.col("__mw") > pl.max_horizontal(pl.col("__floor"), pl.lit(1e-6)))
            .join(_utf8(fix.frame.select(*keys, pl.col("value").cast(pl.Float64).alias("__fix")), keys), on=list(keys),
                  how="inner")
            .sort(list(keys)))
    if used.height == 0:
        return
    lines: dict[str, list[str]] = {}
    for row in used.iter_rows(named=True):
        fixed, mw = row["__fix"], row["__mw"]
        node = row["source"] if row["sink"] == row["p"] or fixed < 0.0 else row["sink"]
        held = fixed - mw if fixed > 0.0 else fixed + mw
        lines.setdefault(row["p"], []).append(
            f"{roll}: step ({row['d']}, {row['t']}) {row['p']} ({row['source']} -> {row['sink']}): fixed {fixed:.6g} "
            f"MW, held {held:.6g} MW ({mw:.6g} MW at the penalty of {node})")
    run_warnings.note("W-0700", sorted(lines), solve=stage, run_log=True,
                      details={p: "\n".join(text) for p, text in lines.items()})


def _report_reserve_slack(sol, flex_data, roll: str, stage: str) -> None:
    """Note W-0701 (``run_log`` details) for each reserve award of the roll that ``vq_reserve_fix`` broke."""
    from flextool import run_warnings
    from flextool.engine.output._coarse_flows import var_values
    from flextool.engine.output._solution_noise import family_threshold

    values = var_values(sol, flex_data, "vq_reserve_fix")
    fix = getattr(flex_data, "p_fix_reserve", None)
    if values is None or values.height == 0 or fix is None:
        return
    keys = ("p", "r", "ud", "n", "d", "t")
    unitsize = _utf8(flex_data.p_unitsize.frame.select("p", pl.col("value").cast(pl.Float64).alias("__us")), ("p",))
    used = (_utf8(values.select(*keys, pl.col("value").cast(pl.Float64)), keys)
            .join(unitsize, on="p", how="left")
            .with_columns((pl.col("value") * pl.col("__us").fill_null(1.0)).alias("__mw"),
                          (family_threshold(sol, "vq_reserve_fix") * pl.col("__us").fill_null(1.0)).alias("__floor"))
            .filter(pl.col("__mw") > pl.max_horizontal(pl.col("__floor"), pl.lit(1e-6)))
            .join(_utf8(fix.frame.select(*keys, pl.col("value").cast(pl.Float64).alias("__fix")), keys),
                  on=list(keys), how="inner")
            .sort(list(keys)))
    if used.height == 0:
        return
    lines: dict[str, list[str]] = {}
    for row in used.iter_rows(named=True):
        lines.setdefault(row["p"], []).append(
            f"{roll}: step ({row['d']}, {row['t']}) {row['p']} {row['r']} {row['ud']} at {row['n']}: fixed "
            f"{row['__fix']:.6g} MW, held {row['__fix'] - row['__mw']:.6g} MW ({row['__mw']:.6g} MW at the reserve "
            "penalty)")
    run_warnings.note("W-0701", sorted(lines), solve=stage, run_log=True,
                      details={p: "\n".join(text) for p, text in lines.items()})


def forecast_labels(placed: "dict[tuple[str, str], Cell]") -> dict[str, str]:
    """``{forecast period: the period of its fan}`` of a roll's steps placed on the clock
    (``RealizedTimeline.place_steps``): the periods placed on another base period (empty for a deterministic roll)."""
    return {period: cell.base for (period, _step), cell in placed.items() if cell.base != period}


def reference_schedule(schedule: "dict[str, pl.DataFrame]", placed: "dict[tuple[str, str], Cell]",
                       held: "dict[str, pl.DataFrame] | None" = None) -> "dict[str, pl.DataFrame]":
    """The part of the *schedule* (:func:`stage_schedule`) of a planning roll (its steps *placed*) that it fixes: a
    fan's values are those of its reference forecast (the first forecast period in sorted order, as
    ``model._non_anticipativity.reference_forecasts``), which the store places on the fan's period.  Over the delivery
    window the forecasts hold the same values (the stage's tie covers it, ``m4/spec.md``), except where the roll held
    a fix of an earlier roll (*held*, ``RealizedTimeline.fixes_read``): there each forecast may have lowered its own
    copy, so those cells are left out and the earlier fix stays."""
    labels = forecast_labels(placed)
    if not labels:
        return schedule
    reference: dict[str, str] = {}
    for period in sorted({p for p, _s in placed}):
        if period in labels:
            reference.setdefault(labels[period], period)
    keep = [p for p in {p for p, _s in placed} if p not in labels] + list(reference.values())
    out: dict[str, pl.DataFrame] = {}
    for kind, frame in schedule.items():
        frame = frame.filter(pl.col("period").cast(pl.Utf8).is_in(keep))
        before = (held or {}).get(kind)
        if before is not None and before.height > 0:
            cols = [*KEYS[kind], "period", "step"]
            frame = _utf8(frame, tuple(cols)).join(_utf8(before.select(cols), tuple(cols)), on=cols, how="anti")
        out[kind] = frame
    return out


def close_market_roll(state, sol, flex_data, stage: str, *, scale_the_objective: "float | None") -> None:
    """After the current roll of a market stage (``state.current_market_roll``, of the stage solve *stage*) solved:
    the fixes it lowered to its data stay lowered and those it released for the rest of their window go
    (``state.current_fix_lowered``, ``flex_data._fix_caps``; not a forecast's own); the market report takes its
    schedule, prices and imbalance (``engine.output._market_report``); a planning roll writes what its ``fixes``
    select (:func:`stage_schedule`, :func:`reference_schedule`) to the realized timeline over its delivery window."""
    from flextool.engine.output._market_report import prices_on_timeline, stage_prices

    roll = state.current_market_roll
    timeline = state.realized_timeline
    timeline.lower(roll.design, (state.current_fix_lowered or {}).get("lowered"))
    timeline.release(roll.design, (state.current_fix_lowered or {}).get("released"))
    state.current_fix_lowered = None
    provider = getattr(state, "current_provider", None)
    group_process = provider.get("input/group__process") if provider is not None else None
    if roll.realization:
        # Its decisions of every decision type the earlier stages fix (all entities), for the imbalance.
        types = {kind for s in market_design(state.solve, roll.design).stages[:-1] for kind in s.fixes}
        schedule = stage_schedule(sol, flex_data, dict.fromkeys(types, ALL), group_process) if types else None
    else:
        schedule = stage_schedule(sol, flex_data, market_stage(state.solve, stage).fixes, group_process)
    placed = timeline.place_steps(timeline.fix_steps())
    clock = state.market_clocks[roll.design]
    written = None
    if not roll.realization:
        slots = clock.window(roll.delivery_start, roll.delivery_end)
        written = timeline.write_fixes(roll.design, reference_schedule(schedule, placed, timeline.fixes_read()),
                                       [clock.cells[i] for i in slots], clock.point(roll.delivery_end))
    prices = stage_prices(sol, flex_data, scale_the_objective=scale_the_objective)
    realized = None
    if roll.realization and provider is not None and provider.has(K.SOLVE_DATA_MARKET_RESERVE_RELEASE):
        # The realized steps of the roll (put_market_fixes), with their entries from the roll's steps.
        cells = set(provider.get(K.SOLVE_DATA_MARKET_RESERVE_RELEASE).select(
            pl.col("period").cast(pl.Utf8), pl.col("step").cast(pl.Utf8)).iter_rows())
        realized = {p: kept for p, entries in timeline.fix_steps().items()
                    if (kept := [e for e in entries if (str(p), str(e.timestep)) in cells])}
    state.market_report.after_roll(
        timeline.current, roll, written=written,
        prices=prices_on_timeline(prices, forecast_labels(placed)) if prices is not None else None,
        decisions=schedule if roll.realization else None, realized=realized)


def put_market_fixes(provider, fixes: "dict[str, pl.DataFrame] | None",
                     released_steps: "pl.DataFrame | None" = None) -> None:
    """Put the fixes of a sub-solve (``RealizedTimeline.fixes``; ``None``: none) under the market provider keys, and
    the steps where a reserve with ``realization_release_method`` ``release`` is released (*released_steps*
    ``[period, step]``: the realized steps of a roll of a design's realization, which the market report's imbalance
    reads too, :func:`close_market_roll`; ``None``: none).  Every sub-solve of a run with a market design gets them,
    so a level provider reused by the next sub-solve holds no stale fixes."""
    for kind, key in PROVIDER_KEYS.items():
        frame = (fixes or {}).get(kind)
        provider.put(key, frame if frame is not None else empty_fixes(kind))
    provider.put(K.SOLVE_DATA_MARKET_RESERVE_RELEASE, released_steps if released_steps is not None
                 else pl.DataFrame(schema={"period": pl.Utf8, "step": pl.Utf8}))


def realized_steps(time_list: dict) -> pl.DataFrame:
    """``[period, step]`` of an active time list ``{period: [entry, ...]}`` (the realized steps of a roll)."""
    rows = [(str(period), str(entry.timestep)) for period, entries in time_list.items() for entry in entries]
    return pl.DataFrame(rows, schema={"period": pl.Utf8, "step": pl.Utf8}, orient="row")


__all__ = ["FLOW", "KEYS", "ONLINE", "RESERVE", "close_market_roll", "empty_fixes", "fixed_arcs", "forecast_labels",
           "put_market_fixes", "realized_steps", "reference_schedule", "report_fix_slack", "stage_schedule"]
