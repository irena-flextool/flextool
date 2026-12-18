"""The fix ledger of a market design (``specs/market_simulation/design.md`` §4, ``m1c/spec.md``).

A planning stage of a market design fixes decisions for the later stages: after each of its rolls solves, the units
online and the flows of the entities its ``fixes`` select are written to the ledger of the design over the roll's
delivery window (``StageRoll.delivery_start`` .. ``delivery_end``); every later roll of any stage reads the fixes that
cover its steps and holds them as equalities (``p_fix_online`` → ``online_fix_eq_*``, ``p_fix_flow`` →
``flow_fix_eq``).  Fixes outlive the rolls of faster stages; the physical carriers still come from the realization.

The ledger is kept on the clock of the design (``_market_clock.clock_steps``: the steps of the design solve's own
``period_timeset``, hours from its first step), one row per (decision type, entity key, clock step), in physical
units (units online; MW).  A stage step covers the clock steps that start inside it (stages may have their own
``new_stepduration``):

* **writing** gives each covered clock step inside the delivery window the step's value (a power or a count holds
  over its step); a later write of the same key and clock step replaces the earlier one;
* **reading** fixes a step only when every clock step it covers has a row, to the duration-weighted mean
  ``Σ value · Δ_clock / Δ_step`` (the energy of a flow, the unit-hours of the units online).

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

from flextool.engine.input._market_config import ALL
from flextool.engine.preprocess import _provider_keys as K
from flextool.engine.preprocess.flex_data._fix_caps import fixed_arcs

if TYPE_CHECKING:
    from flextool.engine.solve._run_model._market_clock import StageRoll

ONLINE, FLOW, RESERVE = "online", "flow", "reserve"
#: The entity key of each decision type the ledger holds.
KEYS: dict[str, tuple[str, ...]] = {ONLINE: ("process",), FLOW: ("process", "source", "sink"),
                                    RESERVE: ("process", "reserve", "upDown", "node")}
#: The provider key each decision type reaches a roll through.
PROVIDER_KEYS: dict[str, str] = {ONLINE: K.SOLVE_DATA_MARKET_FIX_ONLINE, FLOW: K.SOLVE_DATA_MARKET_FIX_FLOW,
                                 RESERVE: K.SOLVE_DATA_MARKET_FIX_RESERVE}
#: Tolerance of the hour comparisons (hours are sums of float step durations).
_EPS = 1e-9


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


class FixLedger:
    """The fixes of one market design on its clock (``[(period, step, start hour, duration), ...]``)."""

    def __init__(self, clock: list[tuple[str, str, float, float]]):
        self._clock = pl.DataFrame(
            {"slot": list(range(len(clock))), "start": [c[2] for c in clock], "duration": [c[3] for c in clock]},
            schema={"slot": pl.Int64, "start": pl.Float64, "duration": pl.Float64})
        self._slot_of = {(period, step): i for i, (period, step, _s, _d) in enumerate(clock)}
        #: ``[slot, period, step]`` of the clock steps.
        self.cells = pl.DataFrame({"slot": list(range(len(clock))), "period": [str(c[0]) for c in clock],
                                   "step": [str(c[1]) for c in clock]},
                                  schema={"slot": pl.Int64, "period": pl.Utf8, "step": pl.Utf8})
        #: ``{decision type: [keys…, slot, value, until]}``: ``until`` the end (hour) of the delivery window of the
        #: roll that wrote the row (:meth:`release`).
        self.rows: dict[str, pl.DataFrame] = {
            kind: pl.DataFrame(schema={**dict.fromkeys(KEYS[kind], pl.Utf8), "slot": pl.Int64, "value": pl.Float64,
                                       "until": pl.Float64})
            for kind in KEYS}

    def _cover(self, steps: dict, low: float = float("-inf"), high: float = float("inf")) -> pl.DataFrame:
        """``[period, step, slot, duration, step_duration]``: the clock steps each step of *steps* (an active time
        list ``{period: [entry, ...]}``) covers, those starting in [*low*, *high*) only."""
        rows: list[tuple[str, str, float, float]] = []
        for period, entries in steps.items():
            for entry in entries:
                slot = self._slot_of.get((str(period), str(entry.timestep)))
                if slot is None:
                    raise ValueError(f"fix ledger: step ({period}, {entry.timestep}) is not a step of the clock of "
                                     "its market design")
                start = float(self._clock["start"][slot])
                rows.append((str(period), str(entry.timestep), start, float(entry.duration)))
        if not rows:
            return pl.DataFrame(schema={"period": pl.Utf8, "step": pl.Utf8, "slot": pl.Int64,
                                        "duration": pl.Float64, "step_duration": pl.Float64})
        frame = pl.DataFrame(rows, schema={"period": pl.Utf8, "step": pl.Utf8, "__start": pl.Float64,
                                           "step_duration": pl.Float64}, orient="row")
        return (frame.join(self._clock, how="cross")
                .filter((pl.col("start") >= pl.col("__start") - _EPS)
                        & (pl.col("start") < pl.col("__start") + pl.col("step_duration") - _EPS)
                        & (pl.col("start") >= low - _EPS) & (pl.col("start") < high - _EPS))
                .select("period", "step", "slot", "duration", "step_duration"))

    def on_clock(self, roll: "StageRoll", frames: "dict[str, pl.DataFrame]", steps: dict
                 ) -> dict[str, pl.DataFrame]:
        """*frames* ``{kind: [keys…, period, step, value]}`` of the roll *roll*, whose steps are *steps*, on the clock
        steps of its delivery window: ``{kind: [keys…, slot, value]}``, each step's value on every clock step it
        covers."""
        cover = self._cover(steps, roll.delivery_start, roll.delivery_end).select("period", "step", "slot")
        out: dict[str, pl.DataFrame] = {}
        for kind, frame in frames.items():
            keys = [c for c in frame.columns if c not in ("period", "step", "value")]
            out[kind] = (frame.join(cover, on=["period", "step"], how="inner")
                         .select(*keys, "slot", pl.col("value").cast(pl.Float64)))
        return out

    def write(self, roll: "StageRoll", schedule: "dict[str, pl.DataFrame] | None", steps: dict) -> None:
        """Take the *schedule* (:func:`stage_schedule`) of the planning roll *roll*, whose steps are *steps*, over
        its delivery window; a key and clock step written before is replaced."""
        if schedule is None:
            raise ValueError(f"fix ledger: the planning roll of stage '{roll.stage}' at {roll.decision:g} h has no "
                             "schedule (its solve gave no solution to fix from)")
        for kind, new in self.on_clock(roll, schedule, steps).items():
            keys = list(KEYS[kind])
            new = new.select(*keys, "slot", "value", pl.lit(float(roll.delivery_end)).alias("until"))
            if new.height == 0:
                continue
            kept = self.rows[kind].join(new.select(*keys, "slot"), on=[*keys, "slot"], how="anti")
            self.rows[kind] = pl.concat([kept, new]).sort([*keys, "slot"])

    def read(self, steps: dict) -> dict[str, pl.DataFrame]:
        """``{decision type: [keys…, period, step, value]}``: the fixes of the steps of *steps* (an active time list)
        whose every clock step has a row, the duration-weighted mean of the rows."""
        cover = self._cover(steps)
        n_slots = cover.group_by("period", "step").agg(pl.len().alias("__n"))
        out: dict[str, pl.DataFrame] = {}
        for kind, rows in self.rows.items():
            keys = list(KEYS[kind])
            if rows.height == 0 or cover.height == 0:
                out[kind] = empty_fixes(kind)
                continue
            out[kind] = (rows.join(cover, on="slot", how="inner")
                         .group_by(*keys, "period", "step")
                         .agg((pl.col("value") * pl.col("duration")).sum().alias("__energy"),
                              pl.col("step_duration").first().alias("__dur"), pl.len().alias("__got"))
                         .join(n_slots, on=["period", "step"], how="inner")
                         .filter(pl.col("__got") == pl.col("__n"))
                         .select(*keys, "period", "step", (pl.col("__energy") / pl.col("__dur")).alias("value"))
                         .sort([*keys, "period", "step"]))
        return out

    def lower(self, lowered: "dict[str, pl.DataFrame] | None", steps: dict) -> None:
        """Keep the fixes a roll whose steps are *steps* lowered to its data (``flex_data._fix_caps``:
        ``{decision type: [keys…, period, step, before, after]}``): each clock step a lowered step covers is scaled by
        after / before, so the step's duration-weighted mean becomes the lowered value and no later roll reads the
        earlier value (a fix is lowered, never raised again; signs kept)."""
        if not lowered:
            return
        cover = self._cover(steps).select("period", "step", "slot")
        for kind, frame in lowered.items():
            if frame is None or frame.height == 0:
                continue
            keys = list(KEYS[kind])
            factor = (frame.join(cover, on=["period", "step"], how="inner")
                      .select(*keys, "slot", pl.when(pl.col("before") != 0.0)
                              .then(pl.col("after") / pl.col("before")).otherwise(0.0).alias("__k")))
            self.rows[kind] = (self.rows[kind].join(factor, on=[*keys, "slot"], how="left")
                               .select(*keys, "slot", (pl.col("value") * pl.col("__k").fill_null(1.0)).alias("value"),
                                       "until"))

    def release(self, released: "dict[str, pl.DataFrame] | None", steps: dict) -> None:
        """Drop the fixes a roll whose steps are *steps* released for the rest of their window (a storage whose level
        cannot follow its fixes, ``flex_data._fix_storage``: ``{decision type: [keys…, period, step]}``, the first
        released step of each key): per key, the rows from the clock step of that step up to the latest window end
        (``until``) of its rows there.  A later write (a later window) holds again."""
        if not released:
            return
        cover = self._cover(steps).select("period", "step", "slot")
        for kind, frame in released.items():
            if frame is None or frame.height == 0:
                continue
            keys = list(KEYS[kind])
            rows = self.rows[kind].join(self._clock.select("slot", "start"), on="slot", how="left")
            first = (frame.join(cover, on=["period", "step"], how="inner")
                     .join(self._clock.select("slot", "start"), on="slot", how="inner")
                     .group_by(keys).agg(pl.col("start").min().alias("__from"), pl.col("slot").alias("__slots")))
            ends = (first.explode("__slots").rename({"__slots": "slot"})
                    .join(rows.select(*keys, "slot", "until"), on=[*keys, "slot"], how="inner")
                    .group_by(keys).agg(pl.col("until").max().alias("__until")))
            window = first.select(*keys, "__from").join(ends, on=keys, how="inner")
            drop = (rows.join(window, on=keys, how="inner")
                    .filter((pl.col("start") >= pl.col("__from") - _EPS) & (pl.col("start") < pl.col("__until") - _EPS))
                    .select(*keys, "slot"))
            self.rows[kind] = self.rows[kind].join(drop, on=[*keys, "slot"], how="anti")

    def expire(self, hour: float) -> None:
        """Drop the rows of the clock steps that end at or before *hour* (no later roll starts before it)."""
        ended = self._clock.filter(pl.col("start") + pl.col("duration") <= hour + _EPS).select("slot")
        for kind, rows in self.rows.items():
            self.rows[kind] = rows.join(ended, on="slot", how="anti")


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


def forecast_labels(period_branch: "list[tuple[str, str]]") -> dict[str, str]:
    """``{forecast period: the period label of its fan}`` of a sub-solve's ``period__branch`` rows ``(period, branch
    period)`` (empty for a deterministic sub-solve)."""
    return {str(b): str(d) for d, b in period_branch if b != d}


def on_timeline(steps: dict, labels: dict[str, str]) -> dict:
    """The active time list *steps* ``{period: [entry, ...]}`` of a sub-solve on the realized timeline of its design:
    each forecast copy under its period label (*labels*, :func:`forecast_labels`), each step once.  The ledger keeps
    the realized timeline; a stochastic roll reads and writes it through this."""
    out: dict = {}
    for period, entries in steps.items():
        have = out.setdefault(labels.get(str(period), str(period)), [])
        seen = {e.timestep for e in have}
        have.extend(e for e in entries if e.timestep not in seen)
    return out


def on_realized_cells(frames: "dict[str, pl.DataFrame] | None", labels: dict[str, str]) -> "dict | None":
    """*frames* ``{decision type: [keys…, period, step, …]}`` without the rows of forecast copies: what a roll lowered
    or released at a forecast's cell is that forecast's data, not the realized timeline's, and is not written back to
    the ledger (the next roll judges the fix again)."""
    if not frames or not labels:
        return frames
    return {kind: (frame.filter(~pl.col("period").cast(pl.Utf8).is_in(list(labels))) if frame is not None else None)
            for kind, frame in frames.items()}


def schedule_on_timeline(schedule: "dict[str, pl.DataFrame] | None", steps: dict, labels: dict[str, str],
                         held: "dict[str, pl.DataFrame] | None" = None) -> "dict[str, pl.DataFrame] | None":
    """The *schedule* (:func:`stage_schedule`) of a planning roll with the active time list *steps* on the realized
    timeline: a fan's values are those of its reference forecast (the first forecast period in sorted order, as
    ``model._non_anticipativity.reference_forecasts``) under the fan's period label.  Over the delivery window the
    forecasts hold the same values (the stage's tie covers it, ``m4/spec.md``), except where the roll held a fix of
    an earlier roll (*held*, :meth:`FixLedger.read` on the realized timeline): there each forecast may have lowered
    its own copy, so those cells are left out and the earlier fix stays in the ledger."""
    if schedule is None or not labels:
        return schedule
    reference: dict[str, str] = {}
    for period in sorted(str(p) for p in steps):
        if period in labels:
            reference.setdefault(labels[period], period)
    keep = [p for p in (str(p) for p in steps) if p not in labels] + list(reference.values())
    rename = {forecast: label for label, forecast in reference.items()}
    out: dict[str, pl.DataFrame] = {}
    for kind, frame in schedule.items():
        frame = (frame.filter(pl.col("period").cast(pl.Utf8).is_in(keep))
                 .with_columns(pl.col("period").cast(pl.Utf8).replace(rename)))
        before = (held or {}).get(kind)
        if before is not None and before.height > 0:
            cols = [*KEYS[kind], "period", "step"]
            frame = frame.join(_utf8(before.select(cols), tuple(cols)), on=cols, how="anti")
        out[kind] = frame
    return out


def spread_to_periods(fixes: "dict[str, pl.DataFrame] | None", steps: dict,
                      labels: dict[str, str]) -> "dict[str, pl.DataFrame] | None":
    """The *fixes* (:meth:`FixLedger.read`, on the realized timeline) on every period of the active time list *steps*
    that holds the step: a period label (a realization roll's jump) and each forecast copy of it.  A fix holds in
    every forecast."""
    if fixes is None or not labels:
        return fixes
    cells = pl.DataFrame([(labels.get(str(p), str(p)), str(e.timestep), str(p)) for p, entries in steps.items()
                          for e in entries], schema={"period": pl.Utf8, "step": pl.Utf8, "__period": pl.Utf8},
                         orient="row")
    return {kind: (frame.join(cells, on=["period", "step"], how="inner")
                   .with_columns(pl.col("__period").alias("period")).drop("__period")
                   .sort([*KEYS[kind], "period", "step"]))
            for kind, frame in fixes.items()}


def put_market_fixes(provider, fixes: "dict[str, pl.DataFrame] | None",
                     released_steps: "pl.DataFrame | None" = None) -> None:
    """Put the fixes of a sub-solve (``FixLedger.read``; ``None``: none) under the market provider keys, and the
    steps where a reserve with ``realization_release_method`` ``release`` is released (*released_steps* ``[period,
    step]``: the realized steps of a roll of a design's realization; ``None``: none).  Every sub-solve of a run with a
    market design gets them, so a level provider reused by the next sub-solve holds no stale fixes."""
    for kind, key in PROVIDER_KEYS.items():
        frame = (fixes or {}).get(kind)
        provider.put(key, frame if frame is not None else empty_fixes(kind))
    provider.put(K.SOLVE_DATA_MARKET_RESERVE_RELEASE, released_steps if released_steps is not None
                 else pl.DataFrame(schema={"period": pl.Utf8, "step": pl.Utf8}))


def realized_steps(time_list: dict) -> pl.DataFrame:
    """``[period, step]`` of an active time list ``{period: [entry, ...]}`` (the realized steps of a roll)."""
    rows = [(str(period), str(entry.timestep)) for period, entries in time_list.items() for entry in entries]
    return pl.DataFrame(rows, schema={"period": pl.Utf8, "step": pl.Utf8}, orient="row")


__all__ = ["FLOW", "FixLedger", "ONLINE", "RESERVE", "empty_fixes", "fixed_arcs", "forecast_labels",
           "on_realized_cells", "on_timeline", "put_market_fixes", "realized_steps", "report_fix_slack", "schedule_on_timeline", "spread_to_periods", "stage_schedule"]
