"""The stage clock of a market design (``specs/market_simulation/design.md`` §3).

A market design solve runs its stages (``market_stages``) on one clock: hours from the first step of the design
solve, counted over the steps of its ``period_timeset`` in order (a gap between periods is not counted).  Each stage
rolls: its decision times are ``decision_offset + k · rolling_solve_jump`` before the end of the clock, and the roll
decided at T holds the stage's steps that start in [T, T + ``rolling_solve_horizon``) — the window a rolling solve's
roll has (``RecursiveSolveBuilder.create_rolling_solves``).  The last stage is the realization: its roll realizes
the steps that start in [T, T + jump).  The other stages (planning stages) realize nothing; what they fix is
delivered from T + ``lead_time`` for ``fixing_duration`` hours (M1c reads it from :class:`StageRoll`).

The rolls of all stages run in the order of (decision time, rank in ``market_stages``): several stages at one time
run in ``market_stages`` order with zero advance.  A planning roll that no realization roll could use is left out:
one whose delivery starts at or after the end of the clock, or that would run after the last realization roll.  So
a design run ends with a realization roll.

Every roll starts from the realized state: ``native_run_model`` never takes a planning roll as the predecessor of a
later sub-solve (``_market_config.is_planning_stage``).

:func:`plan_stage_rolls` is the clock (pure); :func:`expand_market_design` is the tree-walk step that names the rolls
and fills the :class:`SolveResult` (called from ``RecursiveSolveBuilder.define_solve_recursive``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from flextool.engine.input._market_config import market_design
from flextool.engine.input._solve_state import FlexToolConfigError, SolveResult
from flextool.engine.input._timeline import get_active_time

if TYPE_CHECKING:
    from flextool.engine.input._market_config import MarketDesign
    from flextool.engine.solve._recursive_solve import ParentSolveInfo, RecursiveSolveBuilder

#: Tolerance of the hour comparisons (hours are sums of float step durations).
_EPS = 1e-9


@dataclass(frozen=True)
class StageRoll:
    """One roll of a market stage on the clock of its design (hours from the first step of the design solve)."""

    #: The market design solve.
    design: str
    stage: str
    #: Position of the stage in ``market_stages`` (0 = first).
    rank: int
    #: Decision time of the roll.
    decision: float
    #: Delivery window of what the roll fixes: from ``decision + lead_time`` for ``fixing_duration`` hours.
    delivery_start: float
    delivery_end: float
    #: Whether the stage is the realization (the last stage).
    realization: bool
    #: End of the roll's decision interval: ``decision + rolling_solve_jump``; of a stage that decides once, the end
    #: of its last realized period (the clock's end without ``realized_periods``).
    jump_end: float


@dataclass
class PlannedRoll:
    """A roll of :func:`plan_stage_rolls`: its :class:`StageRoll` and its steps (``{period: [entry, ...]}``)."""

    roll: StageRoll
    active: dict = field(default_factory=dict)
    realized: dict = field(default_factory=dict)


def clock_hours(design_time: dict) -> tuple[dict[tuple[str, str], float], float]:
    """``({(period, step): start hour}, end hour)`` of the clock of the design's active time list
    ``{period: [entry, ...]}``."""
    steps = clock_steps(design_time)
    end = steps[-1][2] + steps[-1][3] if steps else 0.0
    return {(period, step): start for period, step, start, _duration in steps}, end


def clock_steps(design_time: dict) -> list[tuple[str, str, float, float]]:
    """``[(period, step, start hour, duration), ...]`` of the clock of the design's active time list, in order: the
    grid of the fix ledger (``solve._fix_ledger``)."""
    out: list[tuple[str, str, float, float]] = []
    at = 0.0
    for period, entries in design_time.items():
        for entry in entries:
            out.append((str(period), str(entry.timestep), at, float(entry.duration)))
            at += float(entry.duration)
    return out


def _steps_in(stage_time: dict, start: dict, low: float, high: float) -> dict:
    """The entries of ``stage_time`` whose start hour (``start``) is in [low, high), ``{period: [entry, ...]}``."""
    out: dict = {}
    for period, entries in stage_time.items():
        kept = [e for e in entries if low - _EPS <= start[(str(period), str(e.timestep))] < high - _EPS]
        if kept:
            out[period] = kept
    return out


def plan_stage_rolls(design: "MarketDesign", design_time: dict, stage_times: dict[str, dict], *,
                     realized_periods: "dict[str, set[str]] | None" = None,
                     duration: float = -1.0) -> list[PlannedRoll]:
    """The rolls of the stages of *design* in run order.

    *design_time* is the active time list of the design solve (the clock); *stage_times* the active time list of each
    stage (``{stage: {period: [entry, ...]}}``), whose steps must be steps of the clock.  *duration* (the design
    solve's ``rolling_duration``, -1 = none) ends the clock as it ends the rolls of a rolling solve: the steps that
    start before it (``RecursiveSolveBuilder.create_rolling_solves``).  A stage that decides once (jump ``ONCE``)
    decides at the first start of its steps at or after its ``decision_offset``; its decision interval ends at the
    end of its last ``realized_periods`` (*realized_periods*, ``{stage: periods}``; the clock's end without them),
    and its fixes hold to there when it has no ``fixing_duration``: after that is its look-ahead, as in a single
    solve.  Raises :class:`FlexToolConfigError` naming the stage and a step that is not on the clock."""
    hours, end = clock_hours(design_time)
    if duration > 0:
        kept = [step for step in clock_steps(design_time) if step[2] < duration - _EPS]
        cut = set(hours) - {(period, step) for period, step, _start, _duration in kept}
        hours = {(period, step): start for period, step, start, _duration in kept}
        end = kept[-1][2] + kept[-1][3] if kept else 0.0
        stage_times = {name: {p: [e for e in entries if (str(p), str(e.timestep)) not in cut]
                              for p, entries in times.items()} for name, times in stage_times.items()}
    last_rank = len(design.stages) - 1
    planned: list[PlannedRoll] = []
    for rank, stage in enumerate(design.stages):
        stage_time = {p: entries for p, entries in stage_times[stage.name].items() if entries}
        outside = [(str(p), str(e.timestep)) for p, entries in stage_time.items() for e in entries
                   if (str(p), str(e.timestep)) not in hours]
        if outside:
            period, step = outside[0]
            raise FlexToolConfigError(
                f"solve '{stage.name}' (a stage of market design '{design.name}') has time step '{step}' of period "
                f"'{period}', which the period_timeset of '{design.name}' does not have: the design's time steps "
                "are the clock of its stages, give the stage time steps of the design only")
        realization = rank == last_rank
        starts = sorted({hours[(str(p), str(e.timestep))] for p, entries in stage_time.items() for e in entries})
        once = math.isinf(stage.jump)
        once_end = end
        if once:
            own = (realized_periods or {}).get(stage.name)
            ends = [hours[(str(p), str(e.timestep))] + float(e.duration) for p, entries in stage_time.items()
                    if own and str(p) in own for e in entries]
            once_end = max(ends) if ends else end
        k = 0
        while True:
            if once:
                # It decides once, at the first start of its steps at or after its offset.
                later = [h for h in starts if h >= stage.decision_offset - _EPS]
                if k or not later:
                    break
                decision = later[0]
            else:
                decision = stage.decision_offset + k * stage.jump
            k += 1
            if decision >= end - _EPS:
                break
            jump_end = once_end if once else decision + stage.jump
            delivery_start = decision + stage.lead_time
            if not realization and delivery_start >= end - _EPS:
                continue
            if not any(abs(h - decision) <= _EPS for h in starts):
                raise FlexToolConfigError(
                    f"solve '{stage.name}' (a stage of market design '{design.name}') decides at {decision:g} h "
                    f"(decision_offset {stage.decision_offset:g} + a multiple of rolling_solve_jump "
                    f"{stage.jump:g}), where no time step of the stage starts: give decision_offset and "
                    "rolling_solve_jump that meet the starts of its time steps")
            active = _steps_in(stage_time, hours, decision, decision + stage.horizon)
            realized = _steps_in(stage_time, hours, decision, jump_end) if realization else {}
            if not active:
                continue
            delivery_end = (jump_end if once and math.isinf(stage.fixing_duration)
                            else delivery_start + stage.fixing_duration)
            planned.append(PlannedRoll(
                StageRoll(design=design.name, stage=stage.name, rank=rank, decision=decision,
                          delivery_start=delivery_start, delivery_end=delivery_end, realization=realization,
                          jump_end=jump_end),
                active, realized))
    planned.sort(key=lambda p: (p.roll.decision, p.roll.rank))
    last = max((i for i, p in enumerate(planned) if p.roll.realization), default=-1)
    return planned[:last + 1]


def tie_end(roll: StageRoll) -> float:
    """The end (hour) of the non-anticipativity tie of a roll of a stochastic planning stage: the later of the end of
    its decision interval and the end of its fixing window (``m4/spec.md``)."""
    return max(roll.jump_end, roll.delivery_end)


def tie_cells(label_time: dict, hours: dict, end: float) -> list[tuple[str, str]]:
    """``[(period label, step), ...]`` of the fan labels' steps (*label_time*, ``{label: [entry, ...]}`` before the
    stochastic expansion) that start before *end* on the clock (*hours*, :func:`clock_hours`)."""
    return [(str(p), str(e.timestep)) for p, entries in label_time.items() for e in entries
            if hours[(str(p), str(e.timestep))] < end - _EPS]


def active_time(state, solve: str) -> dict:
    """The active time list ``{period: [entry, ...]}`` of *solve* in the run of *state*; of a market design solve,
    its clock (:func:`clock_steps`)."""
    sc, timeline = state.solve, state.timeline
    return get_active_time(solve, sc.timesets_used_by_solves, timeline.timeset_durations, timeline.timelines,
                           timeline.timesets__timeline)


def expand_market_design(builder: "RecursiveSolveBuilder", design_solve: str,
                         parent_info: "ParentSolveInfo") -> SolveResult:
    """The sub-solves of the market design *design_solve* (top level) in run order: each roll is named
    ``<stage>_roll_<k>`` (``roll_counter``), its complete solve is its stage.  Records each roll's
    :class:`StageRoll` in ``SolveConfig.market_rolls``; the stages join ``real_solves`` (the design solve is not
    solved)."""
    sc = builder.state.solve
    if parent_info.solve is not None:
        raise FlexToolConfigError(
            f"solve '{design_solve}' is a market design contained in another solve (contains_solves): in this version "
            "a market design runs from model.solves")
    design = market_design(sc, design_solve)
    stage_times = {stage.name: active_time(builder.state, stage.name) for stage in design.stages}
    duration = float(sc.rolling_times[design_solve][2]) if len(sc.rolling_times.get(design_solve) or []) > 2 else -1.0
    realized = {stage.name: {str(t[1]) for t in sc.realized_periods.get(stage.name, [])} for stage in design.stages}
    planned = plan_stage_rolls(design, active_time(builder.state, design_solve), stage_times,
                               realized_periods=realized, duration=duration)

    result = SolveResult()
    names: dict[str, list[str]] = {stage.name: [] for stage in design.stages}
    for p in planned:
        stage = p.roll.stage
        name = f"{stage}_roll_{sc.roll_counter[stage]}"
        sc.roll_counter[stage] += 1
        names[stage].append(name)
        result.solves.append(name)
        result.complete_solves[name] = stage
        result.parent_roll_lists[name] = None
        result.active_time_lists[name] = p.active
        # As for a rolling solve: the plan handed to a lower solve and the realized steps are the jump.
        result.plan_time_lists[name] = p.realized
        result.realized_time_lists[name] = p.realized
        sc.market_rolls[name] = p.roll
    # The realization first: the period history credits each period to the first solve that realizes it.
    for stage in (design.realization, *design.stages[:-1]):
        if stage.name not in sc.real_solves:
            sc.real_solves.append(stage.name)
    for stage in design.stages:
        if names[stage.name]:
            sc.first_of_complete_solve.append(names[stage.name][0])
            sc.last_of_solve.append(names[stage.name][-1])
    realization = design.realization.name
    builder._check_period_total_rolls(
        realization, stage_times[realization],
        {n: result.realized_time_lists[n] for n in names[realization]}, design.realization.jump)
    _planning_period_total_off(sc, design, names, stage_times, result.active_time_lists)
    return result


def _planning_period_total_off(sc, design: "MarketDesign", names: dict[str, list[str]], stage_times: dict,
                               active_time_lists: dict) -> None:
    """Leave the ``period_total`` user constraints out of a planning roll that does not hold every step of each of
    its periods (a part of a period would get the whole period's limit)."""
    if not getattr(sc, "period_total_constraints", None):
        return
    for stage in design.stages[:-1]:
        full = stage_times[stage.name]
        for name in names[stage.name]:
            if any([e.timestep for e in entries] != [e.timestep for e in full[period]]
                   for period, entries in active_time_lists[name].items()):
                sc.period_total_off_solves.add(name)


__all__ = ["PlannedRoll", "StageRoll", "active_time", "clock_hours", "clock_steps", "expand_market_design",
           "plan_stage_rolls", "tie_cells", "tie_end"]
