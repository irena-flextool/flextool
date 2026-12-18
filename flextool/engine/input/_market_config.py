"""Market designs: the market-stage parameters of the ``solve`` class, read and checked when the input is read.

A *market design* is a solve with ``solve_mode`` ``market_design``; its ``market_stages`` name the stage solves in
the order they run at one clock time, the last one being the realization (``specs/market_simulation/design.md``
§2–3).  A stage is a rolling solve: its ``rolling_solve_jump`` is its decision interval and its
``rolling_solve_horizon`` its look-ahead from the decision time; a stage with ``solve_mode`` ``single_solve``
decides once, at the first start of its steps at or after its ``decision_offset``, over the rest of the clock; its
decision interval ends at the end of its last ``realized_periods`` (:func:`resolve_stage_modes`,
``_market_clock.plan_stage_rolls``).  The design solve's ``rolling_duration`` ends the clock.  ``decision_offset`` (hours from the first step of
the design solve, no value = 0) is its first decision time, ``lead_time`` (no value = 0) the time from a decision
to the delivery it fixes, ``fixing_duration`` (no value = the jump) how long the fixes hold, and ``fixes`` (decision
type -> group name or ``all``; no value = every decision type for ``all``) what it fixes for the later stages.

:func:`read_market_parameters` reads the authored values into the per-solve fields of ``SolveConfig``;
:func:`check_market_designs` stops the run with every problem of the market designs the model runs, each naming
the solve and the parameter; :func:`market_design` gives a design with every default resolved.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import spinedb_api as api

from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from spinedb_api import DatabaseMapping

#: The ``solve_mode`` of a market design.
MARKET_DESIGN = "market_design"
#: The decision types a stage can fix (``fixes`` index), in this order; ``reserve`` only in a database with reserves
#: (a ``reserve`` class): without it, no value of ``fixes`` gives every decision type and ``reserve`` fixes nothing.
DECISION_TYPES: tuple[str, ...] = ("online", "reserve", "flow")
#: The ``fixes`` value that means every entity.
ALL = "all"
#: The market-stage parameters of ``solve``; each is a ``SolveConfig`` field of the same name (``{solve: value}``).
MARKET_FIELDS: tuple[str, ...] = ("market_stages", "decision_offset", "lead_time", "fixing_duration", "fixes")
_FLOAT_FIELDS: tuple[str, ...] = ("decision_offset", "lead_time", "fixing_duration")
#: Relative tolerance of the whole-multiple test of two decision intervals (hours are floats).
_MULTIPLE_RTOL = 1e-9
#: The decision interval and look-ahead (hours) of a stage with ``solve_mode`` ``single_solve``: it decides once, at
#: its ``decision_offset``, with one roll over the rest of the clock (``m5/spec.md``).
ONCE = math.inf


@dataclass(frozen=True)
class MarketStage:
    """One stage of a market design, every default resolved (hours)."""

    name: str
    jump: float
    horizon: float
    decision_offset: float
    lead_time: float
    fixing_duration: float
    #: decision type -> group name or :data:`ALL`; a decision type it does not fix is absent.
    fixes: dict[str, str]


@dataclass(frozen=True)
class MarketDesign:
    """A market design solve and its stages in ``market_stages`` order; the last stage is the realization."""

    name: str
    stages: tuple[MarketStage, ...]

    @property
    def realization(self) -> MarketStage:
        return self.stages[-1]


def read_market_parameters(db: "DatabaseMapping") -> dict[str, dict]:
    """``{field: {solve: value}}`` of the authored market-stage parameters (:data:`MARKET_FIELDS`):
    ``market_stages`` a list of solve names, the timing floats as floats, ``fixes`` a dict decision type -> name
    (an empty map gives ``{}``).  A value of the wrong shape stops the run."""
    out: dict[str, dict] = {name: {} for name in MARKET_FIELDS}
    problems: list[str] = []
    for name in MARKET_FIELDS:
        for row in db.find_parameter_values(entity_class_name="solve", parameter_definition_name=name):
            solve = row["entity_name"]
            value = api.from_database(row["value"], row["type"])
            if value is None:
                continue
            if name == "market_stages":
                if isinstance(value, str):
                    value = [value]
                elif isinstance(value, api.Array):
                    value = [str(v) for v in value.values]
                else:
                    problems.append(f"solve '{solve}': market_stages is not an array of solve names")
                    continue
            elif name == "fixes":
                if not isinstance(value, api.Map) or any(isinstance(v, api.Map) for v in value.values):
                    problems.append(f"solve '{solve}': fixes is not a 1-D map (decision type -> group name or "
                                    f"'{ALL}')")
                    continue
                value = {str(k): str(v) for k, v in zip(value.indexes, value.values)}
            else:
                if not isinstance(value, float):
                    problems.append(f"solve '{solve}': {name} is not a number of hours")
                    continue
            out[name][solve] = value
    if problems:
        raise FlexToolConfigError("; ".join(problems))
    return out


def _positive_rolling_times(cfg, stage: str) -> tuple[float | None, float | None]:
    """``(jump, horizon)`` of *stage*, ``None`` for a missing or non-positive one."""
    jump, horizon = cfg.rolling_times[stage][:2] if stage in cfg.rolling_times else (None, None)

    def positive(raw) -> float | None:
        try:
            value = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            return None
        return value if value is not None and value > 0.0 else None

    return positive(jump), positive(horizon)


def resolve_stage_modes(cfg) -> None:
    """Give each stage of a market design the model runs its rolling mode: a stage without ``solve_mode`` rolls
    (``rolling_window``); one with ``single_solve`` decides once: ``rolling_window`` with jump and horizon
    :data:`ONCE` (its ``rolling_solve_jump`` / ``rolling_solve_horizon`` are not read, as for any single solve).
    :func:`check_market_designs` refuses any other mode."""
    for stage in stages_of_designs(cfg, designs_in_run(cfg)):
        mode = cfg.solve_modes.get(stage)
        if mode is None:
            cfg.solve_modes[stage] = "rolling_window"
        elif mode == "single_solve":
            cfg.solve_modes[stage] = "rolling_window"
            duration = cfg.rolling_times[stage][2] if len(cfg.rolling_times.get(stage) or []) > 2 else -1
            cfg.rolling_times[stage] = [ONCE, ONCE, duration]


def realize_without_look_ahead_with_delays(cfg) -> None:
    """In a model with delayed units, make the stochastic (``within_solve``) realization stage of each market design
    the model runs realize each jump on the ``realized: yes`` branch without look-ahead: ``deterministic`` with its
    horizon = its jump, noted once per run (W-0594), as the realization of a rolling stochastic solve with delayed
    units does (within a roll a delay wraps the last steps' flows back to its first ones, so the forecasts after the
    jump cannot follow it).  Before ``_deterministic_realization.apply_deterministic_realization``, which then
    reads the stage's realized branch (without its W-0593: the stage is listed in ``delay_realized_stages``)."""
    delayed = sorted(str(u) for u in (getattr(cfg, "delay_durations", None) or {}))
    if not delayed:
        return
    from flextool import run_warnings

    for design in designs_in_run(cfg):
        stages = cfg.market_stages.get(design) or []
        if not stages:
            continue
        last = stages[-1]
        method = str(cfg.dispatch_realization_method.get(last) or "").strip().lower()
        if method != "within_solve" or not cfg.stochastic_branches.get(last):
            continue
        cfg.dispatch_realization_method[last] = "deterministic"
        times = cfg.rolling_times.get(last)
        if times:
            cfg.rolling_times[last] = [times[0], times[0], *times[2:]]
        cfg.delay_realized_stages.add(last)
        run_warnings.note("W-0594", delayed, solve=last, per_run=True)


def decides_once(cfg, stage: str) -> bool:
    """Whether *stage* (after :func:`resolve_stage_modes`) decides once over the rest of the clock."""
    return _positive_rolling_times(cfg, stage)[0] == ONCE


def market_design(cfg, solve: str) -> MarketDesign | None:
    """The market design of *solve* with every default resolved, ``None`` when *solve* is not one.  Meant for a
    configuration that :func:`check_market_designs` accepted."""
    if cfg.solve_modes.get(solve) != MARKET_DESIGN:
        return None
    stages = []
    for stage in cfg.market_stages.get(solve, []):
        jump, horizon = _positive_rolling_times(cfg, stage)
        stages.append(MarketStage(
            name=stage, jump=jump, horizon=horizon,
            decision_offset=cfg.decision_offset.get(stage, 0.0),
            lead_time=cfg.lead_time.get(stage, 0.0),
            fixing_duration=cfg.fixing_duration.get(stage, jump),
            fixes=dict(cfg.fixes[stage]) if stage in cfg.fixes else dict.fromkeys(DECISION_TYPES, ALL)))
    return MarketDesign(name=solve, stages=tuple(stages))


def market_stage(cfg, solve: str) -> MarketStage | None:
    """The :class:`MarketStage` of *solve* in a market design the model runs, every default resolved; ``None`` when
    *solve* is no such stage."""
    for design in designs_in_run(cfg):
        for stage in market_design(cfg, design).stages:
            if stage.name == solve:
                return stage
    return None


def stages_of_designs(cfg, designs) -> list[str]:
    """The stage solves of the market designs among *designs* (``solve_mode`` ``market_design``), in order."""
    stages = getattr(cfg, "market_stages", None) or {}
    out: list[str] = []
    for design in designs:
        if design in stages and cfg.solve_modes.get(design) == MARKET_DESIGN:
            out += [s for s in stages[design] if s not in out]
    return out


def designs_in_run(cfg) -> list[str]:
    """The market designs the model runs (``model.solves`` and the solves they contain)."""
    if not getattr(cfg, "market_stages", None) or not cfg.model_solve:
        return []
    return [s for s in cfg.solves_in_run(stages=False) if cfg.solve_modes.get(s) == MARKET_DESIGN]


def is_planning_stage(cfg, solve: str) -> bool:
    """Whether *solve* is a stage of a market design the model runs other than its realization (its last stage): a
    planning stage, whose rolls realize nothing and hand no start state to a later roll."""
    return any(solve in cfg.market_stages.get(d, [])[:-1] for d in designs_in_run(cfg))


def _authored(db: "DatabaseMapping", parameter: str) -> set[str]:
    """The solves with a value of the ``solve`` parameter *parameter*."""
    return {row["entity_name"] for row in db.find_parameter_values(
        entity_class_name="solve", parameter_definition_name=parameter)
        if api.from_database(row["value"], row["type"]) is not None}


def _representative_timesets(db: "DatabaseMapping") -> set[str]:
    return {row["entity_name"] for row in db.find_parameter_values(
        entity_class_name="timeset", parameter_definition_name="representative_period_weights")}


def _stage_timesets(db: "DatabaseMapping") -> dict[str, set[str]]:
    """``{solve: timesets of its period_timeset}``."""
    out: dict[str, set[str]] = {}
    for row in db.find_parameter_values(entity_class_name="solve", parameter_definition_name="period_timeset"):
        value = api.from_database(row["value"], row["type"])
        if isinstance(value, api.Map):
            out[row["entity_name"]] = {str(v) for v in value.values if isinstance(v, str)}
    return out


def _whole_multiple(big: float, small: float) -> bool:
    ratio = big / small
    return abs(ratio - round(ratio)) <= _MULTIPLE_RTOL * ratio


def _fixes_everything(fixes: dict[str, str] | None, types: tuple[str, ...]) -> bool:
    """Whether the ``fixes`` of the last stage fixes everything: no value, or every decision type of *types* for
    ``all`` (an empty map fixes nothing)."""
    return fixes is None or (set(fixes) == set(types) and all(v == ALL for v in fixes.values()))


def _stage_problems(cfg, design: str, stage: str, groups: set[str], in_run: set[str], invest: set[str],
                    rp_timesets: set[str], timesets: dict[str, set[str]], types: tuple[str, ...]) -> list[str]:
    """The problems of the stage solve *stage* of *design* on its own (not against the other stages)."""
    where = f"solve '{stage}' (a stage of market design '{design}')"
    problems: list[str] = []
    mode = cfg.solve_modes.get(stage)
    if stage == design or mode == MARKET_DESIGN:
        return [f"{where} is a market design itself: a stage is a rolling_window or single_solve solve"]
    if mode not in (None, "rolling_window"):
        problems.append(f"{where} has solve_mode {mode}: a stage is a rolling_window or single_solve solve (or has "
                        "no solve_mode: it rolls)")
    if stage in in_run:
        problems.append(f"{where} is in model.solves or in contains_solves: a stage runs only through "
                        "market_stages, remove it there")
    if cfg.contains_solves.get(stage):
        problems.append(f"{where} has contains_solves: a stage contains no solves")
    if stage in invest:
        problems.append(f"{where} has invest_periods or realized_invest_periods: a stage decides no investments")
    if stage not in timesets:
        problems.append(f"{where} has no period_timeset: a stage needs its own period_timeset (the periods and "
                        "timesets it runs on)")
    if stage in cfg.rolling_times and float(cfg.rolling_times[stage][2]) != -1:
        problems.append(f"{where} has rolling_duration: a stage rolls over the time steps of its market design")
    if cfg.decomposition_for(stage) == "benders":
        problems.append(f"{where} has decomposition benders: a stage decides no investments and writes its fixes "
                        "from a whole-model solution")
    rp = sorted(timesets.get(stage, set()) & rp_timesets)
    if rp:
        problems.append(f"{where} has period_timeset on timeset(s) {', '.join(rp)} with "
                        "representative_period_weights: a stage runs on no representative periods")
    jump, horizon = _positive_rolling_times(cfg, stage)
    for name, value in (("rolling_solve_jump", jump), ("rolling_solve_horizon", horizon)):
        if value is None:
            problems.append(f"{where} needs a positive {name} (its decision interval and look-ahead, hours)")
    for name in ("decision_offset", "lead_time"):
        value = getattr(cfg, name).get(stage)
        if value is not None and value < 0.0:
            problems.append(f"{where}: {name} is {value:g}, give a number of hours of at least 0")
    fixing = cfg.fixing_duration.get(stage)
    if fixing is not None and jump is not None and jump != ONCE and fixing < jump:
        problems.append(f"{where}: fixing_duration ({fixing:g} h) is shorter than rolling_solve_jump ({jump:g} h), "
                        "so the fixes would leave gaps: make it at least the jump")
    if jump is not None and horizon is not None:
        lead = cfg.lead_time.get(stage, 0.0)
        window = fixing if fixing is not None else jump
        if horizon < lead + window:
            problems.append(f"{where}: rolling_solve_horizon ({horizon:g} h) is shorter than lead_time ({lead:g} h) "
                            f"plus fixing_duration ({window:g} h), so a roll would not see the window it fixes: make "
                            "the horizon at least their sum")
    for kind, group in (cfg.fixes.get(stage) or {}).items():
        if kind not in types:
            problems.append(f"{where}: fixes has the decision type '{kind}'; the decision types are "
                            f"{', '.join(types)}")
        if group != ALL and group not in groups:
            problems.append(f"{where}: fixes names '{group}' for {kind}, which is no group: give a group name or "
                            f"'{ALL}'")
    return problems


def check_market_designs(cfg, db: "DatabaseMapping") -> None:
    """Raise :class:`FlexToolConfigError` with every problem of the market designs the model runs
    (``model.solves`` and the solves they contain): the rules of ``specs/market_simulation/design.md`` §3 and the
    integrity of ``market_stages``, ``fixes`` and the stage timing.  ``market_stages`` on a solve that is no market
    design is ignored with a log line."""
    # Without model.solves FlexTool runs the sole solve of the database, which is no market design with stages.
    in_run = set(cfg.solves_in_run(stages=False)) if cfg.model_solve else set()
    for solve in sorted(set(cfg.market_stages) & in_run):
        if cfg.solve_modes.get(solve) != MARKET_DESIGN and cfg.logger is not None:
            cfg.logger.info("solve '%s' has market_stages but solve_mode %s, not market_design: they are ignored",
                            solve, cfg.solve_modes.get(solve, "single_solve"))
    designs = sorted(s for s in in_run if cfg.solve_modes.get(s) == MARKET_DESIGN)
    if not designs:
        return
    solves = set(cfg.database_solves)
    groups = {e["entity_byname"][0] for e in db.find_entities(entity_class_name="group")}
    has_reserves = any(c["name"] == "reserve" for c in db.find_entity_classes())
    types = DECISION_TYPES if has_reserves else tuple(t for t in DECISION_TYPES if t != "reserve")
    invest = _authored(db, "invest_periods") | _authored(db, "realized_invest_periods")
    rp_timesets = _representative_timesets(db)
    timesets = _stage_timesets(db)
    realized = _authored(db, "realized_periods")
    contained = {c for children in cfg.contains_solves.values()
                 for c in ([children] if isinstance(children, str) else children or [])}
    problems: list[str] = []
    if ALL in groups:
        problems.append(f"group '{ALL}': '{ALL}' means every entity in fixes of a market stage, rename the group")
    for design in designs:
        stages = cfg.market_stages.get(design) or []
        if not stages:
            problems.append(f"solve '{design}' has solve_mode market_design but no market_stages: list its stage "
                            "solves in the order they run")
            continue
        if cfg.contains_solves.get(design):
            problems.append(f"solve '{design}' is a market design with contains_solves: a market design contains "
                            "no solves, its stages are in market_stages")
        if design in contained:
            problems.append(f"solve '{design}' is a market design contained in another solve (contains_solves): "
                            "in this version a market design runs from model.solves")
        seen: set[str] = set()
        valid: list[str] = []
        for stage in stages:
            if stage in seen:
                problems.append(f"solve '{design}': market_stages lists '{stage}' twice")
                continue
            seen.add(stage)
            if stage not in solves:
                problems.append(f"solve '{design}': market_stages names '{stage}', which is no solve")
                continue
            own = _stage_problems(cfg, design, stage, groups, in_run, invest, rp_timesets, timesets, types)
            problems += own
            if not own:
                valid.append(stage)
        # A stage that decides once (single_solve) has no interval to nest.
        rolling = [s for s in valid if not decides_once(cfg, s)]
        jumps = {s: _positive_rolling_times(cfg, s)[0] for s in rolling}
        for i, a in enumerate(rolling):
            for b in rolling[i + 1:]:
                big, small = (a, b) if jumps[a] >= jumps[b] else (b, a)
                if not _whole_multiple(jumps[big], jumps[small]):
                    problems.append(
                        f"solve '{design}': the decision interval (rolling_solve_jump) of stage '{big}' "
                        f"({jumps[big]:g} h) is not a whole multiple of that of stage '{small}' ({jumps[small]:g} h): "
                        "the intervals of the stages must nest")
        last = stages[-1]
        if last in solves:
            where = f"solve '{last}' (the last stage of market design '{design}', its realization)"
            if cfg.lead_time.get(last, 0.0) != 0.0:
                problems.append(f"{where} has lead_time {cfg.lead_time[last]:g}: the realization has no lead time")
            if last not in realized:
                problems.append(f"{where} has no realized_periods: give the periods it realizes (the run's results)")
            if not _fixes_everything(cfg.fixes.get(last), types):
                problems.append(f"{where} has fixes {cfg.fixes[last]}: the realization fixes everything, leave "
                                f"fixes without a value or give every decision type ({', '.join(types)}) '{ALL}'")
    if problems:
        raise FlexToolConfigError("; ".join(problems))

