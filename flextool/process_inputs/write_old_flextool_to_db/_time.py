"""Section writer for the timeline, timeset, solve and model, and the check that the solves have time steps in
use.

Part of :mod:`flextool.process_inputs.write_old_flextool_to_db` (see the package docstring)."""

from __future__ import annotations

from spinedb_api import Array, DatabaseMapping, Map

from flextool.process_inputs.read_old_flextool import (
    OldFlexToolData,
)
from flextool.process_inputs.write_old_flextool_to_db._report import (
    _Counters,
)
from flextool.process_inputs.write_old_flextool_to_db._helpers import (
    _add_entity,
    _add_param,
    _get_master_param,
    logger,
)


def _write_timeline_and_solve(
    data: OldFlexToolData,
    db: DatabaseMapping,
    alt_name: str,
    counters: _Counters,
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
) -> None:
    """Write timeline, timeset, solve, and model entities (Sections 10)."""
    if not data.time_steps:
        logger.warning("No time steps found; skipping timeline/solve creation.")
        return

    time_period_duration = _get_master_param(data, "time period duration")
    duration_hours = time_period_duration / 60.0 if time_period_duration > 0 else 1.0

    # -- Timeline --
    _add_entity(db, "timeline", "y2020", alt_name, counters,
                 entities_added, entity_alts_added)

    # timestep_duration: Map of ALL time step IDs -> duration_hours
    all_time_ids = [ts.time_id for ts in data.time_steps]
    all_durations = [duration_hours] * len(all_time_ids)
    timestep_map = Map(all_time_ids, all_durations, index_name="time")
    _add_param(db, "timeline", ("y2020",), "timestep_duration", timestep_map,
               alt_name, counters)

    # -- Timeset (dispatch) --
    _add_entity(db, "timeset", "dispatch_set", alt_name, counters,
                 entities_added, entity_alts_added)
    _add_param(db, "timeset", ("dispatch_set",), "timeline", "y2020",
               alt_name, counters)

    # Build timeset_duration from contiguous blocks of in_use=True (none when
    # no step is in use: only allowed where the modes do not use the set,
    # _require_time_in_use).
    dispatch_duration = _build_timeset_duration(data.time_steps, "dispatch", duration_hours)
    _add_param(db, "timeset", ("dispatch_set",), "timeset_duration",
               dispatch_duration, alt_name, counters)

    # -- Timeset (invest) if in_use_invest differs --
    has_invest_ts = any(ts.in_use_invest != ts.in_use for ts in data.time_steps)
    invest_set_name = "invest_set" if has_invest_ts else "dispatch_set"

    if has_invest_ts:
        _add_entity(db, "timeset", "invest_set", alt_name, counters,
                     entities_added, entity_alts_added)
        _add_param(db, "timeset", ("invest_set",), "timeline", "y2020",
                   alt_name, counters)
        invest_duration = _build_timeset_duration(data.time_steps, "invest", duration_hours)
        _add_param(db, "timeset", ("invest_set",), "timeset_duration",
                   invest_duration, alt_name, counters)

    # -- Solve entities (always create both dispatch and invest) --
    mode_invest = _get_master_param(data, "mode invest") == 1
    mode_dispatch = _get_master_param(data, "mode dispatch") == 1

    # Dispatch solve
    _add_entity(db, "solve", "dispatch", alt_name, counters,
                 entities_added, entity_alts_added)
    _add_param(db, "solve", ("dispatch",), "solve_mode", "single_solve",
               alt_name, counters)
    _add_param(db, "solve", ("dispatch",), "period_timeset",
               Map(["p2020"], ["dispatch_set"], index_name="period"),
               alt_name, counters)
    _add_param(db, "solve", ("dispatch",), "realized_periods",
               Array(["p2020"]), alt_name, counters)
    _add_param(db, "solve", ("dispatch",), "solver", "highs",
               alt_name, counters)

    # Invest solve
    _add_entity(db, "solve", "invest", alt_name, counters,
                 entities_added, entity_alts_added)
    _add_param(db, "solve", ("invest",), "solve_mode", "single_solve",
               alt_name, counters)
    _add_param(db, "solve", ("invest",), "period_timeset",
               Map(["p2020"], [invest_set_name], index_name="period"),
               alt_name, counters)
    _add_param(db, "solve", ("invest",), "invest_periods",
               Array(["p2020"]), alt_name, counters)
    _add_param(db, "solve", ("invest",), "realized_invest_periods",
               Array(["p2020"]), alt_name, counters)
    # realized_periods on invest only when dispatch is not active
    # (when dispatch is active, realization happens in the dispatch solve)
    if not mode_dispatch:
        _add_param(db, "solve", ("invest",), "realized_periods",
                   Array(["p2020"]), alt_name, counters)
    _add_param(db, "solve", ("invest",), "solver", "highs",
               alt_name, counters)

    # Model solves based on active modes
    if mode_invest and mode_dispatch:
        # Invest nests dispatch
        _add_param(db, "solve", ("invest",), "contains_solves", "dispatch",
                   alt_name, counters)
        model_solves = Array(["invest"])
    elif mode_invest:
        # Invest only (no nested dispatch)
        model_solves = Array(["invest"])
    else:
        # Dispatch only (default)
        model_solves = Array(["dispatch"])

    # -- Model --
    _add_entity(db, "model", "flexTool", alt_name, counters,
                 entities_added, entity_alts_added)
    _add_param(db, "model", ("flexTool",), "solves", model_solves,
               alt_name, counters)
    # The investment offset keeps its default 0: the annuity, sized for payments at year starts, is worth the
    # investment cost at the discount_rate (FT2's year-end annuity is worth invest_cost · (1 + interest)).

    modes = []
    if mode_invest:
        modes.append("invest")
    if mode_dispatch:
        modes.append("dispatch")
    logger.info(
        "Wrote timeline (%d steps), timeset, solve (%s), and model.",
        len(data.time_steps),
        "+".join(modes) if modes else "dispatch",
    )


def _build_timeset_duration(
    time_steps: list,
    mode: str,
    duration_hours: float,
) -> Map | None:
    """Build a timeset_duration Map from contiguous blocks of in_use steps.

    Args:
        time_steps: List of TimeStep objects.
        mode: "dispatch" (uses in_use) or "invest" (uses in_use_invest).
        duration_hours: Duration of each time step in hours.

    Returns:
        A Map where each key is the start time_id of a contiguous block
        and each value is the total duration of that block in hours;
        ``None`` when no step is in use.
    """

    starts: list[str] = []
    durations: list[float] = []
    block_start: str | None = None
    block_count: int = 0

    for ts in time_steps:
        in_use = ts.in_use if mode == "dispatch" else ts.in_use_invest
        if in_use:
            if block_start is None:
                block_start = ts.time_id
                block_count = 1
            else:
                block_count += 1
        else:
            if block_start is not None:
                starts.append(block_start)
                durations.append(block_count * duration_hours)
                block_start = None
                block_count = 0

    # Close last block if open
    if block_start is not None:
        starts.append(block_start)
        durations.append(block_count * duration_hours)

    if not starts:
        return None
    return Map(starts, durations, index_name="time")


def _require_time_in_use(data: OldFlexToolData, xlsm_path: str) -> None:
    """Refuse a workbook whose solves have no time step in use.

    FT2 (``flexModel.mod`` ``time_in_use``) solves the ``ts_time`` steps with
    ``in_use`` (dispatch) or, with ``mode_invest``, ``in_use_invest``; a
    workbook without any has nothing to solve (and FT4 no timeset).
    """
    mode_invest = _get_master_param(data, "mode invest") == 1
    mode_dispatch = _get_master_param(data, "mode dispatch") == 1
    needed = []
    if mode_dispatch or not mode_invest:
        needed.append(("in_use", "dispatch"))
    if mode_invest:
        needed.append(("in_use_invest", "invest"))
    for column, mode in needed:
        attr = "in_use" if mode == "dispatch" else "in_use_invest"
        if not any(getattr(ts, attr) for ts in data.time_steps):
            raise ValueError(
                f"'{xlsm_path}' has no time step in use: column '{column}' of "
                f"its 'ts_time' sheet has no 1 ({len(data.time_steps)} steps), "
                f"so the {mode} solve has nothing to solve, in FlexTool 2 as "
                "well. A FlexTool 2 master workbook can take ts_time from its "
                "time series folder instead (ts/<input file name>/ts_time.csv, "
                "see 'Time series filter' on its 'Settings and filters' sheet). "
                f"Mark the steps to solve with 1 in '{column}' and import again."
            )
