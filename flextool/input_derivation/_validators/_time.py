"""Time checks: timelines without ``timestep_duration``, ``inflow`` keyed by period, and time-series keys that are
not time steps of any timeline (#205).

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import TIME_SERIES, KeyList
from flextool.input_derivation._validators._common import _where, first_bad, value_label, with_value
from flextool.input_derivation._validators._time_facts import TimeFacts, _period_axis_params, level_keys, rows

if TYPE_CHECKING:
    from flextool.input_data import InputData


def validate_timeline_timestep_duration(data: InputData, facts: TimeFacts) -> None:
    """Raise FlexToolConfigError when a timeline that a solve uses has no ``timestep_duration``, or a step that
    does not last more than 0 h (0, negative or NaN; audit bug 8).

    Without durations ``step_duration`` silently falls to 0 and every time-weighted quantity (balances, costs,
    ramps) collapses to zero; a step of 0 h or less does the same for that step.  Only the used timelines are
    checked: the timelines of the timesets each solve of the scenario uses (the solves of ``model.solves`` and
    ``solve.contains_solves``, else Rule 4's choice, else every solve), resolved as the engine resolves them
    (``_timeline_rules.solve_period_timesets``: the solve's ``period_timeset``, else the Rule 1 / 2 / 5b default,
    so a solve without its own ``period_timeset`` is checked too).  A timeset without ``timeline`` uses the sole
    timeline (Rule 3).  A solve whose timesets cannot be resolved (no default applies) brings the timelines named
    by any ``timeset.timeline``, or every timeline when no timeset names one (the check before the scoping).  A
    timeline no solve uses (a spare one kept in the database) needs no durations: the timeline reader builds the
    timelines from the ``timestep_duration`` values, so it is invisible to the model.

    All the offenders go into one error.
    """
    from flextool.engine.input._timeline_rules import solve_period_timesets

    timelines = [entity[0] for entity in data.entities("timeline")]
    if not timelines:
        return
    timeline_of = {entity[0]: str(value) for entity, _, value in rows(data.values("timeset", "timeline"))}
    sole = timelines[0] if len(timelines) == 1 else None
    structure = facts.structure
    # used timeline -> (timeset, solve) that first names it (None: the unresolved-solve fallback)
    used: dict[str, tuple[str, str] | None] = {}
    unresolved = False
    solves = facts.used_solves
    for solve in solves:
        pairs = solve_period_timesets(solve, structure)
        if not pairs:
            unresolved = True
            continue
        for _period, timeset in pairs:
            timeline = timeline_of.get(timeset, sole)  # Rule 1's synthetic timeset and Rule 3: the sole timeline
            if timeline is not None:
                used.setdefault(timeline, (timeset, solve))
    if unresolved or not solves:
        named = set(timeline_of.values())
        for timeline in timelines:
            if not named or timeline in named:
                used.setdefault(timeline, None)
    durations = data.values("timeline", "timestep_duration")
    given = {entity[0] for entity in with_value(durations)}

    def why(timeline: str) -> str:
        via = used[timeline]
        return f" (timeset '{via[0]}' of solve '{via[1]}')" if via else ""

    missing = [t for t in timelines if t in used and t not in given]
    errors: list[str] = []
    if missing:
        errors.append(
            "timeline 'timestep_duration' is not set for: "
            + ", ".join(f"{t}{why(t)}" for t in sorted(missing))
            + ".  Every timeline a solve uses needs a Map(timestep -> duration_in_hours); "
              "without it all time-weighted quantities collapse to zero.")
    for (timeline,), alternative, key, number in sorted(first_bad(durations, lambda v: ~(v > 0.0)), key=lambda hit: hit.entity):
        if timeline in used:
            errors.append(
                f"timeline '{timeline}'{why(timeline)} timestep_duration = {number:g} "
                f"{_where(alternative, key)}: a time step must last more than 0 hours (a step "
                "of 0 h or less weighs its flows, costs and balances by 0 or less).")
    if errors:
        raise FlexToolConfigError("\n".join(errors))


def time_steps_named_period(label: str | None, keys: list[str], periods: set[str], timesteps: set[str]) -> bool:
    """Whether the only level of a map, of index name *label*, is named ``period`` although it has time steps for keys
    and no period.  The readers go by the name, so they find no value for any period; :func:`named_period_text` is what
    the error says."""
    return label == "period" and not timesteps.isdisjoint(keys) and periods.isdisjoint(keys)


def named_period_text(keys: list[str], timesteps: set[str]) -> str:
    steps = [key for key in keys if key in timesteps]
    shown = ", ".join(map(repr, steps[:3])) + (", …" if len(steps) > 3 else "")
    return (f"the index of the map is named 'period', but its keys are time steps ({shown}). Name the index 'time', or "
            "leave the name out.")


def validate_node_inflow_not_period(data: InputData, facts: TimeFacts) -> None:
    """Raise FlexToolConfigError when a node's ``inflow`` is keyed by period.

    ``inflow`` is a constant, a time series (1-D map over time) or a stochastic 3-D map (branch, analysis time,
    time); it cannot be period-based (docs/reference/entities_and_time.md, 'Timesteps and periods').  A period-keyed value is not
    read by any path: before this check it silently became inflow 0.  Flagged:
      * a 1-D map with index_name 'period' (with time steps for keys the error says to name the index 'time');
      * a 1-D map with another index_name whose keys are all period names and none a timestep name.
    A 2-D map (a period x time map is the usual intent) is refused before, by :func:`validate_value_types` (the
    schema has no rank-2 inflow).

    Period names: the keys of every ``solve.period_timeset``, the entries of the 1-D period arrays of a solve
    (``realized_periods``, ``invest_periods``, ``realized_invest_periods``, ``plans_to_lower_solve_periods``) and the index
    keys at every level of their Map variants (never Map values: nested-investment variants map period to a Map).
    Timestep names: the keys of every ``timeline.timestep_duration``.
    """
    table = data.values("node", "inflow")
    reasons: dict[int, tuple[str | None, list[str]]] = {}

    def by_period(keys: KeyList) -> tuple[str | None, list[str]]:
        """Why the keys are periods (``None``: they are not), and the keys."""
        names = level_keys(keys, 0)
        if keys.levels[0].label == "period":
            return "index_name 'period'", names
        only_periods = names and facts.solve_periods.issuperset(names) and facts.timesteps.isdisjoint(names)
        return "all map keys are period names" if only_periods else None, names

    problems: list[str] = []
    errors: list[str] = []
    for row in range(table.height):
        keys = table.keys_of(row)
        if keys is None or keys.form != "map" or len(keys.levels) != 1:
            continue
        if id(keys) not in reasons:
            reasons[id(keys)] = by_period(keys)
        reason, names = reasons[id(keys)]
        if reason is None:
            continue
        value = table.row(row)
        if time_steps_named_period(keys.levels[0].label, names, facts.solve_periods, facts.timesteps):
            errors.append(f"{value_label('node', 'inflow', value)}: {named_period_text(names, facts.timesteps)}")
            continue
        shown = ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")
        problems.append(
            f"node '{value.entity[0]}' inflow (alternative '{value.alternative}') is keyed by period "
            f"({reason}" + (f"; first-level keys: {shown}" if names else "") + ")")
    if problems:
        errors.append(
            "\n".join(problems)
            + "\ninflow is a constant or a time series and cannot be period-based; to vary demand by period use "
              "annual_flow (constant or period) with an inflow_method that scales to it (scale_to_annual_flow, "
              "scale_in_proportion, scale_to_annual_and_peak_flow).")
    if errors:
        raise FlexToolConfigError("\n".join(errors))


# ---------------------------------------------------------------------------
# Time-series keys that are not time steps of any timeline (#205)


def value_levels(keys: KeyList) -> list[tuple[str, list[str]]]:
    """``[(index_name, keys), ...]`` per level of a map (outer to inner); the keys of a level are those of all its
    branches, each once."""
    return [(level.label, level_keys(keys, depth)) for depth, level in enumerate(keys.levels)]


def _nothing_to_report(levels: list[tuple[str, list[str]]], periods: set[str], timesteps: set[str]) -> bool:
    """Whether every branch hangs under a period of the scenario and every key of the last level is a time step: such a
    map is not classified."""
    return all(periods.issuperset(keys) for _, keys in levels[:-1]) and timesteps.issuperset(levels[-1][1])


_DIGIT = re.compile(r"\d")


def _key_form(key: str) -> str:
    """The form of a map key: lower case, each digit as ``#`` (``t0099`` and ``T0001`` are ``t####``)."""
    return _DIGIT.sub("#", key.lower())


class _StepForms:
    """The forms (:func:`_key_form`) of time steps, built on the first lookup (only a value with keys that are
    neither periods nor time steps needs them).  ``sources``: callables returning iterables of time steps."""

    def __init__(self, *sources) -> None:
        self._sources = sources
        self._forms: set[str] | None = None

    def __contains__(self, form: str) -> bool:
        if self._forms is None:
            self._forms = {_key_form(t) for source in self._sources for t in source()}
        return form in self._forms


def _looks_like_time_keys(keys, step_forms) -> bool:
    """Whether keys that are no time step still look like time steps: a date-time stamp, or a key of the form
    (:func:`_key_form`) of a time step (``t0099`` past the end of ``t0001..t0072``, ``T0001`` in another case).
    Keys that do not (``p2050``, ``p_none``) are period keys that are no period: the period-key check reports
    them (:func:`validate_period_keys`), not the time-series check."""
    return any(_ISO_STAMP.match(k) or _key_form(k) in step_forms for k in keys)


def _time_levels(levels: list[tuple[str, list[str]]], allowed, periods: set[str],
                 timesteps: set[str], all_periods=None, time_like=None) -> list[int]:
    """The positions of the time levels in ``levels`` (:func:`value_levels`), classified as the readers do:
    by depth, label and the parameter's allowed shapes (``PARAM_ALLOWED_SHAPES``), then by the keys.

    - 3 levels: a stochastic map (branch, analysis time, time) by position; the branch level is never checked.
    - A level labelled ``period`` is not checked (:func:`validate_period_keys` does that), one labelled ``time`` / ``t`` is; another label is left to the
      shape checks (not checked), or says nothing where the parameter has none (*allowed* is None).
    - An unnamed level takes the allowed shapes' unique label at that depth and position; otherwise it is a period
      level when its keys hit the periods and no time step, or (``all_periods``, a callable giving the periods of
      the whole database) hit no time step but a period of another scenario: such an entity gets no value in this
      solve, as documented; or (``time_like``, a callable of the keys, given for a parameter the period-key check
      covers) hit neither and do not look like time steps (``p2050``, ``p_none``): a mistyped period map, which
      :func:`validate_period_keys` reports; else it is a time level.  On 2 levels an unnamed outer level that hits
      no period is not checked (a branch level of a 2-level stochastic profile).
    """
    from flextool.engine.input._param_shapes import (
        _FACET_SHAPES,
        _infer_silent_default_labels,
        axis_of_label,
        is_ladder_path,
    )

    depth = len(levels)
    if allowed and set(allowed) & _FACET_SHAPES and is_ladder_path(tuple(name for name, _keys in levels)):
        return []  # a tier ladder of a parameter that also takes time maps (a compliance fee): no time level
    if depth == 3:
        return [1, 2]
    if depth not in (1, 2):
        return []
    names = [name for name, _keys in levels]
    labels = _infer_silent_default_labels(names, allowed) if allowed else [axis_of_label(name) for name in names]
    out: list[int] = []
    for pos, (label, (_name, keys)) in enumerate(zip(labels, levels)):
        if label in ("time", "t"):
            out.append(pos)
        elif label is None:
            key_set = set(keys)
            hits_step = not key_set.isdisjoint(timesteps)
            hits_period = not key_set.isdisjoint(periods)
            if hits_period and not hits_step:
                continue
            if not hits_step and all_periods is not None and not key_set.isdisjoint(all_periods()):
                continue
            if depth == 1 and not hits_step and time_like is not None and not time_like(keys):
                continue
            if depth == 2 and pos == 0 and not hits_period and not hits_step:
                continue
            out.append(pos)
    if depth == 2 and len(out) == 2:
        # Both unnamed and both look like time: the outer one is the period level of a period x time map.
        out = [1]
    return out


def _span(steps: list[str]) -> str:
    return f"{steps[0]} .. {steps[-1]}" if steps else "no steps"


def _timelines_text(timelines: dict[str, list[str]]) -> str:
    items = list(timelines.items())
    if len(items) == 1:
        name, steps = items[0]
        return f"Timeline {name!r}: {len(steps)} steps, {_span(steps)}."
    shown = "; ".join(f"{name!r}: {len(steps)} steps, {_span(steps)}" for name, steps in items[:3])
    more = f"; and {len(items) - 3} more" if len(items) > 3 else ""
    return f"Timelines {shown}{more}."


_ISO_STAMP = re.compile(r"^(\d{4})-\d\d-\d\d[T ]")
#: The form in which a date-time key is read (``str()`` of spinedb-api's DateTime) and a Spine time series' stamps.
_FULL_STAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d$")


def _off_keys_hint(keys: list[str], lower_steps: dict[str, str], timelines: dict[str, list[str]],
                   time_series: bool = False) -> str:
    """Why the keys of a value may be off: a case-insensitive match (``did you mean``), date-time stamps of
    another year than the timelines', or date-time stamps on timelines whose steps are not.  *time_series*: the
    value is stored as a Spine time series (read as a map keyed by its stamps), which the hint says first.  Empty
    when none applies."""
    stored = " It is stored as a Spine time series, which FlexTool reads by its time stamps." if time_series else ""
    for k in keys:
        match = lower_steps.get(k.lower())
        if match is not None:
            return stored + f" Did you mean {match!r} (for {k!r})? Time step names are case sensitive."
    key_years = {m.group(1) for k in keys[:50] if (m := _ISO_STAMP.match(k))}
    if key_years:
        step_years = {m.group(1) for steps in timelines.values() for s in steps[:1] + steps[-1:]
                      if (m := _ISO_STAMP.match(s))}
        if step_years and key_years.isdisjoint(step_years):
            return stored + (f" Its stamps are of year {', '.join(sorted(key_years))}, the timelines' of "
                             f"{', '.join(sorted(step_years))}.")
        other_form = next((s for steps in timelines.values() for s in steps[:1]
                           if _ISO_STAMP.match(s) and not _FULL_STAMP.match(s)), None)
        if step_years and other_form is not None and all(_FULL_STAMP.match(k) for k in keys[:50]):
            return stored + (f" Its stamps are read as {keys[0]!r} and the timelines' steps are written as "
                             f"{other_form!r}: name the steps in the full form (seconds included).")
        if not step_years:
            return stored + (" Its keys are date-time stamps and the timelines' steps are not: name the time steps "
                             "by date and time (2050-01-01T00:00:00, ...), or store the value as a map keyed by the "
                             "time steps.")
    return stored


def validate_time_series_keys(data: InputData, facts: TimeFacts) -> None:
    """Stop the run on time-series keys that are not a time step of any timeline of the database (#205).

    The readers join a time series with the solve's time steps, so a key that is not a time step of a timeline is
    dropped without a word: hourly data on a 3 h timeline, a different year's stamps, a different case.  This check
    runs once per run (``input_derivation.run``) for every parameter of ``TIME_AGGREGATION`` (the complete
    time-series registry), on the map values (a Spine time series is read as one), against the steps of **all** the
    scenario's timelines (a database that keeps series for two timelines gives no noise):

    - some keys of a value are no time step of any timeline of the database → :class:`FlexToolConfigError`
      naming the entity, the parameter, the alternative, the number of such keys and the first 5 (input that
      matches nothing); keys that are time steps of another scenario's timeline are normal and not reported;
    - no time key of a value is on a timeline of the scenario → :class:`FlexToolConfigError` (every value of it
      would be dropped and the parameter would fall back to its default), naming the entity, the parameter, the
      alternative and the first keys (up to 5 values shown), with a case or year hint when one applies;
    - ... unless every key is a time step of a timeline that is not one of this scenario's (another alternative's
      ``timestep_duration``): plain data of another scenario, not used and not reported.

    The time levels are classified as the readers do (:func:`_time_levels`): a stochastic branch name or a period
    key is never checked; an unnamed level keyed by periods of another scenario is a period level (no value in
    this solve, as documented). An unnamed level of a parameter that also takes a period map, whose keys are neither
    periods nor time steps and do not look like time steps (``p2050``: :func:`_looks_like_time_keys`), is a period
    map with mistyped keys: :func:`validate_period_keys` stops the run on it.  Known limit: a period-level key
    that is not a period of the scenario is not reported here.

    ``data`` is the input with the storages as the engine models them (``_storage_step.with_storages``): a storage's
    series is a value of its node or its internal connection, in the storage's alternative.  The keys of a map
    are classified once for all values that share them.
    """
    from flextool.engine.input._param_shapes import PARAM_ALLOWED_SHAPES
    from flextool.engine.input._solve_step_aggregation import TIME_AGGREGATION

    periods, timesteps = facts.solve_periods, facts.timesteps
    if not timesteps:
        return
    # The timelines that are not this scenario's: (timeline, alternative, steps).
    own = {name: set(steps) for name, steps in facts.timelines.items()}
    others = [found for found in facts.database_timelines if own.get(found[0]) != found[2]]
    lower_steps: dict[str, str] | None = None

    def other_steps() -> set[str]:
        return set().union(*(steps for _, _, steps in others))

    def all_periods() -> set[str]:
        return periods | facts.database_periods

    # The forms of the time steps of every timeline of the database.
    step_forms = _StepForms(lambda: timesteps, other_steps)

    def time_like(keys) -> bool:
        return _looks_like_time_keys(keys, step_forms)

    levels_of: dict[int, list[tuple[str, list[str]]]] = {}     # none for a map with nothing to report

    def off_timeline(keys: KeyList, allowed, hand_off) -> tuple[list[str], list[str]]:
        """The time keys of a map, and those that are no time step of the scenario."""
        if id(keys) not in levels_of:
            levels = value_levels(keys)
            levels_of[id(keys)] = [] if _nothing_to_report(levels, periods, timesteps) else levels
        levels = levels_of[id(keys)]
        at = _time_levels(levels, allowed, periods, timesteps, all_periods, hand_off)
        found = list(dict.fromkeys(key for position in at for key in levels[position][1]))
        return found, [key for key in found if key not in timesteps]

    period_axis = _period_axis_params()
    errors: list[str] = []           # no key on a timeline of the scenario
    partial_errors: list[str] = []   # some keys on no timeline of the database
    other: set[str] | None = None    # the time steps of the database's other timelines, read when needed
    for (cls, par) in TIME_AGGREGATION:
        allowed = PARAM_ALLOWED_SHAPES.get((cls, par))
        hand_off = time_like if (cls, par) in period_axis else None
        table = data.values(cls, par)
        seen: dict[int, tuple[list[str], list[str]]] = {}
        for row in range(table.height):
            key_list = table.keys_of(row)
            if key_list is None or key_list.form != "map":
                continue
            if id(key_list) not in seen:
                seen[id(key_list)] = off_timeline(key_list, allowed, hand_off)
            keys, off = seen[id(key_list)]
            if not off:
                continue
            value = table.row(row)
            where = f"{cls} {'/'.join(value.entity)!r} parameter {par!r} (alternative {value.alternative!r})"
            if len(off) == len(keys):
                first = ", ".join(keys[:3]) + (" ..." if len(keys) > 3 else "")
                if other_steps().issuperset(keys):
                    continue    # data of another scenario's timeline
                if lower_steps is None:
                    lower_steps = {}
                    for s in timesteps:
                        lower_steps.setdefault(s.lower(), s)
                errors.append(
                    f"{where}: none of its {len(keys)} time keys ({first}) is a time step of a timeline."
                    + _off_keys_hint(keys, lower_steps, facts.timelines, value.origin == TIME_SERIES))
                continue
            if other is None:
                other = other_steps()
            unmatched = [k for k in off if k not in other]
            if unmatched:
                first = ", ".join(unmatched[:5]) + (f" and {len(unmatched) - 5} more" if len(unmatched) > 5 else "")
                verb = "is not a time step" if len(unmatched) == 1 else "are not time steps"
                partial_errors.append(f"{where}: {len(unmatched)} of its {len(keys)} time keys {verb} of any timeline "
                                      f"({first}).")
    blocks: list[str] = []
    timeline_list = ", ".join(f"{name}: {_span(steps)}" for name, steps in list(facts.timelines.items())[:3])
    if errors:
        more = f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""
        blocks.append(
            "Time series with no key on a timeline: " + " ".join(errors[:5]) + more
            + f" (timelines {timeline_list}). Rename the keys to time steps of a timeline, or remove the value.")
    if partial_errors:
        more = f" (+{len(partial_errors) - 5} more)" if len(partial_errors) > 5 else ""
        blocks.append(
            "Time series with keys that are not time steps: " + " ".join(partial_errors[:5]) + more
            + f" {_timelines_text(facts.timelines)} Rename the keys to time steps of a timeline, or remove them.")
    if blocks:
        raise FlexToolConfigError("\n".join(blocks))
