"""Time checks: timelines without ``timestep_duration``, ``inflow`` keyed by period, and time-series keys that are
not time steps of any timeline (#205).

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import functools
import json
import re

import spinedb_api as api

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool import run_warnings
from flextool.spinedb_backend._backend import decode_value
from flextool.input_derivation._validators._common import _RowsView, _first_bad, _parsed_then_evict, _pv_rows, _where
from flextool.input_derivation._validators._time_facts import (
    DatabaseTimeFacts,
    _period_and_timestep_names,
    _period_axis_params,
    _scenario_periods,
    _scenario_time_vocab,
    _used_solves,
)


def validate_timeline_timestep_duration(db) -> None:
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

    ``db`` is the scenario-filtered ``SpineDBBackend`` (its bulk value index, ``input_derivation.run``) or
    DatabaseMapping.  All the offenders go into one error.
    """
    from flextool.engine.input._timeline_rules import solve_period_timesets, time_structure_from_backend

    timelines = [ent["entity_byname"][0]
                 for ent in db.find_entities(entity_class_name="timeline")]
    if not timelines:
        return
    timeline_of: dict[str, str] = {}
    for pv in _pv_rows(db, "timeset", "timeline"):
        if pv["type"] is not None:
            timeline_of[pv["entity_byname"][0]] = str(pv["parsed_value"])
    sole = timelines[0] if len(timelines) == 1 else None
    structure = time_structure_from_backend(_RowsView(db))
    # used timeline -> (timeset, solve) that first names it (None: the unresolved-solve fallback)
    used: dict[str, tuple[str, str] | None] = {}
    unresolved = False
    solves = _used_solves(structure)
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
    durations: dict[str, list] = {}
    for pv in _pv_rows(db, "timeline", "timestep_duration"):
        if pv["type"] is None or pv["entity_byname"][0] not in used:
            continue
        durations.setdefault(pv["entity_byname"][0], []).append(pv)

    def why(timeline: str) -> str:
        via = used[timeline]
        return f" (timeset '{via[0]}' of solve '{via[1]}')" if via else ""

    missing = [t for t in timelines if t in used and t not in durations]
    errors: list[str] = []
    if missing:
        errors.append(
            "timeline 'timestep_duration' is not set for: "
            + ", ".join(f"{t}{why(t)}" for t in sorted(missing))
            + ".  Every timeline a solve uses needs a Map(timestep -> duration_in_hours); "
              "without it all time-weighted quantities collapse to zero.")
    for timeline in sorted(durations):
        for pv in durations[timeline]:
            hit = _first_bad(_parsed_then_evict(pv), lambda v: not v > 0.0)
            if hit is not None:
                errors.append(
                    f"timeline '{timeline}'{why(timeline)} timestep_duration = {hit[1]:g} "
                    f"{_where(pv['alternative_name'], hit[0])}: a time step must last more than 0 hours (a step "
                    "of 0 h or less weighs its flows, costs and balances by 0 or less).")
    if errors:
        raise FlexToolConfigError("\n".join(errors))


def _keys_all_periods(indexes, periods: set[str], timesteps: set[str]) -> bool:
    """True when ``indexes`` is non-empty, every key is a period name and none is a timestep name.  Stops at the
    first key that is not a period or is a timestep, so a time series exits at its first key."""
    if len(indexes) == 0:
        return False
    for key in indexes:
        name = str(key)
        if name not in periods or name in timesteps:
            return False
    return True


def validate_node_inflow_not_period(src, vocab: tuple[set[str], dict[str, list[str]]] | None = None) -> None:
    """Raise FlexToolConfigError when a node's ``inflow`` is keyed by period.

    ``inflow`` is a constant, a time series (1-D map over time) or a stochastic 3-D map (branch, analysis time,
    time); it cannot be period-based (docs/reference/entities_and_time.md, 'Timesteps and periods').  A period-keyed value is not
    read by any path: before this check it silently became inflow 0.  Flagged:
      * a 1-D map with index_name 'period';
      * a 1-D map with another index_name whose keys are all period names and none a timestep name.
    A 2-D map (a period x time map is the usual intent) is refused before, by :func:`validate_value_types` (the
    schema has no rank-2 inflow).

    Period names: the keys of every ``solve.period_timeset``, the entries of the 1-D period arrays of a solve
    (``realized_periods``, ``invest_periods``, ``realized_invest_periods``, ``plans_to_lower_solve_periods``) and the index
    keys at every level of their Map variants (never Map values: nested-investment variants map period to a Map).
    Timestep names: the keys of every ``timeline.timestep_duration``.  Both sets are built first (only when some
    inflow is a map), then each map is classified right after its one decode (:func:`decode_value`, nothing cached
    on the item): the stored rank comes with the decode, only rank-1 maps are built, and only the first 3 keys of an
    offending map are kept.

    ``src`` is the ``SpineDBBackend`` of ``input_derivation.run`` (or a scenario-filtered ``DatabaseMapping``);
    ``vocab`` the ``(periods, timelines)`` of :func:`_scenario_time_vocab`, shared with
    :func:`validate_time_series_keys` (built here when not given).
    """
    inflow_maps = [pv for pv in _pv_rows(src, "node", "inflow") if pv["type"] == "map"]
    if not inflow_maps:
        return
    if vocab is None:
        periods, timesteps = _period_and_timestep_names(src)
    else:
        periods = vocab[0]
        timesteps = {step for steps in vocab[1].values() for step in steps}

    problems: list[str] = []
    for pv in inflow_maps:
        value, rank = decode_value(pv["value"], pv["type"], map_ranks=(1,))
        if rank != 1:
            continue
        indexes = value.indexes
        if value.index_name == "period":
            reason = "index_name 'period'"
        elif _keys_all_periods(indexes, periods, timesteps):
            reason = "all map keys are period names"
        else:
            continue
        shown = ", ".join(str(k) for k in indexes[:3]) + (", ..." if len(indexes) > 3 else "")
        problems.append(
            f"node '{pv['entity_byname'][0]}' inflow (alternative '{pv['alternative_name']}') is keyed by period "
            f"({reason}" + (f"; first-level keys: {shown}" if len(indexes) else "") + ")")
    if problems:
        raise FlexToolConfigError(
            "\n".join(problems)
            + "\ninflow is a constant or a time series and cannot be period-based; to vary demand by period use "
              "annual_flow (constant or period) with an inflow_method that scales to it (scale_to_annual_flow, "
              "scale_in_proportion, scale_to_annual_and_peak_flow).")


# ---------------------------------------------------------------------------
# Time-series keys that are not time steps of any timeline (#205)

# The start of a nested value in a Map's database JSON, and the label of a level.
_RAW_NESTED_START = re.compile(rb'\{\s*"type"')
_RAW_LABEL = re.compile(rb'"index_name"\s*:\s*"([^"]*)"')
# The quoted strings of a Map's database JSON that are not keys.
_RAW_STRUCTURE = frozenset((b"type", b"map", b"index_type", b"str", b"date_time", b"duration", b"index_name",
                            b"data", b"rank"))
# Database JSON whose keys the fast path cannot see: an escape (the quotes no longer pair), a float index (unquoted
# keys; any ``float`` in the text takes the parse, one scan), a dict-form ``data``.  (A date_time or duration index
# has quoted keys: a non-canonical stamp is not a time step's bytes, so it takes the parse.  A Spine time series is
# read as a map keyed by its stamps: ``spinedb_backend._time_series_maps``.)
_RAW_SLOW_MARKERS = (b"\\", b"float", b'"data": {', b'"data":{')


class _DatabaseTimeVocab:
    """The periods and timelines of the **whole** database (every alternative, so every scenario), read on first
    use only (a run whose values all classify on the scenario's own vocabulary never opens it).

    :func:`validate_time_series_keys` uses it for two cases that are plain data of another scenario, not errors:
    an unnamed map level keyed by periods of another scenario (a period level: that entity gets no value in this
    solve, docs/reference/entities_and_time.md), and a series keyed on the steps of a timeline that is not one of
    this scenario's.  ``src`` is the scenario-filtered ``SpineDBBackend``; any other ``src`` (or a backend without
    a scenario) is taken as the whole database already.  ``whole`` (:func:`database_time_facts`, read by
    ``input_derivation.run`` before the scenario filter) gives the whole database's facts without a second open.
    """

    def __init__(self, src, periods: set[str], timelines: dict[str, list[str]],
                 whole: "DatabaseTimeFacts | None" = None) -> None:
        self._src = src
        self._loaded = False
        self.periods: set[str] = set(periods)
        # (timeline, alternative, steps) of the timestep_duration values that are not this scenario's timelines
        self.other_timelines: list[tuple[str, str, frozenset[str]]] = []
        self._own = {name: frozenset(steps) for name, steps in timelines.items()}
        if whole is not None:
            # Read by ``input_derivation.run`` before the scenario filter: nothing to open.
            self._loaded = True
            self.periods |= whole.periods
            self.other_timelines = [(name, alt, steps) for name, alt, steps in whole.timelines
                                    if self._own.get(name) != steps]

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        url = getattr(self._src, "db_url", None)
        if not url or not getattr(self._src, "scenario_name", None):
            return
        from flextool.spinedb_backend._time_series_maps import read_time_series_as_maps
        from flextool.update_flextool.db_handle import open_database_mapping

        with open_database_mapping(url) as db:
            read_time_series_as_maps(db)
            self.periods |= _scenario_periods(db)
            for pv in _pv_rows(db, "timeline", "timestep_duration"):
                if pv["type"] != "map":
                    continue
                name = pv["entity_byname"][0]
                steps = frozenset(str(k) for k in pv["parsed_value"].indexes)
                if self._own.get(name) != steps:
                    self.other_timelines.append((name, pv["alternative_name"], steps))

    def all_periods(self) -> set[str]:
        self._load()
        return self.periods

    def other_timelines_holding(self, keys) -> list[tuple[str, str]] | None:
        """``[(timeline, alternative), ...]`` of the timelines outside this scenario whose steps together hold
        every key of ``keys``; None when some key is a step of none of them."""
        self._load()
        left = set(keys)
        found: list[tuple[str, str]] = []
        for name, alt, steps in self.other_timelines:
            if not left.isdisjoint(steps):
                found.append((name, alt))
                left -= steps
                if not left:
                    return found
        return None


def _raw_keys_on_timeline(raw: bytes, periods_b: frozenset[bytes], base_b: frozenset[bytes],
                          unions: dict[frozenset[bytes], frozenset[bytes]]) -> bool:
    """Fast path of :func:`validate_time_series_keys`: True when the database JSON of a str-indexed Map shows,
    without parsing it, that no time key can be off the timeline: every quoted string is a time step, a word of the
    JSON structure, a level label, or a period name that keys a nested map (the period level of a period x time
    map).  A C-speed split and set comparison (the quoted strings are every other piece between quotes); False
    means "parse and classify" (not that a key is off).  An escape, a float index, a dict-form ``data``, a string
    value or a time series inside the value always takes the parse.  Known limit: a time key that is one of those
    words or a period name of the map's period level is not reported.

    ``base_b`` is the time steps, the structure words and the usual labels (built once per check); ``unions``
    caches ``base_b`` plus the other words of a value (its period keys, another label), so the values of the same
    periods share one set."""
    for marker in _RAW_SLOW_MARKERS:
        if marker in raw:
            return False
    quoted = raw.split(b'"')[1::2]
    extra: set[bytes] = set()
    # The keys of the nested maps: the last key before each nested value (few, one per period).
    for match in _RAW_NESTED_START.finditer(raw):
        pos = match.start()
        open_at = raw.rfind(b'["', 0, pos)
        close_at = raw.find(b'"', open_at + 2, pos)
        if open_at < 0 or close_at < 0:
            return False
        key = raw[open_at + 2:close_at]
        if key not in periods_b:
            return False
        extra.add(key)
    extra.difference_update(base_b)
    if not extra:
        allowed = base_b
    else:
        frozen = frozenset(extra)
        allowed = unions.get(frozen)
        if allowed is None:
            allowed = unions[frozen] = base_b | frozen
    if allowed.issuperset(quoted):
        return True
    # A level label other than time / period / t (rare): read the labels only now and try again.
    labels = set(_RAW_LABEL.findall(raw)).difference(allowed)
    return bool(labels) and allowed.union(labels).issuperset(quoted)


@functools.lru_cache(maxsize=65536)
def _index_key_str(key: str, index_type: str) -> str:
    """A Map key as the reader sees it: ``str()`` of the parsed index (spinedb_api parses a ``date_time`` or
    ``duration`` key, so ``2050-01-01 00:00:00`` and ``2050-01-01T00:00`` read as ``2050-01-01T00:00:00``)."""
    try:
        if index_type == "date_time":
            return str(api.DateTime(key))
        if index_type == "duration":
            return str(api.Duration(key))
    except Exception:  # noqa: BLE001 - a key spinedb_api cannot parse is compared as written
        return str(key)
    return str(key)


def _value_levels(value) -> list[tuple[str | None, list]]:
    """``[(index_name, keys), ...]`` per level of a parsed database JSON value (outer to inner): the depth and the
    labels follow the first entry of each level, as the reader's ``_discover_index_cols`` does, and the keys of a
    level are those of all its maps.  Keys are stringified as the reader does (``str()`` of the parsed index:
    :func:`_index_key_str`).  (A Spine time series is read as a map: ``spinedb_backend._time_series_maps``.)"""
    levels: list[tuple[str | None, list]] = []
    current = [value]
    while current:
        first = current[0]
        if not isinstance(first, dict) or "data" not in first:
            break
        keys: list = []
        children: list = []
        for m in current:
            if not isinstance(m, dict):
                continue
            index_type = m.get("index_type")
            parse = index_type in ("date_time", "duration")
            data = m.get("data")
            entries = data.items() if isinstance(data, dict) else data or []
            for entry in entries:
                k, v = entry[0], entry[1]
                keys.append(_index_key_str(str(k), index_type) if parse else str(k))
                if isinstance(v, dict) and v.get("type") == "map":
                    children.append(v)
        levels.append((first.get("index_name"), keys))
        current = children
    return levels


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


def _time_levels(levels: list[tuple[str | None, list]], allowed, periods: set[str],
                 timesteps: set[str], all_periods=None, time_like=None) -> list[int]:
    """The positions of the time levels in ``levels`` (:func:`_value_levels`), classified as the readers do:
    by depth, label and the parameter's allowed shapes (``PARAM_ALLOWED_SHAPES``), then by the keys.

    - 3 levels: a stochastic map (branch, analysis time, time) by position; the branch level is never checked.
    - A level labelled ``period`` is not checked, one labelled ``time`` / ``t`` is; another label is left to the
      shape checks (not checked).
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
        _normalise_label,
        is_ladder_path,
    )

    depth = len(levels)
    if allowed and set(allowed) & _FACET_SHAPES and is_ladder_path(tuple(name for name, _keys in levels)):
        return []  # a tier ladder of a parameter that also takes time maps (a compliance fee): no time level
    if depth == 3:
        return [1, 2]
    if depth not in (1, 2):
        return []
    labels = [_normalise_label(name) for name, _keys in levels]
    if allowed:
        labels = _infer_silent_default_labels(labels, allowed)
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


def validate_time_series_keys(src, vocab: tuple[set[str], dict[str, list[str]]] | None = None,
                              whole: "DatabaseTimeFacts | None" = None) -> None:
    """Warn about time-series keys that are not a time step of any timeline; error when none of a value's are (#205).

    The readers join a time series with the solve's time steps, so a key that is not a time step of a timeline is
    dropped without a word: hourly data on a 3 h timeline, a different year's stamps, a different case.  This check
    runs once per run (``input_derivation.run``) for every parameter of ``TIME_AGGREGATION`` (the complete
    time-series registry), on the Map values (a Spine time series is no parameter's type: ``validate_value_types``
    refuses it first), against the steps of **all** the scenario's timelines (a database that keeps series for two
    timelines gives no noise):

    - some keys of a value are off → one coded warning (W-0309) per (class, parameter) naming the entities; the
      number of off keys and the first 5 go to its debug details;
    - no time key of a value is on a timeline → :class:`FlexToolConfigError` (every value of it would be dropped
      and the parameter would fall back to its default), naming the entity, the parameter, the alternative and the
      first keys (up to 5 values shown), with a case or year hint when one applies;
    - ... unless every key is a time step of a timeline that is not one of this scenario's (another alternative's
      ``timestep_duration``): plain data of another scenario → a warning (W-0308; the value is not used).

    The time levels are classified as the readers do (:func:`_time_levels`): a stochastic branch name or a period
    key is never checked; an unnamed level keyed by periods of another scenario is a period level (no value in
    this solve, as documented). Date-time and duration keys are compared as the reader parses them
    (:func:`_index_key_str`). An unnamed level of a parameter that also takes a period map, whose keys are neither
    periods nor time steps and do not look like time steps (``p2050``: :func:`_looks_like_time_keys`), is a period
    map with mistyped keys: :func:`validate_period_keys` stops the run on it.  Known limit: a period-level key
    that is not a period of the scenario is not reported here.

    Performance: a str-indexed Map is first read as raw database JSON (:func:`_raw_keys_on_timeline`, a C-speed
    regex and set comparison); only a value with a key that is not a period or a time step is parsed. Each
    distinct raw value is checked once (copies of one profile on many entities cost a dict lookup); the cache
    holds the database mapping's own bytes, so it adds no copy of them. The whole database's periods and timelines
    are read only when a value needs them (:class:`_DatabaseTimeVocab`).

    ``vocab`` is the ``(periods, timelines)`` of :func:`_scenario_time_vocab` (built here when not given);
    ``whole`` the whole database's facts (:func:`database_time_facts`), when the caller read them.
    """
    from flextool.engine.input._param_shapes import PARAM_ALLOWED_SHAPES
    from flextool.engine.input._solve_step_aggregation import TIME_AGGREGATION
    from flextool.spinedb_backend._time_series_maps import stored_as_time_series

    periods, timelines = vocab if vocab is not None else _scenario_time_vocab(src)
    timesteps: set[str] = set()
    for steps in timelines.values():
        timesteps.update(steps)
    if not timesteps:
        return
    periods_b = frozenset(p.encode() for p in periods)
    base_b = frozenset(t.encode() for t in timesteps) | _RAW_STRUCTURE | {b"time", b"period", b"t"}
    unions: dict[frozenset[bytes], frozenset[bytes]] = {}
    database = _DatabaseTimeVocab(src, periods, timelines, whole)
    lower_steps: dict[str, str] | None = None
    # raw value -> True (fast path: nothing off), or per allowed shapes -> the value's time keys (in order)
    fast_seen: dict[bytes, bool] = {}
    keys_seen: dict[tuple[bytes, frozenset | None], dict[str, None]] = {}

    def other_steps():
        database.all_periods()  # loads the other timelines
        return (t for _name, _alt, steps in database.other_timelines for t in steps)

    # The forms of the time steps of every timeline of the database.
    step_forms = _StepForms(lambda: timesteps, other_steps)

    def time_like(keys) -> bool:
        return _looks_like_time_keys(keys, step_forms)

    period_axis = _period_axis_params()
    errors: list[str] = []
    other_timeline_warnings: list[tuple[str, str, str]] = []  # (parameter, entity, details): W-0308
    warnings: list[tuple[str, list[str], str]] = []           # (parameter, entities, details): W-0309
    for (cls, par) in TIME_AGGREGATION:
        allowed = PARAM_ALLOWED_SHAPES.get((cls, par))
        allowed_key = frozenset(allowed) if allowed else None
        hand_off = time_like if (cls, par) in period_axis else None
        off_entities: list[str] = []
        all_keys: dict[str, None] = {}
        off_keys: dict[str, None] = {}
        for pv in _pv_rows(src, cls, par):
            if pv["type"] != "map":
                continue
            raw = pv["value"]
            if isinstance(raw, str):
                raw = raw.encode()
            fast = fast_seen.get(raw)
            if fast is None:
                fast = fast_seen[raw] = _raw_keys_on_timeline(raw, periods_b, base_b, unions)
            if fast:
                continue
            keys = keys_seen.get((raw, allowed_key))
            if keys is None:
                levels = _value_levels(json.loads(raw))
                keys = {}
                for pos in _time_levels(levels, allowed, periods, timesteps, database.all_periods, hand_off):
                    keys.update(dict.fromkeys(levels[pos][1]))
                keys_seen[(raw, allowed_key)] = keys
            if not keys:
                continue
            off = [k for k in keys if k not in timesteps]
            if not off:
                continue
            entity = "/".join(str(b) for b in pv["entity_byname"])
            where = f"{cls} {entity!r} parameter {par!r} (alternative {pv['alternative_name']!r})"
            if len(off) == len(keys):
                first = ", ".join(list(keys)[:3]) + (" ..." if len(keys) > 3 else "")
                others = database.other_timelines_holding(keys)
                if others is not None:
                    names = ", ".join(f"{name!r} (alternative {alt!r})" for name, alt in others[:2])
                    other_timeline_warnings.append(
                        (f"{cls}.{par}", entity, f"alternative {pv['alternative_name']!r}: keys ({first}) are time "
                         f"steps of timeline {names}, not a timeline of this scenario"))
                    continue
                if lower_steps is None:
                    lower_steps = {}
                    for s in timesteps:
                        lower_steps.setdefault(s.lower(), s)
                errors.append(
                    f"{where}: none of its {len(keys)} time keys ({first}) is a time step of a timeline."
                    + _off_keys_hint(list(keys), lower_steps, timelines, stored_as_time_series(src, pv["id"])))
                continue
            off_entities.append(entity)
            all_keys.update(keys)
            off_keys.update(dict.fromkeys(off))
        if off_entities:
            first = list(off_keys)[:5]
            rest = len(off_keys) - len(first)
            shown = ", ".join(first) + (f" and {rest} more" if rest else "")
            warnings.append(
                (f"{cls}.{par}", off_entities,
                 f"{len(off_keys)} of {len(all_keys)} distinct time keys are not time steps of any timeline "
                 f"({shown}). {_timelines_text(timelines)}"))
    if errors:
        more = f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""
        timeline_list = ", ".join(f"{name}: {_span(steps)}" for name, steps in list(timelines.items())[:3])
        raise FlexToolConfigError(
            "Time series with no key on a timeline: " + " ".join(errors[:5]) + more
            + f" (timelines {timeline_list}). Rename the keys to time steps of a timeline, or remove the value.")
    for parameter, entity, details in other_timeline_warnings:
        run_warnings.warn("W-0308", entity, parameter=parameter, details={entity: details})
    for parameter, entities, details in warnings:
        run_warnings.warn_grouped("W-0309", entities, parameter=parameter, details=f"{parameter}: {details}")


# A nested level in a Map's database JSON (a map value inside the outer map's data).
_RAW_NESTED_LEVEL = re.compile(rb'"type"\s*:\s*"map"')
