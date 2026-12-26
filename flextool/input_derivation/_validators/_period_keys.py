"""Map keys of period-axis parameters that are not periods (items 46 / 65), the profile period maps the model
cannot read (items 73, 223) and the per-period price ladders and CO2 totals without a period of the solves that run.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import difflib
import json
import re

from flextool.engine.input._param_shapes import PARAM_ALLOWED_SHAPES, Shape
from flextool.engine.input._solve_step_aggregation import TIME_AGGREGATION
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._co2_methods import CO2_MAX_CUMULATIVE_METHODS
from flextool import run_warnings
from flextool.spinedb_backend._storage_view_mapping import is_projected
from flextool.spinedb_backend._time_series_maps import stored_as_time_series
from flextool.input_derivation._validators._common import _pv_rows, _str_values
from flextool.input_derivation._validators._time_facts import (
    DatabaseTimeFacts,
    _branch_periods,
    _period_axis_params,
    _period_universe,
    _scenario_time_vocab,
    _used_solve_periods,
)
from flextool.input_derivation._validators._time import _RAW_NESTED_LEVEL, _StepForms, _looks_like_time_keys, _value_levels


# ---- period keys (items 46 / 65) ------------------------------------------


# The first key of a Map's database JSON (the outermost level's: nested levels sit inside its data).
_RAW_FIRST_KEY = re.compile(rb'"data"\s*:\s*\[\s*\[\s*"([^"\\]*)"')
_DIGIT_RUN = re.compile(r"\d+")
#: The keys of the innermost level of a tier ladder (tier → {price, quantity}).
_FACETS = frozenset(("price", "quantity"))


def _digit_run(key: str) -> str:
    """The longest run of digits in ``key`` ('' when none): '2030' of 'p2030x', '2020' of '2020.0'."""
    runs = _DIGIT_RUN.findall(key)
    return max(runs, key=len) if runs else ""


def _period_suggestions(key: str, missing: list[str], rest: list[str], branch: list[str] = ()) -> list[str]:
    """Periods ``key`` was probably meant to be: first among the scenario periods the map misses (``missing``),
    then among the other periods (``rest``), then among the stochastic branch periods (``branch``); by the same
    longest digit run, else by spelling (``difflib.get_close_matches``, cutoff 0.6).  Up to 3."""
    run = _digit_run(key)
    if run:
        for pool in (missing, rest, branch):
            hits = [p for p in pool if _digit_run(p) == run]
            if hits:
                return hits[:3]
    for pool in (missing, rest, branch):
        hits = difflib.get_close_matches(key, pool, n=3, cutoff=0.6)
        if hits:
            return hits
    return []


def _did_you_mean(bad: list[str], keys: list[str], scenario_periods: set[str], universe: set[str],
                  branch: set[str] = frozenset()) -> str:
    """`` Did you mean 'p2020'?`` for the shown offending keys (empty when no period is close).  The candidates
    are the scenario periods the map misses, then the other periods of ``universe`` (no branch periods), then the
    branch periods ``branch``; a period the map already has is never suggested."""
    missing = sorted(scenario_periods.difference(keys))
    rest = sorted(universe.difference(missing).difference(keys))
    branch_rest = sorted(set(branch).difference(keys))
    parts: list[str] = []
    for key in bad:
        hits = _period_suggestions(key, missing, rest, branch_rest)
        if not hits:
            continue
        text = repr(hits[0]) if len(hits) == 1 else "one of " + ", ".join(repr(h) for h in hits)
        parts.append(text if len(bad) == 1 else f"{text} (for {key!r})")
    return f" Did you mean {', '.join(parts)}?" if parts else ""


def _shown(keys: list[str]) -> str:
    return ", ".join(repr(k) for k in keys[:3]) + (", …" if len(keys) > 3 else "")


def _period_key_finding(raw: bytes, takes_time: bool, universe: set[str],
                        timesteps: frozenset[str] | set[str], timesteps_b: frozenset[bytes], step_forms=None,
                        ladder: bool = False, period_time: bool = False):
    """``(code, level keys, offending keys)`` of one Map value of a period-axis parameter, or None when its keys
    are fine (or not period keys; rank 3 and deeper are not checked, except the period level of a per-period
    ladder: ``ladder``, a parameter that takes period → tier → {price, quantity}, whose rank-3 value has its
    outer level, unnamed or named ``period``, checked as periods; its rank-2 value, when the parameter takes no time
    map or the outer level is named ``tier``, is tier → {price, quantity} and has no period level).  ``period_time``:
    the parameter takes a period x time map (``Shape.MAP_PERIOD_TIME``), so the unnamed outer level of a rank-2
    value is its period level (the readers take it so) and every key of it is checked, also when none is a period
    (unless the inner level is a {price, quantity} facet level: a fee ladder).  A value of a time-capable parameter whose
    first key is a time step is a time series: it is never parsed (one regex on the database JSON).  Codes:
    ``unknown`` (keys that are no period), ``time`` (a time-step key on a parameter that cannot vary over time; a
    key that is also a period of the database is a period, #76), ``number`` (numeric keys), ``nothing`` (a silent
    map of a time-capable parameter whose keys are neither periods nor time steps but look like time steps,
    :func:`_looks_like_time_keys` against ``step_forms``; keys that do not are ``unknown``).  See
    :func:`validate_period_keys`."""
    from flextool.engine.input._param_shapes import _normalise_label

    if takes_time:
        first = _RAW_FIRST_KEY.search(raw)
        if first is not None and first.group(1) in timesteps_b:
            return None  # a time series (its off-timeline keys are validate_time_series_keys')
    value = json.loads(raw)
    if not isinstance(value, dict):
        return None
    levels = _value_levels(value)
    rank = len(levels)
    if rank not in (1, 2) and not (ladder and rank == 3):
        return None
    label = _normalise_label(levels[0][0])
    if ladder and rank == 2 and (not takes_time or label == "tier"):
        # tier → {price, quantity}: no period level (a parameter that also takes a period + time map has its ladder
        # named by the tier level, ``is_ladder_path``; a misnamed level is the shape reader's error)
        return None
    keys = list(dict.fromkeys(levels[0][1]))
    if not keys:
        return None
    if value.get("index_type") == "float":
        return ("number", keys, keys)

    def unknown():
        bad = [k for k in keys if k not in universe]
        return ("unknown", keys, bad) if bad else None

    if label == "period" or (rank == 3 and label is None):
        return unknown()
    if rank == 3:
        return None
    if rank == 2:
        # The outer level of a period x time map: for a parameter that takes one, the readers take an unnamed outer
        # level for the period level whatever its keys (keys that are no period are dropped); otherwise a silent
        # outer level reads as period when its keys hit periods and no time step (else it is a branch or time
        # level, not checked).
        if label is None and takes_time:
            if period_time and not set(levels[1][1]) <= _FACETS:
                return unknown()
            if not universe.isdisjoint(keys) and timesteps.isdisjoint(keys):
                return unknown()
        return None
    if label in ("time", "t"):
        return None if takes_time else ("time", keys, keys)
    if label is not None:
        return None
    if takes_time:
        if any(k in timesteps for k in keys):
            return None
    else:
        steps = [k for k in keys if k in timesteps and k not in universe]
        if steps:
            return ("time", keys, steps)
    if takes_time and universe.isdisjoint(keys) and _looks_like_time_keys(keys, step_forms or ()):
        return ("nothing", keys, keys)
    return unknown()


def _profile_period_finding(raw: bytes, universe: set[str], universe_b: tuple[bytes, ...],
                            timesteps: frozenset[str] | set[str], solve_periods: set[str]):
    """``(code, keys)`` or None for one Map value of ``profile.profile`` (items 73, 223).

    A profile map without an index name (Spine's ``x``) on its outer level is read by its keys
    (``_profiles._silent_map_tier``): a 1-D map is a period map when its keys are periods and a time series when
    they are time steps; a 2-D map is a period x time map when its outer keys are periods (else it would be read
    as a stochastic map, which has three levels, and give 0).  Codes:

    * ``both``: the (outer) keys match periods and time steps of the model (or one key is both, a period named
      like a time step) — there is no right reading;
    * ``time``: the outer keys of a 2-D map are time steps (none a period);
    * ``unknown``: the outer keys of a 2-D map are neither periods nor time steps (the keys are returned);
    * ``inner_period``: the inner level of a period x time map (outer level labelled ``period`` or read as periods)
      has no index name and its keys are periods, none a time step (the keys that are periods are returned);
    * ``missing``: a period map (labelled ``period``, the outer level of a period x time map labelled ``period``
      or without a label, or a silent 1-D map read as periods) without a value for some of ``solve_periods``;
      the profile is 0 in those periods.

    A value naming no period of ``universe`` (``universe_b``: their quoted JSON forms) and without a nested level
    is a time series or a 1-D map of keys that are no period (:func:`_period_key_finding` reports those) and is
    not parsed.  Rank 3 and deeper (stochastic maps) are not checked."""
    from flextool.engine.input._param_shapes import _normalise_label

    if not any(name in raw for name in universe_b) and _RAW_NESTED_LEVEL.search(raw) is None:
        return None
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("index_type") == "float":
        return None
    levels = _value_levels(value)
    if len(levels) not in (1, 2):
        return None
    label = _normalise_label(levels[0][0])
    keys = set(levels[0][1])
    if not keys:
        return None
    if label is None:
        hits_periods = not keys.isdisjoint(universe)
        hits_steps = not keys.isdisjoint(timesteps)
        if hits_periods and hits_steps:
            return ("both", sorted(keys & universe) + sorted((keys & set(timesteps)) - universe))
        if len(levels) == 2 and not hits_periods:
            return ("time", sorted(keys & set(timesteps))) if hits_steps else ("unknown", list(dict.fromkeys(
                levels[0][1])))
        if not hits_periods:
            return None
    elif label != "period":
        return None
    if len(levels) == 2 and _normalise_label(levels[1][0]) is None:
        # The inner level of a period x time map without an index name is read as the time step (whatever the
        # outer level's label).  Inner keys that are not time steps either are reported by
        # validate_time_series_keys; inner keys that are periods (the levels swapped, or a period map nested in a
        # period map) are not, because that check takes an unnamed level keyed by periods for a period level.
        inner = set(levels[1][1])
        if inner and inner.isdisjoint(timesteps) and not inner.isdisjoint(universe):
            return ("inner_period", sorted(inner & universe))
    missing = sorted(solve_periods - keys)
    return ("missing", missing) if missing else None


def _ladder_periods(raw: bytes) -> set[str] | None:
    """The periods that a per-period ladder value (period → tier → {price, quantity}: three levels, the outer one
    unnamed or named ``period``) gives a tier for (an empty map gives none), None for a ladder without a period level
    (tier → {price, quantity})."""
    from flextool.engine.input._param_shapes import _normalise_label

    value = json.loads(raw)
    if not isinstance(value, dict):
        return None
    levels = _value_levels(value)
    if len(levels) != 3 or _normalise_label(levels[0][0]) not in (None, "period"):
        return None

    def entries(level) -> list:
        data = level.get("data") if isinstance(level, dict) else None
        return list(data.items() if isinstance(data, dict) else data or [])

    return {str(entry[0]) for entry in entries(value) if any(entries(tier[1]) for tier in entries(entry[1]))}


#: The ladders whose per-period value must cover the periods of the solves that run.  Each is read by the
#: ``price_method`` of its own name.
#: ``{parameter: (the method parameter of its class, the methods that read it)}`` whose period maps need every period of the
#: solves that run.
_EVERY_PERIOD: dict[tuple[str, str], tuple[str, frozenset[str]]] = {
    ("commodity", "price_ladder_annual"): ("price_method", frozenset({"price_ladder_annual"})),
    ("commodity", "price_ladder_cumulative"): ("price_method", frozenset({"price_ladder_cumulative"})),
    ("group", "co2_max_cumulative"): ("co2_method", CO2_MAX_CUMULATIVE_METHODS),
}


_PERIOD_KEY_HEADER = "Map keys that are not periods of any solve in the database:\n  "
_PERIOD_KEY_ESCAPE = "\nIf a key is a period of data you keep for other models, add it to model.periods_available."
_PERIOD_SHAPE_HEADER = "Period maps that the model cannot read:\n  "
_PERIOD_GAP_HEADER = "Period maps without a value for a period of the solves that run:\n  "


def validate_period_keys(src, whole: DatabaseTimeFacts | None = None,
                         time_vocab: tuple[set[str], dict[str, list[str]]] | None = None) -> None:
    """Stop the run on map keys of a period-axis parameter that are not periods (items 46 / 65).

    The readers join a period map with the solve's periods, so a mistyped key (``y2020`` for ``p2020``, ``2020``,
    ``p2030x``) is dropped without a word: ``existing`` became 0, ``startup_cost`` vanished, an extra key of
    ``co2_max_annual`` was ignored.  Checked once per run (``input_derivation.run``, before the parameter read):
    the explicit values of the period-axis parameters (:func:`_period_axis_params`; maps keyed by a constraint or
    by hours are not period maps; a part-load curve's period level is checked with the curve,
    ``validate_piecewise_linear_inputs``), rank 1 and 2 maps (rank 2: the outer level only; an unnamed one of a
    parameter that takes a period x time map is its period level, also when none of its keys is a period), the period level of a
    per-period ladder (period → tier → {price, quantity}); the other rank-3 maps (stochastic time) are not checked.
    A Spine time series is read as a map named ``time`` (``spinedb_backend._time_series_maps``): on a parameter
    that cannot vary over time it is the ``time`` error below, naming it as a time series.

    Period universe: the periods of the **whole** database (``whole``, :func:`database_time_facts`), so a key
    that is a period of another scenario's solve, or listed in ``model.periods_available``, is fine; the
    stochastic branch periods (``p2035_high``, :func:`_branch_periods`) are periods too, because a branch
    period's own value wins over its anchor's.  Time steps:
    every ``timestep_duration`` key of the whole database.  Rules:

    * a level labelled ``period``: every key not in the universe → error;
    * a silent (``x``) rank-1 map of a parameter that cannot vary over time (``existing``, ``lifetime_technical``,
      ...): a time-step key that is no period → error (a name that is both a period and a time step is a period,
      #76), any other key not in the universe → error;
    * a silent map of a parameter that takes a time map: a key that is a time step makes it a time series (not
      checked here); else keys hitting the periods make it a period map (the other keys → error); no key a period
      → error, also when the keys look like time steps (:func:`_looks_like_time_keys`: ``t0099``, a date-time
      stamp) that no timeline of the database has (without ``whole`` a log warning W-0311: they may be another
      scenario's; for a time-series parameter :func:`validate_time_series_keys` stops the run on the value in the
      same stage) — ``{p2050: ...}`` is a period map with a key that is no period;
    * a ``time`` / ``t`` level on a parameter that cannot vary over time → error;
    * numeric keys (2020) → error (periods are names; such a value crashed the read);
    * ``profile.profile`` (:func:`_profile_period_finding`, items 73 / 223): an unnamed 1-D map, and the outer
      level of an unnamed 2-D map, is read as periods when its keys are periods, so keys that match both periods
      and time steps of the model (or a key that is both) → error; a 2-D map whose unnamed outer keys are time
      steps → error, or neither periods nor time steps → error (keys that are no period); an unnamed inner level
      of a period x time map (outer level labelled ``period`` or read as periods) keyed by periods → error (the
      inner level is read as time steps; other inner keys are :func:`validate_time_series_keys`'s); a period map (unnamed,
      or labelled ``period``) without a value for some periods of the solves that run (:func:`_used_solve_periods`; a solve no model runs does not count) → one warning per map (the profile is 0 there; the parameter resolver would drop such an
      entity without a word, ``_param_shapes._resolve._silent_entity_axes``).

    * ``commodity.price_ladder_annual`` / ``price_ladder_cumulative`` per period on a commodity whose ``price_method``
      selects it: a period of the solves that run (:func:`_used_solve_periods`) without a ladder → error
      (a tier is sold only in the periods that list it, so the commodity could not be bought there; a stochastic
      branch period takes its anchor's ladder);
    * ``group.co2_max_cumulative`` per period on a group whose ``co2_method`` caps the cumulative emissions: likewise (a total that is left out
      could mean none, or that of the period before).

    Each error names the entity, the parameter, the alternative and up to 3 keys, with the closest period
    (:func:`_period_suggestions`).  Without ``whole`` (a source that is not a URL) the universe is the scenario's,
    so the keys that are not periods are a warning (W-0312); the time-step and numeric-key errors
    still stop the run.  No period at all (no solve periods, no ``periods_available``) → no
    check (the time-structure checks report that).  Each distinct raw value is classified once.

    ``time_vocab``: :func:`_scenario_time_vocab` of ``src`` when the caller has it (``input_derivation.run``),
    so the scenario's periods and timelines are not read twice.  The error lists the keys that are not periods
    (header :data:`_PERIOD_KEY_HEADER`, then the ``periods_available`` hint), the maps of the wrong kind
    (:data:`_PERIOD_SHAPE_HEADER`) and the ladders and totals without a period (:data:`_PERIOD_GAP_HEADER`) as blocks.
    """
    if time_vocab is None:
        time_vocab = _scenario_time_vocab(src)
    scenario_periods = _period_universe(src, time_vocab[0])
    branch = _branch_periods(src) | (set(whole.branch_periods) if whole is not None else set())
    universe = scenario_periods | branch | (set(whole.periods) if whole is not None else set())
    if not universe:
        return
    suggestable = universe - branch
    timelines = time_vocab[1]
    timesteps: set[str] = {step for steps in timelines.values() for step in steps}
    if whole is not None:
        timesteps |= whole.timesteps
    timesteps_b = frozenset(t.encode() for t in timesteps)
    step_forms = _StepForms(lambda: timesteps)
    seen: dict[tuple, object] = {}
    profile_seen: dict[bytes, object] = {}
    universe_b = tuple(f'"{name}"'.encode() for name in universe)
    solve_periods: set[str] | None = None  # periods of the solves that run, read at the first profile map
    errors: list[str] = []      # keys that are no period (depend on the universe)
    shape_errors: list[str] = []  # time steps and numbers (always errors)
    unknown_entities: list[str] = []  # the entities of ``errors`` (W-0312 without ``whole``)
    gap_errors: list[str] = []  # per-period price ladders and totals without a period of the solves that run
    methods: dict[tuple[str, str], dict[str, str]] = {}  # of the entities, read at the first value that needs them
    given_seen: dict[bytes, set[str] | None] = {}
    for (cls, par), takes_time in sorted(_period_axis_params().items()):
        shapes = PARAM_ALLOWED_SHAPES.get((cls, par), ())
        if Shape.MAP_PERIOD_LOAD in shapes:
            continue  # a part-load curve: its period level is checked with the curve (validate_piecewise_linear_inputs)
        ladder = Shape.MAP_PERIOD_TIER_FACET in shapes
        period_time = Shape.MAP_PERIOD_TIME in shapes
        for pv in _pv_rows(src, cls, par):
            if is_projected(pv):
                continue  # a storage's value on its node: checked (and named) as the storage's own row
            kind = pv["type"]
            entity = ", ".join(str(b) for b in pv["entity_byname"])
            where = f"{cls} '{entity}', parameter '{par}' (alternative '{pv['alternative_name']}')"
            if kind != "map":
                continue
            raw = pv["value"]
            if isinstance(raw, str):
                raw = raw.encode()
            if (cls, par) == ("profile", "profile"):
                profile_finding = profile_seen.get(raw, False)
                if profile_finding is False:
                    if solve_periods is None:
                        solve_periods = _used_solve_periods(src)
                    profile_finding = profile_seen[raw] = _profile_period_finding(
                        raw, universe, universe_b, timesteps, solve_periods)
                if profile_finding is not None:
                    code, names = profile_finding
                    if code == "both":
                        shape_errors.append(
                            f"{where}: the map keys match both periods and time steps of the model; set the "
                            f"map's index name to 'period' or 'time' (keys {_shown(names)}).")
                    elif code == "time":
                        shape_errors.append(
                            f"{where}: the outer keys of the two-level map are time steps ({_shown(names)}). A "
                            "two-level profile map is period x time: key the outer level by period (index name "
                            "'period') and the inner level by time step, or use a one-level time map.")
                    elif code == "inner_period":
                        shape_errors.append(
                            f"{where}: the inner keys of the two-level map are periods ({_shown(names)}), not time "
                            "steps. A two-level profile map is period x time: key the outer level by period and the "
                            "inner level by time step.")
                    elif code == "unknown":
                        one = len(names) == 1
                        unknown_entities.append(f"{cls} {entity}")
                        errors.append(
                            f"{where}: outer map key{'' if one else 's'} {_shown(names)} "
                            f"{'is not a period' if one else 'are not periods'} (a two-level profile map is "
                            f"period x time).{_did_you_mean(names[:3], names, scenario_periods, suggestable, branch)}")
                    else:
                        run_warnings.warn("W-0310", entity, details={
                            entity: f"alternative '{pv['alternative_name']}': no value for {', '.join(names)}"})
            cache_key = (raw, takes_time, ladder, period_time)
            finding = seen.get(cache_key, False)
            if finding is False:
                finding = seen[cache_key] = _period_key_finding(raw, takes_time, universe, timesteps, timesteps_b,
                                                                   step_forms, ladder, period_time)
            if (cls, par) in _EVERY_PERIOD:
                method, readers = _EVERY_PERIOD[(cls, par)]
                if (cls, method) not in methods:
                    methods[(cls, method)] = {byname[0]: value for byname, value in _str_values(src, cls, method).items()}
                if methods[(cls, method)].get(pv["entity_byname"][0]) in readers:
                    if raw not in given_seen:
                        given_seen[raw] = _ladder_periods(raw) if ladder else set(_value_levels(json.loads(raw))[0][1])
                    if given_seen[raw] is not None:
                        if solve_periods is None:
                            solve_periods = _used_solve_periods(src)
                        missing = sorted(solve_periods - given_seen[raw])
                        at = f"for period{'' if len(missing) == 1 else 's'} {_shown(missing)}"
                        if missing and ladder:
                            gap_errors.append(
                                f"{where}: no ladder {at}, "
                                "where the solves that run need one (a tier is sold only in the periods that list "
                                "it). Give a ladder for every period, or a two-level ladder (tier → price, "
                                "quantity) for all periods.")
                        elif missing:
                            gap_errors.append(
                                f"{where}: no total {at}, where the solves that run need one. Give each period the total from "
                                "the start of the model to its end, or inf for none there; or one number for the whole model.")
            if finding is None:
                continue
            code, keys, bad = finding
            if code == "unknown":
                one = len(bad) == 1
                unknown_entities.append(f"{cls} {entity}")
                errors.append(
                    f"{where}: map key{'' if one else 's'} {_shown(bad)} {'is not a period' if one else 'are not periods'}"
                    f".{_did_you_mean(bad[:3], keys, scenario_periods, suggestable, branch)}")
            elif code == "time":
                what = ("the value is stored as a Spine time series (a time-varying value)"
                        if stored_as_time_series(src, pv["id"]) else f"map key {bad[0]!r} is a time step")
                shape_errors.append(f"{where}: {what}, but {par} cannot vary over time. Use a "
                              "constant or a map keyed by period (p2020: ..., p2030: ...).")
            elif code == "number":
                shape_errors.append(f"{where}: map keys are numbers ({_shown(bad)}); periods are names such as "
                              f"'p2020'.{_did_you_mean(bad[:1], [], scenario_periods, suggestable)}")
            elif (cls, par) not in TIME_AGGREGATION:
                # (a time-series parameter's keys that look like time steps but are none: validate_time_series_keys
                # stops the run on that value, in the same stage)
                if whole is not None:
                    shape_errors.append(f"{where}: map keys {_shown(keys)} are neither periods nor time steps of "
                                        "any timeline in the database, so the value matches nothing. Key the map "
                                        "by period (p2020: ..., p2030: ...), or remove the value.")
                else:   # only the scenario's time steps are known: the keys may be another scenario's
                    run_warnings.warn("W-0311", f"{cls} {entity}", details={
                        f"{cls} {entity}": f"{par} (alternative '{pv['alternative_name']}'): keys {_shown(keys)}"})
    unknown = _PERIOD_KEY_HEADER + "\n  ".join(errors) + _PERIOD_KEY_ESCAPE if errors else ""
    if whole is None and unknown:
        run_warnings.warn_grouped("W-0312", unknown_entities, details=unknown)
        unknown = ""
    blocks = [unknown] if unknown else []
    if shape_errors:
        blocks.append(_PERIOD_SHAPE_HEADER + "\n  ".join(shape_errors))
    if gap_errors:
        blocks.append(_PERIOD_GAP_HEADER + "\n  ".join(gap_errors))
    if blocks:
        raise FlexToolConfigError("\n".join(blocks))
