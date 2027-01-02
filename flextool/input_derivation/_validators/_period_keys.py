"""Map keys of period-axis parameters that are not periods (items 46 / 65), the profile period maps the model
cannot read (items 73, 223) and the per-period price ladders and CO2 totals without a period of the solves that run.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import difflib
import re
from typing import TYPE_CHECKING

from flextool.engine.input._param_shapes import PARAM_ALLOWED_SHAPES, Shape
from flextool.engine.input._solve_step_aggregation import TIME_AGGREGATION
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._co2_methods import CO2_MAX_CUMULATIVE_METHODS
from flextool import run_warnings
from flextool.input_data import TIME_SERIES, KeyList
from flextool.input_derivation._validators._common import value_label
from flextool.input_derivation._validators._time import (
    _StepForms, _looks_like_time_keys, named_period_text, time_steps_named_period, value_levels)
from flextool.input_derivation._validators._time_facts import TimeFacts, _period_axis_params, level_keys, rows

if TYPE_CHECKING:
    from flextool.input_data import InputData


# ---- period keys (items 46 / 65) ------------------------------------------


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


def _period_key_finding(map_keys: KeyList, takes_time: bool, universe: set[str], timesteps: set[str], step_forms=None,
                        ladder: bool = False, period_time: bool = False, any_name: bool = False):
    """``(code, level keys, offending keys)`` of the keys of one map of a period-axis parameter, or None when its keys
    are fine (or not period keys; rank 3 and deeper are not checked, except the period level of a per-period
    ladder: ``ladder``, a parameter that takes period → tier → {price, quantity}, whose rank-3 value has its
    outer level checked as periods, whatever its name; its rank-2 value, when the parameter takes no time
    map or the outer level is named ``tier``, is tier → {price, quantity} and has no period level).  ``period_time``:
    the parameter takes a period x time map (``Shape.MAP_PERIOD_TIME``), so the unnamed outer level of a rank-2
    value is its period level (the readers take it so) and every key of it is checked, also when none is a period
    (unless the inner level is a {price, quantity} facet level: a fee ladder).  ``any_name``: no shape check looks at the
    index names of the parameter, so one that is no axis counts as none.  A value of a time-capable parameter whose
    first key is a time step is a time series, unless its only level is named ``period``.  Codes:
    ``unknown`` (keys that are no period), ``time`` (a time-step key on a parameter that cannot vary over time; a
    key that is also a period of the database is a period, #76), ``named_period`` (a one-level map of a time-capable
    parameter that is named ``period`` and has time steps for keys, none of them a period), ``number`` (numeric keys), ``nothing`` (a silent
    map of a time-capable parameter whose keys are neither periods nor time steps but look like time steps,
    :func:`_looks_like_time_keys` against ``step_forms``; keys that do not are ``unknown``).  See
    :func:`validate_period_keys`."""
    from flextool.engine.input._param_shapes import _normalise_label, axis_of_label

    levels = value_levels(map_keys)
    rank = len(levels)
    if rank not in (1, 2) and not (ladder and rank == 3):
        return None
    label, keys = (axis_of_label if any_name else _normalise_label)(levels[0][0]), levels[0][1]
    of_numbers = map_keys.levels[0].key_type == "float"
    if takes_time and rank == 1 and time_steps_named_period(label, keys, universe, timesteps):
        return ("named_period", keys, keys)
    named_period = rank == 1 and label == "period"  # whatever its first key: the readers go by the name
    if takes_time and not of_numbers and not named_period and keys and keys[0] in timesteps:
        return None  # a time series (its off-timeline keys are validate_time_series_keys')
    if ladder and rank == 2 and (not takes_time or label == "tier"):
        # tier → {price, quantity}: no period level (a parameter that also takes a period + time map has its ladder
        # named by the tier level, ``is_ladder_path``; a misnamed level is the shape reader's error)
        return None
    if not keys:
        return None
    if of_numbers:
        return ("number", keys, keys)

    def unknown():
        bad = [k for k in keys if k not in universe]
        return ("unknown", keys, bad) if bad else None

    if label == "period" or rank == 3:
        return unknown()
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


def _profile_period_finding(map_keys: KeyList, universe: set[str], timesteps: set[str], solve_periods: set[str]):
    """``(code, keys)`` or None for the keys of one map of ``profile.profile`` (items 73, 223).

    A profile map whose outer level is named neither ``period`` nor ``time`` (Spine's ``x``, or any text of the user; a 2-D
    map also when it is named ``time``, as its outer level is the period by its position) is read by its keys
    (``_profiles._silent_map_tier``): a 1-D map is a period map when its keys are periods and a time series when
    they are time steps; a 2-D map is a period x time map when its outer keys are periods (else it would be read
    as a stochastic map, which has three levels, and give 0).  Codes:

    * ``both``: the (outer) keys match periods and time steps of the model (or one key is both, a period named
      like a time step) — there is no right reading;
    * ``time``: the outer keys of a 2-D map are time steps (none a period);
    * ``unknown``: the outer keys of a 2-D map are neither periods nor time steps (the keys are returned);
    * ``inner_period``: the inner level of a period x time map (outer level labelled ``period`` or read as periods)
      is not named as an axis and its keys are periods, none a time step (the keys that are periods are returned);
    * ``missing``: a period map (labelled ``period``, the outer level of a period x time map labelled ``period``
      or by its keys, or a 1-D map read as periods by its keys) without a value for some of ``solve_periods``;
      the profile is 0 in those periods.

    A 1-D map naming no period of ``universe`` is a time series or has keys that are no period
    (:func:`_period_key_finding` reports those).  Rank 3 and deeper (stochastic maps) are not checked."""
    from flextool.engine.input._param_shapes import axis_of_label

    levels = value_levels(map_keys)
    if len(levels) not in (1, 2) or map_keys.levels[0].key_type == "float":
        return None
    if len(levels) == 1 and universe.isdisjoint(levels[0][1]):
        return None
    label = axis_of_label(levels[0][0])
    if len(levels) == 2 and label == "time":
        label = None  # the outer level is the period, by its position
    keys = set(levels[0][1])
    if not keys:
        return None
    if label is None:
        hits_periods = not keys.isdisjoint(universe)
        hits_steps = not keys.isdisjoint(timesteps)
        if hits_periods and hits_steps:
            return ("both", sorted(keys & universe) + sorted((keys & timesteps) - universe))
        if len(levels) == 2 and not hits_periods:
            return ("time", sorted(keys & timesteps)) if hits_steps else ("unknown", levels[0][1])
        if not hits_periods:
            return None
    elif label != "period":
        return None
    if len(levels) == 2 and axis_of_label(levels[1][0]) is None:
        # The inner level of a period x time map whose index name is no axis is read as the time step (whatever the
        # outer level's label).  Inner keys that are not time steps either are reported by
        # validate_time_series_keys; inner keys that are periods (the levels swapped, or a period map nested in a
        # period map) are not, because that check takes an unnamed level keyed by periods for a period level.
        inner = set(levels[1][1])
        if inner and inner.isdisjoint(timesteps) and not inner.isdisjoint(universe):
            return ("inner_period", sorted(inner & universe))
    missing = sorted(solve_periods - keys)
    return ("missing", missing) if missing else None


def _ladder_periods(keys: KeyList) -> set[str] | None:
    """The periods that a per-period ladder value (period → tier → {price, quantity}: three levels, whatever their
    names) gives a tier for, None for a ladder without a period level (tier → {price,
    quantity})."""
    if len(keys.levels) != 3:
        return None
    with_tiers = keys.keys.filter(keys.keys.get_column("k2").is_not_null())
    return set(map(str, with_tiers.get_column("k0").unique()))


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


def validate_period_keys(data: InputData, facts: TimeFacts) -> None:
    """Stop the run on map keys of a period-axis parameter that are not periods (items 46 / 65).

    The readers join a period map with the solve's periods, so a mistyped key (``y2020`` for ``p2020``, ``2020``,
    ``p2030x``) is dropped without a word: ``existing`` became 0, ``startup_cost`` vanished, an extra key of
    ``co2_max_annual`` was ignored.  Checked once per run (``input_derivation.run``, before the parameter read):
    the explicit values of the period-axis parameters (:func:`_period_axis_params`; maps keyed by a constraint or
    by hours are not period maps; a part-load curve's period level is checked with the curve,
    ``validate_piecewise_linear_inputs``), rank 1 and 2 maps (rank 2: the outer level only; an unnamed one of a
    parameter that takes a period x time map is its period level, also when none of its keys is a period), the period level of a
    per-period ladder (period → tier → {price, quantity}); the other rank-3 maps (stochastic time) are not checked.
    A Spine time series is read as a map named ``time`` (``input_data._time_series_maps``): on a parameter
    that cannot vary over time it is the ``time`` error below, naming it as a time series.

    Period universe: the periods of the **whole** database (:attr:`TimeFacts.database_periods`), so a key
    that is a period of another scenario's solve, or listed in ``model.periods_available``, is fine; the
    stochastic branch periods (``p2035_high``, :func:`_branch_periods`) are periods too, because a branch
    period's own value wins over its anchor's.  Time steps:
    every ``timestep_duration`` key of the whole database.  Rules:

    * a level labelled ``period``: every key not in the universe → error; for a parameter that takes a time map too, a
      one-level map with time steps for keys and no period → error that says to name the index ``time`` (the
      readers go by the name, so the value was left out);
    * a silent (``x``) rank-1 map of a parameter that cannot vary over time (``existing``, ``lifetime_technical``,
      ...): a time-step key that is no period → error (a name that is both a period and a time step is a period,
      #76), any other key not in the universe → error;
    * a silent map of a parameter that takes a time map: a key that is a time step makes it a time series (not
      checked here); else keys hitting the periods make it a period map (the other keys → error); no key a period
      → error, also when the keys look like time steps (:func:`_looks_like_time_keys`: ``t0099``, a date-time
      stamp) that no timeline of the database has (for a time-series parameter :func:`validate_time_series_keys`
      stops the run on the value in the same stage) — ``{p2050: ...}`` is a period map with a key that is no period;
    * a ``time`` / ``t`` level on a parameter that cannot vary over time → error;
    * numeric keys (2020) → error (periods are names; such a value crashed the read);
    * ``profile.profile`` (:func:`_profile_period_finding`, items 73 / 223): an unnamed 1-D map, and the outer
      level of an unnamed 2-D map, is read as periods when its keys are periods, so keys that match both periods
      and time steps of the model (or a key that is both) → error; a 2-D map whose unnamed outer keys are time
      steps → error, or neither periods nor time steps → error (keys that are no period); an unnamed inner level
      of a period x time map (outer level labelled ``period`` or read as periods) keyed by periods → error (the
      inner level is read as time steps; other inner keys are :func:`validate_time_series_keys`'s); a period map (unnamed,
      or labelled ``period``) without a value for some periods of the solves that run (:func:`_used_solve_periods`; a solve no model runs does not count) → one warning per map (the profile is 0 there; the parameter resolver would drop such an
      entity without a word, ``_param_shapes._unnamed``).

    * ``commodity.price_ladder_annual`` / ``price_ladder_cumulative`` per period on a commodity whose ``price_method``
      selects it: a period of the solves that run (:func:`_used_solve_periods`) without a ladder → error
      (a tier is sold only in the periods that list it, so the commodity could not be bought there; a stochastic
      branch period takes its anchor's ladder);
    * ``group.co2_max_cumulative`` per period on a group whose ``co2_method`` caps the cumulative emissions: likewise (a total that is left out
      could mean none, or that of the period before).

    Each error names the entity, the parameter, the alternative and up to 3 keys, with the closest period
    (:func:`_period_suggestions`).  No period at all (no solve periods, no ``periods_available``) → no
    check (the time-structure checks report that).  The keys of a map are classified once for all values that share them.

    ``data`` is the input as the loader made it: a storage's value is checked, and named, as the storage's.  The error
    lists the keys that are not periods (header :data:`_PERIOD_KEY_HEADER`, then the ``periods_available`` hint), the
    maps of the wrong kind (:data:`_PERIOD_SHAPE_HEADER`) and the ladders and totals without a period
    (:data:`_PERIOD_GAP_HEADER`) as blocks.
    """
    scenario_periods = facts.defined_periods
    branch = facts.branch_periods | facts.database_branch_periods
    universe = scenario_periods | branch | facts.database_periods
    if not universe:
        return
    suggestable = universe - branch
    timesteps = facts.timesteps | facts.database_timesteps
    step_forms = _StepForms(lambda: timesteps)
    seen: dict[tuple, object] = {}
    profile_seen: dict[int, object] = {}
    errors: list[str] = []      # keys that are no period (depend on the universe)
    shape_errors: list[str] = []  # time steps and numbers (always errors)
    gap_errors: list[str] = []  # per-period price ladders and totals without a period of the solves that run
    methods: dict[tuple[str, str], dict[str, str]] = {}  # of the entities, read at the first value that needs them
    given_seen: dict[int, set[str] | None] = {}
    for (cls, par), takes_time in sorted(_period_axis_params().items()):
        shapes = PARAM_ALLOWED_SHAPES.get((cls, par), ())
        if Shape.MAP_PERIOD_LOAD in shapes:
            continue  # a part-load curve: its period level is checked with the curve (validate_piecewise_linear_inputs)
        ladder = Shape.MAP_PERIOD_TIER_FACET in shapes
        period_time = Shape.MAP_PERIOD_TIME in shapes
        table = data.tables.get((cls, par))
        for row in range(0 if table is None else table.height):
            map_keys = table.keys_of(row)
            if map_keys is None or map_keys.form != "map":
                continue
            this = id(map_keys)
            if (cls, par) == ("profile", "profile"):
                if this not in profile_seen:
                    profile_seen[this] = _profile_period_finding(map_keys, universe, timesteps, facts.used_solve_periods)
                profile_finding = profile_seen[this]
                if profile_finding is not None:
                    value = table.row(row)
                    where, entity = value_label(cls, par, value), ", ".join(value.entity)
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
                        errors.append(
                            f"{where}: outer map key{'' if one else 's'} {_shown(names)} "
                            f"{'is not a period' if one else 'are not periods'} (a two-level profile map is "
                            f"period x time).{_did_you_mean(names[:3], names, scenario_periods, suggestable, branch)}")
                    else:
                        run_warnings.warn("W-0310", entity, details={
                            entity: f"alternative '{value.alternative}': no value for {', '.join(names)}"})
            cache_key = (this, takes_time, ladder, period_time, not shapes)
            if cache_key not in seen:
                seen[cache_key] = _period_key_finding(map_keys, takes_time, universe, timesteps, step_forms, ladder, period_time,
                                                       any_name=not shapes)
            finding = seen[cache_key]
            if (cls, par) in _EVERY_PERIOD:
                method, readers = _EVERY_PERIOD[(cls, par)]
                if (cls, method) not in methods:
                    methods[(cls, method)] = {name[0]: str(value) for name, _, value in rows(data.values(cls, method))}
                if methods[(cls, method)].get(table.entity_names[table.entity[row]][0]) in readers:
                    if this not in given_seen:
                        given_seen[this] = _ladder_periods(map_keys) if ladder else set(level_keys(map_keys, 0))
                    given = given_seen[this]
                    if given is not None:
                        where = value_label(cls, par, table.row(row))
                        missing = sorted(facts.used_solve_periods - given)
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
            value = table.row(row)
            where = value_label(cls, par, value)
            if code == "unknown":
                one = len(bad) == 1
                errors.append(
                    f"{where}: map key{'' if one else 's'} {_shown(bad)} {'is not a period' if one else 'are not periods'}"
                    f".{_did_you_mean(bad[:3], keys, scenario_periods, suggestable, branch)}")
            elif code == "time":
                what = ("the value is stored as a Spine time series (a time-varying value)"
                        if value.origin == TIME_SERIES else f"map key {bad[0]!r} is a time step")
                shape_errors.append(f"{where}: {what}, but {par} cannot vary over time. Use a "
                              "constant or a map keyed by period (p2020: ..., p2030: ...).")
            elif code == "named_period":
                shape_errors.append(f"{where}: {named_period_text(keys, timesteps)}")
            elif code == "number":
                shape_errors.append(f"{where}: map keys are numbers ({_shown(bad)}); periods are names such as "
                              f"'p2020'.{_did_you_mean(bad[:1], [], scenario_periods, suggestable)}")
            elif (cls, par) not in TIME_AGGREGATION:
                # (a time-series parameter's keys that look like time steps but are none: validate_time_series_keys
                # stops the run on that value, in the same stage)
                shape_errors.append(f"{where}: map keys {_shown(keys)} are neither periods nor time steps of "
                                    "any timeline in the database, so the value matches nothing. Key the map "
                                    "by period (p2020: ..., p2030: ...), or remove the value.")
    blocks = [_PERIOD_KEY_HEADER + "\n  ".join(errors) + _PERIOD_KEY_ESCAPE] if errors else []
    if shape_errors:
        blocks.append(_PERIOD_SHAPE_HEADER + "\n  ".join(shape_errors))
    if gap_errors:
        blocks.append(_PERIOD_GAP_HEADER + "\n  ".join(gap_errors))
    if blocks:
        raise FlexToolConfigError("\n".join(blocks))
