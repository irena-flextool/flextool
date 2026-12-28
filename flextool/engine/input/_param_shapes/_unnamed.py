"""The names of map levels that were stored without one: each value is judged by itself, from its own keys, and the
parameter is then read from a view in which every level is named (:func:`named_view`).

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._param_shapes._labels import (
    _entity_text,
    _infer_silent_default_labels,
    _normalise_label,
    _period_time_vocab,
)
from flextool.engine.input._param_shapes._source import (
    _run_memo,
    _try_parameter_frame,
    _view_without,
)
from flextool.engine.input._param_shapes._types import Shape
from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

#: The parameters whose map keys are periods.
_PERIOD_KEYED = (("solve", "period_timeset"), ("solve", "years_represented"))
#: The parameters that list periods: an array of them, or a map with periods as keys.
_PERIOD_LISTS = (("model", "periods_available"), ("solve", "realized_periods"), ("solve", "invest_periods"),
                 ("solve", "realized_invest_periods"))


def _keys(df: "pl.DataFrame", skip: "tuple[str, ...]" = ("name", "value")) -> "set[str]":
    return {str(v) for c in df.columns if c not in skip for v in df.get_column(c).drop_nulls().to_list()}


def _listed_periods(source: "InputSource", entity_class: str, parameter_name: str) -> "set[str]":
    """The periods of a parameter that some entities give as an array and others as a map: the values of the arrays and the
    keys of the maps, each kind read on its own view (in one frame the positions of an array stand among the keys)."""
    try:
        paths = source.parameter_entity_label_paths(entity_class, parameter_name)
    except (AttributeError, KeyError):
        return set()
    # The label path of an array is ("",); a map without a name has None there.
    arrays = frozenset(e for e, p in paths.items() if p == ("",))
    maps = frozenset(e for e, p in paths.items() if p and p != ("",))
    out: "set[str]" = set()
    if arrays:
        view = _view_without(source, entity_class, parameter_name, frozenset(paths) - arrays, "period_arrays")
        out |= {v for v in view.parameter_explicit(entity_class, parameter_name).get_column("value").to_list()
                if isinstance(v, str)}
    if maps:
        view = _view_without(source, entity_class, parameter_name, frozenset(paths) - maps, "period_maps")
        out |= _keys(view.parameter_explicit(entity_class, parameter_name))
    return out


def _run_vocabulary(source: "InputSource") -> "tuple[frozenset[str], frozenset[str]]":
    """``(periods, time steps)`` of the scenario: the periods its solves and models name, and the steps of its
    timelines.  Both empty for a source without a timeline.  Memoised on the run's reader."""
    def read():
        timeline = _try_parameter_frame(source, "timeline", "timestep_duration")
        steps = _keys(timeline) if timeline is not None else set()
        periods: "set[str]" = set()
        for key in _PERIOD_KEYED if steps else ():
            df = _try_parameter_frame(source, *key)
            if df is None:
                continue
            periods |= _keys(df)
        for key in _PERIOD_LISTS if steps else ():
            periods |= _listed_periods(source, *key)
        return frozenset(periods), frozenset(steps)
    return _run_memo(source, ("run_vocabulary",), read)


def _axis_by_keys(source: "InputSource", entity_class: str, parameter_name: str, entities: "list[tuple[str, ...]]",
                  period_filter: "pl.DataFrame | None") -> "dict[tuple[str, ...], str | None]":
    """``period`` or ``time`` for the one-level map of each of *entities*, from its own keys (read from the value, not from
    an unrolled frame): ``time`` when one is a
    time step of a timeline, else ``period``.  The other entities and the roll do not count, so a map is the same in every
    roll and solve.  A source without a timeline (readers made of frames) has the active solve's steps and periods only:
    there a map without a key in the solve gets None.

    Raises :class:`FlexToolConfigError` for a map whose keys are both periods and time steps."""
    periods, steps = _run_vocabulary(source)
    whole = bool(steps)
    solve_periods, solve_steps = _period_time_vocab(period_filter)
    periods, steps = periods | (solve_periods or set()), steps | (solve_steps or set())
    # The answer depends on the solve only by names that the run's own lists lack (branch periods).
    memo_key = ("axis_by_keys", entity_class, parameter_name, periods, steps)

    def judge():
        out: "dict[tuple[str, ...], str | None]" = {}
        for alike, keys in source.outer_keys(entity_class, parameter_name, entities):
            on_periods, on_steps = not periods.isdisjoint(keys), not steps.isdisjoint(keys)
            if on_periods and on_steps:
                raise FlexToolConfigError(
                    f"{entity_class} {_entity_text(min(alike))!r}, parameter {parameter_name!r}: the map keys match "
                    "both periods and time steps; set the map's index name to 'period' or 'time'.")
            out |= dict.fromkeys(alike, "time" if on_steps else "period" if on_periods or whole else None)
        return out
    return _run_memo(source, memo_key, judge)


def named_view(source: "InputSource", entity_class: str, parameter_name: str, allowed: "set[Shape]",
               period_filter: "pl.DataFrame | None") -> "InputSource | None":
    """*source* with every unnamed map level of the parameter named, so that the reader places each value by its names and
    none by its position or its neighbours; *source* itself when no level is unnamed, or when all maps have one depth and
    *allowed* one shape for it (position is then right).  None when an unnamed map cannot be told apart for want of any
    period or time step (no timeline and no *period_filter*).  The run's note W-0515 says how the maps were read.

    A level takes the only name that *allowed* has for it at its value's depth (:func:`_infer_silent_default_labels`); the
    one level of a map that may be over periods or over time is named by its keys (:func:`_axis_by_keys`)."""
    fn = getattr(source, "parameter_entity_label_paths", None)
    if fn is None or not hasattr(source, "with_index_names"):
        return source
    try:
        paths = fn(entity_class, parameter_name)
    except KeyError:
        return source
    names = {e: tuple(_infer_silent_default_labels(list(p), allowed)) for e, p in paths.items()
             if any(_normalise_label(label) is None for label in p)}
    if not names:
        return source
    by_keys = sorted(e for e, n in names.items() if n == (None,))
    if by_keys:
        axes = _axis_by_keys(source, entity_class, parameter_name, by_keys, period_filter)
        if period_filter is None and None in axes.values():
            return None
        names |= {e: (axes.get(e),) for e in by_keys}
    gone = frozenset(e for e, n in names.items() if None in n)
    named = {e: n for e, n in names.items() if e not in gone}
    _note_axes(entity_class, parameter_name, named)
    if not {Shape.MAP_PERIOD, Shape.MAP_TIME} <= allowed and len({len(p) for p in paths.values() if p}) == 1:
        return source

    def view():
        left = _view_without(source, entity_class, parameter_name, gone, "no_key_in_solve") if gone else source
        return left.with_index_names(entity_class, parameter_name, named)
    _note_mixed_depths(entity_class, parameter_name, paths, named)
    return _run_memo(source, ("named_view", entity_class, parameter_name, frozenset(named.items()), gone), view)


_AXIS_WORDS: "dict[tuple[str, ...], str]" = {
    ("period", "time"): "periods and time", ("period",): "periods", ("time",): "time",
}


def _note_axes(entity_class: str, parameter_name: str, named: "dict[tuple[str, ...], tuple[str, ...]]") -> None:
    """Print once per (class, parameter) and run over which axes the unnamed maps of the parameter were read."""
    from flextool.engine import _behaviour_changes
    key = ("shape_read_from_depth", entity_class, parameter_name)
    if not named or _behaviour_changes.already_warned(key):
        return
    groups: "dict[str, list[str]]" = {}
    for entity, names in sorted(named.items()):
        if names in _AXIS_WORDS:
            groups.setdefault(_AXIS_WORDS[names], []).append(_entity_text(entity))
    if groups and _behaviour_changes.mark_once(key):
        from flextool import run_warnings
        read = [f"{', '.join(repr(n) for n in names[:3])}{f' and {len(names) - 3} more' if len(names) > 3 else ''} over "
                f"{words}" for words, names in groups.items()]
        name = f"{entity_class}.{parameter_name}"
        run_warnings.note("W-0515", [name], details={name: "read " + "; ".join(read)})


def _note_mixed_depths(entity_class: str, parameter_name: str, paths: dict, named: dict) -> None:
    """The behaviour-change notice ``unnamed_maps_read_per_depth``: names the entities whose unnamed one-level map is
    over time next to a deeper map (before 4.2.0, its time steps were read as periods)."""
    over_time = sorted(e for e, n in named.items() if n == ("time",))
    if over_time and any(len(p) > 1 for p in paths.values()):
        from flextool.engine import _behaviour_changes
        _behaviour_changes.notice("unnamed_maps_read_per_depth", f"{entity_class} {parameter_name} values",
                                  [_entity_text(e) for e in over_time])
