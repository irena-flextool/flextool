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
    _entity_dim_columns_for_frame,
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


def _run_vocabulary(source: "InputSource") -> "tuple[frozenset[str], frozenset[str]]":
    """``(periods, time steps)`` of the scenario: the periods its solves and models name, and the steps of its
    timelines.  Both empty for a source without a timeline.  Memoised on the run's reader."""
    def read():
        timeline = _try_parameter_frame(source, "timeline", "timestep_duration")
        steps = _keys(timeline) if timeline is not None else set()
        periods: "set[str]" = set()
        for key in (*_PERIOD_KEYED, *_PERIOD_LISTS) if steps else ():
            df = _try_parameter_frame(source, *key)
            if df is None:
                continue
            index = {c for c in df.columns if c not in ("name", "value")}
            if key in _PERIOD_LISTS and "_array_index" in index:
                periods |= {str(v) for v in df.get_column("value").drop_nulls().to_list()}
            else:
                periods |= _keys(df)
        return frozenset(periods), frozenset(steps)
    return _run_memo(source, ("run_vocabulary",), read)


def _axis_by_keys(source: "InputSource", entity_class: str, parameter_name: str, entities: "list[tuple[str, ...]]",
                  period_filter: "pl.DataFrame | None") -> "dict[tuple[str, ...], str | None]":
    """``period`` or ``time`` for the one-level map of each of *entities*, from its own keys: ``time`` when one is a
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
        wanted = _view_without(source, entity_class, parameter_name, frozenset(
            e for e in source.parameter_entity_label_paths(entity_class, parameter_name) if e not in set(entities)),
            "unnamed_maps")
        df = _try_parameter_frame(wanted, entity_class, parameter_name)
        ent_cols = _entity_dim_columns_for_frame(df, wanted, entity_class)
        key = pl.coalesce([pl.col(c).cast(pl.Utf8) for c in df.columns if c not in ent_cols and c != "value"])
        hits = (df.select(*(pl.col(c).cast(pl.Utf8) for c in ent_cols), key.alias("__key"))
                  .group_by(ent_cols, maintain_order=True)
                  .agg(pl.col("__key").is_in(sorted(periods)).any().alias("__d"),
                       pl.col("__key").is_in(sorted(steps)).any().alias("__t")))
        out: "dict[tuple[str, ...], str | None]" = {}
        for *entity, on_periods, on_steps in hits.iter_rows():
            if on_periods and on_steps:
                raise FlexToolConfigError(
                    f"{entity_class} {_entity_text(tuple(entity))!r}, parameter {parameter_name!r}: the map keys match "
                    "both periods and time steps; set the map's index name to 'period' or 'time'.")
            out[tuple(entity)] = "time" if on_steps else "period" if on_periods or whole else None
        return out
    return _run_memo(source, memo_key, judge)


def named_view(source: "InputSource", entity_class: str, parameter_name: str, allowed: "set[Shape]",
               period_filter: "pl.DataFrame | None") -> "InputSource | None":
    """*source* with every unnamed map level of the parameter named, so that the reader places each value by its names and
    none by its position or its neighbours; *source* itself when no level is unnamed, or when all maps have one depth and
    *allowed* one shape for it (position is then right).  None when an unnamed map cannot be
    told apart for want of any period or time step (no timeline and no *period_filter*).

    A level takes the only name that *allowed* has for it at its value's depth (:func:`_infer_silent_default_labels`); the
    one level of a map that may be over periods or over time is named by its keys (:func:`_axis_by_keys`)."""
    fn = getattr(source, "parameter_entity_label_paths", None)
    if fn is None or not hasattr(source, "with_index_names"):
        return source
    try:
        paths = fn(entity_class, parameter_name)
    except KeyError:
        return source
    unnamed = {e: p for e, p in paths.items() if any(_normalise_label(label) is None for label in p)}
    one_axis = not {Shape.MAP_PERIOD, Shape.MAP_TIME} <= allowed
    if not unnamed or (one_axis and len({len(p) for p in paths.values() if p}) == 1):
        return source
    names = {e: tuple(_infer_silent_default_labels(list(p), allowed)) for e, p in unnamed.items()}
    by_keys = sorted(e for e, n in names.items() if n == (None,))
    if by_keys:
        axes = _axis_by_keys(source, entity_class, parameter_name, by_keys, period_filter)
        if period_filter is None and None in axes.values():
            return None
        names |= {e: (axes.get(e),) for e in by_keys}
    gone = frozenset(e for e, n in names.items() if None in n)
    named = {e: n for e, n in names.items() if e not in gone}

    def view():
        left = _view_without(source, entity_class, parameter_name, gone, "no_key_in_solve") if gone else source
        return left.with_index_names(entity_class, parameter_name, named)
    _note_mixed_depths(entity_class, parameter_name, paths, named)
    return _run_memo(source, ("named_view", entity_class, parameter_name, frozenset(named.items()), gone), view)


def _note_mixed_depths(entity_class: str, parameter_name: str, paths: dict, named: dict) -> None:
    """The behaviour-change notice ``unnamed_maps_read_per_depth``: names the entities whose unnamed one-level map is
    over time next to a deeper map (before 4.2.0, its time steps were read as periods)."""
    over_time = sorted(e for e, n in named.items() if n == ("time",))
    if over_time and any(len(p) > 1 for p in paths.values()):
        from flextool.engine import _behaviour_changes
        _behaviour_changes.notice("unnamed_maps_read_per_depth", f"{entity_class} {parameter_name} values",
                                  [_entity_text(e) for e in over_time])
