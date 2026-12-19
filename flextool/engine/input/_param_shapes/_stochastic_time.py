"""Stochastic-time values (:data:`STOCHASTIC_TIME_PARAMS`): the entities authoring one, and the
load's emit frames that fold them onto the solve's ``(d, t)`` (the ``_STOCHASTIC_TIME_SOURCE`` context
variable and all its readers).

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

import contextvars
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._param_shapes._labels import _normalise_label
from flextool.engine.input._param_shapes._source import _run_memo, _try_parameter_frame, _view_without
from flextool.engine.input._param_shapes._table import STOCHASTIC_TIME_PARAMS, _STOCHASTIC_TIME_LABELS
from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# Stochastic-time entities (STOCHASTIC_TIME_PARAMS)
# ---------------------------------------------------------------------------


def stochastic_time_entities(
    source: "InputSource",
    entity_class: str,
    parameter_name: str,
) -> "frozenset[tuple[str, ...]]":
    """The entities (class-dim value tuples) whose value of a :data:`STOCHASTIC_TIME_PARAMS` parameter is a
    stochastic-time map, read from the raw index labels (no period / time classifier).

    A depth-3 value must carry the stochastic-time labels ``branch / analysis_time / time`` (``time_start``
    for the second level, ``t`` for the third, or Spine's silent ``x`` on any level); other labels, or a
    deeper map, raise :class:`FlexToolConfigError` naming the entity.  Empty for other parameters and for
    sources without ``parameter_entity_label_paths``.  Memoised on the run's reader.
    """
    key = (entity_class, parameter_name)
    if key not in STOCHASTIC_TIME_PARAMS:
        return frozenset()
    fn = getattr(source, "parameter_entity_label_paths", None)
    if fn is None:
        return frozenset()

    def compute() -> "frozenset[tuple[str, ...]]":
        try:
            paths = fn(entity_class, parameter_name)
        except KeyError:  # unknown class or parameter
            return frozenset()
        found: set[tuple[str, ...]] = set()
        for ent, path in sorted(paths.items()):
            if len(path) <= 2:
                continue
            labels = [_normalise_label(lbl) for lbl in path]
            if len(path) > 3 or any(lbl is not None and lbl not in ok
                                    for lbl, ok in zip(labels, _STOCHASTIC_TIME_LABELS)):
                raise FlexToolConfigError(
                    f"Parameter ({entity_class!r}, {parameter_name!r}) of {'/'.join(ent)!r} is a {len(path)}-level "
                    f"map with index names {list(path)}.  A map deeper than period / time is a stochastic-time "
                    "value: branch → analysis_time → time (or without index names).  Edit the source database.")
            found.add(tuple(ent))
        return frozenset(found)

    return _run_memo(source, ("stochastic_time_entities", entity_class, parameter_name), compute)


def _stochastic_view(source: "InputSource", entity_class: str, parameter_name: str,
                     entities: "frozenset[tuple[str, ...]]") -> "InputSource":
    """``source`` without the stochastic-time entities' values of that one parameter (memoised on the run's
    reader: the entity set is solve-agnostic)."""
    return _view_without(source, entity_class, parameter_name, entities, "stochastic_time_view")


class _StochasticTimeSource:
    """The load's emit frames that fold ``pbt_*`` onto the solve's (d, t); one per ``load_flextool``.

    ``warned`` is the run's set of (kind, class, parameter, entity) warnings already logged; ``load_flextool``
    passes one kept on the run's reader, so the rolls of one run warn once and a later run warns again.
    """

    def __init__(self, provider: object, warned: "set | None" = None) -> None:
        self._provider = provider
        self._folds: dict[tuple[str, str], pl.DataFrame] = {}
        self.warned: set = warned if warned is not None else set()

    def has_realized_branch_rows(self) -> bool:
        """Whether ``solve_data/solve_branch__time_branch`` carries any row for the active solve.

        A realized (or forecast) branch assignment can exist even when this solve has no
        branch-anchor pairs of its own: an engine-added realization solve
        (``<solve>__realized_dispatch``) leaves its own ``period__branch``
        empty unless it is a realization roll with a tail (``_realization_tail``), and
        ``_run_model.project_realized_branch_time_branch_rows`` projects its parent's
        already-realized ``solve_branch__time_branch`` rows onto it (a realization roll: its
        plan's realized branch), so the fold below reads the realized branch's own value instead
        of silently falling through to the class default.
        """
        provider = self._provider
        if provider is None or not provider.has("solve_data/solve_branch__time_branch"):
            return False
        df = provider.get("solve_data/solve_branch__time_branch")
        return df is not None and df.height > 0

    def fold(self, key: "tuple[str, str]") -> pl.DataFrame:
        """``[<emit entity columns>, d, t, value]`` of parameter ``key[1]`` in its emit frame (Utf8 keys,
        Float64 values), memoised for the load."""
        emit_key, emit_cols = STOCHASTIC_TIME_PARAMS[key]
        memo_key = (emit_key, key[1])
        if memo_key not in self._folds:
            provider = self._provider
            if provider is None or not provider.has(emit_key):
                raise FlexToolConfigError(
                    f"{key[0]}.{key[1]}: stochastic-time values are read from the solve's emit frame "
                    f"{emit_key!r}, which this load does not have.")
            frame = provider.get(emit_key)
            self._folds[memo_key] = (
                frame.lazy()
                .filter(pl.col("param").cast(pl.Utf8) == key[1])
                .select(*(pl.col(c).cast(pl.Utf8) for c in emit_cols),
                        pl.col("period").cast(pl.Utf8).alias("d"),
                        pl.col("time").cast(pl.Utf8).alias("t"),
                        pl.col("value").cast(pl.Float64))
                .collect())
        return self._folds[memo_key]


_STOCHASTIC_TIME_SOURCE: "contextvars.ContextVar[_StochasticTimeSource | None]" = contextvars.ContextVar(
    "flextool_stochastic_time_source", default=None)


def activate_stochastic_time_source(provider: object, warned: "set | None" = None) -> "contextvars.Token":
    """Make ``provider``'s emit frames the source of stochastic-time values for the load being built; returns
    the token for :func:`deactivate_stochastic_time_source`.  ``load_flextool`` arms it when it reads the DB
    (the emit frames are in the provider before any DB-direct reader runs).  ``warned``: the run's
    warning-dedupe set (a fresh one when omitted)."""
    return _STOCHASTIC_TIME_SOURCE.set(_StochasticTimeSource(provider, warned))


def deactivate_stochastic_time_source(token: "contextvars.Token") -> None:
    """Restore the stochastic-time source to what it was before the matching activation."""
    _STOCHASTIC_TIME_SOURCE.reset(token)


def _warn_once(kind: str, code: str, key: "tuple[str, str]", entities) -> None:
    """One coded line (``code``, its ``{parameter}`` = ``class.parameter``) naming the entities not yet warned
    about for (kind, class, parameter) in this run (the run's dedupe set of the stochastic-time source)."""
    from flextool import run_warnings

    scope = _STOCHASTIC_TIME_SOURCE.get()
    warned = scope.warned if scope is not None else set()
    new = [tuple(e) for e in sorted(entities) if (kind, key[0], key[1], tuple(e)) not in warned]
    if not new:
        return
    warned.update((kind, key[0], key[1], e) for e in new)
    run_warnings.warn_grouped(code, ["/".join(e) for e in new], parameter=f"{key[0]}.{key[1]}")


def _warn_entities_without_fold(key: "tuple[str, str]", entities, covered: pl.DataFrame) -> None:
    """Warn (W-0587, once per run) for the stochastic-time entities with no folded row: the entity is outside the
    emit's domain, so the solve does not use the parameter for it."""
    have = {tuple(r) for r in covered.unique().iter_rows()}
    _warn_once("no_fold", "W-0587", key, [e for e in entities if tuple(e) not in have])


def stochastic_time_values(
    key: "tuple[str, str]",
    entities: "frozenset[tuple[str, ...]]",
    entity_dim_columns: "tuple[str, ...] | list[str]",
) -> pl.DataFrame:
    """``[*entity_dim_columns, d, t, value]``: the solve's folded stochastic-time values of ``entities``.

        value[e, d, t] = the branch series of e for the solve's analysis time    d a branch period of e's
                                                                                 include_stochastics group
                       = the realized branch's series                           otherwise (including a
                                                                                 solve without its own
                                                                                 stochastic branches, e.g. an
                                                                                 auto-spawned realized-dispatch
                                                                                 sibling)
        ∀ (d, t) of the solve's emit (steps_in_use)

    This is what the per-solve emit computes from ``pbt_*`` (and what the CSV seeds carry when the labels are
    silent).  A solve without its own stochastic branch periods (no active branch-anchor pairs) still takes
    the realized branch's value when one is designated for it -- a realized-dispatch sibling has no
    ``period__branch`` of its own, but its parent's realized ``solve_branch__time_branch`` rows are projected
    onto it (:meth:`_StochasticTimeSource.has_realized_branch_rows`), so the fold below still resolves the
    realized branch rather than the class default.  Only when NO realized branch is designated anywhere for
    this solve does owner decision #82(4) raise instead of silently falling back to the class default.
    Raises :class:`FlexToolConfigError` outside ``load_flextool`` (no active emit), when the emit frame is
    missing, and in that no-realized-branch case.  Rows sorted by the keys; Utf8 keys, Float64 values.
    """
    scope = _STOCHASTIC_TIME_SOURCE.get()
    if scope is None:
        raise FlexToolConfigError(
            f"{key[0]}.{key[1]}: stochastic-time values of "
            f"{', '.join('/'.join(e) for e in sorted(entities))} are folded per solve; they can only be read "
            "during load_flextool.")
    # Function-local import: input -> preprocess, kept out of the module import order.
    from flextool.engine.preprocess.params._branch import active_branch_anchor_pairs

    if active_branch_anchor_pairs() is None and not scope.has_realized_branch_rows():
        names = ", ".join("'" + "/".join(e) + "'" for e in sorted(entities))
        raise FlexToolConfigError(
            f"{key[0]} {names}, parameter '{key[1]}': the value is a stochastic forecast (a map over branch, "
            "analysis time and time), but this solve has no realized branch to take the value from: no row of "
            "its stochastic_branches says realized: yes, and no other solve hands its realized branch to this "
            "one (a solve that runs dispatch_realization_method deterministic hands none on). Either mark one "
            "branch realized: yes in this solve's stochastic_branches, or give the parameter a plain value "
            "instead of a forecast map. Check also which alternative of the scenario gives the value.")
    emit_cols = list(STOCHASTIC_TIME_PARAMS[key][1])
    dim_cols = list(entity_dim_columns)
    ents = pl.DataFrame([list(e) for e in sorted(entities)], schema={c: pl.Utf8 for c in emit_cols},
                        orient="row")
    return (scope.fold(key)
            .join(ents, on=emit_cols, how="semi")
            .rename(dict(zip(emit_cols, dim_cols)))
            .select(*dim_cols, "d", "t", "value")
            .sort(*dim_cols, "d", "t"))


def parameter_has_values(source: "InputSource", entity_class: str, parameter_name: str) -> bool:
    """Whether ``entity_class.parameter_name`` has any value (explicit, default, or a stochastic-time map):
    the shape-agnostic presence check for readers that only test for a value."""
    if stochastic_time_entities(source, entity_class, parameter_name):
        return True
    df = _try_parameter_frame(source, entity_class, parameter_name)
    return df is not None and df.height > 0
