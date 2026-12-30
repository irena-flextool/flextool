"""The :class:`InputSource` of a run: the frames of one scenario's input.

:class:`SpineDbReader` takes the entities, definitions and values from the input object
(:class:`~flextool.input_data.InputData`, read once per run) with the storages in the node vocabulary
(:func:`~flextool.engine.input._storage_step.with_storages`) and without the start-up arcs, and gives polars frames per
``(entity class, parameter)`` on demand.  It reads no database itself.

The reader holds the input object and no copy of its entities or values: a map is read in place
(:class:`~flextool.input_data.MapView`), and what is made of it is dropped with the frame.  A change of the input, such as
a solve that FlexTool adds, is a step that gives a new object (:mod:`~flextool.engine.input._input_steps`).  Callers
receive eager DataFrames, memoised for the reader's lifetime.

The value unrolling (value -> rows, period / time placement, the axis cast, materialisation) is the
:class:`~._unroll._ValueUnroll` mixin in ``_unroll``.
"""
from __future__ import annotations

import copy
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import polars as pl

from flextool.engine.input._input_steps import (
    DerivedSolve,
    rows_of,
    with_derived_solves,
    without_solve_values,
    without_startup_only_arcs,
)
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._spinedb_reader._unroll import (
    Row, _ValueUnroll, first_branch, keys_id, level_keys, renamed_levels,
)
from flextool.engine.input._storage_step import with_storages
from flextool.input_data import ArrayValue, Definition, InputData, MapValue, entity_columns, load_input
from flextool.spinedb_backend._axis_enums import (
    AxisContract,
    load_axis_contract,
)
from flextool.sqlite_url import sqlite_url_string


# ---------------------------------------------------------------------------
# SpineDbReader


def _without_null_entries(entity_class: str, frame: pl.DataFrame) -> pl.DataFrame:
    """*frame* without the null entries of the maps of a ``model``, ``solve`` or ``timeset`` parameter: they are no
    entries, as ``SolveConfig`` and ``TimelineConfig`` read them (a null time step length stops the run there)."""
    return frame.drop_nulls("value") if entity_class in ("model", "solve", "timeset") else frame


class SpineDbReader(_ValueUnroll):
    """Read a scenario's input as frames.

    Parameters
    ----------
    db_url : str
        Spine sqlite URL.  Bare paths are auto-prefixed with
        ``sqlite:///``.
    scenario : str
        The scenario to read.
    data : InputData | None
        The input of that scenario when the caller has loaded it (a run loads it once); ``None``: it is loaded here
        (:func:`flextool.input_data.load_input`).
    """

    # ------------------------------------------------------------------
    # Construction

    def __init__(
        self,
        db_url: str,
        scenario: str,
        *,
        axis_enums: dict[str, pl.Enum] | None = None,
        contract: AxisContract | None = None,
        data: InputData | None = None,
    ):
        url = str(db_url)
        if "://" not in url:
            url = sqlite_url_string(url)
        self._db_url = url
        self._scenario = scenario
        # Cast-on-emit: when ``axis_enums`` is supplied, every
        # frame returned by entities / parameter / parameter_explicit is
        # cast against the contract before return.  ``None`` keeps
        # Utf8 dim columns.
        self._axis_enums = axis_enums
        # The contract is needed unconditionally now: even when callers
        # don't opt into the axis-enum cast on dim columns, the
        # value-column dtype contract (parameter_value_dtypes) still
        # applies so Map leaves can be normalised to Float64 / Utf8 /
        # Boolean regardless of how the cells were authored in Spine.
        if contract is None:
            contract = load_axis_contract()
        self._contract = contract
        # Dedupe the "keys hit neither vocabulary" classification WARNING
        # to one per (entity_class, parameter_name) (spec §3.1).
        self._pt_classify_warned: set[tuple[str, str]] = set()
        # Memo of the parameter frames (:meth:`parameter`, :meth:`parameter_in_map_order`,
        # :meth:`parameter_explicit`, :meth:`parameter_for_entities`), keyed by (kind, class, parameter, entity
        # names or None).  A frame is a pure function of the input object, the axis enums, the contract and the
        # scenario; the object changes after construction only for the ``solve`` class (:meth:`_change_solves`),
        # which drops that class's frames, so a memoised frame stays valid for the reader's lifetime (one reader
        # serves every roll of a run).  Callers share the frame: never mutate it in place.
        self._frame_memo: dict[tuple, pl.DataFrame] = {}
        # The views of this reader (:meth:`without_entities`, :meth:`with_index_names`): they follow a change of its
        # input object (:meth:`_change_solves`).
        self._views: "weakref.WeakSet[SpineDbReader]" = weakref.WeakSet()
        # Memo of :meth:`run_memo` (solve-agnostic derived values, same lifetime argument).
        self._run_memo: dict[tuple, Any] = {}

        #: The storages of the scenario as the engine sees them (:class:`~.._storage_view.StorageView`).
        data, self.storage_view = with_storages(load_input(url, scenario) if data is None else data)
        self._data, self._startup_arcs = without_startup_only_arcs(data)
        # The rows of the parameters that a view reads in its own way (:meth:`_view_with_rows`).
        self._own_rows: dict[tuple[str, str], list[Row]] = {}

    def _rows(self, entity_class: str, parameter_name: str) -> list[Row]:
        """The explicit values of a parameter with their entities, nulls included."""
        own = self._own_rows.get((entity_class, parameter_name))
        return own if own is not None else [
            (entity, value) for entity, value, _table, _row in rows_of(self._data, entity_class, parameter_name)]

    def startup_arcs(self) -> pl.DataFrame:
        """``(unit, node, method)`` (Utf8) of the ``unit__inputNode`` arcs whose ``startup_input_method`` is
        ``startup_and_input`` or ``startup_only``, sorted; the ``startup_only`` arcs are hidden from
        :meth:`entities` and :meth:`parameter` (:func:`~.._input_steps.without_startup_only_arcs`)."""
        return pl.DataFrame(self._startup_arcs, schema=dict.fromkeys(("unit", "node", "method"), pl.Utf8), orient="row")

    # ------------------------------------------------------------------
    # Public diagnostics

    @property
    def db_url(self) -> str:
        return self._db_url

    @property
    def scenario(self) -> str:
        return self._scenario

    def __repr__(self) -> str:
        return f"SpineDbReader(db_url={self._db_url!r}, scenario={self._scenario!r})"

    # ------------------------------------------------------------------
    # Solves FlexTool makes from another solve (the realization solve, the solves of a 2-D period map)

    #: The ``solve`` parameters the engine-automatic realization solve ``<solve>__realized_dispatch`` does NOT take
    #: from its parent (:func:`_orchestration._guards._spawn_realized_dispatch_siblings`): it is a deterministic,
    #: fixed-capacity, monolithic dispatch over the parent's realized window, so it cannot invest, branch,
    #: decompose, contain solves or spawn a realization solve of its own.  Every other parameter row of the parent
    #: is copied (the realized window ``realized_periods``, the timesets, ``years_represented``, ``solve_mode``,
    #: ``new_stepduration``, the solver, ``scaling``, ...).
    #:
    #: The SolveConfig half of the same rule is ``_solve_config.REALIZATION_SOLVE_DROPS`` (in SolveConfig field
    #: names); the two are pinned against each other by ``tests/engine/test_realized_dispatch_coherence.py``.
    REALIZATION_SOLVE_DROPPED_PARAMS: tuple[str, ...] = (
        "invest_periods",
        "realized_invest_periods",
        "plans_to_lower_solve_periods",
        "stochastic_branches",
        "invest_solve_branching_method",
        "decomposition",
        "benders_max_iter",
        "benders_tolerance",
        "benders_in_out_weight",
        "contains_solves",
        "dispatch_realization_method",
        # Never run (item 236); SolveConfig does not copy it either.
        "solver_precommand",
    )

    def register_derived_solve(
        self,
        parent_name: str,
        new_name: str,
        *,
        drop: Iterable[str] = (),
        replace: "dict[str, Any] | None" = None,
    ) -> None:
        """Register *new_name* as a ``solve`` entity whose parameter values are those of *parent_name*.

        A solve FlexTool makes from another one (the realization solve, a solve of a 2-D period map) must be a
        real solve for the per-solve override chain (:func:`_solve_in_spine` -> ``True``): the reader-side
        lookups filter by the active solve's name, and a name that is not a ``solve`` entity reads nothing (the
        synthetic ``<base>_<anchor>`` fallback covers only the period lists).

        The solve gets every ``solve`` parameter value of the parent (the same numbers and keys), except those of the
        parameters in *drop* (no value) and in *replace* (``{parameter: value}``; ``None`` = no value).
        Idempotent: a second call for a registered name is a no-op.  Raises :class:`FlexToolConfigError` when the
        ``solve`` class, *parent_name* or a parameter of *drop* / *replace* is absent.
        """
        self.register_derived_solves([DerivedSolve(parent_name, new_name, tuple(drop), replace or {})])

    def register_derived_solves(self, solves: Iterable[DerivedSolve]) -> None:
        """:meth:`register_derived_solve` for several solves, in their order, as one change of the input."""
        self._change_solves(with_derived_solves(self._data, solves))

    def remove_solve_values(self, parameters: Mapping[str, Iterable[str]]) -> None:
        """Remove the values of these ``solve`` *parameters*, by solve.

        Used for a solve whose 2-D period maps FlexTool has split into solves of their own: the solve itself
        does not run, and its 2-D rows would put a map next to the split solves' period arrays in one
        parameter frame."""
        self._change_solves(without_solve_values(self._data, parameters))

    def _change_solves(self, data: InputData) -> None:
        """Read *data* from now on, which differs in the ``solve`` class only: the frames of that class go, and the
        views of this reader follow."""
        self._data = data
        for key in [k for k in self._frame_memo if k[1] == "solve"]:
            del self._frame_memo[key]
        for view in list(self._views):
            view._change_solves(data)

    # ------------------------------------------------------------------
    # InputSource Protocol — entities

    def entities(self, entity_class: str) -> pl.DataFrame:
        if entity_class not in self._data.classes:
            # Unknown class — empty frame with a sensible schema.
            return pl.DataFrame(schema={"name": pl.Utf8})
        frame = self._entities_frame_raw(entity_class)
        if not frame.height:
            return frame
        return self._maybe_cast_frame(
            frame,
            entity_class=entity_class,
            parameter_name=None,
        )

    # ------------------------------------------------------------------
    # InputSource Protocol — parameter

    def parameter_default(self, entity_class: str, parameter_name: str) -> Any:
        definition = self._data.definitions.get((entity_class, parameter_name))
        return None if definition is None else definition.default

    # ------------------------------------------------------------------
    # Raw per-level index_name labels for a parameter.
    #
    # Used by :func:`flextool.engine.input._param_shapes.resolve_param_shape`
    # to validate the parameter's shape against an explicit allow-list
    # (per the user's directive "read from database the dimensionality
    # of the parameter" + "read the dimension index label from the
    # database").
    #
    # Returns the list of raw ``Map.index_name`` labels per nesting
    # depth: empty list for scalars; one entry per Map level for
    # n-dim Maps.  Labels are returned exactly as the DB authored them
    # (no normalisation, no canonical default substitution) so the
    # caller can detect "wrong index_name" and raise loudly.
    #
    # An array has the single label ``""``: not valid for the
    # registry-routed parameters today, but rejecting it with an
    # accurate label is better than silently treating it as a Map.
    def parameter_shape_info(self, entity_class: str,
                              parameter_name: str) -> "list[str | None]":
        definition = self._definition(entity_class, parameter_name)
        rows = self._rows(entity_class, parameter_name)

        # Spec fix_map_reading.md §3.2 — for PERIOD_TIME_PARAMS keys return
        # the canonical-order union of the per-row classified axes
        # (``["period"]`` / ``["time"]`` / ``["period", "time"]``) via the
        # shared classifier, so the resolver sees every row's semantics
        # rather than just the deepest row's raw label.  Falls back to the
        # legacy deepest-wins path when classification is not possible
        # (no enums + silent labels, etc.).
        if self._period_time_placement(entity_class, parameter_name, rows):
            non_null = [(entity, v) for entity, v in rows if v is not None]
            if non_null:
                rows_axes = self._classify_pt_rows(
                    non_null, entity_class, parameter_name,
                )
                if rows_axes is not None:
                    union: list[str | None] = []
                    if any("period" in path for path in rows_axes):
                        union.append("period")
                    if any("time" in path for path in rows_axes):
                        union.append("time")
                    return union

        # Probe the deepest-nested row to capture the widest schema.
        # Spine schema invariant: all rows for a parameter under a
        # scenario share the same shape, but we're defensive in case
        # a fixture mixes shapes (the resolver caller will raise on
        # ambiguity downstream).
        deepest: list[str | None] = []
        for _entity, v in rows:
            cand = self._index_name_path(v)
            if len(cand) > len(deepest):
                deepest = cand
        if deepest:
            return deepest
        # No explicit rows — inspect the parameter's default_value (the
        # schema default may itself be a Map).  Otherwise treat as
        # scalar (depth 0).
        default = definition.default
        if default is not None:
            return self._index_name_path(default)
        return []

    def parameter_shape_variants(self, entity_class: str,
                                  parameter_name: str,
                                  ) -> "set[tuple[str, ...]]":
        """Return the distinct per-row classified axis paths for a
        PERIOD_TIME_PARAMS parameter (spec fix_map_reading.md §3.2).

        Each element is a tuple of canonical axis labels
        (``("period",)`` / ``("time",)`` / ``("period", "time")`` /
        ``()`` for scalar).  Returns an empty set for parameters that are
        not PERIOD_TIME_PARAMS keys, or when classification is not
        possible (no enums + silent labels) — in both cases the resolver
        falls back to its combined-shape allow-list check.
        """
        definition = self._definition(entity_class, parameter_name)
        rows = self._rows(entity_class, parameter_name)
        if not self._period_time_placement(entity_class, parameter_name, rows):
            return set()
        non_null = [(entity, v) for entity, v in rows if v is not None]
        if not non_null:
            # No explicit rows — the parameter resolves from its default.
            default = definition.default
            if default is None:
                return set()
            axes = self._classify_pt_path(
                default,
                entity_class=entity_class,
                entity_name="<default>",
                parameter_name=parameter_name,
            )
            if any(a is None for a in axes):
                return set()
            return {tuple("time" if a == "t" else "period" for a in axes)}
        rows_axes = self._classify_pt_rows(
            non_null, entity_class, parameter_name,
        )
        if rows_axes is None:
            return set()
        return set(rows_axes)

    def parameter_index_label_paths(self, entity_class: str,
                                    parameter_name: str) -> "set[tuple[str | None, ...]]":
        """The distinct raw ``index_name`` paths of the parameter's explicit values (the default's when it
        has none); ``()`` for a scalar.  Walks the raw labels only, so it never raises on a label the
        period / time classifier rejects (e.g. ``branch`` of a stochastic-time map)."""
        default = self._definition(entity_class, parameter_name).default
        values = [v for _entity, v in self._rows(entity_class, parameter_name) if v is not None]
        if not values and default is not None:
            values = [default]
        return {tuple(self._index_name_path(v)) for v in values}

    def parameter_entity_label_paths(self, entity_class: str, parameter_name: str,
                                     ) -> "dict[tuple[str, ...], tuple[str | None, ...]]":
        """The raw ``index_name`` path of each entity's explicit value (entity = its class-dim value tuple,
        ``(name,)`` for a 0-dim class); ``()`` for a scalar.  Like :meth:`parameter_index_label_paths` it walks
        the raw labels only, so it never raises on a label the period / time classifier rejects; it tells the
        resolver which entities author a stochastic-time (depth 3) value."""
        self._definition(entity_class, parameter_name)
        return {entity: tuple(self._index_name_path(v)) for entity, v in self._rows(entity_class, parameter_name)
                if v is not None}

    def explicit_values(self, entity_class: str, parameter_name: str) -> dict[tuple[str, ...], Any]:
        """The explicit value of each entity (its class-dim value tuple), as the input object has it: a number, a text,
        a boolean, a ``MapValue``, an ``ArrayValue``, or ``None`` for a null."""
        self._definition(entity_class, parameter_name)
        return dict(self._rows(entity_class, parameter_name))

    def _period_time_placement(self, entity_class: str, parameter_name: str,
                               rows: list[Row]) -> bool:
        """Whether the rows of ``entity_class.parameter_name`` are placed by the period / time classifier: a
        :data:`._param_shapes.PERIOD_TIME_PARAMS` key, unless it is a :data:`._param_shapes.LADDER_PARAMS` key whose
        rows are all ladders (a tier level named ``tier``; read positionally like the commodity ladders).  Ladder
        and period / time rows of one parameter cannot share a frame: the fee reader reads each kind on its own view
        (:func:`._param_shapes.resolve_ladder_param`), so meeting both here raises."""
        from flextool.engine.input._param_shapes import LADDER_PARAMS, PERIOD_TIME_PARAMS, is_ladder_path
        key = (entity_class, parameter_name)
        if key not in PERIOD_TIME_PARAMS:
            return False
        if key not in LADDER_PARAMS:
            return True
        ladder = [is_ladder_path(tuple(self._index_name_path(v))) for _entity, v in rows if v is not None]
        if not any(ladder):
            return True
        if all(ladder):
            return False
        raise FlexToolConfigError(
            f"{entity_class}.{parameter_name}: internal error -- fee ladders and period / time values read in one "
            "frame; read the parameter through resolve_ladder_param.")

    def without_entities(self, entity_class: str, parameter_name: str,
                         entities: "Iterable[tuple[str, ...]]") -> "SpineDbReader":
        """A view of this reader in which ``entities`` (class-dim value tuples) have no value of
        ``entity_class.parameter_name``: a shallow copy whose value rows lack theirs for that one parameter.

        The input object is shared; the two memos are fresh, as their values were built from the full rows.  The resolver reads a parameter whose stochastic-time entities
        come from the solve's emit through such a view (:func:`._param_shapes.resolve_param_shape`).
        """
        self._definition(entity_class, parameter_name)
        drop = {tuple(e) for e in entities}
        return self._view_with_rows((entity_class, parameter_name), [
            (entity, v) for entity, v in self._rows(entity_class, parameter_name) if entity not in drop])

    def outer_keys(self, entity_class: str, parameter_name: str,
                   entities: "Iterable[tuple[str, ...]]") -> "Iterator[tuple[list[tuple[str, ...]], list[str]]]":
        """``(entities, keys)`` for each distinct key list among the maps of *entities* (class-dim value tuples): the keys of
        the first level as text, straight from the values, with no frame.  One list exists at a time.  Maps whose
        index names or lower levels differ come apart, also when these keys are the same."""
        self._definition(entity_class, parameter_name)
        wanted = set(entities)
        alike: "dict[int, tuple[list[tuple[str, ...]], Any]]" = {}
        for entity, v in self._rows(entity_class, parameter_name):
            if entity in wanted:
                alike.setdefault(keys_id(v), ([], v))[0].append(entity)
        return ((same, level_keys(v)) for same, v in alike.values())

    def with_index_names(self, entity_class: str, parameter_name: str,
                         names: "dict[tuple[str, ...], tuple[str, ...]]") -> "SpineDbReader":
        """A view of this reader in which the map of each entity of *names* (class-dim value tuples) has these index names,
        one per level; the maps of this reader keep theirs (:func:`._param_shapes._unnamed.named_view`)."""
        self._definition(entity_class, parameter_name)
        return self._view_with_rows((entity_class, parameter_name), [
            (entity, renamed_levels(v, names[entity]) if entity in names else v)
            for entity, v in self._rows(entity_class, parameter_name)])

    def _view_with_rows(self, key: tuple[str, str], rows: list[Row]) -> "SpineDbReader":
        """A shallow copy whose value rows of the (class, parameter) *key* are *rows*, with memos of its own."""
        view = copy.copy(self)
        view._own_rows = {**self._own_rows, key: rows}
        view._run_memo = {}
        view._frame_memo = {}
        view._views = weakref.WeakSet()
        self._views.add(view)
        return view

    def run_memo(self, key: tuple, factory: Callable[[], Any]) -> Any:
        """``factory()``, memoised on the reader for its lifetime under ``key``.

        For values derived from this reader's parameter data that do not depend on the solve, so that
        callers running in every roll of a run (one reader serves every roll) compute them once.  The
        caller guarantees that the value is solve-agnostic (e.g. it classifies silent Map labels against
        the cascade-wide axis vocabulary, not a solve's ``dt``).
        """
        if key not in self._run_memo:
            self._run_memo[key] = factory()
        return self._run_memo[key]

    @staticmethod
    def _index_name_path(v: Any) -> "list[str | None]":
        """The raw index names of *v*, one per level, along its first branch that holds a value; ``""`` for an array
        and none for a scalar.  Used by :meth:`parameter_shape_info`.

        Differs from :meth:`_discover_index_cols` in that it returns
        the raw DB labels (``None`` / empty when unset) instead of the
        canonical defaults — that's the whole point of the shape
        resolver path.

        *v* is a value of the input object or a Spine one: the storage view of the input derivation and the Excel
        export ask with theirs.
        """
        from spinedb_api.parameter_value import (
            Map, TimeSeries, Array,
        )
        out: list[str | None] = []
        cur = v
        while isinstance(cur, (MapValue, Map)):
            out.append(cur.index_name if cur.index_name else None)
            if (cur.size if isinstance(cur, MapValue) else len(cur.values)) == 0:
                return out
            cur = first_branch(cur)
        if isinstance(cur, TimeSeries):
            out.append("time")
        elif isinstance(cur, (ArrayValue, Array)):
            out.append("")
        return out

    def parameter_explicit(self, entity_class: str,
                             parameter_name: str) -> pl.DataFrame:
        """Like :meth:`parameter` but suppresses default-broadcast rows.

        Returns ONLY entities that have a row in the parameter_value
        table for the active scenario — i.e. an explicit override.  The
        Spine schema default never appears.

        Useful for helpers that mirror flextool's preprocessing
        ``p_unit.get(name, None)`` semantic, where "absent" must remain
        distinguishable from "present with the default value".
        """
        self._definition(entity_class, parameter_name)
        key = ("explicit", entity_class, parameter_name, None)
        hit = self._frame_memo.get(key)
        if hit is None:
            hit = self._frame_memo[key] = self._explicit_frame(entity_class, parameter_name)
        return hit

    def _explicit_frame(self, entity_class: str, parameter_name: str) -> pl.DataFrame:
        """The :meth:`parameter_explicit` frame (not memoised)."""
        ent_cols = entity_columns(self._data.classes[entity_class].dimensions)
        rows = self._rows(entity_class, parameter_name)
        frame, index_cols = self._unroll_rows(
            rows, ent_cols, parameter_name, entity_class=entity_class,
        )
        frame = _without_null_entries(entity_class, frame)
        if frame.height:
            frame = self._finalize(frame.lazy(), ent_cols + index_cols)
        return self._maybe_cast_frame(
            frame,
            entity_class=entity_class,
            parameter_name=parameter_name,
        )

    def parameter(self, entity_class: str, parameter_name: str) -> pl.DataFrame:
        return self._memo_frame("parameter", entity_class, parameter_name)

    def parameter_in_map_order(self, entity_class: str, parameter_name: str) -> pl.DataFrame:
        """:meth:`parameter` with each entity's rows in the order of its own value (the keys of a Map, the items of
        an Array) instead of sorted by the index columns.  An ordered index (the steps of a timeline, the periods
        of a solve's map) is a list: its labels need not sort as text in that order (``t9`` before ``t10``)."""
        return self._memo_frame("map_order", entity_class, parameter_name)

    def parameter_for_entities(self, entity_class: str, parameter_name: str,
                               entity_names: Iterable[str]) -> pl.DataFrame:
        """:meth:`parameter` restricted to the entities named in
        *entity_names*: only their values are unrolled, so a few small
        values of a parameter whose other entities hold long time series
        cost a few small unrolls, not the whole table.

        The frame is built from the named entities' rows alone, so its
        index columns are discovered from those rows only (the same frame
        :meth:`parameter` returns when no other entity has a value).
        """
        return self._memo_frame("entities", entity_class, parameter_name, frozenset(entity_names))

    def _memo_frame(self, kind: str, entity_class: str, parameter_name: str,
                    names: "frozenset[str] | None" = None) -> pl.DataFrame:
        """The frame of :meth:`parameter` (*kind* ``"parameter"``), :meth:`parameter_in_map_order`
        (``"map_order"``) or :meth:`parameter_for_entities` (``"entities"``, *names*), memoised in
        ``_frame_memo`` (see ``__init__``)."""
        definition = self._definition(entity_class, parameter_name)
        key = (kind, entity_class, parameter_name, names)
        hit = self._frame_memo.get(key)
        if hit is not None:
            return hit
        rows = self._rows(entity_class, parameter_name)
        if names is not None:
            rows = [row for row in rows if "__".join(row[0]) in names]
        frame = self._parameter_frame(definition, rows, entity_names=names, map_order=kind == "map_order")
        self._frame_memo[key] = frame
        return frame

    def _definition(self, entity_class: str, parameter_name: str) -> Definition:
        if entity_class not in self._data.classes:
            raise KeyError(f"unknown entity_class {entity_class!r}")
        definition = self._data.definitions.get((entity_class, parameter_name))
        if definition is None:
            raise KeyError(f"unknown parameter ({entity_class!r}, {parameter_name!r})")
        return definition

    def _parameter_frame(self, definition: Definition, rows: list[Row], *,
                         entity_names: "frozenset[str] | None" = None,
                         map_order: bool = False,
                         ) -> pl.DataFrame:
        """Assemble the :meth:`parameter` frame from *rows*; a scalar
        default is broadcast over the class's entities, or over
        *entity_names* only when given.  With *map_order* an indexed
        value keeps its own order (:meth:`parameter_in_map_order`)."""
        entity_class, parameter_name = definition.entity_class, definition.name
        ent_cols = entity_columns(self._data.classes[entity_class].dimensions)
        default = definition.default

        # Step 1 — unroll the rows.  The shape depends on the values' runtime types (scalar / Map / Array).
        values, index_cols = self._unroll_rows(
            rows, ent_cols, parameter_name, entity_class=entity_class,
        )
        v_lf = _without_null_entries(entity_class, values).lazy()

        # Step 2 — apply the §4.5 default policy lazily.
        index_sort = ent_cols if map_order else ent_cols + index_cols
        if default is None:
            # None-skip: return rows as-is.
            frame = self._finalize(v_lf, index_sort, maintain_order=map_order)
            return self._maybe_cast_frame(
                frame,
                entity_class=entity_class,
                parameter_name=parameter_name,
            )

        if not index_cols:
            # Scalar-default + scalar-parameter → broadcast.  Build the
            # entities frame from the raw cache (not via self.entities())
            # so the join keys stay Utf8 — casting happens once at the
            # end against the joined frame.
            E = self._entities_frame_raw(entity_class, entity_names).lazy()
            joined = (E.join(v_lf, on=ent_cols, how="left")
                       .with_columns(pl.col("value").fill_null(default)))
            frame = self._finalize(joined, ent_cols)
            return self._maybe_cast_frame(
                frame,
                entity_class=entity_class,
                parameter_name=parameter_name,
            )

        # Scalar-default + indexed-parameter → return overrides only;
        # the default is consumed via parameter_default() upstream.
        frame = self._finalize(v_lf, index_sort, maintain_order=map_order)
        return self._maybe_cast_frame(
            frame,
            entity_class=entity_class,
            parameter_name=parameter_name,
        )

    def _entities_frame_raw(self, entity_class: str, names: "frozenset[str] | None" = None) -> pl.DataFrame:
        """The Utf8 frame of the active entities of the class, or of those named in *names*, sorted.

        Not cast to the axis enums, so that :meth:`parameter` joins Utf8 keys with Utf8 keys (polars does not coerce
        Utf8 and Enum join keys); :meth:`entities` casts it."""
        cols = entity_columns(self._data.classes[entity_class].dimensions)
        found = [entity for entity in self._data.entities(entity_class) if names is None or "__".join(entity) in names]
        return pl.DataFrame(found, schema=dict.fromkeys(cols, pl.Utf8), orient="row").sort(cols)
