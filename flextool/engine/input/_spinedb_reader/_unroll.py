"""Unrolling the values of the DB reader into rectangular rows: the :class:`_ValueUnroll` mixin of
:class:`~flextool.engine.input._spinedb_reader.SpineDbReader` places the levels of each row's value in index columns (the
period / time levels of the ``PERIOD_TIME_PARAMS`` parameters row by row), makes the frame from the columns of the input
object where they hold all of it and value by value (a scalar, ``MapValue`` or ``ArrayValue``) where they do not, casts it
against the axis contract and materialises it."""
from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

import numpy as np
import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import ArrayValue, MapValue, MapView, UnreadValue
from flextool.spinedb_backend._axis_enums import (
    FlexDataIntegrityError,
    cast_against_contract,
)

_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers


# Default canonical column names per spec §4.2.  Used when a `Map.index_name`
# is empty / generic.  Probed in order of nesting depth so the topmost
# (period) gets the first slot.
_DEFAULT_INDEX_NAMES = ("period", "tier", "branch", "t", "sub_index")
#: Index columns of a parameter whose levels are read under fixed names whatever the authored ``index_name`` (by
#: depth).  The part-load curve's load level is the non-dim float column ``load`` (never an axis column, so a float
#: key is never cast or trimmed against an axis vocabulary); level 1 of a curve per period is ``period``; its
#: authored names are checked first (``_param_shapes._label_path_problem``).  The maps of the time structure have one
#: level each, whose meaning the parameter gives: their index name is the user's free text.
_FIXED_INDEX_COLS: dict[str, dict[int, tuple[str, ...]]] = {
    "period_timeset": {1: ("period",)},
    "timeset_duration": {1: ("t",)},
    "timestep_duration": {1: ("t",)},
    "piecewise_linear_efficiency": {1: ("load",), 2: ("period", "load")},
}


def first_branch(level: MapValue) -> Any:
    """The value of a non-empty map level that tells the depth and the labels of the levels below it: the first one,
    an empty map passed over where it can be (it holds no value, so it says nothing about them)."""
    values = (level.at(position) for position in range(level.size))
    return next((v for v in values if not (isinstance(v, MapValue) and v.size == 0)), level.at(0))


#: A value of a parameter with its entity (the name, or the names of the elements).
Row = tuple[tuple[str, ...], Any]


def keys_id(value: Any) -> int:
    """The same only for maps with the same keys (as a rule all series of a model share theirs)."""
    return value.keys_id if isinstance(value, MapView) else id(value)


def level_keys(value: Any) -> "list[str]":
    """The keys of the first level of an indexed *value*, as the texts that the unrolled frame has."""
    return [str(key) for key in value.indexes]


def renamed_levels(value: Any, names: "tuple[str, ...]") -> Any:
    """The map *value* with the index *names*, one per level."""
    if not names or not isinstance(value, MapValue):
        return value
    if isinstance(value, MapView):
        return value.renamed(names)
    values = [renamed_levels(v, names[1:]) for v in value.values] if len(names) > 1 else value.values
    return MapValue(names[0], value.key_type, value.indexes, values)


def _has_branches(values: list) -> bool:
    """Whether a map's *values* hold a map (their types are looked at once per level, not per leaf)."""
    return any(issubclass(t, MapValue) for t in set(map(type, values)))


def _read(value: Any, entity_class: str, entity: "tuple[str, ...]", parameter_name: str) -> Any:
    """*value*, unless it is one that the input object did not read: the input checks refuse those before a run gets
    here."""
    if isinstance(value, UnreadValue):
        value.refuse()
        raise FlexToolConfigError(
            f"{entity_class} {', '.join(entity)!r}, parameter {parameter_name!r}: FlexTool does not read a value of this type "
            "(a time pattern, a date-time or duration, a time series that repeats or ignores the year, or an array "
            "inside a map).")
    return value


class _ValueUnroll:
    """:class:`~flextool.engine.input._spinedb_reader.SpineDbReader` methods that turn values into frames."""

    def _maybe_cast_frame(
        self,
        frame: pl.DataFrame,
        *,
        entity_class: str,
        parameter_name: str | None,
    ) -> pl.DataFrame:
        """Cast *frame* against the configured axis enums + contract.

        When the reader was constructed with ``axis_enums=None``
        (default), the frame passes through unchanged.  When ``axis_enums`` is non-None, every dim
        column resolved via :meth:`AxisContract.column_to_axis` is
        cast strictly; a vocabulary miss raises
        :class:`FlexDataIntegrityError` with
        ``(parameter, entity_class, scenario)`` threaded as the
        origin breadcrumb.

        For 0-dim entity frames whose single column is
        ``name``, cast that column against the axis whose source class
        is ``entity_class`` (looked up in the contract).  Without this
        hook the ``name`` column remains Utf8 and every downstream
        ``pl.col("name").alias("p")`` produces a Utf8 ``p`` that mixes
        SchemaError-fully with the Enum-typed cascade.
        """
        if self._axis_enums is None:
            return frame
        # Pre-cast: handle entity-class element columns.  For 0-dim
        # classes the single column is ``name``; for n-dim relationships
        # the columns are the dim-class names (``unit``, ``node``,
        # ``node_1``, ``node_2``, ``connection`` …).  Each such column
        # carries entities of its dim class, so we cast against the
        # axis whose source claims that class.
        if self._contract is not None:
            element_casts: list[pl.Expr] = []
            for col in frame.columns:
                if col == "name":
                    axis = self._axis_for_entity_class(entity_class)
                elif col == "value":
                    # ``value`` is data, never a dim column.
                    axis = None
                else:
                    # ``unit``, ``node``, ``connection``, … — element of
                    # a relationship class.  Strip a trailing ``_N``
                    # disambiguator (``node_1`` / ``node_2`` → ``node``).
                    base = col.rsplit("_", 1)[0] if (
                        "_" in col and col.rsplit("_", 1)[1].isdigit()
                    ) else col
                    axis = self._axis_for_entity_class(base)
                if axis is None:
                    continue
                target = self._axis_enums.get(axis.name)
                if target is None or frame.schema[col] == target:
                    continue
                # Polars' numeric → Enum cast interprets the source value
                # as a POSITIONAL INDEX into the enum's categories.  When
                # the source column is numeric (e.g. a Spine 1d_map with
                # numeric keys whose level was labelled "constraint" /
                # other axis-synonym name), casting to the matching axis
                # enum would silently produce category-by-position
                # tokens.  Skip the cast — numeric columns are never dim
                # columns under this contract.
                if frame.schema[col].is_numeric():
                    continue
                element_casts.append(
                    pl.col(col).cast(target, strict=False)
                )
            if element_casts:
                frame = frame.with_columns(element_casts)
        # Scenario-trim Map-inner-key noise.  When the reader is
        # bound to a scenario filter, the axis enums (e.g. ``d``
        # period) reflect only the scenario-active tokens.  Map
        # parameters may carry inner keys that exist in the broader
        # DB but were authored outside the active scenario — those
        # rows must be silently dropped so the strict cast below
        # succeeds.  Entity-reference columns
        # (source_type=="entity_class"/"entity_class_union") are
        # vocab-correct by construction (the backend pre-filtered
        # them), so any out-of-vocab token there is a true typo and
        # must still raise.
        if self._scenario is not None and self._contract is not None:
            drop_mask: pl.Series | None = None
            for col in frame.columns:
                axis = self._contract.column_to_axis(col)
                if axis is None or axis.source_type != "parameter_keys":
                    continue
                dtype = self._axis_enums.get(axis.name)
                if dtype is None:
                    continue
                if frame.schema[col].is_numeric():
                    continue
                keys = frame[col].cast(pl.Utf8)
                col_mask = (keys.is_not_null() & (keys != "") & ~keys.is_in(dtype.categories.implode())).fill_null(False)
                if not col_mask.any():
                    continue
                drop_mask = (
                    col_mask if drop_mask is None else (drop_mask | col_mask)
                )
            if drop_mask is not None:
                frame = frame.filter(~drop_mask)
        origin = {
            "parameter": parameter_name,
            "entity": entity_class,
            "scenario": self._scenario,
        }
        return cast_against_contract(
            frame,
            contract=self._contract,
            axis_enums=self._axis_enums,
            origin=origin,
        )

    def _axis_for_entity_class(self, entity_class: str):
        """Return the contract axis whose source includes *entity_class*.

        Walks the contract's axes for ``source_type == "entity_class"``
        matching ``entity_class`` directly, or ``source_type ==
        "entity_class_union"`` whose list includes ``entity_class``.
        Returns the first matching :class:`AxisSpec`; ``None`` when no
        axis claims this class (synthetic classes, methods, etc.).

        When two axes claim the same class (e.g. ``node`` is sourced
        by both ``n`` directly AND by ``e`` (the entity union)), the
        single-class axis wins — its enum is narrower and more
        precise than the union.
        """
        if self._contract is None:
            return None
        single: object | None = None
        union: object | None = None
        for axis in self._contract.axes:
            if axis.source_type == "entity_class":
                if axis.source == entity_class:
                    single = axis
            elif axis.source_type == "entity_class_union":
                if entity_class in (axis.source or []):
                    if union is None:
                        union = axis
        return single if single is not None else union

    # ------------------------------------------------------------------
    # Unrolling the per-row blob into rectangular rows

    def _unroll_rows(
        self,
        rows: list[Row],
        ent_cols: list[str],
        parameter_name: str,
        *,
        entity_class: str,
    ) -> tuple[pl.DataFrame, list[str]]:
        """The frame of the (entity, value) pairs *rows*, a row per scalar leaf in the order of the pairs and
        their maps, and its index columns (uniform across the parameter's rows).

        Dim columns leave as Utf8; the caller's ``_maybe_cast_frame`` (i.e.
        :func:`flextool.spinedb_backend._axis_enums.cast_against_contract`)
        applies the contract-axis Enum cast with its
        (parameter, entity, scenario) error breadcrumbs.  Don't wire
        enum dtypes here — keep the construction step orthogonal to
        the enum cast.
        """
        # Drop explicitly-null parameter values before shape discovery.
        #
        # A Spine ``null`` value (``None``) carries no data — it is how a
        # higher-priority alternative *clears* a value set in the base
        # alternative (e.g. ``S4_Dry`` nulling out a base Map on
        # ``node.constraint_invested_capacity_coeff``).  Such a row must
        # resolve to "unset" for that entity, NOT to a value-less scalar
        # row.  Left in place, a scalar-``None`` row overriding a base
        # Map makes index discovery see no index column (a scalar
        # discovers ``[]``); the frame then comes back as ``[name,
        # value]`` and the downstream shape resolver (e.g.
        # ``_resolve_constraint_index_col``) raises on the missing index
        # axis.  Routing whole-null values to absence instead makes them
        # behave exactly like an unset parameter — already the common,
        # well-handled case (most parameters are absent in most
        # scenarios; every consumer guards ``df.height == 0``).
        #
        # SCOPE: this drops only a *whole* null value (``v is None``),
        # never a null *leaf* inside a map — a map is an object (not
        # ``None``) and passes through untouched, so a Map's key-set /
        # domain is never silently shrunk here.  A null leaf inside a Map does not trigger the
        # bug anyway: the sibling structure still yields the index
        # column, so the shape resolver is satisfied.  Dropping whole-
        # null rows here (before discovery) is lossless for index
        # discovery because a scalar ``None`` contributes no index
        # column regardless (``_discover_index_cols(None) == []``).
        rows = [(entity, v) for entity, v in rows if v is not None]
        if not rows:
            return self._frame_of_lists({}, ent_cols, [], None), []

        # Which index column each level of each row's value goes to.  Spec fix_map_reading.md §3.1: the rows of the
        # dual-axis + period-only registry parameters are placed one by one -- each Map level is classified as
        # ``period`` or ``t`` (by index_name, or by value domain against the global axis vocabulary for silent
        # labels) and goes to its OWN canonical column, so a ``Map(period)`` row and a ``Map(time)`` row of the same
        # parameter do not collide by position.  When nothing can be classified (no enums + silent labels, etc.)
        # and for all other parameters, the levels go by position.
        placed = (self._place_period_time_rows(rows, parameter_name, entity_class)
                  if self._period_time_placement(entity_class, parameter_name, rows) else None)
        if placed is not None:
            index_cols, level_cols = placed
        else:
            # Discover index columns from the widest-shaped row (spec
            # §5.2.5).  In practice flextool's params don't mix shapes
            # within one scenario — but we're defensive.
            index_cols = []
            for _entity, v in rows:
                cand = self._discover_index_cols(v, parameter_name, ent_cols)
                if len(cand) > len(index_cols):
                    index_cols = cand
            level_cols = [index_cols] * len(rows)

        # Apply the contract dtype only to parameters that contain at
        # least one Spine Map row.  Map is the only shape where Spine
        # silently drops type information (cells may be authored as
        # the string "1" instead of the float 1.0), so this is the
        # only path that needs the contract's lenient coerce.
        #
        # Other shapes bypass the contract:
        #
        # * Scalars (``str`` / ``float`` / ``bool``) have the right type
        #   already.  Forcing the contract default of ``Float64`` here
        #   would reject every scalar string parameter (e.g.
        #   ``node.node_type``).
        # * ``Array`` — every FlexTool Array parameter holds Utf8
        #   leaves (period names, solve names, CLI args).  None are
        #   numeric, so the contract default would reject them
        #   (e.g. ``model.solves`` = ``["y2020_2day_dispatch", ...]``).
        leaf_dtype = None
        if any(isinstance(v, MapValue) for _, v in rows):
            leaf_dtype = self._contract.value_dtype_for(entity_class, parameter_name)
        if leaf_dtype == pl.Float64:
            frame = self._frame_of_columns(rows, ent_cols, index_cols, level_cols)
            if frame is not None:
                return frame, index_cols

        columns: dict[str, list] = {name: [] for name in ent_cols + index_cols + ["value"]}
        for (entity, v), cols in zip(rows, level_cols):
            value = _read(v, entity_class, entity, parameter_name)
            if placed is None:
                self._unroll_value(value, index_cols, columns, ent_cols, entity, [])
            else:
                self._emit_pt_value(value, cols, 0, {}, columns, ent_cols, entity, index_cols)
        if leaf_dtype is not None:
            self._coerce_value_column(
                columns, ent_cols, index_cols,
                leaf_dtype=leaf_dtype,
                entity_class=entity_class,
                parameter_name=parameter_name,
            )
        else:
            sample = next(
                (x for x in columns["value"] if x is not None), None,
            )
            if isinstance(sample, bool):
                leaf_dtype = pl.Boolean
            elif isinstance(sample, (int, float)):
                leaf_dtype = pl.Float64
            elif isinstance(sample, str):
                leaf_dtype = pl.Utf8
        return self._frame_of_lists(columns, ent_cols, index_cols, leaf_dtype), index_cols

    @staticmethod
    def _frame_of_lists(columns: dict[str, list], ent_cols: list[str], index_cols: list[str],
                        leaf_dtype: pl.DataType | None) -> pl.DataFrame:
        """The frame of the per-column lists; without a row the index columns are Utf8."""
        if not columns or not columns["value"]:
            return pl.DataFrame(schema={**dict.fromkeys(ent_cols + index_cols, pl.Utf8), "value": leaf_dtype or pl.Float64})
        # ``strict=False`` preserves the tolerance of the pre-columnar
        # ``pl.DataFrame(list_of_dicts)`` constructor for heterogeneous
        # Map-index columns (e.g. solve.invest_periods with mixed
        # String / Int64 indexes across entities).
        overrides = {"value": leaf_dtype} if leaf_dtype is not None else None
        return pl.DataFrame(columns, schema_overrides=overrides, strict=False)

    @staticmethod
    def _frame_of_columns(
        rows: list[Row],
        ent_cols: list[str],
        index_cols: list[str],
        level_cols: list[list[str]],
    ) -> pl.DataFrame | None:
        """The frame of *rows* straight from the columns of the input object: the entity names repeated, each key list
        laid out once (*level_cols*: the index column of each level, per row) and the numbers in slices.

        ``None``, so that the caller goes value by value, unless every value is a number or a map that its columns
        hold completely (:meth:`~flextool.input_data.MapView.number_columns`) with an index column for each level,
        and the keys of an index column are all texts or all numbers."""
        if len({*ent_cols, *index_cols, "value"}) < len(ent_cols) + len(index_cols) + 1:
            return None
        layouts: list[tuple] = []  # per row: the key list and its columns
        columns_of: dict[tuple, dict[str, pl.Series]] = {(): {}}
        heights, numbers = [], []
        for (_entity, v), cols in zip(rows, level_cols):
            if type(v) is float:
                layout, leaves = (), np.array([v])
            else:
                found = v.number_columns() if isinstance(v, MapView) else None
                if found is None or len(found[0].levels) > len(cols):
                    return None
                keys, leaves = found
                layout = (id(keys), *cols)
                if layout not in columns_of:
                    columns_of[layout] = dict(zip(cols, keys.keys.get_columns()))
            layouts.append(layout)
            heights.append(len(leaves))
            numbers.append(leaves)
        if not sum(heights):
            return pl.DataFrame(schema={**dict.fromkeys(ent_cols + index_cols, pl.Utf8), "value": pl.Float64})

        filled = {layout for layout, height in zip(layouts, heights) if height}
        dtypes = {}
        for col in index_cols:
            found_dtypes = {columns_of[layout][col].dtype for layout in filled if col in columns_of[layout]}
            if len(found_dtypes) > 1:
                return None
            dtypes[col] = found_dtypes.pop() if found_dtypes else pl.Null
        height_of = dict(zip(layouts, heights))
        laid_out = {
            layout: pl.DataFrame([
                columns_of[layout][col].alias(col) if col in columns_of[layout]
                else pl.Series(col, [None], dtype=dtype).new_from_index(0, height_of[layout])
                for col, dtype in dtypes.items()])
            for layout in filled}
        index = pl.concat([laid_out[layout] for layout, height in zip(layouts, heights) if height], rechunk=True)
        entities = pl.DataFrame([entity for entity, _ in rows], schema=dict.fromkeys(ent_cols, pl.Utf8), orient="row")
        return entities[np.repeat(np.arange(len(rows), dtype=np.int32), heights)].hstack(
            [*index.get_columns(), pl.Series("value", np.concatenate(numbers), dtype=pl.Float64)])

    def _coerce_value_column(
        self,
        columns: dict[str, list],
        ent_cols: list[str],
        index_cols: list[str],
        *,
        leaf_dtype: pl.DataType,
        entity_class: str,
        parameter_name: str,
    ) -> None:
        """In-place coerce ``columns["value"]`` to the contract dtype.

        Spine does not enforce types inside Map values, so the same
        parameter may carry float ``1.0`` and string ``"1"`` in
        different cells.  ``pl.DataFrame(..., schema_overrides=...)``
        with a strict cast would either reject the column outright or
        silently null the str leaves under ``strict=False``.  Neither
        is what we want — we want lenient parsing (Spine reality)
        plus a loud, breadcrumb-rich error for genuinely unparseable
        cells.

        For ``Float64``: replace every ``str`` leaf with ``float(s)``
        and raise :class:`FlexDataIntegrityError` on the first
        unparseable token, with the offending entity name / map
        index path / raw value embedded in the message.

        For ``Boolean``: similar, with ``"yes"`` / ``"no"`` / ``"true"``
        / ``"false"`` (case-insensitive) accepted.

        For ``Utf8``: no-op.
        """
        if leaf_dtype == pl.Utf8:
            return
        vals = columns["value"]
        # Nothing to coerce or reject when every leaf already has an accepted type (checked once per column).
        types = set(map(type, vals))
        if leaf_dtype == pl.Float64 and types <= {float, int, type(None)}:
            return
        if leaf_dtype == pl.Boolean and types <= {bool, type(None)}:
            return
        if leaf_dtype == pl.Float64:
            for i, v in enumerate(vals):
                if v is None or isinstance(v, (int, float)) and not isinstance(v, bool):
                    continue
                if isinstance(v, str):
                    s = v.strip()
                    try:
                        vals[i] = float(s)
                        continue
                    except ValueError:
                        pass
                self._raise_value_dtype_error(
                    columns, ent_cols, index_cols,
                    bad_index=i,
                    entity_class=entity_class,
                    parameter_name=parameter_name,
                    expected="Float64 (number)",
                    raw_value=v,
                )
        elif leaf_dtype == pl.Boolean:
            for i, v in enumerate(vals):
                if v is None or isinstance(v, bool):
                    continue
                if isinstance(v, str):
                    s = v.strip().lower()
                    if s in ("yes", "true", "1"):
                        vals[i] = True
                        continue
                    if s in ("no", "false", "0"):
                        vals[i] = False
                        continue
                self._raise_value_dtype_error(
                    columns, ent_cols, index_cols,
                    bad_index=i,
                    entity_class=entity_class,
                    parameter_name=parameter_name,
                    expected="Boolean (yes/no/true/false)",
                    raw_value=v,
                )

    def _raise_value_dtype_error(
        self,
        columns: dict[str, list],
        ent_cols: list[str],
        index_cols: list[str],
        *,
        bad_index: int,
        entity_class: str,
        parameter_name: str,
        expected: str,
        raw_value: Any,
    ) -> None:
        """Raise :class:`FlexDataIntegrityError` describing one bad cell.

        Reconstructs the entity name tuple and the map-index path from
        the parallel ``columns`` lists so the message points at the
        exact Spine cell to fix.
        """
        entity = tuple(columns[c][bad_index] for c in ent_cols)
        idx_path = tuple(columns[c][bad_index] for c in index_cols)
        idx_repr = " / ".join(str(x) for x in idx_path) if idx_path else "(scalar)"
        raise FlexDataIntegrityError(
            f"Parameter value type mismatch for "
            f"{entity_class}.{parameter_name}: "
            f"expected {expected} but cell "
            f"entity={entity}, index_path={idx_repr} "
            f"has value {raw_value!r} ({type(raw_value).__name__}). "
            f"Edit the Spine database to store this cell as a number "
            f"(not as text)."
        )

    def _discover_index_cols(self, v: Any, parameter_name: str, ent_cols: list[str]) -> list[str]:
        """Walk the value's nesting structure and return the index
        column names.  Scalar values return ``[]``.  A map returns one
        name per level, falling back to canonical defaults from
        ``_DEFAULT_INDEX_NAMES`` when ``index_name`` is empty; an array
        its one position column.  A name that the frame has already (an
        outer level's, one of *ent_cols* or ``value``) gets the depth as
        a suffix.
        """
        cols: list[str] = []
        depth = 0
        cur = v
        while True:
            if isinstance(cur, MapValue):
                name = cur.index_name or _DEFAULT_INDEX_NAMES[
                    depth if depth < len(_DEFAULT_INDEX_NAMES) else -1
                ]
                # Map's "time" index is conventionally 't' in flextool.
                if name == "time":
                    name = "t"
                # Disambiguate when this level's index_name collides
                # with a column of the frame, or with one already
                # produced at an outer level — e.g.
                # ``examples.sqlite::invest_5weeks.invest_periods`` is
                # a 2D Map where BOTH levels carry ``index_name='x'``.
                # Without disambiguation the outer (anchor) and inner
                # (period) indexes both land in a single ``x`` column
                # and the outer is silently overwritten (deepest-wins
                # in _emit_leaf).  That loses the anchor → window
                # mapping the synthetic per-sub-solve cascade needs
                # (see ``_derived._periods._solve_periods``).  Append a
                # depth suffix to keep both levels addressable.
                while name in cols or name in ent_cols or name == "value":
                    name = f"{name}_{depth + 1}"
                cols.append(name)
                depth += 1
                # Probe the first child value to continue.
                if cur.size == 0:
                    break
                cur = first_branch(cur)
                continue
            if isinstance(cur, ArrayValue):
                # Use a non-axis name so cast_against_contract leaves
                # this column alone.  "i" collides with the canonical
                # tier_index axis ("i") whose vocabulary comes from
                # commodity.price_ladder_*; Array indices are
                # position-only and have no semantic axis.
                cols.append("_array_index")
                break
            break
        fixed = _FIXED_INDEX_COLS.get(parameter_name, {}).get(len(cols))
        return list(fixed) if fixed is not None else cols

    def _unroll_value(self, v: Any, index_cols: list[str],
                       columns: dict[str, list],
                       ent_cols: list[str],
                       ent_values: tuple[str, ...],
                       idx_path: list[Any]) -> None:
        """Recursively unroll *v* into per-column lists in ``columns``.

        ``idx_path`` is a positional list parallel to ``index_cols`` —
        mutated via append/pop as we descend.  Each scalar leaf
        triggers an ``_emit_leaf`` that appends entity values + the
        current ``idx_path`` (padded with ``None`` for any
        unreached trailing index columns) + the leaf into the
        relevant column lists.
        """
        # Scalar leaf.
        if not isinstance(v, (MapValue, ArrayValue)):
            self._emit_leaf(
                columns, ent_cols, ent_values, idx_path, index_cols, v,
            )
            return

        # Maps and arrays recurse identically once we know which index
        # column applies at the current depth (a map's ``index_name`` is
        # already resolved into ``index_cols`` at discovery time).
        keys, values = v.indexes, v.values
        if _has_branches(values):
            for idx, child in zip(keys, values):
                idx_path.append(idx)
                self._unroll_value(
                    child, index_cols, columns, ent_cols, ent_values, idx_path,
                )
                idx_path.pop()
            return
        # A level of scalar leaves (a map of scalars, an array): one column write per level.
        self._emit_leaf_level(columns, ent_cols, ent_values, idx_path, index_cols, keys, values)

    @staticmethod
    def _emit_leaf_level(columns: dict[str, list],
                         ent_cols: list[str],
                         ent_values: tuple[str, ...],
                         idx_path: list[Any],
                         index_cols: list[str],
                         keys: list[Any],
                         values: list[Any]) -> None:
        """Append the leaves of one level at once: the rows :meth:`_emit_leaf` appends for each ``(key, value)``
        with ``key`` at depth ``len(idx_path)`` (same padding and deepest-wins rule)."""
        n = len(values)
        if n == 0:
            return
        for col, val in zip(ent_cols, ent_values):
            columns[col].extend([val] * n)
        depth = len(idx_path)
        varying = index_cols[depth] if depth < len(index_cols) else None
        per_col_value: dict[str, Any] = {}
        for i, col in enumerate(index_cols):
            if i < depth:
                per_col_value[col] = idx_path[i]
            elif i > depth:
                per_col_value.setdefault(col, None)
        if varying is not None:
            per_col_value[varying] = None
        for col, v in per_col_value.items():
            if col == varying:
                columns[col].extend(keys)
            else:
                columns[col].extend([v] * n)
        columns["value"].extend(values)

    def _emit_leaf(self, columns: dict[str, list],
                    ent_cols: list[str],
                    ent_values: tuple[str, ...],
                    idx_path: list[Any],
                    index_cols: list[str],
                    value: Any) -> None:
        """Append one scalar leaf row across all per-column lists.

        Pads trailing ``index_cols`` (those beyond ``len(idx_path)``)
        with ``None`` so every column list ends up at the same length
        even when a parameter mixes shallow and deep shapes within a
        scenario.

        Duplicate names in ``index_cols`` (e.g. a nested Map where
        every level shares the same ``index_name='x'``) collapse to a
        single column via the polars dict-of-lists deduplication.  In
        that case we use a *last-wins* policy per leaf so the deepest
        Map level's index value survives — matching the pre-columnar
        ``pl.DataFrame(list_of_dicts)`` behaviour where each
        ``child_base[col_name] = ...`` overwrote the outer entry.
        """
        for col, val in zip(ent_cols, ent_values):
            columns[col].append(val)
        # Resolve duplicate column names by keeping the last index_path
        # value per name (deepest-wins; pad with None when idx_path is
        # shorter than index_cols).
        n_path = len(idx_path)
        per_col_value: dict[str, Any] = {}
        for i, col in enumerate(index_cols):
            if i < n_path:
                per_col_value[col] = idx_path[i]
            else:
                per_col_value.setdefault(col, None)
        for col, v in per_col_value.items():
            columns[col].append(v)
        columns["value"].append(value)

    # ------------------------------------------------------------------
    # Per-row period/time placement (spec fix_map_reading.md §3.1 / §3.2)

    def _classify_pt_level(
        self,
        level: MapValue,
        *,
        entity_class: str,
        entity_name: str,
        parameter_name: str,
    ) -> "str | None":
        """Classify ONE map level as ``"period"`` or ``"t"``.

        Shared by the reader's per-row placement (§3.1) and by
        :meth:`parameter_shape_info` / :meth:`parameter_shape_variants`
        (§3.2) so the two cannot diverge.

        Returns ``"period"`` / ``"t"`` for a classified level, or ``None``
        to signal "keep today's positional placement" (silent label with
        no enums on the reader, or silent-label keys that match neither
        vocabulary — in the latter case a single WARNING is emitted per
        (class, param) and the keys are dropped downstream by the
        scenario trim).

        Raises :class:`FlexDataIntegrityError` when a silent-label level's
        keys match BOTH the period and timestep vocabularies (ambiguous),
        and :class:`FlexToolConfigError` when an explicit label is not a
        valid axis for a period/time parameter.
        """
        from flextool.engine.input._param_shapes import _normalise_label
        norm = _normalise_label(level.index_name)
        if norm == "period":
            return "period"
        if norm in ("time", "t"):
            return "t"
        if norm is None:
            # Silent label — classify by value domain against the reader's
            # GLOBAL axis vocabulary (every period / timestep in the
            # model, not just the active solve's dt).
            d_enum = self._axis_enums.get("d") if self._axis_enums else None
            t_enum = self._axis_enums.get("t") if self._axis_enums else None
            if d_enum is None and t_enum is None:
                # No enums on the reader (unit-test setups) — place by
                # position, as today.
                return None
            d_vocab = (set(d_enum.categories.to_list())
                       if d_enum is not None else set())
            t_vocab = (set(t_enum.categories.to_list())
                       if t_enum is not None else set())
            key_set = {str(k) for k in level.indexes if k is not None}
            hits_d = bool(key_set & d_vocab)
            hits_t = bool(key_set & t_vocab)
            if hits_d and hits_t:
                raise FlexDataIntegrityError(
                    f"Parameter {entity_class}.{parameter_name}: entity "
                    f"{entity_name!r} has a silent-label Map whose keys "
                    f"match BOTH the period and the timestep vocabulary; "
                    f"cannot classify the axis.  Author the Map's "
                    f"index_name as 'period' or 'time'."
                )
            if hits_d:
                return "period"
            if hits_t:
                return "t"
            # Keys hit neither vocabulary — keep today's positional
            # placement; the scenario trim drops them as before.
            wkey = (entity_class, parameter_name)
            if wkey not in self._pt_classify_warned:
                self._pt_classify_warned.add(wkey)
                _LOGGER.warning(
                    "%s.%s: silent-label Map keys match neither the period "
                    "nor the timestep vocabulary for entity %r; rows kept "
                    "positionally and trimmed by the scenario filter.",
                    entity_class, parameter_name, entity_name,
                )
            return None
        # Any other explicit label is not a valid axis for these params.
        raise FlexToolConfigError(
            f"Parameter ({entity_class!r}, {parameter_name!r}): entity "
            f"{entity_name!r} has a Map index_name {level.index_name!r} which is "
            f"not a valid axis for a period/time parameter (expected "
            f"'period' or 'time')."
        )

    def _classify_pt_path(
        self,
        v: Any,
        *,
        entity_class: str,
        entity_name: str,
        parameter_name: str,
    ) -> "list[str | None]":
        """Classify every map level of one row value.

        Returns an ordered list of ``"period"`` / ``"t"`` / ``None`` (one
        per nesting level; empty for a scalar).  ``None`` means "keep
        positional placement" (see :meth:`_classify_pt_level`)."""
        out: list[str | None] = []
        cur = v
        while isinstance(cur, MapValue):
            out.append(self._classify_pt_level(
                cur,
                entity_class=entity_class,
                entity_name=entity_name,
                parameter_name=parameter_name,
            ))
            if cur.size == 0:
                return out
            cur = cur.at(0)
        if isinstance(cur, ArrayValue):
            # Array keys are positional ints — out of scope for the
            # period/time classifier; keep positional placement.
            out.append(None)
        return out

    def _classified_pt_paths(
        self,
        rows: list[Row],
        entity_class: str,
        parameter_name: str,
    ) -> Iterator[tuple[str, list[str | None]]]:
        """``(entity name, _classify_pt_path of its value)`` of each row.  Maps with the same keys, whose leaves are all
        numbers, are classified alike: the first one tells it for all."""
        known: "dict[tuple, list[str | None]]" = {}
        for entity, v in rows:
            name = "__".join(entity)
            alike = v.keys_id if isinstance(v, MapView) and v.number_columns() is not None else None
            alike = None if alike is None else (alike, v.index_names)
            axes = known.get(alike)
            if axes is None:
                axes = self._classify_pt_path(
                    v, entity_class=entity_class, entity_name=name, parameter_name=parameter_name)
                if alike is not None:
                    known[alike] = axes
            yield name, axes

    def _classify_pt_rows(
        self,
        rows: list[Row],
        entity_class: str,
        parameter_name: str,
    ) -> "list[tuple[str, ...]] | None":
        """Classify every row into a canonical axis path tuple.

        Each tuple uses the canonical labels ``"period"`` / ``"time"``
        (matching :meth:`parameter_shape_info`'s raw-label output) in
        canonical order (period before time).  Returns ``None`` when ANY
        level is unclassifiable (silent label with no enums, or keys that
        match neither vocabulary) — the caller then falls back to the
        legacy behaviour.  Shared by :meth:`parameter_shape_info` and
        :meth:`parameter_shape_variants`."""
        out: list[tuple[str, ...]] = []
        for _name, axes in self._classified_pt_paths(rows, entity_class, parameter_name):
            if any(a is None for a in axes):
                return None
            out.append(tuple("time" if a == "t" else "period" for a in axes))
        return out

    def _place_period_time_rows(
        self,
        rows: list[Row],
        parameter_name: str,
        entity_class: str,
    ) -> "tuple[list[str], list[list[str]]] | None":
        """The index columns of a PERIOD_TIME_PARAMS parameter (``period`` before ``t``, only axes that occur in some
        row) and, per row, the column of each level of its value (spec §3.1).

        Returns ``None`` to signal "place by position" when nothing can be classified.
        """
        paths: "list[list[str | None]]" = []
        for name, axes in self._classified_pt_paths(rows, entity_class, parameter_name):
            concrete = [a for a in axes if a is not None]
            if len(concrete) != len(set(concrete)):
                raise FlexDataIntegrityError(
                    f"Parameter {entity_class}.{parameter_name}: entity "
                    f"{name!r} maps two Map levels to the same axis "
                    f"({concrete}); each axis may appear at most once."
                )
            paths.append(axes)
        canonical = [axis for axis in ("period", "t") if any(axis in axes for axes in paths)]
        if not canonical:
            # Nothing classified (e.g. no enums + silent labels, or only scalar/Array rows).
            return None
        level_cols: list[list[str]] = []
        for axes in paths:
            # A classified level maps directly; an unclassified level keeps
            # positional placement into the canonical column at its depth.
            row_cols = [a if a is not None else canonical[min(i, len(canonical) - 1)] for i, a in enumerate(axes)]
            if len(row_cols) != len(set(row_cols)):
                # Positional fallback collided (pathological depth-2 unclassified row with a 1-axis canonical
                # set) — the whole parameter goes by position.
                return None
            level_cols.append(row_cols)
        return canonical, level_cols

    def _emit_pt_value(
        self,
        v: Any,
        row_cols: list[str],
        level: int,
        pending: dict[str, Any],
        columns: dict[str, list],
        ent_cols: list[str],
        ent_values: tuple[str, ...],
        canonical: list[str],
    ) -> None:
        """Recursively unroll *v* into ``columns`` using the per-row axis
        column mapping *row_cols* (spec §3.1).

        ``pending`` maps a canonical column name to the current key at
        that depth; canonical columns not populated by this row's path are
        written as ``None``.
        """
        if not isinstance(v, (MapValue, ArrayValue)):
            for col, val in zip(ent_cols, ent_values):
                columns[col].append(val)
            for col in canonical:
                columns[col].append(pending.get(col))
            columns["value"].append(v)
            return
        col = row_cols[level]
        keys, values = v.indexes, v.values
        if _has_branches(values):
            for idx, child in zip(keys, values):
                pending[col] = idx
                self._emit_pt_value(
                    child, row_cols, level + 1, pending,
                    columns, ent_cols, ent_values, canonical,
                )
            pending.pop(col, None)
            return
        # A level of scalar leaves (a map of scalars, an array): one column write per level.
        n = len(values)
        pending.pop(col, None)
        if n == 0:
            return
        for c, ev in zip(ent_cols, ent_values):
            columns[c].extend([ev] * n)
        for c in canonical:
            if c == col:
                columns[c].extend(keys)
            else:
                columns[c].extend([pending.get(c)] * n)
        columns["value"].extend(values)

    # ------------------------------------------------------------------
    # Materialisation

    def _finalize(self, lf: pl.LazyFrame, sort_cols: list[str], *,
                  maintain_order: bool = False) -> pl.DataFrame:
        """Sort by ``sort_cols`` (deterministic row order — §4.3) and
        collect.  Single materialisation point per :meth:`parameter`
        call so the polars optimiser can fuse the chain.  With
        ``maintain_order`` the sort is stable: rows with equal keys keep
        their unrolled order (a value's own Map / Array order).
        """
        # Only sort by columns actually present (defensive).
        cols_present = lf.collect_schema().names()
        keep = [c for c in sort_cols if c in cols_present]
        if keep:
            lf = lf.sort(keep, maintain_order=maintain_order)
        return lf.collect()
