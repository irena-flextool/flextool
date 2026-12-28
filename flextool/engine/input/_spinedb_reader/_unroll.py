"""Unrolling the parsed values of the DB reader into rectangular rows: the :class:`_ValueUnroll` mixin of
:class:`~flextool.engine.input._spinedb_reader.SpineDbReader` walks each row's parsed value (scalar, Map,
TimeSeries, Array) into per-column lists, places the period / time levels of the ``PERIOD_TIME_PARAMS``
parameters row by row, casts the frame against the axis contract and materialises it."""
from __future__ import annotations

import copy
import hashlib
import logging
from typing import Any

import numpy as np
import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.spinedb_backend._axis_enums import (
    FlexDataIntegrityError,
    cast_against_contract,
)

_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers


def _coerce_index(idx: Any) -> Any:
    """Coerce a single index into a Python type polars likes.

    ``Map.indexes`` returns ``numpy.str_`` (and equivalent numpy
    scalar types); polars happily accepts these but constructing a
    :class:`pl.DataFrame` mixed-source from them is more reliable when
    they're plain Python.  Datetimes (``numpy.datetime64`` from
    :class:`TimeSeries`) get returned to polars as-is — polars converts
    them on construction.
    """
    if isinstance(idx, np.str_):
        return str(idx)
    if isinstance(idx, np.generic):
        # numpy.float64 / int64 / bool_ → Python scalar.
        return idx.item()
    return idx


def _coerce_value(v: Any) -> Any:
    """Coerce a leaf value into a Python type with reasonable polars
    dtype inference.  Strings stay strings; numeric numpy scalars become
    Python floats / ints; booleans stay booleans; everything else
    passes through (polars will reject blob-like values via the schema
    check downstream).
    """
    if isinstance(v, np.str_):
        return str(v)
    if isinstance(v, np.generic):
        return v.item()
    return v


#: Python leaf types that :func:`_coerce_value` returns unchanged.
_PLAIN_LEAF_TYPES = frozenset({float, int, str, bool, type(None)})


def _scalar_leaves(values: Any) -> "list | None":
    """``[_coerce_value(x) for x in values]`` when no element of a Map's ``values`` is itself an indexed value
    (Map / TimeSeries / Array), else ``None``.  The element types are checked once per level (one ``set(map(type,
    ...))``), not per leaf: a numpy array of a non-object dtype converts in one ``tolist()`` (the same Python scalars
    as ``.item()``), a list of plain Python scalars is returned as is."""
    from spinedb_api.parameter_value import Array, Map, TimeSeries

    if isinstance(values, np.ndarray) and values.dtype != object:
        return values.tolist()
    types = set(map(type, values))
    if types <= _PLAIN_LEAF_TYPES:
        return values if isinstance(values, list) else list(values)
    if any(issubclass(t, (Map, TimeSeries, Array)) for t in types):
        return None
    return [_coerce_value(x) for x in values]


def _level_lists(v: Any, values: list) -> tuple[list, list]:
    """The coerced keys of one level of scalar leaves (a Map of scalars, a TimeSeries, an Array) and its coerced
    *values*, paired as ``zip`` pairs them (cut to the shorter)."""
    from spinedb_api.parameter_value import Array

    if isinstance(v, Array):
        return list(range(len(values))), values
    idx = v.indexes
    if isinstance(idx, np.ndarray) and idx.dtype != object:
        keys = idx.tolist()
    else:
        keys = [_coerce_index(x) for x in idx]
    n = min(len(keys), len(values))
    if len(keys) != n:
        keys = keys[:n]
    if len(values) != n:
        values = values[:n]
    return keys, values


# Default canonical column names per spec §4.2.  Used when a `Map.index_name`
# is empty / generic.  Probed in order of nesting depth so the topmost
# (period) gets the first slot.
_DEFAULT_INDEX_NAMES = ("period", "tier", "branch", "t", "sub_index")
#: Index columns of a parameter whose levels are read under fixed names whatever the authored ``index_name`` (by
#: depth): the part-load curve's load level is the non-dim float column ``load`` (never an axis column, so a float
#: key is never cast or trimmed against an axis vocabulary); level 1 of a curve per period is ``period``.  The
#: authored names are checked first (``_param_shapes._label_path_problem``).
_FIXED_INDEX_COLS: dict[str, dict[int, tuple[str, ...]]] = {
    "piecewise_linear_efficiency": {1: ("load",), 2: ("period", "load")},
}


def first_branch(level: Any) -> Any:
    """The value of a non-empty map level that tells the depth and the labels of the levels below it: the first one,
    an empty map passed over where it can be (it holds no value, so it says nothing about them)."""
    return next((v for v in level.values if not (hasattr(v, "indexes") and len(v.values) == 0)), level.values[0])


def holds_nothing(value: Any) -> bool:
    """Whether *value* is a map without a value in it: empty, or with empty maps only."""
    from spinedb_api.parameter_value import Map
    return isinstance(value, Map) and all(isinstance(v, Map) and holds_nothing(v) for v in value.values)


def _text_keys(value: Any) -> "np.ndarray | None":
    """The bytes of the first level's keys when they are an array of texts, else None."""
    keys = value.indexes
    if isinstance(keys, np.ndarray) and keys.dtype.kind == "U":
        return np.ascontiguousarray(keys).view(np.ndarray).view(np.uint8)
    return None


def same_keys(a: Any, b: Any) -> bool:
    """Whether two maps certainly have the same keys on the first level (a comparison of the arrays' bytes)."""
    x, y = _text_keys(a), _text_keys(b)
    return x is not None and y is not None and a.indexes.dtype == b.indexes.dtype and np.array_equal(x, y)


def keys_digest(value: Any) -> Any:
    """Equal for maps with the same keys on the first level (as a rule all series of a model), at a tenth of the cost of
    their texts; the map's own identity when its keys are not an array of texts."""
    keys = _text_keys(value)
    if keys is None:
        return id(value)
    return value.indexes.dtype.str, hashlib.blake2b(keys, digest_size=16).digest()


def level_keys(value: Any) -> "list[str]":
    """The keys of the first level of an indexed *value*, as the texts that the unrolled frame has."""
    keys = value.indexes.tolist() if isinstance(value.indexes, np.ndarray) and value.indexes.dtype.kind == "U" else list(
        value.indexes)
    return keys if set(map(type, keys)) <= {str} else [str(_coerce_index(k)) for k in keys]


def renamed_levels(value: Any, names: "tuple[str, ...]") -> Any:
    """A copy of the map *value* whose levels have the index *names*; its keys and numbers are shared."""
    from spinedb_api.parameter_value import Map
    if not names or not isinstance(value, Map):
        return value
    out = copy.copy(value)
    out.index_name = names[0]
    if len(names) > 1:
        out.values = [renamed_levels(v, names[1:]) for v in value.values]
    return out


class _ValueUnroll:
    """:class:`~flextool.engine.input._spinedb_reader.SpineDbReader` methods that turn parsed values into frames."""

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
                vocab = set(dtype.categories.to_list())
                bad_rows = [
                    (v is not None and v != "" and v not in vocab)
                    for v in frame[col].to_list()
                ]
                if not any(bad_rows):
                    continue
                col_mask = pl.Series(bad_rows, dtype=pl.Boolean)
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
        rows: list[tuple[int, Any]],
        ent_cols: list[str],
        parameter_name: str,
        *,
        entity_class: str,
    ) -> tuple[dict[str, list], list[str], pl.DataType | None]:
        """Walk each (entity_id, parsed_value) pair and emit a columnar
        dict of per-column lists ready for ``pl.DataFrame``.

        Columnar layout: ``columns[col_name]`` is a list, one entry per
        scalar leaf.  Every list has the same length.  Building columns
        directly is ~9x faster than the previous row-of-dicts pattern
        when handed to ``pl.DataFrame`` (per the
        ``arrow_value_direct_read_study.md`` benchmark).  The recursion
        uses a positional ``idx_path`` mutated in place via append /
        pop, avoiding ``dict(base)`` copies at every Map node.

        Returns the columns dict, the index column names (uniform
        across rows for the parameter), and the inferred leaf dtype.
        Empty input returns ``({}, [], None)``.

        Dim columns leave as Utf8 lists; the caller's
        ``_maybe_cast_frame`` (i.e.
        :func:`flextool.spinedb_backend._axis_enums.cast_against_contract`)
        applies the contract-axis Enum cast with its
        (parameter, entity, scenario) error breadcrumbs.  Don't wire
        enum dtypes here — keep the construction step orthogonal to
        the enum cast for forward-compatibility with the future
        Arrow-native read.
        """
        if not rows:
            return {}, [], None

        # Drop explicitly-null parameter values before shape discovery.
        #
        # A Spine ``null`` value (parsed to Python ``None`` by
        # ``from_database``) carries no data — it is how a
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
        # never a null *leaf* inside a Map / TimeSeries / Array — those
        # parse to container objects (not ``None``) and pass through
        # untouched, so a Map's key-set / domain is never silently
        # shrunk here.  A null leaf inside a Map does not trigger the
        # bug anyway: the sibling structure still yields the index
        # column, so the shape resolver is satisfied.  Dropping whole-
        # null rows here (before discovery) is lossless for index
        # discovery because a scalar ``None`` contributes no index
        # column regardless (``_discover_index_cols(None) == []``).
        rows = [(eid, v) for eid, v in rows if v is not None]
        if not rows:
            return {}, [], None

        columns: dict[str, list] | None = None
        index_cols: list[str] = []

        # Spec fix_map_reading.md §3.1 — per-row period/time placement for
        # the dual-axis + period-only registry parameters.  Each Map level
        # of each row is classified as ``period`` or ``t`` (by index_name,
        # or by value domain against the global axis vocabulary for silent
        # labels) and written into its OWN canonical column — so a
        # ``Map(period)`` row and a ``Map(time)`` row of the same
        # parameter no longer collide by position.  Returns ``None`` when
        # nothing can be classified (no enums + silent labels, etc.); the
        # legacy positional path below then runs, byte-for-byte as before.
        if self._period_time_placement(entity_class, parameter_name, rows):
            pt = self._unroll_period_time_rows(
                rows, ent_cols, parameter_name, entity_class,
            )
            if pt is not None:
                columns, index_cols = pt

        if columns is None:
            # Discover index columns from the widest-shaped row (spec
            # §5.2.5).  In practice flextool's params don't mix shapes
            # within one scenario — but we're defensive.
            index_cols = []
            for _eid, v in rows:
                cand = self._discover_index_cols(v, parameter_name)
                if len(cand) > len(index_cols):
                    index_cols = cand

            # Pre-allocate one list per output column.
            col_names = ent_cols + index_cols + ["value"]
            columns = {name: [] for name in col_names}

            # Walk each (entity_id, parsed_value) pair.  ``idx_path`` is a
            # positional list mirroring ``index_cols`` — mutated via
            # append/pop inside the recursion, no per-node dict copy.
            idx_path: list[Any] = []
            for eid, v in rows:
                cls_id, ent_name = self._entity_by_id[eid]
                ent_values = self._entity_dim_values(cls_id, ent_name)
                self._unroll_value(
                    v, index_cols, columns, ent_cols, ent_values, idx_path,
                )

        # Apply the contract dtype only to parameters that contain at
        # least one Spine Map row.  Map is the only shape where Spine
        # silently drops type information (cells may be authored as
        # the string "1" instead of the float 1.0), so this is the
        # only path that needs the contract's lenient coerce.
        #
        # Other shapes bypass the contract:
        #
        # * Scalars (``str`` / ``float`` / ``bool``) — spinedb-api
        #   returns them with the correct native Python type.  Forcing
        #   the contract default of ``Float64`` here would reject every
        #   scalar string parameter (e.g. ``node.node_type``).
        # * ``TimeSeries`` — binary float arrays; no string-leaf risk.
        # * ``Array`` — every FlexTool Array parameter holds Utf8
        #   leaves (period names, solve names, CLI args).  None are
        #   numeric, so the contract default would reject them
        #   (e.g. ``model.solves`` = ``["y2020_2day_dispatch", ...]``).
        from spinedb_api.parameter_value import Map
        has_map = any(isinstance(v, Map) for _, v in rows)
        if has_map:
            leaf_dtype = self._contract.value_dtype_for(
                entity_class, parameter_name,
            )
            self._coerce_value_column(
                columns, ent_cols, index_cols,
                leaf_dtype=leaf_dtype,
                entity_class=entity_class,
                parameter_name=parameter_name,
            )
        else:
            leaf_dtype = None
            sample = next(
                (x for x in columns["value"] if x is not None), None,
            )
            if isinstance(sample, bool):
                leaf_dtype = pl.Boolean
            elif isinstance(sample, (int, float)):
                leaf_dtype = pl.Float64
            elif isinstance(sample, str):
                leaf_dtype = pl.Utf8

        return columns, index_cols, leaf_dtype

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

    def _entity_dim_values(self, class_id: int, ent_name: str) -> list[str]:
        """Return the dim-element values for *ent_name* in class
        *class_id*.  For 0-dim classes returns ``[ent_name]``; for
        n-relationships, returns the cached element list.
        """
        dims = self._class_dim_names.get(class_id)
        if dims is None:
            return [ent_name]
        for eid, name, elements in self._entities_by_class[class_id]:
            if name == ent_name:
                if elements is None:
                    return [ent_name]
                return elements
        hidden = getattr(self, "_hidden_elements", {}).get((class_id, ent_name))
        if hidden is not None:
            return hidden
        return [ent_name]

    def _discover_index_cols(self, v: Any, parameter_name: str) -> list[str]:
        """Walk the value's nesting structure and return the index
        column names.  Scalar values return ``[]``.  Nested
        :class:`Map` / :class:`TimeSeries` / :class:`Array` return one
        name per level, falling back to canonical defaults from
        ``_DEFAULT_INDEX_NAMES`` when ``index_name`` is empty.
        """
        from spinedb_api.parameter_value import (
            Map, TimeSeries, Array,
        )

        cols: list[str] = []
        depth = 0
        cur = v
        while True:
            if isinstance(cur, Map):
                name = cur.index_name or _DEFAULT_INDEX_NAMES[
                    depth if depth < len(_DEFAULT_INDEX_NAMES) else -1
                ]
                # Map's "time" index is conventionally 't' in flextool.
                if name == "time":
                    name = "t"
                # Disambiguate when this level's index_name collides
                # with one already produced at an outer level — e.g.
                # ``examples.sqlite::invest_5weeks.invest_periods`` is
                # a 2D Map where BOTH levels carry ``index_name='x'``.
                # Without disambiguation the outer (anchor) and inner
                # (period) indexes both land in a single ``x`` column
                # and the outer is silently overwritten (deepest-wins
                # in _emit_leaf).  That loses the anchor → window
                # mapping the synthetic per-sub-solve cascade needs
                # (see ``_derived._periods._solve_periods``).  Append a
                # depth suffix to keep both levels addressable.
                if name in cols:
                    name = f"{name}_{depth + 1}"
                cols.append(name)
                depth += 1
                # Probe the first child value to continue.
                if len(cur.values) == 0:
                    break
                cur = first_branch(cur)
                continue
            if isinstance(cur, TimeSeries):
                cols.append("t")
                break
            if isinstance(cur, Array):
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
                       ent_values: list[str],
                       idx_path: list[Any]) -> None:
        """Recursively unroll *v* into per-column lists in ``columns``.

        ``idx_path`` is a positional list parallel to ``index_cols`` —
        mutated via append/pop as we descend.  Each scalar leaf
        triggers an ``_emit_leaf`` that appends entity values + the
        current ``idx_path`` (padded with ``None`` for any
        unreached trailing index columns) + the coerced leaf into the
        relevant column lists.
        """
        from spinedb_api.parameter_value import (
            Map, TimeSeries, Array,
        )

        # Scalar leaf.
        if not isinstance(v, (Map, TimeSeries, Array)):
            self._emit_leaf(
                columns, ent_cols, ent_values, idx_path, index_cols,
                _coerce_value(v),
            )
            return

        # Map / TimeSeries / Array all recurse identically once we know
        # which index column applies at the current depth.  Map's
        # ``index_name`` is already resolved into ``index_cols`` at
        # discovery time; TimeSeries / Array fall through to the
        # depth-indexed slot (or ``i`` if we've outrun the discovered
        # index_cols, e.g. a shape-mixed parameter).
        values = _scalar_leaves(v.values)
        if values is None:
            for idx, child in zip(v.indexes, v.values):
                idx_path.append(_coerce_index(idx))
                self._unroll_value(
                    child, index_cols, columns, ent_cols, ent_values, idx_path,
                )
                idx_path.pop()
            return
        # A level of scalar leaves (a Map of scalars, a TimeSeries, an Array): one column write per level.
        keys, values = _level_lists(v, values)
        self._emit_leaf_level(columns, ent_cols, ent_values, idx_path, index_cols, keys, values)

    @staticmethod
    def _emit_leaf_level(columns: dict[str, list],
                         ent_cols: list[str],
                         ent_values: list[str],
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
                    ent_values: list[str],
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
        index_name: "str | None",
        keys: "Any",
        *,
        entity_class: str,
        entity_name: str,
        parameter_name: str,
    ) -> "str | None":
        """Classify ONE Map/TimeSeries level as ``"period"`` or ``"t"``.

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
        norm = _normalise_label(index_name)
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
            key_set = {str(k) for k in keys if k is not None}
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
            f"{entity_name!r} has a Map index_name {index_name!r} which is "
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
        """Classify every Map/TimeSeries level of one row value.

        Returns an ordered list of ``"period"`` / ``"t"`` / ``None`` (one
        per nesting level; empty for a scalar).  ``None`` means "keep
        positional placement" (see :meth:`_classify_pt_level`)."""
        from spinedb_api.parameter_value import Map, TimeSeries, Array
        out: list[str | None] = []
        cur = v
        while True:
            if isinstance(cur, Map):
                out.append(self._classify_pt_level(
                    cur.index_name, cur.indexes,
                    entity_class=entity_class,
                    entity_name=entity_name,
                    parameter_name=parameter_name,
                ))
                if len(cur.values) == 0:
                    break
                cur = cur.values[0]
                continue
            if isinstance(cur, TimeSeries):
                out.append("t")
                break
            if isinstance(cur, Array):
                # Array keys are positional ints — out of scope for the
                # period/time classifier; keep positional placement.
                out.append(None)
                break
            break
        return out

    def _classify_pt_rows(
        self,
        rows: list[tuple[int, Any]],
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
        for eid, v in rows:
            _cls_id, ent_name = self._entity_by_id[eid]
            axes = self._classify_pt_path(
                v,
                entity_class=entity_class,
                entity_name=ent_name,
                parameter_name=parameter_name,
            )
            if any(a is None for a in axes):
                return None
            path = tuple("time" if a == "t" else "period" for a in axes)
            out.append(path)
        return out

    def _unroll_period_time_rows(
        self,
        rows: list[tuple[int, Any]],
        ent_cols: list[str],
        parameter_name: str,
        entity_class: str,
    ) -> "tuple[dict[str, list], list[str]] | None":
        """Build the columnar dict for a PERIOD_TIME_PARAMS parameter with
        per-row axis placement (spec §3.1).

        Returns ``(columns, index_cols)`` where ``index_cols`` is the
        canonical axis column list (``period`` before ``t``, only axes
        that occur in some row).  Returns ``None`` to signal "fall back to
        the legacy positional unroll" when nothing can be classified (so
        the caller rebuilds via the unchanged legacy path).
        """
        # Pass 1 — classify each row; collect which canonical axes appear.
        classified: list[tuple[int, Any, list[str | None]]] = []
        any_period = False
        any_t = False
        for eid, v in rows:
            _cls_id, ent_name = self._entity_by_id[eid]
            axes = self._classify_pt_path(
                v,
                entity_class=entity_class,
                entity_name=ent_name,
                parameter_name=parameter_name,
            )
            concrete = [a for a in axes if a is not None]
            if len(concrete) != len(set(concrete)):
                raise FlexDataIntegrityError(
                    f"Parameter {entity_class}.{parameter_name}: entity "
                    f"{ent_name!r} maps two Map levels to the same axis "
                    f"({concrete}); each axis may appear at most once."
                )
            classified.append((eid, v, axes))
            for a in axes:
                if a == "period":
                    any_period = True
                elif a == "t":
                    any_t = True

        canonical: list[str] = []
        if any_period:
            canonical.append("period")
        if any_t:
            canonical.append("t")
        if not canonical:
            # Nothing classified (e.g. no enums + silent labels, or only
            # scalar/Array rows) — fall back to the legacy path.
            return None

        columns: dict[str, list] = {
            name: [] for name in (ent_cols + canonical + ["value"])
        }
        for eid, v, axes in classified:
            cls_id, ent_name = self._entity_by_id[eid]
            ent_values = self._entity_dim_values(cls_id, ent_name)
            # Resolve each level to a concrete canonical column.  A
            # classified level maps directly; an unclassified level keeps
            # positional placement into the canonical column at its depth.
            row_cols: list[str] = []
            for i, a in enumerate(axes):
                if a == "period":
                    row_cols.append("period")
                elif a == "t":
                    row_cols.append("t")
                else:
                    row_cols.append(
                        canonical[i] if i < len(canonical) else canonical[-1]
                    )
            if len(row_cols) != len(set(row_cols)):
                # Positional fallback collided (pathological depth-2
                # unclassified row with a 1-axis canonical set) — bail to
                # the legacy path for the whole parameter.
                return None
            self._emit_pt_value(
                v, row_cols, 0, {}, columns, ent_cols, ent_values, canonical,
            )
        return columns, canonical

    def _emit_pt_value(
        self,
        v: Any,
        row_cols: list[str],
        level: int,
        pending: dict[str, Any],
        columns: dict[str, list],
        ent_cols: list[str],
        ent_values: list[str],
        canonical: list[str],
    ) -> None:
        """Recursively unroll *v* into ``columns`` using the per-row axis
        column mapping *row_cols* (spec §3.1).

        ``pending`` maps a canonical column name to the current key at
        that depth; canonical columns not populated by this row's path are
        written as ``None``.
        """
        from spinedb_api.parameter_value import Map, TimeSeries, Array
        if not isinstance(v, (Map, TimeSeries, Array)):
            for col, val in zip(ent_cols, ent_values):
                columns[col].append(val)
            for col in canonical:
                columns[col].append(pending.get(col))
            columns["value"].append(_coerce_value(v))
            return
        col = row_cols[level]
        values = _scalar_leaves(v.values)
        if values is None:
            for idx, child in zip(v.indexes, v.values):
                pending[col] = _coerce_index(idx)
                self._emit_pt_value(
                    child, row_cols, level + 1, pending,
                    columns, ent_cols, ent_values, canonical,
                )
            pending.pop(col, None)
            return
        # A level of scalar leaves (a Map of scalars, a TimeSeries, an Array): one column write per level.
        keys, values = _level_lists(v, values)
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
