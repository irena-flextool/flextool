"""Value helpers shared by the sheet writers: native-value conversion, Map / Array tests, :class:`IndexClassifier`
with the classifier the export sets (``_index_classifier``), the extra entity columns, the entity-alternative
index the export builds (``_entity_alts_index``) and the direction lookup.

Part of :mod:`flextool.export_to_tabular.excel_writer` (see the package docstring)."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Sequence
from typing import Any

import numpy as np
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE, Cell
from openpyxl.worksheet.worksheet import Worksheet

from spinedb_api import Map, Array

from flextool.export_to_tabular.db_reader import DatabaseContents

from flextool.export_to_tabular.sheet_config import SheetSpec
from flextool.process_inputs.read_self_describing_excel import EMPTY_MARKER, NULL_MARKER


def _to_native(value: Any) -> Any:
    """Convert numpy scalar types to native Python types for openpyxl, and a non-finite float to the text ``inf`` /
    ``-inf`` / ``nan``: openpyxl writes it as an empty cell, which would drop the value (an ``inf`` in a time series
    leaves a limit out in that step, the last tier of a ladder has quantity ``inf``).  The reader converts the text
    back in a float column (:func:`read_self_describing_excel._convert_value`)."""
    if type(value) is str:  # the common cases first: the export converts millions of values
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else ("nan" if math.isnan(value) else ("inf" if value > 0 else "-inf"))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.str_, np.bytes_)):
        return str(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _index_texts(indexes: Any) -> list[str]:
    """The indexes of a Map or Array as text: ``str(_to_native(index))`` for each, in order.

    A NumPy text array (how spinedb_api holds a Map's indexes) converts in one call to the same strings."""
    if isinstance(indexes, np.ndarray) and indexes.dtype.kind == "U":
        return indexes.tolist()
    return [str(_to_native(index)) for index in indexes]


def value_marker(value: Any) -> str | None:
    """The marker cell of a value that has no cells of its own: :data:`NULL_MARKER` for a null,
    :data:`EMPTY_MARKER` for an empty Array or Map and for an empty text; None for any other value."""
    if value is None:
        return NULL_MARKER
    if isinstance(value, str) and not value:
        return EMPTY_MARKER
    if isinstance(value, Map) and len(value.indexes) == 0:
        return EMPTY_MARKER
    if isinstance(value, Array) and len(value.values) == 0:
        return EMPTY_MARKER
    return None


def _leaf(value: Any) -> Any:
    """The cell of a Map's leaf *value*: the marker of a null or an empty text, else :func:`_to_native`.  A leaf that no
    cell can hold (a Map or another type, a text with control characters) gets none: :mod:`.workbook_check` then
    names the value."""
    if type(value) is float and math.isfinite(value):  # the common case first
        return value
    marker = value_marker(value)
    if marker is not None:
        return marker
    if not _is_scalar(value) or isinstance(value, str) and ILLEGAL_CHARACTERS_RE.search(value):
        return None
    return _to_native(value)


def home_marker(spec: SheetSpec, db_contents: DatabaseContents, key: tuple) -> str | None:
    """The marker of the value at *key* (class, byname, parameter, alternative) when *spec* is its parameter's home
    sheet (:func:`sheet_config.assign_marker_homes`) and the value is null or empty."""
    if (key[0], key[2]) not in spec.marker_params or key not in db_contents.parameter_values:
        return None
    return value_marker(db_contents.parameter_values[key])


def add_entity_description(data_rows: list[list[tuple[int, Any]]], first_row: int, col: int,
                           entity: dict) -> None:
    """Put the description of *entity* in column *col* of its first row, ``data_rows[first_row]``, when it has
    one and a row.  The rows are later sorted by alternative and entity, stably, and an entity's alternatives come
    in sorted order, so that row stays the entity's first."""
    if entity.get("description") and first_row < len(data_rows):
        data_rows[first_row].append((col, entity["description"]))


# The largest sheet Excel opens.
EXCEL_MAX_ROWS = 1_048_576
EXCEL_MAX_COLUMNS = 16_384


def check_sheet_size(sheet: str, rows: int, columns: int) -> None:
    """Raise ValueError when a sheet of *rows* rows and *columns* columns is larger than Excel opens."""
    if rows > EXCEL_MAX_ROWS or columns > EXCEL_MAX_COLUMNS:
        raise ValueError(
            f"Sheet '{sheet}' would have {rows} rows and {columns} columns, more than Excel opens "
            f"({EXCEL_MAX_ROWS} rows, {EXCEL_MAX_COLUMNS} columns).  Keep this data in the database, or export "
            "fewer alternatives or entities to the workbook.")


def merge_orders(sequences: Sequence[Sequence[Hashable]]) -> tuple[list[Any], list[int]]:
    """One row order for the indexes of *sequences* (each a value's indexes in its own order) that keeps the order
    of every sequence, and the positions of the sequences that cannot keep theirs in it.

    The importer rebuilds each value from its rows in sheet order, so a value keeps its order when its indexes
    come in that order on the rows (the engine takes step, period and market-stage order from it).  A new index
    goes right before the next index of its sequence that is already placed (at the end without one).  A sequence
    with a repeated index, or whose placed indexes come in another order, cannot share the rows: the caller gives
    it rows of its own.
    """
    order: list[Any] = []
    position: dict[Any, int] = {}
    apart: list[int] = []
    for i, seq in enumerate(sequences):
        if seq == order:
            continue
        last = -1
        fits = len(set(seq)) == len(seq)
        for key in seq if fits else ():
            placed = position.get(key)
            if placed is not None:
                if placed <= last:
                    fits = False
                    break
                last = placed
        if not fits:
            apart.append(i)
            continue
        before: dict[Any, list[Any]] = {}
        pending: list[Any] = []
        for key in seq:
            if key in position:
                if pending:
                    before[key], pending = pending, []
            else:
                pending.append(key)
        if before:
            order = [new for key in order for new in (*before.get(key, ()), key)]
            order.extend(pending)
            position = {key: n for n, key in enumerate(order)}
        else:
            for key in pending:
                position[key] = len(order)
                order.append(key)
    return order, apart


def _write_row(ws: Worksheet, row: int, first_col: int, values: Iterable[Any]) -> None:
    """Write *values* to *row* from column *first_col* on, skipping each ``None`` (no cell for it).

    The same cells as ``ws.cell(row=row, column=col, value=value)`` for each value, for a sheet that has no cell
    there yet (the data block of a sheet being written); it skips that call's lookup of an existing cell, which
    matters for the millions of cells of the time-series sheets.
    """
    cells = ws._cells
    for col, value in enumerate(values, first_col):
        if value is not None:
            cells[(row, col)] = Cell(ws, row=row, column=col, value=value)


def _is_map(value: Any) -> bool:
    """Check if a value is a Map."""
    return isinstance(value, Map)


def _is_array(value: Any) -> bool:
    """Check if a value is an Array."""
    return isinstance(value, Array)


def _is_scalar(value: Any) -> bool:
    """Check if a value is a scalar (float, int, str) — not Map or Array."""
    return isinstance(value, (int, float, str, np.floating, np.integer, np.str_))


class IndexClassifier:
    """Classifies Map index values as time-indexed or period-indexed.

    Built once from DatabaseContents by collecting known timestep names
    (from timeline entities) and period names (from solve entities).  Each value is classified once: several
    writers ask about the same value, and a time series has thousands of indexes to compare.
    """

    def __init__(self, db_contents: DatabaseContents) -> None:
        self.time_indexes: set[str] = set()
        self.period_indexes: set[str] = set()
        # id(value) -> (value, is time-indexed); the value is kept so that its id cannot be reused.
        self._classified: dict[int, tuple[Any, bool]] = {}

        for (cls, _byname, pname, _alt), val in db_contents.parameter_values.items():
            if not isinstance(val, Map):
                continue
            # Timeline timestep_duration maps contain all timestep names as indexes
            if cls == "timeline" and pname == "timestep_duration":
                self.time_indexes.update(_index_texts(val.indexes))
            # Solve parameters with Map values use period names as indexes
            if cls == "solve" and pname != "solver_arguments":
                self.period_indexes.update(_index_texts(val.indexes))

    def is_time_indexed(self, value: Any) -> bool:
        """Check if a Map value contains time-series data (should go on _t sheet).

        Classification order:
        1. Explicit index_name == "time" → True
        2. Explicit index_name == "period" → False
        3. Cross-reference indexes with known timesteps/periods from the DB
        4. Fallback: large index count (>100) suggests time-series
        """
        if not isinstance(value, Map) or len(value.indexes) == 0:
            return False
        known = self._classified.get(id(value))
        if known is None:
            known = self._classified[id(value)] = (value, self._classify(value))
        return known[1]

    def _classify(self, value: Map) -> bool:
        """:meth:`is_time_indexed` for a non-empty Map, computed."""
        iname = getattr(value, "index_name", "")
        if iname == "time":
            return True
        if iname == "period":
            return False

        # Cross-reference with known indexes
        map_idxs = set(_index_texts(value.indexes))
        has_time_overlap = bool(map_idxs & self.time_indexes)
        has_period_overlap = bool(map_idxs & self.period_indexes)

        if has_time_overlap and not has_period_overlap:
            return True
        if has_period_overlap and not has_time_overlap:
            return False

        # Both or neither overlap — use count as last resort
        return len(map_idxs) > 100


# Module-level classifier instance, set by export_to_excel before writing sheets
_index_classifier: IndexClassifier | None = None


def _is_time_indexed_map(value: Any) -> bool:
    """Check if a Map value contains time-series data (should go on _t sheet, not _p)."""
    if _index_classifier is not None:
        return _index_classifier.is_time_indexed(value)
    # Fallback if classifier not initialized
    if not isinstance(value, Map) or len(value.indexes) == 0:
        return False
    return getattr(value, "index_name", "") == "time"


def _get_extra_columns_for_entity(
    entity_byname: tuple,
    entity_class_name: str,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> list[str | None]:
    """Look up extra entity column values for a given entity.

    For example, for connection_c with extra_entity_class='connection__node__node',
    finds the matching multi-dim entity and extracts the extra dimension values.

    Returns a list of values for each extra_entity_column, or Nones if not found.
    """
    if not spec.extra_entity_columns or not spec.extra_entity_class:
        return []

    extra_entities = db_contents.entities.get(spec.extra_entity_class, [])
    # The main entity name is the first element (e.g. 'ConnBat' for connection)
    main_entity_name = entity_byname[0] if entity_byname else None

    # Find the extra entity that has this main entity as its first element
    for extra_ent in extra_entities:
        extra_byname = extra_ent["entity_byname"]
        if extra_byname[0] == main_entity_name:
            # Return the extra dimensions (skip the first which is the main entity)
            extra_vals = [str(_to_native(v)) for v in extra_byname[1:]]
            # Pad or truncate to match extra_entity_columns length
            while len(extra_vals) < len(spec.extra_entity_columns):
                extra_vals.append(None)
            return extra_vals[: len(spec.extra_entity_columns)]

    return [None] * len(spec.extra_entity_columns)


# Pre-built index for fast alternative lookups, set by export_to_excel.
_entity_alts_index: dict[tuple[str, tuple], set[str]] = {}


def _build_entity_alts_index(db_contents: DatabaseContents) -> None:
    """Build a lookup from (class, byname) → set of alternatives."""
    global _entity_alts_index
    _entity_alts_index = {}
    for (cls, byname, _param, alt) in db_contents.parameter_values:
        key = (cls, byname)
        if key not in _entity_alts_index:
            _entity_alts_index[key] = set()
        _entity_alts_index[key].add(alt)
    for (cls, byname, alt) in db_contents.entity_alternatives:
        key = (cls, byname)
        if key not in _entity_alts_index:
            _entity_alts_index[key] = set()
        _entity_alts_index[key].add(alt)


def _find_alternatives_for_entity(
    entity_class: str,
    entity_byname: tuple,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> list[str]:
    """Find all alternatives that have parameter values or entity_alternatives for an entity.

    If the entity has no data at all, returns ``[""]`` so that it still
    gets written as an empty row (preserving the entity in the export).
    """
    key = (entity_class, entity_byname)
    alts = _entity_alts_index.get(key, set())

    if not alts:
        return [""]  # empty alt → entity row with no data

    return sorted(alts)


def _get_direction(entity_class: str, spec: SheetSpec) -> str | None:
    """Get the direction value for an entity class from the spec's direction_map."""
    if spec.direction_column and spec.direction_map:
        return spec.direction_map.get(entity_class)
    return None
