"""Read self-describing FlexTool Excel files.

Each sheet embeds its own metadata via a 2D grid of definitions:
- A **definition row** labels columns (alternative, entity, parameters, etc.)
- A **definition column** labels metadata rows (description, data type, etc.)
- Their intersection is the **crossing point**.

The reader auto-discovers the crossing point and interprets the sheet
layout from the embedded keywords, eliminating the need for an external
JSON import specification.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from openpyxl.utils import get_column_letter

from flextool.process_inputs.cell_workbook import open_cell_workbook

if TYPE_CHECKING:
    from openpyxl.worksheet._read_only import ReadOnlyWorksheet

    from flextool.process_inputs.cell_workbook import OdsSheet

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Keywords recognised in the definition column (row labels)
# ---------------------------------------------------------------------------

# The row of a ladder sheet (price / quantity columns) naming its parameter (``fee_above``): fee names repeat across
# classes and sheet names are cut at 31 characters.  Workbooks of 4.8 and earlier lack it (sheet name = parameter).
LADDER_ROW = "ladder"
#: The row labels the exporter writes and the reader reads: the data types, the per-column index names (a sheet
#: whose parameters' indexes differ) and the index definition (``index: time``).
DATA_TYPE_ROW = "data type"
INDEX_NAME_ROW = "index name"
INDEX_LABEL = "index:"
#: The navigate sheet's data-version cell: the label at ``(row, column)``, the version in the next column, the
#: metadata rows (behaviour-change markers, installed extensions, export flags) from the next row down.
NAVIGATE_VERSION_LABEL = "FlexTool DB version:"
NAVIGATE_VERSION_CELL = (15, 6)
#: The metadata rows ``flextool_export:<flag>`` name the flags of the export that shape the workbook, so that an update
#: of the workbook keeps its form.  They describe the workbook, not the model: the import does not store them.
EXPORT_FLAG_PREFIX = "flextool_export:"
EXPORT_FLAGS = ("omit_empty_sheets", "omit_empty_columns")

ROW_KEYWORDS = frozenset({
    "description",
    "unit",  # the units row of an export with --units-row (content ignored, like the description)
    INDEX_NAME_ROW,
    LADDER_ROW,
    DATA_TYPE_ROW,
    "parameter",
    "alternative",
    "entity",
    "index",
    "filter",
})

# Keywords that can appear as column definitions in the definition row.
# Many start with a prefix (e.g. "entity: node"), so we check prefixes.
COL_DEF_PREFIXES = (
    "alternative",
    "entity",
    "filter",
    "index",
    "parameter",
)

# Special parameter names recognised by the importer.
#
# The exporter (``excel_writer``) emits exactly ``"entity existence"`` as
# the header label and ``"TRUE"`` / ``"FALSE"`` as the cell values.  The v2
# reader is a faithful inverse of that exporter — it does NOT accept legacy
# aliases (the old ``"entity alternative"`` header is rejected so users see
# a clear error rather than silent renames).
ENTITY_EXISTENCE = "entity existence"
# The column (after ``entity existence``) and the scenario-sheet row that hold descriptions.
ENTITY_DESCRIPTION = "entity description"
SCENARIO_DESCRIPTION = "description"
# Value-cell markers.  ``(null)``: a null — an entry of a map on a row with an index, the whole value on a row whose
# index cell is empty or holds the marker (and on a sheet without an index column).  ``(empty)``: an empty array or
# map, written as a whole value.  See docs/excel_interface.md.
NULL_MARKER = "(null)"
EMPTY_MARKER = "(empty)"
_MARKERS = (NULL_MARKER, EMPTY_MARKER)


class Cell(NamedTuple):
    """A cell of a workbook, for messages; row and column from 0."""

    sheet: str
    row: int
    column: int

    @property
    def name(self) -> str:
        return f"{get_column_letter(self.column + 1)}{self.row + 1}"

    def __str__(self) -> str:
        return f"sheet '{self.sheet}', cell {self.name}"


def _description_record(entity_class: str, entity_byname: tuple[str, ...], description: str,
                        cell: tuple[int, int]) -> dict[str, Any]:
    """The record of an entity's description (an ``entity description`` cell)."""
    return {"alternative": None, "entity_class": entity_class, "entity_byname": entity_byname,
            "param_name": ENTITY_DESCRIPTION, "value": description, "index_value": None, "index_name": None,
            "cell": cell}


def _record_index(val: str, index_val: str | None) -> str | None:
    """The index of the record of the value cell *val* on a row with the index *index_val*.

    A marker on a row without an index, or whose index cell holds a marker, is a whole value: a null gets no index
    (a scalar record, written as a null), an empty collection the :data:`EMPTY_MARKER` (the writer rebuilds the
    empty Array or Map from its group).  Anything else keeps the row's index.
    """
    if val in _MARKERS and (not index_val or index_val in _MARKERS):
        return EMPTY_MARKER if val == EMPTY_MARKER else None
    return index_val
# Strings the exporter EVER emits for a boolean-valued cell (case-insensitive
# match).  Anything else is treated as a data error and raised — silent
# coercion of ``"yes"`` / ``"no"`` / ``"1"`` would mask data corruption.
_BOOL_TRUE_LITERAL = "true"
_BOOL_FALSE_LITERAL = "false"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EntityClassDef:
    """One entity class mapping parsed from the entity definition."""
    class_name: str
    dimensions: list[str]


@dataclass
class SheetMetadata:
    """Parsed metadata from a single sheet."""

    sheet_name: str

    # Crossing point coordinates (0-based)
    def_row: int = 0       # the definition row index
    def_col: int = 0       # the definition column index

    # Column definitions (from the definition row, left of crossing)
    # Each maps column index -> definition string
    col_defs: dict[int, str] = field(default_factory=dict)

    # Row definitions (from the definition column, above crossing)
    # Each maps row index -> definition string
    row_defs: dict[int, str] = field(default_factory=dict)

    # Parameter names (from the definition row, right of crossing)
    # Maps column index -> parameter name
    param_cols: dict[int, str] = field(default_factory=dict)

    # Default parameter name (from "parameter: xxx" in the label cell)
    default_parameter: str | None = None

    # Default data type (from "data type: xxx" in the label cell)
    default_data_type: str | None = None

    # Data types per parameter column index
    data_types: dict[int, str] = field(default_factory=dict)

    # Descriptions per parameter column index
    descriptions: dict[int, str] = field(default_factory=dict)

    # Index names per data column (an ``index name`` row); a column without one uses ``index_name``
    index_names: dict[int, str] = field(default_factory=dict)

    # The parameter a ladder sheet's price / quantity columns belong to (its ``ladder`` row), or None
    ladder_parameter: str | None = None

    # Parsed entity class definitions
    entity_classes: list[EntityClassDef] = field(default_factory=list)

    # Filter column index and regex map {class_name: pattern}
    filter_col: int | None = None
    filter_map: dict[str, str] = field(default_factory=dict)

    # Index column/row info
    index_col: int | None = None
    index_name: str | None = None

    # Extra index columns (for ladder-style sheets with multiple ``index:`` cols
    # on the left, e.g. ``index: period | index: tier``).  Each entry is
    # ``(column_index, axis_name)``.  When non-empty, ``index_col`` /
    # ``index_name`` carries the LAST entry; ``extra_index_cols`` carries the
    # preceding ones in left-to-right order so the data extractor can recover
    # all index levels.
    extra_index_cols: list[tuple[int, str]] = field(default_factory=list)

    # Alternative column index (or None if alternatives are in a row)
    alt_col: int | None = None

    # Entity existence column index
    entity_existence_col: int | None = None
    entity_description_col: int | None = None

    # Data start row (0-based, first row after all metadata rows)
    data_start_row: int = 0

    # Whether this is a transposed (timeseries-style) sheet
    is_transposed: bool = False

    # For transposed: row indices for alternative, parameter, entity (its first dimension; the rows after it hold
    # the other dimensions) and the filter (merged classes, ``filter_map``)
    alt_row: int | None = None
    param_row: int | None = None
    entity_row: int | None = None
    filter_row: int | None = None
    index_col_transposed: int | None = None  # column with index values (usually 0)

    # Whether this is a stochastic (_s) sheet — a transposed sheet whose
    # entity / alternative / parameter live in COLUMN headers (like a
    # timeseries sheet) but whose index is a MULTI-LEVEL nested Map spread
    # across N left-side ``index:`` columns (one column per Map level).
    # The definition column (carrying the ``parameter:`` triplet, the
    # ``entity:`` label and the ``alternative`` label) sits at ``def_col``
    # (= number of index columns).  Each data column to its right is one
    # (entity, alternative) series whose cells carry the leaf scalars.
    is_stochastic: bool = False

    # Ordered ``(column_index, axis_name)`` for the stochastic index
    # columns, left-to-right (outermost Map level first).
    stoch_index_cols: list[tuple[int, str]] = field(default_factory=list)


@dataclass(eq=False)
class SheetGrid:
    """The cell values of one worksheet, read in one pass (:func:`read_sheet_grid`).

    ``max_row`` / ``max_column`` (1-based, as openpyxl counts) reach the last row / column holding a cell in the
    file, a cell without a value included (a formatted one); 1 when the sheet holds none.
    """
    title: str
    rows: list[tuple[Any, ...]]  # row r (0-based): the values of columns 0.. up to the row's last cell
    max_row: int
    max_column: int


def read_sheet_grid(ws: ReadOnlyWorksheet | OdsSheet) -> SheetGrid:
    """The values of a worksheet of a workbook :func:`open_cell_workbook` opened, read row by row in one pass.

    The size the file declares is not used: a sheet without one, or with a wrong one, is read to its last cell.
    """
    ws.reset_dimensions()
    rows: list[tuple[Any, ...]] = []
    max_row = max_column = 1
    for r, row in enumerate(ws.iter_rows(values_only=True), start=1):
        if row:  # a row runs to its last cell (with or without a value); a row without cells is empty
            max_row = r
            max_column = max(max_column, len(row))
        rows.append(row)
    return SheetGrid(ws.title, rows, max_row, max_column)


# ---------------------------------------------------------------------------
# Crossing point detection
# ---------------------------------------------------------------------------


def _cell_value(ws: SheetGrid, row: int, col: int) -> str:
    """Get cell value as stripped string (0-based row/col)."""
    if row < 0 or col < 0:
        raise ValueError(f"Sheet '{ws.title}': no cell at row {row + 1}, column {col + 1}")
    try:
        val = ws.rows[row][col]
    except IndexError:
        return ""
    if val is None:
        return ""
    return str(val).strip()


def _is_info_row(text: str) -> bool:
    """Check if text is an INFO row (to be skipped by the reader)."""
    return text.upper().startswith("INFO:")


def _is_keyword(text: str) -> bool:
    """Check if text starts with a recognised keyword."""
    t = text.lower()
    for prefix in COL_DEF_PREFIXES:
        if t == prefix or t.startswith(prefix + ":") or t.startswith(prefix + " "):
            return True
    if t in ROW_KEYWORDS:
        return True
    return False


def find_crossing_point(ws: SheetGrid) -> tuple[int, int]:
    """Find the crossing point of the definition row and definition column.

    Algorithm:
    1. Scan row 0 (Excel row 1) rightward until a recognised keyword is found.
       That column is the definition column.
    2. Scan that column downward until an empty cell.  Go back one row.
       That row is the definition row.

    Returns:
        (def_row, def_col) — 0-based indices.

    Raises:
        ValueError: if no crossing point can be found.
    """
    max_col = ws.max_column

    # Step 1: scan row 0 rightward for a keyword
    def_col = None
    for c in range(max_col):
        val = _cell_value(ws, 0, c)
        if val and _is_keyword(val):
            def_col = c
            break

    if def_col is None:
        raise ValueError(
            f"Sheet '{ws.title}': could not find definition column "
            f"(no keyword found in row 1)"
        )

    # Step 2: scan definition column downward until empty cell
    max_row = ws.max_row
    def_row = 0
    for r in range(max_row):
        val = _cell_value(ws, r, def_col)
        if not val:
            # Empty cell found — go back one
            def_row = max(0, r - 1)
            break
    else:
        # No empty cell found — last row with content
        def_row = max_row - 1

    return (def_row, def_col)


# ---------------------------------------------------------------------------
# Definition parsing
# ---------------------------------------------------------------------------


def _parse_entity_def(text: str) -> list[EntityClassDef]:
    """Parse an entity definition string.

    Examples:
        "entity: node"
            → [EntityClassDef("node", ["node"])]
        "entity: commodity, node"
            → [EntityClassDef("commodity__node", ["commodity", "node"])]
        "entity: (unit__inputNode: (unit, node), unit__outputNode: (unit, node))"
            → [EntityClassDef("unit__inputNode", ["unit", "node"]),
               EntityClassDef("unit__outputNode", ["unit", "node"])]
    """
    # Strip "entity:" prefix
    text = text.strip()
    if text.lower().startswith("entity:"):
        text = text[len("entity:"):].strip()
    elif text.lower().startswith("entity name:"):
        text = text[len("entity name:"):].strip()
    elif text.lower() == "entity":
        return []

    # Check for multi-class syntax: (class1: (dim1, dim2), class2: (dim3, dim4))
    if text.startswith("(") and text.endswith(")"):
        inner = text[1:-1].strip()
        results = []
        # Split on top-level commas (not inside parens)
        parts = _split_top_level(inner)
        for part in parts:
            part = part.strip()
            # Parse "class_name: (dim1, dim2)"
            match = re.match(r'(\w+)\s*:\s*\(([^)]+)\)', part)
            if match:
                class_name = match.group(1).strip()
                dims = [d.strip() for d in match.group(2).split(",")]
                results.append(EntityClassDef(class_name, dims))
        return results

    # Simple case: "node" or "commodity, node"
    dims = [d.strip() for d in text.split(",")]
    if len(dims) == 1:
        return [EntityClassDef(dims[0], dims)]
    else:
        class_name = "__".join(dims)
        return [EntityClassDef(class_name, dims)]


def _split_top_level(text: str) -> list[str]:
    """Split text on commas that are not inside parentheses."""
    parts = []
    depth = 0
    current = []
    for ch in text:
        if ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    if current:
        parts.append("".join(current))
    return parts


def _parse_filter_def(text: str) -> dict[str, str]:
    """Parse a filter definition string.

    Example:
        "filter: {unit__inputNode: ^input$, unit__outputNode: ^output$}"
        → {"unit__inputNode": "^input$", "unit__outputNode": "^output$"}
    """
    text = text.strip()
    if text.lower().startswith("filter:"):
        text = text[len("filter:"):].strip()

    # Remove outer braces or parens
    if (text.startswith("{") and text.endswith("}")) or \
       (text.startswith("(") and text.endswith(")")):
        text = text[1:-1].strip()

    result = {}
    for part in _split_top_level(text):
        part = part.strip()
        if ":" in part:
            key, val = part.split(":", 1)
            result[key.strip()] = val.strip()
    return result


def _parse_index_def(text: str) -> str:
    """Parse an index definition: "index: time" → "time"."""
    text = text.strip()
    if text.lower().startswith(INDEX_LABEL):
        return text[len(INDEX_LABEL):].strip()
    return text


def _parse_default_value(text: str) -> tuple[str, str | None]:
    """Parse a definition that may have a default value.

    "parameter: profile" → ("parameter", "profile")
    "parameter"          → ("parameter", None)
    "data type: float"   → ("data type", "float")

    Also handles the triplet format with ``|`` separator:
    "parameter: profile | data type: float | description: ..."
    → ("parameter", "profile")
    """
    # Handle | separator: only parse the first segment
    if "|" in text:
        text = text.split("|")[0].strip()

    for keyword in sorted(ROW_KEYWORDS, key=len, reverse=True):
        if text.lower().startswith(keyword):
            rest = text[len(keyword):].strip()
            if rest.startswith(":"):
                return keyword, rest[1:].strip()
            elif rest == "":
                return keyword, None
    return text, None


def _extract_triplet_field(text: str, field: str) -> str | None:
    """Return the value of a labelled segment in a pipe-separated triplet.

    Looks for ``<field>: <value>`` inside a ``"a | b | c"`` style string
    (case-insensitive on the field name).  Returns the trimmed value or
    ``None`` when the field isn't present.
    """
    if not text or "|" not in text:
        return None
    fl = field.lower()
    for seg in text.split("|"):
        s = seg.strip()
        if s.lower().startswith(fl + ":"):
            return s[len(field) + 1:].strip()
    return None


# ---------------------------------------------------------------------------
# Sheet metadata extraction
# ---------------------------------------------------------------------------


def parse_sheet_metadata(ws: SheetGrid) -> SheetMetadata | None:
    """Parse a sheet's embedded metadata.

    Returns None if the sheet has no recognisable metadata (e.g. navigate, version).
    """
    try:
        def_row, def_col = find_crossing_point(ws)
    except ValueError:
        return None

    meta = SheetMetadata(sheet_name=ws.title, def_row=def_row, def_col=def_col)

    # --- Parse row definitions (definition column, above crossing point) ---
    for r in range(def_row):
        val = _cell_value(ws, r, def_col)
        if val:
            meta.row_defs[r] = val

    # The crossing point cell itself is also a row def
    crossing_val = _cell_value(ws, def_row, def_col)
    if crossing_val:
        meta.row_defs[def_row] = crossing_val

    # --- Parse column definitions (definition row, left of crossing) ---
    for c in range(def_col):
        val = _cell_value(ws, def_row, c)
        if val:
            meta.col_defs[c] = val.strip()

    # --- Interpret column definitions ---
    # Multiple ``index:`` columns on the left are recorded in
    # ``extra_index_cols`` (in column order); the rightmost wins for
    # ``index_col`` / ``index_name`` to keep backwards compatibility with
    # single-index sheets.
    index_seen: list[tuple[int, str]] = []
    for c, defn in meta.col_defs.items():
        dl = defn.lower()
        if dl == "alternative":
            meta.alt_col = c
        elif dl.startswith("entity"):
            meta.entity_classes = _parse_entity_def(defn)
        elif dl.startswith("filter"):
            meta.filter_col = c
            meta.filter_map = _parse_filter_def(defn)
        elif dl.startswith("index"):
            index_seen.append((c, _parse_index_def(defn)))
    if index_seen:
        index_seen.sort()
        meta.index_col, meta.index_name = index_seen[-1]
        # Preceding (left-of-rightmost) index columns become extras.
        meta.extra_index_cols = list(index_seen[:-1])

    # --- Parse parameter columns (definition row, right of crossing) ---
    # Stop at the first empty cell (separator column before parameter reference)
    max_col = ws.max_column
    for c in range(def_col + 1, max_col):
        val = _cell_value(ws, def_row, c)
        if not val:
            break  # empty separator column = end of parameter area
        vl = val.lower()
        if vl == ENTITY_EXISTENCE:
            meta.entity_existence_col = c
            meta.param_cols[c] = ENTITY_EXISTENCE
        elif vl == ENTITY_DESCRIPTION:
            meta.entity_description_col = c
        else:
            meta.param_cols[c] = val

    # --- Parse crossing point for defaults ---
    # The exporter names every parameter column; a hand-edited sheet may label empty columns by the crossing's
    # ``parameter: <default>``.
    keyword, default = _parse_default_value(crossing_val)
    if keyword.lower() == "parameter" and default:
        meta.default_parameter = default
        # Apply default to all param columns that are empty
        for c in range(def_col + 1, max_col):
            if c not in meta.param_cols:
                val = _cell_value(ws, def_row, c)
                if not val:
                    meta.param_cols[c] = default

    # --- Parse row metadata (description, data type) ---
    for r, label in meta.row_defs.items():
        if r == def_row:
            continue  # skip the definition row itself
        kw, default_val = _parse_default_value(label)
        kw_lower = kw.lower()

        if kw_lower == "description":
            for c in meta.param_cols:
                desc = _cell_value(ws, r, c)
                if desc:
                    meta.descriptions[c] = desc

        elif kw_lower == "index name":
            for c in meta.param_cols:
                name = _cell_value(ws, r, c)
                if name:
                    meta.index_names[c] = name

        elif kw_lower == LADDER_ROW:
            names = {_cell_value(ws, r, c) for c in meta.param_cols} - {""}
            if len(names) > 1:
                raise ValueError(f"Sheet '{ws.title}': the {LADDER_ROW} row names more than one parameter: "
                                 f"{', '.join(sorted(names))}.")
            meta.ladder_parameter = names.pop() if names else None

        elif kw_lower == "data type":
            if default_val:
                meta.default_data_type = default_val
            for c in meta.param_cols:
                dt = _cell_value(ws, r, c)
                # NOTE: ``.lower()`` is defensive — the exporter already
                # emits all data-type labels lowercase ("float", "string",
                # "string (array)", "*-1d-map", ...; "boolean (array)" in
                # workbooks from FlexTool 4.7.0 and earlier).
                # Kept in case a hand-edited sheet uses mixed case so the
                # downstream dtype dispatch (``_convert_value``) keeps
                # matching its lowercase ``elif`` branches.
                if dt:
                    meta.data_types[c] = dt.lower()
                elif default_val:
                    meta.data_types[c] = default_val.lower()

    # Data starts after the definition row
    meta.data_start_row = def_row + 1

    return meta


def parse_link_sheet_metadata(ws: SheetGrid) -> SheetMetadata | None:
    """Parse a link-only sheet (no parameters, just entity dimensions).

    Link sheets have a simpler format:
        Row 1: navigate link
        Row 2: entity definition in col A, dimension names in cols B+, optionally then ``alternative`` and
               ``entity existence``
        Row 3+: data
    """
    meta = SheetMetadata(sheet_name=ws.title)

    # Look for entity definition in column A, rows 1-3
    for r in range(min(3, ws.max_row)):
        val = _cell_value(ws, r, 0)
        if val.lower().startswith("entity"):
            meta.entity_classes = _parse_entity_def(val)
            meta.def_row = r
            meta.data_start_row = r + 1
            for c in range(1, ws.max_column):
                label = _cell_value(ws, r, c).lower()
                if label == "alternative":
                    meta.alt_col = c
                elif label == ENTITY_EXISTENCE:
                    meta.entity_existence_col = c
                elif label == ENTITY_DESCRIPTION:
                    meta.entity_description_col = c
            return meta

    return None


def parse_transposed_sheet_metadata(ws: SheetGrid) -> SheetMetadata | None:
    """Parse a transposed (timeseries-style) sheet.

    In transposed sheets, column B serves as the row definition column:
    - Row with "alternative" in col B → alternative values in cols C+
    - Row with "parameter" in col B → parameter names in cols C+
    - Row with "entity: X" in col B → entity names in cols C+
    - Column A has "index: time" and time values below
    """
    meta = SheetMetadata(sheet_name=ws.title, is_transposed=True)
    max_row = ws.max_row

    # Scan column A for "index:" definition (skip INFO rows)
    for r in range(min(10, max_row)):
        val = _cell_value(ws, r, 0)
        if _is_info_row(val):
            continue
        if val.lower().startswith("index:"):
            meta.index_name = _parse_index_def(val)
            meta.index_col_transposed = 0
            meta.data_start_row = r + 1

    # Scan column B for row role definitions (skip INFO rows)
    label_col = 1  # column B
    datatype_row: int | None = None
    default_row: int | None = None
    index_name_row: int | None = None
    for r in range(min(10, max_row)):
        val_a = _cell_value(ws, r, 0)
        if _is_info_row(val_a):
            continue
        val = _cell_value(ws, r, label_col)
        if not val:
            continue
        vl = val.lower()
        kw, default_val = _parse_default_value(val)
        kw_lower = kw.lower()

        if vl == "alternative" or vl.startswith("alternative"):
            meta.alt_row = r
        elif kw_lower == "data type":
            # Multi-param _t sheets carry a per-column data-type row so the
            # leaf scalar type survives the round-trip (single-param sheets
            # fold it into the triplet instead).
            datatype_row = r
            if default_val:
                meta.default_data_type = default_val.lower()
        elif kw_lower == "parameter":
            meta.param_row = r
            if default_val:
                meta.default_parameter = default_val
        elif kw_lower == "index name":
            index_name_row = r
        elif kw_lower == "default":
            # Multi-param _t sheets show each column's default under the
            # parameter row.  It is a header row, not a time step.
            default_row = r
        elif vl.startswith("entity"):
            meta.entity_row = r
            meta.entity_classes = _parse_entity_def(val)
        elif vl.startswith("filter"):
            meta.filter_row, meta.filter_map = r, _parse_filter_def(val)

    # Read per-column data types (one per transposed data column, C+).
    if datatype_row is not None:
        max_col = ws.max_column
        for c in range(2, max_col):
            dt = _cell_value(ws, datatype_row, c)
            if dt:
                meta.data_types[c] = dt.lower()

    # Per-column index names (columns whose index names differ).
    if index_name_row is not None:
        for c in range(2, ws.max_column):
            name = _cell_value(ws, index_name_row, c)
            if name:
                meta.index_names[c] = name

    # Determine data start row (row after last metadata row)
    metadata_rows = [
        r for r in [meta.alt_row, meta.param_row, *_entity_rows(meta, ws, label_col), datatype_row, default_row, index_name_row]
        if r is not None
    ]
    if metadata_rows:
        meta.data_start_row = max(metadata_rows) + 1

    return meta


# ---------------------------------------------------------------------------
# Scenario sheet parsing
# ---------------------------------------------------------------------------


def _is_scenario_sheet(ws: SheetGrid) -> bool:
    """Check if the worksheet is a scenario sheet.

    Scenario sheets have "Scenario names" in row 1, col 2 (0-based: row 0, col 1).
    """
    val = _cell_value(ws, 0, 1)
    return val.lower() == "scenario names" if val else False


def parse_scenario_sheet(ws: SheetGrid) -> SheetData:
    """Parse a scenario sheet into SheetData records.

    Scenario sheet layout (Excel rows, 1-based):
        Row 1: navigate | Scenario names | ...
        Row 2: (empty)  | scenario_1     | scenario_2 | ...
        Row 3: base_alternative | alt_for_s1 | alt_for_s2 | ...
        Row 4: alternative_1   | alt_for_s1 | alt_for_s2 | ...
        Row 5: alternative_2   | (empty)    | alt_for_s2 | ...
        ...
        Row N: description     | text       | text       | ...  (optional, below the alternative rows)

    Produces records with:
        entity_class = "scenario"
        entity_byname = (scenario_name,)
        param_name = row label (e.g. "base_alternative", "alternative_1")
        alternative = the alternative name in that cell
        value = the rank (row index - 2, i.e. base_alternative=0, alternative_1=1, ...)
    and, for the description row, param_name = ``description``, alternative None and value the text.
    """
    meta = SheetMetadata(sheet_name=ws.title)
    meta.entity_classes = [EntityClassDef("scenario", ["scenario"])]
    data = SheetData(sheet_name=ws.title, metadata=meta)

    max_row = ws.max_row
    max_col = ws.max_column

    # Row 2 (0-based row 1): scenario names in cols B+ (0-based col 1+)
    scenario_names: dict[int, str] = {}
    for c in range(1, max_col):
        name = _cell_value(ws, 1, c)
        if name:
            scenario_names[c] = name

    if not scenario_names:
        return data
    # Every named scenario, also one without alternatives: a description record (its text from the description row)
    for c, scenario_name in scenario_names.items():
        data.records.append({"cell": (1, c),
            "entity_class": "scenario", "entity_byname": (scenario_name,), "param_name": SCENARIO_DESCRIPTION,
            "alternative": None, "value": None, "index_value": None, "index_name": None,
        })

    # Row 3+ (0-based row 2+): row label in col A, alternative names in cols B+
    for r in range(2, max_row):
        row_label = _cell_value(ws, r, 0)
        if not row_label:
            continue

        rank = r - 2  # base_alternative (row 2, 0-based) = rank 0
        is_description = row_label.lower() == SCENARIO_DESCRIPTION

        for c, scenario_name in scenario_names.items():
            alt_name = _cell_value(ws, r, c)
            if not alt_name:
                continue
            if is_description:
                data.records.append({"cell": (r, c),
                    "entity_class": "scenario", "entity_byname": (scenario_name,), "param_name": SCENARIO_DESCRIPTION,
                    "alternative": None, "value": alt_name, "index_value": None, "index_name": None,
                })
                continue

            data.records.append({
                "cell": (r, c),
                "entity_class": "scenario",
                "entity_byname": (scenario_name,),
                "param_name": row_label,
                "alternative": alt_name,
                "value": rank,
                "index_value": None,
                "index_name": None,
            })

    return data


# ---------------------------------------------------------------------------
# Stochastic (_s) sheet parsing
# ---------------------------------------------------------------------------


def _is_index_label(text: str) -> bool:
    """Return True when *text* is an ``index:`` column definition."""
    return text.lower().startswith("index:") or text.lower() == "index"


def _find_stochastic_def_col(ws: SheetGrid) -> int | None:
    """Locate the definition column of a stochastic (_s) sheet, or None.

    A stochastic sheet is a transposed sheet whose nested-Map index is
    spread across ``N`` left-side ``index:`` columns (one per Map level)
    followed by a definition column that carries the ``alternative`` /
    ``parameter`` / ``entity`` row roles (the entity/alt/param VALUES live
    in the column headers to its right, like a timeseries sheet).

    The signal: there are at least TWO ``index:`` columns on the left, and
    immediately after the last of them comes a column whose header rows
    carry the ``alternative`` (and ``parameter`` / ``entity``) role
    labels.  A single-index transposed sheet (timeseries) keeps its lone
    ``index:`` in column A and its def labels in column B — that case is
    handled by the existing transposed path and is explicitly NOT matched
    here (it has fewer than two ``index:`` columns).
    """
    max_row = ws.max_row
    max_col = ws.max_column
    scan_rows = min(8, max_row)

    # The role-definition row is the one carrying the ``alternative`` label
    # (in the definition column).  On a stochastic sheet that same row also
    # carries the ``index:`` labels for every Map level in the columns to
    # its left.  Anchor on that row, then verify the left columns are all
    # ``index:``.
    for role_row in range(scan_rows):
        def_col: int | None = None
        for c in range(max_col):
            if _cell_value(ws, role_row, c).lower() == "alternative":
                def_col = c
                break
        if def_col is None or def_col < 2:
            # Need at least two ``index:`` columns to the left to be a
            # genuine nested-Map (multi-index) sheet; a lone ``index:`` in
            # column A is an ordinary single-index transposed sheet.
            continue
        if all(
            _is_index_label(_cell_value(ws, role_row, c)) for c in range(def_col)
        ):
            return def_col
    return None


def parse_stochastic_sheet_metadata(ws: SheetGrid, def_col: int) -> SheetMetadata:
    """Parse a stochastic (_s) sheet's embedded metadata.

    ``def_col`` is the 0-based definition column index (= the number of
    left-side ``index:`` columns).  The header rows carry the role labels
    (``parameter:``, ``entity:``, ``alternative``) in that column; the
    entity / alternative / leaf-data values live in the columns to its
    right (transposed).  The ``index:`` columns 0..def_col-1 give the
    nested-Map level axis names, outermost first.
    """
    meta = SheetMetadata(
        sheet_name=ws.title, is_transposed=True, is_stochastic=True,
    )
    meta.def_col = def_col
    max_row = ws.max_row
    scan_rows = min(8, max_row)

    # Index columns (left of def_col), in order.  Axis name comes from the
    # role-definition row; collect from whichever header row carries it.
    for c in range(def_col):
        axis = ""
        for r in range(scan_rows):
            val = _cell_value(ws, r, c)
            if val and _is_index_label(val):
                axis = _parse_index_def(val)
                break
        meta.stoch_index_cols.append((c, axis))
    if meta.stoch_index_cols:
        # Keep single-index compatibility fields pointing at the LAST level.
        meta.index_col, meta.index_name = meta.stoch_index_cols[-1]

    # Role rows in the definition column.
    triplet_dtype: str | None = None
    for r in range(scan_rows):
        val = _cell_value(ws, r, def_col)
        if not val:
            continue
        vl = val.lower()
        kw, default_val = _parse_default_value(val)
        kw_lower = kw.lower()
        if vl == "alternative" or vl.startswith("alternative"):
            meta.alt_row = r
        elif kw_lower == "parameter":
            meta.param_row = r
            if default_val:
                meta.default_parameter = default_val
            # The single-param triplet carries the canonical data type.
            triplet_dtype = _extract_triplet_field(val, "data type")
        elif vl.startswith("entity"):
            meta.entity_row = r
            meta.entity_classes = _parse_entity_def(val)
        elif vl.startswith("filter"):
            meta.filter_row, meta.filter_map = r, _parse_filter_def(val)

    if triplet_dtype:
        meta.default_data_type = triplet_dtype.lower()

    # Data rows start after the last header (role) row.
    role_rows = [
        r for r in (meta.alt_row, meta.param_row, *_entity_rows(meta, ws, def_col))
        if r is not None
    ]
    meta.data_start_row = (max(role_rows) + 1) if role_rows else def_col + 1
    return meta


def _extract_stochastic(ws: SheetGrid, meta: SheetMetadata) -> SheetData:
    """Extract per-leaf records from a stochastic (_s) sheet.

    Each data column (def_col+1 onward) is one (entity, alternative)
    series.  Each data row carries one full nested-Map index tuple in the
    left ``index:`` columns.  We emit one record per (column, row) cell,
    carrying the first N-1 index levels in ``extra_index_values`` and the
    last level in ``index_value`` / ``index_name`` — mirroring the ladder
    reader so the DB-side nested-Map reconstruction can rebuild the
    full ``Map(idx0 -> Map(idx1 -> ... -> leaf))``.
    """
    data = SheetData(sheet_name=meta.sheet_name, metadata=meta)
    max_row = ws.max_row
    max_col = ws.max_column
    def_col = meta.def_col

    leaf_dtype = meta.default_data_type or "string"

    for c in range(def_col + 1, max_col):
        alt = _cell_value(ws, meta.alt_row, c) if meta.alt_row is not None else None
        pname = (
            _cell_value(ws, meta.param_row, c) if meta.param_row is not None else None
        )
        if not pname and meta.default_parameter:
            pname = meta.default_parameter
        entity = _column_entity(ws, meta, c)
        if not alt or entity is None or not pname:
            continue
        entity_class, entity_byname = entity
        cell: tuple[int, int] | None = None     # the first of the value: all its records share it

        for r in range(meta.data_start_row, max_row):
            val = _cell_value(ws, r, c)
            if not val:
                continue
            cell = cell or (r, c)
            # Read all index levels for this row.
            level_vals: list[tuple[str, str | None]] = []
            for col_idx, axis in meta.stoch_index_cols:
                level_vals.append((axis, _cell_value(ws, r, col_idx) or None))
            if val in _MARKERS and level_vals and level_vals[0][1] in _MARKERS:
                # A null or empty value as a whole: a record of its own, without index levels
                data.records.append({
                    "alternative": alt, "entity_class": entity_class.class_name, "entity_byname": entity_byname,
                    "param_name": pname, "value": _convert_value(val, leaf_dtype),
                    "index_value": _record_index(val, None), "index_name": None, "data_type": leaf_dtype, "cell": cell,
                })
                continue
            # A row missing any index level is malformed — skip it.
            if any(v is None for _, v in level_vals):
                continue

            converted = _convert_value(val, leaf_dtype)
            record: dict[str, Any] = {
                "alternative": alt,
                "entity_class": entity_class.class_name,
                "entity_byname": entity_byname,
                "param_name": pname,
                "value": converted,
                "index_value": level_vals[-1][1],
                "index_name": level_vals[-1][0],
                "data_type": leaf_dtype,
                "cell": cell,
            }
            if len(level_vals) > 1:
                record["extra_index_values"] = level_vals[:-1]
            data.records.append(record)

    return data


# ---------------------------------------------------------------------------
# Determine sheet type and parse accordingly
# ---------------------------------------------------------------------------


def detect_and_parse_sheet(ws: SheetGrid) -> tuple[SheetMetadata | None, bool]:
    """Auto-detect sheet type and parse its metadata.

    Tries scenario first, then standard (constant/periodic), then link,
    then transposed.

    Returns:
        (metadata, is_scenario) — metadata is None for unrecognised sheets.
        is_scenario is True when the sheet is a scenario sheet (needs special
        extraction via parse_scenario_sheet).
    """
    # A sheet of one row holds no data (a sheet of one column can: a link sheet of a one-dimensional class)
    if ws.max_row < 2:
        return None, False

    # Check for scenario sheet: "Scenario names" in row 1, col B
    if _is_scenario_sheet(ws):
        return SheetMetadata(sheet_name=ws.title), True

    # Check for a stochastic (_s) sheet: N>=2 left ``index:`` columns then a
    # definition column carrying the transposed entity/alt/param roles.  Must
    # run BEFORE the standard-sheet probe, which would otherwise misread the
    # transposed ``alternative`` value header as a parameter column.
    stoch_def_col = _find_stochastic_def_col(ws)
    if stoch_def_col is not None:
        return parse_stochastic_sheet_metadata(ws, stoch_def_col), False

    # Check for transposed sheet first: "alternative" or "parameter" in column B (row 0-4)
    for r in range(min(5, ws.max_row)):
        val_a = _cell_value(ws, r, 0)
        if val_a and _is_info_row(val_a):
            continue  # skip INFO rows
        val_b = _cell_value(ws, r, 1)  # column B
        if val_b:
            vl = val_b.lower()
            if vl in ("alternative", "parameter") or vl.startswith("parameter:"):
                return parse_transposed_sheet_metadata(ws), False

    # Check for standard sheet (has keywords like "description" in row 1)
    for c in range(2, min(20, ws.max_column)):  # start at col C (skip A=navigate, B)
        val = _cell_value(ws, 0, c)
        if val and _is_keyword(val) and val.lower() != "navigate":
            return parse_sheet_metadata(ws), False

    # Check for link sheet (entity: in column A)
    for r in range(min(5, ws.max_row)):
        val = _cell_value(ws, r, 0)
        if val.lower().startswith("entity:") or val.lower().startswith("entity "):
            return parse_link_sheet_metadata(ws), False

    # Check for transposed sheet (column B has keywords like "alternative", "parameter")
    for r in range(min(10, ws.max_row)):
        val = _cell_value(ws, r, 1)
        if val and val.lower() in ("alternative", "parameter"):
            return parse_transposed_sheet_metadata(ws), False

    return None, False


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------


@dataclass
class SheetData:
    """Extracted data from one sheet, ready for DB import."""

    sheet_name: str
    metadata: SheetMetadata

    # For each entity class mapping:
    #   list of dicts with keys: alternative, entity_byname, param_name, value,
    #                            entity_existence (bool or None)
    records: list[dict[str, Any]] = field(default_factory=list)

    # Entity relationships (for link sheets): list of entity_byname tuples, and the (0-based) row of each
    link_entities: list[tuple[str, ...]] = field(default_factory=list)
    link_rows: list[int] = field(default_factory=list)


def extract_sheet_data(ws: SheetGrid, meta: SheetMetadata) -> SheetData:
    """Extract data records from a parsed sheet."""
    if meta.is_stochastic:
        return _extract_stochastic(ws, meta)
    elif meta.is_transposed:
        return _extract_transposed(ws, meta)
    elif not meta.param_cols and meta.entity_classes:
        return _extract_link(ws, meta)
    else:
        return _extract_standard(ws, meta)


def _extract_standard(ws: SheetGrid, meta: SheetMetadata) -> SheetData:
    """Extract data from a standard (constant/periodic) sheet."""
    data = SheetData(sheet_name=meta.sheet_name, metadata=meta)
    max_row = ws.max_row

    # The entity def column ("entity:" in col_defs) and the dimension columns after it (as many as the
    # entity_classes definitions have dimensions) name the entity.
    entity_col: int | None = None
    for c, defn in meta.col_defs.items():
        if defn.lower().startswith("entity"):
            entity_col = c
            break

    # Dimension element columns follow the entity column, as many as the most dimensions of its classes
    if meta.entity_classes:
        max_dims = max(len(ec.dimensions) for ec in meta.entity_classes)
    else:
        max_dims = 0

    if entity_col is not None and max_dims > 1:
        # For multi-dim entities, dimension element columns follow the entity column.
        # There are exactly max_dims dimension columns after the entity column.
        dim_cols = list(range(entity_col + 1, entity_col + 1 + max_dims))
    elif entity_col is not None:
        dim_cols = []  # single-dim: entity name is in entity_col itself
    else:
        dim_cols = []

    for r in range(meta.data_start_row, max_row):
        # Read alternative.  Normalise empty cells to ``None`` (rather than
        # ``""``) so downstream entity-only records propagate a real
        # absence — the writer's alt-creation step skips falsy names and
        # discards entity-only records before parameter writes, so a
        # synthesised ``""`` would create an empty-string alternative
        # in SpineDB.
        if meta.alt_col is not None:
            alt = _cell_value(ws, r, meta.alt_col) or None
        else:
            alt = None

        # Read entity byname
        if entity_col is not None:
            if max_dims <= 1:
                ent_name = _cell_value(ws, r, entity_col)
                entity_byname = (ent_name,) if ent_name else None
            else:
                elements = []
                for dc in dim_cols:
                    elements.append(_cell_value(ws, r, dc))
                if any(elements):
                    entity_byname = tuple(elements)
                else:
                    entity_byname = None
        else:
            entity_byname = None

        if entity_byname is None:
            continue

        # Determine entity class for this row (using filter if present)
        filter_val = _cell_value(ws, r, meta.filter_col) if meta.filter_col is not None else None
        entity_class = _filtered_class(meta, filter_val, f"row {r + 1}")
        if entity_class is None:
            continue

        # Read index value (for periodic/map sheets)
        index_val = None
        if meta.index_col is not None:
            index_val = _cell_value(ws, r, meta.index_col) or None

        # Read extra index values (e.g. ladder sheets carry index: period
        # + index: tier).  We keep them in the same column order as the
        # sheet so the DB-write side can reconstruct the nested Map.
        extra_index_values: list[tuple[str, str | None]] = []
        for c_extra, name_extra in meta.extra_index_cols:
            v = _cell_value(ws, r, c_extra) or None
            extra_index_values.append((name_extra, v))

        # Read entity existence (strict TRUE/FALSE — exporter only ever
        # writes those two literals; anything else is a data error).
        entity_existence = None
        if meta.entity_existence_col is not None:
            ee_val = _cell_value(ws, r, meta.entity_existence_col)
            if ee_val:
                entity_existence = _parse_strict_bool(
                    ee_val,
                    sheet_name=meta.sheet_name,
                    row_1based=r + 1,
                    col_1based=meta.entity_existence_col + 1,
                    field_name="entity existence",
                )

        # Read parameter values
        row_has_data = False
        description = _cell_value(ws, r, meta.entity_description_col) if meta.entity_description_col is not None else ""
        if description:
            data.records.append(_description_record(entity_class.class_name, entity_byname, description,
                                                    (r, meta.entity_description_col or 0)))
        for c, pname in meta.param_cols.items():
            if pname == ENTITY_EXISTENCE:
                continue  # already handled
            val = _cell_value(ws, r, c)
            if not val:
                continue

            # Convert based on data type.  Fallback order:
            #   1. explicit per-column data_type
            #   2. sheet default_data_type
            #   3. "string" — safe pass-through.  The exporter ALWAYS
            #      writes a data type for every parameter column, so
            #      reaching the fallback implies a hand-edited sheet;
            #      "string" preserves the cell verbatim instead of
            #      forcing a ``float()`` that may corrupt string-typed
            #      parameters (a previous "float" fallback turned cell
            #      "123" into 123.0 even for schema-string params).
            if c in meta.data_types:
                dtype = meta.data_types[c]
            elif meta.default_data_type:
                dtype = meta.default_data_type
            else:
                dtype = "string"
                logger.warning(
                    "Sheet '%s' col %d (parameter %r): no data type declared; "
                    "defaulting to 'string' (raw cell value).",
                    meta.sheet_name, c + 1, pname,
                )
            converted = _convert_value(val, dtype)

            record = {
                "alternative": alt,
                "entity_class": entity_class.class_name,
                "entity_byname": entity_byname,
                "param_name": pname,
                "value": converted,
                "index_value": _record_index(val, index_val),
                "index_name": meta.index_names.get(c) or meta.index_name,
                "data_type": dtype,
                "cell": (r, c),
            }
            if extra_index_values:
                record["extra_index_values"] = list(extra_index_values)
            data.records.append(record)
            row_has_data = True

        # Add entity existence record
        if entity_existence is not None:
            data.records.append({
                "alternative": alt,
                "entity_class": entity_class.class_name,
                "entity_byname": entity_byname,
                "param_name": ENTITY_EXISTENCE,
                "value": entity_existence,
                "index_value": None,
                "index_name": None,
                "cell": (r, meta.entity_existence_col),
            })
            row_has_data = True

        # Create entity-only record if no data was found for this row
        # (ensures data-less entities are still imported).  Propagate the
        # real ``alt`` even when None — the downstream writer
        # (``write_self_describing_to_db._import_sheet``) skips
        # alternative-creation for falsy alt names and discards
        # entity-only records before parameter writes, so a synthesised
        # ``""`` alt name would create an empty-string alternative in
        # SpineDB while a faithful ``None`` is dropped cleanly.
        if not row_has_data and entity_byname:
            data.records.append({
                "alternative": alt,
                "entity_class": entity_class.class_name,
                "entity_byname": entity_byname,
                "param_name": "",
                "value": None,
                "index_value": None,
                "index_name": None,
                "cell": (r, entity_col),
            })

    return data


def _extract_link(ws: SheetGrid, meta: SheetMetadata) -> SheetData:
    """Extract entity relationships from a link sheet."""
    data = SheetData(sheet_name=meta.sheet_name, metadata=meta)
    max_row = ws.max_row
    max_col = ws.max_column
    activity_cols = {c for c in (meta.alt_col, meta.entity_existence_col, meta.entity_description_col)
                     if c is not None}
    entity_class = meta.entity_classes[0].class_name if meta.entity_classes else None
    linked: set[tuple[str, ...]] = set()

    for r in range(meta.data_start_row, max_row):
        elements = []
        for c in range(max_col):
            if c in activity_cols:
                continue
            val = _cell_value(ws, r, c)
            if val:
                elements.append(val)
        if not elements:
            continue
        byname = tuple(elements)
        if byname not in linked:  # an entity has one row per alternative that sets its activity
            linked.add(byname)
            data.link_entities.append(byname)
            data.link_rows.append(r)
        description = _cell_value(ws, r, meta.entity_description_col) if meta.entity_description_col is not None else ""
        if description and entity_class:
            data.records.append(_description_record(entity_class, byname, description,
                                                    (r, meta.entity_description_col or 0)))
        if meta.alt_col is not None and meta.entity_existence_col is not None and entity_class:
            alt = _cell_value(ws, r, meta.alt_col)
            existence = _cell_value(ws, r, meta.entity_existence_col)
            if alt and existence:
                active = _parse_strict_bool(existence, sheet_name=meta.sheet_name, row_1based=r + 1,
                                            col_1based=meta.entity_existence_col + 1, field_name="entity existence")
                data.records.append({"alternative": alt, "entity_class": entity_class, "entity_byname": byname,
                                     "param_name": ENTITY_EXISTENCE, "value": active, "index_value": None,
                                     "index_name": None, "cell": (r, meta.entity_existence_col)})

    return data


def _filtered_class(meta: SheetMetadata, filter_val: str | None, where: str) -> EntityClassDef | None:
    """The entity class of a row (column) of a sheet: the one whose ``filter_map`` pattern *filter_val* matches
    when the sheet merges several classes, else its only class."""
    if filter_val is not None and meta.filter_map and len(meta.entity_classes) > 1:
        for ec in meta.entity_classes:
            pattern = meta.filter_map.get(ec.class_name, "")
            if pattern and re.match(pattern, filter_val):
                return ec
        logger.warning("Sheet '%s' %s: filter value '%s' didn't match any entity class",
                       meta.sheet_name, where, filter_val)
        return None
    return meta.entity_classes[0] if meta.entity_classes else None


def _entity_rows(meta: SheetMetadata, ws: SheetGrid | None = None, label_col: int = 0) -> list[int]:
    """The header rows of a transposed sheet that name the entity: one per dimension from the entity row on, and
    the filter row.  With *ws*, each further dimension row must be labelled with its dimension's name in *label_col*
    (a sheet of FlexTool 4.8 or earlier wrote one entity row on an _s sheet); otherwise the sheet's columns are
    skipped with a warning."""
    if meta.entity_row is None or not meta.entity_classes:
        return []
    dims = meta.entity_classes[0].dimensions
    n_dims = len(dims)
    if ws is not None and any(_cell_value(ws, meta.entity_row + i, label_col) != dims[i] for i in range(1, n_dims)):
        logger.warning("Sheet '%s': no header row per dimension (%s) under the entity row; re-export the sheet to "
                       "import its values.", meta.sheet_name, ", ".join(dims[1:]))
        meta.entity_classes = []
        return []
    rows = list(range(meta.entity_row, meta.entity_row + n_dims))
    return rows + ([meta.filter_row] if meta.filter_row is not None else [])


def _column_entity(ws: SheetGrid, meta: SheetMetadata,
                   c: int) -> tuple[EntityClassDef, tuple[str, ...]] | None:
    """The entity class and byname of data column *c* of a transposed (_t / _s) sheet: one element per dimension,
    from the entity row and the rows after it, and the class from the filter row of merged classes."""
    rows = _entity_rows(meta)
    if not rows:
        return None
    filter_val = _cell_value(ws, meta.filter_row, c) if meta.filter_row is not None else None
    if filter_val == "":
        return None  # a blank column
    entity_class = _filtered_class(meta, filter_val, f"column {c + 1}")
    if entity_class is None:
        return None
    byname = tuple(_cell_value(ws, meta.entity_row + i, c) for i in range(len(entity_class.dimensions)))
    return (entity_class, byname) if all(byname) else None


def _extract_transposed(ws: SheetGrid, meta: SheetMetadata) -> SheetData:
    """Extract data from a transposed (timeseries) sheet."""
    data = SheetData(sheet_name=meta.sheet_name, metadata=meta)
    max_row = ws.max_row
    max_col = ws.max_column

    # Each data column (from col 2 onwards) is one data series
    data_col_start = 2  # columns C+ (0-based index 2)

    # On single-param transposed sheets (timeseries, array-transposed)
    # the parameter triplet in row 1 / col B carries the canonical data
    # type — e.g. ``"parameter: solves | data type: string (array)"``
    # (``boolean (array)`` in workbooks from FlexTool 4.7.0 and earlier).
    # We extract it once and attach it to every emitted record so the
    # writer can decide whether to reconstruct an ``Array`` or a ``Map``.
    triplet_dtype: str | None = None
    if meta.param_row is not None:
        triplet_text = _cell_value(ws, meta.param_row, 1)  # col B
        triplet_dtype = _extract_triplet_field(triplet_text, "data type")
    if triplet_dtype is None and meta.default_data_type:
        triplet_dtype = meta.default_data_type

    for c in range(data_col_start, max_col):
        # Read column metadata from the header rows
        alt = _cell_value(ws, meta.alt_row, c) if meta.alt_row is not None else None
        pname = _cell_value(ws, meta.param_row, c) if meta.param_row is not None else None
        if not pname and meta.default_parameter:
            pname = meta.default_parameter
        entity = _column_entity(ws, meta, c)
        if not alt or entity is None:
            continue
        entity_class, entity_byname = entity

        # Per-column data type (multi-param _t sheets) takes precedence over
        # the single-param triplet; fall back to the triplet then "string".
        col_dtype = meta.data_types.get(c) or triplet_dtype

        # Read time-indexed data
        cell: tuple[int, int] | None = None     # the first of the value: all its records share it
        for r in range(meta.data_start_row, max_row):
            index_val = _cell_value(ws, r, 0) if meta.index_col_transposed == 0 else None
            val = _cell_value(ws, r, c)
            if not val or not (index_val or val in _MARKERS):
                continue

            # The column / triplet data type converts the value: a string series of numeric-looking entries
            # (``"01"``) stays a string.
            cell = cell or (r, c)
            value_dtype = col_dtype or "string"
            converted = _convert_value(val, value_dtype)
            data.records.append({
                "alternative": alt,
                "entity_class": entity_class.class_name,
                "entity_byname": entity_byname,
                "param_name": pname,
                "value": converted,
                "index_value": _record_index(val, index_val),
                "index_name": meta.index_names.get(c) or meta.index_name,
                "data_type": col_dtype,
                "cell": cell,
            })

    return data


def _parse_strict_bool(
    val: str,
    *,
    sheet_name: str,
    row_1based: int,
    col_1based: int,
    field_name: str,
) -> bool:
    """Strict TRUE / FALSE parse, case-insensitive, mirroring the exporter.

    The exporter only ever writes the literal strings ``"TRUE"`` / ``"FALSE"``
    for entity-existence cells (the dropdown validation also enforces those
    exact tokens).  A
    cell holding anything else (``"yes"``, ``"1"``, ``"Y"``, a typo) is a
    data error: raise so the user sees the offending sheet / cell rather
    than silently importing ``False``.
    """
    stripped = val.strip().lower()
    if stripped == _BOOL_TRUE_LITERAL:
        return True
    if stripped == _BOOL_FALSE_LITERAL:
        return False
    raise ValueError(
        f"Sheet '{sheet_name}' row {row_1based} col {col_1based}: "
        f"{field_name} cell has value {val!r}; expected 'TRUE' or 'FALSE' "
        f"(case-insensitive).  The exporter only emits those literals — "
        f"fix the cell or restore the exporter-written value."
    )


def _convert_value(val: str, dtype: str) -> Any:
    """Convert a string cell value to the appropriate Python type (:data:`NULL_MARKER` to None, in a text column
    :data:`EMPTY_MARKER` to the empty text).

    ``float`` cells accept the IEEE non-finite sentinels ``inf`` /
    ``-inf`` / ``nan`` (case-insensitive) — the export writer emits
    them as strings because openpyxl drops actual non-finite floats.

    The leaf scalar type is taken from the part of *dtype* BEFORE any
    ``(...)`` container suffix: ``"float (1d-map)"``, ``"float (array)"``,
    ``"float (3d-map)"`` all carry a ``float`` leaf and must convert their
    per-cell values to ``float`` — otherwise a Map/Array would round-trip
    with string leaves (``["10", "20"]`` instead of ``[10.0, 20.0]``).
    Compound leaf types joined with ``/`` (e.g. ``"string/float (1d-map)"``
    — a param that accepts either) attempt the ``float`` conversion when
    ``float`` is one of the tokens, falling back to the raw string for a
    genuinely non-numeric cell.  Only the exact scalar ``"boolean"``
    strict-parses TRUE/FALSE: a ``"boolean (array)"`` cell holds a period
    token (the round-trip preservation form, see _extract_standard) and
    must stay raw.
    """
    if val == NULL_MARKER:
        return None
    base = dtype.split("(", 1)[0].strip().lower() if dtype else ""
    base_tokens = base.replace("/", " ").split()
    if val == EMPTY_MARKER and "string" in base_tokens:
        return ""
    if "float" in base_tokens:
        if isinstance(val, str):
            lo = val.strip().lower()
            if lo in ("inf", "+inf", "infinity", "+infinity"):
                return float("inf")
            if lo in ("-inf", "-infinity"):
                return float("-inf")
            if lo == "nan":
                return float("nan")
        try:
            return float(val)
        except (ValueError, TypeError):
            return val  # keep as string if conversion fails
    elif dtype == "boolean":
        # Strict match — the exporter only writes ``"TRUE"`` / ``"FALSE"``
        # for boolean cells (see excel_writer/_constant.py).  Without
        # call-site context we can't name the offending sheet/row, so the
        # error message asks the user to inspect their workbook; the
        # per-cell entity-existence path uses ``_parse_strict_bool`` and
        # gives a much sharper message.
        stripped = val.strip().lower()
        if stripped == _BOOL_TRUE_LITERAL:
            return True
        if stripped == _BOOL_FALSE_LITERAL:
            return False
        raise ValueError(
            f"Boolean cell has value {val!r}; expected 'TRUE' or 'FALSE' "
            f"(case-insensitive)."
        )
    else:
        return val


# ---------------------------------------------------------------------------
# Public API: read an entire workbook
# ---------------------------------------------------------------------------


def read_behaviour_markers(file_path: str) -> list[tuple[str, str]]:
    """Behaviour-change markers ``(name, value)`` stored in an exported
    workbook (:func:`flextool.process_inputs.workbook_metadata_rows`)."""
    from flextool.process_inputs import workbook_metadata_rows
    from flextool.update_flextool.db_migration import BEHAVIOUR_CHANGE_MARKER_PREFIX

    wb = open_cell_workbook(file_path)  # reads only the metadata sheets
    try:
        return workbook_metadata_rows(wb, BEHAVIOUR_CHANGE_MARKER_PREFIX)
    finally:
        wb.close()


def unread_sheets_notice(sheet_names: list[str]) -> str:
    """The one line an import prints for the workbook's sheets with content that it does not read (a user's own
    calculation sheets, say)."""
    return (f"Note: the sheet(s) {', '.join(map(repr, sheet_names))} are not FlexTool sheets and were not imported "
            "(an extra sheet of your own is fine; if one is a FlexTool sheet, check its definition rows).")


def read_self_describing_excel(
    file_path: str,
    skip_sheets: set[str] | None = None,
) -> list[SheetData]:
    """Read all self-describing sheets from an Excel workbook.

    Args:
        file_path: Path to the .xlsx or .ods file.
        skip_sheets: Sheet names to skip (e.g. navigate, version).

    Returns:
        List of SheetData objects, one per successfully parsed sheet.

    A sheet that holds a value but whose kind the reader cannot find (a user's own sheet, or one whose definition
    rows were changed) is left out, and the sheets left out are named in one printed line.  An empty sheet is left
    out silently, also one with only the ``navigate`` link the export writes in A1 (a sheet whose parameters are all
    of extensions the database does not have).
    """
    if skip_sheets is None:
        skip_sheets = {"navigate", "version"}

    # One read-only pass per sheet: each sheet's values are read row by row into a grid, used, and dropped.
    wb = open_cell_workbook(file_path)
    results: list[SheetData] = []
    unrecognised: list[str] = []
    try:
        for sheet_name in wb.sheetnames:
            if sheet_name in skip_sheets:
                continue
            grid = read_sheet_grid(wb[sheet_name])
            sheet_data = read_sheet(grid)
            if sheet_data is not None:
                results.append(sheet_data)
            elif _holds_data(grid):
                unrecognised.append(sheet_name)
    finally:
        wb.close()
    if unrecognised:
        print(unread_sheets_notice(unrecognised))
    return results


def _holds_data(grid: SheetGrid) -> bool:
    """Whether a cell of *grid* holds a value, other than the export's ``navigate`` link in A1."""
    for r, row in enumerate(grid.rows):
        for c, cell in enumerate(row):
            if cell is None or not str(cell).strip() or (r, c) == (0, 0) and str(cell).strip() == "navigate":
                continue
            return True
    return False


def read_sheet(ws: SheetGrid) -> SheetData | None:
    """The data of one sheet of a self-describing workbook, ``None`` for a sheet that is none of its kinds."""
    from flextool.process_inputs.alternative_sheet import is_alternative_sheet, parse_alternative_sheet

    sheet_name = ws.title
    if is_alternative_sheet(ws):    # every alternative with its description
        return parse_alternative_sheet(ws)
    meta, is_scenario = detect_and_parse_sheet(ws)
    if is_scenario:
        sheet_data = parse_scenario_sheet(ws)
        logger.info("Sheet '%s' (scenario): %d records", sheet_name, len(sheet_data.records))
        return sheet_data
    if meta is None:
        return None
    sheet_data = extract_sheet_data(ws, meta)
    logger.info("Sheet '%s': %d records, %d links", sheet_name, len(sheet_data.records),
                len(sheet_data.link_entities))
    return sheet_data
