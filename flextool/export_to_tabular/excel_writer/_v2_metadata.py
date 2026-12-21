"""The metadata of the v2 (self-describing) sheets: the metadata and definition rows, data-type labels, defaults,
descriptions, dropdown validation, the parameter reference block and cell locking, with the settings the export
sets (``_data_type_overrides``, ``_units_row``, ``_period_only_params``).

Part of :mod:`flextool.export_to_tabular.excel_writer` (see the package docstring)."""

from __future__ import annotations

import math
from typing import Any

from openpyxl.worksheet.worksheet import Worksheet
from openpyxl.worksheet.datavalidation import DataValidation

from flextool.export_to_tabular.db_reader import DatabaseContents

from flextool.export_to_tabular.formatting import (
    ALIGN_REFERENCE,
    ALIGN_REFERENCE_DESCRIPTION,
    REFERENCE_DESCRIPTION_WIDTH,
    description_cell_value,
    description_unit_field,
    WIDTH_PADDING,
    group_header_fill,
    outline_column_groups,
    text_width,
    FILL_PARAM_HEADER,
)
from flextool.export_to_tabular.sheet_config import SheetSpec, numeric_type_list
from flextool.units_of_measure import parameter_unit_text
from flextool.export_to_tabular.excel_writer._common import (
    _is_array,
    _is_map,
    _to_native,
)


# ===========================================================================
# v2 format writers — self-describing sheets with embedded metadata
# ===========================================================================


# Data type overrides from settings, set by export_to_excel before writing.
# Maps (layout, param_name) -> override string.
_data_type_overrides: dict[str, dict[str, str]] = {}
# Whether the first metadata row of standard sheets holds only each parameter's unit (``--units-row``) instead of
# its description; set by export_to_excel.
_units_row: bool = False


def _param_description(spec: SheetSpec, db_contents: DatabaseContents, pname: str) -> str | None:
    """The description shown for a parameter: the sheet's own, else the database definition's."""
    return spec.descriptions.get(pname) or _get_param_description(pname, spec.entity_classes, db_contents)


# (description, data type, default) of the entity existence and entity description columns of a sheet with them.
ENTITY_COLUMNS_METADATA: list[tuple[str | None, str, str | None]] = [
    ("Entity existence", "string", None), ("Entity description", "string", None)]


def _write_metadata_rows(
    ws: Worksheet, def_col: int, columns: list[tuple[str | None, str, str | None]],
    index_names: list[str | None] | None = None,
) -> int:
    """Write the metadata rows of a standard v2 sheet and return the definition row.

    *columns* holds (description, data type, default) of each column right of the definition column.  The rows
    are ``description`` (each description's unit field, :func:`description_unit_field`; the full description is
    in the cell's note, :func:`finish_standard_sheet`) or, with ``--units-row``, ``unit`` (the unit from each
    description's bracket, see :func:`flextool.units_of_measure.parameter_unit_text`), ``data type``, ``index
    name`` when *index_names* is given, and, when any column has a default, ``default``; the definition column
    labels them.
    """
    row = 1
    ws.cell(row=row, column=def_col, value="unit" if _units_row else "description")
    for i, (desc, _dtype, _default) in enumerate(columns):
        text = parameter_unit_text(desc) if _units_row else description_unit_field(desc or "")
        if text:
            ws.cell(row=row, column=def_col + 1 + i, value=text)
    row += 1
    ws.cell(row=row, column=def_col, value="data type")
    for i, (_desc, dtype, _default) in enumerate(columns):
        ws.cell(row=row, column=def_col + 1 + i, value=dtype)
    row += 1
    if index_names:
        # Parameters of one sheet whose indexes differ (a map of solver arguments next to an array): each
        # column's own index name; the index column's label holds the most common one.
        ws.cell(row=row, column=def_col, value="index name")
        for i, name in enumerate(index_names):
            if name:
                ws.cell(row=row, column=def_col + 1 + i, value=name)
        row += 1
    if any(default is not None for _desc, _dtype, default in columns):
        ws.cell(row=row, column=def_col, value="default")
        for i, (_desc, _dtype, default) in enumerate(columns):
            if default is not None:
                ws.cell(row=row, column=def_col + 1 + i, value=default)
        row += 1
    return row


def _outline_parameter_groups(
    ws: Worksheet, spec: SheetSpec, db_contents: DatabaseContents, col_to_param: dict[int, str], def_row: int,
) -> None:
    """Colour each parameter name by its parameter group and put every group after the first in an outline group.

    The columns arrive ordered by group (:func:`~flextool.export_to_tabular.sheet_config.order_parameters`).  A group starts collapsed only
    when none of its columns holds a value on this sheet, so no value is hidden.
    """
    runs: list[list[Any]] = []  # [group, first column, last column]
    for col in sorted(col_to_param):
        pname = col_to_param[col]
        group = next((db_contents.param_to_group[(cls, pname)] for cls in spec.entity_classes
                      if (cls, pname) in db_contents.param_to_group), None)
        color = (db_contents.parameter_groups.get(group) or {}).get("color") if group else None
        if color:
            ws.cell(row=def_row, column=col).fill = group_header_fill(str(color).lstrip("#"))
        if runs and runs[-1][0] == group and runs[-1][2] == col - 1:
            runs[-1][2] = col
        else:
            runs.append([group, col, col])
    cols_with_values = {c for (r, c), cell in ws._cells.items() if r > def_row and cell.value is not None}
    outline_column_groups(ws, [
        (first, last, not any(c in cols_with_values for c in range(first, last + 1)))
        for _group, first, last in runs[1:]
    ])


def _params_without_values(data_rows: list[list[tuple[int, Any]]], param_col_map: dict[str, int]) -> list[str]:
    """The parameters none of whose cells in *data_rows* holds a value."""
    filled = {col for row in data_rows for col, value in row if value is not None}
    return [pname for pname, col in param_col_map.items() if col not in filled]


def _param_notes(
    spec: SheetSpec, db_contents: DatabaseContents, col_to_param: dict[int, str],
) -> dict[int, tuple[str, str]]:
    """Column -> (parameter name, description) for the parameters that have a description."""
    notes: dict[int, tuple[str, str]] = {}
    for col, pname in col_to_param.items():
        desc = _param_description(spec, db_contents, pname)
        if desc:
            notes[col] = (pname, desc)
    return notes


def _is_pure_array(types: set[str]) -> bool:
    """Whether a parameter type list allows an Array and no float or Map."""
    return "array" in types and not (types & {"float", "1d_map", "2d_map", "3d_map", "4d_map"})


def is_pure_array_param(param_name: str, entity_classes: list[str], db_contents: DatabaseContents) -> bool:
    """Whether the parameter is an Array-only parameter (it gets the transposed array sheet)."""
    for entity_class in entity_classes:
        for pdef in db_contents.parameter_definitions.get(entity_class, []):
            if pdef["name"] == param_name:
                return _is_pure_array(set(pdef.get("parameter_type_list") or ()))
    return False


def _get_param_data_type(
    param_name: str,
    entity_classes: list[str],
    db_contents: DatabaseContents,
    layout: str = "constant",
) -> str:
    """Determine the data type label for a parameter on a specific sheet layout.

    The label tells the user what to enter in each cell and helps the reader
    interpret values correctly.

    Returns labels like:
        "float", "string", "string (array)",
        "float (1d-map)", "string (1d-map)", "string/float (1d-map)"
    """
    # Check overrides first (e.g. nested_periodic convention for 2d-maps)
    overrides = _data_type_overrides.get(layout, {})
    if param_name in overrides:
        return overrides[param_name]
    from flextool.engine.input._param_shapes import LADDER_PARAMS

    for entity_class in entity_classes:
        for pdef in db_contents.parameter_definitions.get(entity_class, []):
            if pdef["name"] == param_name:
                type_list = pdef.get("parameter_type_list")
                if not type_list:
                    return "float"
                # A number-or-ladder parameter: its ladders are on the ladder sheet, the others hold numbers
                types = set(numeric_type_list(entity_class, param_name)
                            if (entity_class, param_name) in LADDER_PARAMS else type_list)

                # Pure array parameters hold names (solves, periods): one name per cell.  Workbooks from
                # FlexTool 4.7.0 and earlier say "boolean (array)"; the reader takes both.
                if _is_pure_array(types):
                    return "string (array)"

                # On constant sheets: report the scalar type
                if layout == "constant":
                    if "str" in types:
                        return "string"
                    return "float"

                # On periodic sheets: array params are written one row per
                # array element with the period name as the cell value.
                # Labelling the column ``string (array)`` lets the v2
                # importer collapse the per-row records back into a
                # SpineDB Array(values=[period_names]), preserving the
                # original ``"array"`` type end-to-end.  Downstream code
                # (``_db_reader.params_to_dict`` / ``periods_to_tuples``)
                # requires Array — Map<period, period> would silently
                # change the engine's solve identity to a (key, value)
                # tuple and break ``model.solves`` resolution.
                if layout == "periodic" and "array" in types:
                    return "string (array)"

                # On periodic/timeseries sheets: report the map dimension
                # relevant to THIS layout, not the highest available.
                # Periodic/timeseries use 1d_map; nested_periodic uses 2d_map;
                # 3d_map/4d_map are for stochastic sheets.
                if layout == "nested_periodic":
                    map_suffix = "2d-map" if "2d_map" in types else "1d-map"
                elif layout in ("periodic", "timeseries"):
                    map_suffix = "1d-map" if "1d_map" in types else ""
                elif "4d_map" in types:
                    map_suffix = "4d-map"
                elif "3d_map" in types:
                    map_suffix = "3d-map"
                elif "2d_map" in types:
                    map_suffix = "2d-map"
                elif "1d_map" in types:
                    map_suffix = "1d-map"
                else:
                    map_suffix = ""

                # Determine inner value type
                has_str = "str" in types
                has_float = "float" in types
                if has_str and not has_float:
                    base = "string"
                elif has_float and not has_str:
                    base = "float"
                elif has_str and has_float:
                    base = "string/float"
                else:
                    # No str or float info (pure map) — allow either
                    base = "string/float"

                if map_suffix:
                    return f"{base} ({map_suffix})"
                return base

    return "float"


def _get_param_value_list(
    param_name: str,
    entity_classes: list[str],
    db_contents: DatabaseContents,
) -> list[str] | None:
    """Get the allowed value list for a parameter, if any."""
    for entity_class in entity_classes:
        for pdef in db_contents.parameter_definitions.get(entity_class, []):
            if pdef["name"] == param_name:
                vl_name = pdef.get("parameter_value_list_name")
                if vl_name and vl_name in db_contents.list_values:
                    return [str(v) for v in db_contents.list_values[vl_name]]
    return None


def _get_param_description(
    param_name: str,
    entity_classes: list[str],
    db_contents: DatabaseContents,
) -> str | None:
    """Get the description for a parameter from DB definitions."""
    for entity_class in entity_classes:
        for pdef in db_contents.parameter_definitions.get(entity_class, []):
            if pdef["name"] == param_name:
                return pdef.get("description") or None
    return None


def _get_param_default_string(
    param_name: str,
    entity_classes: list[str],
    db_contents: DatabaseContents,
) -> str | None:
    """Return a stringified default value for a parameter, or None.

    Scalars stringify directly.  Maps/Arrays are rendered in a JSON-like
    form so they fit in a single Excel cell.
    """
    for entity_class in entity_classes:
        for pdef in db_contents.parameter_definitions.get(entity_class, []):
            if pdef["name"] == param_name:
                dv = pdef.get("default_value")
                if dv is None:
                    return None
                return _format_default_value(dv)
    return None


def _format_default_value(value: Any) -> str:
    """Render a parameter default value to a single-cell string."""
    if _is_map(value):
        parts = [
            f"{_to_native(idx)}: {_format_default_value(val)}"
            for idx, val in zip(value.indexes, value.values)
        ]
        return "{" + ", ".join(parts) + "}"
    if _is_array(value):
        return "[" + ", ".join(_format_default_value(v) for v in value.values) + "]"
    return str(_to_native(value))


def _build_entity_def_label(spec: SheetSpec) -> str:
    """Build the 'entity: ...' definition label for the definition row.

    When the spec merges multiple entity classes (e.g. unit__inputNode and
    unit__outputNode), uses the multi-class syntax so that the reader can
    reconstruct the mapping:
        entity: (unit__inputNode: (unit, node), unit__outputNode: (unit, node))

    Otherwise uses the simple form:
        entity: unit, node
    """
    dims = ', '.join(spec.entity_columns)
    if spec.direction_map and len(spec.entity_classes) > 1:
        parts = []
        for cls_name in spec.entity_classes:
            parts.append(f"{cls_name}: ({dims})")
        return f"entity: ({', '.join(parts)})"
    return f"entity: {dims}"


def _build_filter_label(spec: SheetSpec) -> str | None:
    """Build the filter column label for the definition row.

    When the spec merges multiple entity classes, returns the full filter
    syntax so the reader can map filter values to entity classes:
        filter: {unit__inputNode: ^input$, unit__outputNode: ^output$}

    Otherwise returns None.
    """
    if not spec.direction_column or not spec.direction_map:
        return None
    pairs = ", ".join(
        f"{cls}: ^{val}$"
        for cls, val in spec.direction_map.items()
    )
    return f"filter: {{{pairs}}}"


# Excel's limit on the text of a list dropdown (its choices joined by commas).
MAX_LIST_CHARS = 255


def list_validation(choices: list[str], sheet: str, what: str) -> DataValidation:
    """A dropdown of *choices*, an empty choice first (to clear a cell), for the *what* column(s) of *sheet*.

    Raises ValueError when Excel could not hold the list (it reports the workbook damaged and drops the
    dropdown): its text over :data:`MAX_LIST_CHARS` characters, or a choice with a comma or a double quote.
    """

    text = ",".join(["", *choices])
    bad = [c for c in choices if "," in c or '"' in c]
    if bad or len(text) > MAX_LIST_CHARS:
        reason = (f"the choice {bad[0]!r} has a comma or a double quote" if bad
                  else f"its choices take {len(text)} characters, more than the {MAX_LIST_CHARS} Excel allows")
        raise ValueError(f"Sheet '{sheet}': Excel cannot hold the dropdown list of {what}: {reason}.")
    return DataValidation(type="list", formula1=f'"{text}"', allow_blank=True, showDropDown=False)


def _add_data_validation(
    ws: Worksheet,
    param_names: list[str],
    def_col: int,
    ea_offset: int,
    spec: SheetSpec,
    db_contents: DatabaseContents,
    max_data_rows: int = 500,
    data_start_row: int = 4,
) -> None:
    """Add dropdown validation lists for parameters that have value lists.

    Applies validation from *data_start_row* down to a reasonable limit
    (not the entire column) to avoid bloating the file.
    """

    last_row = min(data_start_row + max_data_rows, data_start_row + 500)

    from openpyxl.utils import get_column_letter

    # Entity existence column gets TRUE/FALSE dropdown
    if ea_offset > 0:
        ee_col = def_col + 1
        dv_ee = DataValidation(
            type="list",
            formula1='",TRUE,FALSE"',
            allow_blank=True,
            showDropDown=False,
        )
        dv_ee.error = "Select TRUE or FALSE"
        dv_ee.errorTitle = "Entity existence"
        ee_letter = get_column_letter(ee_col)
        dv_ee.sqref = f"{ee_letter}{data_start_row}:{ee_letter}{last_row}"
        ws.add_data_validation(dv_ee)

    for i, pname in enumerate(param_names):
        col = def_col + 1 + ea_offset + i
        values = _get_param_value_list(pname, spec.entity_classes, db_contents)

        if not values:
            continue
        dv = list_validation([str(v) for v in values], ws.title, pname)
        dv.error = f"Value must be one of: {', '.join(values)}"
        dv.errorTitle = f"Invalid {pname}"
        col_letter = get_column_letter(col)
        dv.sqref = f"{col_letter}{data_start_row}:{col_letter}{last_row}"
        ws.add_data_validation(dv)


# Period-only params from settings, set by export_to_excel.
_period_only_params: dict[str, list[str]] = {}


def _is_param_valid_for_layout(
    pdef: dict, layout: str, entity_class: str = "",
) -> bool:
    """Check if a parameter is valid for a given sheet layout."""
    type_list = pdef.get("parameter_type_list")
    if not type_list:
        return layout == "constant"
    types = set(type_list)
    pname = pdef["name"]

    if layout == "constant":
        return bool(types & {"str", "float", "array", "2d_map"})
    elif layout == "periodic":
        return bool(types & {"1d_map", "2d_map", "array"})
    elif layout == "timeseries":
        if not (types & {"1d_map", "3d_map", "4d_map"}):
            return False
        # Filter out period-only params
        period_only = _period_only_params.get(entity_class, [])
        if pname in period_only:
            return False
        return True
    return True


def _get_all_param_defs_for_class(
    entity_classes: list[str],
    db_contents: DatabaseContents,
    layout: str = "constant",
) -> list[dict]:
    """Get parameter definitions valid for the given layout, deduplicated by name."""
    seen: set[str] = set()
    result: list[dict] = []
    for entity_class in entity_classes:
        for pdef in db_contents.parameter_definitions.get(entity_class, []):
            if pdef["name"] not in seen and _is_param_valid_for_layout(pdef, layout, entity_class):
                seen.add(pdef["name"])
                result.append(pdef)
    result.sort(key=lambda p: p["name"])
    return result


def _write_param_reference(
    ws: Worksheet,
    start_col: int,
    spec: SheetSpec,
    db_contents: DatabaseContents,
    header_row: int = 3,
    n_data_rows: int = 0,
    layout: str = "constant",
    shown_params: list[str] | None = None,
    row_types: dict[int, str] | None = None,
) -> None:
    """Write reference sections to the right of the data area.

    For transposed sheets with row_types (multi-param timeseries):
      Writes a "quadruplet" section mirroring description/data_type/
      alternative(empty)/parameter rows, plus a convenience section below.

    For standard sheets:
      Writes only the convenience section (parameter name | description).
    """
    if not shown_params:
        return

    # Get the full definitions for the shown params (preserving order)
    all_pdefs_map: dict[str, dict] = {}
    for entity_class in spec.entity_classes:
        for pdef in db_contents.parameter_definitions.get(entity_class, []):
            all_pdefs_map[pdef["name"]] = pdef

    # Get ALL valid params for this layout (for the quadruplet — extra params not shown)
    all_valid = _get_all_param_defs_for_class(spec.entity_classes, db_contents, layout=layout)
    shown_set = set(shown_params)
    [p for p in all_valid if p["name"] not in shown_set]

    pdefs = [all_pdefs_map[p] for p in shown_params if p in all_pdefs_map]
    if not pdefs:
        return

    ref_col = start_col + 1  # after empty separator column

    # ------------------------------------------------------------------
    # Quadruplet section for transposed sheets (description, data_type,
    # alternative[empty], parameter) — shows ALL valid params so user
    # can copy columns when adding new entities.
    # ------------------------------------------------------------------
    if row_types and all_valid:
        for i, pdef in enumerate(all_valid):
            col = ref_col + i
            pname = pdef["name"]
            for row_num, rtype in row_types.items():
                if rtype == "description":
                    desc = pdef.get("description", "")
                    if desc:
                        ws.cell(row=row_num, column=col, value=description_cell_value(desc))
                elif rtype == "data_type":
                    dtype = _get_param_data_type(pname, spec.entity_classes, db_contents, layout=layout)
                    ws.cell(row=row_num, column=col, value=dtype)
                elif rtype == "alternative":
                    pass  # leave empty — user fills this when copying
                elif rtype == "parameter":
                    ws.cell(row=row_num, column=col, value=pname)
                # entity row: leave empty

    # ------------------------------------------------------------------
    # Convenience section (parameter | data type | description)
    # ------------------------------------------------------------------
    conv_row = header_row + 2  # one empty row after header

    # Header
    ws.cell(row=conv_row, column=ref_col, value="Parameter")
    ws.cell(row=conv_row, column=ref_col).fill = FILL_PARAM_HEADER
    ws.cell(row=conv_row, column=ref_col + 1, value="Data type")
    ws.cell(row=conv_row, column=ref_col + 1).fill = FILL_PARAM_HEADER
    ws.cell(row=conv_row, column=ref_col + 2, value="Description")
    ws.cell(row=conv_row, column=ref_col + 2).fill = FILL_PARAM_HEADER

    max_name_len = text_width("Parameter")
    max_dtype_len = text_width("Data type")
    for i, pdef in enumerate(pdefs):
        row = conv_row + 1 + i
        name = pdef["name"]
        ws.cell(row=row, column=ref_col, value=name).alignment = ALIGN_REFERENCE
        max_name_len = max(max_name_len, text_width(name))
        dtype = _get_param_data_type(name, spec.entity_classes, db_contents, layout=layout)
        ws.cell(row=row, column=ref_col + 1, value=dtype).alignment = ALIGN_REFERENCE
        max_dtype_len = max(max_dtype_len, text_width(dtype))
        desc = pdef.get("description")
        if desc:
            ws.cell(row=row, column=ref_col + 2, value=description_cell_value(desc)).alignment = (
                ALIGN_REFERENCE_DESCRIPTION)

    # Size the parameter name column and data type column
    from openpyxl.utils import get_column_letter
    col_letter = get_column_letter(ref_col)
    ws.column_dimensions[col_letter].width = math.ceil(max_name_len + WIDTH_PADDING)
    ws.column_dimensions[get_column_letter(ref_col + 1)].width = math.ceil(max_dtype_len + WIDTH_PADDING)
    ws.column_dimensions[get_column_letter(ref_col + 2)].width = REFERENCE_DESCRIPTION_WIDTH


def _lock_metadata_cells(
    ws: Worksheet,
    meta_rows: int,
    meta_cols: int,
    data_start_row: int,
    data_start_col: int,
    max_data_rows: int = 500,
) -> None:
    """Apply sheet protection, locking metadata cells and unlocking data cells.

    Uses column-level unlocking for efficiency: sets entire data columns as
    unlocked rather than individual cells.  For the metadata columns in the
    data region, only the metadata rows stay locked (the default).

    Skips protection entirely when the data region exceeds *max_data_rows*
    to avoid bloating the file with per-cell styles.

    Args:
        ws: Target worksheet.
        meta_rows: Number of metadata rows (rows 1..meta_rows are locked).
        meta_cols: Number of metadata columns (columns 1..meta_cols are locked in data rows).
        data_start_row: First row of the data region.
        data_start_col: First column of the data region.
        max_data_rows: Skip protection if data exceeds this many rows.
    """
    # TODO: Re-enable sheet protection once LibreOffice compatibility is verified.
    # The current openpyxl set_password("") creates a hash that can crash
    # LibreOffice on some systems.  Disabled for now.
    return
