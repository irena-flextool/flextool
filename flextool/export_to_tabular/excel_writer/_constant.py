"""The constant and link sheets, in the v1 and the v2 (self-describing) format, with the row collectors of the
constant sheets.

Part of :mod:`flextool.export_to_tabular.excel_writer` (see the package docstring)."""

from __future__ import annotations

from typing import Any

from openpyxl.worksheet.worksheet import Worksheet

from spinedb_api import Map

from flextool.export_to_tabular.db_reader import DatabaseContents

from flextool.export_to_tabular.formatting import (
    description_cell_value,
    add_navigate_link,
    auto_column_width,
    format_constant_sheet,
    format_constant_sheet_v2,
    format_link_sheet,
    format_link_sheet_v2,
    finish_link_sheet,
    finish_standard_sheet,
)
from flextool.export_to_tabular.sheet_config import SheetSpec
from flextool.export_to_tabular.excel_writer._common import (
    _find_alternatives_for_entity,
    _get_direction,
    _get_extra_columns_for_entity,
    _is_array,
    _is_map,
    _is_scalar,
    _to_native,
)
from flextool.export_to_tabular.excel_writer._v2_metadata import (
    _add_data_validation,
    _build_entity_def_label,
    _build_filter_label,
    _get_param_data_type,
    _get_param_default_string,
    _lock_metadata_cells,
    _outline_parameter_groups,
    _param_description,
    _param_notes,
    _params_without_values,
    _write_metadata_rows,
    _write_param_reference,
)


# ---------------------------------------------------------------------------
# Constant sheet
# ---------------------------------------------------------------------------


def write_constant_sheet(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write a constant-layout sheet."""
    # Build header columns
    headers: list[str] = ["alternative"]
    headers.extend(spec.entity_columns)
    headers.extend(spec.extra_entity_columns)
    # Pre-EA params (e.g. node_type for node_c) go before Entity Alternative
    if spec.pre_ea_params:
        headers.extend(spec.pre_ea_params)
    if spec.has_entity_alternative:
        headers.append("Entity Alternative")
    if spec.direction_column:
        headers.append(spec.direction_column)
    if spec.unpack_index_column:
        headers.append(spec.unpack_index_column)

    # Parameter columns (pre_ea_params already in headers, not repeated here)
    param_headers: list[str] = list(spec.parameter_names)

    all_headers = headers + param_headers

    # --- Row 1: descriptions ---
    ws.cell(row=1, column=1, value="navigate")
    len(headers)
    for col_idx, hdr in enumerate(all_headers, start=1):
        if hdr == "Entity Alternative":
            ws.cell(row=1, column=col_idx, value="Whether the entity is active in this alternative.")
        elif hdr in spec.descriptions:
            ws.cell(row=1, column=col_idx, value=description_cell_value(spec.descriptions[hdr]))

    # --- Row 2: headers ---
    for col_idx, hdr in enumerate(all_headers, start=1):
        ws.cell(row=2, column=col_idx, value=hdr)

    # --- Collect data rows ---
    data_rows: list[list[Any]] = []

    if spec.unpack_index_column:
        _collect_unpack_rows(data_rows, spec, db_contents, headers, param_headers)
    else:
        _collect_constant_rows(data_rows, spec, db_contents, headers, param_headers)

    # --- Sort rows ---
    data_rows.sort(key=lambda r: tuple(str(v) if v is not None else "" for v in r))

    # --- Write data rows ---
    for row_idx, row_data in enumerate(data_rows, start=3):
        for col_idx, value in enumerate(row_data, start=1):
            if value is not None:
                ws.cell(row=row_idx, column=col_idx, value=value)

    # --- Formatting ---
    n_entity_cols = len(spec.entity_columns)
    n_extra = len(spec.extra_entity_columns) + len(spec.pre_ea_params)
    if spec.has_entity_alternative:
        n_extra += 1
    if spec.direction_column:
        n_extra += 1
    if spec.unpack_index_column:
        n_extra += 1

    format_constant_sheet(ws, n_entity_cols, n_extra, has_entity_alt=False)
    add_navigate_link(ws)
    auto_column_width(ws)


def _collect_constant_rows(
    data_rows: list[list[Any]],
    spec: SheetSpec,
    db_contents: DatabaseContents,
    headers: list[str],
    param_headers: list[str],
) -> None:
    """Collect rows for a regular (non-unpack) constant sheet."""
    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])
        direction = _get_direction(entity_class, spec)

        for entity in entities:
            entity_byname = entity["entity_byname"]
            alts = _find_alternatives_for_entity(
                entity_class, entity_byname, spec, db_contents
            )

            for alt in alts:
                row: list[Any] = [alt]

                # Entity elements
                for elem in entity_byname:
                    row.append(str(_to_native(elem)))

                # Extra entity columns
                if spec.extra_entity_columns:
                    extras = _get_extra_columns_for_entity(
                        entity_byname, entity_class, spec, db_contents
                    )
                    row.extend(extras)

                # Pre-EA params (e.g. node_type for node_c)
                for pname in spec.pre_ea_params:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)
                    if value is not None and _is_scalar(value):
                        row.append(_to_native(value))
                    else:
                        row.append(None)

                # Entity Alternative (after entity cols + pre-EA, before direction)
                if spec.has_entity_alternative:
                    ea_key = (entity_class, entity_byname, alt)
                    ea_val = db_contents.entity_alternatives.get(ea_key)
                    row.append(ea_val if ea_val is not None else None)

                # Direction
                if spec.direction_column:
                    row.append(direction)

                # Parameter values — check for Arrays that need expansion
                param_values: list[Any] = []
                has_array = False
                array_param_idx: int | None = None
                array_elements: list[Any] = []

                for pi, pname in enumerate(spec.parameter_names):
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)

                    if value is None:
                        param_values.append(None)
                    elif _is_map(value):
                        # Maps go on _p or _t sheets, not constant
                        param_values.append(None)
                    elif _is_array(value):
                        has_array = True
                        array_param_idx = pi
                        array_elements = [_to_native(v) for v in value.values]
                        param_values.append(None)  # placeholder
                    elif _is_scalar(value):
                        param_values.append(_to_native(value))
                    else:
                        param_values.append(None)

                if has_array and array_elements:
                    # Expand: one row per array element
                    for elem in array_elements:
                        expanded_row = list(row)
                        expanded_params = list(param_values)
                        expanded_params[array_param_idx] = elem
                        expanded_row.extend(expanded_params)
                        data_rows.append(expanded_row)
                else:
                    row.extend(param_values)
                    data_rows.append(row)


def _collect_unpack_rows(
    data_rows: list[list[Any]],
    spec: SheetSpec,
    db_contents: DatabaseContents,
    headers: list[str],
    param_headers: list[str],
) -> None:
    """Collect rows for an unpacked-Map constant sheet (e.g. constraint coefficients)."""
    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])
        direction = _get_direction(entity_class, spec)

        for entity in entities:
            entity_byname = entity["entity_byname"]
            alts = _find_alternatives_for_entity(
                entity_class, entity_byname, spec, db_contents
            )

            for alt in alts:
                # Collect all map indexes across all unpack params
                all_indexes: set[str] = set()
                param_maps: dict[str, Map] = {}

                for pname in spec.parameter_names:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)
                    if value is not None and _is_map(value):
                        param_maps[pname] = value
                        for idx in value.indexes:
                            all_indexes.add(str(_to_native(idx)))

                if not all_indexes:
                    continue

                for idx_val in sorted(all_indexes):
                    row: list[Any] = [alt]

                    # Entity elements
                    for elem in entity_byname:
                        row.append(str(_to_native(elem)))

                    # Extra entity columns
                    if spec.extra_entity_columns:
                        extras = _get_extra_columns_for_entity(
                            entity_byname, entity_class, spec, db_contents
                        )
                        row.extend(extras)

                    # Pre-EA params
                    for pre_pname in spec.pre_ea_params:
                        pre_key = (entity_class, entity_byname, pre_pname, alt)
                        pre_val = db_contents.parameter_values.get(pre_key)
                        if pre_val is not None and _is_scalar(pre_val):
                            row.append(_to_native(pre_val))
                        else:
                            row.append(None)

                    # Entity Alternative (after entity cols + pre-EA, before direction)
                    if spec.has_entity_alternative:
                        ea_key = (entity_class, entity_byname, alt)
                        ea_val = db_contents.entity_alternatives.get(ea_key)
                        row.append(ea_val if ea_val is not None else None)

                    # Direction
                    if spec.direction_column:
                        row.append(direction)

                    # Unpack index column
                    row.append(idx_val)

                    # Parameter values
                    for pname in spec.parameter_names:
                        m = param_maps.get(pname)
                        if m is not None:
                            # Find the value at this index
                            found = False
                            for mi, mv in zip(m.indexes, m.values):
                                if str(_to_native(mi)) == idx_val:
                                    row.append(_to_native(mv))
                                    found = True
                                    break
                            if not found:
                                row.append(None)
                        else:
                            row.append(None)

                    data_rows.append(row)


# ---------------------------------------------------------------------------
# Link sheet
# ---------------------------------------------------------------------------


def write_link_sheet(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write a link-only (relationship) sheet."""
    # Row 1: headers = entity dimension names
    for col_idx, col_name in enumerate(spec.entity_columns, start=1):
        ws.cell(row=1, column=col_idx, value=col_name)

    # Collect and sort entity rows
    entity_class = spec.entity_classes[0] if spec.entity_classes else None
    if not entity_class:
        format_link_sheet(ws)
        auto_column_width(ws)
        return

    entities = db_contents.entities.get(entity_class, [])
    rows: list[tuple] = []
    for entity in entities:
        byname = entity["entity_byname"]
        rows.append(tuple(str(_to_native(v)) for v in byname))

    rows.sort()

    for row_idx, row_data in enumerate(rows, start=2):
        for col_idx, value in enumerate(row_data, start=1):
            ws.cell(row=row_idx, column=col_idx, value=value)

    format_link_sheet(ws)
    auto_column_width(ws)


# ---------------------------------------------------------------------------
# v2 Constant sheet
# ---------------------------------------------------------------------------


def write_constant_sheet_v2(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> list[str]:
    """Write a constant-layout sheet in the v2 self-describing format.

    Returns the parameters whose column holds no value on the sheet.

    Layout:
        Row 1: navigate | (empty) | description | desc/param descriptions...
        Row 2: (empty)  | (empty) | data type   | string/float...
        Row 3: alternative | entity: X | [filter:] [index:] parameter | [entity existence] | param names...
        Row 4+: data
    """
    # Determine the definition column position
    n_entity_cols = len(spec.entity_columns)
    n_extra_entity = len(spec.extra_entity_columns)
    n_dims = n_entity_cols

    # Build left-side column labels for row 3
    left_cols: list[str] = ["alternative"]
    entity_label = _build_entity_def_label(spec)
    left_cols.append(entity_label)

    # For multi-dim entities, add ALL individual dim name columns after the
    # entity label (the entity label column has no data in data rows)
    if n_dims > 1:
        for dim_name in spec.entity_columns:
            left_cols.append(dim_name)

    # Extra entity columns (e.g. left_node, right_node for connection)
    for extra_col in spec.extra_entity_columns:
        left_cols.append(extra_col)

    # Filter column for direction
    filter_label = _build_filter_label(spec)
    filter_col_pos: int | None = None
    if filter_label:
        left_cols.append(filter_label)
        filter_col_pos = len(left_cols)  # 1-based

    # Unpack index column
    index_col_positions: set[int] = set()
    if spec.unpack_index_column:
        left_cols.append(f"index: {spec.unpack_index_column}")
        index_col_positions.add(len(left_cols))  # 1-based

    def_col = len(left_cols) + 1  # 1-based position of definition column

    # Build right-side columns (from def_col onward)
    right_cols: list[str] = ["parameter"]
    if spec.has_entity_alternative:
        right_cols.append("entity existence")
    # All parameters (pre_ea_params + parameter_names)
    all_params = list(spec.pre_ea_params) + list(spec.parameter_names)
    right_cols.extend(all_params)

    ws.cell(row=1, column=1, value="navigate")
    ea_offset = 1 if spec.has_entity_alternative else 0
    ea_meta = [("Entity existence", "string", None)] if spec.has_entity_alternative else []
    def_row = _write_metadata_rows(ws, def_col, ea_meta + [
        (_param_description(spec, db_contents, pname),
         _get_param_data_type(pname, spec.entity_classes, db_contents, layout="constant"),
         _get_param_default_string(pname, spec.entity_classes, db_contents))
        for pname in all_params
    ])
    data_start_row = def_row + 1

    # --- Definition row ---
    for col_idx, label in enumerate(left_cols, start=1):
        ws.cell(row=def_row, column=col_idx, value=label)
    for col_idx, label in enumerate(right_cols, start=def_col):
        ws.cell(row=def_row, column=col_idx, value=label)

    # --- Map column positions for data writing ---
    col_alt = 1

    if n_dims <= 1:
        entity_data_cols = [2]
        next_col_after_entity = 3
    else:
        # Multi-dim: entity label in col 2 (no data in data rows),
        # dims in cols 3..2+n_dims
        entity_data_cols = list(range(3, 3 + n_dims))
        next_col_after_entity = 3 + n_dims

    extra_entity_data_cols = list(
        range(next_col_after_entity, next_col_after_entity + n_extra_entity)
    )
    next_col = next_col_after_entity + n_extra_entity

    filter_data_col: int | None = None
    if filter_label:
        filter_data_col = next_col
        next_col += 1

    unpack_data_col: int | None = None
    if spec.unpack_index_column:
        unpack_data_col = next_col
        next_col += 1

    # def_col should match
    assert next_col == def_col, f"Column mismatch: expected def_col={def_col}, got {next_col}"

    ea_data_col: int | None = None
    param_data_start = def_col + 1
    if spec.has_entity_alternative:
        ea_data_col = def_col + 1
        param_data_start = def_col + 2

    param_col_map: dict[str, int] = {}
    for i, pname in enumerate(all_params):
        param_col_map[pname] = param_data_start + i

    # --- Collect data rows ---
    data_rows: list[list[tuple[int, Any]]] = []

    if spec.unpack_index_column:
        _collect_unpack_rows_v2(
            data_rows, spec, db_contents,
            col_alt=col_alt,
            entity_data_cols=entity_data_cols,
            extra_entity_data_cols=extra_entity_data_cols,
            filter_data_col=filter_data_col,
            unpack_data_col=unpack_data_col,
            ea_data_col=ea_data_col,
            param_col_map=param_col_map,
        )
    else:
        _collect_constant_rows_v2(
            data_rows, spec, db_contents,
            col_alt=col_alt,
            entity_data_cols=entity_data_cols,
            extra_entity_data_cols=extra_entity_data_cols,
            filter_data_col=filter_data_col,
            ea_data_col=ea_data_col,
            param_col_map=param_col_map,
        )

    # --- Sort rows ---
    data_rows.sort(key=lambda r: tuple(
        str(v) if v is not None else "" for _, v in r
    ))

    # --- Write data rows (starting at data_start_row) ---
    for row_idx, row_cells in enumerate(data_rows, start=data_start_row):
        for col, value in row_cells:
            if value is not None:
                ws.cell(row=row_idx, column=col, value=value)

    # --- Write parameter reference section ---
    last_data_col = def_col + len(right_cols) - 1
    _write_param_reference(
        ws, last_data_col + 1, spec, db_contents, header_row=def_row,
        n_data_rows=len(data_rows), layout="constant",
        shown_params=all_params + list(spec.omitted_params),
    )

    # --- Formatting ---
    n_extra = (
        n_extra_entity
        + (1 if filter_label else 0)
        + (1 if spec.unpack_index_column else 0)
    )
    format_constant_sheet_v2(
        ws, n_entity_cols, n_extra, def_col, index_col_positions,
        last_data_col, def_row=def_row,
    )
    add_navigate_link(ws)

    # --- Data validation (dropdown lists) for parameters with value lists ---
    _add_data_validation(
        ws, all_params, def_col, ea_offset, spec, db_contents,
        max_data_rows=max(len(data_rows), 1) + 3,
        data_start_row=data_start_row,
    )

    # --- Filter dropdown for merged classes ---
    if filter_col_pos is not None and spec.direction_map:
        from openpyxl.worksheet.datavalidation import DataValidation
        from openpyxl.utils import get_column_letter
        filter_values = sorted(set(spec.direction_map.values()))
        filter_list = ",".join([""] + filter_values)
        dv_filter = DataValidation(
            type="list",
            formula1=f'"{filter_list}"',
            allow_blank=True,
            showDropDown=False,
        )
        dv_filter.error = f"Select: {', '.join(filter_values)}"
        dv_filter.errorTitle = spec.direction_column or "Filter"
        cl = get_column_letter(filter_col_pos)
        last_row = max(len(data_rows) + data_start_row - 1, data_start_row + 500)
        dv_filter.sqref = f"{cl}{data_start_row}:{cl}{last_row}"
        ws.add_data_validation(dv_filter)

    label_only_cols = {2} if n_dims > 1 else set()
    if filter_col_pos is not None:
        label_only_cols.add(filter_col_pos)
    finish_standard_sheet(
        ws, def_row=def_row, def_col=def_col, last_data_col=last_data_col,
        notes=_param_notes(spec, db_contents, {c: p for p, c in param_col_map.items()}),
        label_only_cols=label_only_cols,
    )
    _outline_parameter_groups(ws, spec, db_contents, {c: p for p, c in param_col_map.items()}, def_row)

    # --- Lock metadata ---
    _lock_metadata_cells(
        ws,
        meta_rows=def_row,
        meta_cols=def_col,
        data_start_row=data_start_row,
        data_start_col=1,
    )
    return _params_without_values(data_rows, param_col_map)


def _collect_constant_rows_v2(
    data_rows: list[list[tuple[int, Any]]],
    spec: SheetSpec,
    db_contents: DatabaseContents,
    *,
    col_alt: int,
    entity_data_cols: list[int],
    extra_entity_data_cols: list[int],
    filter_data_col: int | None,
    ea_data_col: int | None,
    param_col_map: dict[str, int],
) -> None:
    """Collect rows for a v2 constant sheet (non-unpack)."""
    all_params = list(spec.pre_ea_params) + list(spec.parameter_names)

    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])
        direction = _get_direction(entity_class, spec)

        for entity in entities:
            entity_byname = entity["entity_byname"]
            alts = _find_alternatives_for_entity(
                entity_class, entity_byname, spec, db_contents
            )

            for alt in alts:
                cells: list[tuple[int, Any]] = []

                # Alternative
                cells.append((col_alt, alt))

                # Entity dimension values
                for i, col in enumerate(entity_data_cols):
                    if i < len(entity_byname):
                        cells.append((col, str(_to_native(entity_byname[i]))))

                # Extra entity columns
                if spec.extra_entity_columns:
                    extras = _get_extra_columns_for_entity(
                        entity_byname, entity_class, spec, db_contents
                    )
                    for i, col in enumerate(extra_entity_data_cols):
                        if i < len(extras):
                            cells.append((col, extras[i]))

                # Direction/filter value
                if filter_data_col is not None and direction is not None:
                    cells.append((filter_data_col, direction))

                # Entity existence
                if ea_data_col is not None:
                    ea_key = (entity_class, entity_byname, alt)
                    ea_val = db_contents.entity_alternatives.get(ea_key)
                    if ea_val is not None:
                        cells.append((ea_data_col, "TRUE" if ea_val else "FALSE"))

                # Parameter values — check for Arrays
                param_values: dict[str, Any] = {}
                has_array = False
                array_param: str | None = None
                array_elements: list[Any] = []

                for pname in all_params:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)

                    if value is None:
                        param_values[pname] = None
                    elif _is_map(value):
                        param_values[pname] = None
                    elif _is_array(value):
                        has_array = True
                        array_param = pname
                        array_elements = [_to_native(v) for v in value.values]
                        param_values[pname] = None
                    elif _is_scalar(value):
                        param_values[pname] = _to_native(value)
                    else:
                        param_values[pname] = None

                if has_array and array_elements and array_param is not None:
                    for elem in array_elements:
                        expanded_cells = list(cells)
                        for pname in all_params:
                            col = param_col_map[pname]
                            if pname == array_param:
                                expanded_cells.append((col, elem))
                            elif param_values[pname] is not None:
                                expanded_cells.append((col, param_values[pname]))
                        data_rows.append(expanded_cells)
                else:
                    for pname in all_params:
                        if param_values[pname] is not None:
                            cells.append((param_col_map[pname], param_values[pname]))
                    data_rows.append(cells)


def _collect_unpack_rows_v2(
    data_rows: list[list[tuple[int, Any]]],
    spec: SheetSpec,
    db_contents: DatabaseContents,
    *,
    col_alt: int,
    entity_data_cols: list[int],
    extra_entity_data_cols: list[int],
    filter_data_col: int | None,
    unpack_data_col: int | None,
    ea_data_col: int | None,
    param_col_map: dict[str, int],
) -> None:
    """Collect rows for a v2 unpacked-Map constant sheet."""
    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])
        direction = _get_direction(entity_class, spec)

        for entity in entities:
            entity_byname = entity["entity_byname"]
            alts = _find_alternatives_for_entity(
                entity_class, entity_byname, spec, db_contents
            )

            for alt in alts:
                # Collect all map indexes across all unpack params
                all_indexes: set[str] = set()
                param_maps: dict[str, Map] = {}

                for pname in spec.parameter_names:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)
                    if value is not None and _is_map(value):
                        param_maps[pname] = value
                        for idx in value.indexes:
                            all_indexes.add(str(_to_native(idx)))

                if not all_indexes:
                    continue

                for idx_val in sorted(all_indexes):
                    cells: list[tuple[int, Any]] = []

                    # Alternative
                    cells.append((col_alt, alt))

                    # Entity dimension values
                    for i, col in enumerate(entity_data_cols):
                        if i < len(entity_byname):
                            cells.append((col, str(_to_native(entity_byname[i]))))

                    # Extra entity columns
                    if spec.extra_entity_columns:
                        extras = _get_extra_columns_for_entity(
                            entity_byname, entity_class, spec, db_contents
                        )
                        for i, col in enumerate(extra_entity_data_cols):
                            if i < len(extras):
                                cells.append((col, extras[i]))

                    # Direction/filter value
                    if filter_data_col is not None and direction is not None:
                        cells.append((filter_data_col, direction))

                    # Unpack index value
                    if unpack_data_col is not None:
                        cells.append((unpack_data_col, idx_val))

                    # Entity existence
                    if ea_data_col is not None:
                        ea_key = (entity_class, entity_byname, alt)
                        ea_val = db_contents.entity_alternatives.get(ea_key)
                        if ea_val is not None:
                            cells.append((ea_data_col, ea_val))

                    # Parameter values from maps
                    for pname in spec.parameter_names:
                        m = param_maps.get(pname)
                        if m is not None:
                            for mi, mv in zip(m.indexes, m.values):
                                if str(_to_native(mi)) == idx_val:
                                    cells.append((param_col_map[pname], _to_native(mv)))
                                    break

                    # Pre-EA scalar params (these are not maps)
                    for pname in spec.pre_ea_params:
                        key = (entity_class, entity_byname, pname, alt)
                        value = db_contents.parameter_values.get(key)
                        if value is not None and _is_scalar(value):
                            cells.append((param_col_map[pname], _to_native(value)))

                    data_rows.append(cells)


# ---------------------------------------------------------------------------
# v2 Link sheet
# ---------------------------------------------------------------------------


def write_link_sheet_v2(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write a link-only (relationship) sheet in the v2 self-describing format.

    Layout:
        Row 1: navigate
        Row 2: 'entity: X, Y' | dim1_name | dim2_name [| alternative | entity existence]
        Row 3+: (empty)       | dim1_val  | dim2_val  [| alt       | TRUE / FALSE]

    With the entity existence columns, an entity whose activity is set in some alternatives has one row per such
    alternative; any other entity has one row without them.
    """
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    entity_class = spec.entity_classes[0] if spec.entity_classes else None
    n_dims = len(spec.entity_columns)
    n_cols = n_dims + (2 if spec.has_entity_alternative else 0)

    # Row 1: navigate
    ws.cell(row=1, column=1, value="navigate")

    # Row 2: entity definition + dimension headers
    entity_label = _build_entity_def_label(spec)
    ws.cell(row=2, column=1, value=entity_label)
    for col_idx, col_name in enumerate(spec.entity_columns, start=2):
        ws.cell(row=2, column=col_idx, value=col_name)
    if spec.has_entity_alternative:
        ws.cell(row=2, column=2 + n_dims, value="alternative")
        ws.cell(row=2, column=3 + n_dims, value="entity existence")

    if not entity_class:
        format_link_sheet_v2(ws)
        add_navigate_link(ws)
        finish_link_sheet(ws, n_cols)
        return

    activity: dict[tuple, list[tuple[str, bool]]] = {}
    if spec.has_entity_alternative:
        for (cls, byname, alt), active in db_contents.entity_alternatives.items():
            if cls == entity_class:
                activity.setdefault(tuple(byname), []).append((alt, active))

    # Collect and sort entity rows
    rows: list[tuple] = []
    for entity in db_contents.entities.get(entity_class, []):
        byname = tuple(entity["entity_byname"])
        names = tuple(str(_to_native(v)) for v in byname)
        alts = sorted(activity.get(byname, []))
        if alts:
            rows.extend(names + (alt, "TRUE" if active else "FALSE") for alt, active in alts)
        else:
            rows.append(names)

    rows.sort()

    for row_idx, row_data in enumerate(rows, start=3):
        for col_idx, value in enumerate(row_data, start=2):
            ws.cell(row=row_idx, column=col_idx, value=value)

    format_link_sheet_v2(ws)
    add_navigate_link(ws)
    finish_link_sheet(ws, n_cols)
    if spec.has_entity_alternative:
        letter = get_column_letter(3 + n_dims)
        dv = DataValidation(type="list", formula1='",TRUE,FALSE"', allow_blank=True, showDropDown=False)
        dv.error = "Select TRUE or FALSE"
        dv.errorTitle = "Entity existence"
        dv.sqref = f"{letter}3:{letter}{len(rows) + 500}"
        ws.add_data_validation(dv)

    # --- Lock metadata ---
    _lock_metadata_cells(
        ws,
        meta_rows=2,
        meta_cols=1,
        data_start_row=3,
        data_start_col=2,
    )
