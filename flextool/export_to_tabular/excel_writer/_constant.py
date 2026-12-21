"""The constant and link sheets, with the row collectors of the constant sheets.

Part of :mod:`flextool.export_to_tabular.excel_writer` (see the package docstring)."""

from __future__ import annotations

from typing import Any

from openpyxl.worksheet.worksheet import Worksheet


from flextool.export_to_tabular.db_reader import DatabaseContents

from flextool.export_to_tabular.formatting import (
    add_navigate_link,
    format_constant_sheet_v2,
    format_link_sheet_v2,
    finish_link_sheet,
    finish_standard_sheet,
)
from flextool.export_to_tabular.sheet_config import SheetSpec
from flextool.process_inputs.read_self_describing_excel import ENTITY_DESCRIPTION, ENTITY_EXISTENCE
from flextool.export_to_tabular.excel_writer._common import (
    _find_alternatives_for_entity,
    _get_direction,
    _get_extra_columns_for_entity,
    _index_texts,
    _is_array,
    _is_map,
    _is_scalar,
    _leaf,
    _to_native,
    add_entity_description,
    home_marker,
    merge_orders,
)
from flextool.export_to_tabular.excel_writer._v2_metadata import (
    ENTITY_COLUMNS_METADATA,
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
        Row 3: alternative | entity: X | [filter:] [index:] parameter | [entity existence | entity description]
               | param names...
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
        right_cols.extend((ENTITY_EXISTENCE, ENTITY_DESCRIPTION))
    # All parameters (pre_ea_params + parameter_names)
    all_params = list(spec.pre_ea_params) + list(spec.parameter_names)
    right_cols.extend(all_params)

    ws.cell(row=1, column=1, value="navigate")
    ea_offset = 2 if spec.has_entity_alternative else 0
    ea_meta = ENTITY_COLUMNS_METADATA if spec.has_entity_alternative else []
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
        param_data_start = def_col + 3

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

    # --- Sort rows by alternative and entity (stable: the rows of an entity-alternative keep their order) ---
    data_rows.sort(key=lambda r: tuple(str(v) for col, v in r if col < def_col and col != unpack_data_col))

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
            first_row = len(data_rows)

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
                    marker = home_marker(spec, db_contents, key)
                    if marker is not None:
                        param_values[pname] = marker
                        continue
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

            if ea_data_col is not None:
                add_entity_description(data_rows, first_row, ea_data_col + 1, entity)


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
                # Each Map's index texts and cells in its own order; the rows keep every value's order
                # (merge_orders), a value that cannot share them gets rows of its own.  The markers of null and
                # empty values (on their home sheet) go on a row without an index.
                indexed: list[tuple[str, list[str], list[Any]]] = []
                markers: list[tuple[int, str]] = []
                for pname in spec.parameter_names:
                    key = (entity_class, entity_byname, pname, alt)
                    marker = home_marker(spec, db_contents, key)
                    if marker is not None:
                        markers.append((param_col_map[pname], marker))
                        continue
                    value = db_contents.parameter_values.get(key)
                    if value is not None and _is_map(value) and len(value.indexes):
                        indexed.append((pname, _index_texts(value.indexes), [_leaf(v) for v in value.values]))

                order, apart = merge_orders([texts for _pname, texts, _cells in indexed])
                shared = [(param_col_map[pname], dict(zip(texts, cells)))
                          for n, (pname, texts, cells) in enumerate(indexed) if n not in apart]
                rows: list[tuple[str | None, list[tuple[int, Any]]]] = []
                if markers:
                    rows.append((None, markers))
                for idx_val in order:
                    rows.append((idx_val, [(col, by_index[idx_val]) for col, by_index in shared
                                           if idx_val in by_index]))
                for n in apart:
                    pname, texts, values = indexed[n]
                    rows.extend((idx_val, [(param_col_map[pname], value)]) for idx_val, value in zip(texts, values))

                for idx_val, value_cells in rows:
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
                    if unpack_data_col is not None and idx_val is not None:
                        cells.append((unpack_data_col, idx_val))

                    # Entity existence
                    if ea_data_col is not None:
                        ea_key = (entity_class, entity_byname, alt)
                        ea_val = db_contents.entity_alternatives.get(ea_key)
                        if ea_val is not None:
                            cells.append((ea_data_col, ea_val))

                    cells.extend(value_cells)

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
        Row 2: 'entity: X, Y' | dim1_name | dim2_name [| alternative | entity existence | entity description]
        Row 3+: (empty)       | dim1_val  | dim2_val  [| alt       | TRUE / FALSE     | text]

    With the entity existence columns, an entity whose activity is set in some alternatives has one row per such
    alternative; any other entity has one row without them.  The entity's description is on its first row.
    """
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    entity_class = spec.entity_classes[0] if spec.entity_classes else None
    n_dims = len(spec.entity_columns)
    n_cols = n_dims + (3 if spec.has_entity_alternative else 0)

    # Row 1: navigate
    ws.cell(row=1, column=1, value="navigate")

    # Row 2: entity definition + dimension headers
    entity_label = _build_entity_def_label(spec)
    ws.cell(row=2, column=1, value=entity_label)
    for col_idx, col_name in enumerate(spec.entity_columns, start=2):
        ws.cell(row=2, column=col_idx, value=col_name)
    if spec.has_entity_alternative:
        ws.cell(row=2, column=2 + n_dims, value="alternative")
        ws.cell(row=2, column=3 + n_dims, value=ENTITY_EXISTENCE)
        ws.cell(row=2, column=4 + n_dims, value=ENTITY_DESCRIPTION)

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

    # Collect and sort entity rows; the description (on sheets with the existence columns) on an entity's first
    rows: list[tuple] = []
    descriptions: dict[tuple, str] = {}
    for entity in db_contents.entities.get(entity_class, []):
        byname = tuple(entity["entity_byname"])
        names = tuple(str(_to_native(v)) for v in byname)
        if spec.has_entity_alternative and entity.get("description"):
            descriptions[names] = entity["description"]
        alts = sorted(activity.get(byname, []))
        if alts:
            rows.extend(names + (alt, "TRUE" if active else "FALSE") for alt, active in alts)
        else:
            rows.append(names)

    rows.sort()

    for row_idx, row_data in enumerate(rows, start=3):
        for col_idx, value in enumerate(row_data, start=2):
            ws.cell(row=row_idx, column=col_idx, value=value)
        description = descriptions.pop(row_data[:n_dims], None)
        if description:
            ws.cell(row=row_idx, column=4 + n_dims, value=description)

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
