"""The transposed sheets: time series (v1 and v2), the transposed array sheet and the stochastic sheet, with the
entity header rows they share and the info rows and stochastic index names the export sets (``_info_rows``,
``_stochastic_index_names``).

Part of :mod:`flextool.export_to_tabular.excel_writer` (see the package docstring)."""

from __future__ import annotations

from typing import Any

from openpyxl.worksheet.worksheet import Worksheet

from spinedb_api import Map

from flextool.export_to_tabular.db_reader import DatabaseContents

from flextool.export_to_tabular.formatting import (
    plain_description,
    add_navigate_link,
    auto_column_width,
    format_timeseries_sheet,
    format_timeseries_sheet_v2,
    finish_transposed_sheet,
    FILL_DEF_COL,
    FILL_INDEX_DATA,
    FILL_INDEX_HEADER,
)
from flextool.export_to_tabular.index_names import (
    array_index_name,
    index_name_of,
    layout_index_name,
    shape_level_names,
    sheet_index_names,
)
from flextool.export_to_tabular.sheet_config import SheetSpec, is_ladder_value, map_depth
from flextool.export_to_tabular.excel_writer._common import (
    _get_direction,
    _is_array,
    _is_map,
    _is_scalar,
    _is_time_indexed_map,
    _to_native,
)
from flextool.export_to_tabular.excel_writer._v2_metadata import (
    _build_entity_def_label,
    _build_filter_label,
    _get_param_data_type,
    _get_param_default_string,
    _get_param_description,
    _lock_metadata_cells,
    _param_notes,
    _write_param_reference,
)


# ---------------------------------------------------------------------------
# Timeseries sheet
# ---------------------------------------------------------------------------


def write_timeseries_sheet(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write a transposed timeseries-layout sheet."""
    # Collect all data columns: each is (entity_class, entity_byname, param, alt, Map)
    columns: list[tuple[str, tuple, str, str, Map]] = []
    all_time_indexes: set[str] = set()

    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])

        for entity in entities:
            entity_byname = entity["entity_byname"]

            for pname in spec.parameter_names:
                for alt in db_contents.alternatives:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)
                    if value is not None and _is_map(value):
                        # Only include time-indexed Maps on timeseries sheets
                        if not _is_time_indexed_map(value):
                            continue
                        columns.append(
                            (entity_class, entity_byname, pname, alt, value)
                        )
                        for idx in value.indexes:
                            all_time_indexes.add(str(_to_native(idx)))

    if not columns:
        # Write minimal headers even if no data
        ws.cell(row=1, column=1, value="navigate")
        ws.cell(row=1, column=2, value="alternative")
        ws.cell(row=2, column=2, value="parameter")
        add_navigate_link(ws)
        auto_column_width(ws)
        return

    # Sort columns by (alt, entity_byname, param)
    columns.sort(key=lambda c: (c[3], c[1], c[2]))

    # Sort time indexes
    sorted_times = sorted(all_time_indexes)

    # Determine header structure
    n_entity_dims = len(spec.entity_columns)
    has_direction = spec.direction_column is not None

    # n_header_rows = 2 (alt, param) + n_entity_dims + (1 if direction)
    n_header_rows = 2 + n_entity_dims
    if has_direction:
        n_header_rows += 1

    # --- Write header rows ---
    # Row 1: 'navigate' | 'alternative' | alt values...
    ws.cell(row=1, column=1, value="navigate")
    ws.cell(row=1, column=2, value="alternative")
    for col_idx, (ec, byname, pname, alt, _m) in enumerate(columns, start=3):
        ws.cell(row=1, column=col_idx, value=alt)

    # Row 2: '' | 'parameter' | param names...
    ws.cell(row=2, column=2, value="parameter")
    for col_idx, (ec, byname, pname, alt, _m) in enumerate(columns, start=3):
        ws.cell(row=2, column=col_idx, value=pname)

    # Entity dimension rows
    for dim_idx in range(n_entity_dims):
        row = 3 + dim_idx
        dim_label = spec.entity_columns[dim_idx]
        ws.cell(row=row, column=2, value=dim_label)
        for col_idx, (ec, byname, pname, alt, _m) in enumerate(columns, start=3):
            if dim_idx < len(byname):
                ws.cell(row=row, column=col_idx, value=str(_to_native(byname[dim_idx])))

    # Direction row (if applicable)
    if has_direction:
        dir_row = 2 + n_entity_dims + 1
        ws.cell(row=dir_row, column=2, value=spec.direction_column)
        for col_idx, (ec, byname, pname, alt, _m) in enumerate(columns, start=3):
            direction = _get_direction(ec, spec)
            if direction:
                ws.cell(row=dir_row, column=col_idx, value=direction)

    # 'time' label on the last header row, column A
    ws.cell(row=n_header_rows, column=1, value="time")

    # --- Write time data rows ---
    # Build index lookup for each column's Map for fast access
    col_index_maps: list[dict[str, Any]] = []
    for ec, byname, pname, alt, m in columns:
        idx_map: dict[str, Any] = {}
        for mi, mv in zip(m.indexes, m.values):
            idx_map[str(_to_native(mi))] = _to_native(mv)
        col_index_maps.append(idx_map)

    for time_row_idx, time_val in enumerate(sorted_times):
        row = n_header_rows + 1 + time_row_idx
        ws.cell(row=row, column=1, value=time_val)
        for col_idx, idx_map in enumerate(col_index_maps):
            value = idx_map.get(time_val)
            if value is not None:
                ws.cell(row=row, column=col_idx + 3, value=value)

    # --- Formatting ---
    format_timeseries_sheet(ws, n_header_rows)
    add_navigate_link(ws)
    auto_column_width(ws)


# ---------------------------------------------------------------------------
# Array-transposed sheet (model_solve_sequence, model_periods_available)
# ---------------------------------------------------------------------------


def write_array_transposed_sheet_v2(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write an array-parameter sheet in transposed layout.

    Like profile_t but for array parameters: columns are (entity, alt)
    combinations, rows are array index positions.

    Layout:
        Row 1: navigate | parameter: solves | data type: string (array) | description: ...
        Row 2: INFO: ... (optional, from _info_rows setting)
        Row N:          | entity: model | flexTool  | flexTool  | ...
        Row N+1:        | alternative   | init      | 5weeks    | ...
        Row N+2: index: | 0             | solve_a   | solve_b   | ...
        ...autofill to 30
    """
    if not spec.parameter_names:
        add_navigate_link(ws)
        return

    pname = spec.parameter_names[0]
    entity_label = _build_entity_def_label(spec)
    dtype = _get_param_data_type(pname, spec.entity_classes, db_contents, layout="constant")
    desc = _get_param_description(pname, spec.entity_classes, db_contents)

    # Collect data: (entity_byname, alt) → array values
    columns: list[tuple[str, tuple, list[Any]]] = []  # (alt, entity_byname, values)
    column_index_names: dict[tuple[str, tuple], str] = {}
    max_array_len = 0

    for entity_class in spec.entity_classes:
        for entity in db_contents.entities.get(entity_class, []):
            entity_byname = entity["entity_byname"]
            for alt in db_contents.alternatives:
                key = (entity_class, entity_byname, pname, alt)
                value = db_contents.parameter_values.get(key)
                if value is not None and _is_array(value):
                    arr = [_to_native(v) for v in value.values]
                    columns.append((alt, entity_byname, arr))
                    column_index_names[(alt, entity_byname)] = index_name_of(
                        value, entity_class, pname, "constant")
                    if len(arr) > max_array_len:
                        max_array_len = len(arr)
                elif value is not None and _is_scalar(value):
                    # String value = single-element array
                    columns.append((alt, entity_byname, [_to_native(value)]))
                    column_index_names[(alt, entity_byname)] = array_index_name()
                    if 1 > max_array_len:
                        max_array_len = 1

    columns.sort(key=lambda c: (c[0], c[1]))
    index_label, mixed_index_names = sheet_index_names(column_index_names)

    cur_row = 1

    # INFO row (starts from definition column B, not A)
    info_text = _info_rows.get(spec.sheet_name)
    if not info_text:
        info_text = "INFO: Add new data columns as needed by right clicking on the column name and then selecting 'Insert columns before'."
    if info_text:
        ws.cell(row=cur_row, column=2, value=info_text)
        cur_row += 1

    # Triplet row (parameter info)
    triplet = f"parameter: {pname} | data type: {dtype}"
    if desc:
        triplet += f" | description: {plain_description(desc)}"
    default_str = _get_param_default_string(pname, spec.entity_classes, db_contents)
    if default_str is not None:
        triplet += f" | default: {default_str}"
    ws.cell(row=cur_row, column=2, value=triplet)
    row_types: dict[int, str] = {cur_row: "param_info"}
    cur_row += 1

    if mixed_index_names:
        # Columns whose arrays carry different index names: each column's own.
        ws.cell(row=cur_row, column=2, value="index name")
        for col_idx, (alt, byname, _arr) in enumerate(columns, start=3):
            ws.cell(row=cur_row, column=col_idx, value=mixed_index_names[(alt, byname)])
        row_types[cur_row] = "index name"
        cur_row += 1

    # Entity row
    ws.cell(row=cur_row, column=2, value=entity_label)
    for col_idx, (alt, byname, _arr) in enumerate(columns, start=3):
        ws.cell(row=cur_row, column=col_idx, value=str(_to_native(byname[0])))
    row_types[cur_row] = "entity"
    cur_row += 1

    # Alternative row — this is the last header row; put index: label in A
    ws.cell(row=cur_row, column=1, value=f"index: {index_label}" if index_label else "index:")
    ws.cell(row=cur_row, column=2, value="alternative")
    row_types[cur_row] = "alternative"
    for col_idx, (alt, byname, _arr) in enumerate(columns, start=3):
        ws.cell(row=cur_row, column=col_idx, value=alt)
    cur_row += 1

    # Data rows — index numbers in column A, values in columns C+
    n_index_rows = max(30, max_array_len)
    index_start_row = cur_row

    for idx in range(n_index_rows):
        row = index_start_row + idx
        ws.cell(row=row, column=1, value=idx)
        for col_idx, (alt, byname, arr) in enumerate(columns, start=3):
            if idx < len(arr):
                ws.cell(row=row, column=col_idx, value=arr[idx])

    n_header_rows = index_start_row - 1

    arr_last_data_col = max(len(columns) + 2, 3)
    format_timeseries_sheet_v2(ws, n_header_rows, single_param=True,
                               row_types=row_types, last_data_col=arr_last_data_col)

    # Column A: green index fill (header + data + 100 extra rows)
    from openpyxl.formatting.rule import CellIsRule
    extend_end = index_start_row + n_index_rows + 100
    ws.cell(row=n_header_rows, column=1).fill = FILL_INDEX_HEADER
    ws.conditional_formatting.add(
        f"A{index_start_row}:A{extend_end}",
        CellIsRule(operator="notEqual", formula=['"§§§NEVER§§§"'],
                   fill=FILL_INDEX_DATA),
    )
    # Column B: grey definition column fill for data rows
    ws.conditional_formatting.add(
        f"B{index_start_row}:B{extend_end}",
        CellIsRule(operator="notEqual", formula=['"§§§NEVER§§§"'],
                   fill=FILL_DEF_COL),
    )

    add_navigate_link(ws)  # always A1
    finish_transposed_sheet(
        ws, n_header_rows=n_header_rows, def_col=2, last_data_col=arr_last_data_col, skip_rows=set(),
        notes={(r, 2): (pname, desc) for r, t in row_types.items() if t == "param_info"} if desc else {},
    )


# ---------------------------------------------------------------------------
# Stochastic sheet (_s)
# ---------------------------------------------------------------------------


def _flatten_nested_map(
    value: Any,
    depth: int,
    prefix: tuple = (),
) -> list[tuple[tuple[str, ...], Any]]:
    """Flatten a nested Map into (index_tuple, scalar_value) pairs.

    For a 3d Map (Map of Map of Map), returns tuples of length 3.
    For a 4d Map, length 4, etc.
    """
    if depth <= 1 or not _is_map(value):
        if _is_map(value):
            # Deepest level — expand to individual entries
            return [(prefix + (str(_to_native(idx)),), _to_native(val))
                    for idx, val in zip(value.indexes, value.values)]
        else:
            return [(prefix, _to_native(value))]

    result: list[tuple[tuple[str, ...], Any]] = []
    for idx, inner in zip(value.indexes, value.values):
        idx_str = str(_to_native(idx))
        result.extend(_flatten_nested_map(inner, depth - 1, prefix + (idx_str,)))
    return result


def _get_nested_index_names(value: Any, depth: int, shape_names: tuple[str, ...] | None = None) -> list[str]:
    """Extract index names from each level of a nested Map.

    A level stored as 'x' (or unnamed) takes its name from *shape_names* (the parameter's shape, e.g. a
    per-period part-load curve: period, load), else from the stochastic_index_names defaults of the settings.
    """
    names: list[str] = []
    current = value
    for level in range(depth):
        if _is_map(current) and hasattr(current, "index_name"):
            iname = current.index_name
            if iname and iname != "x":
                names.append(iname)
            elif shape_names is not None and level < len(shape_names):
                names.append(shape_names[level])
            elif level < len(_stochastic_index_names):
                names.append(_stochastic_index_names[level])
            else:
                names.append(f"index_{level + 1}")
            if current.values:
                current = current.values[0]
            else:
                break
        else:
            break
    return names


def write_stochastic_sheet_v2(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write a stochastic (_s) sheet in the v2 self-describing format.

    Layout (e.g. profile_s_profile with 3d map: branch × analysis_time × time):
        Row 1: navigate    |                    |             | parameter: profile | data type: ... | ...
        Row 2:             |                    |             | entity: profile    | wind1          | wind1
        Row 3: index: branch | index: analysis_time | index: time | alternative  | 1week_rolling  | 2day
        Row 4+: realized   | t0001              | t0001       |                    | 0.5            | 0.3
    """
    if not spec.parameter_names:
        add_navigate_link(ws)
        return

    pname = spec.parameter_names[0]
    dtype = _get_param_data_type(pname, spec.entity_classes, db_contents, layout="timeseries")
    desc = _get_param_description(pname, spec.entity_classes, db_contents)

    # Collect data: flatten nested maps and build columns
    columns: list[tuple[str, tuple, str, list[tuple[tuple[str, ...], Any]]]] = []
    # (alt, entity_byname, entity_class, flat_data)
    max_depth = 0
    index_names: list[str] = []

    for entity_class in spec.entity_classes:
        for entity in db_contents.entities.get(entity_class, []):
            entity_byname = entity["entity_byname"]
            for alt in db_contents.alternatives:
                key = (entity_class, entity_byname, pname, alt)
                value = db_contents.parameter_values.get(key)
                if value is None or not _is_map(value) or is_ladder_value(entity_class, pname, value):
                    continue  # a tier ladder of a fee: on its ladder sheet
                depth = map_depth(value)
                if depth < 2 or (spec.period_time is not None and (depth == 2) != spec.period_time):
                    continue  # one sheet holds the maps of one depth: period + time (_pt) or stochastic (_s)

                if not index_names:
                    index_names = _get_nested_index_names(
                        value, depth, shape_level_names(entity_class, pname, depth))
                max_depth = max(max_depth, depth)

                flat = _flatten_nested_map(value, depth)
                columns.append((alt, entity_byname, entity_class, flat))

    columns.sort(key=lambda c: (c[0], c[1]))

    # Determine expected depth from parameter type_list even if no data
    if not max_depth and spec.period_time:
        max_depth = 2
    if not max_depth:
        for entity_class in spec.entity_classes:
            for pdef in db_contents.parameter_definitions.get(entity_class, []):
                if pdef["name"] == pname:
                    tl = pdef.get("parameter_type_list") or ()
                    if "4d_map" in tl:
                        max_depth = 4
                    elif "3d_map" in tl:
                        max_depth = 3
                    break
        if not max_depth:
            max_depth = 3  # default for stochastic

    n_index_cols = max_depth
    def_col = n_index_cols + 1  # 1-based

    # Pad index_names to match depth using stochastic defaults
    while len(index_names) < n_index_cols:
        level = len(index_names)
        if level < len(_stochastic_index_names):
            index_names.append(_stochastic_index_names[level])
        else:
            index_names.append(f"index_{level + 1}")

    # Collect unique index tuples preserving original Map order
    seen_tuples: set[tuple[str, ...]] = set()
    ordered_tuples: list[tuple[str, ...]] = []
    for _alt, _bn, _ec, flat in columns:
        for idx_tuple, _val in flat:
            if idx_tuple not in seen_tuples:
                seen_tuples.add(idx_tuple)
                ordered_tuples.append(idx_tuple)

    # Build column data lookups (index_tuple → value)
    col_lookups: list[dict[tuple[str, ...], Any]] = []
    for _alt, _bn, _ec, flat in columns:
        lookup = {idx_tuple: val for idx_tuple, val in flat}
        col_lookups.append(lookup)

    # ── Write header rows ────────────────────────────────────────
    cur_row = 1

    # Row 1: navigate + triplet in def_col
    triplet = f"parameter: {pname} | data type: {dtype}"
    if desc:
        triplet += f" | description: {plain_description(desc)}"
    default_str = _get_param_default_string(pname, spec.entity_classes, db_contents)
    if default_str is not None:
        triplet += f" | default: {default_str}"
    ws.cell(row=cur_row, column=def_col, value=triplet)
    row_types: dict[int, str] = {cur_row: "param_info"}
    cur_row += 1

    # Rows 2..: entity (one row per dimension) and the filter row of merged classes
    cur_row, _filter_row = _write_transposed_entity_rows(
        ws, spec, def_col, [(ec, byname) for _alt, byname, ec, _flat in columns], cur_row, row_types)

    # Row 3: index labels + alternative
    for i in range(n_index_cols):
        iname = index_names[i] if i < len(index_names) and index_names[i] else f"index_{i+1}"
        ws.cell(row=cur_row, column=i + 1, value=f"index: {iname}")
    ws.cell(row=cur_row, column=def_col, value="alternative")
    for col_idx, (alt, byname, ec, _flat) in enumerate(columns, start=def_col + 1):
        ws.cell(row=cur_row, column=col_idx, value=alt)
    row_types[cur_row] = "alternative"
    n_header_rows = cur_row
    cur_row += 1

    # ── Write data rows ──────────────────────────────────────────
    for idx_tuple in ordered_tuples:
        for i, idx_val in enumerate(idx_tuple):
            ws.cell(row=cur_row, column=i + 1, value=idx_val)
        for col_idx, lookup in enumerate(col_lookups, start=def_col + 1):
            val = lookup.get(idx_tuple)
            if val is not None:
                ws.cell(row=cur_row, column=col_idx, value=val)
        cur_row += 1

    # ── Convenience section (two-column gap) ────────────────────
    last_data_col = def_col + len(columns)
    color_end_col = last_data_col + 2  # extend coloring 2 cols beyond data
    _write_param_reference(
        ws, color_end_col, spec, db_contents, header_row=n_header_rows,
        n_data_rows=len(ordered_tuples), layout="stochastic",
        shown_params=list(spec.parameter_names),
    )

    # ── Formatting (extend to color_end_col) ─────────────────────
    format_timeseries_sheet_v2(ws, n_header_rows, single_param=True,
                               row_types=row_types, last_data_col=color_end_col)

    # Index columns: green fill
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.utils import get_column_letter
    data_end = cur_row + 100
    for i in range(n_index_cols):
        cl = get_column_letter(i + 1)
        ws.cell(row=n_header_rows, column=i + 1).fill = FILL_INDEX_HEADER
        ws.conditional_formatting.add(
            f"{cl}{n_header_rows + 1}:{cl}{data_end}",
            CellIsRule(operator="notEqual", formula=['"§§§NEVER§§§"'],
                       fill=FILL_INDEX_DATA),
        )

    # Definition column: dark grey
    def_cl = get_column_letter(def_col)
    ws.conditional_formatting.add(
        f"{def_cl}{n_header_rows + 1}:{def_cl}{data_end}",
        CellIsRule(operator="notEqual", formula=['"§§§NEVER§§§"'],
                   fill=FILL_DEF_COL),
    )

    add_navigate_link(ws)
    finish_transposed_sheet(
        ws, n_header_rows=n_header_rows, def_col=def_col, last_data_col=last_data_col, skip_rows=set(),
        notes={(1, def_col): (pname, desc)} if desc else {},
    )


def _write_transposed_entity_rows(
    ws: Worksheet, spec: SheetSpec, label_col: int, entities: list[tuple[str, tuple]], row: int,
    row_types: dict[int, str],
) -> tuple[int, int | None]:
    """Write the entity header rows of a transposed (_t / _s) sheet from *row* on: the entity definition and the
    first element of each data column's entity, then one row per further dimension (labelled with its name), then,
    for merged classes, the filter row (the class's direction).  *entities* holds each data column's (class,
    byname), the columns starting right of *label_col*.  Returns the next free row and the filter row (or None)."""
    for dim_idx, dim_name in enumerate(spec.entity_columns):
        ws.cell(row=row, column=label_col, value=_build_entity_def_label(spec) if dim_idx == 0 else dim_name)
        for col_idx, (_ec, byname) in enumerate(entities, start=label_col + 1):
            if dim_idx < len(byname):
                ws.cell(row=row, column=col_idx, value=str(_to_native(byname[dim_idx])))
        row_types[row] = "entity"
        row += 1
    filter_label = _build_filter_label(spec)
    if not filter_label:
        return row, None
    ws.cell(row=row, column=label_col, value=filter_label)
    for col_idx, (ec, _byname) in enumerate(entities, start=label_col + 1):
        if direction := _get_direction(ec, spec):
            ws.cell(row=row, column=col_idx, value=direction)
    row_types[row] = "entity"
    return row + 1, row


_info_rows: dict[str, str] = {}


_stochastic_index_names: list[str] = ["forecast", "branch_time", "time", "is_realized"]


# ---------------------------------------------------------------------------
# v2 Timeseries sheet
# ---------------------------------------------------------------------------


def write_timeseries_sheet_v2(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write a transposed timeseries-layout sheet in the v2 self-describing format.

    All _t sheets are transposed: time index in column A, data in columns C+.
    Header rows follow the canonical order, applied to whichever dimensions
    are needed:

        description → data_type → entity → entity_dims → filter →
        alternative → parameter

    For single-param sheets, description/data_type/parameter collapse into
    a single 'triplet row' in B1 using ``|`` separator.
    """
    # ── Collect data columns ──────────────────────────────────────
    columns: list[tuple[str, tuple, str, str, Map]] = []
    all_time_indexes: set[str] = set()

    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])
        for entity in entities:
            entity_byname = entity["entity_byname"]
            for pname in spec.parameter_names:
                for alt in db_contents.alternatives:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)
                    if value is not None and _is_map(value):
                        if not _is_time_indexed_map(value) or is_ladder_value(entity_class, pname, value):
                            continue
                        columns.append(
                            (entity_class, entity_byname, pname, alt, value)
                        )
                        for idx in value.indexes:
                            all_time_indexes.add(str(_to_native(idx)))

    columns.sort(key=lambda c: (c[3], c[1], c[2]))
    sorted_times = sorted(all_time_indexes)

    single_param = len(spec.parameter_names) == 1
    has_direction = spec.direction_column is not None

    # ── Build header rows following canonical order ───────────────
    row_types: dict[int, str] = {}
    cur_row = 1

    # INFO row for all transposed sheets
    info_text = _info_rows.get(spec.sheet_name)
    if not info_text:
        info_text = "INFO: Add new data columns as needed by right clicking on the column name and then selecting 'Insert columns before'."
    ws.cell(row=cur_row, column=2, value=info_text)
    cur_row += 1

    if single_param:
        # Triplet row: combined parameter | data_type | description
        default_param = spec.parameter_names[0]
        dtype = _get_param_data_type(default_param, spec.entity_classes, db_contents, layout="timeseries")
        desc = _get_param_description(default_param, spec.entity_classes, db_contents) or ""
        triplet = f"parameter: {default_param} | data type: {dtype}"
        if desc:
            triplet += f" | description: {plain_description(desc)}"
        default_str = _get_param_default_string(default_param, spec.entity_classes, db_contents)
        if default_str is not None:
            triplet += f" | default: {default_str}"
        ws.cell(row=cur_row, column=2, value=triplet)
        row_types[cur_row] = "param_info"
        cur_row += 1

    # data type row (multi-param only — the single-param branch carries the
    # data type inside its triplet).  Without this, the reader has no leaf
    # dtype for a multi-param _t sheet (e.g. node_t) and defaults to string,
    # so float time-series round-trip as string-valued Maps.
    if not single_param:
        ws.cell(row=cur_row, column=2, value="data type")
        for col_idx, (ec, byname, pname, alt, _m) in enumerate(columns, start=3):
            dtype = _get_param_data_type(pname, [ec], db_contents, layout="timeseries")
            ws.cell(row=cur_row, column=col_idx, value=dtype)
        row_types[cur_row] = "data type"
        cur_row += 1

    # Index names: the column A label holds the most common; when the columns differ, each column's own.
    index_label, mixed_index_names = sheet_index_names({
        col_idx: index_name_of(m, ec, pname, "timeseries")
        for col_idx, (ec, _byname, pname, _alt, m) in enumerate(columns, start=3)
    })
    if mixed_index_names:
        ws.cell(row=cur_row, column=2, value="index name")
        for col_idx, name in mixed_index_names.items():
            ws.cell(row=cur_row, column=col_idx, value=name)
        row_types[cur_row] = "index name"
        cur_row += 1

    # entity rows (one per dimension) and the filter row of merged classes
    cur_row, filter_row_num = _write_transposed_entity_rows(
        ws, spec, 2, [(ec, byname) for ec, byname, _p, _a, _m in columns], cur_row, row_types)

    # alternative row
    ws.cell(row=cur_row, column=2, value="alternative")
    for col_idx, (ec, byname, pname, alt, _m) in enumerate(columns, start=3):
        ws.cell(row=cur_row, column=col_idx, value=alt)
    row_types[cur_row] = "alternative"
    cur_row += 1

    # parameter row (multi-param only)
    param_row_num = None
    if not single_param:
        param_row_num = cur_row
        ws.cell(row=cur_row, column=2, value="parameter")
        for col_idx, (ec, byname, pname, alt, _m) in enumerate(columns, start=3):
            ws.cell(row=cur_row, column=col_idx, value=pname)
        row_types[cur_row] = "parameter"
        cur_row += 1

        # default row (multi-param only, when at least one column has one)
        column_defaults = [
            _get_param_default_string(pname, [ec], db_contents)
            for (ec, _byname, pname, _alt, _m) in columns
        ]
        if any(d is not None for d in column_defaults):
            ws.cell(row=cur_row, column=2, value="default")
            for col_idx, default_str in enumerate(column_defaults, start=3):
                if default_str is not None:
                    ws.cell(row=cur_row, column=col_idx, value=default_str)
            row_types[cur_row] = "default"
            cur_row += 1

    n_header_rows = cur_row - 1

    # index: time label on column A of the last header row
    ws.cell(row=n_header_rows, column=1,
            value=f"index: {index_label or layout_index_name('timeseries')}")

    # ── Write time data rows ─────────────────────────────────────
    col_index_maps: list[dict[str, Any]] = []
    for ec, byname, pname, alt, m in columns:
        idx_map: dict[str, Any] = {}
        for mi, mv in zip(m.indexes, m.values):
            idx_map[str(_to_native(mi))] = _to_native(mv)
        col_index_maps.append(idx_map)

    for time_row_idx, time_val in enumerate(sorted_times):
        row = n_header_rows + 1 + time_row_idx
        ws.cell(row=row, column=1, value=time_val)
        for col_idx, idx_map in enumerate(col_index_maps):
            value = idx_map.get(time_val)
            if value is not None:
                ws.cell(row=row, column=col_idx + 3, value=value)

    add_navigate_link(ws)

    # ── Reference section (two-column gap, no triplet) ──────────
    last_data_col = max(len(columns) + 2, 3)
    # Extend coloring to include the two-column gap before convenience
    color_end_col = last_data_col + 2
    _write_param_reference(
        ws, color_end_col, spec, db_contents, header_row=n_header_rows,
        n_data_rows=len(sorted_times), layout="timeseries",
        shown_params=list(spec.parameter_names),
    )

    # ── Dropdowns ─────────────────────────────────────────────────
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter

    # Parameter dropdown for multi-param transposed sheets
    if param_row_num is not None and len(spec.parameter_names) > 1:
        param_list = ",".join([""] + list(spec.parameter_names))
        dv = DataValidation(
            type="list",
            formula1=f'"{param_list}"',
            allow_blank=True,
            showDropDown=False,
        )
        dv.error = "Select a parameter"
        dv.errorTitle = "Parameter"
        first_col = get_column_letter(3)
        last_col = get_column_letter(color_end_col)
        dv.sqref = f"{first_col}{param_row_num}:{last_col}{param_row_num}"
        ws.add_data_validation(dv)

    # Filter dropdown for merged classes (input/output etc.)
    if filter_row_num is not None and has_direction:
        filter_values = sorted(set(spec.direction_map.values()))
        filter_list = ",".join([""] + filter_values)
        dv_filter = DataValidation(
            type="list",
            formula1=f'"{filter_list}"',
            allow_blank=True,
            showDropDown=False,
        )
        dv_filter.error = f"Select: {', '.join(filter_values)}"
        dv_filter.errorTitle = spec.direction_column
        first_col = get_column_letter(3)
        last_col = get_column_letter(color_end_col)
        dv_filter.sqref = f"{first_col}{filter_row_num}:{last_col}{filter_row_num}"
        ws.add_data_validation(dv_filter)

    # ── Formatting (extend to color_end_col to cover gap) ─────────
    format_timeseries_sheet_v2(ws, n_header_rows, single_param=single_param,
                               row_types=row_types, last_data_col=color_end_col)

    # Column A: index fill (green, consistent with other index columns)
    from openpyxl.formatting.rule import CellIsRule
    data_end = max(n_header_rows + len(sorted_times), n_header_rows + 1) + 100
    ws.cell(row=n_header_rows, column=1).fill = FILL_INDEX_HEADER
    ws.conditional_formatting.add(
        f"A{n_header_rows + 1}:A{data_end}",
        CellIsRule(operator="notEqual", formula=['"§§§NEVER§§§"'], fill=FILL_INDEX_DATA),
    )
    # Column B: dark grey definition column
    ws.conditional_formatting.add(
        f"B{n_header_rows + 1}:B{data_end}",
        CellIsRule(operator="notEqual", formula=['"§§§NEVER§§§"'], fill=FILL_DEF_COL),
    )

    if single_param:
        ts_notes = {}
        for r, rtype in row_types.items():
            if rtype == "param_info":
                pname0 = spec.parameter_names[0]
                desc0 = _get_param_description(pname0, spec.entity_classes, db_contents)
                if desc0:
                    ts_notes[(r, 2)] = (pname0, desc0)
    else:
        first_col_of: dict[str, int] = {}
        for col_idx, (_ec, _bn, pname, _alt, _m) in enumerate(columns, start=3):
            first_col_of.setdefault(pname, col_idx)
        ts_notes = {
            (param_row_num, col): note
            for col, note in _param_notes(spec, db_contents, {c: p for p, c in first_col_of.items()}).items()
        }
    finish_transposed_sheet(
        ws, n_header_rows=n_header_rows, def_col=2, last_data_col=last_data_col,
        skip_rows={r for r, t in row_types.items() if t in ("data type", "description")},
        notes=ts_notes,
    )

    _lock_metadata_cells(
        ws, meta_rows=n_header_rows, meta_cols=2,
        data_start_row=n_header_rows + 1, data_start_col=1,
    )
