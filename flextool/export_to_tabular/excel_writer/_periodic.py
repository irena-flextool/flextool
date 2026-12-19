"""The periodic and nested-periodic sheets, in the v1 and the v2 format, with their index column names, the time
structure classes the export sets (``_time_structure_classes``) and the empty-collection marker.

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
    format_constant_sheet_v2,
    format_periodic_sheet,
    format_periodic_sheet_v2,
    finish_standard_sheet,
)
from flextool.export_to_tabular.index_names import (
    index_name_of,
    layout_index_name,
    sheet_index_names,
)
from flextool.export_to_tabular.sheet_config import SheetSpec
from flextool.export_to_tabular.excel_writer._common import (
    _find_alternatives_for_entity,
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
    _lock_metadata_cells,
    _outline_parameter_groups,
    _param_description,
    _param_notes,
    _params_without_values,
    _write_metadata_rows,
    _write_param_reference,
)


# Index-cell marker written for a zero-length Array/Map parameter value so
# the round-trip can rebuild an *empty* collection rather than dropping it
# (a positional layout emits no rows for a collection with no elements).
# The reader side mirrors this literal in
# write_self_describing_to_db._group_map_records — keep the two in sync.
EMPTY_COLLECTION_SENTINEL = "(empty)"


# ---------------------------------------------------------------------------
# Periodic sheet
# ---------------------------------------------------------------------------


def write_periodic_sheet(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write a periodic-layout sheet."""
    # Determine index column name from Map values
    index_col_name = _find_index_column_name(spec, db_contents, default="period")

    # Build header columns
    headers: list[str] = ["alternative"]
    headers.extend(spec.entity_columns)
    if spec.direction_column:
        headers.append(spec.direction_column)
    headers.append(index_col_name)

    # Parameter columns (no Entity Alternative on periodic sheets)
    all_headers = headers + list(spec.parameter_names)

    # --- Row 1: descriptions ---
    ws.cell(row=1, column=1, value="navigate")
    n_fixed = len(headers)
    for i, pname in enumerate(spec.parameter_names):
        col_idx = n_fixed + 1 + i
        if pname in spec.descriptions:
            ws.cell(row=1, column=col_idx, value=description_cell_value(spec.descriptions[pname]))

    # --- Row 2: headers ---
    for col_idx, hdr in enumerate(all_headers, start=1):
        ws.cell(row=2, column=col_idx, value=hdr)

    # --- Collect data rows ---
    data_rows: list[list[Any]] = []
    len(headers) - 1  # 0-based position of index column

    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])
        direction = _get_direction(entity_class, spec)

        for entity in entities:
            entity_byname = entity["entity_byname"]
            alts = _find_alternatives_for_entity(
                entity_class, entity_byname, spec, db_contents
            )

            for alt in alts:
                # Collect all index values and map/array data across params
                all_indexes: set[str] = set()
                param_maps: dict[str, Map] = {}
                param_arrays: dict[str, list[str]] = {}

                for pname in spec.parameter_names:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)
                    if value is not None and _is_map(value):
                        # Check for nested Map (Map whose values are Maps)
                        is_nested = any(_is_map(mv) for mv in value.values)
                        if is_nested:
                            # Skip nested Maps — they go to solve_period_period
                            continue
                        # Skip time-indexed Maps — they belong on _t sheets
                        if _is_time_indexed_map(value):
                            continue
                        param_maps[pname] = value
                        for idx in value.indexes:
                            all_indexes.add(str(_to_native(idx)))
                    elif value is not None and _is_array(value):
                        # Array = boolean indicator (period names)
                        period_names = [str(_to_native(v)) for v in value.values]
                        param_arrays[pname] = period_names

                if not all_indexes:
                    continue

                for idx_val in sorted(all_indexes):
                    row: list[Any] = [alt]

                    # Entity elements
                    for elem in entity_byname:
                        row.append(str(_to_native(elem)))

                    # Direction
                    if spec.direction_column:
                        row.append(direction)

                    # Index column value
                    row.append(idx_val)

                    # Parameter values
                    for pname in spec.parameter_names:
                        m = param_maps.get(pname)
                        if m is not None:
                            found = False
                            for mi, mv in zip(m.indexes, m.values):
                                if str(_to_native(mi)) == idx_val:
                                    row.append(_to_native(mv))
                                    found = True
                                    break
                            if not found:
                                row.append(None)
                        elif pname in param_arrays:
                            # Boolean: check if current period is in the array
                            if idx_val in param_arrays[pname]:
                                row.append(True)
                            else:
                                row.append(None)
                        else:
                            row.append(None)

                    data_rows.append(row)

    # --- Sort rows ---
    data_rows.sort(key=lambda r: tuple(str(v) if v is not None else "" for v in r))

    # --- Write data rows ---
    for row_idx, row_data in enumerate(data_rows, start=3):
        for col_idx, value in enumerate(row_data, start=1):
            if value is not None:
                ws.cell(row=row_idx, column=col_idx, value=value)

    # --- Formatting ---
    n_entity_cols = len(spec.entity_columns)
    n_extra = 0
    if spec.direction_column:
        n_extra += 1
    n_extra += 1  # index column counts as extra

    format_periodic_sheet(ws, n_entity_cols, n_extra)
    add_navigate_link(ws)
    auto_column_width(ws)


def _find_index_column_name(
    spec: SheetSpec,
    db_contents: DatabaseContents,
    default: str = "period",
) -> str:
    """Determine the index column name by scanning Map values for index_name.

    Ignores the placeholder 'x' from the DB and falls back to the spec's
    ``index_name_default`` (from export_settings.yaml) or *default*.

    Only maps that are actually written on THIS (periodic) sheet are
    counted: nested Maps go to the nested-periodic sheet and time-indexed
    Maps go to the ``_t`` sheet (except for time-structure classes), so
    including them would let a param's stray time-series values out-vote
    the genuine period index and mislabel the column ``index: time`` —
    making every period-indexed value on the sheet round-trip with the
    wrong axis name.
    """
    fallback = spec.index_name_default or default
    name_counts: dict[str, int] = {}

    for entity_class in spec.entity_classes:
        for (cls, _byname, pname, _alt), value in db_contents.parameter_values.items():
            if cls == entity_class and pname in spec.parameter_names and _is_map(value):
                if any(_is_map(mv) for mv in value.values):
                    continue  # nested Map → nested-periodic sheet
                if _is_time_indexed_map(value) and entity_class not in _time_structure_classes:
                    continue  # time-indexed → _t sheet
                iname = value.index_name
                if iname and iname != "x":
                    name_counts[iname] = name_counts.get(iname, 0) + 1

    if name_counts:
        return max(name_counts, key=name_counts.get)  # type: ignore[arg-type]
    return fallback


# ---------------------------------------------------------------------------
# Nested periodic sheet (solve_period_period)
# ---------------------------------------------------------------------------


def write_nested_periodic_sheet(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write a nested-periodic-layout sheet for nested Map parameters.

    Handles parameters whose values are Map-of-Map (outer index =
    current_solve_period, inner Map = periods_included -> 'yes').
    """
    # Build header columns
    headers: list[str] = ["alternative"]
    headers.extend(spec.entity_columns)
    headers.append("current_solve_period")
    headers.append("periods_included")

    # Only include params that actually have nested Map values
    nested_params: list[str] = []
    for pname in spec.parameter_names:
        for (cls, _byname, p, _alt), value in db_contents.parameter_values.items():
            if cls in spec.entity_classes and p == pname and _is_map(value):
                if any(_is_map(mv) for mv in value.values):
                    nested_params.append(pname)
                    break

    if not nested_params:
        # No nested data — write minimal headers
        ws.cell(row=1, column=1, value="navigate")
        all_headers = headers + list(spec.parameter_names)
        for col_idx, hdr in enumerate(all_headers, start=1):
            ws.cell(row=2, column=col_idx, value=hdr)
        add_navigate_link(ws)
        auto_column_width(ws)
        return

    all_headers = headers + nested_params

    # --- Row 1: descriptions ---
    ws.cell(row=1, column=1, value="navigate")
    n_fixed = len(headers)
    for i, pname in enumerate(nested_params):
        col_idx = n_fixed + 1 + i
        if pname in spec.descriptions:
            ws.cell(row=1, column=col_idx, value=description_cell_value(spec.descriptions[pname]))

    # --- Row 2: headers ---
    for col_idx, hdr in enumerate(all_headers, start=1):
        ws.cell(row=2, column=col_idx, value=hdr)

    # --- Collect data rows ---
    data_rows: list[list[Any]] = []

    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])

        for entity in entities:
            entity_byname = entity["entity_byname"]
            alts = _find_alternatives_for_entity(
                entity_class, entity_byname, spec, db_contents
            )

            for alt in alts:
                # Collect nested Map data for this entity+alt
                nested_data: dict[str, Map] = {}
                all_outer_indexes: set[str] = set()

                for pname in nested_params:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)
                    if value is not None and _is_map(value):
                        if any(_is_map(mv) for mv in value.values):
                            nested_data[pname] = value
                            for oi in value.indexes:
                                outer_str = str(_to_native(oi))
                                all_outer_indexes.add(outer_str)

                if not nested_data:
                    continue

                # Collect all (outer, inner) combos across all params
                row_combos: set[tuple[str, str]] = set()
                for pname, outer_map in nested_data.items():
                    for oi, inner_val in zip(outer_map.indexes, outer_map.values):
                        outer_str = str(_to_native(oi))
                        if _is_map(inner_val):
                            for ii in inner_val.indexes:
                                inner_str = str(_to_native(ii))
                                row_combos.add((outer_str, inner_str))

                for outer_idx, inner_idx in sorted(row_combos):
                    row: list[Any] = [alt]

                    # Entity elements
                    for elem in entity_byname:
                        row.append(str(_to_native(elem)))

                    # current_solve_period and periods_included
                    row.append(outer_idx)
                    row.append(inner_idx)

                    # Parameter values
                    for pname in nested_params:
                        outer_map = nested_data.get(pname)
                        if outer_map is not None:
                            # Find the inner map at this outer index
                            found = False
                            for oi, inner_val in zip(outer_map.indexes, outer_map.values):
                                if str(_to_native(oi)) == outer_idx and _is_map(inner_val):
                                    # Find value at inner index
                                    for ii, iv in zip(inner_val.indexes, inner_val.values):
                                        if str(_to_native(ii)) == inner_idx:
                                            row.append(_to_native(iv))
                                            found = True
                                            break
                                    break
                            if not found:
                                row.append(None)
                        else:
                            row.append(None)

                    data_rows.append(row)

    # --- Sort rows ---
    data_rows.sort(key=lambda r: tuple(str(v) if v is not None else "" for v in r))

    # --- Write data rows ---
    for row_idx, row_data in enumerate(data_rows, start=3):
        for col_idx, value in enumerate(row_data, start=1):
            if value is not None:
                ws.cell(row=row_idx, column=col_idx, value=value)

    # --- Formatting ---
    n_entity_cols = len(spec.entity_columns)
    n_extra = 2  # current_solve_period + periods_included

    format_periodic_sheet(ws, n_entity_cols, n_extra)
    add_navigate_link(ws)
    auto_column_width(ws)


def write_nested_periodic_sheet_v2(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> None:
    """Write a nested-periodic-layout sheet in v2 self-describing format.

    Layout (solve_period_period):
        Row 1: navigate | | | | description | data type | ...
        Row 2: | | | | data type | string/float (2d-map) | ...
        Row 3: alternative | entity: solve | index: current_solve_period | index: periods_included | parameter | param1 | ...
        Row 4+: data...
    """
    # Only include params that actually have nested Map values
    nested_params: list[str] = []
    for pname in spec.parameter_names:
        for (cls, _byname, p, _alt), value in db_contents.parameter_values.items():
            if cls in spec.entity_classes and p == pname and _is_map(value):
                if any(_is_map(mv) for mv in value.values):
                    nested_params.append(pname)
                    break

    if not nested_params:
        nested_params = list(spec.parameter_names)

    # Build left-side columns
    left_cols: list[str] = ["alternative"]
    entity_label = _build_entity_def_label(spec)
    left_cols.append(entity_label)
    left_cols.append("index: current_solve_period")
    left_cols.append("index: periods_included")

    def_col = len(left_cols) + 1  # 1-based

    # Right-side columns
    right_cols: list[str] = ["parameter"]
    right_cols.extend(nested_params)

    def_row = _write_metadata_rows(ws, def_col, [
        (_param_description(spec, db_contents, pname),
         _get_param_data_type(pname, spec.entity_classes, db_contents, layout="nested_periodic"),
         _get_param_default_string(pname, spec.entity_classes, db_contents))
        for pname in nested_params
    ])
    data_start_row = def_row + 1

    # --- Definition row ---
    for col_idx, label in enumerate(left_cols, start=1):
        ws.cell(row=def_row, column=col_idx, value=label)
    for col_idx, label in enumerate(right_cols, start=def_col):
        ws.cell(row=def_row, column=col_idx, value=label)

    # --- Collect data rows ---
    data_rows: list[list[Any]] = []

    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])

        for entity in entities:
            entity_byname = entity["entity_byname"]
            alts = _find_alternatives_for_entity(
                entity_class, entity_byname, spec, db_contents
            )

            for alt in alts:
                nested_data: dict[str, Map] = {}
                for pname in nested_params:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)
                    if value is not None and _is_map(value):
                        if any(_is_map(mv) for mv in value.values):
                            nested_data[pname] = value

                if not nested_data:
                    continue

                row_combos: set[tuple[str, str]] = set()
                for pname, outer_map in nested_data.items():
                    for oi, inner_val in zip(outer_map.indexes, outer_map.values):
                        outer_str = str(_to_native(oi))
                        if _is_map(inner_val):
                            for ii in inner_val.indexes:
                                inner_str = str(_to_native(ii))
                                row_combos.add((outer_str, inner_str))

                for outer_idx, inner_idx in sorted(row_combos):
                    row: list[Any] = [alt]
                    for elem in entity_byname:
                        row.append(str(_to_native(elem)))
                    row.append(outer_idx)
                    row.append(inner_idx)
                    row.append(None)  # def column

                    for pname in nested_params:
                        outer_map = nested_data.get(pname)
                        if outer_map is not None:
                            found = False
                            for oi, inner_val in zip(outer_map.indexes, outer_map.values):
                                if str(_to_native(oi)) == outer_idx and _is_map(inner_val):
                                    for ii, iv in zip(inner_val.indexes, inner_val.values):
                                        if str(_to_native(ii)) == inner_idx:
                                            row.append(_to_native(iv))
                                            found = True
                                            break
                                    break
                            if not found:
                                row.append(None)
                        else:
                            row.append(None)

                    data_rows.append(row)

    data_rows.sort(key=lambda r: tuple(str(v) if v is not None else "" for v in r))

    # --- Write data rows ---
    for row_idx, row_data in enumerate(data_rows, start=data_start_row):
        for col_idx, value in enumerate(row_data, start=1):
            if value is not None:
                ws.cell(row=row_idx, column=col_idx, value=value)

    # --- Reference section ---
    last_data_col = def_col + len(right_cols) - 1
    _write_param_reference(
        ws, last_data_col + 1, spec, db_contents, header_row=def_row,
        n_data_rows=len(data_rows), layout="nested_periodic",
        shown_params=nested_params,
    )

    # --- Formatting ---
    n_entity_cols = len(spec.entity_columns)
    index_col_positions = {3, 4}  # current_solve_period and periods_included
    last_data_col_nested = def_col + len(right_cols) - 1
    format_constant_sheet_v2(
        ws, n_entity_cols, 2, def_col, index_col_positions,
        last_data_col_nested, def_row=def_row,
    )
    add_navigate_link(ws)
    finish_standard_sheet(
        ws, def_row=def_row, def_col=def_col, last_data_col=last_data_col_nested,
        notes=_param_notes(spec, db_contents, {def_col + 1 + i: p for i, p in enumerate(nested_params)}),
    )


_time_structure_classes: set[str] = set()


def _periodic_index_names(
    spec: SheetSpec, db_contents: DatabaseContents,
) -> tuple[str, dict[str, str] | None]:
    """The index column label of a periodic v2 sheet and, when its parameters' index names differ, each one's.

    Each parameter's name is the most common :func:`_index_name_of` over its values on this sheet (1-level Maps
    that are not time series, unless the class defines the time structure, and Arrays).
    """
    params = set(spec.parameter_names)
    counts: dict[str, dict[str, int]] = {}
    for (cls, _byname, pname, _alt), value in db_contents.parameter_values.items():
        if cls not in spec.entity_classes or pname not in params:
            continue
        if _is_map(value):
            if any(_is_map(v) for v in value.values):
                continue  # nested Map -> nested-periodic sheet
            if _is_time_indexed_map(value) and cls not in _time_structure_classes:
                continue  # time series -> _t sheet
        elif not _is_array(value):
            continue
        name = index_name_of(value, cls, pname, "periodic")
        per_param = counts.setdefault(pname, {})
        per_param[name] = per_param.get(name, 0) + 1
    names = {p: max(c, key=lambda n: (c[n], n)) for p, c in counts.items()}
    if not names:
        names = {p: index_name_of(None, spec.entity_classes[0], p, "periodic") for p in spec.parameter_names}
        label, _mixed = sheet_index_names(names)
        return label or layout_index_name("periodic"), None
    return sheet_index_names(names)


# ---------------------------------------------------------------------------
# v2 Periodic sheet
# ---------------------------------------------------------------------------


def write_periodic_sheet_v2(
    ws: Worksheet,
    spec: SheetSpec,
    db_contents: DatabaseContents,
) -> list[str]:
    """Write a periodic-layout sheet in the v2 self-describing format.

    Returns the parameters whose column holds no value on the sheet.

    Layout:
        Row 1: navigate | | | description | param descriptions...
        Row 2: | | | data type | float...
        Row 3: alternative | entity: X | [filter:] index: period | parameter | param names...
        Row 4+: data
    """
    # Determine index column name
    index_col_name, param_index_names = _periodic_index_names(spec, db_contents)

    n_entity_cols = len(spec.entity_columns)
    n_dims = n_entity_cols

    # Build left-side columns for row 3
    left_cols: list[str] = ["alternative"]
    entity_label = _build_entity_def_label(spec)
    left_cols.append(entity_label)

    # For multi-dim, add ALL individual dim name columns after entity label
    if n_dims > 1:
        for dim_name in spec.entity_columns:
            left_cols.append(dim_name)

    # Direction/filter column
    filter_label = _build_filter_label(spec)
    if filter_label:
        left_cols.append(filter_label)

    # Index column (period)
    left_cols.append(f"index: {index_col_name}")
    index_col_pos = len(left_cols)  # 1-based

    def_col = len(left_cols) + 1

    # Right-side columns
    right_cols: list[str] = ["parameter"]
    right_cols.extend(spec.parameter_names)

    ws.cell(row=1, column=1, value="navigate")
    def_row = _write_metadata_rows(ws, def_col, [
        (_param_description(spec, db_contents, pname),
         _get_param_data_type(pname, spec.entity_classes, db_contents, layout="periodic"),
         _get_param_default_string(pname, spec.entity_classes, db_contents))
        for pname in spec.parameter_names
    ], index_names=[param_index_names.get(p) for p in spec.parameter_names] if param_index_names else None)
    data_start_row = def_row + 1

    # --- Definition row ---
    for col_idx, label in enumerate(left_cols, start=1):
        ws.cell(row=def_row, column=col_idx, value=label)
    for col_idx, label in enumerate(right_cols, start=def_col):
        ws.cell(row=def_row, column=col_idx, value=label)

    # --- Map column positions ---
    col_alt = 1

    if n_dims <= 1:
        entity_data_cols = [2]
        next_col = 3
    else:
        entity_data_cols = list(range(3, 3 + n_dims))
        next_col = 3 + n_dims

    filter_data_col: int | None = None
    if filter_label:
        filter_data_col = next_col
        next_col += 1

    index_data_col = next_col
    next_col += 1

    assert next_col == def_col, f"Column mismatch: expected def_col={def_col}, got {next_col}"

    param_data_start = def_col + 1
    param_col_map: dict[str, int] = {}
    for i, pname in enumerate(spec.parameter_names):
        param_col_map[pname] = param_data_start + i

    # --- Collect data rows ---
    data_rows: list[list[tuple[int, Any]]] = []

    for entity_class in spec.entity_classes:
        entities = db_contents.entities.get(entity_class, [])
        direction = _get_direction(entity_class, spec)

        for entity in entities:
            entity_byname = entity["entity_byname"]
            alts = _find_alternatives_for_entity(
                entity_class, entity_byname, spec, db_contents
            )

            for alt in alts:
                all_indexes: set[str] = set()
                param_maps: dict[str, Map] = {}
                param_arrays: dict[str, list[str]] = {}
                param_scalars: dict[str, Any] = {}
                empty_collections: list[str] = []

                for pname in spec.parameter_names:
                    key = (entity_class, entity_byname, pname, alt)
                    value = db_contents.parameter_values.get(key)
                    if value is None:
                        continue
                    if _is_map(value):
                        is_nested = any(_is_map(mv) for mv in value.values)
                        if is_nested:
                            continue
                        # Skip time-indexed maps on periodic sheets — unless
                        # the entity class defines time structure itself
                        if _is_time_indexed_map(value) and entity_class not in _time_structure_classes:
                            continue
                        if not value.indexes:
                            # Empty Map carries no rows in the positional
                            # layout — record it for the sentinel row below
                            # so the empty value survives the round-trip
                            # instead of vanishing into "no value".
                            empty_collections.append(pname)
                            continue
                        param_maps[pname] = value
                        for idx in value.indexes:
                            all_indexes.add(str(_to_native(idx)))
                    elif _is_array(value):
                        period_names = [str(_to_native(v)) for v in value.values]
                        if not period_names:
                            # Empty Array — same problem as the empty Map: a
                            # positional array of zero elements emits no rows
                            # and is indistinguishable from an absent value
                            # unless we mark it explicitly.  An absent value
                            # inherits the lower-ranked alternative; an empty
                            # override (e.g. solve.contains_solves = []) must
                            # NOT, so the distinction is load-bearing.
                            empty_collections.append(pname)
                            continue
                        param_arrays[pname] = period_names
                    elif _is_scalar(value):
                        # Scalar values on a periodic-layout sheet — captured
                        # so the entity-alt still produces an export row even
                        # when no Map/Array index is present.  Necessary for
                        # split-params sheets like 'solve' that mix scalars
                        # (solve_mode, solver, ...) with 1d-map params
                        # (solver_arguments).
                        #
                        # BUT skip params that also live on a sibling constant
                        # sheet (e.g. node.existing on node_c + node_p): the
                        # constant writer already emits the scalar there, so a
                        # scalar-only row here would duplicate the value and
                        # collide on import round-trip.
                        if pname in spec.scalar_params_on_constant_sibling:
                            continue
                        param_scalars[pname] = _to_native(value)

                # If no Map indexes but we have Array values, use the array
                # values as indexes (they contain period names)
                if not all_indexes and param_arrays:
                    for arr_vals in param_arrays.values():
                        all_indexes.update(arr_vals)

                # Build dict lookups from Maps for O(1) access (avoids O(n²))
                param_map_dicts: dict[str, dict[str, Any]] = {}
                for pname, m in param_maps.items():
                    param_map_dicts[pname] = {
                        str(_to_native(mi)): _to_native(mv)
                        for mi, mv in zip(m.indexes, m.values)
                    }

                def _build_left_cells(idx_val: str | None) -> list[tuple[int, Any]]:
                    cells: list[tuple[int, Any]] = [(col_alt, alt)]
                    for i, col in enumerate(entity_data_cols):
                        if i < len(entity_byname):
                            cells.append((col, str(_to_native(entity_byname[i]))))
                    if filter_data_col is not None and direction is not None:
                        cells.append((filter_data_col, direction))
                    if idx_val is not None and idx_val != "":
                        cells.append((index_data_col, idx_val))
                    return cells

                for idx_val in sorted(all_indexes):
                    cells = _build_left_cells(idx_val)

                    for pname in spec.parameter_names:
                        md = param_map_dicts.get(pname)
                        if md is not None:
                            val = md.get(idx_val)
                            if val is not None:
                                cells.append((param_col_map[pname], val))
                        elif pname in param_arrays:
                            if idx_val in param_arrays[pname]:
                                # Round-trip preservation: emit the period
                                # name as the cell value (not "TRUE") so the
                                # importer reconstructs a Map<period,period>.
                                # The engine reads Array values via
                                # ``param_value.values`` and treats each
                                # value as a period token (see
                                # ``_solve_config.periods_to_tuples``); using
                                # the period name keeps that contract intact
                                # even though the type morphs Array→Map on
                                # round-trip.  Axis-enum vocab is built from
                                # *both* map keys and array values
                                # (``_build_period_vocab``), so the period
                                # token survives in either representation.
                                cells.append((param_col_map[pname], idx_val))

                    data_rows.append(cells)

                # Emit a scalar-only row when the entity-alt has scalar
                # parameter values that no period-indexed row carries.
                # Without this, periodic sheets that bundle scalar params
                # (e.g. the split-params 'solve' sheet's solve_mode/solver/
                # contains_solves) silently drop those values on entities
                # that never set the periodic params.
                if param_scalars:
                    cells = _build_left_cells(None)
                    for pname, val in param_scalars.items():
                        cells.append((param_col_map[pname], val))
                    data_rows.append(cells)

                # Emit a sentinel row for empty Array/Map parameter values.
                # The index cell carries EMPTY_COLLECTION_SENTINEL so the
                # importer can rebuild a zero-length collection (see
                # write_self_describing_to_db._group_map_records); the
                # data-type row already distinguishes Array from Map.
                if empty_collections:
                    cells = _build_left_cells(EMPTY_COLLECTION_SENTINEL)
                    for pname in empty_collections:
                        cells.append((param_col_map[pname], EMPTY_COLLECTION_SENTINEL))
                    data_rows.append(cells)

    # --- Sort rows ---
    data_rows.sort(key=lambda r: tuple(
        str(v) if v is not None else "" for _, v in r
    ))

    # --- Write data rows ---
    for row_idx, row_cells in enumerate(data_rows, start=data_start_row):
        for col, value in row_cells:
            if value is not None:
                ws.cell(row=row_idx, column=col, value=value)

    # --- Write parameter reference section ---
    last_data_col = def_col + len(right_cols) - 1
    _write_param_reference(
        ws, last_data_col + 1, spec, db_contents, header_row=def_row,
        n_data_rows=len(data_rows), layout="periodic",
        shown_params=list(spec.parameter_names) + list(spec.omitted_params),
    )

    # --- Formatting ---
    n_extra = (
        (1 if filter_label else 0)
        + 1  # index column
    )
    format_periodic_sheet_v2(
        ws, n_entity_cols, n_extra, def_col, {index_col_pos},
        last_data_col, def_row=def_row,
    )
    add_navigate_link(ws)
    label_only_cols = {2} if n_dims > 1 else set()
    if filter_label:
        label_only_cols.add(index_col_pos - 1)
    finish_standard_sheet(
        ws, def_row=def_row, def_col=def_col, last_data_col=last_data_col,
        notes=_param_notes(spec, db_contents,
                           {def_col + 1 + i: p for i, p in enumerate(spec.parameter_names)}),
        label_only_cols=label_only_cols,
    )
    _outline_parameter_groups(ws, spec, db_contents,
                              {def_col + 1 + i: p for i, p in enumerate(spec.parameter_names)}, def_row)

    # --- Lock metadata ---
    _lock_metadata_cells(
        ws,
        meta_rows=def_row,
        meta_cols=def_col,
        data_start_row=data_start_row,
        data_start_col=1,
    )
    return _params_without_values(data_rows, param_col_map)
