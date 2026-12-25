"""The periodic and nested-periodic sheets, with their index column names and the time
structure classes the export sets (``_time_structure_classes``).

Part of :mod:`flextool.export_to_tabular.excel_writer` (see the package docstring)."""

from __future__ import annotations

from typing import Any

from openpyxl.worksheet.worksheet import Worksheet

from spinedb_api import Map

from flextool.export_to_tabular.db_reader import DatabaseContents, has_uniform_depth

from flextool.export_to_tabular.formatting import (
    add_navigate_link,
    format_constant_sheet_v2,
    format_periodic_sheet_v2,
    finish_standard_sheet,
)
from flextool.export_to_tabular.index_names import (
    index_name_of,
    layout_index_name,
    sheet_index_names,
)
from flextool.export_to_tabular.sheet_config import SheetSpec
from flextool.process_inputs.read_self_describing_excel import ENTITY_DESCRIPTION, ENTITY_EXISTENCE
from flextool.export_to_tabular.excel_writer._common import (
    _find_alternatives_for_entity,
    _get_direction,
    _index_texts,
    _is_array,
    _is_map,
    _is_scalar,
    _is_time_indexed_map,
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
    _outline_parameter_groups,
    _param_description,
    _param_notes,
    _params_without_values,
    _write_metadata_rows,
    _write_param_reference,
)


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
                            if has_uniform_depth(value, 2):
                                db_contents.written_values.add(key)

                if not nested_data:
                    continue

                # Each value's (outer, inner) index pairs and leaves in its own order; the rows keep every
                # value's order (merge_orders), a value that cannot share them gets rows of its own.
                pairs: list[tuple[str, list[tuple[str, str]], list[Any]]] = []
                for pname, outer_map in nested_data.items():
                    keys: list[tuple[str, str]] = []
                    leaves: list[Any] = []
                    for oi, inner_val in zip(outer_map.indexes, outer_map.values):
                        if _is_map(inner_val):
                            outer_str = str(_to_native(oi))
                            keys.extend((outer_str, inner) for inner in _index_texts(inner_val.indexes))
                            leaves.extend(_leaf(iv) for iv in inner_val.values)
                    pairs.append((pname, keys, leaves))
                order, apart = merge_orders([keys for _pname, keys, _leaves in pairs])
                left = [alt, *(str(_to_native(elem)) for elem in entity_byname)]
                shared = {pname: dict(zip(keys, leaves))
                          for n, (pname, keys, leaves) in enumerate(pairs) if n not in apart}
                for outer_idx, inner_idx in order:
                    data_rows.append([*left, outer_idx, inner_idx, None,
                                      *(shared.get(pname, {}).get((outer_idx, inner_idx)) for pname in nested_params)])
                for n in apart:
                    pname, keys, leaves = pairs[n]
                    for (outer_idx, inner_idx), leaf in zip(keys, leaves):
                        data_rows.append([*left, outer_idx, inner_idx, None,
                                          *(leaf if p == pname else None for p in nested_params)])

    # Sorted by alternative and entity (stable: an entity-alternative's rows keep their order)
    n_left = 1 + len(spec.entity_columns)
    data_rows.sort(key=lambda r: tuple(str(v) for v in r[:n_left]))

    # --- Write data rows ---
    for row_idx, row_data in enumerate(data_rows, start=data_start_row):
        for col_idx, value in enumerate(row_data, start=1):
            if value is not None:
                ws.cell(row=row_idx, column=col_idx, value=value)

    # --- Reference section ---
    last_data_col = def_col + len(right_cols) - 1
    _write_param_reference(
        ws, last_data_col + 1, spec, db_contents, header_row=def_row,
        layout="nested_periodic",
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

    # Right-side columns: the entity existence and description columns when the class has no constant sheet
    right_cols: list[str] = ["parameter"]
    entity_cols = [ENTITY_EXISTENCE, ENTITY_DESCRIPTION] if spec.has_entity_alternative else []
    right_cols.extend(entity_cols)
    right_cols.extend(spec.parameter_names)

    ws.cell(row=1, column=1, value="navigate")
    def_row = _write_metadata_rows(ws, def_col, (ENTITY_COLUMNS_METADATA if entity_cols else []) + [
        (_param_description(spec, db_contents, pname),
         _get_param_data_type(pname, spec.entity_classes, db_contents, layout="periodic"),
         _get_param_default_string(pname, spec.entity_classes, db_contents))
        for pname in spec.parameter_names
    ], index_names=[None] * len(entity_cols) + [param_index_names.get(p) for p in spec.parameter_names]
       if param_index_names else None)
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

    ea_data_col = def_col + 1 if entity_cols else None
    param_data_start = def_col + 1 + len(entity_cols)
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
            first_row = len(data_rows)

            for alt in alts:
                # Each Map's and Array's index texts and cells, in the value's own order; the scalars and the
                # markers of null and empty values (on their home sheet) go on a row without an index.
                indexed: list[tuple[str, list[str], list[Any]]] = []
                unindexed: list[tuple[int, Any]] = []

                for pname in spec.parameter_names:
                    key = (entity_class, entity_byname, pname, alt)
                    marker = home_marker(spec, db_contents, key)
                    if marker is not None:
                        unindexed.append((param_col_map[pname], marker))
                        continue
                    value = db_contents.parameter_values.get(key)
                    if value is None:
                        continue
                    if _is_map(value):
                        if not len(value.indexes) or any(_is_map(mv) for mv in value.values):
                            continue  # an empty Map is written on its home sheet, a nested one on solve_period_period
                        # Skip time-indexed maps on periodic sheets — unless
                        # the entity class defines time structure itself
                        if _is_time_indexed_map(value) and entity_class not in _time_structure_classes:
                            continue
                        indexed.append((pname, _index_texts(value.indexes), [_leaf(v) for v in value.values]))
                        db_contents.written_values.add(key)
                    elif _is_array(value):
                        # One row per element: the element in the index cell and in the value cell, which the
                        # importer rebuilds into the Array in row order.
                        elements = _index_texts(value.values)
                        if elements:
                            indexed.append((pname, elements, elements))
                            db_contents.written_values.add(key)
                    elif _is_scalar(value):
                        # A scalar on a periodic sheet (the 'solve' sheet mixes solve_mode, solver, ... with the
                        # map solver_arguments) — unless the parameter's scalars are on a sibling constant sheet
                        # (node.existing on node_c and node_p), which writes them.
                        if pname in spec.scalar_params_on_constant_sibling:
                            continue
                        unindexed.append((param_col_map[pname], _to_native(value)))
                        db_contents.written_values.add(key)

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

                if ea_data_col is not None:
                    active = db_contents.entity_alternatives.get((entity_class, entity_byname, alt))
                    if active is not None:
                        unindexed.insert(0, (ea_data_col, "TRUE" if active else "FALSE"))
                if unindexed:
                    data_rows.append(_build_left_cells(None) + unindexed)

                # The rows follow every value's own index order (the engine takes step, period and market-stage
                # order from it); a value whose order cannot share the rows gets rows of its own below.
                order, apart = merge_orders([texts for _pname, texts, _cells in indexed])
                shared = [(param_col_map[pname], dict(zip(texts, cells)))
                          for n, (pname, texts, cells) in enumerate(indexed) if n not in apart]
                for idx_val in order:
                    cells = _build_left_cells(idx_val)
                    for col, by_index in shared:
                        if idx_val in by_index:
                            cells.append((col, by_index[idx_val]))
                    data_rows.append(cells)
                for n in apart:
                    pname, texts, values = indexed[n]
                    for idx_val, value in zip(texts, values):
                        data_rows.append(_build_left_cells(idx_val) + [(param_col_map[pname], value)])

            if ea_data_col is not None:
                if len(data_rows) == first_row:
                    # The existence sheet has a row for every entity, so that one without values (or with its
                    # description only) survives.
                    data_rows.append([(col_alt, alts[0]),
                                      *((col, str(_to_native(e))) for col, e in zip(entity_data_cols, entity_byname))])
                add_entity_description(data_rows, first_row, ea_data_col + 1, entity)

    # --- Sort rows by alternative and entity (stable: an entity-alternative's rows keep their order) ---
    data_rows.sort(key=lambda r: tuple(str(v) for col, v in r if col < index_data_col))

    # --- Write data rows ---
    for row_idx, row_cells in enumerate(data_rows, start=data_start_row):
        for col, value in row_cells:
            if value is not None:
                ws.cell(row=row_idx, column=col, value=value)

    # --- Write parameter reference section ---
    last_data_col = def_col + len(right_cols) - 1
    _write_param_reference(
        ws, last_data_col + 1, spec, db_contents, header_row=def_row,
        layout="periodic",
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
        notes=_param_notes(spec, db_contents, {c: p for p, c in param_col_map.items()}),
        label_only_cols=label_only_cols,
    )
    _outline_parameter_groups(ws, spec, db_contents, {c: p for p, c in param_col_map.items()}, def_row)
    if ea_data_col is not None:  # the TRUE / FALSE dropdown of the entity existence column
        _add_data_validation(ws, [], def_col, len(entity_cols), spec, db_contents,
                             max_data_rows=max(len(data_rows), 1) + 3, data_start_row=data_start_row)

    return _params_without_values(data_rows, param_col_map)
