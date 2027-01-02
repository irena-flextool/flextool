"""The reader of FlexTool 3.x workbooks and CSV folders, driven by the specification ``import_old_excel_input.json``.

A sheet is read as a table (rows of cells, :data:`~flextool.process_inputs.cell_workbook.Table`), brought to the layout of
the current template (:meth:`TabularReader.normalize_layout`), and each mapping of the specification takes entities,
parameter values and scenarios out of it (:mod:`flextool.process_inputs.sheet_mapping`).
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from spinedb_api import Array, Map, SpineDBAPIError, from_database, to_database
from spinedb_api.parameter_value import IndexedValue

from flextool.common_utils.natural_order import ascends, natural_key, time_order
from flextool.process_inputs.cell_workbook import Row, Table, TableWorkbook, as_table
from flextool.process_inputs.sheet_mapping import AS_READ, OTHER_COLUMNS, Extracted, extract

# Backward-compatible remapping for parameter *names* that older
# specification-format Excel sheets still carry in their header row but that
# later schema versions renamed.  The import always targets a v25-or-later
# schema, so these legacy names would otherwise fail to match a parameter
# definition and the values would be silently dropped.
# Legacy parameter names from older specification-format Excel headers that
# later versions renamed.  Each old name below no longer exists in any
# supported schema, so the mapping is unambiguous and only ever affects old
# files.  The schema-v25 ``update_timestructure`` rename:
#   period_timeblockSet -> period_timeset    (solve)
#   block_duration      -> timeset_duration  (timeset)
# Earlier Excel-template renames (changelog v16 / v19), required to import
# down to changelog v12:
#   has_state     -> has_storage            (node, Excel changelog v16)
#   variable_cost -> other_operational_cost (unit/connection flows, v19)
# ``can_provide`` (Excel changelog v14) was renamed to ``is_active``, which is
# NOT a stored parameter in the modern schema — spinedb_api collapses
# ``is_active`` into ``entity_alternative.active``.  We remap can_provide ->
# is_active here, and ``_add_parameters`` intercepts ``is_active`` and writes
# an ``entity_alternative`` row directly (the import schema has no is_active
# definition, so it can't be stored as a parameter).
# The group_c columns of the FlexTool 3.17+ template (never in a database schema):
#   invest_max_cumulative -> cumulative_max_capacity (group)
#   invest_min_cumulative -> cumulative_min_capacity (group)
_PARAMETER_NAME_REMAP: dict[str, str] = {
    "period_timeblockSet": "period_timeset",
    "block_duration": "timeset_duration",
    "has_state": "has_storage",
    "variable_cost": "other_operational_cost",
    "can_provide": "is_active",
    "invest_max_cumulative": "cumulative_max_capacity",
    "invest_min_cumulative": "cumulative_min_capacity",
}

# Older specification-format Excels name the time-structure sheets with the
# pre-v25 "timeblockSet" convention, while the import spec tables use the
# post-v25 "timeset" names.  For these two the sheet layouts are identical
# (the spec mappings hardcode the new entity classes / parameter names), so
# when the expected sheet is missing we fall back to the legacy sheet name.
# Without this the timeline/timeset structure is silently dropped and the
# solve fails with "Failed to map timeset to timeline".
#
# The third legacy sheet, ``timeblockSet_timeline`` (the timeset->timeline
# link), has a *different* layout from the modern ``timeset_timeline`` sheet,
# so it is handled separately by ``_import_legacy_timeset_timeline`` in
# write_to_input_db.py rather than aliased here.
_SHEET_NAME_ALIASES: dict[str, list[str]] = {
    "timeset_blocks": ["timeblockSet"],
    "timeline": ["timeline_t"],
}

# Sheets of a specification workbook that carry no model data (the importer
# never reads them, and their contents are not a loss).  Any other sheet that
# no import table covers is reported, so obsolete sheets are never dropped
# silently.
_NON_DATA_SHEETS: frozenset[str] = frozenset({"navigate", "version"})

# Header names that older template vintages used for a column the current
# template (the ``layout`` recorded in the specification) names differently.
# The importer locates every column by its header, so a renamed header must
# resolve to the current name; parameter renames in ``_PARAMETER_NAME_REMAP``
# resolve the same way.
#   is_active / can_provide -> the entity-alternative activity column, which
#       the changelog-v24 template heads 'Entity Alternative'
#   timeblockSet            -> timeset (sheet timeblockSet, pre-v25)
#   is_realized             -> realize_dispatch (solve_period)
#   realize_invests         -> realized_invest_periods (solve_period)
#   fix_storage             -> fix_storage_periods (solve_period)
#   contains_solve          -> contains_solves (solve_sequence)
_HEADER_ALIASES: dict[str, str] = {
    "is_active": "Entity Alternative",
    "can_provide": "Entity Alternative",
    "timeblockSet": "timeset",
    "is_realized": "realize_dispatch",
    "realize_invests": "realized_invest_periods",
    "fix_storage": "fix_storage_periods",
    "contains_solve": "contains_solves",
}

# Parameter-specific remapping of legacy *values* (a global remap would also
# rewrite an entity or alternative that happens to carry the same name).
# Older templates named the solve modes by what they did; the schema knows
# only how the solve is sequenced.  The FlexTool 3.17-3.19 model read a group's
# cumulative capacity limits with the invest_method 'invest_cumulative' (never in
# the value list), the same limits later versions read with 'cumulative_limits'.
_PARAMETER_VALUE_REMAP: dict[str, dict[str, str]] = {
    "solve_mode": {
        "invest": "single_solve",
        "dispatch_single": "single_solve",
        "dispatch_rolling": "rolling_window",
    },
    "invest_method": {
        "invest_cumulative": "cumulative_limits",
    },
}

# Period-map parameters for which a period without a value means "no lower
# bound", so filling it with 0 is exactly equivalent: invested, retired and
# cumulative capacity are never negative.  Other period maps are not filled
# (their blank periods are reported instead).
_ZERO_FILL_PERIOD_PARAMETERS: frozenset[str] = frozenset({
    "invest_min_period",
    "retire_min_period",
    "cumulative_min_capacity",
})

_ACTIVE_TRUE = frozenset({"yes", "true", "1", "1.0"})
_ACTIVE_FALSE = frozenset({"no", "false", "0", "0.0", ""})


def _parse_activity(value: Any) -> Optional[bool]:
    """Read an entity-alternative activity cell; ``None`` if it is not a yes/no value."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in _ACTIVE_TRUE:
        return True
    if text in _ACTIVE_FALSE:
        return False
    return None


def _remap_value(value: Any, parameter_name: str) -> Any:
    """The current name of a parameter value given under an old one, any other value as it is."""
    if isinstance(value, str):
        return _PARAMETER_VALUE_REMAP.get(parameter_name, {}).get(value, value)
    return value


def _header_text(cell: Any) -> Optional[str]:
    """A header cell as stripped text, or ``None`` for an empty cell."""
    return None if cell is None else str(cell).strip() or None


def _split_cells(cells: List[str]) -> List[str]:
    """What looks like one cell that an unquoted comma split in two: a decimal comma (``5,5``), a name with a comma and a
    space."""
    return [f"{first},{second}" for first, second in pairwise(cells)
            if (re.fullmatch(r"\s*[+-]?[0-9]+", first) and re.fullmatch(r"[0-9]+\s*", second))
            or (first.strip() and second.strip() and second[0] == " ")]


def _step_back(steps: List[Any]) -> Optional[Tuple[str, str]]:
    """The first two neighbours of *steps* in descending order, when the steps differ by their numbers only (``t0002``,
    ``t0001``); names of other kinds have no order of their own."""
    if len({re.sub(r"[0-9]+", "0", str(step)) for step in steps}) != 1 or ascends(list(map(str, steps))):
        return None
    return next(((str(a), str(b)) for a, b in pairwise(steps) if natural_key(str(b)) < natural_key(str(a))), None)


def _out_of_time_order(periods: List[Any]) -> Optional[List[int]]:
    """The places of the *periods* of a sheet in the order of time, when that is not the order of the sheet."""
    names = list(map(str, periods))
    return None if ascends(names, decimals_only=True) else time_order(names)


class TabularReader:
    """Reads CSV, Excel (.xlsx), or ODS (.ods) files using specification mappings.

    This class handles:
    - Loading and parsing specification files
    - Reading tables from CSV, Excel, and ODS files
    - Bringing them to the layout of the specification
    - Writing what the mappings take out of them to the database
    """

    def __init__(self, spec_file_path: str):
        """Initialize the TabularReader with a specification file.

        Args:
            spec_file_path: Path to the JSON specification file
        """
        self.spec_file_path = Path(spec_file_path)
        self.specifications = self._load_specifications()
        self.handler = logging.StreamHandler()
        self.logger = logging.getLogger(__name__)
        self.logger.addHandler(self.handler)
        self.alternatives_added = set()
        self.entities_added = {}
        self.entity_alternatives_added = {}
        # Problems met while importing: ``errors`` are values or mappings that
        # could not be imported, ``warnings`` are things imported in a way the
        # user should check (unknown columns, blank periods, ...).
        self.error_count = 0
        self.warning_count = 0
        # Periods of the model (solve_period sheet), used to complete sparse
        # period maps.  Set by the caller before the period sheets are read.
        self.model_periods: list = []
        # Every key of a period-indexed map written, in order of first
        # appearance (for model.periods_available, see write_to_input_db).
        self.period_keys_seen: Dict[Any, None] = {}

    # ==================== Specification Methods ====================

    def _load_specifications(self) -> Dict[str, Any]:
        """Load the specification file."""
        with open(self.spec_file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def get_table_names(self) -> List[str]:
        """Get all table names defined in the specification."""
        return list(self.specifications.get("tables", {}).keys())

    def get_selected_table_names(self) -> List[str]:
        """Get only the selected table names."""
        all_tables = self.get_table_names()
        selected_tables = self.specifications.get("selected_tables", [])
        if selected_tables:
            return [t for t in all_tables if t in selected_tables]
        return all_tables

    def get_table_mappings(self, table_name: str) -> Optional[Dict[str, Any]]:
        """Get specification for a specific table (CSV file or Excel sheet)."""
        # Normalize table name (remove .csv extension if present)
        table_key = table_name.replace('.csv', '').lower()
        table_mappings = self.specifications.get("tables", {}).get(table_key, {}).get("mappings", {})
        return table_mappings

    def get_table_options(self, table_name: str) -> Dict[str, Any]:
        """Get table options for a table."""
        table_key = table_name.replace('.csv', '').lower()
        table_options = self.specifications.get("tables", {}).get(table_key, {}).get("options", {})
        return table_options

    def get_table_column_types(self, table_name: str) -> Dict[str, str]:
        """Get column type specifications for a table."""
        table_key = table_name.replace('.csv', '').lower()
        table_column_types = self.specifications.get("tables", {}).get(table_key, {}).get("column_types", {})
        return table_column_types

    def get_table_layout(self, table_name: str) -> Dict[str, Any]:
        """The header layout of a table in the current template (may be empty).

        ``{"header_row": r, "columns": [...]}`` names the columns of a sheet
        whose header row is ``r``; ``{"label_column": c, "rows": [...]}`` names
        the leading header rows of a sheet whose row labels are in column ``c``
        (the time-series sheets).  The positions in the mappings and in
        ``column_types`` refer to this layout.
        """
        table_key = table_name.replace('.csv', '').lower()
        return self.specifications.get("tables", {}).get(table_key, {}).get("layout", {})

    def warn(self, message: str) -> None:
        """Report something the user should check; counted for the final status."""
        self.warning_count += 1
        print(f"\n  Warning: {message}", file=sys.stderr)

    def _canonical_header(self, header: Optional[str], known: set) -> Optional[str]:
        """Resolve a workbook header to the current template's name for it."""
        if header is None or header in known:
            return header
        for remap in (_HEADER_ALIASES, _PARAMETER_NAME_REMAP):
            target = remap.get(header)
            if target is not None and target in known:
                return target
        return header

    def normalize_layout(self, table: Table, table_name: str) -> Table:
        """Rearrange a sheet so that its columns (or header rows) sit where the spec expects them.

        The import mappings and ``column_types`` address columns by position
        in the current template.  Older template vintages put the same
        columns in a different order (e.g. the activity column before
        ``has_balance``), so every column is located by its header name and
        moved to its template position: a column the sheet lacks becomes an
        empty column, so the mappings reading it find no data.  Columns whose
        header the template does not know are kept after the template's
        columns (their header still names the parameter they carry) and are
        reported, as is a column with values but no header.  Header cells
        given under a legacy name are rewritten to the current name.

        Time-series sheets (``label_column`` layouts) get the same treatment
        for their leading header rows.
        """
        layout = self.get_table_layout(table_name)
        if "columns" in layout:
            return self._normalize_columns(table, table_name, layout)
        if "rows" in layout:
            return self._normalize_rows(table, table_name, layout)
        return table

    def _spec_width(self, table_name: str) -> int:
        """One past the highest column position the spec addresses for a table."""
        table_key = table_name.replace('.csv', '').lower()
        table = self.specifications.get("tables", {}).get(table_key, {})
        positions = [int(k) for k in table.get("column_types", {})]
        for mapping in table.get("mappings", {}).values():
            positions.extend(int(c) for c in mapping.get("skip_columns", []))
            for rule in mapping.get("rules", []):
                pos = rule.get("position")
                if isinstance(pos, int) and pos >= 0:
                    positions.append(pos)
        return max(positions) + 1 if positions else 0

    def _normalize_columns(self, table: Table, table_name: str, layout: Dict[str, Any]) -> Table:
        header_row = layout["header_row"]
        expected = layout["columns"]
        if len(table) <= header_row:
            return table
        known = {name for name in expected if name is not None}
        headers = [self._canonical_header(_header_text(cell), known) for cell in table[header_row]]

        first_at: Dict[str, int] = {}
        for actual, name in enumerate(headers):
            if name is not None and name not in first_at:
                first_at[name] = actual

        width = max(len(expected), self._spec_width(table_name))
        placement: List[Optional[int]] = [None] * width
        used = set()
        for pos, name in enumerate(expected):
            if name is not None and name in first_at:
                placement[pos] = first_at[name]
                used.add(first_at[name])

        data_rows = table[header_row + 1:]
        for actual, name in enumerate(headers):
            if actual in used:
                continue
            has_data = any(row[actual] is not None for row in data_rows)
            if name is None:
                if has_data:
                    self.warn(
                        f"Sheet '{table_name}', column {actual + 1} has values but no "
                        f"header in row {header_row + 1}; its values are not imported."
                    )
                continue
            if name in first_at and first_at[name] != actual:
                self.warn(
                    f"Sheet '{table_name}': column header '{name}' appears more than once; "
                    f"only its first column (column {first_at[name] + 1}) is imported."
                )
                continue
            if has_data:
                self.warn(
                    f"Sheet '{table_name}': column '{name}' is not a column of this sheet in "
                    f"the current template; its values are imported as parameter '{name}' "
                    f"(they fail if the database has no such parameter)."
                )
            placement.append(actual)

        result = [Row([None if actual is None else row[actual] for actual in placement], row.number) for row in table]
        # Header cells given under a legacy name carry the current name, so
        # the parameter they define is the current one.
        for pos, actual in enumerate(placement):
            if actual is not None and headers[actual] is not None:
                result[header_row][pos] = headers[actual]
        return result

    def _normalize_rows(self, table: Table, table_name: str, layout: Dict[str, Any]) -> Table:
        label_column = layout["label_column"]
        expected = layout["rows"]
        if not table or len(table[0]) <= label_column:
            return table
        known = set(expected)
        labels: List[Optional[str]] = []
        for row in table:
            text = _header_text(row[label_column])
            if text is None:
                break
            labels.append(self._canonical_header(text, known))

        first_at: Dict[str, int] = {}
        for actual, name in enumerate(labels):
            if name not in first_at:
                first_at[name] = actual
        for actual, name in enumerate(labels):
            if first_at[name] != actual:
                self.warn(
                    f"Sheet '{table_name}': header row '{name}' appears more than once; "
                    f"only its first row (row {first_at[name] + 1}) is used."
                )
            elif name not in known:
                self.warn(
                    f"Sheet '{table_name}': header row '{name}' (row {actual + 1}) is not a "
                    f"header row of this sheet in the current template; the row is not imported."
                )

        header_rows = []
        for name in expected:
            row = Row([None] * len(table[0]), None)
            if name in first_at:
                row = Row(table[first_at[name]], table[first_at[name]].number)
                row[label_column] = name
            header_rows.append(row)
        return header_rows + table[len(labels):]

    def is_table_selected(self, table_name: str) -> bool:
        """Check if a table is selected for processing."""
        table_key = table_name.replace('.csv', '').lower()
        selected_tables = self.specifications.get("selected_tables", [])
        if not selected_tables:
            return True  # If no selection specified, all tables are selected
        return table_key in selected_tables

    # ==================== Add to database methods ====================

    def _add_entities(self, entities, db_map, table_name, mapping_name):
        for ent_class, ent in entities:
            if None in ent:
                continue  # Skip rows with empty entity names
            key = (ent_class, ent)
            if key not in self.entities_added:
                self.entities_added[key] = {
                    'entity_class_name': ent_class,
                    'entity_byname': ent
                }
                try:
                    db_map.add_entity(entity_class_name=ent_class,
                        entity_byname=ent)
                except Exception as e:
                    self.error_count += 1
                    self.logger.warning(
                        "Could not add entity %s from class %s (table.mapping %s.%s): %s",
                        ent, ent_class, table_name, mapping_name, e,
                    )

    def _add_alternatives(self, alternatives, db_map, table_name, mapping_name):
        for alt in alternatives:
            if alt is None:
                continue
            if alt not in self.alternatives_added:
                self.alternatives_added.add(alt)
                try:
                    db_map.add_alternative(name=alt)
                except Exception as e:
                    self.error_count += 1
                    self.logger.warning(
                        "Could not add alternative %s (table.mapping %s.%s): %s",
                        alt, table_name, mapping_name, e,
                    )

    def _add_entity_alternatives(self, activities, db_map, table_name, mapping_name):
        for ent_class, ent, alt, value in activities:
            if None in ent or alt is None:
                continue
            key = (ent_class, ent, alt)
            if key not in self.entity_alternatives_added:
                self.entity_alternatives_added[key] = {
                    'entity_class_name': ent_class,
                    'entity_byname': ent,
                    'alternative': alt
                }
                # 'no' must read as inactive (``bool('no')`` is True).
                active = _parse_activity(value)
                if active is None:
                    self.warn(
                        f"Sheet '{table_name}': activity value {value!r} of {ent_class} "
                        f"{'/'.join(map(str, ent))} in "
                        f"alternative '{alt}' is not yes/no (true/false); not imported."
                    )
                    continue
                try:
                    db_map.add_entity_alternative(entity_class_name=ent_class,
                        entity_byname=ent,
                        alternative_name=alt,
                        active=active)
                except Exception as e:
                    self.error_count += 1
                    self.logger.warning(
                        "Could not add entity_alternative %s, %s from class %s (table.mapping %s.%s): %s",
                        ent, alt, ent_class, table_name, mapping_name, e,
                    )

    def _add_scenario_alternatives(self, scenario_alternatives, db_map, table_name, mapping_name):
        # First, add any missing alternatives
        self._add_alternatives([alt for _scen, alts in scenario_alternatives for alt in alts], db_map, table_name, mapping_name)
        for scen, alts in scenario_alternatives:
            for i, alt in enumerate(alts):

                try:
                    db_map.add_scenario_alternative(scenario_name=scen,
                        alternative_name=alt,
                        rank=i)
                except Exception as e:
                    self.error_count += 1
                    self.logger.warning(
                        "Could not add scenario %s - alternative %s (table.mapping %s.%s): %s",
                        scen, alt, table_name, mapping_name, e,
                    )

    def _add_parameters(self, extracted: Extracted, db_map, table_name: str, mapping_name: str) -> None:
        """Add the parameter values that a mapping took out of a sheet to the database."""
        # Make the output look nice
        if not extracted.values:
            print("*", end='')  # Mark mappings with no data
            return
        print(' ', end='')

        errors = []
        # (class, parameter, alternative) -> number of values, for the summary lines
        overrides: Dict[Tuple, int] = {}
        zero_filled: Dict[Tuple, int] = {}
        # (class, parameter, alternative) -> [(entity, missing periods)]
        sparse: Dict[Tuple, list] = {}
        without_index = 0
        # order of the periods -> the solves whose rows have another
        reordered: Dict[Tuple, list] = {}
        value_type, index_name = extracted.value_type, extracted.index_name

        # A period sheet ('_p') gives each parameter per period; a blank
        # cell leaves that period out of the map.  The periods of the
        # model (solve_period sheet) plus those listed in this sheet are
        # the periods a complete map has.
        sheet_periods: list = []
        if value_type == 'map' and index_name == 'period' and table_name.endswith('_p'):
            sheet_periods = list(dict.fromkeys(self.model_periods + extracted.index_labels))
            sheet_periods = [sheet_periods[at] for at in time_order(list(map(str, sheet_periods)))]

        for col_name, cells in extracted.values:
            if value_type == 'constant':
                raw_value = _remap_value(cells[0][1], col_name[1])

                # ``is_active`` (and the legacy ``can_provide`` that remaps to
                # it) is not a stored parameter in the modern schema: spinedb
                # collapses it into ``entity_alternative.active``.  The import
                # target has no ``is_active`` definition, so route it straight
                # to an entity_alternative row (active=yes/true -> True).
                if col_name[1] == 'is_active':
                    active = _parse_activity(raw_value)
                    if active is None:
                        errors.append(f"is_active value {raw_value!r} is not yes/no (true/false) for (class, alternative, entity): {col_name[0]}, {col_name[2]}, {col_name[3]} based on table.mapping {table_name}.{mapping_name}.")
                        continue
                    try:
                        db_map.add_or_update_entity_alternative(
                            entity_class_name=col_name[0],
                            entity_byname=col_name[3],
                            alternative_name=col_name[2],
                            active=active,
                        )
                    except Exception as e:
                        errors.append(f"Failed to set is_active (entity_alternative) for (class, alternative, entity): {col_name[0]}, {col_name[2]}, {col_name[3]} based on table.mapping {table_name}.{mapping_name}.\n    {e}")
                    continue

                self._write_parameter_value(db_map, col_name, lambda: raw_value, 'a constant',
                                            table_name, mapping_name, errors, overrides)

            elif value_type == 'array':
                values = [cell for _index, cell in cells]
                if index_name == 'period' and (order := _out_of_time_order(values)):
                    # As the maps of the same rows, below: the period arrays of a solve set the order of its periods.
                    values = [values[at] for at in order]
                self._write_parameter_value(db_map, col_name, lambda: Array(values, index_name=index_name), 'an array',
                                            table_name, mapping_name, errors, overrides)

            elif value_type == 'map':
                indexes = [index for index, _cell in cells if index is not None]
                values = [cell for index, cell in cells if index is not None]
                without_index += len(cells) - len(values)
                if not values:
                    continue
                present = dict(zip(indexes, values))
                missing = [p for p in sheet_periods if p not in present]
                if missing:
                    constant = self._existing_constant(db_map, col_name)
                    if constant is not None:
                        # Period series overrides the constant: the
                        # periods it leaves blank keep the constant.
                        fill = constant
                    elif col_name[1] in _ZERO_FILL_PERIOD_PARAMETERS:
                        # A blank lower limit is no lower limit, i.e. 0.
                        fill = 0.0
                        key = col_name[:3]
                        zero_filled[key] = zero_filled.get(key, 0) + 1
                    else:
                        fill = None
                        sparse.setdefault(col_name[:3], []).append((col_name[3], missing))
                    if fill is not None:
                        present.update(dict.fromkeys(missing, fill))
                        indexes = [p for p in sheet_periods if p in present]
                        values = [present[p] for p in indexes]
                if index_name == 'period':
                    # The model takes the order of the periods of a solve as
                    # their order in time.
                    if order := _out_of_time_order(indexes):
                        indexes, values = [indexes[at] for at in order], [values[at] for at in order]
                        if table_name == 'solve_period':
                            solves = reordered.setdefault(tuple(dict.fromkeys(indexes)), [])
                            solves.append(f"{'/'.join(map(str, col_name[3]))} (alternative {col_name[2]})")
                    self.period_keys_seen.update(dict.fromkeys(indexes))
                if index_name == 'timestep' and (steps := _step_back(indexes)):
                    self.warn(
                        f"Sheet '{table_name}': the time steps of {'/'.join(map(str, col_name[3]))} (alternative {col_name[2]}) are "
                        f"not in ascending order ({steps[0]} stands before {steps[1]}); the model takes them in the order of the sheet."
                    )
                self._write_parameter_value(db_map, col_name, lambda: Map(indexes, values, index_name=index_name), 'a map',
                                            table_name, mapping_name, errors, overrides)

        # Report errors as warnings — individual cells that can't be imported
        # should not abort the entire import
        if errors:
            self.error_count += len(errors)
            error_msg = f"\nErrors while processing sheet '{table_name}', mapping '{mapping_name}' (values not imported):\n"
            error_msg += "\n".join(f"  - {err}" for err in errors)
            print(error_msg, file=sys.stderr)
        for (cls, param, alt), count in overrides.items():
            print(f"\n  Note: sheet '{table_name}': {count} {cls} '{param}' value(s) in alternative "
                  f"'{alt}' given both as a constant and as a series; the series overrides the "
                  f"constant (periods the series leaves blank keep the constant).")
        for (cls, param, alt), count in zero_filled.items():
            print(f"\n  Note: sheet '{table_name}': {count} {cls} '{param}' map(s) in alternative "
                  f"'{alt}' leave periods blank; a blank lower limit is no limit, written as 0.")
        for periods, solves in reordered.items():
            self.warn(
                f"Sheet '{table_name}': the periods of {', '.join(dict.fromkeys(solves))} do not ascend by their "
                f"names; the model takes them in the order {', '.join(map(str, periods))}. If this is not the order in time, rename the "
                f"periods so that they ascend."
            )
        if without_index:
            self.warn(
                f"Sheet '{table_name}': {without_index} value(s) are in rows without a {index_name or 'timestep'}; "
                f"they are not imported."
            )
        for (cls, param, alt), items in sparse.items():
            detail = "; ".join(f"{'/'.join(map(str, ent))}: {', '.join(map(str, miss))}" for ent, miss in items)
            self.warn(
                f"Sheet '{table_name}': {cls} '{param}' in alternative '{alt}' has no value for "
                f"some periods (blank cells, not filled): {detail}"
            )

    def _existing_constant(self, db_map, col_name: Tuple) -> Any:
        """The constant (non-indexed) value already stored for ``col_name``, else ``None``."""
        existing = db_map.get_parameter_value_item(
            entity_class_name=col_name[0],
            parameter_definition_name=col_name[1],
            alternative_name=col_name[2],
            entity_byname=col_name[3],
        )
        if not existing:
            return None
        parsed = from_database(existing["value"], existing["type"])
        if parsed is None or isinstance(parsed, IndexedValue):
            return None
        return parsed

    def _write_parameter_value(self, db_map, col_name: Tuple, make: Callable[[], Any], kind: str,
                               table_name: str, mapping_name: str, errors: list,
                               overrides: Dict[Tuple, int]) -> None:
        """Add the parameter value that *make* gives; settle a collision with a value an earlier sheet wrote.

        The template lets a parameter be given as a constant ('_c' sheet) and
        as a period or time series ('_p' / '_t' sheet); the series overrides
        the constant, whichever is read first.  The same value written twice
        (by two mappings reading one cell) is a no-op.  Any other collision
        keeps the first value and is reported.
        """
        what = (f"{col_name[0]}, {col_name[1]}, {col_name[2]}, {col_name[3]} "
                f"based on table.mapping {table_name}.{mapping_name}")
        try:
            value, type_ = to_database(make())
        except (SpineDBAPIError, TypeError) as e:   # a date, or an array of numbers and text
            errors.append(f"The database cannot hold {kind} for (class, parameter, alternative, entity): {what}.\n    {e}")
            return
        try:
            db_map.add_parameter_value(
                entity_class_name=col_name[0],
                parameter_definition_name=col_name[1],
                alternative_name=col_name[2],
                entity_byname=col_name[3],
                value=value,
                type=type_
            )
            return
        except Exception as e:
            add_error = e
        existing = db_map.get_parameter_value_item(
            entity_class_name=col_name[0],
            parameter_definition_name=col_name[1],
            alternative_name=col_name[2],
            entity_byname=col_name[3],
        )
        if not existing:
            errors.append(f"Failed to add {kind} for (class, parameter, alternative, entity): {what}.\n    {add_error}")
            return
        if existing["type"] == type_ and existing["value"] == value:
            return
        existing_indexed = isinstance(from_database(existing["value"], existing["type"]), IndexedValue)
        new_indexed = isinstance(from_database(value, type_), IndexedValue)
        key = col_name[:3]
        if new_indexed and not existing_indexed:
            try:
                db_map.update_item("parameter_value", id=existing["id"], value=value, type=type_)
            except Exception as e:
                errors.append(f"Failed to replace the constant with {kind} for (class, parameter, alternative, entity): {what}.\n    {e}")
                return
            overrides[key] = overrides.get(key, 0) + 1
        elif existing_indexed and not new_indexed:
            overrides[key] = overrides.get(key, 0) + 1
        else:
            errors.append(
                f"Two different values for (class, parameter, alternative, entity): {what}; "
                f"the value read earlier is kept."
            )

    # ==================== Reading Methods ====================

    def read_excel_sheet(self, workbook: TableWorkbook, sheet_name: str) -> Tuple[Optional[Table], Dict[str, str]]:
        """Read the sheet of a table of the specification from an Excel/ODS workbook
        (:func:`~flextool.process_inputs.cell_workbook.open_table_workbook`).

        Returns:
            Tuple of (table, column_types)
            - table: The cells of the sheet, header rows included (``None`` when the workbook lacks the sheet)
            - column_types: Dictionary mapping column indices to types
        """
        # Check if table is selected for processing
        if not self.is_table_selected(sheet_name):
            self.logger.info(f"Skipping {sheet_name} - not in selected tables")
            return [], {}

        # Resolve the physical sheet to read.  The spec table name and the
        # sheet name are normally identical, but legacy Excels name the
        # time-structure sheets differently — fall back to a known alias.
        physical_sheet = next((name for name in (sheet_name, *_SHEET_NAME_ALIASES.get(sheet_name, ()))
                               if name in workbook.sheet_names), None)
        if physical_sheet is None:
            return None, {}

        # The column types address columns by their position in the current
        # template layout (``normalize_layout`` moves the columns there).
        # Columns the spec does not type -- e.g. columns of a header the
        # template does not know -- keep the cell types Excel gives them:
        # numbers stay numbers and text stays text.
        return workbook.table(physical_sheet), self.get_table_column_types(sheet_name)

    def read_csv_file(self, csv_file_path: str) -> Tuple[Table, Dict[str, str]]:
        """Read the CSV file of a table of the specification; returns what :meth:`read_excel_sheet` does.  Raises
        ``ValueError`` for a file with a row whose cells are shifted by a comma (:meth:`_check_width`) or with
        a quotation mark that is not closed."""
        file_path = Path(csv_file_path)
        filename = file_path.name

        # Check if table is selected for processing
        if not self.is_table_selected(filename):
            self.logger.info(f"Skipping {filename} - not in selected tables")
            return [], {}

        text = file_path.read_bytes().decode('utf-8-sig')
        # After a quotation mark that is not closed the rest of the file would be one cell.  Only a strict reader says so;
        # it also refuses what others read, so it is for files where a mark can be missing.
        reader = csv.reader(io.StringIO(text, newline=''), strict=text.count('"') % 2 == 1)
        try:
            lines = [(reader.line_num, row) for row in reader if row]
        except csv.Error as e:
            raise ValueError(f"{filename}, line {reader.line_num}: {e}. A quotation mark that is not closed is the likely "
                             "cause. The file is not imported.") from e
        self._check_width(filename, lines)
        # Every cell of a CSV file is text, so the columns that the spec does not type need a type here.
        return as_table([row for _line, row in lines], [line for line, _row in lines]), {**self.get_table_column_types(filename), OTHER_COLUMNS: AS_READ}

    def _check_width(self, filename: str, lines: List[Tuple[int, List[str]]]) -> None:
        """Refuse a file in which a row below the heading row is wider than that row and the first line: a comma without
        quotation marks (``5,5``) split a cell, and the cells after it stand in the wrong columns.  Extra cells that are all
        empty are no fault, but a shifted row can end with them too: it is refused when it has as many cells that look split.
        Any other row wider than the heading row is a warning: a comma at the end of every line but the heading, or notes
        beside the data."""
        heading = self.get_table_layout(filename).get('header_row', self.get_table_options(filename).get('row', 0))
        if len(lines) <= heading:
            return
        width = len(lines[heading][1])
        widest = max(width, len(lines[0][1]))
        shifted, wide = [], []
        for line, row in lines[heading + 1:]:
            if len(row) <= width or not any(cell.strip() for cell in row):
                continue
            if len(row) > widest and (any(cell.strip() for cell in row[width:]) or len(_split_cells(row)) >= len(row) - width):
                shifted.append((line, row))
            else:
                wide.append(line)
        if shifted:
            line, row = shifted[0]
            split = next(iter(_split_cells(row)), None)
            raise ValueError(
                f"{filename}, line {', '.join(str(line) for line, _row in shifted[:5])}{', ...' if len(shifted) > 5 else ''}: "
                f"more cells ({len(row)}) than the heading row ({width}), so the cells after the extra one would be read in the "
                f"wrong columns. The likely cause is a comma inside a cell{f' (such as {split!r})' if split else ''}: write a "
                "decimal point, or put the cell in quotation marks. The file is not imported.")
        if wide:
            self.warn(
                f"{filename}, line {', '.join(map(str, wide[:5]))}{', ...' if len(wide) > 5 else ''}: more cells than the heading "
                f"row; those beyond it are not imported. Check that no number or name has a comma in it without quotation marks: "
                f"its row would be shifted.")

    # ==================== Spine DB Processing Methods ====================

    def extract(self, table: Table, mapping: Dict[str, Any], table_options: Dict[str, Any],
                column_types: Dict[str, str], table_name: str) -> Extracted:
        """What *mapping* takes out of a table (:func:`~flextool.process_inputs.sheet_mapping.extract`); cells that should
        be numbers and are not are left out with a warning."""
        extracted = extract(table[1:] if table_options.get('header') else table, mapping, column_types)
        # Translate legacy parameter names (renamed by later migrations) so the
        # values match a parameter definition instead of being dropped.
        extracted.values = [((ent_class, _PARAMETER_NAME_REMAP.get(parameter, parameter), alternative, entity), cells)
                            for (ent_class, parameter, alternative, entity), cells in extracted.values]
        for column, cells in extracted.not_numbers[:5]:
            shown = ", ".join(f"{str(cell)!r} in row {number}" for number, cell in cells[:3])
            self.warn(
                f"Sheet '{table_name}', column '{column}': {shown}{f' and {len(cells) - 3} more' if len(cells) > 3 else ''}: "
                f"not a number; left out, the other values of the column are imported."
            )
        more = [column for column, _cells in extracted.not_numbers[5:]]
        if more:
            self.warn(f"Sheet '{table_name}': cells that are not numbers are left out in {len(more)} more column(s) too: "
                      f"{', '.join(map(repr, more[:5]))}{', ...' if len(more) > 5 else ''}.")
        return extracted
