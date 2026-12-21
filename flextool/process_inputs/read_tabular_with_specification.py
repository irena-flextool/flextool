import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
import argparse
from spinedb_api import to_database, Map, Array

# Backward-compatible value remapping for renamed parameter values.
_VALUE_REMAP: dict[str, str] = {
}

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
    if isinstance(value, np.generic):
        value = value.item()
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


def _remap_value(value: Any, parameter_name: Optional[str] = None) -> Any:
    """Return the remapped value if it is a known old name, else unchanged."""
    # numpy scalars (e.g. int64 from pandas-pivoted integer cells) are not
    # JSON-serializable; coerce to a native Python scalar before to_database.
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        value = _VALUE_REMAP.get(value, value)
        if parameter_name is not None:
            value = _PARAMETER_VALUE_REMAP.get(parameter_name, {}).get(value, value)
    return value


def _header_text(cell: Any) -> Optional[str]:
    """A header cell as stripped text, or ``None`` for an empty cell."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return None
    if cell is pd.NA or cell is pd.NaT:
        return None
    text = str(cell).strip()
    return text or None


class TabularReader:
    """Reads CSV, Excel (.xlsx), or ODS (.ods) files using specification mappings.

    This class handles:
    - Loading and parsing specification files
    - Reading data from CSV, Excel, and ODS formats
    - Applying type conversions and transformations based on specifications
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

    def get_source_type(self) -> str:
        """Get the source type from specifications (ExcelReader or DatapackageReader)."""
        return self.specifications.get("source_type", "DatapackageReader")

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

    def get_table_row_types(self, table_name: str) -> Dict[str, str]:
        """Get row type specifications for a table."""
        table_key = table_name.replace('.csv', '').lower()
        table_row_types = self.specifications.get("tables", {}).get(table_key, {}).get("row_types", {})
        return table_row_types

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
        import sys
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

    def normalize_layout(self, raw_df: pd.DataFrame, table_name: str) -> pd.DataFrame:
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
        if raw_df is None or raw_df.empty or not layout:
            return raw_df
        if "columns" in layout:
            return self._normalize_columns(raw_df, table_name, layout)
        if "rows" in layout:
            return self._normalize_rows(raw_df, table_name, layout)
        return raw_df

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

    def _normalize_columns(self, raw_df: pd.DataFrame, table_name: str,
                           layout: Dict[str, Any]) -> pd.DataFrame:
        header_row = layout["header_row"]
        expected = layout["columns"]
        if len(raw_df) <= header_row:
            return raw_df
        known = {name for name in expected if name is not None}
        headers = [self._canonical_header(_header_text(c), known)
                   for c in raw_df.iloc[header_row].tolist()]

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

        data_rows = raw_df.iloc[header_row + 1:]
        for actual, name in enumerate(headers):
            if actual in used:
                continue
            has_data = bool(data_rows.iloc[:, actual].notna().any()) if len(data_rows) else False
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

        columns = []
        for actual in placement:
            if actual is None:
                columns.append(pd.Series([np.nan] * len(raw_df), index=raw_df.index, dtype=object))
            else:
                columns.append(raw_df.iloc[:, actual])
        result = pd.concat(columns, axis=1, ignore_index=True)
        # Header cells given under a legacy name carry the current name, so
        # the parameter they define is the current one.
        for pos, actual in enumerate(placement):
            if actual is not None and headers[actual] is not None:
                result.iat[header_row, pos] = headers[actual]
        return result

    def _normalize_rows(self, raw_df: pd.DataFrame, table_name: str,
                        layout: Dict[str, Any]) -> pd.DataFrame:
        label_column = layout["label_column"]
        expected = layout["rows"]
        if raw_df.shape[1] <= label_column:
            return raw_df
        known = set(expected)
        labels: List[Optional[str]] = []
        for cell in raw_df.iloc[:, label_column].tolist():
            text = _header_text(cell)
            if text is None:
                break
            labels.append(self._canonical_header(text, known))
        n_header = len(labels)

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
        for pos, name in enumerate(expected):
            actual = first_at.get(name)
            if actual is None:
                row = pd.Series([np.nan] * raw_df.shape[1], index=raw_df.columns, dtype=object)
            else:
                row = raw_df.iloc[actual].copy()
                row.iloc[label_column] = name
            header_rows.append(row)
        header_df = pd.DataFrame(header_rows, columns=raw_df.columns)
        result = pd.concat([header_df, raw_df.iloc[n_header:]], ignore_index=True)
        return result

    def is_table_selected(self, table_name: str) -> bool:
        """Check if a table is selected for processing."""
        table_key = table_name.replace('.csv', '').lower()
        selected_tables = self.specifications.get("selected_tables", [])
        if not selected_tables:
            return True  # If no selection specified, all tables are selected
        return table_key in selected_tables

    def _add_hidden_map_type_to_index(self, map_type, value, df_index) -> pd.Index:
                if isinstance(df_index, pd.MultiIndex):
                    # Get all arrays from existing multi-index
                    arrays = [df_index.get_level_values(i).to_list() for i in range(df_index.nlevels)]
                    arrays.append([value] * len(df_index))
                    names = list(df_index.names) + [map_type]
                    return pd.MultiIndex.from_arrays(arrays, names=names)
                else:
                    return pd.MultiIndex.from_arrays(
                        [df_index.values, [value] * len(df_index)],
                        names=[df_index.name, map_type]
                    )

    # ==================== Add to database methods ====================

    @staticmethod
    def _is_nan(value) -> bool:
        """Check if a value is NaN (works for float, str, tuple contents)."""
        import math
        if isinstance(value, float) and math.isnan(value):
            return True
        if isinstance(value, tuple):
            return any(isinstance(v, float) and math.isnan(v) for v in value)
        return False

    def _add_entities(self, ent_set_list, db_map, table_name, mapping_name):
        for ent_set in ent_set_list:
            for ent_class, ent in ent_set:
                if self._is_nan(ent_class) or self._is_nan(ent):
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

    def _add_alternatives(self, alt_array, db_map, table_name, mapping_name):
        for alt in alt_array:
            if self._is_nan(alt):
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

    def _add_entity_alternatives(self, ent_act_zip, db_map, table_name, mapping_name):
        for ent_class, ent, alt, value in ent_act_zip:
            if self._is_nan(ent) or self._is_nan(alt):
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
                        f"{'/'.join(map(str, ent)) if isinstance(ent, tuple) else ent} in "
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

    def _add_scenario_alternatives(self, scen_alt_df, db_map, table_name, mapping_name):
        # First, add any missing alternatives
        alternatives = scen_alt_df.stack().unique()
        self._add_alternatives(alternatives, db_map, table_name, mapping_name)
        # Add scenario alternatives
        for (scen, alts) in scen_alt_df.items():
            alts_list = alts.dropna().to_list()
            for i, alt in enumerate(alts_list):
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

    def _add_parameters(self, data_df: pd.DataFrame, db_map, table_name, mapping_name: str, value_type: str) -> None:
        """Add extracted parameter data to the Spine database.

        Args:
            data_df: DataFrame with multi-index columns (entity_class, parameter_definition, alternative, entity)
            db_map: DatabaseMapping instance
            mapping_name: Name of the mapping being processed
        """
        # Make the output look nice
        if data_df.empty:
            print("*", end='')  # Mark mappings with no data
            return
        else:
            print(' ', end='')

        errors = []
        # (class, parameter, alternative) -> number of values, for the summary lines
        overrides: Dict[Tuple, int] = {}
        zero_filled: Dict[Tuple, int] = {}
        # (class, parameter, alternative) -> [(entity, missing periods)]
        sparse: Dict[Tuple, list] = {}

        # Order the dataframe column levels to be reliable
        data_df.columns = data_df.columns.reorder_levels(['EntityClass', 'ParameterDefinition', 'Alternative', 'Entity_byname'])
        data_df.columns.names = ['entity_class_name', 'parameter_definition_name', 'alternative_name', 'entity_byname']

        # Translate legacy parameter names (renamed by later migrations) so the
        # values match a parameter definition instead of being silently dropped.
        if _PARAMETER_NAME_REMAP:
            data_df = data_df.rename(
                columns=_PARAMETER_NAME_REMAP, level='parameter_definition_name'
            )

        if isinstance(data_df.index, pd.MultiIndex):
            data_df.index = data_df.index.get_level_values(0)


        # Add parameter values based on value_type by iterating through columns
        if value_type == 'constant':
            # Scalar
            for col_name, col_data in data_df.items():
                # After unstack, each column is sparse — the single value may
                # not be at row 0.  Use the first non-NaN entry instead.
                non_nan = col_data.dropna()
                if non_nan.empty:
                    continue
                raw_value = non_nan.iloc[0]
                # Skip empty cells (nan from "edited but empty" Excel cells)
                if self._is_nan(raw_value):
                    continue
                raw_value = _remap_value(raw_value, col_name[1])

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

                value, type_ = to_database(raw_value)
                self._write_parameter_value(db_map, col_name, value, type_, 'a constant',
                                            table_name, mapping_name, errors, overrides)

        elif value_type == 'array':
            # Array
            for col_name, col_data in data_df.items():
                clean_data = col_data.dropna()
                if clean_data.empty:
                    continue  # Skip entirely empty arrays
                array_obj = Array(values=clean_data.to_list(), index_name=col_data.index.name)
                value, type_ = to_database(array_obj)
                self._write_parameter_value(db_map, col_name, value, type_, 'an array',
                                            table_name, mapping_name, errors, overrides)

        elif value_type == 'map':
            # Map
            # A period sheet ('_p') gives each parameter per period; a blank
            # cell leaves that period out of the map.  The periods of the
            # model (solve_period sheet) plus those listed in this sheet are
            # the periods a complete map has.
            fill_periods = (data_df.index.name == 'period' and table_name.endswith('_p'))
            sheet_periods: list = []
            if fill_periods:
                sheet_periods = list(dict.fromkeys(
                    list(self.model_periods) + [p for p in data_df.index.tolist() if not self._is_nan(p)]
                ))
            for col_name, col_data in data_df.items():
                df_col = data_df[col_name].dropna()
                if df_col.empty:
                    continue  # Skip entirely empty maps
                indexes = df_col.index.to_list()
                values = df_col.values.tolist()
                if fill_periods:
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
                            for p in missing:
                                present[p] = fill
                            order = {p: i for i, p in enumerate(sheet_periods)}
                            indexes = sorted(present, key=lambda p: order.get(p, len(order)))
                            values = [present[p] for p in indexes]
                if df_col.index.name == 'period':
                    for p in indexes:
                        self.period_keys_seen.setdefault(p, None)
                map_obj = Map(indexes=indexes, values=values, index_name=df_col.index.name)
                value, type_ = to_database(map_obj)
                self._write_parameter_value(db_map, col_name, value, type_, 'a map',
                                            table_name, mapping_name, errors, overrides)

        # Report errors as warnings — individual cells that can't be imported
        # should not abort the entire import
        import sys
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
        for (cls, param, alt), items in sparse.items():
            detail = "; ".join(
                f"{'/'.join(map(str, ent)) if isinstance(ent, tuple) else ent}: {', '.join(map(str, miss))}"
                for ent, miss in items
            )
            self.warn(
                f"Sheet '{table_name}': {cls} '{param}' in alternative '{alt}' has no value for "
                f"some periods (blank cells, not filled): {detail}"
            )

    def _existing_constant(self, db_map, col_name: Tuple) -> Any:
        """The constant (non-indexed) value already stored for ``col_name``, else ``None``."""
        from spinedb_api import from_database
        from spinedb_api.parameter_value import IndexedValue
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

    def _write_parameter_value(self, db_map, col_name: Tuple, value, type_, kind: str,
                               table_name: str, mapping_name: str, errors: list,
                               overrides: Dict[Tuple, int]) -> None:
        """Add one parameter value; settle a collision with a value an earlier sheet wrote.

        The template lets a parameter be given as a constant ('_c' sheet) and
        as a period or time series ('_p' / '_t' sheet); the series overrides
        the constant, whichever is read first.  The same value written twice
        (by two mappings reading one cell) is a no-op.  Any other collision
        keeps the first value and is reported.
        """
        from spinedb_api import from_database
        from spinedb_api.parameter_value import IndexedValue
        what = (f"{col_name[0]}, {col_name[1]}, {col_name[2]}, {col_name[3]} "
                f"based on table.mapping {table_name}.{mapping_name}")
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

    def read_excel_sheet(self, excel_file_path: str, sheet_name: str) -> Tuple[pd.DataFrame, Dict, Dict]:
        """Read a single Excel/ODS sheet and return raw DataFrame with metadata.

        Consolidates the functionality of read_excel_with_spec and _read_excel_with_options
        into a single method for simplicity.

        Args:
            excel_file_path: Path to Excel (.xlsx) or ODS (.ods) file
            sheet_name: Name of sheet to read

        Returns:
            Tuple of (raw_df, column_types)
            - raw_df: Raw pandas DataFrame with no header processing
            - column_types: Dictionary mapping column indices to types

        Raises:
            ValueError: If sheet not in specification
        """
        Path(excel_file_path)

        # Check if table is selected for processing
        if not self.is_table_selected(sheet_name):
            self.logger.info(f"Skipping {sheet_name} - not in selected tables")
            return pd.DataFrame(), {}

        # Get column type specifications.  They address columns by their
        # position in the current template layout (``normalize_layout`` moves
        # the columns there).  Columns the spec does not type -- e.g. columns
        # of a header the template does not know -- keep the cell types Excel
        # gives them: numbers stay numbers and text stays text.
        table_column_types = dict(self.get_table_column_types(sheet_name.lower()))

        # Check if the sheet exists in the file before trying to read it
        import openpyxl
        try:
            wb_check = openpyxl.load_workbook(excel_file_path, read_only=True, data_only=True)
            available_sheets = wb_check.sheetnames
            wb_check.close()
        except Exception:
            available_sheets = []

        # Resolve the physical sheet to read.  The spec table name and the
        # sheet name are normally identical, but legacy Excels name the
        # time-structure sheets differently — fall back to a known alias.
        physical_sheet = sheet_name
        if physical_sheet not in available_sheets:
            physical_sheet = next(
                (a for a in _SHEET_NAME_ALIASES.get(sheet_name, [])
                 if a in available_sheets),
                None,
            )
            if physical_sheet is None:
                return None, {}

        try:
            raw_df = pd.read_excel(excel_file_path, sheet_name=physical_sheet, engine='calamine', header=None, na_filter=True)
        except Exception:
            try:
                self.logger.info(f"Calamine engine could not read sheet '{physical_sheet}', trying openpyxl.")
                raw_df = pd.read_excel(excel_file_path, sheet_name=physical_sheet, engine='openpyxl', header=None, na_filter=True)
            except Exception as e2:
                raise ValueError(f"Both calamine and openpyxl engines failed for sheet '{physical_sheet}'") from e2

        # Note: Column type conversions are applied after dataframe processing
        # in the extraction methods, not here on the raw dataframe

        return raw_df, table_column_types

    def read_csv_file(self, csv_file_path: str) -> Tuple[pd.DataFrame, Dict, Dict]:
        """Read a single CSV file and return raw DataFrame with metadata.

        Consolidates the functionality of read_csv_with_spec and _read_csv_with_options
        into a single method for simplicity.

        Args:
            csv_file_path: Path to CSV file

        Returns:
            Tuple of (raw_df, column_types)
            - raw_df: Raw pandas DataFrame with no header processing
            - column_types: Dictionary mapping column indices to types

        Raises:
            ValueError: If file not in specification
        """
        file_path = Path(csv_file_path)
        filename = file_path.name

        # Check if table is selected for processing
        if not self.is_table_selected(filename):
            self.logger.info(f"Skipping {filename} - not in selected tables")
            return pd.DataFrame(), {}

        # Get column type specifications
        table_column_types = self.get_table_column_types(filename.lower())

        # Always read without headers - the mapping will extract headers from specific positions
        # This ensures all position references in the mapping are correct
        raw_df = pd.read_csv(file_path, header=None)

        # Note: Column type conversions are applied after dataframe processing
        # in the extraction methods, not here on the raw dataframe

        return raw_df, table_column_types

    # ==================== Spine DB Processing Methods ====================

    def _parse_mapping(self, mapping: List[Dict]) -> Dict[str, Any]:
        """Parse mapping structure to extract map_types and their configurations.

        Returns a dictionary with map_type as key and configuration as value.
        For map_types that appear multiple times (like Element, Dimension), stores them as lists.
        """
        parsed = {}
        parsed['skip_columns'] = []
        parsed['read_start_row'] = 0
        parsed['rules'] = {}

        if 'skip_columns' in mapping:
            parsed['skip_columns'] = mapping['skip_columns']
        if 'read_start_row' in mapping:
            parsed['read_start_row'] = mapping['read_start_row']

        for item in mapping['rules']:
            map_type = item.get('map_type')
            config = {
                'position': item.get('position'),
                'value': item.get('value'),
                'filter_re': item.get('filter_re'),
                'import_entities': item.get('import_entities')
            }
            # Handle multiple instances of same map_type (Element, Dimension, etc.)
            if map_type in ['Element', 'Dimension', 'IndexName', 'ParameterValueIndex']:
                if map_type not in parsed['rules']:
                    parsed['rules'][map_type] = []
                parsed['rules'][map_type].append(config)
            else:
                parsed['rules'][map_type] = config
            
        return parsed

    @staticmethod
    def _empty_unstack(df_work: pd.DataFrame, levels_to_unstack: list) -> pd.DataFrame:
        """Return the empty-frame equivalent of ``df_work.unstack(levels)``.

        Used when a mapping has no data rows: pandas cannot unstack an
        all-empty frame (it raises ``need at least one array to concatenate``).
        This reproduces the resulting layout — the unstacked index levels move
        onto the column axis (existing column levels first, matching pandas),
        while any remaining index levels stay on the row axis — with every
        axis empty.
        """
        remaining = [n for n in df_work.index.names if n not in levels_to_unstack]
        col_names = list(df_work.columns.names) + list(levels_to_unstack)
        empty_cols = pd.MultiIndex.from_arrays(
            [[] for _ in col_names], names=col_names
        )
        if not remaining:
            empty_index = pd.RangeIndex(0)
        elif len(remaining) == 1:
            empty_index = pd.Index([], name=remaining[0])
        else:
            empty_index = pd.MultiIndex.from_arrays(
                [[] for _ in remaining], names=remaining
            )
        return pd.DataFrame(index=empty_index, columns=empty_cols)

    def _extract_data(self, df: pd.DataFrame, mapping_info: Dict, table_options: Dict,
                        table_column_types: Dict = None,
                        table_name: str = "", mapping_name: str = "") -> (pd.DataFrame, list, zip):
        """Extract data from pivoted (tabular) format.

        In pivoted data:
        - Negative positions (-1, -2, ...) indicate HEADER ROWS at the top containing column labels
        - Positive positions (0, 1, 2, ...) indicate LABEL COLUMNS containing row identifiers
        - Data is in the rows AFTER header rows and columns NOT in label columns or skip_columns

        Args:
            df: Raw dataframe
            mapping_info: Parsed mapping configuration
            table_column_types: Dictionary mapping column indices (from raw df) to types

        Returns a DataFrame with multi-index columns: (entity_class, parameter_definition, alternative, entity)
        Rows contain parameter values, with multi-index for map/array parameters.
        """
        # Convenience
        rulez = mapping_info['rules']

        # optional return sets (entities and entity_alternatives to be added)
        ent_set_list = []
        ent_alt_zip = None

        # Separate header row and label column mappings
        col_level_positions = {}  # map_type -> row_index (negative positions)
        row_level_positions = {}  # map_type -> col_index (positive positions)
        hidden_mappings = {}  # map_type -> value


        # Find the maximum header row index to determine where data starts
        max_header_row = -1

        filters = {}
        for map_type, config in rulez.items():
            # Handle list of configs (Element, Dimension)
            if isinstance(config, list):
                positions = []
                counter = 0
                for cfg in config:
                    pos = cfg['position']
                    if isinstance(pos, int):
                        positions.append(pos)
                    if cfg['filter_re']:
                        filters[f"{map_type}_{counter}"] = [cfg['filter_re'], pos]
                        counter += 1
                # Store as list
                if positions:
                    row_level_flag = False
                    col_level_flag = False
                    row_level_positions[map_type] = []
                    for i, pos in enumerate(positions):
                        # Check if negative (header rows) or positive (label columns)
                        if pos < 0:
                            # Header rows
                            col_pos = abs(pos) - 1
                            if col_level_flag is False:
                                col_level_positions[map_type] = [col_pos]
                                col_level_flag = True
                            else:
                                col_level_positions[map_type].append(col_pos)
                            max_header_row = max(max_header_row, col_pos)
                        else:
                            # Label columns
                            if row_level_flag is False:
                                row_level_positions[map_type] = [pos]    
                                row_level_flag = True
                            else:
                                row_level_positions[map_type].append(pos)
            else:
                pos = config['position']
                if pos == 'hidden':
                    if config.get('value') is not None:
                        hidden_mappings[map_type] = config['value']
                elif isinstance(pos, int):
                    if pos < 0:
                        # Header row - convert to 0-based row index
                        col_positions = abs(pos) - 1
                        col_level_positions[map_type] = col_positions
                        max_header_row = max(max_header_row, col_positions)
                    else:
                        # Label column
                        row_level_positions[map_type] = pos
                if config['filter_re']:
                    filters[map_type] = [config['filter_re'], pos]

        # Data rows start AFTER all header rows
        data_start_row = max(max_header_row + 1, mapping_info['read_start_row'])

        ent_alt_col = set()
        # Treat EntityAlternativeActivity separately
        if 'EntityAlternativeActivity' in row_level_positions:
            ent_alt_col = set([row_level_positions.pop('EntityAlternativeActivity')])

        # Identify which columns are label columns (to skip when extracting data)
        label_column_indices = set()
        for pos in row_level_positions.values():
            if isinstance(pos, list):
                label_column_indices.update(pos)
            else:
                label_column_indices.add(pos)

        # Step 0: Copy the dataframe
        df_work = df.copy()
        if table_options.get('header'):
            df_work = df_work.iloc[1:,:]
        skip_cols = set(mapping_info['skip_columns'])

        # Step 1a: Find columns based on regex filter that will be later removed (but not yet, to keep the column order)
        # The filtered cells are matched as text: an empty column (all NaN,
        # float dtype) has no ``.str`` accessor, and simply matches nothing.
        for map_type, rules in filters.items():
            position = rules[1]
            if not isinstance(position, int):
                raise TypeError(f"Regex filter for a mapping that does not have integer position: {mapping_info}")
            if position >= 0:  # Positive, drop rows
                cells = df_work.iloc[data_start_row:, position].astype('string')
                keep = cells.str.contains(rules[0], regex=True, na=False)
                df_work = df_work.drop(df_work.index[data_start_row:][~keep.to_numpy()])
            else:              # Negative, drop columns
                avoid_cols = set(skip_cols.union(label_column_indices))
                examine_cols = sorted(set(range(len(df_work.columns))) - avoid_cols)
                cells = df_work.iloc[-position-1, examine_cols].astype('string')
                matches = cells.str.contains(rules[0], regex=True, na=False)
                # Skip only the columns that do NOT match the filter.
                filter_cols = matches.index[~matches.to_numpy()].tolist()
                if filter_cols:
                    skip_cols = skip_cols.union(filter_cols)

        # Sidetrack 1b: Get scenarios and scenario_alternatives (if defined in the mapping)
        if 'Scenario' in rulez:
            scen_rule = rulez['Scenario']

            if scen_rule['position'] >= 0:
                scen_array = df_work.iloc[:,scen_rule['position']]
                if 'ScenarioAlternative' in rulez:
                    df_work.index = df_work.iloc[:,scen_rule['position']]
                    df_work = df_work.iloc[:,scen_rule['position'] + 1:]
                    return(None, None, None, None, df_work)
                else:
                    return(None, None, None, scen_array, None)
                    
            if scen_rule['position'] < 0:
                examine_cols = list(set(range(len(df_work.columns))) - skip_cols)
                df_work = df_work.iloc[:, examine_cols]
                scen_array = df_work.iloc[-scen_rule['position']-1]
                if 'ScenarioAlternative' in rulez:
                    df_work.columns = df_work.iloc[-scen_rule['position']-1]
                    df_work = df_work.iloc[-scen_rule['position']:]
                    return(None, None, None, None, df_work)
                else:
                    return(None, None, None, scen_array, None)

        # Step 2: Build column multi-index from 'header' rows
        skip_cols = label_column_indices.union(skip_cols).union(ent_alt_col)
        examine_cols = list(set(range(len(df_work.columns))) - skip_cols)

        col_index_names = []
        if col_level_positions:
            col_index_arrays = []
            nan_positions = set()

            for map_type, pos in col_level_positions.items():
                if isinstance(pos, list):
                    # Multiple column levels in this map_type
                    for i, row_idx in enumerate(pos):
                        col_index_arrays.append(df_work.iloc[row_idx, :].values)
                        col_index_names.append(f"{map_type}_{i}")
                else:
                    col_index_arrays.append(df_work.iloc[pos, :].values)
                    col_index_names.append(map_type)
                    nan_positions.update(df_work.iloc[pos, examine_cols][df_work.iloc[pos, examine_cols].isna()].index.tolist())

            df_work.columns = pd.MultiIndex.from_arrays(col_index_arrays, names=col_index_names)
            skip_cols = skip_cols.union(nan_positions)

        # Step 3a: Drop header rows (data starts at data_start_row)
        df_work = df_work.iloc[data_start_row:, :].reset_index(drop=True)

        # Sidetrack 3b: Add entities from elements if required
        if rulez.get('Element') is not None:
            for i, element_map in enumerate(rulez.get('Element')):
                if element_map['import_entities']:
                    if element_map['position'] >= 0:
                        ent_array = df_work.iloc[:,element_map['position']].to_list()
                    elif element_map['position'] < 0:
                        ent_array = df_work.iloc[element_map['position'] + 1,:].to_list()
                    # Add entity_class name for the dimension
                    ent_array = [(x,) for x in ent_array]
                    ent_set_list.append(zip([rulez['Dimension'][i]['value']]*len(ent_array), ent_array))

        # Step 4: Build row multi-index from 'header' columns
        row_index_names = []
        if row_level_positions:
            row_index_arrays = []

            for map_type, pos in row_level_positions.items():
                if isinstance(pos, list):
                    for i, col_idx in enumerate(pos):
                        row_index_arrays.append(df_work.iloc[:, col_idx].values)
                        row_index_names.append(f"{map_type}_{i}")
                else:
                    row_index_arrays.append(df_work.iloc[:, pos].values)
                    row_index_names.append(map_type)

            df_work.index = pd.MultiIndex.from_arrays(row_index_arrays, names=row_index_names)

        # Step 5: Apply column type conversions to data columns
        # Use `isetitem` so that the underlying dtype of the column is REPLACED
        # rather than the existing (possibly string-arrow) backing being
        # asked to accept a value of an incompatible dtype.  Also skip columns
        # the mapping doesn't consume (skip_cols, label columns, ent_alt) — the
        # sheet-wide declared column type may not apply to those cells, and
        # they aren't part of the data the mapping reads anyway.
        if table_column_types:
            type_skip = skip_cols.union(label_column_indices).union(ent_alt_col)
            for orig_col_idx, col_type in table_column_types.items():
                orig_col_idx = int(orig_col_idx)
                if orig_col_idx in type_skip:
                    continue
                if orig_col_idx < len(df_work.columns):
                    # Check if this original column is still in the dataframe
                    if col_type == "float":
                        try:
                            new_col = pd.to_numeric(
                                df_work.iloc[:, orig_col_idx], errors='raise')
                        except (ValueError, TypeError) as e:
                            sheet_info = f"Sheet '{table_name}'" if table_name else "Sheet"
                            self.logger.warning(
                                f" {sheet_info}, column {orig_col_idx} contains non-numeric values: {e}. "
                                f"Converting invalid values to NaN and continuing.\n{' ':<30}"
                            )
                            new_col = pd.to_numeric(
                                df_work.iloc[:, orig_col_idx], errors='coerce')
                        df_work.isetitem(orig_col_idx, new_col)
                    elif col_type == "string":
                        df_work.isetitem(
                            orig_col_idx,
                            df_work.iloc[:, orig_col_idx].astype('string'),
                        )
                else:
                    continue

        # Step 6a: combine element names to entity_byname
        row_entity_levels = []
        col_entity_levels = []
        for row_index_name in row_index_names:
            if row_index_name.startswith('Element_') or row_index_name == 'Entity':
                row_entity_levels.append(row_index_name)
        for col_index_name in col_index_names:
            if col_index_name.startswith('Element_') or col_index_name == 'Entity':
                col_entity_levels.append(col_index_name)

        if row_entity_levels:
            joined = df_work.index.to_frame()[row_entity_levels].apply(tuple, axis=1)
            joined.name = 'Entity_byname'
            df_work = df_work.set_index(joined, append=True)
            df_work.index = df_work.index.droplevel(row_entity_levels)
            if not isinstance(df_work.index, pd.MultiIndex):
                df_work.index = pd.MultiIndex.from_arrays([df_work.index], names=[df_work.index.name])
            # entity_array = df_work.index.get_level_values('Entity_byname').unique().tolist()
        elif col_entity_levels:
            joined = df_work.columns.to_frame()[col_entity_levels].apply(tuple, axis=1).to_frame()
            joined.columns = ['Entity_byname']
            df_work.columns = joined.set_index('Entity_byname', append=True).index
            df_work.columns = df_work.columns.droplevel(col_entity_levels)
            # entity_array = df_work.columns.get_level_values('Entity_byname').unique().tolist()
        elif rulez.get('Entity') and rulez['Entity']['position'] == 'hidden' and rulez['Entity']['value']:
            df_work = df_work.drop(columns=df_work.columns)
            if rulez.get('ExpandedValue'):
                df_work = df_work.reset_index(level='ExpandedValue')
                df_work = df_work.set_index(pd.Index(data=range(len(df_work))), append=True)
            elif rulez.get('ParameterValue'):
                df_work = df_work.reset_index(level='ParameterValue')
            else:
                raise(f'No Entity nor Elements and also no ExpandedValue or Parametervalue for {mapping_info["rules"]}')
            columns_array = [[(rulez['Entity']['value'],)]]
            df_work.columns = pd.MultiIndex.from_arrays(columns_array, names=['Entity_byname'])
            skip_cols = set()
        else:
            raise RuntimeError(f'The import definition for {mapping_info} does not include Entity nor Dimension')

        # Sidetrack 6b: Add entities to the list
        # if rulez['EntityClass']['position'] == 'hidden':
        #     entity_class_array = [hidden_mappings['EntityClass']]*len(entity_array) 
        # elif rulez['EntityClass']['position'] >= 0:
        #     entity_class_array = df_work.index.get_level_values('EntityClass').tolist()
        # elif rulez['EntityClass']['position'] < 0:
        #     entity_class_array = df_work.columns.get_level_values('EntityClass').tolist()
        # ent_zip_list.append(zip(entity_class_array, entity_array))

        # Sidetrack 6c: EntityAlternative or Entity definition (now that df_work has been sufficiently cleaned up)
        if 'EntityAlternativeActivity' in rulez:
            df_ent_alt = df_work.iloc[:,rulez['EntityAlternativeActivity']['position']].dropna()
            if isinstance(df_ent_alt, pd.Series):
                df_ent_alt = df_ent_alt.to_frame()
            if 'Alternative' in df_ent_alt.columns:
                df_ent_alt = df_ent_alt.stack('Alternative')
            if 'Entity_byname' in df_ent_alt.columns:
                df_ent_alt = df_ent_alt.stack('Entity_byname')
            entity_class_array = [hidden_mappings['EntityClass']]*len(df_ent_alt) 
            ent_alt_zip = zip(entity_class_array, 
                df_ent_alt.index.get_level_values('Entity_byname').tolist(), 
                df_ent_alt.index.get_level_values('Alternative').tolist(), 
                df_ent_alt.squeeze(axis=1).values)

        # Step 6e: Drop label columns and skip_columns (in reverse order to preserve indices)
        #          Also drop metadata levels (both from columns and rows)
        # Combine label columns and skip columns and possible entityAlternative columns
        for map_type in ['EntityMetadata', 'ParameterValueMetadata']:
            if map_type in rulez:
                pos = rulez[map_type]['position']
                if isinstance(pos, int) and pos >= 0:
                    skip_cols.add(pos)
                    df_work.index = df_work.index.droplevel(map_type)
                elif isinstance(pos, int) and pos < 0:
                    df_work.columns = df_work.columns.droplevel(map_type)
        cols_to_keep = list(set(range(len(df_work.columns))) - skip_cols)
        df_work = df_work.iloc[:, cols_to_keep]

        # Special case 6f: Data in ExpandedValue column:
        exp_value_rules = rulez.get('ExpandedValue')
        if exp_value_rules:
            exp_value_position = exp_value_rules.get('position')
        if row_entity_levels and not col_entity_levels and exp_value_rules and exp_value_position and isinstance(exp_value_position, int):
            df_work = df_work.drop(columns=df_work.columns)
            df_work = df_work.reset_index(level='ExpandedValue')

        if 'Entity_byname' in df_work.index.names \
            and not any(x.startswith('ParameterValueIndex') for x in df_work.index.names) \
            and 'ParameterDefinition' not in df_work.columns.names \
            and 'ExpandedValue' not in df_work.columns.to_list():
            df_work = df_work.T

        # Step 7: Add hidden values as constant levels
        column_relevant_types = ['EntityClass', 'ParameterDefinition', 'Alternative', 'Entity_byname'] # , 'Element', 'Dimension'
        row_relevant_types = ['ParameterValueIndex']
        preferred_types = {'EntityClass': 'Entity_byname', 'Entity_byname': 'EntityClass', 'ParameterDefinition': 'Alternative', 'Alternative': 'ParameterDefinition'}

        # Step 7a: Add hidden column levels
        for map_type in column_relevant_types:
            if map_type in hidden_mappings:
                if preferred_types[map_type] in df_work.index.names:
                    df_work.index = self._add_hidden_map_type_to_index(map_type, hidden_mappings[map_type], df_work.index) 
                else:
                    df_work.columns = self._add_hidden_map_type_to_index(map_type, hidden_mappings[map_type], df_work.columns) 

        # Step 7b: Add hidden row levels
        for map_type in row_relevant_types:
            if map_type in hidden_mappings:
                if preferred_types[map_type] in df_work.columns.names:
                    df_work.columns = self._add_hidden_map_type_to_index(map_type, hidden_mappings[map_type], df_work.columns) 
                else:
                    df_work.index = self._add_hidden_map_type_to_index(map_type, hidden_mappings[map_type], df_work.index) 

        # Step 7c: Make zipped arrays to add entities (before any of them are dropped by stack/unstack operations when no data)
        if 'Entity_byname' in df_work.columns.names:
            ent_class = df_work.columns.get_level_values('EntityClass')
            ent = df_work.columns.get_level_values('Entity_byname')
        elif 'Entity_byname' in df_work.index.names:
            ent_class = df_work.index.get_level_values('EntityClass')
            ent = df_work.index.get_level_values('Entity_byname')
        ent_set_list.append(set(zip(ent_class, ent)))

        # Shortcut 7d:
        # If there are no parameter values to be imported, cut short:
        if 'ParameterDefinition' not in rulez:
            return None, ent_set_list, ent_alt_zip, None, None

        # Step 8: Stack column levels that belong in rows (IndexName, ParameterValueIndex)
        if isinstance(df_work.columns, pd.MultiIndex):
            levels_to_stack = [name for name in list(df_work.columns.names)
                              if name and name.startswith(('IndexName', 'ParameterValueIndex'))]
            if levels_to_stack:
                df_work = df_work.stack(levels_to_stack, future_stack=True)
                # Ensure result is a DataFrame (stack can return Series with single column)
                if isinstance(df_work, pd.Series):
                    df_work = df_work.to_frame().replace('', np.nan).dropna()

        # Step 9: Unstack row levels that belong in columns (EntityClass, ParameterDefinition, Alternative, Entity_byname)
        if isinstance(df_work.index, pd.MultiIndex):
            levels_to_unstack = [name for name in list(df_work.index.names)
                                if name and name.startswith(('EntityClass', 'ParameterDefinition', 'Alternative', 'Entity_byname'))]
            if levels_to_unstack:
                if df_work.empty:
                    # No data rows — e.g. a parameter sheet where only the two
                    # header rows are filled in and no values were entered.
                    # pandas' unstack raises a cryptic "need at least one array
                    # to concatenate" on an all-empty frame, so build the
                    # equivalent empty result by hand.  The caller then marks
                    # the mapping as "no data" (*) and skips it cleanly.
                    df_work = self._empty_unstack(df_work, levels_to_unstack)
                else:
                    if df_work.index.duplicated().any():
                        df_work = df_work.set_index(pd.Index(data=range(len(df_work))), append=True)
                    df_work = df_work.unstack(levels_to_unstack)
                    # Ensure result is a DataFrame (unstack can return Series with single row)
                    if isinstance(df_work, pd.Series):
                        df_work = df_work.to_frame().replace('', np.nan).dropna().T

        # Step 10: Add index names
        if rulez.get('IndexName') and not isinstance(rulez['IndexName'][0]['position'], int):
            if isinstance(df_work.index, pd.MultiIndex):
                for i, index_name in enumerate(rulez['IndexName']):
                    df_work.index = df_work.index.rename(index_name['value'], level=i)
            else:
                df_work.index.name = rulez['IndexName'][0]['value']

        # Might need to convert to 0 for scalars
        # Check if all values are empty/NaN
        # if df_work.index.isna().all() or (df_work.index == '').all():
        #     df_work.index = pd.Index([0] * len(df_work))

        # Step 11: Drop all empty or NaN columns (now, after data has been organised into Spine db format):
        df_work = df_work.dropna(axis=1, how='all')

        # Step 12: Clean possible None level from the column level multi-index
        if None in df_work.columns.names:
            none_level_pos = df_work.columns.names.index(None)
            df_work.columns = df_work.columns.droplevel(none_level_pos)

        return df_work, ent_set_list, ent_alt_zip, None, None

    def _build_column_key(self, item: Dict) -> Tuple:
        """Build column key tuple: (entity_class, parameter_definition, alternative, entity).

        entity_class and entity can be tuples for multi-dimensional entities.
        """
        entity_class = item.get('EntityClass')

        # Build entity_class tuple if multi-dimensional
        if 'Dimension' in item:
            # Get dimensions if they exist
            dimensions = []
            i = 0
            while f'Dimension_{i}' in item:
                dimensions.append(item[f'Dimension_{i}'])
                i += 1
            if dimensions:
                entity_class = tuple(dimensions)

        parameter_definition = item.get('ParameterDefinition')
        alternative = item.get('Alternative', 'Base')

        # Build entity tuple if multi-dimensional
        entity_elements = []
        i = 0
        while f'Element_{i}' in item:
            entity_elements.append(str(item[f'Element_{i}']))
            i += 1

        if entity_elements:
            entity = tuple(entity_elements)
        elif 'Entity' in item:
            entity = str(item['Entity'])
        else:
            entity = None

        return (entity_class, parameter_definition, alternative, entity)

    def _build_row_index(self, item: Dict, pv_type: str) -> Any:
        """Build row index for map/array parameters.

        For scalar values: returns 0 (default index)
        For maps: returns the index value from ParameterValueIndex
        For arrays: returns the array index
        """
        if pv_type in ['map', 'array']:
            # Get index from ParameterValueIndex
            if 'ParameterValueIndex' in item:
                return item['ParameterValueIndex']

        # Default: scalar value, use index 0
        return 0

    def _build_dataframe_from_column_data(self, column_data: Dict[Tuple, Dict]) -> pd.DataFrame:
        """Build DataFrame from column_data dictionary.

        Args:
            column_data: Dict mapping column_key -> {row_index -> value}

        Returns:
            DataFrame with multi-index columns
        """
        if not column_data:
            # Return empty DataFrame with appropriate structure
            return pd.DataFrame()

        # Create DataFrame from nested dict
        df = pd.DataFrame(column_data)

        # Set multi-index column names
        if len(df.columns) > 0:
            df.columns = pd.MultiIndex.from_tuples(
                df.columns,
                names=['entity_class', 'parameter_definition', 'alternative', 'entity']
            )

        return df


if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(
        description='Read data from CSV, Excel (.xlsx), or ODS (.ods) files using specification mappings'
    )
    parser.add_argument(
        '--mode',
        choices=['csv', 'excel'],
        default='csv',
        help='Source mode: csv for CSV files, excel for Excel/ODS files (supports .xlsx and .ods) (default: csv)'
    )
    parser.add_argument(
        '--spec',
        type=str,
        default='import_flex_mod.json',
        help='Path to the specification JSON file (default: import_flex_mod.json)'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='output',
        help='Input path: directory for CSV mode, file path (.xlsx or .ods) for Excel mode (default: output)'
    )

    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    logger = logging.getLogger(__name__)

    # Initialize the TabularReader with the specification file
    reader = TabularReader(args.spec)

    # Get the source type from specification
    source_type = reader.get_source_type()
    logger.info(f"Specification source type: {source_type}")
    logger.info(f"Running in {args.mode} mode")

    # Process tables/sheets one at a time using streaming approach
    selected_tables = reader.get_selected_table_names()
    logger.info(f"Processing {len(selected_tables)} selected tables")

    tables_read = 0
    for table_name in selected_tables:
        try:
            if args.mode == 'csv':
                csv_file = Path(args.input) / f"{table_name}.csv"
                df, mappings, column_types = reader.read_csv_file(str(csv_file))
            elif args.mode == 'excel':
                df, mappings, column_types = reader.read_excel_sheet(args.input, table_name)
            else:
                continue

            if not df.empty:
                logger.info(f"Successfully read {table_name}: {df.shape}")
                tables_read += 1
                # Here you would process the data further if needed
            else:
                logger.info(f"Skipped {table_name} - no data")

        except Exception as e:
            logger.error(f"Error reading {table_name}: {e}")
            continue

    logger.info(f"Finished processing. Total tables/sheets read: {tables_read}")

