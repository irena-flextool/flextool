from __future__ import annotations

import contextlib
import io
import logging
import os
from spinedb_api import from_database, to_database, SpineDBAPIError, Asterisk
from flextool.update_flextool.db_handle import open_database_mapping
from spinedb_api.exception import NothingToCommit
from flextool.sqlite_url import sqlite_url_string

logger = logging.getLogger(__name__)

def _import_legacy_timeset_timeline(db, input_path: str) -> None:
    """Set the ``timeset.timeline`` parameter from a legacy Excel sheet.

    Pre-v25 specification-format Excels store the timeset->timeline link as a
    two-column ``timeblockSet_timeline`` sheet (column 0 = timeset name,
    column 1 = timeline name; a header row, no alternative column).  The
    modern ``timeset_timeline`` sheet has a different layout, so this link is
    not picked up by the generic spec mappings.

    The v25 migration (``update_timestructure``) normally collapses the old
    ``timeblockSet__timeline`` relationship into the ``timeset.timeline``
    parameter, attaching each value to the alternative of that timeset's
    duration.  Mirror that here so a pre-v25 Excel imports directly into the
    v25+ schema: for every ``(timeset, alternative)`` that has a
    ``timeset_duration`` value, set ``timeline`` in the same alternative.
    Without it the solve fails with "Failed to map timeset to timeline".
    """
    from flextool.process_inputs.cell_workbook import open_cell_workbook

    try:
        wb = open_cell_workbook(input_path)
    except Exception:
        return
    try:
        if "timeblockSet_timeline" not in wb.sheetnames:
            return
        timeset_to_timeline: dict[str, str] = {}
        for i, row in enumerate(wb["timeblockSet_timeline"].iter_rows(values_only=True)):
            if i == 0:  # header row: (timeblockSet, timeline)
                continue
            if not row or row[0] is None or row[1] is None:
                continue
            timeset_to_timeline[str(row[0])] = str(row[1])
    finally:
        wb.close()

    if not timeset_to_timeline:
        return

    # Already-present (entity, alternative) pairs — stay idempotent.
    existing = {
        (pv["entity_byname"], pv["alternative_name"])
        for pv in db.find_parameter_values(
            entity_class_name="timeset", parameter_definition_name="timeline"
        )
    }
    added = 0
    for pv in db.find_parameter_values(
        entity_class_name="timeset", parameter_definition_name="timeset_duration"
    ):
        byname = pv["entity_byname"]
        timeline_name = timeset_to_timeline.get(byname[0])
        if timeline_name is None:
            continue
        key = (byname, pv["alternative_name"])
        if key in existing:
            continue
        value, type_ = to_database(timeline_name)
        try:
            db.add_parameter_value(
                entity_class_name="timeset",
                parameter_definition_name="timeline",
                entity_byname=byname,
                alternative_name=pv["alternative_name"],
                value=value,
                type=type_,
            )
            existing.add(key)
            added += 1
        except Exception as e:
            print(f"  Could not set timeset.timeline for {byname[0]}: {e}")
    if added:
        print(
            f"\nImported legacy timeset->timeline links "
            f"({added} (timeset, alternative) pairs) from 'timeblockSet_timeline'."
        )

def _open_source(input_path, input_type):
    """The source the tables are read from, as a context manager: the workbook opened once (Excel / ODS), or the
    folder of CSV files."""
    if input_type == 'excel':
        from flextool.process_inputs.read_tabular_with_specification import open_workbook
        return open_workbook(input_path)
    return contextlib.nullcontext(input_path)


def _read_table(tabular_reader, source, table_name, input_type):
    """Read one sheet/CSV table with its columns in the spec's layout (``None`` if absent).  *source*: the open
    workbook (Excel / ODS) or the folder of CSV files (:func:`_open_source`)."""
    if input_type == 'excel':
        raw_df, column_types = tabular_reader.read_excel_sheet(source, table_name)
    elif input_type == 'csv':
        csv_file = os.path.join(source, f"{table_name}.csv")
        if not os.path.exists(csv_file):
            return None, {}
        raw_df, column_types = tabular_reader.read_csv_file(csv_file)
    else:
        raise ValueError(f"Unknown input_type: {input_type}")
    if raw_df is not None and not raw_df.empty:
        raw_df = tabular_reader.normalize_layout(raw_df, table_name)
    return raw_df, column_types


def _model_periods(tabular_reader, source, input_type) -> list:
    """Periods named in the solve_period table, in order of appearance."""
    layout = tabular_reader.get_table_layout('solve_period')
    columns = layout.get('columns', [])
    if 'period' not in columns:
        return []
    # The sheet is read again (and its problems reported) when its turn comes.
    saved_warnings = tabular_reader.warning_count
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            raw_df, _ = _read_table(tabular_reader, source, 'solve_period', input_type)
    except Exception:
        return []
    finally:
        tabular_reader.warning_count = saved_warnings
    if raw_df is None or raw_df.empty:
        return []
    cells = raw_df.iloc[layout['header_row'] + 1:, columns.index('period')].dropna()
    return list(dict.fromkeys(str(c).strip() for c in cells if str(c).strip()))


def _report_unread_sheets(tabular_reader, workbook) -> None:
    """Print one line naming the sheets of the open *workbook* (:func:`_open_source`) with content that no import
    table reads (a user's own sheets are allowed: a notice, not a warning)."""
    import pandas as pd

    from flextool.process_inputs.read_self_describing_excel import unread_sheets_notice
    from flextool.process_inputs.read_tabular_with_specification import (
        _NON_DATA_SHEETS, _SHEET_NAME_ALIASES,
    )
    known = {name.lower() for name in tabular_reader.get_table_names()}
    known |= {alias.lower() for aliases in _SHEET_NAME_ALIASES.values() for alias in aliases}
    known |= {"timeblockset_timeline"}  # read by _import_legacy_timeset_timeline
    known |= _NON_DATA_SHEETS
    unread = []
    for name in workbook.sheet_names:
        if name.lower() in known:
            continue
        cells = workbook.parse(sheet_name=name, header=None).to_numpy().ravel()
        # An empty cell reads as NaN (or None); a formula without a stored result (a workbook no spreadsheet
        # program saved) too.
        if any(pd.notna(cell) and str(cell).strip() for cell in cells):
            unread.append(name)
    if unread:
        print(unread_sheets_notice(unread))


_MODEL_ENTITY = "from_template"  # the model entity the specification import creates


def _add_periods_available(db, tabular_reader) -> None:
    """List the map periods that no solve uses in ``model.periods_available``.

    3.x workbooks often carry period data beyond the periods of their solves
    (e.g. '_p' sheets to 2050 with solves to 2030).  The old engine ignored
    such keys; the current one stops on a period key that is not a period of
    the model unless ``model.periods_available`` lists it.  Every key of a
    period-indexed map the import wrote that is neither a solve period
    (``period_timeset``), already available, nor a time step is added, in the
    order first seen in the workbook.
    """
    from spinedb_api import Array

    solve_periods = set()
    for pv in db.find_parameter_values(entity_class_name="solve",
                                       parameter_definition_name="period_timeset"):
        parsed = from_database(pv["value"], pv["type"])
        solve_periods.update(getattr(parsed, "indexes", []))
    timesteps = set()
    for pv in db.find_parameter_values(entity_class_name="timeline",
                                       parameter_definition_name="timestep_duration"):
        parsed = from_database(pv["value"], pv["type"])
        timesteps.update(getattr(parsed, "indexes", []))

    model_values = list(db.find_parameter_values(entity_class_name="model"))
    model_names = list(dict.fromkeys(pv["entity_byname"] for pv in model_values))
    if not model_names:
        model_names = [tuple(e["entity_byname"]) for e in db.find_entities(entity_class_name="model")]
    model = model_names[0] if model_names else (_MODEL_ENTITY,)

    existing_pv = None
    for pv in model_values:
        if pv["entity_byname"] == model and pv["parameter_definition_name"] == "periods_available":
            existing_pv = pv
            break
    available = []
    if existing_pv is not None:
        available = list(from_database(existing_pv["value"], existing_pv["type"]).values)

    added = [p for p in tabular_reader.period_keys_seen
             if p not in solve_periods and p not in available and p not in timesteps]
    if not added:
        return

    if existing_pv is not None:
        alternative = existing_pv["alternative_name"]
    else:
        alternatives = [pv["alternative_name"] for pv in model_values if pv["entity_byname"] == model]
        alternative = "Base" if not alternatives or "Base" in alternatives else alternatives[0]
    if not db.find_alternatives(name=alternative):
        db.add_alternative(name=alternative)
    if not db.find_entities(entity_class_name="model", entity_byname=model):
        db.add_entity(entity_class_name="model", entity_byname=model)
    value, type_ = to_database(Array(available + added, index_name="period"))
    if existing_pv is not None:
        db.update_item("parameter_value", id=existing_pv["id"], value=value, type=type_)
    else:
        db.add_parameter_value(entity_class_name="model", entity_byname=model,
                               parameter_definition_name="periods_available",
                               alternative_name=alternative, value=value, type=type_)
    print(f"\nPeriods with data but in no solve, added to model.periods_available "
          f"({'/'.join(model)}, alternative '{alternative}'): {', '.join(map(str, added))}")


class UnsupportedLayoutError(ValueError):
    """A specification workbook whose template layout predates the importer."""


class IncompleteImport(RuntimeError):
    """An import that wrote what it could, but the database refused some of the input: the message lists it.  The
    import commands exit with an error; a workbook import into its own database leaves the target unchanged
    (:func:`~flextool.process_inputs.workbook_import.import_workbook`)."""

    @classmethod
    def listing(cls, problems: list[str]) -> IncompleteImport:
        """The error listing every refused item of *problems*."""
        return cls(f"{len(problems)} item(s) of the input could not be written to the database:\n"
                   + "\n".join(f"  - {problem}" for problem in problems))


def add_or_report(problems: list[str], add, exists, what: str, kept: str | None = None) -> None:
    """Call *add*; when the database refuses it, append *what* with the reason to *problems*, unless *exists* (a
    callable) finds the item already there: then it is used as it is (with the notice *kept* logged, if given)."""
    try:
        add()
    except SpineDBAPIError as exc:
        if not exists():
            problems.append(f"{what}: {exc}")
        elif kept:
            logger.warning(kept)


def write_to_flextool_input_db(input_path, tabular_reader, target_db_url, input_type='excel'):
    """Write tabular data to FlexTool input database, reading one sheet/file at a time.

    Args:
        input_path: Path to Excel/ODS file or directory containing CSV files
        tabular_reader: TabularReader instance with loaded specification
        target_db_url: URL to target SQLite database
        input_type: Either 'excel' or 'csv' to determine reading method

    The database is one the caller prepared from the v25 template (FlexTool 3.x workbooks target it) and migrates
    after the import (:mod:`flextool.process_inputs.workbook_import`).  This function reads sheets/files one at a
    time to minimize memory usage.

    Raises :class:`UnsupportedLayoutError` for a specification layout older than the importer reads,
    :class:`~flextool.update_flextool.data_version.DataVersionError` for a target without a readable FlexTool data
    version, ``FileNotFoundError`` when the target is not a sqlite file, ``ValueError`` when the source has none of
    the specification's tables, and :class:`IncompleteImport` (after the commit of everything else) when any table,
    mapping or item could not be imported.
    """
    if target_db_url.startswith('sqlite://') or target_db_url.startswith('http://'):
        db_url = target_db_url
    elif os.path.isfile(target_db_url) and target_db_url.lower().endswith(".sqlite"):
        db_url = sqlite_url_string(target_db_url)
    else:
        raise FileNotFoundError(f"No sqlite file at {target_db_url}")

    from flextool.update_flextool.data_version import db_data_version

    with open_database_mapping(db_url, create = False, upgrade = True) as db, \
            _open_source(input_path, input_type) as source:
        if input_type == 'excel':
            # Refuse specification-format Excels whose template layout predates the importer.  Deferred import
            # avoids a circular dependency with the package.
            from flextool.process_inputs import (
                MIN_SUPPORTED_SPECIFICATION_VERSION,
                read_specification_changelog_version,
                unsupported_specification_message,
            )
            changelog_version = read_specification_changelog_version(source)
            if changelog_version is not None and changelog_version < MIN_SUPPORTED_SPECIFICATION_VERSION:
                raise UnsupportedLayoutError(unsupported_specification_message(changelog_version))
        version = db_data_version(db, target_db_url)
        print(f"Importing into a fresh FlexTool schema-v{version} database "
              "(a migration to the current version follows this import).")

        # Get list of tables to process
        selected_tables = tabular_reader.get_selected_table_names()
        print(f"\nProcessing {len(selected_tables)} selected tables")

        # Purge the database empty of data times
        try:
            db.remove_entity(id=Asterisk)
            db.remove_alternative(id=Asterisk)
            db.remove_scenario(id=Asterisk)
            db.remove_parameter_value(id=Asterisk)
            db.commit_session("Purged the db")
        except Exception as e:
            raise RuntimeError(f"Failed to purge the input database before writing. {e}")

        if input_type == 'excel':
            _report_unread_sheets(tabular_reader, source)

        # Periods of the model: a period sheet's blank cells are completed
        # against these (see TabularReader._add_parameters).
        tabular_reader.model_periods = _model_periods(tabular_reader, source, input_type)

        # Process each table one at a time
        tables_read = 0
        for table_name in selected_tables:
            print(f"\nProcessing table {table_name + ': ':<30}", end="")

            # Read the sheet/file that contains the data, with its columns
            # located by header name (normalize_layout).
            try:
                if input_type == 'csv' and not os.path.exists(
                        os.path.join(input_path, f"{table_name}.csv")):
                    print("Skipping - no CSV file")
                    continue
                tables_read += 1    # the source has it (taken back below when the workbook lacks the sheet)
                raw_df, column_types = _read_table(tabular_reader, source, table_name, input_type)

                # Skip if sheet not found in the file
                if raw_df is None:
                    tables_read -= 1
                    print(f"Skipping {table_name} - no sheet found")
                    continue

                # Skip if no data (e.g., sheet not selected)
                if raw_df.empty:
                    print(f"  Skipping {table_name} - no data")
                    continue

            except Exception as e:
                tabular_reader.error_count += 1
                print(f"  Error reading table '{table_name}': {e}")
                continue  # Continue to next table on read error

            # Get mappings for this sheet
            mappings = tabular_reader.get_table_mappings(table_name)
            if not mappings:
                raise ValueError(f"No specification found for sheet {table_name}")

            table_options = tabular_reader.get_table_options(table_name)
            if 'row' in table_options:
                raw_df = raw_df.iloc[table_options['row']:]
            if 'column' in table_options:
                raw_df = raw_df.iloc[:, table_options['column']:]

            # Process each mapping in the table
            for mapping_name in mappings.keys():
                print(f"{mapping_name:>25}", end="")

                mapping_info = tabular_reader._parse_mapping(mappings[mapping_name])
                if not mapping_info:
                    continue

                # Read data and process the dataframe
                try:
                    (data_df, ent_zip_list, ent_act_zip, scen_array, scen_alt_df) = tabular_reader._extract_data(raw_df, mapping_info, table_options, column_types, table_name, mapping_name)
                except Exception as e:
                    tabular_reader.error_count += 1
                    print(
                        f"\n  Error processing sheet '{table_name}', mapping "
                        f"'{mapping_name}': {type(e).__name__}: {e}"
                    )
                    continue  # Continue to next mapping on processing error

                if ent_zip_list:
                    tabular_reader._add_entities(ent_zip_list, db, table_name, mapping_name)

                # Add alternatives to the database
                if data_df is not None:
                    alt_array = data_df.columns.get_level_values('Alternative').unique().to_list()
                    tabular_reader._add_alternatives(alt_array, db, table_name, mapping_name)

                # Write re-organised dataframe to database
                if data_df is not None:
                #try:
                    # check_type:
                    value_type = mapping_info['rules'].get('ParameterValueType')
                    if value_type:
                        value_type = value_type['value']
                    else:
                        value_type = 'constant'
                    tabular_reader._add_parameters(data_df, db, table_name, mapping_name, value_type)

                # Ensure alternatives referenced by entity_alternatives exist
                if ent_act_zip is not None:
                    ent_act_list = list(ent_act_zip)
                    ea_alts = list({alt for _cls, _ent, alt, _act in ent_act_list})
                    if ea_alts:
                        tabular_reader._add_alternatives(ea_alts, db, table_name, mapping_name)
                    tabular_reader._add_entity_alternatives(ent_act_list, db, table_name, mapping_name)

                # Add scenarios to the database
                if scen_array is not None:
                    for scen in scen_array:
                        try:
                            db.add_scenario(name=scen)
                        except Exception as e:
                            raise SpineDBAPIError(f'Could not add scenario {scen} to the database: {e}')

                # Add scenario_alternatives to the database
                if scen_alt_df is not None:
                    tabular_reader._add_scenario_alternatives(scen_alt_df, db, table_name, mapping_name)

        if not tables_read:
            found_as = "CSV file" if input_type == 'csv' else "sheet"
            raise ValueError(
                f"{input_path} has none of the tables of a FlexTool 3.x input (no {found_as} named as one, such as "
                f"'{selected_tables[0] if selected_tables else 'node'}'): nothing was imported.")

        # Backfill the timeset->timeline link from the legacy two-column sheet
        # if present (pre-v25 Excels); modern files set it via the spec.
        if input_type == 'excel':
            _import_legacy_timeset_timeline(db, input_path)

        _add_periods_available(db, tabular_reader)

        # Commit the changes
        try:
            db.commit_session(f"Imported the FlexTool 3.x input {os.path.basename(input_path)}")
        except NothingToCommit:
            pass

    errors, warnings = tabular_reader.error_count, tabular_reader.warning_count
    if errors:
        raise IncompleteImport(f"Import finished with {errors} error(s) (values or mappings not imported) and "
                               f"{warnings} warning(s); see the messages above.")
    if warnings:
        print(f"\nImport finished with {warnings} warning(s); see the messages above.    "
              f"(* = No data found for the mapping)")
    else:
        print("\nAll data processed successfully!    (* = No data found for the mapping)")
