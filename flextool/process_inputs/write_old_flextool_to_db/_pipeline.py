"""The import entry points: :func:`write_old_flextool_to_db` (one workbook's data into a v56 database) and
:func:`import_old_flextool_xlsm` (initialise, write, sensitivities, migrate).

Part of :mod:`flextool.process_inputs.write_old_flextool_to_db` (see the package docstring)."""

from __future__ import annotations

from spinedb_api import Asterisk, DatabaseMapping, SpineDBAPIError
from flextool.update_flextool.db_handle import open_database_mapping
from spinedb_api.exception import NothingToCommit

from flextool.process_inputs.read_old_flextool import (
    OldFlexToolData,
    SensitivityOverride,
)
from flextool.process_inputs.write_old_flextool_to_db._report import (
    ImportReport,
    _Counters,
)
from flextool.process_inputs.write_old_flextool_to_db._helpers import (
    _add_item,
    _add_scenario,
    _get_master_param,
    logger,
)
from flextool.process_inputs.write_old_flextool_to_db._units import (
    _online_in_invest_note,
    _write_inflow_units,
    _write_profiles,
    _write_storage_units,
    _write_units,
)
from flextool.process_inputs.write_old_flextool_to_db._unmapped import (
    _collect_unmapped,
    uncached_formula_items,
)
from flextool.process_inputs.write_old_flextool_to_db._network import (
    _write_balance_nodes,
    _write_chp_constraints,
    _write_commodities,
    _write_connections,
    _write_groups,
    _write_reserves,
)
from flextool.process_inputs.write_old_flextool_to_db._time import (
    _require_time_in_use,
    _write_timeline_and_solve,
)
from flextool.process_inputs.write_old_flextool_to_db._version import (
    OLD_FLEXTOOL_IMPORT_SCHEMA,
    OLD_FLEXTOOL_IMPORT_SCHEMA_VERSION,
    _db_version,
    _require_import_version,
    _sqlite_path_from_url,
)
from flextool.process_inputs.write_old_flextool_to_db._sensitivities import (
    write_sensitivities_to_db,
)


# ---------------------------------------------------------------------------
# Purge helper
# ---------------------------------------------------------------------------


def purge_database(db: DatabaseMapping, keep_entities: bool = False,
                   message: str = "Purged database before old FlexTool import") -> None:
    """Remove the data from the database before the import: the
    parameter values, alternatives and scenarios, and the entities unless *keep_entities* (a fresh template's
    structural entities such as ``upDown``); the entity classes and parameter definitions stay.  One commit with
    *message* (none when there was nothing to remove)."""
    try:
        db.remove_parameter_value(id=Asterisk)
        if not keep_entities:
            db.remove_entity(id=Asterisk)
        db.remove_alternative(id=Asterisk)
        db.remove_scenario(id=Asterisk)
        db.commit_session(message)
    except NothingToCommit:
        pass
    except SpineDBAPIError as exc:
        raise RuntimeError(f"Failed to purge database: {exc}") from exc


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def write_old_flextool_to_db(
    data: OldFlexToolData,
    db_url: str,
    alternative_name: str = "base",
    purge: bool = True,
    *,
    strict: bool = False,
) -> _Counters:
    """Write old FlexTool data to a Spine database.

    Args:
        data: Parsed old FlexTool data from read_old_flextool().
        db_url: Spine database URL (e.g., "sqlite:///path/to/db.sqlite").
            Must be a FlexTool database at the import schema version (56);
            see :func:`import_old_flextool_xlsm` for the full pipeline.
        alternative_name: Name of the alternative to create for this data.
        purge: If True, purge existing data before import.
        strict: Raise :class:`ImportStrictError` on the first parameter value
            the database refuses (otherwise it is collected and reported).

    Returns:
        The counters: what was written, failed writes and the inputs that
        were not translated.
    """
    logger.info("Opening database: %s", db_url)
    _require_import_version(db_url)

    with open_database_mapping(db_url, create=False, upgrade=True) as db:
        if purge:
            logger.info("Purging existing data...")
            purge_database(db)

        # Tracking sets to avoid duplicate add calls
        entities_added: set[tuple[str, tuple[str, ...]]] = set()
        entity_alts_added: set[tuple[str, tuple[str, ...], str]] = set()
        counters = _Counters(strict=strict)
        counters.unmapped.extend(_collect_unmapped(data))
        if _get_master_param(data, "mode invest") == 1:
            counters.assumptions.extend(_online_in_invest_note(data, None))

        # Add the alternative (one already there, with --no-purge, is used)
        _add_item(db, "alternative", counters, name=alternative_name)

        # Write in dependency order:
        # 1. Commodities and fuel market nodes
        _write_commodities(data, db, alternative_name, counters,
                           entities_added, entity_alts_added)

        # 2. Balance nodes
        _write_balance_nodes(data, db, alternative_name, counters,
                             entities_added, entity_alts_added)

        # 3. Storage nodes and connections
        _write_storage_units(data, db, alternative_name, counters,
                                             entities_added, entity_alts_added)

        # 4. Units (depends on nodes existing)
        _write_units(data, db, alternative_name, counters,
                     entities_added, entity_alts_added)

        # 5. CF Profiles
        _write_profiles(data, db, alternative_name, counters,
                        entities_added, entity_alts_added)

        # 6. Inflow profiles
        _write_inflow_units(data, db, alternative_name, counters,
                               entities_added, entity_alts_added)

        # 7. Connections
        _write_connections(data, db, alternative_name, counters,
                           entities_added, entity_alts_added)

        # 8. Groups (grid, node, unit, CO2)
        _write_groups(data, db, alternative_name, counters,
                      entities_added, entity_alts_added)

        # 8b. Reserves (depends on groups existing)
        _write_reserves(data, db, alternative_name, counters,
                        entities_added, entity_alts_added)

        # 9. CHP constraints
        _write_chp_constraints(data, db, alternative_name, counters,
                               entities_added, entity_alts_added)

        # 10. Timeline, timeset, solve, model
        _write_timeline_and_solve(data, db, alternative_name, counters,
                                  entities_added, entity_alts_added)

        # 11. Create a scenario that uses our alternative
        _add_scenario(db, alternative_name, [alternative_name], counters)
        logger.info("Created scenario '%s'.", alternative_name)

        # Commit everything
        try:
            db.commit_session("Import old FlexTool data")
            logger.info("Successfully committed all data. Summary: %s", counters.summary())
        except NothingToCommit:
            logger.info("No new data to commit.")
        except SpineDBAPIError as exc:
            raise RuntimeError(f"Failed to commit imported data: {exc}") from exc
    return counters


def _require_master_workbook(master: str) -> None:
    """Refuse a ``master`` file without a ``Sensitivity definitions`` sheet."""
    import openpyxl

    wb = openpyxl.load_workbook(master, read_only=True)
    try:
        if "Sensitivity definitions" not in wb.sheetnames:
            raise ValueError(
                f"'{master}' has no 'Sensitivity definitions' sheet, so it is "
                "not a FlexTool 2 master workbook."
            )
    finally:
        wb.close()


def import_old_flextool_xlsm(
    xlsm_path: str,
    target_db_url: str,
    *,
    alternative_name: str = "base",
    purge: bool = True,
    migrate: bool = True,
    master: str | None = None,
    strict: bool = False,
) -> ImportReport:
    """Import an old-format FlexTool ``.xlsm`` into ``target_db_url``.

    The complete, single-source pipeline used by both the CLI and the GUI:

    1. Refuse a target that is a FlexTool DB at another version than the
       import schema (v56); initialise a new target from the **frozen** v56
       import template (``OLD_FLEXTOOL_IMPORT_SCHEMA``).
    2. Parse the workbook and write its data (this importer targets v56).
    3. With ``master``: write the sensitivities of the FT2 master workbook
       (its ``Sensitivity definitions`` sheet), still at v56.
    4. ``migrate_database`` the result forward to the current
       ``FLEXTOOL_DB_VERSION``, which absorbs every later schema change.
    5. Remove the behaviour-change markers the migration wrote: they describe
       changes between FlexTool 4 versions, and an FT2 import never ran on
       the old ones.  Only when the import owns the whole database (it
       initialised it, or purged it).

    ``migrate=False`` stops after step 3 (the database stays at v56).

    Returns:
        The :class:`ImportReport` (written, failed writes, inputs not
        translated, interpretation notes).
    """
    # Lazy imports: avoid an import-time cycle with ``update_flextool`` (which
    # imports back into ``process_inputs`` during migration) and keep the
    # heavyweight Excel reader off this module's import path.
    from flextool._resources import package_data_path
    from flextool.process_inputs.read_old_flextool import (
        read_old_flextool,
        read_old_flextool_sensitivities,
        uncached_formulas,
    )
    from flextool.update_flextool.db_migration import (
        BEHAVIOUR_CHANGE_MARKER_PREFIX,
        migrate_database,
        remove_behaviour_change_markers,
    )
    from flextool.update_flextool.initialize_database import initialize_database

    _require_import_version(target_db_url)

    # Read everything before creating or writing anything: a wrong file
    # (e.g. the master workbook as the input) fails here and leaves no DB.
    data = read_old_flextool(xlsm_path)
    _require_time_in_use(data, xlsm_path)
    sensitivities: dict[str, list[SensitivityOverride]] = {}
    if master:
        _require_master_workbook(master)
        sensitivities = read_old_flextool_sensitivities(master)
        master_uncached = uncached_formulas(master, ["Sensitivity definitions"])

    initialised_here = False
    sqlite_path = _sqlite_path_from_url(target_db_url)
    from pathlib import Path

    # Delete on failure only a file this import created (never a user's file).
    created_file = sqlite_path is not None and not (
        Path(sqlite_path).exists() and Path(sqlite_path).stat().st_size > 0)
    if _db_version(target_db_url) is None:
        if sqlite_path is None:
            raise ValueError(
                "Cannot auto-initialise a non-sqlite target; create the "
                f"database first: {target_db_url}"
            )
        template = package_data_path(OLD_FLEXTOOL_IMPORT_SCHEMA)
        logger.info("Initialising %s from frozen import template (v%d)",
                    target_db_url, OLD_FLEXTOOL_IMPORT_SCHEMA_VERSION)
        initialize_database(str(template), sqlite_path)
        initialised_here = True

    try:
        report = ImportReport()
        report.add("base", write_old_flextool_to_db(
            data, target_db_url, alternative_name=alternative_name, purge=purge,
            strict=strict,
        ))
        if master:
            counters = write_sensitivities_to_db(
                sensitivities, data, target_db_url,
                base_alternative=alternative_name, strict=strict,
            )
            counters.unmapped.extend(uncached_formula_items(master_uncached))
            report.add("sensitivities", counters)

        if migrate:
            logger.info("Migrating %s to the current schema version", target_db_url)
            migrate_database(target_db_url, keep_copy=not initialised_here)
            if initialised_here or purge:
                with open_database_mapping(target_db_url) as db:
                    report.markers_removed = sorted(
                        str(md["name"]) for md in db.get_items("metadata")
                        if str(md["name"]).startswith(BEHAVIOUR_CHANGE_MARKER_PREFIX))
                    if remove_behaviour_change_markers(db):
                        db.commit_session(
                            "Removed behaviour-change markers (new FlexTool 2 import)"
                        )
    except BaseException:
        if initialised_here and created_file and sqlite_path is not None:
            # A half-written database created here is worse than none.
            Path(sqlite_path).unlink(missing_ok=True)
        raise
    return report
