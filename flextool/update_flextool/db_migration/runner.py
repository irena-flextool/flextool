""":func:`migrate_database`: the frozen guard, the read-only checks and the walk over the steps."""
import contextlib
import logging
import sqlite3
from typing import Callable

from spinedb_api import import_data, to_database

from flextool.sqlite_url import sqlite_url_string
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration.common import (
    _already_applied,
    _commit_step,
    _not_renamed_later,
    _pre_v26_template,
    add_new_parameters,
    add_parameters_manual,
    add_value_list_manual,
    BEHAVIOUR_CHANGE_MARKER_PREFIX,
    FlexToolMigrationError,
    MigrationCancelled,
    remove_parameters_manual,
)
from flextool.update_flextool.db_migration.v85 import _migrate_v85_schema_batch
from flextool.update_flextool.db_migration.v86 import _migrate_v86_schema_batch
from flextool.update_flextool.db_migration.v87 import _migrate_v87_schema_batch
from flextool.update_flextool.db_migration.v88 import _migrate_v88_schema_batch
from flextool.update_flextool.db_migration.v89 import _migrate_v89_schema_batch
from flextool.update_flextool.db_migration.v90 import _migrate_v90_schema_batch
from flextool.update_flextool.db_migration.v91 import _migrate_v91_schema_batch
from flextool.update_flextool.db_migration.v01_v25 import (
    _migrate_v12,
    _migrate_v13,
    _migrate_v14,
    _migrate_v15,
    _migrate_v17,
    _migrate_v18,
    _migrate_v21,
    _migrate_v22,
    _migrate_v23,
    _migrate_v24,
    _migrate_v25,
    change_optional_output_type,
)
from flextool.update_flextool.db_migration.v26_v43 import (
    _migrate_v26,
    _migrate_v27,
    _migrate_v28,
    _migrate_v29,
    _migrate_v32,
    _migrate_v33,
    _migrate_v35,
    _migrate_v36,
    _migrate_v37,
    _migrate_v38,
    _migrate_v39,
    _migrate_v40,
    _migrate_v41,
    _migrate_v42,
    _migrate_v43,
)
from flextool.update_flextool.db_migration.v44_v49 import (
    _migrate_v44_parameter_groups,
    _migrate_v45_parameter_group_colors,
    _migrate_v46_use_row_scaling,
    _migrate_v47,
    _migrate_v48,
    _migrate_v49,
)
from flextool.update_flextool.db_migration.v50_v55 import (
    _migrate_v50_new_stepduration_to_solve,
    _migrate_v51_group_block_resolution,
    _migrate_v52_solver_selection,
    _migrate_v53_storage_binding_value_list,
    _migrate_v54_storage_binding_arrays_to_scalar,
    _migrate_v55_storage_binding_rename_and_extend,
)
from flextool.update_flextool.db_migration.v56_methods import _migrate_v56
from flextool.update_flextool.db_migration.v57_v69 import (
    _migrate_v57,
    _migrate_v58_carve_flowgroup_out_of_group,
    _migrate_v59,
    _migrate_v60_solve_decomposition,
    _migrate_v61,
    _migrate_v62_benders_rename,
    _migrate_v63_add_in_out_weight,
    _migrate_v64_add_solve_scaling,
    _migrate_v65_energy_and_capacity_margin_methods,
    _migrate_v66_energy_margin_adder,
    _migrate_v67_node_penalty_method,
    _migrate_v68_rp_group_flag,
    _migrate_v69_backfill_parameter_groups,
)
from flextool.update_flextool.db_migration.v70_v76 import (
    _migrate_v70_capacity_coefficient_descriptions,
    _migrate_v71_stochastic_invest_method,
    _migrate_v72_non_anticipativity_periods,
    _migrate_v73_non_anticipativity_invest_periods,
    _migrate_v74_construction_lead_time,
    _migrate_v75,
    _migrate_v76_dispatch_realization_method,
)
from flextool.update_flextool.db_migration.v77 import _migrate_v77_schema_batch
from flextool.update_flextool.db_migration.v78 import _migrate_v78_unit_prefixes
from flextool.update_flextool.db_migration.v79 import _migrate_v79_schema_batch
from flextool.update_flextool.db_migration.v80 import _migrate_v80_schema_batch
from flextool.update_flextool.db_migration.v81 import _migrate_v81_schema_batch
from flextool.update_flextool.db_migration.v82 import _migrate_v82_schema_batch
from flextool.update_flextool.db_migration.v83 import _migrate_v83_schema_batch
from flextool.update_flextool.db_migration.v84_branching import _migrate_v84_schema_batch


def migrate_database(
    database_path,
    up_to: int | None = None,
    *,
    progress_callback: Callable[[int, int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    allow_frozen: bool = False,
    backup: bool = True,
    keep_copy: bool = True,
):
    """Migrate a FlexTool database to a target schema version.

    A local file is migrated all or nothing: it is copied aside before the first step and copied back when any step
    fails or the migration is cancelled (:func:`~flextool.update_flextool.migration_backup.restored_on_failure`), so
    it is never left half migrated.  Of a symbolic link, the file behind it is migrated, and the link stays as it is.

    Args:
        database_path: Path or URL to the SQLite database.
        up_to: Target version to migrate to.  When ``None`` (the default),
            migrates all the way to :data:`FLEXTOOL_DB_VERSION`.
        progress_callback: Optional callable invoked BEFORE each step's
            logic runs with ``(current_version, target_version,
            next_version_being_applied)``.  Lets a GUI report which step
            is in progress.
        cancel_check: Optional callable returning ``True`` if the user
            has requested cancellation.  Checked at the top of each loop
            iteration, BEFORE step logic.  When True, raises
            :class:`MigrationCancelled`.  The check does not fire inside a step,
            so an in-flight commit always finishes before cancellation
            takes effect.
        allow_frozen: Migrate a database that carries the frozen marker
            (:mod:`flextool.update_flextool.frozen`); the marker is kept with
            its version part updated.  Without it, a frozen database older
            than this FlexTool raises
            :class:`~flextool.update_flextool.frozen.FrozenDatabaseError`
            before the file is opened, and a frozen database that is
            already current is left unchanged.
        backup: Copy a local file aside and restore it on failure (the default).  ``False`` only for a caller that
            holds its own backup of the file for the whole migration (the window's upgrade).
        keep_copy: Keep the pre-migration copy of a migration that crosses data version 85 as
            ``<db>.v<old version>.bak`` (the default).  ``False`` for a file the caller has just built (an
            import's own database, a repository tool's temporary file).

    Raises ``FileNotFoundError`` when *database_path* is neither a URL nor an existing ``.sqlite`` file (any case of
    the suffix), ``ValueError`` for an *up_to* above :data:`FLEXTOOL_DB_VERSION`, and
    :class:`~flextool.update_flextool.data_version.DataVersionError` for a database whose data version cannot be
    read or is newer than this FlexTool's (:class:`~flextool.update_flextool.data_version.NewerDataVersionError`;
    a local file is then not locked, copied or opened), and :class:`~flextool._errors.InputInUseError` for a local file that
    another program uses for half an hour, and :class:`~flextool.update_flextool.migration_backup.MigrationBackupError` for one that
    this user may not write or whose copy cannot be made.  The file is unchanged in each case.
    :class:`~flextool.update_flextool.migration_backup.OtherProgramError` when the migration did not complete and another program had
    saved in the file meanwhile: the file is half migrated, and the copy from before the migration is beside it.
    """
    from pathlib import Path

    from flextool.update_flextool.data_version import refuse_newer
    from flextool.update_flextool.frozen import FrozenCheckError, read_db_version_ro, sqlite_path_from
    from flextool.source_files import file_behind, missing_text
    from flextool.update_flextool.migrate_before_run import migration_lock, refuse_unwritable
    from flextool.update_flextool.migration_backup import refuse_kept_copy

    if up_to is not None and up_to > FLEXTOOL_DB_VERSION:
        raise ValueError(f"Cannot migrate {database_path} to data version {up_to}: this FlexTool has the steps up to "
                         f"version {FLEXTOOL_DB_VERSION}.")
    path = asked = sqlite_path_from(database_path)
    if path is not None and path.is_symlink():
        if not path.is_file():
            raise FileNotFoundError(missing_text(path))
        print(f"{path} is a link to {file_behind(path)}")
        path = file_behind(path)
        database_path = sqlite_url_string(path)
    if database_path.startswith('sqlite://') or database_path.startswith('http://'):
        mapping_name = database_path
    elif Path(database_path).is_file() and Path(database_path).suffix.lower() == ".sqlite":
        mapping_name = sqlite_url_string(database_path)
    else:
        raise FileNotFoundError(f"No sqlite file at {database_path} (FlexTool migrates .sqlite files).")

    # A database newer than this FlexTool is left as it is: no lock, no copy, no open for writing.
    local = path is not None and path.is_file()
    if local:
        version = read_db_version_ro(path)
        if version is not None:
            refuse_newer(version, str(path))

    # The frozen guard runs next, read-only, before anything can open the file with ``upgrade=True``.  A marker that
    # cannot be read now (another migration is committing, or the file is half migrated) is checked again under the
    # migration lock.
    try:
        proceed, frozen = _frozen_check(database_path, allow_frozen)
    except FrozenCheckError:
        if path is None:
            raise
        proceed, frozen = None, None
    if proceed is False:
        return

    # Every in-place migration of a local file holds ``<db>.migrate.lock``; the version is read again under it.  A
    # file that reads as current (read-only) needs no migration: it neither waits for the lock nor creates the file.
    if proceed is True and local:
        current = _current_version_ro(path, up_to)
        if current is not None:
            print(database_path + " already up-to-date at version " + str(current))
            return
    if local:
        refuse_unwritable(path)
    with migration_lock(path) if local else contextlib.nullcontext():
        if local:
            # Another migration may have migrated the file while this one waited.  Otherwise a pre-migration copy
            # left by an earlier migration may be the only intact original (the file may be half migrated, or
            # truncated by an interrupted restore, so that even the frozen check cannot read it): refuse, naming the
            # copy.  Checked only here, with the lock held: a migration in progress has its own copy beside the file.
            current = _current_version_ro(path, up_to)
            if current is not None:
                print(database_path + " already up-to-date at version " + str(current))
                return
            if backup:
                refuse_kept_copy(path, asked)
        if proceed is None:
            proceed, frozen = _frozen_check(database_path, allow_frozen)
            if proceed is False:
                return
        if local:
            _wait_until_free(path)
        from flextool.update_flextool.migration_backup import restored_on_failure

        with restored_on_failure(path, keep_copy=keep_copy) if backup and local else contextlib.nullcontext():
            if local:
                # Before the first spinedb_api open: it reads a list default stored as text as None (item 279).
                from flextool.update_flextool.list_default_repair import repair_list_defaults

                repair_list_defaults(path)
                current = _current_version_ro(path, up_to)
                if current is not None:
                    print(database_path + " already up-to-date at version " + str(current))
                    return
            else:
                logging.debug("%s is not a local file; list defaults not checked", database_path)
            _migrate_open(database_path, mapping_name, up_to, frozen, progress_callback, cancel_check)


def _wait_until_free(path) -> None:
    """Wait until no other program reads or writes the file *path*, with the words and the time of a run that waits for its
    input.  The steps below would wait as long for the lock of their commit, without a word."""
    from flextool.input_data._request import LONGEST_WAIT
    from flextool.input_data._when_free import when_free

    def attempt(seconds: float) -> None:
        with contextlib.closing(sqlite3.connect(path, timeout=seconds, isolation_level=None)) as connection:
            connection.execute("BEGIN EXCLUSIVE")
            connection.execute("ROLLBACK")

    try:
        when_free(path, LONGEST_WAIT, attempt)
    except sqlite3.Error as exc:        # no lock: a file that cannot be written or is damaged, which the migration itself tells
        logging.debug("%s cannot be locked: %s", path, exc)


def _current_version_ro(path, up_to: int | None) -> int | None:
    """The data version of *path* when it has nothing to migrate (read read-only), else ``None``.

    Nothing to do means: the current data version (and not below *up_to*), no list default stored as text that
    :func:`~flextool.update_flextool.list_default_repair.repair_list_defaults` repairs (checked first: the later
    probes parse defaults) and a current SpineDB schema revision.  Anything that cannot be read gives ``None``: it is
    decided under the lock.
    """
    from flextool.update_flextool.frozen import read_db_version_ro, schema_outdated_ro
    from flextool.update_flextool.list_default_repair import list_defaults_repairable_ro

    version = read_db_version_ro(path)
    if version != FLEXTOOL_DB_VERSION or (up_to is not None and up_to > version):
        return None
    if list_defaults_repairable_ro(path) or schema_outdated_ro(path):
        return None
    return version


def _frozen_check(database_path, allow_frozen: bool):
    """``(proceed, frozen marker)``: the frozen guard of :func:`migrate_database`; prints why it stops."""
    from flextool.update_flextool.frozen import FrozenDatabaseError, frozen_guard, is_current_ro, sqlite_path_from

    try:
        frozen = frozen_guard(database_path, allow_frozen=allow_frozen)
    except FrozenDatabaseError as exc:
        if exc.up_to_date:
            print(f"{database_path} is frozen ({exc.info.describe()}) and up to date; left unchanged")
            return False, None
        raise
    if frozen is not None and is_current_ro(sqlite_path_from(database_path)):
        # Even with allow_frozen, a frozen database that is current is not opened for writing.
        print(f"{database_path} is frozen ({frozen.describe()}) and up to date; left unchanged")
        return False, None
    return True, frozen


def _migrate_open(database_path, mapping_name, up_to, frozen, progress_callback, cancel_check) -> None:
    """The steps of :func:`migrate_database` on the opened database (the version is read here, under the lock)."""
    from flextool.update_flextool.data_version import db_data_version, refuse_newer
    from flextool.update_flextool.frozen import set_frozen_version

    # Without the filters of the address (Spine Toolbox): through them a step sees, and changes, only a part of the data.
    with open_database_mapping(mapping_name, create=False, upgrade=True, apply_filters=False) as db:
        version = db_data_version(db, database_path)
        refuse_newer(version, database_path)

        next_version = int(version) + 1
        new_version = up_to if up_to is not None else FLEXTOOL_DB_VERSION

        last_completed_version = int(version)
        while next_version <= new_version:
            if cancel_check is not None and cancel_check():
                raise MigrationCancelled("Migration cancelled")
            if progress_callback is not None:
                progress_callback(last_completed_version, new_version, next_version)
            _apply_step(db, next_version)
            _stage_version(db, next_version)
            last_completed_version = next_version
            next_version += 1

        if version < new_version:
            version_up = [["model", "version", new_version, None, VERSION_TEXT]]
            (num,log) = import_data(db, object_parameters = version_up)
            if frozen is not None:
                set_frozen_version(db, new_version)
            print(database_path+ " updated to version "+ str(new_version))
            _commit_step(db,"Updated Flextool data structure to version " + str(new_version))
        else:
            print(database_path+ " already up-to-date at version "+ str(version))


def _apply_step(db, next_version: int) -> None:
    """Run the migration step that brings the database from ``next_version - 1`` to *next_version* (not the stamp:
    :func:`_stage_version`)."""
    if 1 <= next_version <= 11 and _template_step_superseded(db, next_version):
        pass
    elif next_version == 1:
        add_new_parameters(db, _pre_v26_template('flextool_template_v2.json'))
    elif next_version == 2:
        add_new_parameters(db, _pre_v26_template('flextool_template_rolling_window.json'))
    elif next_version == 3:
        add_new_parameters(db, _pre_v26_template('flextool_template_lifetime_method.json'))
    elif next_version == 4:
        add_new_parameters(db, _pre_v26_template('flextool_template_drop_down.json'))
    elif next_version == 5:
        add_new_parameters(db, _pre_v26_template('flextool_template_optional_outputs.json'))
    elif next_version == 6:
        add_new_parameters(db, _pre_v26_template('flextool_template_default_value.json'))
    elif next_version == 7:
        add_new_parameters(db, _pre_v26_template('flextool_template_rolling_start_remove.json'))
    elif next_version == 8:
        add_new_parameters(db, _pre_v26_template('flextool_template_output_node_flows.json'))
    elif next_version == 9:
        add_new_parameters(db, _pre_v26_template('flextool_template_constant_default.json'))
    elif next_version == 10:
        add_new_parameters(db, _pre_v26_template('flextool_template_storage_binding_defaults.json'))
    elif next_version == 11:
        change_optional_output_type(db, _pre_v26_template('flextool_template_default_optional_output.json'))
    elif next_version == 12:
        _migrate_v12(db)
    elif next_version == 13:
        _migrate_v13(db)
    elif next_version == 14:
        _migrate_v14(db)
    elif next_version == 15:
        _migrate_v15(db)
    elif next_version == 16:
        add_parameters_manual(db, _not_renamed_later(db, 16, [
            ["group", "co2_max_period", None, None, "[tCO2] Annualized maximum limit for emitted CO2 in each period."]]))
    elif next_version == 17:
        _migrate_v17(db)
    elif next_version == 18:
        _migrate_v18(db)
    elif next_version == 19:
        remove_parameters_manual(db, [["constraint", "is_active"], ["reserve__upDown__unit__node", "is_active"]])
    elif next_version == 20:
        remove_parameters_manual(db, [["connection", "is_active"], ["node", "is_active"], ["unit", "is_active"], ["reserve__upDown__connection", "is_active"]])
    elif next_version == 21:
        _migrate_v21(db)
    elif next_version == 22:
        _migrate_v22(db)
    elif next_version == 23:
        _migrate_v23(db)
    elif next_version == 24:
        _migrate_v24(db)
    elif next_version == 25:
        _migrate_v25(db)
    elif next_version == 26:
        _migrate_v26(db)
    elif next_version == 27:
        _migrate_v27(db)
    elif next_version == 28:
        _migrate_v28(db)
    elif next_version == 29:
        _migrate_v29(db)
    elif next_version == 30:
        add_value_list_manual(db, [
            ["storage_binding_methods", "bind_using_blended_weights"],
        ])
    elif next_version == 31:
        add_value_list_manual(db, [
            ["storage_binding_methods", "bind_intraperiod_blocks"],
        ])
    elif next_version == 32:
        _migrate_v32(db)
    elif next_version == 33:
        _migrate_v33(db)
    elif next_version == 34:
        # New lifetime_method 'no_investment': asset retires after
        # lifetime (like reinvest_choice) but no further v_invest is
        # allowed once the first-period lifetime window has elapsed —
        # a one-shot investment, no rebuild. Motivating case: life-
        # extension refurbishments that cannot be physically repeated.
        add_value_list_manual(db, [
            ["lifetime_methods", "no_investment"],
        ])
    elif next_version == 35:
        _migrate_v35(db)
    elif next_version == 36:
        _migrate_v36(db)
    elif next_version == 37:
        _migrate_v37(db)
    elif next_version == 38:
        _migrate_v38(db)
    elif next_version == 39:
        _migrate_v39(db)
    elif next_version == 40:
        _migrate_v40(db)
    elif next_version == 41:
        _migrate_v41(db)
    elif next_version == 42:
        _migrate_v42(db)
    elif next_version == 43:
        _migrate_v43(db)
    elif next_version == 44:
        _migrate_v44_parameter_groups(db)
    elif next_version == 45:
        _migrate_v45_parameter_group_colors(db)
    elif next_version == 46:
        _migrate_v46_use_row_scaling(db)
    elif next_version == 47:
        _migrate_v47(db)
    elif next_version == 48:
        _migrate_v48(db)
    elif next_version == 49:
        _migrate_v49(db)
    elif next_version == 50:
        # Move new_stepduration from entity_class `timeset` to
        # entity_class `solve`.
        #
        # Pre-v50 semantics: new_stepduration was declared per
        # timeset, but FlexTool rejected any config where two
        # timesets used by the same solve carried different
        # new_stepduration values (see the "More than one
        # timeline in the solve or the same timeline with
        # different step durations in different timesets"
        # check in timeline_config.py).  So the parameter was
        # effectively solve-scoped already — this migration
        # makes the scope explicit.
        _migrate_v50_new_stepduration_to_solve(db)
    elif next_version == 51:
        # Group-level temporal resolution + decomposition schema
        # (Agent 1.1).  Adds two new parameters on entity_class
        # `group`:
        #
        # * ``new_stepduration`` — float, default None.  When set,
        #   members of this group (nodes / units / connections)
        #   operate at this stepduration, overriding the
        #   solve-level new_stepduration for those entities.
        #   Enables e.g. hourly electricity nodes alongside daily
        #   H2 nodes in the same solve.
        # * ``decomposition_method`` — enum string, default
        #   "none".  Reserved for Agent 3.2 (Lagrangian region
        #   decomposition); only the schema lands here.
        #
        # Also adds the ``decomposition_methods`` value list.
        _migrate_v51_group_block_resolution(db)
    elif next_version == 52:
        # Multi-solver dispatch (the polar-high multi-solver
        # handoff).  Adds seven new solver-selection
        # parameters on the ``solve`` entity so a user can choose
        # a solver per-solve (HiGHS stays default; Gurobi /
        # CPLEX / Xpress / COPT become opt-in via polar-high).
        # No LP / engine behaviour changes here — schema only.
        _migrate_v52_solver_selection(db)
    elif next_version == 53:
        # Storage-binding single-valued migration, schema part.
        # Wires the existing ``storage_binding_methods``
        # parameter_value_list to the ``node.storage_binding_method``
        # parameter_definition so Spine UI enforces the
        # enumeration and rejects free-form strings at edit
        # time.  The value-list members themselves were added in
        # v30 / v31 / ``update_timestructure``; this step only
        # closes the schema-level wiring.
        _migrate_v53_storage_binding_value_list(db)
    elif next_version == 54:
        # Storage-binding single-valued migration, data part.
        # Ports existing array-valued
        # ``node.storage_binding_method`` rows onto the new
        # single-string contract.  For each array, the highest
        # priority element present is picked (see
        # ``_STORAGE_BINDING_PRIORITY`` inside the step).  Rows
        # that are already scalar strings are left untouched.
        # Arrays whose contents are entirely outside the known
        # method set raise ``SpineDBAPIError`` naming the entity
        # — surface, don't guess.
        _migrate_v54_storage_binding_arrays_to_scalar(db)
    elif next_version == 55:
        # Storage-binding restructure — rename the
        # three legacy method names that v53/v54 left in the
        # value_list to their clean-set counterparts, drop the
        # legacy members, and add the four new members the
        # restructure introduces (two of which gain their
        # constraint implementations only in later phases).
        # Touches both parameter_value rows and the
        # ``storage_binding_methods`` parameter_value_list.
        _migrate_v55_storage_binding_rename_and_extend(db)
    elif next_version == 56:
        _migrate_v56(db)
    elif next_version == 57:
        _migrate_v57(db)
    elif next_version == 58:
        _migrate_v58_carve_flowgroup_out_of_group(db)
    elif next_version == 59:
        _migrate_v59(db)
    elif next_version == 60:
        _migrate_v60_solve_decomposition(db)
    elif next_version == 61:
        _migrate_v61(db)
    elif next_version == 62:
        _migrate_v62_benders_rename(db)
    elif next_version == 63:
        _migrate_v63_add_in_out_weight(db)
    elif next_version == 64:
        _migrate_v64_add_solve_scaling(db)
    elif next_version == 65:
        _migrate_v65_energy_and_capacity_margin_methods(db)
    elif next_version == 66:
        _migrate_v66_energy_margin_adder(db)
    elif next_version == 67:
        _migrate_v67_node_penalty_method(db)
    elif next_version == 68:
        _migrate_v68_rp_group_flag(db)
    elif next_version == 69:
        _migrate_v69_backfill_parameter_groups(db)
    elif next_version == 70:
        _migrate_v70_capacity_coefficient_descriptions(db)
    elif next_version == 71:
        _migrate_v71_stochastic_invest_method(db)
    elif next_version == 72:
        _migrate_v72_non_anticipativity_periods(db)
    elif next_version == 73:
        _migrate_v73_non_anticipativity_invest_periods(db)
    elif next_version == 74:
        _migrate_v74_construction_lead_time(db)
    elif next_version == 75:
        _migrate_v75(db)
    elif next_version == 76:
        _migrate_v76_dispatch_realization_method(db)
    elif next_version == 77:
        _migrate_v77_schema_batch(db)
    elif next_version == 78:
        _migrate_v78_unit_prefixes(db)
    elif next_version == 79:
        _migrate_v79_schema_batch(db)
    elif next_version == 80:
        _migrate_v80_schema_batch(db)
    elif next_version == 81:
        _migrate_v81_schema_batch(db)
    elif next_version == 82:
        _migrate_v82_schema_batch(db)
    elif next_version == 83:
        _migrate_v83_schema_batch(db)
    elif next_version == 84:
        _migrate_v84_schema_batch(db)
    elif next_version == 85:
        _migrate_v85_schema_batch(db)
    elif next_version == 86:
        _migrate_v86_schema_batch(db)
    elif next_version == 87:
        _migrate_v87_schema_batch(db)
    elif next_version == 88:
        _migrate_v88_schema_batch(db)
    elif next_version == 89:
        _migrate_v89_schema_batch(db)
    elif next_version == 90:
        _migrate_v90_schema_batch(db)
    elif next_version == 91:
        _migrate_v91_schema_batch(db)
    else:
        raise FlexToolMigrationError(f"There is no migration step to data version {next_version}.")


#: The description of ``model.version``, written with the stamp at the end of every migration.
VERSION_TEXT = "[version number] Data version of the database.\n- Constant."


def _template_step_superseded(db, version: int) -> bool:
    """Steps 1-11 import whole old templates.  On content from v12 on (``data_version.LATER_DEFINITIONS``) they would
    bring back what later steps removed or renamed: skip them (owner decision).  A stamp 0-10 there comes from a hand
    edit; a database without a stamp is refused there."""
    from flextool.update_flextool.data_version import LATER_DEFINITIONS

    for cls, name in LATER_DEFINITIONS:
        if db.get_item("parameter_definition", entity_class_name=cls, name=name):
            return _already_applied(version, f"{cls}.{name} (content from v12 on) is there")
    return False


def _stage_version(db, version: int) -> None:
    """Write ``model.version = version`` into the session after step *version*, without a commit of its own.

    The next commit carries it: the next step's first commit, or the final version commit.  A migration killed
    outright (no restore of the copy) thus leaves the stamp at most one step behind what was committed, and the rerun
    repeats only that step, which therefore must converge when its effect is already there (:func:`_already_applied`).
    """
    pdef = db.get_item("parameter_definition", entity_class_name="model", name="version")
    if pdef:
        val, typ = to_database(version)
        db.update_item("parameter_definition", id=pdef["id"], default_value=val, default_type=typ)
    else:
        import_data(db, object_parameters=[["model", "version", version, None, VERSION_TEXT]])


def remove_behaviour_change_markers(db) -> int:
    """Remove every ``flextool_behaviour_change:*`` metadata item from an
    open mapping (not committed).  Used by the tools that regenerate the
    repository's template, example and fixture JSONs: those are new
    databases, not upgraded ones, and must not print notices.  Returns the
    number removed."""
    ids = [md["id"] for md in db.get_items("metadata")
           if str(md["name"]).startswith(BEHAVIOUR_CHANGE_MARKER_PREFIX)]
    if ids:
        db.remove_items("metadata", *ids)
    return len(ids)


def migrate_repository_database(database_path: str) -> None:
    """Migrate a repository database (master template, canonical example,
    test fixture) and drop the behaviour-change markers the migration wrote.

    The one shared path of the tools that regenerate the repository's JSONs:
    a database built from those JSONs is new, so it must not carry markers
    (only upgraded user databases print behaviour-change notices).
    """
    migrate_database(database_path, keep_copy=False)
    url = database_path if "://" in database_path else sqlite_url_string(database_path)
    with open_database_mapping(url) as db:
        if remove_behaviour_change_markers(db):
            db.commit_session("Removed behaviour-change markers (repository database)")
