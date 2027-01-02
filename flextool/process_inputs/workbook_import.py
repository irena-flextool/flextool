"""How a FlexTool workbook becomes a database at the current data version: the one place that decides it.

:func:`plan_workbook_import` reads the workbook's format (:func:`~flextool.process_inputs.detect_excel_format`) and
returns a :class:`WorkbookImportPlan`: the template to initialise the database from, the version to migrate the
empty schema up to before the import (so the workbook's parameter names exist), the import command and whether a
migration to the current version follows it.  :func:`prepare_import_database` does the first two steps.  The
window runs the import command in a child process with its own job log; :func:`import_workbook` runs the whole
pipeline for the command line and Spine Toolbox (``flextool-read-tabular-input``).

- A self-describing workbook of the current version imports into the current schema, with the database extensions
  the workbook lists (``ExcelFormatInfo.extensions``; a workbook from before the list: every extension).  The
  importer installs any further extension whose values the workbook holds.
- An older self-describing workbook imports into the v25 base migrated up to the workbook's version, then
  migrates to the current one.  Its importer is told the target is new (``--new-target``): a workbook of data
  version 88 or later then leaves out the extensions it neither lists nor holds values of (the pre-migration
  through 88 marked every extension), so it keeps its extensions as a current workbook does.
- A FlexTool 3.x specification workbook (and a folder of its CSV files) imports into the v25 base, then migrates.
- A FlexTool 2.x ``.xlsm``: its importer initialises the database from its own frozen import template and
  migrates the result itself (no template here, so the importer knows the file is its own).
- A workbook of the old-format export (removed) is refused: no FlexTool reads that layout back.

An import builds a database of its own, so its migrations keep no pre-migration copy (``keep_copy=False``).
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from flextool.cli._console import run_step
from flextool.input_writer import WAIT_S
from flextool.process_inputs import CURRENT_FLEXTOOL_DB_VERSION, ExcelFormat, ExcelFormatInfo, detect_excel_format
from flextool.process_inputs.refused_items import EXIT_REFUSED, SKIP_REFUSED
from flextool.update_flextool.extensions import extension_names

#: The v25 schema the older workbooks import into (migrated up from there).
V25_TEMPLATE = "schemas/pre_v26/flextool_template_v25.json"
CURRENT_TEMPLATE = "schemas/spinedb_schema.json"


class UnknownWorkbook(ValueError):
    """The file is none of the workbook formats FlexTool reads."""


class WorkbookVersionError(UnknownWorkbook):
    """A FlexTool workbook whose data version cannot be read, is newer than this FlexTool's, or is not that of the
    database it would be written into (:func:`refuse_other_version`): it is not imported."""


class OldExportWorkbook(UnknownWorkbook):
    """A workbook the old-format export wrote: FlexTool cannot read it back (:func:`old_export_message`)."""


class FrozenTarget(RuntimeError):
    """The database an import would replace is frozen, or it cannot be read whether it is."""


class RefusedItems(RuntimeError):
    """The import wrote nothing because the database refuses some items of the workbook; it has listed them."""


def refuse_frozen_target(target: Path, source: str) -> None:
    """Raise :class:`FrozenTarget` when *target* is a frozen database: an import (of *source*, named in the
    message) replaces its data.  A file that stays in use for half a minute is a ``FlexToolConfigError``."""
    from flextool.input_data._when_free import when_free
    from flextool.update_flextool.frozen import FrozenCheckError, FrozenInfo, lock_wait, read_frozen

    def marker(seconds: float) -> FrozenInfo | None:
        with lock_wait(seconds):
            return read_frozen(target)

    if not target.is_file():
        return
    try:
        frozen = when_free(target, WAIT_S, marker)
    except FrozenCheckError as exc:
        raise FrozenTarget(f"{target.name} could not be read ({exc.reason}).  It was not changed.") from exc
    if frozen is not None:
        raise FrozenTarget(
            f"{target.name} is frozen ({frozen.describe()}): FlexTool does not replace the data of a frozen "
            f"database. Read {source} into another database file, or unfreeze this one first: "
            f"flextool-freeze \"{target}\" --unfreeze")


def refuse_other_version(source: Path | str, info: ExcelFormatInfo, db_url: str) -> None:
    """Raise :class:`WorkbookVersionError` when the workbook *source* (its format *info*) and the database *db_url* that it
    would be written into as it is are at different data versions: a parameter can have another name in one of them, and
    an entity without a value another default.  A workbook without a readable version passes.  A database that cannot be opened,
    or stays in use for half a minute, is a ``FlexToolConfigError``."""
    from spinedb_api.filters.tools import clear_filter_configs

    from flextool.input_data._when_free import when_free
    from flextool.update_flextool.data_version import stored_data_version
    from flextool.update_flextool.db_handle import open_read_only

    if info.version is None:
        return
    database = clear_filter_configs(db_url)

    def read(seconds: float) -> int:
        with open_read_only(database, seconds) as (db, _instructions):
            return stored_data_version(db, db_url)

    version = when_free(database, WAIT_S, read)
    if info.version == version:
        return
    if info.version < version:
        advice = ("To replace the data of the database by the workbook, use flextool-read-tabular-input, which upgrades it. "
                  "To add its data to the database, first bring the workbook to the current version: \"Update to current "
                  "version\" in the right-click menu of the input source in the FlexTool window.")
    else:
        advice = "Migrate the database first (flextool-migrate-database)."
    raise WorkbookVersionError(
        f"The workbook '{Path(source).name}' is of FlexTool data version {info.version} and the database is at {version}: "
        f"names and defaults of parameters can differ between them. Nothing was imported. {advice}")


@dataclass(frozen=True)
class WorkbookImportPlan:
    """What :func:`plan_workbook_import` decided for one workbook."""

    info: ExcelFormatInfo
    #: The schema JSON (a package data path) the database is initialised from; ``None``: the importer does it.
    template: str | None
    #: Migrate the empty schema up to this version before the import (``None``: no pre-migration).
    pre_migrate_to: int | None
    #: The module (``python -m``) that imports the workbook.
    module: str
    #: Migrate the database to the current version after the import.
    migrate_after: bool
    #: The extensions the database is initialised with from the current template (``None``: every extension).
    extensions: frozenset[str] | None = None

    def import_args(self, source: Path | str, db_url: str, *, csv: bool = False, skip_refused: bool = False) -> list[str]:
        """The import module's arguments for *source* (a workbook, or with *csv* a folder of 3.x CSV files).
        *skip_refused* (a self-describing workbook): write what the database takes."""
        if self.module.endswith("cmd_read_self_describing_tabular_input"):
            return [str(source), db_url, "--keep-entities", "--new-target", *([SKIP_REFUSED] if skip_refused else [])]
        if self.module.endswith("cmd_read_tabular_input"):
            flag = "--csv-directory-path" if csv else "--tabular-file-path"
            return [db_url, flag, str(source), "--migration-follows"]
        return [str(source), db_url]


_SELF_DESCRIBING = "flextool.cli.cmd_read_self_describing_tabular_input"
_SPECIFICATION = "flextool.cli.cmd_read_tabular_input"
_OLD_V2 = "flextool.cli.cmd_read_old_flextool"


def specification_plan() -> WorkbookImportPlan:
    """The plan of a FlexTool 3.x specification workbook or CSV folder (the v25 base, then migrated)."""
    return WorkbookImportPlan(ExcelFormatInfo(ExcelFormat.SPECIFICATION, 25), V25_TEMPLATE, None, _SPECIFICATION,
                              True)


def plan_workbook_import(path: Path | str, info: ExcelFormatInfo | None = None) -> WorkbookImportPlan:
    """The import plan of the workbook *path* (*info*: its format when already detected).  Raises
    :class:`UnknownWorkbook` for a file that is none of FlexTool's workbook formats, its subclass
    :class:`OldExportWorkbook` for a workbook of the old-format export, and its subclass
    :class:`WorkbookVersionError` for a FlexTool workbook whose data version cannot be read or is newer than this
    FlexTool's (the rule of :mod:`flextool.update_flextool.data_version`)."""
    from flextool.process_inputs import old_export_message
    from flextool.update_flextool.data_version import newer_version_message

    info = info if info is not None else detect_excel_format(path)
    if info.format == ExcelFormat.SELF_DESCRIBING:
        if info.version is None:
            raise WorkbookVersionError(
                f"The FlexTool data version of the workbook '{Path(path).name}' cannot be read (the version cell of "
                "its navigate or version sheet is empty or not a whole number), so FlexTool cannot tell which "
                "parameter names it uses. Export the workbook again from its database, or write its data version "
                "back into that cell.")
        if info.version > CURRENT_FLEXTOOL_DB_VERSION:
            raise WorkbookVersionError(newer_version_message(info.version, f"The workbook '{Path(path).name}'"))
        if info.version == CURRENT_FLEXTOOL_DB_VERSION:
            known = None if info.extensions is None else info.extensions & set(extension_names())
            return WorkbookImportPlan(info, CURRENT_TEMPLATE, None, _SELF_DESCRIBING, False, known)
        pre = info.version if info.version > 25 else None
        return WorkbookImportPlan(info, V25_TEMPLATE, pre, _SELF_DESCRIBING, True)
    if info.format == ExcelFormat.OLD_EXPORT:
        raise OldExportWorkbook(old_export_message(Path(path).name))
    if info.format == ExcelFormat.SPECIFICATION:
        return specification_plan()
    if info.format == ExcelFormat.OLD_V2:
        # The FlexTool 2.x importer writes the parameters of a frozen schema version, which the v25 base lacks:
        # it initialises a missing target from that schema and migrates the result to the current version.
        return WorkbookImportPlan(info, None, None, _OLD_V2, False)
    raise UnknownWorkbook(
        f"FlexTool cannot tell which kind of FlexTool Excel '{Path(path).name}' is. It reads its own Excel files, "
        "FlexTool 3.x specification Excels and FlexTool 2.x .xlsm files.")


def prepare_import_database(plan: WorkbookImportPlan, db_path: Path | str) -> None:
    """Initialise *db_path* from the plan's template (the current one with the plan's extensions) and migrate it up to
    the workbook's version (nothing for a plan whose importer initialises its own target)."""
    from flextool._resources import package_data_path
    from flextool.update_flextool.db_migration import migrate_database
    from flextool.update_flextool.initialize_database import initialize_database

    if plan.template is None:
        return
    template = package_data_path(plan.template)
    if not template.exists():
        raise FileNotFoundError(f"FlexTool's template file {template} is missing: update or reinstall FlexTool.")
    initialize_database(str(template), str(db_path),
                        extensions=plan.extensions if plan.template == CURRENT_TEMPLATE else None)
    if plan.pre_migrate_to is not None:
        migrate_database(str(db_path), up_to=plan.pre_migrate_to, keep_copy=False)


#: Seconds to wait for a program that is writing to the database (:func:`_put_in_place`).
_BUSY_TIMEOUT_S = 5.0


def _put_in_place(work: Path, target: Path) -> None:
    """Make the database *work* the content of *target*: moved over it or, where Windows refuses that because a program has
    *target* open, written into it in one transaction.  The program can be the Spine DB server that Spine Toolbox holds on
    the target of this very step, so closing it is no way out."""
    try:
        os.replace(work, target)
        return
    except PermissionError:
        if not target.is_file():
            raise
    with closing(sqlite3.connect(work)) as new, closing(sqlite3.connect(target, timeout=_BUSY_TIMEOUT_S)) as held:
        held.execute("BEGIN IMMEDIATE")     # (the copy below would wait without end for a program that is writing)
        held.rollback()
        new.backup(held)


def replace_database(work: Path, target: Path) -> None:
    """Put the complete database *work* into the place of *target* (:func:`_put_in_place`); ``RuntimeError`` with what the user can
    do when *target* stays as it was."""
    try:
        _put_in_place(work, target)
    except (OSError, sqlite3.Error) as exc:
        raise RuntimeError(f"{target.name} could not be replaced ({getattr(exc, 'strerror', None) or exc}): close the programs "
                           "that use it and run the step again; it was not changed.") from exc


def import_workbook(source: Path | str, target: Path | str, *, csv: bool = False, skip_refused: bool = False) -> None:
    """Replace the database *target* (created when missing) by the workbook *source* (or with *csv* a folder of
    FlexTool 3.x CSV files) at the current data version, as the window's conversion makes it: the plan's template,
    the pre-migration, the import, the migration.  The database is built next to *target* and moved over it only
    when every step succeeded; *target* is untouched otherwise.  A frozen *target* is refused before anything is
    built.  The database's metadata is the new one's (its behaviour-change markers describe the data it now holds).
    A workbook of no format FlexTool recognises is read as a FlexTool 3.x specification workbook (what this command
    always read; such a workbook may lack its ``version`` sheet).  A FlexTool workbook whose data version cannot be
    read or is newer than this FlexTool's is refused, and so is a workbook of the old-format export.  When the
    database refuses items of a self-describing workbook, the import asks in a terminal whether to write the rest;
    *skip_refused* writes it without asking (:mod:`~flextool.process_inputs.refused_items`).  Raises ``RuntimeError`` naming the step that failed
    (a :class:`FrozenTarget` for a frozen target, :class:`RefusedItems` for a workbook with refused items)."""
    from flextool._child_python import child_env, python_module_argv
    from flextool.sqlite_url import sqlite_url_string
    from flextool.update_flextool.db_migration import migrate_database

    target = Path(target)
    refuse_frozen_target(target, "the workbook")
    if csv:
        plan = specification_plan()
    else:
        try:
            plan = plan_workbook_import(source)
        except (WorkbookVersionError, OldExportWorkbook) as exc:
            raise RuntimeError(f"{exc} {target.name} was not changed.") from None
        except UnknownWorkbook:
            print(f"{Path(source).name} is not a workbook FlexTool recognises by its version sheet: reading it as a "
                  "FlexTool 3.x specification workbook.")
            plan = specification_plan()
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.with_name(f"{target.stem}.import.sqlite")
    work.unlink(missing_ok=True)        # a leftover of an earlier failed import
    try:
        prepare_import_database(plan, work)
        argv = python_module_argv(plan.module, *plan.import_args(source, sqlite_url_string(work), csv=csv, skip_refused=skip_refused))
        returncode = run_step(argv, child_env())
        if returncode == EXIT_REFUSED and plan.module == _SELF_DESCRIBING:
            raise RefusedItems(f"{target.name} was not changed.")
        if returncode != 0:
            raise RuntimeError(f"The import of {Path(source).name} failed (exit code {returncode}); "
                               f"{target.name} was not changed.")
        if plan.migrate_after:
            migrate_database(str(work), keep_copy=False)
        replace_database(work, target)
    finally:
        work.unlink(missing_ok=True)
