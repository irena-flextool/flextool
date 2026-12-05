"""How a FlexTool workbook becomes a database at the current data version: the one place that decides it.

:func:`plan_workbook_import` reads the workbook's format (:func:`~flextool.process_inputs.detect_excel_format`) and
returns a :class:`WorkbookImportPlan`: the template to initialise the database from, the version to migrate the
empty schema up to before the import (so the workbook's parameter names exist), the import command and whether a
migration to the current version follows it.  :func:`prepare_import_database` does the first two steps.  The
window runs the import command in a child process with its own job log; :func:`import_workbook` runs the whole
pipeline for the command line and Spine Toolbox (``flextool-read-tabular-input``).

- A self-describing workbook of the current version imports into the current schema.
- An older self-describing workbook imports into the v25 base migrated up to the workbook's version, then
  migrates to the current one.
- A FlexTool 3.x specification workbook (and a folder of its CSV files) imports into the v25 base, then migrates.
- A FlexTool 2.x ``.xlsm`` imports into its frozen import template; its importer migrates the result itself.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from flextool.process_inputs import CURRENT_FLEXTOOL_DB_VERSION, ExcelFormat, ExcelFormatInfo, detect_excel_format

#: The v25 schema the older workbooks import into (migrated up from there).
V25_TEMPLATE = "schemas/pre_v26/flextool_template_v25.json"
CURRENT_TEMPLATE = "schemas/spinedb_schema.json"


class UnknownWorkbook(ValueError):
    """The file is none of the workbook formats FlexTool reads."""


@dataclass(frozen=True)
class WorkbookImportPlan:
    """What :func:`plan_workbook_import` decided for one workbook."""

    info: ExcelFormatInfo
    #: The schema JSON (a package data path) the database is initialised from.
    template: str
    #: Migrate the empty schema up to this version before the import (``None``: no pre-migration).
    pre_migrate_to: int | None
    #: The module (``python -m``) that imports the workbook.
    module: str
    #: Migrate the database to the current version after the import.
    migrate_after: bool

    def import_args(self, source: Path | str, db_url: str, *, csv: bool = False) -> list[str]:
        """The import module's arguments for *source* (a workbook, or with *csv* a folder of 3.x CSV files)."""
        if self.module.endswith("cmd_read_self_describing_tabular_input"):
            return [str(source), db_url, "--keep-entities"]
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
    :class:`UnknownWorkbook` for a file that is none of FlexTool's workbook formats."""
    info = info if info is not None else detect_excel_format(path)
    if info.format == ExcelFormat.SELF_DESCRIBING:
        if info.version is None or info.version >= CURRENT_FLEXTOOL_DB_VERSION:
            return WorkbookImportPlan(info, CURRENT_TEMPLATE, None, _SELF_DESCRIBING, False)
        pre = info.version if info.version > 25 else None
        return WorkbookImportPlan(info, V25_TEMPLATE, pre, _SELF_DESCRIBING, True)
    if info.format == ExcelFormat.SPECIFICATION:
        return specification_plan()
    if info.format == ExcelFormat.OLD_V2:
        # The FlexTool 2.x importer writes the parameters of a frozen schema version, which the v25 base lacks;
        # it migrates the result to the current version after writing.
        from flextool.process_inputs.write_old_flextool_to_db import OLD_FLEXTOOL_IMPORT_SCHEMA

        return WorkbookImportPlan(info, OLD_FLEXTOOL_IMPORT_SCHEMA, None, _OLD_V2, False)
    raise UnknownWorkbook(
        f"FlexTool cannot tell which kind of FlexTool Excel '{Path(path).name}' is. It reads its own Excel files, "
        "FlexTool 3.x specification Excels and FlexTool 2.x .xlsm files.")


def prepare_import_database(plan: WorkbookImportPlan, db_path: Path | str) -> None:
    """Initialise *db_path* from the plan's template and migrate it up to the workbook's version."""
    from flextool._resources import package_data_path
    from flextool.update_flextool.db_migration import migrate_database
    from flextool.update_flextool.initialize_database import initialize_database

    template = package_data_path(plan.template)
    if not template.exists():
        raise FileNotFoundError(f"FlexTool's template file {template} is missing: update or reinstall FlexTool.")
    initialize_database(str(template), str(db_path))
    if plan.pre_migrate_to is not None:
        migrate_database(str(db_path), up_to=plan.pre_migrate_to)


def import_workbook(source: Path | str, target: Path | str, *, csv: bool = False) -> None:
    """Replace the database *target* (created when missing) by the workbook *source* (or with *csv* a folder of
    FlexTool 3.x CSV files) at the current data version, as the window's conversion makes it: the plan's template,
    the pre-migration, the import, the migration.  The database is built next to *target* and moved over it only
    when every step succeeded; *target* is untouched otherwise.  A workbook of no format FlexTool recognises is
    read as a FlexTool 3.x specification workbook (what this command always read; such a workbook may lack its
    ``version`` sheet).  Raises ``RuntimeError`` naming the step that failed."""
    from flextool._child_python import child_env, python_module_argv
    from flextool.sqlite_url import sqlite_url_string
    from flextool.update_flextool.db_migration import migrate_database

    target = Path(target)
    if csv:
        plan = specification_plan()
    else:
        try:
            plan = plan_workbook_import(source)
        except UnknownWorkbook:
            print(f"{Path(source).name} is not a workbook FlexTool recognises by its version sheet: reading it as a "
                  "FlexTool 3.x specification workbook.")
            plan = specification_plan()
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.with_name(f"{target.stem}.import.sqlite")
    work.unlink(missing_ok=True)        # a leftover of an earlier failed import
    try:
        prepare_import_database(plan, work)
        argv = python_module_argv(plan.module, *plan.import_args(source, sqlite_url_string(work), csv=csv))
        done = subprocess.run(argv, env=child_env(), check=False)
        if done.returncode != 0:
            raise RuntimeError(f"The import of {Path(source).name} failed (exit code {done.returncode}); "
                               f"{target.name} was not changed.")
        if plan.migrate_after:
            migrate_database(str(work), keep_copy=False)
        os.replace(work, target)
    finally:
        work.unlink(missing_ok=True)
