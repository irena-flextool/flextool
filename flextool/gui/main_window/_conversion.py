"""Conversion between xlsx and sqlite, the xlsx version update, CLI and auxiliary jobs, pre-conversion before a run and
file conflicts.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

import hashlib
import os
import queue
import sys
import threading
from collections.abc import Iterable
from pathlib import Path

from flextool._child_python import SAFE_PATH_FLAG, pip_env
from flextool import project_paths, source_files
from flextool.gui.project_utils import get_projects_dir
from flextool.gui.data_models import ScenarioInfo
from flextool.gui.dialogs import message_box
from flextool.gui.error_handling import safe_callback
from flextool.run_input import input_address
from flextool.sqlite_url import sqlite_url_string
from flextool.gui.main_window._helpers import _DOCS_EXCEL, _DOCS_TROUBLESHOOTING, logger


def _unlink_sqlite(db_path: Path) -> None:
    """Delete an SQLite file and its WAL/SHM journals, retrying on Windows lock errors.

    On Windows, SQLAlchemy's connection pool may briefly hold file handles
    after a ``DatabaseMapping`` context manager exits (the engine is not
    disposed in ``__exit__``).  A short retry loop lets the GC and OS
    release the handles before we give up.
    """
    import gc
    import time

    for path in (db_path, db_path.with_suffix(".sqlite-wal"), db_path.with_suffix(".sqlite-shm")):
        if not path.exists():
            continue
        for attempt in range(5):
            try:
                path.unlink()
                break
            except PermissionError:
                if attempt == 4:
                    raise
                gc.collect()
                time.sleep(0.5)


def migrate_new_database_cmd(db_path: Path | str) -> list[str]:
    """The child command that migrates the database *db_path* an import has just built to the current version
    (``flextool-migrate-database --new-database``): run as a step of the job, so the notes the migration steps print
    (values they moved or removed) are in the job's log."""
    return [sys.executable, SAFE_PATH_FLAG, "-m", "flextool.cli.cmd_migrate_database", str(db_path), "--new-database"]


def export_flag_args(flags: Iterable[str]) -> list[str]:
    """The export flags *flags* (names of ``read_self_describing_excel.EXPORT_FLAGS``) as arguments of
    ``cmd_export_to_tabular``."""
    return [f"--{flag.replace('_', '-')}" for flag in flags]


#: How many lines of the list of refused items the dialog shows, and how many characters of a line (one fault can have many cells).
_MOST_REFUSED = 200
_LONGEST_REFUSED = 400


def _refused_for_dialog(lines: list[str]) -> list[str]:
    """The *lines* of the import's list as the dialog shows them, shortened where there is too much for it."""
    half = _LONGEST_REFUSED // 2
    short = [line.strip().removeprefix("- ") for line in lines[:_MOST_REFUSED]]
    short = [line if len(line) <= _LONGEST_REFUSED else f"{line[:half]} ... {line[-half:]}" for line in short]
    if len(lines) > _MOST_REFUSED:
        short.append(f"... and {len(lines) - _MOST_REFUSED} more lines")
    if len(lines) > _MOST_REFUSED or any(" ... " in line for line in short):
        short.append("The log of the job has the whole list.")
    return short


def import_asking(window, mgr, job, cmd: list[str], source_name: str, cwd: Path) -> int:
    """Run the import *cmd* of the workbook *source_name* as a step of *job*, in the job's thread; its exit code.  When the
    database refuses some of its items, the import has written nothing: the user is asked whether to write the rest,
    and a yes runs it once more without them."""
    from flextool.process_inputs.refused_items import EXIT_REFUSED, SKIP_REFUSED, of_output

    lines: list[str] = []
    returncode = mgr.stream_child(job, cmd, cwd=cwd, on_line=lines.append)
    refused = of_output(lines) if returncode == EXIT_REFUSED else None
    if refused is None:
        return returncode
    answer: queue.Queue[bool] = queue.Queue()
    window.post_to_main(_ask_about_refused, window, source_name, refused, answer)
    if not answer.get():
        return returncode
    mgr.append_stdout(job.job_id, "\nWriting the rest without the refused items.")
    return mgr.stream_child(job, [*cmd, SKIP_REFUSED], cwd=cwd)


def _ask_about_refused(window, source_name: str, refused: list[str], answer: queue.Queue[bool]) -> None:
    """Ask whether the rest of the workbook is written without the *refused* items (the list of the import), and put the
    answer into *answer*, for which the job waits."""
    wanted = False
    try:
        _first, *items, rest = refused              # (the items left out with the refused ones have a line above them)
        wanted = message_box.ask(
            window, "Write the rest of the workbook?", f"The database refuses some items of '{source_name}':",
            message_box.all_names(_refused_for_dialog(items)), rest,
            "Until you answer, nothing is written.  With Cancel nothing is written at all: correct the workbook and try again.",
            buttons=(("Write the rest", "rest"), ("Cancel", None)), kind="danger", docs=_DOCS_EXCEL,
        ) == "rest"
    finally:
        answer.put(wanted)


class ConversionMixin:
    """The main window's file conversions and auxiliary jobs."""

    # ── Convert button handler ──────────────────────────────────────

    @safe_callback
    def _on_convert_source(self) -> None:
        """Convert the selected input source: a workbook (xlsx, ods) to sqlite, a database to xlsx."""
        if not self.input_source_mgr or not self.current_project:
            return

        selected = self._get_selected_sources()
        if len(selected) != 1:
            return

        source, _status = selected[0]
        if source.external_rel_path:
            return  # an external file is converted in its own folder by hand, never moved into the project
        source_name = source.name

        if source.kind.converts_to == "database":
            self._convert_xlsx_to_sqlite(source_name)
        elif source.kind.converts_to == "workbook":
            self._convert_sqlite_to_xlsx(source_name)

    # ── Conversion: xlsx → sqlite ────────────────────────────────

    def _convert_xlsx_to_sqlite(
        self, source_name: str, confirm: bool = True,
        copied_to_input_sources: bool = False,
    ) -> None:
        """Convert an xlsx input source to sqlite format via subprocess.

        Args:
            source_name: Name of the xlsx file in ``input_sources/``.
            confirm: If True (default), ask the user to confirm before
                converting.  Set to False when the caller has already
                obtained confirmation (e.g. from the add-dialog).
            copied_to_input_sources: True when the file was just copied into
                ``input_sources/`` (the add-dialog copy option), so the log
                opens by stating that.
        """
        project_path = get_projects_dir() / self.current_project
        input_dir = project_path / "input_sources"
        xlsx_path = input_dir / source_name

        if not xlsx_path.exists():
            self._tell_file_missing(xlsx_path)
            return

        stem = Path(source_name).stem
        target_sqlite = input_dir / f"{stem}.sqlite"

        # Ask first: the conflict answer below replaces or renames a file, which a Cancel here must not do.
        if confirm and message_box.ask(
            self, "Convert to a database?",
            f"'{source_name}' becomes a database input source. The Excel file is moved to the 'converted' "
            "folder, so nothing is lost.",
            buttons=(("Convert", "convert"), ("Cancel", None)), docs=_DOCS_EXCEL,
        ) != "convert":
            return

        # Check if target already exists in input_sources/
        if not self._resolve_file_conflict(target_sqlite):
            return

        # Convert into a working file that lives OUTSIDE input_sources/ (the
        # only directory the input-source scan reads), then publish it to the
        # real name with an atomic rename once it is fully imported and
        # migrated.  Until then a refresh can never see — and therefore never
        # open — a half-written database underneath the migration.  Same
        # filesystem (both under the project) keeps the rename atomic.
        work_dir = project_path / "intermediate"
        work_dir.mkdir(parents=True, exist_ok=True)
        work_sqlite = work_dir / f"{stem}.convert.sqlite"
        work_sqlite.unlink(missing_ok=True)  # clear any leftover from a crash
        target_db_url = sqlite_url_string(work_sqlite)

        # Detect Excel format / version and initialize DB with the right template
        from flextool.process_inputs import (
            detect_excel_format, ExcelFormat, CURRENT_FLEXTOOL_DB_VERSION,
            MIN_SUPPORTED_SPECIFICATION_VERSION,
            read_specification_changelog_version,
            unsupported_specification_message,
        )
        info = detect_excel_format(xlsx_path)

        # Reject specification Excels whose template layout predates the
        # importer before doing any work (clean message instead of a buried
        # subprocess failure).
        changelog_version: int | None = None
        if info.format == ExcelFormat.SPECIFICATION:
            changelog_version = read_specification_changelog_version(xlsx_path)
            if (
                changelog_version is not None
                and changelog_version < MIN_SUPPORTED_SPECIFICATION_VERSION
            ):
                message_box.tell(
                    self, "This Excel layout is too old to import",
                    unsupported_specification_message(changelog_version),
                    kind="error", docs=_DOCS_EXCEL,
                )
                return

        # The template, the pre-migration, the importer and the final migration of this workbook's format.
        from flextool.process_inputs.workbook_import import (
            UnknownWorkbook, plan_workbook_import, prepare_import_database,
        )
        try:
            plan = plan_workbook_import(xlsx_path, info)
        except UnknownWorkbook as exc:
            message_box.tell(self, "FlexTool does not recognise this Excel file", str(exc), kind="error",
                             docs=_DOCS_EXCEL)
            return
        needs_migration = plan.migrate_after

        # Narrate the plan so the log explains what is happening.
        plan_lines: list[str] = []
        if copied_to_input_sources:
            plan_lines.append(
                f"'{source_name}' copied to the input_sources folder."
            )
        if info.format == ExcelFormat.SPECIFICATION:
            detected = f"v{changelog_version}" if changelog_version is not None else "an older version"
            plan_lines += [
                f"Detected FlexTool specification (3.x) input, layout {detected}.",
                "Step 1: import to SQLite using the legacy (pre-v25) importer.",
                f"Step 2: migrate the database to the current version "
                f"({CURRENT_FLEXTOOL_DB_VERSION}).",
            ]
        elif info.format == ExcelFormat.OLD_V2:
            plan_lines += [
                "Detected FlexTool 2.x (.xlsm) input.",
                "Step 1: import to SQLite using the FlexTool 2.x importer.",
                f"Step 2: migrate the database to the current version "
                f"({CURRENT_FLEXTOOL_DB_VERSION}).",
            ]
        elif needs_migration:
            ver = f"v{info.version}" if info.version is not None else "an older version"
            plan_lines += [
                f"Detected self-describing input ({ver}).",
                "Step 1: import to SQLite.",
                f"Step 2: migrate the database to the current version "
                f"({CURRENT_FLEXTOOL_DB_VERSION}).",
            ]
        else:
            plan_lines += ["Detected current-version input; importing to SQLite."]
        intro = "\n".join(plan_lines)

        # The final migration to current happens after the import (_run_conversion_subprocess).
        try:
            prepare_import_database(plan, work_sqlite)
        except FileNotFoundError as exc:
            message_box.tell(
                self, "FlexTool's template file is missing",
                f"{exc} The installation may be incomplete.", kind="error", docs=_DOCS_TROUBLESHOOTING,
            )
            return

        cmd = [sys.executable, SAFE_PATH_FLAG, "-m", plan.module, *plan.import_args(xlsx_path, target_db_url)]
        if info.format == ExcelFormat.OLD_V2:
            # The sensitivities must be written before the migration, inside
            # the same import, so the optional master workbook is asked now.
            from flextool.gui.dialogs.add_dialog import ask_old_flextool_master
            master_path = ask_old_flextool_master(
                self, xlsx_path.parent, self.winfo_width(),
                self.winfo_screenheight(),
            )
            if master_path is False:
                work_sqlite.unlink(missing_ok=True)
                return
            if master_path is not None:
                cmd += ["--master", str(master_path)]

        # Build version note for the log window.  For specification Excels the
        # meaningful version is the changelog (layout) version, not info.version
        # (which is the fixed v25 schema they import against).
        version_note: str | None = None
        layout_version = (
            changelog_version if info.format == ExcelFormat.SPECIFICATION
            else info.version
        )
        if layout_version is not None and layout_version < CURRENT_FLEXTOOL_DB_VERSION:
            version_note = (
                f"Note: the source Excel '{source_name}' uses the older v{layout_version} "
                f"input layout; it has been moved to the 'converted' folder. The "
                f"imported database has been migrated to the current FlexTool version "
                f"(v{CURRENT_FLEXTOOL_DB_VERSION}). To get an Excel in the current "
                f"format, export this database back to xlsx."
            )

        self._run_conversion_subprocess(
            cmd, source_name, xlsx_path, work_sqlite,
            f"Convert: {source_name} \u2192 sqlite",
            migrate_db_path=str(work_sqlite) if needs_migration else None,
            version_note=version_note,
            publish_path=target_sqlite,
            intro=intro,
        )

    # ── Update xlsx version via round-trip ───────���──────────────

    def _update_xlsx_version(self, source_name: str) -> None:
        """Migrate an older xlsx to the current version in-place.

        Round-trips through a temporary SQLite database:
        old xlsx → temp sqlite (import + migrate) → updated xlsx.  The workbook as it was is kept beside it as
        ``<stem>.v<version>.bak.xlsx`` (``migration_backup.kept_workbook_path``; not listed as an input source), and
        the export writes a work file in ``intermediate/`` that replaces the workbook only when it is complete.  It
        leaves out the empty sheets and columns when the export of the old workbook did (``info.export_flags``).
        """
        from flextool.gui.execution_manager import JobType
        from flextool.process_inputs import (
            detect_excel_format, ExcelFormat, CURRENT_FLEXTOOL_DB_VERSION,
        )
        from flextool.process_inputs.workbook_import import (
            UnknownWorkbook, plan_workbook_import, prepare_import_database,
        )

        project_path = get_projects_dir() / self.current_project
        input_dir = project_path / "input_sources"
        xlsx_path = input_dir / source_name

        if not xlsx_path.exists():
            self._tell_file_missing(xlsx_path)
            return

        info = detect_excel_format(xlsx_path)
        flextool_root = Path.cwd()  # subprocess cwd — user workspace, formerly the repo root
        try:
            plan = plan_workbook_import(xlsx_path, info)
        except UnknownWorkbook as exc:
            message_box.tell(self, "FlexTool does not recognise this Excel file", str(exc), kind="error",
                             docs=_DOCS_EXCEL)
            return
        if info.format == ExcelFormat.SELF_DESCRIBING and not plan.migrate_after:
            return      # already current: nothing to do

        # Create a temporary directory for the intermediate sqlite
        import tempfile
        tmp_dir = Path(tempfile.mkdtemp(prefix="flextool_update_"))
        tmp_sqlite = tmp_dir / "temp_import.sqlite"
        tmp_db_url = sqlite_url_string(tmp_sqlite)
        import_cmd = [sys.executable, SAFE_PATH_FLAG, "-m", plan.module, *plan.import_args(xlsx_path, tmp_db_url)]

        # The export's work file: on the project's file system, so it replaces the workbook in one rename.
        work_dir = project_path / "intermediate"
        work_dir.mkdir(parents=True, exist_ok=True)
        work_xlsx = work_dir / f"{xlsx_path.stem}.update.xlsx"
        export_cmd = [
            sys.executable, SAFE_PATH_FLAG, "-m",
            "flextool.cli.cmd_export_to_tabular",
            tmp_db_url,
            str(work_xlsx),
            "--units-row",  # the GUI's workbooks show units; descriptions are in the notes
            *export_flag_args(info.export_flags),
        ]

        # Initialize the temp database (and migrate it up to the workbook's version)
        prepare_import_database(plan, tmp_sqlite)

        # Set up execution job
        self._ensure_execution_mgr()
        if self.execution_mgr is None:
            return

        job = self.execution_mgr.add_auxiliary_job(
            JobType.CONVERSION,
            f"Update: {source_name} \u2192 version {CURRENT_FLEXTOOL_DB_VERSION}",
            f"format_convert:{source_name}",
            source_path=xlsx_path,
        )
        mgr = self.execution_mgr
        mgr.append_stdout(job.job_id, f"Updating {source_name} to version {CURRENT_FLEXTOOL_DB_VERSION}\n")
        mgr.append_stdout(job.job_id, "Step 1: Import into temporary database")
        mgr.append_stdout(job.job_id, " ".join(import_cmd))
        mgr.append_stdout(job.job_id, "")

        self._show_job(job.job_id)

        def _worker() -> None:
            import shutil as _shutil
            success = False
            try:
                # Step 1: import old Excel into temp sqlite
                returncode = import_asking(self, mgr, job, import_cmd, xlsx_path.name, flextool_root)
                if returncode != 0:
                    mgr.append_stdout(job.job_id, f"\nImport failed (exit code {returncode}).")
                    return

                # Step 2: migrate temp sqlite to current version
                mgr.append_stdout(job.job_id, "\nStep 2: Migrating database to current version...")
                migrate_cmd = migrate_new_database_cmd(tmp_sqlite)
                mgr.append_stdout(job.job_id, " ".join(migrate_cmd))
                returncode = mgr.stream_child(job, migrate_cmd, cwd=flextool_root)
                if returncode != 0:
                    mgr.append_stdout(job.job_id, f"Database migration failed (exit code {returncode}); "
                                                  f"{source_name} was not changed.")
                    return
                mgr.append_stdout(job.job_id, "Database migration completed.")

                # Step 3: export back to Excel, into the work file
                mgr.append_stdout(job.job_id, "\nStep 3: Exporting updated database to Excel...")
                mgr.append_stdout(job.job_id, " ".join(export_cmd))
                work_xlsx.unlink(missing_ok=True)  # a leftover of an earlier failed update
                returncode = mgr.stream_child(job, export_cmd, cwd=flextool_root)
                if returncode != 0:
                    mgr.append_stdout(job.job_id, f"\nExport failed (exit code {returncode}); "
                                                  f"{source_name} was not changed.")
                    return

                # The workbook is rewritten in place: the one as it was is kept first (not of a test copy of a
                # FlexTool test build, whose original is that copy).
                from flextool.update_flextool.migration_backup import keeps_copy, kept_workbook_path
                if keeps_copy(xlsx_path):
                    assert info.version is not None  # plan_workbook_import refuses a workbook without one
                    kept = kept_workbook_path(xlsx_path, info.version)
                    _shutil.copy2(xlsx_path, kept)
                    mgr.append_stdout(job.job_id, f"\nThe workbook before the update is kept as {kept.name}.")
                try:
                    os.replace(work_xlsx, xlsx_path)
                except OSError as exc:  # Windows: the workbook is open in another program
                    mgr.append_stdout(job.job_id, f"\n{source_name} could not be replaced ({exc.strerror or exc}): "
                                                  "close the programs that use it and update it again; it was "
                                                  "not changed.")
                    return

                success = True
                mgr.append_stdout(
                    job.job_id,
                    f"\nSuccessfully updated {source_name} to version {CURRENT_FLEXTOOL_DB_VERSION}.",
                )
            except Exception as exc:
                logger.error("Version update failed: %s", exc, exc_info=True)
                mgr.append_stdout(job.job_id, f"\nError: {exc}")
            finally:
                # Clean up temp directory
                try:
                    _shutil.rmtree(tmp_dir, ignore_errors=True)
                except Exception:
                    pass
                work_xlsx.unlink(missing_ok=True)
                # Every way out of a step ends the job (a failed step returns above).
                mgr.finish_job(job.job_id, success)
                self.post_to_main(self._refresh_input_sources)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    # ── Conversion: sqlite → xlsx ────────────────────────────────

    def _convert_sqlite_to_xlsx(self, source_name: str) -> None:
        """Convert a database (sqlite, nodal-db) among the input sources to xlsx format via subprocess."""
        project_path = get_projects_dir() / self.current_project
        input_dir = project_path / "input_sources"
        sqlite_path = input_dir / source_name

        if not sqlite_path.exists():
            self._tell_file_missing(sqlite_path)
            return

        stem = Path(source_name).stem
        target_xlsx = input_dir / f"{stem}.xlsx"

        # Ask first: the conflict answer below replaces or renames a file, which a Cancel here must not do.
        answer, only_needed = message_box.ask_with_option(
            self, "Convert to Excel?",
            f"'{source_name}' becomes an Excel input source. The database is moved to the 'converted' folder, "
            "so nothing is lost.",
            option="Only needed sheets and parameters",
            buttons=(("Convert", "convert"), ("Cancel", None)), docs=_DOCS_EXCEL,
        )
        if answer != "convert":
            return

        if not self._resolve_file_conflict(target_xlsx):
            return

        from flextool.process_inputs.read_self_describing_excel import EXPORT_FLAGS

        # Into a working file, which takes the real name when it is complete: a refused export leaves the workbook
        # that is there.
        work_dir = project_path / "intermediate"
        work_dir.mkdir(parents=True, exist_ok=True)
        work_xlsx = work_dir / f"{stem}.convert.xlsx"
        work_xlsx.unlink(missing_ok=True)  # clear any leftover from a crash

        db_url = input_address(sqlite_path)
        cmd = [
            sys.executable, SAFE_PATH_FLAG, "-m",
            "flextool.cli.cmd_export_to_tabular",
            db_url,
            str(work_xlsx),
            "--units-row",  # the GUI's workbooks show units; descriptions are in the notes
            *export_flag_args(EXPORT_FLAGS if only_needed else ()),
        ]

        self._run_conversion_subprocess(
            cmd, source_name, sqlite_path, work_xlsx,
            f"Convert: {source_name} \u2192 xlsx",
            publish_path=target_xlsx,
        )

    # ── Conversion subprocess runner ─────────────────────────────

    def _run_conversion_subprocess(
        self,
        cmd: list[str],
        source_name: str,
        source_path: Path,
        target_path: Path,
        description: str,
        migrate_db_path: str | None = None,
        version_note: str | None = None,
        publish_path: Path | None = None,
        intro: str | None = None,
    ) -> None:
        """Run a conversion command as an auxiliary job in the execution window.

        After the subprocess completes, optionally runs database migration,
        then moves the source to converted/ and refreshes the input sources.
        """
        from flextool.gui.execution_manager import JobType

        self._ensure_execution_mgr()
        if self.execution_mgr is None:
            return

        job = self.execution_mgr.add_auxiliary_job(
            JobType.CONVERSION,
            description,
            f"format_convert:{source_name}",
            source_path=source_path,
        )

        flextool_root = get_projects_dir().parent
        cmd_str = " ".join(cmd)
        self.execution_mgr.append_stdout(job.job_id, f"Converting {description}\n")
        if intro:
            self.execution_mgr.append_stdout(job.job_id, intro)
            self.execution_mgr.append_stdout(job.job_id, "")
        self.execution_mgr.append_stdout(job.job_id, cmd_str)
        self.execution_mgr.append_stdout(job.job_id, "")

        self._show_job(job.job_id)

        mgr = self.execution_mgr  # capture for thread
        from flextool.update_flextool import (
            FLEXTOOL_DB_VERSION as CURRENT_FLEXTOOL_DB_VERSION,
        )

        def _worker() -> None:
            success = False
            try:
                returncode = import_asking(self, mgr, job, cmd, source_name, flextool_root)
                success = returncode == 0
                failed_stage = None if success else "import"

                if success and migrate_db_path:
                    mgr.append_stdout(
                        job.job_id,
                        "\n=== Step 1 complete: data imported into the SQLite "
                        "database. ===\n"
                        "=== Step 2: migrating the database schema to the "
                        "current version. ===",
                    )
                    migrate_cmd = migrate_new_database_cmd(migrate_db_path)
                    mgr.append_stdout(job.job_id, " ".join(migrate_cmd))
                    if mgr.stream_child(job, migrate_cmd, cwd=flextool_root) == 0:
                        mgr.append_stdout(
                            job.job_id,
                            f"Schema migration complete "
                            f"(database is now at v{CURRENT_FLEXTOOL_DB_VERSION}).",
                        )
                    else:
                        success = False
                        failed_stage = "migration"
                        mgr.append_stdout(job.job_id, "Schema migration failed.")

                # Publish atomically: the fully-imported, fully-migrated
                # working file takes its real name only now.  Readers (the
                # input-source scan) therefore never observed a partial DB.
                final_path = target_path
                if success and publish_path is not None:
                    try:
                        source_files.put_in_place(target_path, publish_path)
                        final_path = publish_path
                    except OSError as exc:
                        success = False
                        failed_stage = "publish"
                        mgr.append_stdout(
                            job.job_id,
                            f"Could not publish the converted file: {exc}",
                        )

                if success:
                    published_name = (
                        publish_path.name if publish_path is not None
                        else final_path.name
                    )
                    mgr.append_stdout(
                        job.job_id,
                        f"\nDone — '{source_name}' imported and migrated. "
                        f"Input source '{published_name}' is ready.",
                    )
                    if version_note:
                        mgr.append_stdout(job.job_id, f"\n{version_note}")
                elif failed_stage == "publish":  # Windows: the file it replaces is open in another program
                    assert publish_path is not None
                    mgr.append_stdout(job.job_id, f"\n{publish_path.name} could not be replaced and is as it was: "
                                                  "close the programs that use it and convert again.")
                elif failed_stage == "migration":
                    mgr.append_stdout(
                        job.job_id,
                        "\nConversion failed after import. If the database might "
                        "be open elsewhere (a Spine DB editor or another FlexTool "
                        "window), close it and convert again.",
                    )
                else:
                    mgr.append_stdout(
                        job.job_id,
                        f"\nConversion failed during import (exit code {returncode}).",
                    )
            except Exception as exc:
                logger.error("Conversion subprocess failed: %s", exc, exc_info=True)
                mgr.append_stdout(job.job_id, f"\nError: {exc}")
                final_path = target_path

            mgr.finish_job(job.job_id, success)
            self.post_to_main(self._conversion_finished, success, source_path, final_path)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    def _run_cli_job(
        self,
        steps: list[list[str]],
        *,
        job_type,
        description: str,
        action_key: str,
        cwd: Path | None = None,
        intro: str | None = None,
        on_finish=None,
    ) -> None:
        """Run one or more subprocess steps as a single auxiliary Execution job.

        Steps run in order, with combined stdout/stderr streamed to the job
        log; the first non-zero exit aborts the rest. When the job ends,
        *on_finish* (if given) is invoked on the Tk main thread with the
        overall success flag. Generic counterpart to
        :meth:`_run_conversion_subprocess` for commands with no file-move
        bookkeeping (e.g. self-update, toolbox install).
        """
        self._ensure_execution_mgr()
        if self.execution_mgr is None:
            return

        job = self.execution_mgr.add_auxiliary_job(job_type, description, action_key)
        mgr = self.execution_mgr
        if intro:
            mgr.append_stdout(job.job_id, intro)

        self._show_job(job.job_id)

        cwd_str = str(cwd) if cwd is not None else None

        def _worker() -> None:
            success = True
            collected: list[str] = []
            try:
                # pip / git steps: the pip steps carry -P themselves; no PYTHONSAFEPATH here (removed if this
                # process has it), because pip runs the setup scripts of packages it builds, and those may need
                # their own folder on sys.path.
                env = pip_env()
                for step in steps:
                    mgr.append_stdout(job.job_id, "$ " + " ".join(step))
                    returncode = mgr.stream_child(job, step, cwd=cwd_str, env=env, on_line=collected.append)
                    if returncode != 0:
                        success = False
                        mgr.append_stdout(
                            job.job_id,
                            f"\nStep failed (exit code {returncode}); stopping.",
                        )
                        break
            except Exception as exc:
                logger.error("CLI job '%s' failed: %s", action_key, exc, exc_info=True)
                mgr.append_stdout(job.job_id, f"\nError: {exc}")
                success = False

            mgr.finish_job(job.job_id, success)
            if on_finish is not None:
                self.post_to_main(on_finish, success, "\n".join(collected))

        threading.Thread(target=_worker, daemon=True).start()

    def _conversion_finished(
        self,
        success: bool,
        source_path: Path,
        target_path: Path,
    ) -> None:
        """Handle post-conversion tasks on the main thread."""
        if not success:
            if target_path.exists():
                try:
                    target_path.unlink()
                except OSError:
                    pass
            return

        project_path = get_projects_dir() / self.current_project
        converted_dir = project_path / "converted"
        self._move_to_converted(source_path, converted_dir)
        # The refresh drops the moved file's number (it is no longer a live source).
        self._refresh_input_sources()

    # ── xlsx pre-conversion pipeline (before execution) ──────────

    def _start_xlsx_preconversion(self, scenarios: list[ScenarioInfo]) -> None:
        """Convert unique xlsx sources to intermediate sqlite, then dispatch jobs.

        Each source gets its own auxiliary job entry in the execution window.
        """
        project_path = get_projects_dir() / self.current_project
        intermediate_dir = project_path / "intermediate"
        intermediate_dir.mkdir(parents=True, exist_ok=True)

        # Always reconvert — the user may have edited the xlsx since last run.  By the source's file: an internal
        # and an external workbook may share a name.
        queue: list[tuple[str, Path]] = []
        for path, name in dict.fromkeys((s.source_path, s.source_name) for s in scenarios):
            self.execution_mgr._converted_xlsx.discard(path)
            queue.append((name, path))

        self._xlsx_pending_scenarios = list(scenarios)

        if not queue:
            self._xlsx_preconversion_done(success=True)
            return

        self._xlsx_conversion_queue = queue
        self._xlsx_converting_sources = {path for _, path in queue}
        self._update_available_scenario_tags()

        self._show_job()
        self._xlsx_convert_next()

    def _xlsx_convert_next(self) -> None:
        """Convert the next xlsx source in the queue."""
        from flextool.gui.execution_manager import JobType

        if not self._xlsx_conversion_queue:
            self._xlsx_preconversion_done(success=True)
            return

        source_name, xlsx_path = self._xlsx_conversion_queue.pop(0)
        project_path = get_projects_dir() / self.current_project
        db_path = project_paths.intermediate_db(project_path, xlsx_path)
        target_db_url = sqlite_url_string(db_path)

        if db_path.exists():
            _unlink_sqlite(db_path)

        # The template, the pre-migration, the importer and the final migration of this workbook's format.
        from flextool.process_inputs.workbook_import import (
            UnknownWorkbook, plan_workbook_import, prepare_import_database,
        )
        flextool_root = Path.cwd()  # subprocess cwd — user workspace, formerly the repo root

        # Create auxiliary job in the execution window
        job = self.execution_mgr.add_auxiliary_job(
            JobType.CONVERSION,
            f"Convert: {source_name}",
            f"conversion:{xlsx_path}",
            source_path=xlsx_path,
            insert_before_source=True,
        )
        try:
            plan = plan_workbook_import(xlsx_path)
            prepare_import_database(plan, db_path)
        except (UnknownWorkbook, FileNotFoundError) as exc:
            self.execution_mgr.append_stdout(job.job_id, str(exc))
            self.execution_mgr.finish_job(job.job_id, False)
            self._xlsx_preconversion_done(success=False)
            return
        cmd = [sys.executable, SAFE_PATH_FLAG, "-m", plan.module, *plan.import_args(xlsx_path, target_db_url)]
        migrate_db_path = str(db_path) if plan.migrate_after else None

        self.execution_mgr.append_stdout(job.job_id, f"Converting {source_name} ...")
        self.execution_mgr.append_stdout(job.job_id, " ".join(cmd))
        self.execution_mgr.append_stdout(job.job_id, "")

        self._show_job(job.job_id)

        # The worker keeps the manager it started with: "Stop and switch" drops the window's, and its late
        # completion is then ignored (_xlsx_one_source_finished).
        mgr = self.execution_mgr

        def _worker() -> None:
            success = False
            try:
                returncode = import_asking(self, mgr, job, cmd, source_name, flextool_root)
                success = returncode == 0

                if success and migrate_db_path:
                    mgr.append_stdout(job.job_id, "\nMigrating database...")
                    returncode = mgr.stream_child(job, migrate_new_database_cmd(migrate_db_path), cwd=flextool_root)
                    success = returncode == 0
                    mgr.append_stdout(job.job_id, "Migration completed." if success else "Migration failed.")

                status = "succeeded" if success else f"failed (exit code {returncode})"
                mgr.append_stdout(job.job_id, f"\n{source_name}: {status}")
            except Exception as exc:
                mgr.append_stdout(job.job_id, f"\nError: {exc}")

            mgr.finish_job(job.job_id, success)
            self.post_to_main(self._xlsx_one_source_finished, mgr, xlsx_path, success)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    def _xlsx_one_source_finished(self, mgr, xlsx_path: Path, success: bool) -> None:
        """Called on main thread when the conversion of the xlsx source *xlsx_path*, a job of *mgr*, finishes.
        Ignored when *mgr* is no longer the window's (the project was switched or deleted meanwhile, which cleared
        the pre-conversion)."""
        if mgr is not self.execution_mgr:
            return
        if success:
            self.execution_mgr._converted_xlsx.add(xlsx_path)
            self._xlsx_converting_sources.discard(xlsx_path)
            self._xlsx_convert_next()
        else:
            self._xlsx_preconversion_done(success=False)

    def _xlsx_preconversion_done(self, success: bool) -> None:
        """Called when all xlsx conversions are done (or one failed)."""
        self._xlsx_converting_sources.clear()
        self._xlsx_conversion_queue.clear()
        self._update_available_scenario_tags()

        scenarios = self._xlsx_pending_scenarios
        self._xlsx_pending_scenarios = []

        if success:
            if scenarios:
                self.execution_mgr.add_jobs(scenarios)
                self.execution_mgr.start()
                self._update_execution_menu_style()
                self._show_job()
        else:
            message_box.tell(
                self, "The conversion failed, so the scenarios were not run",
                "The Excel file could not be converted to a database. The Execution window shows what went wrong.",
                kind="error",
            )

    # ── File conflict resolution helpers ─────────────────────────

    def _ask_file_conflict(self, filepath: Path) -> str:
        """Ask user how to handle an existing file.

        Returns: "overwrite", "rename", or "cancel".
        """
        answer = message_box.ask(
            self, "A file with this name already exists",
            f"'{filepath.name}' is already in {filepath.parent}.",
            f"Replacing deletes that file; keeping renames it to {filepath.stem}.<hash>.backup{filepath.suffix}.",
            buttons=(("Replace it", "overwrite"), ("Keep it as a .backup copy", "rename"), ("Cancel", None)),
            default="rename",
        )
        return answer or "cancel"

    @staticmethod
    def _backup_with_hash(filepath: Path) -> Path:
        """Rename a file to include a content hash and .backup suffix.

        Example: foo.xlsx → foo.a1b2c3d4e5f6.backup.xlsx.  A link is renamed itself; one that leads nowhere has the
        hash of its target.
        """
        content = filepath.read_bytes() if filepath.exists() else os.fsencode(os.readlink(filepath))
        content_hash = hashlib.sha256(content).hexdigest()[:12]
        backup_name = f"{filepath.stem}.{content_hash}.backup{filepath.suffix}"
        backup_path = filepath.parent / backup_name
        source_files.move_file(filepath, backup_path)
        return backup_path

    def _resolve_file_conflict(self, target_path: Path) -> bool:
        """Check if target exists and resolve the conflict.

        Returns True if resolved (file renamed, to be replaced, or didn't exist),
        False if user cancelled.  A file to be replaced stays until the conversion
        takes its place (``publish_path``), so a failed one does not lose it.
        """
        if not os.path.lexists(target_path):
            return True
        action = self._ask_file_conflict(target_path)
        if action == "cancel":
            return False
        if action == "rename":
            self._backup_with_hash(target_path)
        return True

    def _move_to_converted(self, source_path: Path, converted_dir: Path) -> bool:
        """Move source file to converted/ folder, handling conflicts.  When one of the two names is a link to the other, the
        file gets or keeps its name there and the link goes, so there is nothing to ask.

        Returns True if moved successfully, False otherwise.
        """
        converted_dir.mkdir(parents=True, exist_ok=True)
        dest = converted_dir / source_path.name

        linked = source_files.leads_to(source_path, dest) or source_files.leads_to(dest, source_path)
        if os.path.lexists(dest) and not linked:
            action = self._ask_file_conflict(dest)
            if action == "cancel":
                return False
            if action == "rename":
                self._backup_with_hash(dest)
            elif action == "overwrite":
                source_files.delete_file(dest)

        try:
            if source_files.leads_to(source_path, dest):
                source_files.delete_file(source_path)
                return True
            if linked:
                source_files.delete_file(dest)
            source_files.move_file(source_path, dest)
            return True
        except OSError as exc:
            message_box.tell(
                self, "The original file was not moved",
                f"The conversion worked, but {source_path.name} could not be moved to the 'converted' folder "
                f"({exc}). Move it there yourself.",
                kind="warning",
            )
            return False
