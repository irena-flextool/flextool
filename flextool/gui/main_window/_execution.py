"""Execution: adding scenarios to the queue, the execution manager and window, job status, the calibrate dialog.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flextool import project_paths
from flextool.gui.project_utils import get_projects_dir
from flextool.gui.settings_io import save_project_settings
from flextool.gui.data_models import ScenarioInfo
from flextool.gui.execution_manager import ExecutionJob, ExecutionManager, JobStatus, JobType
from flextool.gui.execution_window import PROGRESS_SEPARATOR, ExecutionWindow, progress_parts
from flextool.gui.dialogs import message_box
from flextool.gui.error_handling import safe_callback
from flextool.sqlite_url import sqlite_url_string
from flextool.gui.check_tree import CHECK_ON
from flextool.gui.main_window._helpers import STATUS_EDITING, _DOCS_MIGRATION, logger


#: The reason of :meth:`ExecutionMixin._sqlite_sources_not_current` for a source that another program has locked.
_LOCKED = "being written by another program"


def run_button_text(checked: int) -> str:
    """The label of the run button with *checked* scenarios checked."""
    if checked == 0:
        return "Add checked scenarios to\nthe execution list [F9]"
    noun = "scenario" if checked == 1 else "scenarios"
    return f"Add {checked} checked {noun} to\nthe execution list [F9]"


class ExecutionMixin:
    """The main window's execution queue and jobs."""

    def _update_add_to_execution_style(self) -> None:
        """Update the Add-to-execution button: its label counts the checked rows of ``available_tree``
        (:func:`run_button_text`); with none it is disabled and plain, else enabled and Accent."""
        # Collect checked rows: each row is (source_number, scenario_name).
        checked_pairs: list[tuple[int, str]] = []
        for item in self.available_tree.get_children():
            values = self.available_tree.item(item, "values")
            if not values or values[0] != CHECK_ON:
                continue
            # available_tree columns: ("check", "source_num", "scenario_name")
            try:
                src_num = int(values[1])
            except (ValueError, IndexError):
                continue
            checked_pairs.append((src_num, values[2]))

        text = run_button_text(len(checked_pairs))
        if not checked_pairs:
            self.add_to_execution_btn.configure(state="disabled", style="TButton", text=text)
            self.calibrate_btn.configure(state="disabled")
            return

        self.add_to_execution_btn.configure(state="normal", style="Accent.TButton", text=text)
        self.calibrate_btn.configure(state="normal")

    def _update_execution_menu_style(self) -> None:
        """Highlight 'Execution jobs' when there are jobs and the window is not open."""
        has_jobs = False
        if self.execution_mgr is not None:
            has_jobs = len(self.execution_mgr.get_jobs()) > 0
        window_open = (
            self.execution_window is not None
            and self.execution_window.winfo_exists()
        )
        if has_jobs and not window_open:
            self.execution_menu_btn.configure(style="Accent.TButton")
        else:
            self.execution_menu_btn.configure(style="TButton")

    # ── Add to execution list handler ────────────────────────────

    def _on_add_selected_to_execution(self) -> None:
        """Add selected (highlighted) scenarios from available_tree to execution."""
        if not self.avail_scenario_mgr or not self.current_project:
            return
        scenario_by_key: dict[str, ScenarioInfo] = {
            f"{s.source_number}|{s.name}": s
            for s in self.avail_scenario_mgr.scenarios
        }
        selected: list[ScenarioInfo] = []
        for item in self.available_tree.selection():
            values = self.available_tree.item(item, "values")
            if values:
                key = f"{values[1]}|{values[2]}"
                if key in scenario_by_key:
                    selected.append(scenario_by_key[key])
        if selected:
            self._add_scenarios_to_execution(selected)

    @safe_callback
    def _on_add_to_execution(self) -> None:
        """Add checked scenarios from available_tree to the execution queue."""
        if not self.avail_scenario_mgr or not self.current_project:
            return
        checked = self.avail_scenario_mgr.get_checked_scenarios(self.available_tree)
        if checked:
            self._add_scenarios_to_execution(checked)

    def _add_scenarios_to_execution(self, scenarios: list[ScenarioInfo]) -> None:
        """Shared logic for adding scenarios to the execution queue."""
        if not self.avail_scenario_mgr or not self.current_project:
            return
        if self._pip_runs():
            return

        if self._xlsx_converting_sources:
            message_box.tell(
                self, "Wait for the conversion to finish",
                "An Excel conversion is running. Wait for it, or stop it in the Execution window, then add the "
                "scenarios again.",
            )
            return

        checked = scenarios
        if not checked:
            logger.info("No scenarios checked for execution")
            return

        # The engine refuses a database that is not at the current version:
        # migrate (with the usual consent dialogs) before the run starts.
        checked = self._migrate_sources_before_run(checked)
        if not checked:
            return

        # Check if any checked scenarios come from editing sources (Change 5)
        editing_source_numbers: set[int] = set()
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if not values:
                continue
            # Existing check: treeview status column shows editing
            if values[3] == STATUS_EDITING:
                try:
                    editing_source_numbers.add(int(values[2]))
                except (ValueError, IndexError):
                    pass
                continue
            # Enhanced check: sqlite sources with a running editor process
            source = self._source_for_iid(item)
            if source is not None and source.kind.editor == "database editor":
                if self.db_editor_mgr.has_uncommitted_changes(self.input_source_mgr.resolve_path(source)):
                    editing_source_numbers.add(source.number)

        editing_scenarios = [
            s for s in checked if s.source_number in editing_source_numbers
        ]
        if editing_scenarios:
            if message_box.ask(
                self, "Run with uncommitted changes?",
                "These scenarios come from input sources that are open in the database editor and may have "
                "changes that are not committed:",
                message_box.name_list([s.name for s in editing_scenarios]),
                "A run uses only committed data.",
                buttons=(("Run anyway", "run"), ("Cancel", None)), kind="danger",
            ) != "run":
                return

        # A scenario name becomes its result folder names and a command argument: one that cannot be a plain
        # folder name does not run (flextool.safe_names).
        from flextool.safe_names import describe_name, output_name_problem
        unsafe = [(s, output_name_problem(s.name)) for s in checked]
        unsafe = [(s, why) for s, why in unsafe if why is not None]
        if unsafe:
            message_box.tell(
                self, "Rename these scenarios",
                "Their names cannot be used as folder names, so they do not run:",
                message_box.name_list([f"{describe_name(s.name)} {why}" for s, why in unsafe]),
                "Rename them in the input data.",
                kind="warning",
            )
            refused = {id(s) for s, _why in unsafe}
            checked = [s for s in checked if id(s) not in refused]
            if not checked:
                return

        new_scenarios = self._scenarios_to_queue(checked)
        if not new_scenarios:
            return

        names = [s.name for s in new_scenarios]
        logger.info("Scenarios queued for execution: %s", names)

        # Partition into the scenarios of workbooks, converted first, and the ones that run from their source
        xlsx_scenarios = [s for s in new_scenarios if s.kind.converted_to_run]
        sqlite_scenarios = [s for s in new_scenarios if not s.kind.converted_to_run]

        # Dispatch sqlite scenarios immediately
        if sqlite_scenarios:
            self.execution_mgr.add_jobs(sqlite_scenarios)
            self.execution_mgr.start()
            self._update_execution_menu_style()
            self._show_job()

        # Handle xlsx scenarios through pre-conversion
        if xlsx_scenarios:
            self._start_xlsx_preconversion(xlsx_scenarios)

    def _scenarios_to_queue(self, checked: list[ScenarioInfo]) -> list[ScenarioInfo]:
        """The scenarios of *checked* to queue, by (source number, scenario): same-named scenarios of two sources
        are two runs.

        A scenario already waiting stays in its place (it reads its input when it starts).  One already running is
        left alone, unless its input source was opened in the database editor since the earliest of those runs
        started: then the user chooses to restart all of *checked* (the running ones are stopped and queued
        again), to add only the others, or to cancel (nothing).
        """
        self._ensure_execution_mgr()
        assert self.execution_mgr is not None
        live = {
            (job.source_number, job.scenario_name): job
            for job in self.execution_mgr.get_jobs()
            if job.job_type == JobType.SCENARIO and job.status in (JobStatus.PENDING, JobStatus.RUNNING)
        }
        new_scenarios = [s for s in checked if (s.source_number, s.name) not in live]
        running = [job for s in checked
                   if (job := live.get((s.source_number, s.name))) is not None and job.status is JobStatus.RUNNING]
        skipped = [s.name for s in checked if (s.source_number, s.name) in live]
        if skipped:
            logger.info("Already waiting or running, not added again: %s", skipped)
        if not running:
            return new_scenarios
        since = min(job.start_time or datetime.now() for job in running)
        opened = set(self.db_editor_mgr.opened_since(since, [job.source_path for job in running if job.source_path]))
        edited = [job for job in running if job.source_path in opened]
        if not edited:
            return new_scenarios
        answer = message_box.ask(
            self, "Restart the running scenarios?",
            "These checked scenarios are running, and their input source was opened in the database editor from "
            "FlexTool after they started:",
            message_box.name_list([f"{job.scenario_name} ({job.source_name})" for job in edited]),
            "A run reads its input when it starts, so these runs may not include what was changed there.  "
            "FlexTool does not see changes made with other programs.",
            buttons=(("Restart all checked scenarios", "restart"), ("Add only the ones not yet running", "add"),
                     ("Cancel", None)),
            default="add",
        )
        if answer is None:
            return []
        if answer == "add":
            return new_scenarios
        for job in running:
            self.execution_mgr.kill_job(job.job_id)
        restarted = {(job.source_number, job.scenario_name) for job in running}
        logger.info("Restarting: %s", sorted(name for _number, name in restarted))
        return [s for s in checked if (s.source_number, s.name) not in live or (s.source_number, s.name) in restarted]

    def _sqlite_sources_not_current(self, scenarios: list[ScenarioInfo]) -> dict[Path, str]:
        """The sqlite input sources (their files) of *scenarios* that are not current, each with the reason
        (read-only probe; :data:`_LOCKED` for one that another program has locked, after a short wait).

        Not current: a FlexTool data version other than this FlexTool's, an
        older SpineDB schema, or a version that cannot be read.
        """
        from flextool.gui.db_version_check import get_target_flextool_version
        from flextool.gui import input_facts
        from flextool.update_flextool.frozen import read_db_version_ro, schema_outdated_ro

        if self.input_source_mgr is None:
            return {}
        target = get_target_flextool_version()
        stale: dict[Path, str] = {}
        for path in dict.fromkeys(s.source_path for s in scenarios if s.kind.only_read):
            try:  # (read again if it changed since the last refresh)
                if input_facts.locked(path, input_facts.PROBE_WAIT_S):
                    stale[path] = _LOCKED
                else:
                    input_facts.scenarios(path)
            except input_facts.DatabaseBusy as exc:
                if not exc.by_flextool:  # (the run, a program of its own, reads beside FlexTool and checks the file itself)
                    stale[path] = _LOCKED
            except FileNotFoundError:
                stale[path] = f"{path.name} is not there any more."
            except Exception as exc:  # noqa: BLE001 - whatever is wrong with the file, its scenarios do not run
                stale[path] = str(exc)
        for path in dict.fromkeys(s.source_path for s in scenarios if s.kind.upgraded):
            if input_facts.locked(path, input_facts.PROBE_WAIT_S):
                stale[path] = _LOCKED
                continue
            version = read_db_version_ro(path)
            if version is None:
                stale[path] = "could not read the FlexTool version"
            elif version > target:
                stale[path] = f"FlexTool data version {version}, newer than this FlexTool ({target})"
            elif version != target:
                stale[path] = f"FlexTool data version {version}, this FlexTool needs {target}"
            elif schema_outdated_ro(path):
                stale[path] = "older SpineDB schema"
        return stale

    def _migrate_sources_before_run(self, scenarios: list[ScenarioInfo]) -> list[ScenarioInfo]:
        """Migrate the sqlite sources of *scenarios* that are not current; returns the scenarios that can run.

        A source changed after the last refresh (an older file copied over it) is
        migrated here through the refresh, with its consent dialogs.  Scenarios of a source that is still
        not current (declined, frozen, failed, unreadable) are left out with a
        message; so are those of a source that another program has locked.
        """
        stale = still = self._sqlite_sources_not_current(scenarios)
        if any(why != _LOCKED for why in stale.values()):
            self._refresh_input_sources()
            still = self._sqlite_sources_not_current(scenarios)
        if not still:
            return scenarios
        from flextool.gui.db_version_check import get_target_flextool_version
        from flextool.update_flextool.frozen import read_db_version_ro

        target = get_target_flextool_version()
        locked = [path for path in sorted(still) if still[path] == _LOCKED]
        newer = {path for path in still if path not in locked
                 and (version := read_db_version_ro(path)) is not None and version > target}
        only_read = {s.source_path for s in scenarios if s.kind.only_read and s.source_path in still} - set(locked)
        older = [path for path in sorted(still) if path not in newer | only_read and path not in locked]
        text: list[str] = []
        if locked:
            text += ["Another program is writing their input sources:",
                     message_box.name_list([path.name for path in locked]),
                     "Run them again when it is done."]
        if older:
            text += ["Their input sources are not up to date and were not upgraded:",
                     message_box.name_list([f"{path.name} ({still[path]})" for path in older]),
                     "Upgrade them (for a frozen one: upgrade a copy), then run again."]
        if only_read:
            text += ["These nodal-db files cannot be run:", "\n\n".join(still[path] for path in sorted(only_read))]
        if newer:
            # The docs: running a source newer than FlexTool asks you to update FlexTool.
            text += ["These input sources were made by a newer FlexTool:",
                     message_box.name_list([f"{path.name} ({still[path]})" for path in sorted(newer)]),
                     "Update FlexTool (the Update button, flextool-update, or pip install --upgrade flextool) to "
                     "run them."]
        message_box.tell(self, "These scenarios were not run", *text, kind="warning", docs=_DOCS_MIGRATION)
        return [s for s in scenarios if s.source_path not in still]

    def _on_execution_menu(self) -> None:
        """Open the ExecutionWindow (or raise it if already open)."""
        self._ensure_execution_mgr()
        self._open_or_raise_execution_window()

    # ── Execution helpers ────────────────────────────────────────

    def _ensure_execution_mgr(self) -> None:
        """Create the ExecutionManager if it does not exist yet."""
        if self.execution_mgr is not None:
            return
        if not self.current_project:
            return

        project_path = get_projects_dir() / self.current_project
        self.execution_mgr = ExecutionManager(
            project_path=project_path,
            settings=self.project_settings,
            on_status_change=self._on_job_status_change,
            on_all_finished=self._on_all_jobs_finished,
            # The GUI finished a job's run record after the job's status notify (a kill, a failure): show it.
            on_run_record_closed=lambda job: self.post_to_main(self._refresh_executed_scenarios),
            on_comparison_done=lambda *done: self.post_to_main(self._record_auto_comparison, *done),
        )
        # ExecutionManager seeds max_workers from ProjectSettings in its constructor.

    @safe_callback
    def _open_calibrate_dialog(self) -> None:
        """Open the non-modal 'Calibrate investments' dialog, or raise the open one, which then takes the scenarios
        checked now and reads their solves again.

        Operates on the checked available scenarios. The button is gated on
        the checked count by ``_update_add_to_execution_style`` (mirroring the
        Add-to-execution button), so an empty selection cannot reach here; the
        empty guard below is defensive only.
        """
        if not self.avail_scenario_mgr or not self.current_project:
            return

        # Single instance: raise an already-open dialog instead of stacking.
        existing = getattr(self, "_calibrate_dialog", None)
        if existing is not None and existing.winfo_exists():
            existing.deiconify()
            existing.lift()
            existing.focus_force()
        else:
            existing = None

        checked = self.avail_scenario_mgr.get_checked_scenarios(self.available_tree)
        if not checked:
            return
        # As a normal run: migrate the sources first, leave out the ones that stay not current.
        checked = self._migrate_sources_before_run(checked)
        if not checked:
            return

        self._ensure_execution_mgr()
        if self.execution_mgr is None:
            return
        mgr = self.execution_mgr
        project_path = get_projects_dir() / self.current_project

        def _resolve_db_url(scenario: Any) -> str:
            # As ExecutionManager.add_jobs
            return sqlite_url_string(project_paths.run_database(project_path, scenario.source_path, scenario.kind))

        # The dialog reads only ``name``, ``is_xlsx``, ``only_read`` and ``source_number``
        # (the calibration's result folder ``<name>_<source_number>``) off each
        # scenario, and ``resolve_db_url`` reads ``source_path`` and
        # ``kind``; wrap each ScenarioInfo so it exposes exactly those.
        scenarios = [
            SimpleNamespace(
                name=info.name,
                is_xlsx=info.kind.converted_to_run,
                source_path=info.source_path,
                kind=info.kind,
                only_read=info.kind.only_read,
                source_number=info.source_number,
            )
            for info in checked
        ]

        if existing is not None:
            existing.show_scenarios(scenarios)
            return

        from flextool.gui.dialogs.calibrate_dialog import CalibrateDialog  # imports the engine: when first opened

        dialog = CalibrateDialog(
            self,
            scenarios=scenarios,
            project_path=project_path,
            settings=self.project_settings,
            execution_mgr=mgr,
            python_exe=sys.executable,
            resolve_db_url=_resolve_db_url,
            save_settings=lambda: save_project_settings(
                project_path, self.project_settings
            ),
            show_execution_window=self._show_job,
        )
        # Keep a reference so the Toplevel is not garbage-collected while open,
        # and so a second click raises this instance instead of stacking.
        self._calibrate_dialog = dialog

    def _show_job(self, job_id: int | None = None) -> None:
        """A job was added (*job_id*; ``None``: scenario runs, shown by the first running one).  Its progress shows
        beside the run button (``_update_progress``).  The Execution window opens for it only with the setting
        "Open the execution window when a run starts" on; an open window shows the job without coming to the
        front, unless the setting is on."""
        self._update_progress()
        window = self.execution_window
        if window is None or not window.winfo_exists():
            if not self.global_settings.open_execution_window_on_run:
                return
            self._open_or_raise_execution_window()
            window = self.execution_window
        elif self.global_settings.open_execution_window_on_run:
            self._open_or_raise_execution_window()
        if window is not None and window.winfo_exists():
            window.show_job(job_id)

    def _open_or_raise_execution_window(self) -> None:
        """Open a new ExecutionWindow or raise an existing one.  An open modal dialog stays above it
        (:func:`~flextool.gui.dialogs._modal_base.lift_open_dialogs`): a job that dialog started must not hide it."""
        from flextool.gui.dialogs._modal_base import lift_open_dialogs, modal_dialog_open

        if (
            self.execution_window is not None
            and self.execution_window.winfo_exists()
        ):
            self.execution_window.deiconify()
            self.execution_window.lift()
            if modal_dialog_open():
                lift_open_dialogs()
            else:
                self.execution_window.focus_force()
            self._update_execution_menu_style()
            return

        if self.execution_mgr is None:
            return

        self.execution_window = ExecutionWindow(
            self, self.execution_mgr, global_settings=self.global_settings,
        )
        if modal_dialog_open():
            # The new window maps above everything: put the dialog back on top now (xvfb maps at once) and when a
            # window manager maps it later.
            lift_open_dialogs()
            self.execution_window.bind(
                "<Map>", lambda e: lift_open_dialogs() if e.widget is self.execution_window else None, add="+",
            )
        self._update_execution_menu_style()
        # When the window closes, revert button accent
        self.execution_window.bind("<Destroy>", self._on_execution_window_destroyed)

    def _on_execution_window_destroyed(self, event) -> None:
        """The Execution window closed: the Execution jobs button is accented again while there are jobs (not when
        the main window itself is closing and its button is gone)."""
        if event.widget is not self.execution_window:
            return
        try:
            self._update_execution_menu_style()
        except tk.TclError:
            pass

    def _update_progress(self) -> None:
        """Show the progress of the execution list beside the run button (:func:`progress_parts`): the text of
        each part, the failed part red, nothing without jobs.  Called on each job status change and by a
        half-second poll (jobs removed in the Execution window)."""
        jobs = self.execution_mgr.get_jobs() if self.execution_mgr is not None else []
        parts = progress_parts(jobs)
        if parts == self._progress_shown:
            return
        self._progress_shown = parts
        # Two lines, so the row stays as wide as its buttons: the queue, then the outcomes.
        queue = [text for text, _failed in parts if text.endswith(("to run", "running"))]
        ends = [(text, failed) for text, failed in parts if not text.endswith(("to run", "running"))]
        self._progress_queue_label.configure(text=PROGRESS_SEPARATOR.join(queue))
        plain = PROGRESS_SEPARATOR.join(text for text, failed in ends if not failed)
        failed = [text for text, is_failed in ends if is_failed]
        self._progress_ends_label.configure(text=plain + (PROGRESS_SEPARATOR if plain and failed else ""))
        self._progress_failed_label.configure(text=failed[0] if failed else "")

    def _poll_progress(self) -> None:
        if not self.winfo_exists():
            return
        self._update_progress()
        self.after(500, self._poll_progress)

    def _on_job_status_change(self, job: ExecutionJob) -> None:
        """Callback from ExecutionManager when a job's status changes.

        Invoked from worker threads, so the GUI work is marshalled onto the
        main thread (tkinter — including ``after`` — is not thread-safe).
        """
        self.post_to_main(self._apply_job_status_change, job)

    def _apply_job_status_change(self, job: ExecutionJob) -> None:
        """Apply a job status change; runs on the main thread."""
        if job.status == JobStatus.RUNNING:
            # Once per job, when its engine has written its run record ("running"): the executed list shows
            # the run in progress (and stops offering the folder's earlier results).
            if job.run_record_folder is not None and job.job_id not in self._executed_refreshed_jobs:
                self._executed_refreshed_jobs.add(job.job_id)
                self._refresh_executed_scenarios()
        elif job.status == JobStatus.SUCCESS:
            self._refresh_and_autocheck_scenario(
                job.source_number, job.scenario_name, job.finish_timestamp,
            )
        elif job.status in (JobStatus.FAILED, JobStatus.KILLED):
            self._refresh_executed_scenarios()
            # A scenario that died from a native crash may be an incompatible
            # solver wheel — re-probe and offer the fix. force, because the
            # cached fingerprint may say "passed" if the environment changed.
            # from_crash so that if the solver stack probes clean, we tell the
            # user the crash was elsewhere (env / network drive), not silently.
            if getattr(job, "native_fault", False):
                self.global_settings.polars_check_fingerprint = ""
                self._check_polars_async(force=True, from_crash=True)

        # Update execution menu button highlight (Change 3)
        self._update_execution_menu_style()
        self._update_progress()

        # Notify the execution window (if open)
        if (
            self.execution_window is not None
            and self.execution_window.winfo_exists()
        ):
            self.execution_window.schedule_refresh()

    def _on_all_jobs_finished(self) -> None:
        """Callback when all execution jobs have completed.

        Called from the scheduler thread -- marshal GUI updates to the main
        thread.
        """
        self.post_to_main(self._refresh_executed_scenarios)
        self.post_to_main(self._update_output_status)
        self.post_to_main(self._update_execution_menu_style)
