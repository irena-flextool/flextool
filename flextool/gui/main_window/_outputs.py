"""Outputs: output status, auto-generate, output actions and their spinner, showing output folders, the result viewer.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

from pathlib import Path

from flextool import project_paths
from flextool.gui.project_utils import get_projects_dir
from flextool.gui.output_actions import OutputActionManager
from flextool.gui.dialogs import message_box
from flextool.gui.error_handling import safe_callback
from flextool.gui.platform_utils import open_file_in_default_app, open_folder
from flextool.sqlite_url import sqlite_url_string
from flextool.gui.check_tree import CHECK_ON
from flextool.gui.main_window._helpers import (
    _GEN_EXISTS,
    _GEN_FAILED,
    _GEN_PENDING,
    _SPINNER_FRAMES,
    logger,
)

#: The tooltip of a comparison output's italic ✓.
_COMPARISON_OLDER_TIP = ("A checked scenario was run again after this comparison was made: it shows the earlier "
                         "results.  Press to make it again.")


class OutputsMixin:
    """The main window's outputs and result viewer."""

    # ── Execution menu handler ───────────────────────────────────

    def _on_plot_menu(self) -> None:
        """Open the PlotDialog to configure plot settings."""
        if not self.current_project:
            message_box.tell(
                self, "Open a project first",
                "Choose a project in the Project list at the top, or create one with Projects….",
            )
            return
        project_path = get_projects_dir() / self.current_project
        from flextool.gui.dialogs.plot_dialog import PlotDialog  # plot_outputs and matplotlib: when first opened

        PlotDialog(self, project_path, self.project_settings)

    def _on_view_results(self) -> None:
        """Open the ResultViewer, or update its scenarios if already open."""
        if not self.current_project:
            message_box.tell(
                self, "Open a project first",
                "Choose a project in the Project list at the top, or create one with Projects….",
            )
            return
        self._open_or_raise_result_viewer()

    def _open_or_raise_result_viewer(self) -> None:
        """Open a new ResultViewer or raise an existing one.

        Contract: pressing the "Update view scenarios" / "Results
        viewer" button is the single source of truth for the viewer
        scenarios set.  We collect whatever is currently checked in the
        executed-scenarios tree, translate it to on-disk subdir names, and
        hand the resulting list to the viewer.  The viewer compares it
        against the scenarios recorded in
        ``output_parquet_comparison/_metadata.json`` and rebuilds the
        combined parquets only when the two sets differ — toggling
        scenarios *inside* the viewer never triggers a rebuild.
        """
        # Sync the persisted checked state with the live tree first so the
        # subdir derivation below sees the latest user edits.
        self._collect_checked_executed_scenarios()
        desired = self._main_window_checked_executed_subdirs()

        if (
            self._result_viewer is not None
            and self._result_viewer.winfo_exists()
        ):
            self._result_viewer._scenario_db_map = self._get_scenario_db_map()
            self._result_viewer.refresh_to_viewer_scenarios(desired)
            self._result_viewer.deiconify()
            self._result_viewer.lift()
            self._result_viewer.focus_force()
            self._update_view_results_btn()
            return

        from flextool.gui.result_viewer import ResultViewer  # matplotlib: loaded when first opened

        project_path = get_projects_dir() / self.current_project
        self._result_viewer = ResultViewer(
            master=self,
            project_path=project_path,
            settings=self.project_settings,
            scenario_db_map=self._get_scenario_db_map(),
            desired_viewer_scenarios=desired,
        )
        self._update_view_results_btn()
        # When the viewer closes, revert button text
        self._result_viewer.bind("<Destroy>", lambda e: self._update_view_results_btn(), add="+")

    def _main_window_checked_executed_subdirs(self) -> list[str]:
        """Return on-disk subdir names for currently-checked executed rows.

        Reads the executed scenarios tree, picks the rows whose check
        glyph is on, resolves each ``(source_number, scenario_name)`` pair
        through :func:`resolve_subdir_for_read`, and returns the list in
        tree order.  Used to derive the *desired viewer scenarios* set
        passed to :class:`ResultViewer` on cold-open or refresh.
        """
        from flextool.scenario_key import resolve_subdir_for_read
        bare_owners = self.project_settings.bare_output_owners
        result: list[str] = []
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if not values or values[0] != CHECK_ON:
                continue
            try:
                src_num = int(values[1])
            except (ValueError, IndexError):
                continue
            scen_name = values[2]
            subdir = resolve_subdir_for_read(bare_owners, src_num, scen_name)
            result.append(subdir)
        return result

    def _update_view_results_btn(self) -> None:
        """Update the Results viewer button text and style based on viewer and scenario state."""
        viewer_open = (
            self._result_viewer is not None
            and self._result_viewer.winfo_exists()
        )
        if viewer_open:
            self.view_results_btn.configure(text="Update view scenarios")
        else:
            self.view_results_btn.configure(text="Results viewer…")

        # Blue accent when there are checked executed scenarios (results to show)
        has_checked = False
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                has_checked = True
                break
        if has_checked:
            self.view_results_btn.configure(style="Accent.TButton")
        else:
            self.view_results_btn.configure(style="TButton")

    def _get_scenario_db_map(self) -> dict[str, Path]:
        """Build a mapping of scenario subdirs to database paths.

        Keys are the on-disk subdir form ``<source_number>_<scenario_name>``
        so the map does not alias same-named scenarios from different input
        sources. For each input source:

        - .sqlite files are used directly (possibly outside the project, for
          external references)
        - .xlsx files use their converted database (``project_paths.intermediate_db``)

        A source whose scenarios are not known now (a database at another data version, a file open for editing) has
        those of its results.
        """
        from flextool.scenario_key import resolve_subdir_for_read
        db_map: dict[str, Path] = {}
        if self.input_source_mgr is None:
            return db_map

        project_path = get_projects_dir() / self.current_project
        bare_owners = self.project_settings.bare_output_owners
        for source in self.input_source_mgr._sources:
            if source.file_type == "sqlite":
                db_path = self.input_source_mgr.resolve_path(source)
            else:
                db_path = project_paths.intermediate_db(project_path, self.input_source_mgr.resolve_path(source))

            if db_path.is_file():
                for scenario in source.scenarios or [
                        name for _folder, name in self.input_source_mgr.result_folders_for_number(source.number)]:
                    subdir = resolve_subdir_for_read(
                        bare_owners, source.number, scenario
                    )
                    db_map[subdir] = db_path

        return db_map

    # ── Output status indicator updates ──────────────────────────

    def _update_output_status(self) -> None:
        """Update the output status labels based on checked executed scenarios."""
        if not self.exec_scenario_mgr:
            self._reset_output_status()
            return

        # Gather checked (source_number, scenario_name) pairs from the executed tree
        checked_ids = self._get_checked_executed_ids()

        if not checked_ids:
            self._reset_output_status()
            self._update_view_results_btn()
            return

        # Check per-scenario outputs (keyed by compound key)
        from flextool.scenario_key import format_key
        outputs = self.exec_scenario_mgr.check_outputs(checked_ids)
        checked_keys = [format_key(sn, name) for sn, name in checked_ids]

        # Aggregate: all checked scenarios have the output?
        all_have_plots = all(outputs[k]["has_plots"] for k in checked_keys)
        all_have_excel = all(outputs[k]["has_excel"] for k in checked_keys)
        all_have_csvs = all(outputs[k]["has_csvs"] for k in checked_keys)

        # Check comparison outputs (comparison outputs are project-wide, not per-scenario)
        comp = self.exec_scenario_mgr.check_comparison_outputs([n for _, n in checked_ids])

        # For comparison outputs, verify that the currently checked compound
        # keys match the ones used to generate the last comparison.
        checked_set = set(checked_keys)
        comp_plots_match = comp["has_comp_plots"] and (
            checked_set == set(self.project_settings.comp_plots_scenarios)
        )
        comp_excel_match = comp["has_comp_excel"] and (
            checked_set == set(self.project_settings.comp_excel_scenarios)
        )

        status_map = {
            "scen_plots": all_have_plots,
            "scen_excel": all_have_excel,
            "scen_csvs":  all_have_csvs,
            "comp_plots": comp_plots_match,
            # The SpineDB is a project-wide accumulating database (one
            # alternative per executed scenario) with no per-set regen
            # event to match against, so its status is simple existence.
            "comp_spinedb": comp["has_comp_spinedb"],
            "comp_excel": comp_excel_match,
        }

        stale = self._comparisons_older_than_runs(checked_keys, status_map)

        # Status text on the button doubles as the indicator: \u2713 when the
        # output exists (italic when a member was run again after it), \u2298 on a
        # recorded failure, blank otherwise. The button itself is clickable to
        # (re-)generate.
        for key, has_output in status_map.items():
            self.output_status_labels[key].configure(style="Gen.Stale.TButton" if key in stale else "Gen.TButton")
            tip = self._output_status_tips.get(key)
            if tip is not None:
                tip.text = _COMPARISON_OLDER_TIP if key in stale else ""
            if has_output:
                self.output_status_labels[key].configure(text=_GEN_EXISTS)
                if key in self.output_action_btns:
                    self.output_action_btns[key].configure(style="Output.TButton")
            elif key in self._output_action_failed:
                self.output_status_labels[key].configure(text=_GEN_FAILED)
                if key in self.output_action_btns:
                    self.output_action_btns[key].configure(style="Output.Grey.TButton")
            else:
                self.output_status_labels[key].configure(text=_GEN_PENDING)
                if key in self.output_action_btns:
                    self.output_action_btns[key].configure(style="Output.Grey.TButton")

        self._update_view_results_btn()

    def _comparisons_older_than_runs(self, checked_keys: list[str], status_map: dict[str, bool]) -> set[str]:
        """The comparison outputs (``comp_plots``, ``comp_excel``) of the checked set that a member's run finished
        after (its run record's ``finished_at`` later than the output's file time)."""
        from flextool.gui.scenario_lists import run_finished_at
        from flextool.scenario_key import format_key

        wanted = set(checked_keys)
        finished = [
            when for info in self._executed_row_info.values()
            if format_key(info.source_number, info.name) in wanted
            and (when := run_finished_at(info.status)) is not None
        ]
        if not finished:
            return set()
        newest_run = max(finished)
        times = self.exec_scenario_mgr.comparison_output_times()
        return {key for key, when in times.items()
                if status_map.get(key) and when is not None and newest_run > when}

    def _reset_output_status(self) -> None:
        """Reset all output status indicators to the default blank state."""
        for key in self._output_display_names:
            self.output_status_labels[key].configure(text=_GEN_PENDING, style="Gen.TButton")
            tip = self._output_status_tips.get(key)
            if tip is not None:
                tip.text = ""
            if key in self.output_action_btns:
                self.output_action_btns[key].configure(style="Output.Grey.TButton")

    # ── Output generation button handlers ─────────────────────────

    def _ensure_output_action_mgr(self) -> OutputActionManager | None:
        """Return the OutputActionManager, creating it if needed."""
        if self.output_action_mgr is not None:
            # Ensure execution_mgr reference is up-to-date (it may have
            # been None when the OutputActionManager was first created
            # during project load, before any scenarios were queued).
            if self.output_action_mgr._execution_mgr is None:
                self._ensure_execution_mgr()
                self.output_action_mgr._execution_mgr = self.execution_mgr
            return self.output_action_mgr
        if not self.current_project:
            return None
        self._ensure_execution_mgr()
        self.output_action_mgr = self._new_output_action_mgr()
        return self.output_action_mgr

    def _new_output_action_mgr(self) -> OutputActionManager:
        """The output-action manager of the open project.  What its worker threads report comes to the Tk thread with the
        number of the project's opening, so a late report of a project that was left is told apart."""
        opening = self._output_actions_opening
        return OutputActionManager(
            project_path=get_projects_dir() / self.current_project,
            settings=self.project_settings,
            execution_mgr=self.execution_mgr,
            on_complete=lambda *done: self.post_to_main(self._handle_output_action_done, opening, *done),
        )

    def _forget_output_actions(self) -> None:
        """The open project is being left: its Gen. marks and running outputs are not the next project's."""
        self.output_action_mgr = None
        self._output_actions_opening += 1
        self._output_action_failed.clear()
        for key, button in self.output_status_labels.items():
            self._stop_spinner(key)
            button.configure(state="normal")

    def _start_output_action(self, key: str) -> list[tuple[int, str]] | None:
        """Common setup for output action buttons.

        Returns the checked (source_number, scenario_name) pairs, or None
        if there are none or the action manager is not available.
        """
        ids = self._get_checked_executed_ids()
        if not ids:
            message_box.tell(
                self, "Select executed scenarios first",
                "Tick scenarios in the Executed scenarios list, then try again.",
            )
            return None
        mgr = self._ensure_output_action_mgr()
        if mgr is None:
            return None
        self._output_action_failed.discard(key)
        self.output_status_labels[key].configure(state="disabled")
        self._start_spinner(key)
        self._show_job()
        return ids

    @safe_callback
    def _on_gen_scen_plots(self) -> None:
        """Generate plots for checked executed scenarios."""
        ids = self._start_output_action("scen_plots")
        if ids and self.output_action_mgr:
            self.output_action_mgr.run_scenario_plots(ids)

    @safe_callback
    def _on_gen_scen_excel(self) -> None:
        """Generate Excel files for checked executed scenarios."""
        ids = self._start_output_action("scen_excel")
        if ids and self.output_action_mgr:
            self.output_action_mgr.run_scenario_excel(ids)

    @safe_callback
    def _on_gen_scen_csvs(self) -> None:
        """Generate CSV files for checked executed scenarios."""
        ids = self._start_output_action("scen_csvs")
        if ids and self.output_action_mgr:
            self.output_action_mgr.run_scenario_csvs(ids)

    @safe_callback
    def _on_gen_comp_plots(self) -> None:
        """Generate comparison plots for checked executed scenarios."""
        from flextool.scenario_key import format_key
        ids = self._start_output_action("comp_plots")
        if ids and self.output_action_mgr:
            self.project_settings.comp_plots_scenarios = [
                format_key(sn, name) for sn, name in ids
            ]
            self._save_current_settings()
            self.output_action_mgr.run_comparison_plots(ids)

    @safe_callback
    def _on_gen_comp_excel(self) -> None:
        """Generate comparison Excel for checked executed scenarios."""
        from flextool.scenario_key import format_key
        ids = self._start_output_action("comp_excel")
        if ids and self.output_action_mgr:
            self.project_settings.comp_excel_scenarios = [
                format_key(sn, name) for sn, name in ids
            ]
            # The workbook it writes into the project folder (its name gives the number of folders compared).
            self.project_settings.comp_excel_workbook = project_paths.comparison_workbook(
                len(self.output_action_mgr.comparison_folders(ids)))
            self._save_current_settings()
            self.output_action_mgr.run_comparison_excel(ids)

    @safe_callback
    def _on_gen_comp_spinedb(self) -> None:
        """Explain that the SpineDB cannot be regenerated on demand.

        Unlike the other outputs, the SpineDB results database is built by
        the writer from the live solve namespaces (``s`` / ``par``); it is
        skipped on the parquet-replay path the other regen actions use.
        So there is no manual generate — the user enables Auto-gen and
        (re-)runs the scenarios.
        """
        message_box.tell(
            self, "Run the scenarios again to make the results database",
            "The GUI writes results.sqlite while the scenarios run; this button cannot make it from saved "
            "results. Tick its Auto-gen box and run the scenarios again.",
        )

    # ── Spinner animation for output actions ─────────────────────

    def _start_spinner(self, key: str) -> None:
        """Start an animated hourglass spinner next to the output action button."""
        label = self.output_status_labels.get(key)
        if label is None:
            return
        self._animate_spinner(key, 0)

    def _stop_spinner(self, key: str) -> None:
        """Stop the animated hourglass spinner."""
        timer_id = self._spinner_timer_ids.pop(key, None)
        if timer_id is not None:
            try:
                self.after_cancel(timer_id)
            except Exception:
                pass
        label = self.output_status_labels.get(key)
        if label is not None:
            label.configure(text=_GEN_PENDING)

    def _animate_spinner(self, key: str, frame_idx: int) -> None:
        """Update the spinner label to the next animation frame."""
        label = self.output_status_labels.get(key)
        if label is None or not self.winfo_exists():
            return
        char = _SPINNER_FRAMES[frame_idx % len(_SPINNER_FRAMES)]
        label.configure(text=char)
        next_idx = (frame_idx + 1) % len(_SPINNER_FRAMES)
        self._spinner_timer_ids[key] = self.after(
            500, self._animate_spinner, key, next_idx
        )

    def _record_auto_comparison(self, project_path: Path, folders: list[str], plots: bool,
                                workbook: str | None) -> None:
        """Record the comparison the execution manager made after a batch (on the Tk thread): the keys of its
        *folders* as the scenarios of the comparison pngs (*plots*) and of the workbook (*workbook*, relative to
        the project, else ``None``).  Ignored when the project changed since (the manager was another project's)."""
        from flextool.scenario_key import folder_key

        if not self.current_project or get_projects_dir() / self.current_project != project_path:
            return
        parquet = project_paths.parquet_dir(project_path)
        keys = [folder_key(parquet / f, self.project_settings.bare_output_owners) for f in folders]
        if plots:
            self.project_settings.comp_plots_scenarios = keys
        if workbook is not None:
            self.project_settings.comp_excel_scenarios = list(keys)
            self.project_settings.comp_excel_workbook = workbook
        self._save_current_settings()
        self._update_output_status()

    def _handle_output_action_done(self, opening: int, action_name: str, success: bool) -> None:
        """Re-enable the action button and refresh output status (runs on main thread); nothing for an action of a
        project that was left since (*opening*: :meth:`_new_output_action_mgr`)."""
        if opening != self._output_actions_opening:
            return
        self._stop_spinner(action_name)
        if not success:
            self._output_action_failed.add(action_name)
        if action_name in self.output_status_labels:
            if success:
                self.output_status_labels[action_name].configure(text=_GEN_EXISTS)
            else:
                self.output_status_labels[action_name].configure(text=_GEN_FAILED)
        if action_name in self.output_status_labels:
            self.output_status_labels[action_name].configure(state="normal")
        self._update_output_status()
        if not success:
            logger.warning("Output action '%s' finished with errors", action_name)

    # ── Show / Open button handlers ───────────────────────────────

    @safe_callback
    def _on_show_scen_plots(self) -> None:
        """Open the output_plots folder."""
        if not self.current_project:
            return
        project_path = get_projects_dir() / self.current_project
        plots_dir = project_paths.plots_dir(project_path)
        if plots_dir.is_dir():
            try:
                open_folder(plots_dir)
            except OSError as exc:
                logger.warning("Could not open plots folder: %s", exc)

    @safe_callback
    def _on_show_scen_excel(self) -> None:
        """Open the output_excel folder."""
        if not self.current_project:
            return
        project_path = get_projects_dir() / self.current_project
        excel_dir = project_paths.excel_dir(project_path)
        if excel_dir.is_dir():
            try:
                open_folder(excel_dir)
            except OSError as exc:
                logger.warning("Could not open Excel folder: %s", exc)

    @safe_callback
    def _on_show_scen_csvs(self) -> None:
        """Open the CSV folder for the checked executed scenarios."""
        if not self.current_project:
            return
        ids = self._get_checked_executed_ids()
        if not ids:
            return
        from flextool.scenario_key import resolve_subdir_for_read
        project_path = get_projects_dir() / self.current_project
        if len(ids) == 1:
            subdir = resolve_subdir_for_read(
                self.project_settings.bare_output_owners, *ids[0]
            )
            csv_dir = project_paths.csv_dir(project_path) / subdir
        else:
            csv_dir = project_paths.csv_dir(project_path)
        if csv_dir.is_dir():
            try:
                open_folder(csv_dir)
            except OSError as exc:
                logger.warning("Could not open CSV folder: %s", exc)

    @safe_callback
    def _on_show_comp_plots(self) -> None:
        """Open the output_plot_comparisons folder."""
        if not self.current_project:
            return
        project_path = get_projects_dir() / self.current_project
        comp_dir = project_paths.plot_comparisons_dir(project_path)
        if comp_dir.is_dir():
            try:
                open_folder(comp_dir)
            except OSError as exc:
                logger.warning("Could not open comparison plots folder: %s", exc)

    @safe_callback
    def _on_show_comp_excel(self) -> None:
        """Open the comparison workbook the last comparison wrote (recorded as ``comp_excel_workbook``)."""
        if not self.current_project:
            return
        mgr = self._ensure_output_action_mgr()
        if mgr is None:
            return
        xlsx = mgr.find_comparison_excel()
        if xlsx is not None:
            try:
                open_file_in_default_app(xlsx)
            except OSError as exc:
                logger.warning("Could not open comparison Excel: %s", exc)

    @safe_callback
    def _on_show_comp_spinedb(self) -> None:
        """Open the project-wide results.sqlite SpineDB.

        Prefer the Spine DB Editor when Spine Toolbox is installed in the
        environment running FlexTool (launched as
        ``python -m spinetoolbox.spine_db_editor.main``). If it is not,
        explain that Spine Toolbox can be added via 'Update FlexTool' and
        offer to open the file with the system's default .sqlite application
        instead.
        """
        if not self.current_project:
            return
        project_path = get_projects_dir() / self.current_project
        results_db = project_paths.results_db(project_path)
        if not results_db.is_file():
            message_box.tell(
                self, "Run the scenarios again to make the results database",
                f"{results_db.name} does not exist yet. Tick its Auto-gen box and run the scenarios again.",
            )
            return

        source_name = results_db.name
        if self.db_editor_mgr.is_editor_running(results_db):
            # Already open in a Spine DB Editor we launched — don't spawn a
            # duplicate window (there is no row button here to flash).
            message_box.tell(
                self, "The results database is already open",
                f"{source_name} is already open in the Spine DB Editor.",
            )
            return
        db_url = sqlite_url_string(results_db)
        proc = self.db_editor_mgr.open_database(db_url, results_db)
        if proc is None:
            # Spine Toolbox not installed here: inform the user, point at
            # 'Update FlexTool', and offer the system default .sqlite app
            # as a fallback. askyesnocancel: Yes=Update, No=default app,
            # Cancel=do nothing.
            choice = self._ask_install_toolbox(
                f"Install Spine Toolbox to open {source_name}",
                f"The Spine DB Editor, which opens {source_name}",
            )
            if choice == "update":
                self._on_update_flextool()
            elif choice == "other":
                try:
                    open_file_in_default_app(results_db)
                except OSError as exc:
                    logger.warning("Could not open results SpineDB: %s", exc)
            return
        # The Spine DB editor was launched, but an incomplete Spine
        # Toolbox install can still crash it on startup. Check shortly after
        # launch and explain the failure instead of leaving a silent no-op.
        self.after(2000, self._check_db_editor_launch, proc, source_name, results_db)

    # ── View scenario plots (from executed_tree view column) ──────

    def _view_scenario_plots(self, source_number: int, scenario_name: str) -> None:
        """Open the ResultViewer in single mode on the result folder of ``(source_number, scenario_name)``.

        The row is matched on both, so same-named scenarios from different sources don't alias.  An unchecked row
        is checked first (the viewer lists the checked rows); the viewer is opened or updated like the Results
        viewer button does, then shows the row's folder (``ResultViewer.show_folder``), which says why when it
        cannot.
        """
        from flextool.scenario_key import resolve_subdir_for_read

        if not self.current_project:
            return
        target_item: str | None = None
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[2] == scenario_name and str(values[1]) == str(source_number):
                target_item = item
                break

        if target_item is not None and not self._executed_row_checkable(target_item):
            self._open_run_log(target_item)
            return
        if target_item is not None and self.executed_tree.item(target_item, "values")[0] != CHECK_ON:
            self.executed_tree.set(target_item, "check", CHECK_ON)
            self._save_checked_executed_scenarios()

        self._open_or_raise_result_viewer()
        if self._result_viewer is not None and self._result_viewer.winfo_exists():
            self._result_viewer.show_folder(
                resolve_subdir_for_read(self.project_settings.bare_output_owners, source_number, scenario_name))
