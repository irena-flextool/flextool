"""The available and executed scenario lists: events, refresh, deleting results.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

import tkinter as tk

from flextool import project_paths
from flextool import run_record
from flextool.gui.project_utils import get_projects_dir
from flextool.gui._menus import popup_at_pointer
from flextool.scenario_key import format_key
from flextool.gui.data_models import ExecutedScenarioInfo
from flextool.gui.scenario_lists import executed_row_state, row_check_glyph
from flextool.gui.dialogs import message_box
from flextool.gui.error_handling import safe_callback
from flextool.gui.check_tree import CHECK_OFF, CHECK_ON
from flextool.gui.main_window._helpers import (
    EDITING_SOURCE_TAG,
    NEWER_SOURCE_TAG,
    STATUS_EDITING,
    UNREADABLE_RESCANS,
    UNREADABLE_RESCAN_MS,
    _is_ghost_iid,
)
from flextool.gui.main_window._source_tree import editing_tip, newer_database_tip


def _available_tags(source_number: int, editing: set[int], newer: set[int]) -> tuple[str, ...]:
    """The tags of an Available scenarios row of source *source_number*: newer than this FlexTool (grey, not
    checkable) and / or open for editing (the editing colour)."""
    return ((NEWER_SOURCE_TAG,) if source_number in newer else ()) + (
        (EDITING_SOURCE_TAG,) if source_number in editing else ())


class ScenarioListsMixin:
    """The main window's available and executed scenario lists."""

    def _on_available_toggled(self, _changed: list[str]) -> None:
        """CheckTreeController callback for available_tree."""
        self._update_add_to_execution_style()
        self._save_checked_available_scenarios()

    def _on_executed_toggled(self, _changed: list[str]) -> None:
        """CheckTreeController callback for executed_tree."""
        self._update_output_status()
        self._save_checked_executed_scenarios()

    def _on_executed_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Handle the "view" column on click; check column is owned by the controller."""
        tree = self.executed_tree
        region = tree.identify_region(event.x, event.y)
        if region != "cell":
            return
        column = tree.identify_column(event.x)
        if column == "#4":  # "view" column
            item = tree.identify_row(event.y)
            if item:
                values = tree.item(item, "values")
                if values and values[3]:
                    self._open_executed_row(item)

    def _executed_row_checkable(self, item: str) -> bool:
        """Whether an executed-tree row may be checked (``run_record.results_usable`` of its folder's record)."""
        info = self._executed_row_info.get(item)
        return info is None or info.checkable

    def _open_executed_row(self, item: str) -> None:
        """The ▶ of an executed row: its results, or, when its latest run did not succeed, that run's log."""
        values = self.executed_tree.item(item, "values")
        if not values:
            return
        if not self._executed_row_checkable(item):
            self._open_run_log(item)
            return
        try:
            src_num = int(values[1])
        except (ValueError, IndexError):
            return
        self._view_scenario_plots(src_num, values[2])

    def _open_run_log(self, item: str) -> None:
        """Show the ``_run.log`` of an executed row's folder in a log window."""
        from flextool.gui.output_log_window import OutputLogWindow
        from flextool.scenario_key import resolve_subdir_for_read
        from flextool.run_record import RUN_LOG_FILE, read_log_excerpt

        if not self.current_project:
            return
        values = self.executed_tree.item(item, "values")
        info = self._executed_row_info.get(item)
        try:
            src_num = int(values[1])
        except (ValueError, IndexError):
            return
        if info is not None and info.log_lines is not None:
            # A run that failed before its result folder existed: the log its job showed.
            window = OutputLogWindow(self, f"Run log: {values[2]}")
            window.append_line(f"# {info.unusable_reason}")
            window.append_line("")
            for line in info.log_lines:
                window.append_line(line)
            return
        subdir = resolve_subdir_for_read(self.project_settings.bare_output_owners, src_num, values[2])
        log_path = get_projects_dir() / project_paths.parquet_dir(self.current_project) / subdir / RUN_LOG_FILE
        window = OutputLogWindow(self, f"Run log: {subdir}")
        if info is not None and info.unusable_reason:
            window.append_line(f"# {info.unusable_reason}")
            window.append_line("")
        try:
            # Read and closed at once: the run may still be writing it (Windows keeps no lock then).  A long log
            # is shown as its head and tail, with a line that says how much is left out and where the whole is.
            text, _left_out = read_log_excerpt(log_path)
        except OSError as exc:
            window.append_line(f"No run log in {log_path.parent}: {exc}")
        else:
            for line in text.splitlines():
                window.append_line(line)

    def _on_executed_motion(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Over a row, its state (``executed_row_state``): why it cannot be checked and that ▶ opens its log, that
        its input file changed after the run, or the warnings that change what the model did."""
        item = self.executed_tree.identify_row(event.y)
        info = self._executed_row_info.get(item) if item else None
        tip_text = executed_row_state(info).tooltip if info is not None else None
        if tip_text is None:
            self._hide_executed_state_tip()
            return
        self._show_row_tip("_executed_state_tip", event, tip_text, wraplength=self._char_width * 60)

    def _hide_executed_state_tip(self) -> None:
        self._hide_row_tip("_executed_state_tip")

    def _on_available_right_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Show context menu for available scenarios tree."""
        tree = self.available_tree
        item = tree.identify_row(event.y)
        if item:
            if item not in tree.selection():
                tree.selection_set(item)
        menu = self._styled_popup_menu(self)
        menu.add_command(label="Check/uncheck selected", command=self._on_check_selected)
        menu.add_separator()
        menu.add_command(
            label="Add selected to execution jobs",
            command=self._on_add_selected_to_execution,
        )
        popup_at_pointer(menu, event)

    def _on_executed_right_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Show context menu for executed scenarios tree."""
        tree = self.executed_tree
        item = tree.identify_row(event.y)
        if item:
            if item not in tree.selection():
                tree.selection_set(item)

        menu = self._styled_popup_menu(self)
        menu.add_command(
            label="Check/uncheck selected",
            command=self._on_executed_space_from_menu,
        )
        menu.add_separator()
        # View — only if a single scenario is right-clicked and has plots
        if item:
            values = tree.item(item, "values")
            if values and values[3]:  # has view text
                menu.add_command(
                    label="View results" if self._executed_row_checkable(item) else "Open run log",
                    command=lambda i=item: self._open_executed_row(i),
                )
                menu.add_separator()
        menu.add_command(
            label="Delete irrevocably",
            command=self._on_delete_results,
        )
        popup_at_pointer(menu, event)

    def _on_executed_space_from_menu(self) -> None:
        """Toggle checkboxes for selected items in executed_tree (from context menu)."""
        self._executed_check_ctrl.toggle_selected()

    def _refresh_and_autocheck_scenario(
        self, source_number: int, scenario_name: str, finish_timestamp: str = "",
    ) -> None:
        """Refresh executed scenarios and auto-check the newly completed one, the row of
        ``(source_number, scenario_name)`` (same-named scenarios of two sources are two rows).

        A row that cannot be checked (its run record says the run did not succeed or wrote no parquet) is
        left unchecked.
        """
        self._refresh_executed_scenarios()
        # Find and check the newly completed scenario, updating timestamp
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[2] == scenario_name and str(values[1]) == str(source_number):
                if not self._executed_row_checkable(item):
                    break
                self.executed_tree.set(item, "check", CHECK_ON)
                if finish_timestamp:
                    self.executed_tree.set(item, "timestamp", finish_timestamp)
                break
        self._update_output_status()

    def _checked_source_keys(self) -> list[str]:
        """The keys (``InputSourceInfo.key``: the row iids) of the input sources whose checkboxes are checked."""
        return [
            item for item in self.input_sources_tree.get_children()
            if (values := self.input_sources_tree.item(item, "values")) and values[0] == CHECK_ON
        ]

    def _update_available_scenarios(self) -> None:
        """Repopulate the available scenarios treeview based on selected input sources."""
        # Clear available scenarios tree
        for item in self.available_tree.get_children():
            self.available_tree.delete(item)

        selected_sources = self._checked_source_keys() if self.input_source_mgr else []
        has_sources = any(not _is_ghost_iid(item) for item in self.input_sources_tree.get_children())
        if self.input_source_mgr and has_sources and not selected_sources:
            self.available_hint.place(in_=self.available_tree, relx=0.5, rely=0.3, anchor="center")
        else:
            self.available_hint.place_forget()
        if not self.input_source_mgr:
            self._update_add_to_execution_style()
            return

        # No source ticked: no scenarios (get_all_scenarios of no keys would list every source's).
        scenarios = self.input_source_mgr.get_all_scenarios(selected_sources) if selected_sources else []

        # Apply persistent ordering via AvailableScenarioManager
        if self.avail_scenario_mgr:
            scenarios = self.avail_scenario_mgr.update_scenarios(scenarios)

        editing = self._editing_source_numbers()
        newer = self._newer_source_numbers()
        saved_checked_avail = set(self.project_settings.checked_available_scenarios)
        for scenario in scenarios:
            key = format_key(scenario.source_number, scenario.name)
            checkable = scenario.source_number not in newer
            check_char = CHECK_ON if checkable and key in saved_checked_avail else CHECK_OFF
            self.available_tree.insert(
                "",
                "end",
                values=(check_char, scenario.source_number, scenario.name),
                tags=_available_tags(scenario.source_number, editing, newer),
            )

        # Apply current sort mode
        if self._available_sort_mode == "alpha":
            self._sort_tree_items(self.available_tree, col_index=2, numeric=False)
        else:
            self._sort_tree_items(self.available_tree, col_index=1, numeric=True)

        self._update_add_to_execution_style()

    def _update_available_scenario_tags(self) -> None:
        """Update the editing / newer-database tags of the available scenario rows without repopulating them."""
        editing = self._editing_source_numbers()
        newer = self._newer_source_numbers()
        for item in self.available_tree.get_children():
            values = self.available_tree.item(item, "values")
            if not values:
                continue
            try:
                source_num = int(values[1])
            except (ValueError, IndexError):
                continue
            self.available_tree.item(item, tags=_available_tags(source_num, editing, newer))

    def _editing_source_numbers(self) -> set[int]:
        """The numbers of the input sources whose row shows them open for editing (▶)."""
        numbers: set[int] = set()
        for item in self.input_sources_tree.get_children():
            values = self.input_sources_tree.item(item, "values")
            if values and values[3] == STATUS_EDITING:
                try:
                    numbers.add(int(values[2]))
                except (ValueError, IndexError):
                    pass
        return numbers

    def _newer_source_numbers(self) -> set[int]:
        """The numbers of the input sources that are databases newer than this FlexTool (their scenarios are
        listed but cannot be checked)."""
        mgr = self.input_source_mgr
        if mgr is None:
            return set()
        return {s.number for s in mgr._sources if s.newer_version is not None}

    def _available_row_checkable(self, item: str) -> bool:
        """Whether an Available scenarios row may be checked: not one of a database newer than this FlexTool."""
        try:
            return not self.available_tree.tag_has(NEWER_SOURCE_TAG, item)
        except tk.TclError:
            return False

    def _available_row_source(self, item: str):
        """The live input source of the Available scenarios row *item*, else ``None``."""
        mgr = self.input_source_mgr
        values = self.available_tree.item(item, "values") if item else ()
        if mgr is None or not values:
            return None
        try:
            number = int(values[1])
        except (ValueError, IndexError):
            return None
        return next((s for s in mgr._sources if s.number == number), None)

    def _on_available_motion(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Over a row of a source open for editing or of a database newer than this FlexTool, say so."""
        item = self.available_tree.identify_row(event.y)
        tags = self.available_tree.item(item, "tags") if item else ()
        source = self._available_row_source(item) if tags else None
        if source is None:
            self._hide_available_row_tip()
            return
        lines: list[str] = []
        if NEWER_SOURCE_TAG in tags and source.newer_version is not None:
            lines.append(newer_database_tip(source))
        if EDITING_SOURCE_TAG in tags:
            lines.append(editing_tip(source.name))
        if not lines:
            self._hide_available_row_tip()
            return
        self._show_row_tip("_available_row_tip", event, "\n\n".join(lines), wraplength=self._char_width * 60)

    def _hide_available_row_tip(self) -> None:
        self._hide_row_tip("_available_row_tip")

    # ── Executed scenarios management ────────────────────────────

    def _refresh_executed_scenarios(self) -> None:
        """Scan for executed scenario results and repopulate the executed_tree.

        Preserves existing checkbox states so that auto-checked scenarios
        (from ``_refresh_and_autocheck_scenario``) are not unchecked.
        """
        # Remember which (source_number, scenario_name) pairs are currently checked
        previously_checked: set[tuple[int, str]] = set()
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                try:
                    previously_checked.add((int(values[1]), values[2]))
                except (ValueError, IndexError):
                    pass

        # Clear executed scenarios tree
        for item in self.executed_tree.get_children():
            self.executed_tree.delete(item)

        if not self.exec_scenario_mgr:
            return

        executed = self._with_window_outcomes(self.exec_scenario_mgr.scan_executed())

        # On first load (no items were in tree), restore from saved settings
        if not previously_checked:
            from flextool.scenario_key import parse_key
            for k in self.project_settings.checked_executed_scenarios:
                previously_checked.add(parse_key(k))

        current_source_numbers = set(
            self.project_settings.input_source_numbers.values()
        )
        self._executed_row_info = {}
        dropped_check = False
        for info in executed:
            key = (info.source_number, info.name)
            check_char = row_check_glyph(info, key in previously_checked)
            if key in previously_checked and not info.checkable:
                # Its latest run stopped succeeding: unchecked, so no checked list holds it.
                dropped_check = True
            view_text = "\u25b6"
            tags = ("orphan",) if info.source_number not in current_source_numbers else ()
            state = executed_row_state(info)
            if state.tag is not None:
                tags = (*tags, state.tag)
            iid = self.executed_tree.insert(
                "",
                "end",
                values=(check_char, info.source_number, info.name, view_text, info.timestamp, state.run_mark),
                tags=tags,
            )
            self._executed_row_info[iid] = info
        if dropped_check:
            self._save_checked_executed_scenarios()

        # Apply current sort mode
        if self._executed_sort_mode == "alpha":
            self._sort_tree_items(self.executed_tree, col_index=2, numeric=False)
        elif self._executed_sort_mode == "number":
            self._sort_tree_items(
                self.executed_tree, col_index=1, numeric=True, secondary_col=4,
            )
        else:  # timestamp
            self._sort_tree_items(self.executed_tree, col_index=4, numeric=False, by_time=True)

        self._update_output_status()
        self._rescan_unreadable_rows(executed)

    def _with_window_outcomes(self, executed: list[ExecutedScenarioInfo]) -> list[ExecutedScenarioInfo]:
        """*executed* with what this window knows of its own runs beyond their folders: a run whose final record
        could not be written (its record still says ``running``) is failed with that reason, and a run that failed
        before its result folder existed is a failed row of its own (``ExecutionManager.failed_runs``)."""
        from flextool.gui.execution_manager._outcomes import shown_path

        mgr = self.execution_mgr
        if mgr is None:
            return executed
        for info in executed:
            status = info.status
            if info.folder is None or status is None or status.get("state") != "running":
                continue
            reason = mgr.unwritten_record(info.folder, status.get("run_id"))
            if reason is not None:
                info.run_state, info.unusable_reason, info.checkable = "failed", reason, False
        listed = {(info.source_number, info.name) for info in executed}
        for run in mgr.failed_runs():
            if (run.source_number, run.scenario_name) in listed:
                continue
            executed.append(ExecutedScenarioInfo(
                name=run.scenario_name, source_number=run.source_number, timestamp=run.finish_timestamp,
                run_state="failed", checkable=False, log_lines=run.log_lines,
                unusable_reason=(f"latest run failed: {run.reason}; it has no result folder "
                                 f"{shown_path(run.folder, mgr.project_path)}"),
            ))
        return executed

    def _rescan_unreadable_rows(self, executed: list[ExecutedScenarioInfo]) -> None:
        """Scan the executed list again in 1.5 s when a row's run record could not be read (at most 3 times).

        The list is refreshed when a job ends, the moment a record is most often being finished in place; nothing
        else would refresh it, so its row would show "…" until another job ended.  The count starts again once
        every record reads.
        """
        if not any(info.run_state == run_record.UNREADABLE_STATE for info in executed):
            self._unreadable_rescans_left = UNREADABLE_RESCANS
            return
        if self._unreadable_rescan_id is not None or self._unreadable_rescans_left <= 0:
            return
        self._unreadable_rescans_left -= 1

        def rescan() -> None:
            self._unreadable_rescan_id = None
            self._refresh_executed_scenarios()

        self._unreadable_rescan_id = self.after(UNREADABLE_RESCAN_MS, rescan)

    def _on_executed_selection_changed(self, _event: tk.Event) -> None:  # type: ignore[type-arg]
        """Update output status indicators when executed_tree selection changes."""
        self._update_output_status()

    # ── Delete results handler ───────────────────────────────────

    @safe_callback
    def _on_delete_results(self) -> None:
        """Delete output files for selected (highlighted) scenarios in executed_tree."""
        if not self.exec_scenario_mgr or not self.current_project:
            return

        # Gather (source_number, scenario_name) pairs from the executed tree
        selected_ids: list[tuple[int, str]] = []
        for item in self.executed_tree.selection():
            values = self.executed_tree.item(item, "values")
            if not values:
                continue
            try:
                selected_ids.append((int(values[1]), values[2]))
            except (ValueError, IndexError):
                continue

        if not selected_ids:
            return

        if message_box.ask(
            self, "Delete these results?",
            "All output files of these scenarios are deleted (parquet, plots, Excel, CSV):",
            message_box.all_names([name for _, name in selected_ids]),
            "This cannot be undone.",
            buttons=(("Delete", "delete"), ("Cancel", None)), kind="danger",
        ) != "delete":
            return

        self.exec_scenario_mgr.delete_results(selected_ids)
        if self.execution_mgr is not None:
            for source_number, name in selected_ids:  # a run that failed before its folder existed: its row goes
                self.execution_mgr.forget_failed_run(source_number, name)
        # Ownership of bare names may have been released → persist.
        self._save_current_settings()
        # Sweep dangling scenario references from settings.yaml. The
        # delete may have removed the last on-disk backing for scenarios
        # whose source has also already been removed.
        if self._prune_dangling_scenario_state():
            self._save_current_settings()
        self._refresh_executed_scenarios()

    def _get_checked_executed_ids(self) -> list[tuple[int, str]]:
        """Return (source_number, scenario_name) pairs for each checked executed row."""
        checked: list[tuple[int, str]] = []
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                try:
                    checked.append((int(values[1]), values[2]))
                except (ValueError, IndexError):
                    continue
        return checked
