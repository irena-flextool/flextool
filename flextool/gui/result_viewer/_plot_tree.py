"""The plot tree: populating it from the plot config, greying out entries without data, selection, arrow keys and the
hover tooltip.

A mixin of :class:`flextool.gui.result_viewer.ResultViewer`.
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path

from flextool import project_paths
from flextool.gui.plot_config_reader import PlotEntry, parse_plot_config
from flextool.gui.result_viewer._helpers import _DISPATCH_GROUP_PREFIX, _DISPATCH_NODE_PREFIX, _is_dispatch_iid


class PlotTreeMixin:
    """The result viewer's plot tree."""

    # ------------------------------------------------------------------
    # Plot tree population
    # ------------------------------------------------------------------

    def _get_config_path_for_mode(self) -> Path:
        """Return the config path for the current mode."""
        mode = self._mode.get()
        if mode == "comparison":
            return self._comparison_config_path
        return self._single_config_path

    def _populate_plot_tree(self) -> None:
        """Parse config YAML and build the plot tree."""
        # Clear existing tree
        for item in self._plot_tree.get_children():
            self._plot_tree.delete(item)
        self._tree_entry_map.clear()

        mode = self._mode.get()
        if mode == "network" or mode == "dispatch":
            return

        config_path = self._get_config_path_for_mode()
        parsed = parse_plot_config(config_path)
        self._plot_groups = parsed.groups
        self._template_default_durations = dict(parsed.default_durations)

        # The tree shows names only: the group / entry numbers order the tree and key the remembered selection
        # (``last_entry``), but they would take room in the narrow pane.
        for group in self._plot_groups:
            group_iid = f"group_{group.number}"
            group_text = group.name
            # The unit / connection details (8) and the extras (9) start
            # collapsed; a remembered selection inside reopens its group.
            self._plot_tree.insert(
                "", "end", iid=group_iid, text=group_text,
                open=str(group.number) not in ("8", "9"),
            )

            for entry in group.entries:
                entry_iid = f"entry_{entry.number}"
                self._plot_tree.insert(
                    group_iid, "end", iid=entry_iid, text=entry.full_name,
                )
                self._tree_entry_map[entry_iid] = entry

        # Collect all unique variant letters and size the canvas
        self._collect_all_variant_letters()
        self._update_variant_canvas_width()

        # Grey out entries without matching parquet data
        self._update_tree_availability()

        # Try to restore last selected entry or select first available
        self._restore_or_select_first_entry()

    def _load_availability_from_dir(self, plan_dir: Path) -> set[tuple[str, str]]:
        """Load availability manifest from plan_dir/_availability.json."""
        import json

        avail_path = plan_dir / "_availability.json"
        if not avail_path.exists():
            return set()
        try:
            with open(avail_path, encoding="utf-8") as f:
                data = json.load(f)
            return {(r, s) for r, s in data.get("available", [])}
        except (json.JSONDecodeError, OSError):
            return set()

    def _resolve_comparison_availability(self) -> set[tuple[str, str]]:
        """Return the (result_key, sub_config) availability for comparison mode.

        Resolution order:

        1. If ``output_parquet_comparison/plot_plans/_availability.json``
           exists AND ``output_parquet_comparison/_metadata.json`` records
           the same viewer-scenarios set as
           :meth:`_get_comparison_viewer_scenarios`, use the combined
           availability file (authoritative for the actual combined plan
           parquets).
        2. Else compute the **union** of each viewer scenario's per-scenario
           ``output_parquet/<scenario>/plot_plans/_availability.json``.
           This makes grey-out state accurate immediately after a "Update
           view scenarios" press, before the slow combine has finished
           rewriting the comparison availability file.
        3. Else return an empty set (everything greys out, no plans known).

        A per-scenario file missing for one of the viewer scenarios is
        treated as "no contribution" — the union proceeds with whatever
        files are present.  This silently drops coverage for that scenario
        until its per-scenario run finishes; that's deliberate so the user
        sees the most accurate available picture without erroring out.
        """
        comparison_plan_dir = (
            project_paths.parquet_comparison_dir(self._project_path) / "plot_plans"
        )
        comparison_avail_path = comparison_plan_dir / "_availability.json"

        viewer_scenarios = self._get_comparison_viewer_scenarios()
        viewer_set = {str(s) for s in viewer_scenarios}

        if comparison_avail_path.exists():
            metadata_scenarios = set(self._read_metadata_scenarios())
            if metadata_scenarios == viewer_set and viewer_set:
                return self._load_availability_from_dir(comparison_plan_dir)

        if not viewer_set:
            return set()

        union: set[tuple[str, str]] = set()
        for scenario in viewer_scenarios:
            plan_dir = (
                project_paths.parquet_dir(self._project_path) / scenario / "plot_plans"
            )
            union |= self._load_availability_from_dir(plan_dir)
        return union

    def _update_tree_availability(self) -> None:
        """Grey out entries that have no matching parquet/plan data for selected scenario(s).

        Also stores the loaded availability set in ``self._current_availability``
        so that the variant grid can distinguish *defined-but-unavailable* from
        *available* variants.
        """
        mode = self._mode.get()

        if mode == "comparison":
            available_pairs = self._resolve_comparison_availability()
        else:
            scenarios = self._get_selected_scenarios()
            if not scenarios:
                # No scenario selected -- mark all as disabled
                self._current_availability = set()
                for iid in self._tree_entry_map:
                    self._plot_tree.item(iid, tags=("disabled",))
                return

            # Merge availability across all selected scenarios
            available_pairs: set[tuple[str, str]] = set()
            for scenario in scenarios:
                plan_dir = project_paths.parquet_dir(self._project_path) / scenario / "plot_plans"
                available_pairs |= self._load_availability_from_dir(plan_dir)

        self._current_availability = available_pairs

        for iid, entry in self._tree_entry_map.items():
            # An entry is available if ANY of its variants has data
            has_any = any(
                (v.result_key, v.sub_config) in available_pairs
                or (v.result_key, "*") in available_pairs
                for v in entry.variants
            )
            if has_any:
                self._plot_tree.item(iid, tags=())
            else:
                self._plot_tree.item(iid, tags=("disabled",))

    def _is_entry_disabled(self, iid: str) -> bool:
        """Return True if the tree item has the 'disabled' tag."""
        return "disabled" in self._plot_tree.item(iid, "tags")

    def _restore_or_select_first_entry(self) -> None:
        """Select the last entry from settings, or the first available entry."""
        target_iid = f"entry_{self._viewer_settings.last_entry}" if self._viewer_settings.last_entry else ""

        if target_iid and self._plot_tree.exists(target_iid) and not self._is_entry_disabled(target_iid):
            self._plot_tree.selection_set(target_iid)
            self._plot_tree.see(target_iid)
            return

        # Select first non-disabled entry
        for group_iid in self._plot_tree.get_children():
            for entry_iid in self._plot_tree.get_children(group_iid):
                if not self._is_entry_disabled(entry_iid):
                    self._plot_tree.selection_set(entry_iid)
                    self._plot_tree.see(entry_iid)
                    return

    # ------------------------------------------------------------------
    # Tree selection
    # ------------------------------------------------------------------

    def _on_tree_selected(self, _event: tk.Event | None = None) -> None:
        """Handle plot tree selection change."""
        selection = self._plot_tree.selection()
        if not selection:
            return

        iid = selection[0]

        # Skip group headers — let the tree handle expand/collapse
        if iid.startswith("group_"):
            return

        # Handle dispatch mode.  ``_display_dispatch_iid`` routes a node
        # child (``dispatchnode_``) vs a nodeGroup parent (``dispatch_``).
        if _is_dispatch_iid(iid):
            self._file_index = 0
            scenarios = self._get_selected_scenarios()
            if scenarios:
                self._display_dispatch_iid(scenarios[0], iid)
            return

        # If disabled, find nearest non-disabled entry
        if self._is_entry_disabled(iid):
            self._restore_or_select_first_entry()
            return

        entry = self._tree_entry_map.get(iid)
        if entry is None:
            return

        # Update viewer settings
        self._viewer_settings.last_entry = entry.number

        # Update active entry iid
        self._active_entry_iid = iid

        # Reset file index and forget the live plan
        self._file_index = 0
        self._file_count = 1
        self._clear_live_plan()

        self._update_file_nav()
        self._populate_variant_panel(entry)
        self._trigger_replot()

    # ------------------------------------------------------------------
    # Tree keyboard navigation
    # ------------------------------------------------------------------

    def _get_all_visible_items(self) -> list[str]:
        """Return flat list of all visible tree items (groups + entries)."""
        visible: list[str] = []
        for group_iid in self._plot_tree.get_children():
            visible.append(group_iid)
            if self._plot_tree.item(group_iid, "open"):
                for entry_iid in self._plot_tree.get_children(group_iid):
                    visible.append(entry_iid)
        return visible

    def _should_skip_item(self, iid: str) -> bool:
        """Return True if this item should be skipped during navigation.

        Open groups are skipped (their children are visible).
        Closed groups stop the cursor so the user can open them.
        Disabled (greyed-out) entries are always skipped.
        """
        if "disabled" in self._plot_tree.item(iid, "tags"):
            return True
        if not iid.startswith("group_"):
            return False
        return bool(self._plot_tree.item(iid, "open"))

    def _on_tree_key_right(self, event: tk.Event) -> str:
        """Handle Right arrow in tree.

        On a closed group: open it (default behavior).
        On an entry or open group: move focus to variant canvas.
        """
        selection = self._plot_tree.selection()
        if selection:
            iid = selection[0]
            if iid.startswith("group_") and not self._plot_tree.item(iid, "open"):
                # Let default handler open the branch
                self._plot_tree.item(iid, open=True)
                self._plot_tree.event_generate("<<TreeviewOpen>>")
                return "break"
        # Move focus to variant canvas
        self._variant_canvas.focus_set()
        return "break"

    def _on_tree_key_left(self, event: tk.Event) -> str:
        """Handle Left arrow in tree.

        On an open group: close it.
        On an entry: select the parent group if it's open, or do nothing.
        """
        selection = self._plot_tree.selection()
        if selection:
            iid = selection[0]
            if iid.startswith("group_") and self._plot_tree.item(iid, "open"):
                self._plot_tree.item(iid, open=False)
                self._plot_tree.event_generate("<<TreeviewClose>>")
                return "break"
            if iid.startswith("entry_"):
                # Move to parent group
                parent = self._plot_tree.parent(iid)
                if parent:
                    self._plot_tree.selection_set(parent)
                    self._plot_tree.see(parent)
                return "break"
        return "break"

    def _on_tree_key_up(self, event: tk.Event) -> str:
        """Move selection up in the tree.

        Skips open group headers (their children are navigable instead).
        Stops on closed group headers so user can open them.
        """
        visible = self._get_all_visible_items()
        selection = self._plot_tree.selection()
        if not selection:
            return "break"
        current = selection[0]
        if current not in visible:
            # Current item not visible (e.g., parent was closed) — select last visible
            if visible:
                self._plot_tree.selection_set(visible[-1])
                self._plot_tree.see(visible[-1])
            return "break"
        idx = visible.index(current)
        for new_idx in range(idx - 1, -1, -1):
            if not self._should_skip_item(visible[new_idx]):
                self._plot_tree.selection_set(visible[new_idx])
                self._plot_tree.see(visible[new_idx])
                self._plot_tree.event_generate("<<TreeviewSelect>>")
                return "break"
        return "break"

    def _on_tree_key_down(self, event: tk.Event) -> str:
        """Move selection down in the tree.

        Skips open group headers (their children are navigable instead).
        Stops on closed group headers so user can open them.
        """
        visible = self._get_all_visible_items()
        selection = self._plot_tree.selection()
        if not selection:
            return "break"
        current = selection[0]
        if current not in visible:
            # Current item not visible — select first visible
            if visible:
                self._plot_tree.selection_set(visible[0])
                self._plot_tree.see(visible[0])
            return "break"
        idx = visible.index(current)
        for new_idx in range(idx + 1, len(visible)):
            if not self._should_skip_item(visible[new_idx]):
                self._plot_tree.selection_set(visible[new_idx])
                self._plot_tree.see(visible[new_idx])
                self._plot_tree.event_generate("<<TreeviewSelect>>")
                return "break"
        return "break"

    # ------------------------------------------------------------------
    # Tree tooltip
    # ------------------------------------------------------------------

    def _on_tree_motion(self, event: tk.Event) -> None:
        """Show tooltip with full name when hovering over an entry."""
        item = self._plot_tree.identify_row(event.y)
        if not item or (
            not item.startswith("entry_") and not _is_dispatch_iid(item)
        ):
            self._hide_tooltip()
            return

        # Dispatch items show the nodeGroup / node name.  Check the node
        # prefix first; node iids are position-qualified, so recover the
        # node name from the map rather than slicing the prefix.
        if item.startswith(_DISPATCH_NODE_PREFIX):
            full_text = self._dispatch_node_iids.get(item, "")
        elif item.startswith(_DISPATCH_GROUP_PREFIX):
            full_text = item[len(_DISPATCH_GROUP_PREFIX):]
        else:
            entry = self._tree_entry_map.get(item)
            if entry is None:
                self._hide_tooltip()
                return
            full_text = self._entry_tooltip_text(entry)
        self._show_tooltip(event, full_text)

    def _on_variant_grid_motion(self, event: tk.Event) -> None:
        """Hovering a variant letter shows the tooltip of its plot's name (the letters, their units and scope)."""
        iid = self._variant_row_at(event.y)
        entry = self._tree_entry_map.get(iid) if iid is not None else None
        if entry is None:
            self._hide_tooltip()
            return
        self._show_tooltip(event, self._entry_tooltip_text(entry))

    def _show_tooltip(self, event: tk.Event, full_text: str) -> None:
        """Show *full_text* in the tooltip next to the pointer of *event* (moved there when it is showing)."""
        if self._tooltip is not None:
            try:
                self._tooltip_label.configure(text=full_text)
                self._tooltip.geometry(
                    f"+{event.x_root + 15}+{event.y_root + 10}"
                )
                return
            except tk.TclError:
                self._tooltip = None

        self._tooltip = tk.Toplevel(self)
        self._tooltip.wm_overrideredirect(True)
        self._tooltip.wm_geometry(f"+{event.x_root + 15}+{event.y_root + 10}")

        # Use a plain tk.Label (not ttk) so we can set explicit colors
        # that work in both light and dark themes.
        self._tooltip_label = tk.Label(
            self._tooltip, text=full_text,
            background="#333333", foreground="#ffffff",
            relief="solid", borderwidth=1,
            padx=4, pady=2,
            justify="left", anchor="w",
        )
        self._tooltip_label.pack()

    def _entry_tooltip_text(self, entry: PlotEntry) -> str:
        """Entry label plus, per temporal variant, the output's unit and
        semantics from the derived metadata catalog.  Makes the
        rate-vs-annualized distinction (e.g. ``[t] MW · instantaneous`` vs
        ``[d] MWh/a · annualized``) visible on hover without opening the file.
        """
        from flextool.process_outputs._output_meta import result_variant_summary, written_variant_summary

        # With node units (some node not MWh), the units the selected scenario's run wrote.
        finder = getattr(self, "_tooltip_scenario_folder", None)
        folder = finder() if finder is not None else None
        lines = [entry.full_name]
        seen: set[tuple[str, str]] = set()
        for variant in entry.variants:
            key = (variant.letter, variant.result_key)
            if key in seen:
                continue
            seen.add(key)
            summary = (written_variant_summary(folder, variant.result_key, variant.letter)
                       if folder is not None else None)
            if summary is None:
                summary = result_variant_summary(variant.result_key, variant.letter)
            if summary is None:
                continue
            unit, semantics, _desc = summary
            lines.append(f"   [{variant.letter}] {unit or 'ratio'} · {semantics}")
        return "\n".join(lines)

    def _tooltip_scenario_folder(self):
        """The parquet folder of the scenario the hover describes (the first selected one in single mode),
        ``None`` in comparison mode, without a selection, or on a viewer without its scenario widgets."""
        mode = getattr(self, "_mode", None)
        if mode is None or getattr(self, "_project_path", None) is None:
            return None
        try:
            if mode.get() == "comparison":
                return None
            scenarios = self._get_selected_scenarios()
        except (AttributeError, tk.TclError):
            return None
        return project_paths.parquet_dir(self._project_path) / scenarios[0] if scenarios else None

    def _hide_tooltip(self, _event: tk.Event | None = None) -> None:
        """Destroy the tooltip if it exists."""
        if self._tooltip is not None:
            try:
                self._tooltip.destroy()
            except tk.TclError:
                pass
            self._tooltip = None
