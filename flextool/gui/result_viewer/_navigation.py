"""Mode switching (single, comparison, dispatch, network), file pages and the panel focus shortcuts.

A mixin of :class:`flextool.gui.result_viewer.ResultViewer`.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk


class NavigationMixin:
    """The result viewer's modes, file pages and focus shortcuts."""

    # ------------------------------------------------------------------
    # Mode switching
    # ------------------------------------------------------------------

    def _on_mode_changed(self) -> None:
        """Handle mode radio button change."""
        self._supersede_render()
        mode = self._mode.get()
        self._viewer_settings.last_mode = mode
        if mode == "dispatch":
            self._dispatch_view_combo.grid()
        else:
            self._dispatch_view_combo.grid_remove()

        if mode == "comparison":
            # Show comparison checkboxes, hide scenario listbox.
            # Do NOT auto-rebuild based on the live tick state —
            # rebuilding the combined parquets is exclusively driven by
            # ``refresh_to_viewer_scenarios`` (i.e. the main window's
            # "Update view scenarios" button or cold-open reconciliation).
            # Mode switches inside the viewer are pure view changes.
            self._scenario_listbox.grid_remove()
            self._comp_outer_frame.grid()
            self._populate_comparison_checkboxes()
            self._populate_plot_tree()
            self._show_variant_panel()
        else:
            # Show scenario listbox, hide comparison checkboxes
            self._comp_outer_frame.grid_remove()
            self._scenario_listbox.grid()

            if mode == "single":
                self._scenario_listbox.configure(selectmode="browse")
                self._populate_plot_tree()
                self._show_variant_panel()
            elif mode == "dispatch":
                self._scenario_listbox.configure(selectmode="browse")
                self._hide_variant_panel()
                # Make sure a scenario is selected so the dispatch tree
                # and the first figure can actually render. Coming back
                # from comparison mode, the listbox may retain no
                # selection (grid_remove doesn't clear it, but _scan
                # changes may have emptied it).
                if (
                    not self._scenario_listbox.curselection()
                    and self._scenario_listbox.size() > 0
                ):
                    self._scenario_listbox.selection_set(0)
                    self._scenario_listbox.see(0)
                # Populate tree with nodeGroups instead of plot entries
                self._populate_dispatch_tree()
                # _populate_dispatch_tree's selection_set fires
                # <<TreeviewSelect>> but the event arrives after the
                # tree has also processed a clear (empty → first-item)
                # transition, which can swallow it. Render explicitly.
                self._render_first_dispatch_figure()
            elif mode == "network":
                self._scenario_listbox.configure(selectmode="browse")
                # Clear plot tree
                for item in self._plot_tree.get_children():
                    self._plot_tree.delete(item)
                self._tree_entry_map.clear()
                self._hide_variant_panel()
                self._render_network()

    # ------------------------------------------------------------------
    # File navigation
    # ------------------------------------------------------------------

    def _update_file_nav(self) -> None:
        """Update file navigation label and button states."""
        self._file_label.configure(
            text=f"File {self._file_index + 1}/{self._file_count}"
        )
        state = "normal" if self._file_count > 1 else "disabled"
        self._prev_file_btn.configure(state=state)
        self._next_file_btn.configure(state=state)

    def _on_focus_scenarios_event(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Focus the scenarios area on 's' press (only in this window).

        In comparison mode the scenario listbox is hidden, so focus the
        first checkbox in the comparison frame instead.
        """
        try:
            if event.widget.winfo_toplevel() is not self:
                return None
            if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text)):
                return None
        except (tk.TclError, AttributeError):
            return None
        if self._mode.get() == "comparison":
            self._comp_tree.focus_set()
            children = self._comp_tree.get_children()
            if children and not self._comp_tree.selection():
                # Select first row for keyboard UX if nothing selected.
                self._comp_tree.selection_set(children[0])
                self._comp_tree.focus(children[0])
        else:
            self._scenario_listbox.focus_set()
        return "break"

    def _on_focus_plots_event(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Focus the plot tree on 'p' press (only in this window)."""
        try:
            if event.widget.winfo_toplevel() is not self:
                return None
            if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text)):
                return None
        except (tk.TclError, AttributeError):
            return None
        self._plot_tree.focus_set()
        return "break"

    def _on_prev_file_event(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Handle prev file key event — only if from this window."""
        try:
            if event.widget.winfo_toplevel() is not self:
                return None
        except (tk.TclError, AttributeError):
            return None
        # For Left/Right arrows, let the plot tree and scenario listbox
        # handle them natively (expand/collapse, scrolling)
        keysym = getattr(event, "keysym", "")
        if keysym in ("Left", "Right"):
            w = event.widget
            if isinstance(w, (ttk.Treeview, tk.Listbox)):
                return None
        self._on_prev_file()
        return "break"

    def _on_next_file_event(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Handle next file key event — only if from this window."""
        try:
            if event.widget.winfo_toplevel() is not self:
                return None
        except (tk.TclError, AttributeError):
            return None
        # For Left/Right arrows, let the plot tree and scenario listbox
        # handle them natively (expand/collapse, scrolling)
        keysym = getattr(event, "keysym", "")
        if keysym in ("Left", "Right"):
            w = event.widget
            if isinstance(w, (ttk.Treeview, tk.Listbox)):
                return None
        self._on_next_file()
        return "break"

    def _on_prev_file(self) -> None:
        """Navigate to previous file."""
        if self._file_index > 0:
            self._file_index -= 1
            self._update_file_nav()
            self._trigger_replot()

    def _on_next_file(self) -> None:
        """Navigate to next file."""
        if self._file_index < self._file_count - 1:
            self._file_index += 1
            self._update_file_nav()
            self._trigger_replot()

    # ------------------------------------------------------------------
    # Tab focus cycling
    # ------------------------------------------------------------------

    def _focus_plot_tree(self, _event: tk.Event | None = None) -> str:
        """Move focus to the plot tree."""
        self._plot_tree.focus_set()
        # Ensure something is selected
        if not self._plot_tree.selection():
            self._restore_or_select_first_entry()
        return "break"

    def _focus_variant_canvas(self, _event: tk.Event | None = None) -> str:
        """Move focus to the variant canvas."""
        if self._all_variant_letters:
            self._variant_canvas.focus_set()
        return "break"

    def _focus_scenario_listbox(self, _event: tk.Event | None = None) -> str:
        """Move focus back to the scenario listbox (or comparison tree in comparison mode)."""
        if self._mode.get() == "comparison":
            self._comp_tree.focus_set()
            children = self._comp_tree.get_children()
            if children and not self._comp_tree.selection():
                self._comp_tree.selection_set(children[0])
                self._comp_tree.focus(children[0])
        else:
            self._scenario_listbox.focus_set()
        return "break"
