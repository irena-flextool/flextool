"""The three lists: sorting, check toggles, selection, keys and focus, the checked rows kept in the project settings.

A mixin of :class:`flextool.gui.main_window.MainWindow`.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from collections.abc import Callable
from datetime import datetime

from flextool.gui.data_models import TIMESTAMP_FORMAT
from flextool.gui.project_utils import get_projects_dir
from flextool.gui.settings_io import save_project_settings
from flextool.gui.check_tree import CHECK_ON


#: Widget classes that type the keys they get (an editable combobox is a TCombobox that is not read-only).
_TEXT_ENTRY_CLASSES = frozenset({"Entry", "TEntry", "TCombobox", "Spinbox", "TSpinbox", "Text"})


#: The bit of ``event.state`` that says Ctrl is held, on every system.
_CONTROL_HELD = 0x0004


def _is_text_entry(widget: tk.Misc) -> bool:
    """Whether *widget* types the keys it gets, so the main window's single-key shortcuts must leave them."""
    cls = widget.winfo_class()
    if cls not in _TEXT_ENTRY_CLASSES:
        return False
    return not (cls == "TCombobox" and str(widget.cget("state")) == "readonly")


def _class_binds_space(widget: tk.Misc) -> bool:
    """Whether *widget*'s class acts on space (buttons press, check / radio buttons toggle, a Treeview toggles)."""
    return "<Key-space>" in widget.bind_class(widget.winfo_class())


def _shown_time(text: object) -> datetime:
    """The time a list shows as *text* (``TIMESTAMP_FORMAT``, day first); ``datetime.min`` for none."""
    try:
        return datetime.strptime(str(text), TIMESTAMP_FORMAT)
    except ValueError:
        return datetime.min


class TreesMixin:
    """The main window's list mechanics shared by the three lists."""

    # ── Drag-to-select for Treeviews ────────────────────────────────

    def _on_tree_drag_select(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Extend selection to the item under the cursor during B1 drag."""
        tree = event.widget
        if not isinstance(tree, ttk.Treeview):
            return
        item = tree.identify_row(event.y)
        if item:
            tree.selection_add(item)

    # ── Treeview checkbox toggle handlers ────────────────────────────
    # These detect a click on the "check" column and toggle the character.

    # ── Column sort handlers ──────────────────────────────────────

    def _update_sort_headings(
        self,
        tree: ttk.Treeview,
        active_col: str,
        col_labels: dict[str, str],
    ) -> None:
        """Update heading text to show ▲ indicator on the active sort column."""
        for col, label in col_labels.items():
            if col == active_col:
                tree.heading(col, text=f"{label} \u25b2")
            else:
                tree.heading(col, text=label)

    _INPUT_COL_LABELS: dict[str, str] = {"name": "Name", "number": "#"}
    _AVAIL_COL_LABELS: dict[str, str] = {"scenario_name": "Scenario", "source_num": "#"}
    _EXEC_COL_LABELS: dict[str, str] = {
        "scenario_name": "Scenario", "source_num": "#", "timestamp": "Timestamp",
    }

    def _sort_input_by_name(self) -> None:
        """Sort input sources tree alphabetically by name."""
        self._input_sort_mode = "alpha"
        self._update_sort_headings(self.input_sources_tree, "name", self._INPUT_COL_LABELS)
        self._sort_tree_items(self.input_sources_tree, col_index=1, numeric=False)

    def _sort_input_by_number(self) -> None:
        """Sort input sources tree by source number."""
        self._input_sort_mode = "number"
        self._update_sort_headings(self.input_sources_tree, "number", self._INPUT_COL_LABELS)
        self._sort_tree_items(self.input_sources_tree, col_index=2, numeric=True)

    def _sort_available_by_name(self) -> None:
        """Sort available scenarios tree alphabetically by scenario name."""
        self._available_sort_mode = "alpha"
        self._update_sort_headings(self.available_tree, "scenario_name", self._AVAIL_COL_LABELS)
        self._sort_tree_items(self.available_tree, col_index=2, numeric=False)

    def _sort_available_by_number(self) -> None:
        """Sort available scenarios tree by source number."""
        self._available_sort_mode = "number"
        self._update_sort_headings(self.available_tree, "source_num", self._AVAIL_COL_LABELS)
        self._sort_tree_items(self.available_tree, col_index=1, numeric=True)

    def _sort_executed_by_name(self) -> None:
        """Sort executed scenarios tree alphabetically by scenario name."""
        self._executed_sort_mode = "alpha"
        self._update_sort_headings(self.executed_tree, "scenario_name", self._EXEC_COL_LABELS)
        self._sort_tree_items(self.executed_tree, col_index=2, numeric=False)

    def _sort_executed_by_number(self) -> None:
        """Sort executed scenarios tree by source number."""
        self._executed_sort_mode = "number"
        self._update_sort_headings(self.executed_tree, "source_num", self._EXEC_COL_LABELS)
        self._sort_tree_items(self.executed_tree, col_index=1, numeric=True, secondary_col=4)

    def _sort_executed_by_timestamp(self) -> None:
        """Sort executed scenarios tree by timestamp."""
        self._executed_sort_mode = "timestamp"
        self._update_sort_headings(self.executed_tree, "timestamp", self._EXEC_COL_LABELS)
        self._sort_tree_items(self.executed_tree, col_index=4, numeric=False, by_time=True)

    def _sort_tree_items(
        self,
        tree: ttk.Treeview,
        col_index: int,
        numeric: bool,
        secondary_col: int | None = None,
        by_time: bool = False,
    ) -> None:
        """Re-sort existing treeview items in place by the given column: as numbers (*numeric*), as times shown
        in ``TIMESTAMP_FORMAT`` (*by_time*, earliest first, no time first) or as text.  A *secondary_col* (the
        number sort's tie-break) holds such a time."""
        items = [(tree.item(iid, "values"), iid) for iid in tree.get_children()]
        if numeric:
            def sort_key(pair: tuple) -> tuple:
                vals = pair[0]
                try:
                    primary = int(vals[col_index])
                except (ValueError, IndexError):
                    primary = 0
                secondary = datetime.min
                if secondary_col is not None and secondary_col < len(vals):
                    secondary = _shown_time(vals[secondary_col])
                return (primary, secondary)
        elif by_time:
            def sort_key(pair: tuple) -> tuple:  # type: ignore[no-redef]
                vals = pair[0]
                return (_shown_time(vals[col_index]) if col_index < len(vals) else datetime.min,)
        else:
            def sort_key(pair: tuple) -> tuple:  # type: ignore[no-redef]
                vals = pair[0]
                try:
                    return (str(vals[col_index]).lower(),)
                except IndexError:
                    return ("",)

        items.sort(key=sort_key)
        for idx, (_vals, iid) in enumerate(items):
            tree.move(iid, "", idx)

    # ── Ctrl-A select all ────────────────────────────────────────

    def _on_ctrl_a(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Select all items in the focused Treeview, if any."""
        return self._select_all_in_focused_tree(event)

    def _select_all_available(self) -> None:
        """Select every row of Available scenarios and give the list the focus (key 'a', "Select all [A]")."""
        tree = self.available_tree
        tree.focus_set()
        children = tree.get_children()
        if not children:
            return
        tree.selection_set(children)
        if not tree.focus():
            tree.focus(children[0])     # the item arrow keys move from

    def _on_main_window_key(self, event: tk.Event, action: Callable[[], None]) -> str | None:  # type: ignore[type-arg]
        """Run *action* for a single-key shortcut pressed anywhere in the main window, unless the key belongs to
        the focused widget: a text entry types every key, and a widget whose class binds space (a button, check
        button, radio button or menu button presses itself; a check list checks its own rows) keeps space.  With Ctrl
        held it is another key (Tk gives ``<Key-a>`` Ctrl+A too): Ctrl+A selects all in the focused list."""
        if isinstance(event.state, int) and event.state & _CONTROL_HELD:
            return None
        widget = event.widget
        if not isinstance(widget, tk.Misc) or _is_text_entry(widget):
            return None
        if event.keysym == "space" and _class_binds_space(widget):
            return None
        action()
        return "break"

    def _select_all_in_focused_tree(self, event: tk.Event) -> str | None:  # type: ignore[type-arg]
        """Select all items in the focused Treeview, if any."""
        widget = event.widget
        # Walk up to find the Treeview that contains the focused widget
        while widget is not None:
            if isinstance(widget, ttk.Treeview):
                children = widget.get_children()
                if children:
                    widget.selection_set(children)
                return "break"
            widget = getattr(widget, "master", None)
        return None

    # ── Space key handlers for checkbox toggling ──────────────────

    def _on_check_selected(self) -> None:
        """Toggle checkboxes for all selected (highlighted) items in available_tree.

        Applies the shared selection-based rule via ``CheckTreeController``:
        all checked -> uncheck all; else -> check all.
        """
        self._available_check_ctrl.toggle_selected()

    def _on_check_executed(self) -> None:
        """Check/uncheck *all* executed scenarios via the shared rule.

        Selects every row first so the controller's selection-aware rule
        applies to the whole list (matching the button label "all").
        """
        children = self.executed_tree.get_children()
        if not children:
            return
        self.executed_tree.selection_set(children)
        self._executed_check_ctrl.toggle_selected()

    def _on_tree_focus_in(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """When a treeview gets focus, clear selection in the other trees.

        Only clears when another tree had an active selection, so that
        clicking buttons or other non-tree widgets doesn't destroy state.
        """
        focused = event.widget
        if focused not in (self.input_sources_tree, self.available_tree, self.executed_tree):
            return
        for tree in (self.input_sources_tree, self.available_tree, self.executed_tree):
            if tree is not focused and tree.selection():
                tree.selection_remove(*tree.selection())

    def _on_main_focus_in(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """Re-draw tree selections when the root window regains focus.

        ttk draws a Treeview's selection with dim colors while the root
        window is deactivated (Alt-Tab away, minimize). When the window
        re-activates, the rows don't automatically repaint until a widget
        is touched — opening the result viewer happens to do so, which is
        why the user reported blue coming back only when opening it.
        Nudging every tree's selection here forces an immediate repaint
        in the focused-style blue.
        """
        # Only respond to the root window's FocusIn, not bubbled events
        # from child widgets (which would cause redundant repaints).
        if event.widget is not self:
            return
        for tree in (self.input_sources_tree, self.available_tree, self.executed_tree):
            sel = tree.selection()
            if sel:
                # selection_set with the existing selection is a no-op
                # semantically but forces ttk to invalidate the row
                # display, which is the repaint we want.
                tree.selection_set(sel)

    def _focus_tree(self, tree: ttk.Treeview) -> None:
        """Give keyboard focus to a treeview, ensuring arrow keys work."""
        tree.focus_set()
        children = tree.get_children()
        if not children:
            return
        # Use existing selection, or default to first item
        sel = tree.selection()
        item = sel[0] if sel else children[0]
        tree.selection_set(item)
        tree.focus(item)  # set internal focus item for arrow navigation
        tree.see(item)

    def _on_shift_arrow_up(self, event: tk.Event) -> str:  # type: ignore[type-arg]
        """Extend selection upward with Shift+Up."""
        tree = event.widget
        if not isinstance(tree, ttk.Treeview):
            return "break"
        focused = tree.focus()
        if not focused:
            return "break"
        prev_item = tree.prev(focused)
        if not prev_item:
            return "break"
        tree.selection_add(prev_item)
        tree.focus(prev_item)
        tree.see(prev_item)
        return "break"

    def _on_shift_arrow_down(self, event: tk.Event) -> str:  # type: ignore[type-arg]
        """Extend selection downward with Shift+Down."""
        tree = event.widget
        if not isinstance(tree, ttk.Treeview):
            return "break"
        focused = tree.focus()
        if not focused:
            return "break"
        next_item = tree.next(focused)
        if not next_item:
            return "break"
        tree.selection_add(next_item)
        tree.focus(next_item)
        tree.see(next_item)
        return "break"

    # ── Row tooltips ──────────────────────────────────────────────

    def _show_row_tip(self, slot: str, event: tk.Event, text: str, wraplength: int = 0) -> None:  # type: ignore[type-arg]
        """Show *text* next to the pointer of *event* in the row tooltip kept in the attribute *slot* (one per
        list), moving and relabelling it when it is already shown."""
        tip = getattr(self, slot)
        if tip is not None:
            try:
                tip.wm_geometry(f"+{event.x_root + 15}+{event.y_root + 10}")
                tip.children["!label"].configure(text=text)
                return
            except (tk.TclError, KeyError):
                setattr(self, slot, None)
        tw = tk.Toplevel(self)
        tw.wm_overrideredirect(True)
        tw.wm_attributes("-topmost", True)
        tw.wm_geometry(f"+{event.x_root + 15}+{event.y_root + 10}")
        tk.Label(
            tw, text=text, justify="left", wraplength=wraplength,
            background="#333333", foreground="#ffffff",
            relief="solid", borderwidth=1, padx=8, pady=4,
        ).pack()
        setattr(self, slot, tw)

    def _hide_row_tip(self, slot: str) -> None:
        """Remove the row tooltip kept in the attribute *slot*, if shown."""
        tip = getattr(self, slot)
        if tip is not None:
            try:
                tip.destroy()
            except tk.TclError:
                pass
            setattr(self, slot, None)

    # ── Checkbox state persistence helpers ────────────────────────

    def _collect_checked_input_sources(self) -> None:
        """Read the checked sources' keys from the tree into project settings."""
        self.project_settings.checked_input_sources = self._checked_source_keys()

    def _save_checked_input_sources(self) -> None:
        """Persist checked input source names to settings."""
        self._collect_checked_input_sources()
        if self.current_project:
            project_path = get_projects_dir() / self.current_project
            save_project_settings(project_path, self.project_settings)

    def _collect_checked_available_scenarios(self) -> None:
        """Read checked available scenario keys from the tree into project settings."""
        checked: list[str] = []
        for item in self.available_tree.get_children():
            values = self.available_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                key = f"{values[1]}|{values[2]}"
                checked.append(key)
        checked += self._keys_not_listed_now(self.project_settings.checked_available_scenarios)
        self.project_settings.checked_available_scenarios = checked

    def _save_checked_available_scenarios(self) -> None:
        """Persist checked available scenario keys to settings."""
        self._collect_checked_available_scenarios()
        if self.current_project:
            project_path = get_projects_dir() / self.current_project
            save_project_settings(project_path, self.project_settings)

    def _collect_checked_executed_scenarios(self) -> None:
        """Read checked executed scenario keys from the tree into project settings."""
        from flextool.scenario_key import format_key
        checked: list[str] = []
        for item in self.executed_tree.get_children():
            values = self.executed_tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                try:
                    src_num = int(values[1])
                except (ValueError, IndexError):
                    continue
                checked.append(format_key(src_num, values[2]))
        self.project_settings.checked_executed_scenarios = checked

    def _save_checked_executed_scenarios(self) -> None:
        """Persist checked executed scenario names to settings."""
        self._collect_checked_executed_scenarios()
        if self.current_project:
            project_path = get_projects_dir() / self.current_project
            save_project_settings(project_path, self.project_settings)
