"""The variant grid beside the plot tree: drawing it, clicks and keys, focus between the tree and the grid, the active
variant.

A mixin of :class:`flextool.gui.result_viewer.ResultViewer`.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import yaml

from flextool.gui.plot_config_reader import PlotEntry, PlotVariant
from flextool.gui.ui_metrics import PLOT_TREE_STYLE


class VariantsMixin:
    """The result viewer's variant grid."""

    # ------------------------------------------------------------------
    # Variant panel
    # ------------------------------------------------------------------

    def _collect_all_variant_letters(self) -> None:
        """Collect all unique variant letters, respecting order_of_variants from config."""
        # Gather all letters that actually appear in the config
        all_letters: set[str] = set()
        for group in self._plot_groups:
            for entry in group.entries:
                for v in entry.variants:
                    all_letters.add(v.letter)

        # Read order_of_variants from the YAML config
        config_path = self._get_config_path_for_mode()
        config_order: list[str] = []
        if config_path in self._yaml_cache:
            config_order = self._yaml_cache[config_path].get("order_of_variants", [])
        elif config_path.is_file():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                if isinstance(data, dict):
                    config_order = data.get("order_of_variants", [])
                    self._yaml_cache[config_path] = data
            except (yaml.YAMLError, OSError):
                pass

        # Use config order for known letters, then append any extras
        ordered: list[str] = []
        for letter in config_order:
            if letter in all_letters:
                ordered.append(letter)
                all_letters.discard(letter)
        # Append any remaining letters not in the config order
        for letter in sorted(all_letters):
            ordered.append(letter)

        self._all_variant_letters = ordered

    def _update_variant_canvas_width(self) -> None:
        """Set the variant canvas width based on the number of variant letters."""
        if not self._all_variant_letters:
            self._variant_canvas.configure(width=0)
            return
        box_w = self._char_width * 2
        n_letters = len(self._all_variant_letters)
        self._variant_canvas.configure(width=n_letters * box_w + 2)

    def _schedule_variant_redraw(self) -> None:
        """Schedule a variant grid redraw, coalescing rapid events."""
        if self._variant_redraw_id is not None:
            self.after_cancel(self._variant_redraw_id)
        self._variant_redraw_id = self.after(10, self._do_variant_redraw)

    def _do_variant_redraw(self) -> None:
        """Execute the deferred variant grid redraw."""
        self._variant_redraw_id = None
        self._redraw_variant_grid()

    def _redraw_variant_grid(self) -> None:
        """Redraw all variant boxes on the canvas to align with visible tree rows."""
        self._variant_canvas.delete("all")

        if not self._all_variant_letters:
            return

        box_w = self._char_width * 2

        # Draw the letters in the *same* font the themed tree rows use, not
        # the bare TkDefaultFont. Under sv_ttk a ttk.Treeview renders its
        # cells in SunValleyBodyFont (≈14pt) while TkDefaultFont is ≈10pt,
        # so a hard-coded TkDefaultFont made the variant letters look 2-3
        # sizes smaller than the adjacent tree text on every platform.
        letter_font = str(
            ttk.Style().lookup(PLOT_TREE_STYLE, "font")
        ) or "TkDefaultFont"

        # Determine focus state
        try:
            canvas_has_focus = (self.focus_get() is self._variant_canvas)
        except KeyError:
            canvas_has_focus = False
        tree_selection = self._plot_tree.selection()
        selected_iid = tree_selection[0] if tree_selection else ""

        for iid, entry in self._tree_entry_map.items():
            try:
                bbox = self._plot_tree.bbox(iid)
            except (tk.TclError, ValueError):
                continue
            if not bbox:
                continue  # item not visible

            _, y, _, row_h = bbox
            # Build a lookup from letter -> PlotVariant for this entry
            variant_by_letter: dict[str, object] = {v.letter: v for v in entry.variants}

            for col_idx, letter in enumerate(self._all_variant_letters):
                x = col_idx * box_w

                # Find the PlotVariant for this letter (if defined for this entry)
                variant = variant_by_letter.get(letter)
                is_defined = variant is not None

                # Check if this specific variant has data (is available)
                is_available = False
                if is_defined:
                    is_available = (
                        (variant.result_key, variant.sub_config) in self._current_availability
                        or (variant.result_key, "*") in self._current_availability
                    )

                # Active plot indicator (solid blue) -- always visible for the displayed plot
                is_active = (
                    is_defined
                    and iid == self._active_entry_iid
                    and letter == self._active_variant
                )

                # Focus cursor (dashed rectangle) -- shown on ANY cell when canvas has focus
                is_focused = (
                    canvas_has_focus
                    and iid == selected_iid
                    and col_idx == self._focus_col
                )

                # Visual states for defined variants
                if is_active:
                    self._variant_canvas.create_rectangle(
                        x + 1, y + 1, x + box_w - 1, y + row_h - 1,
                        fill="#2074d5", outline="",
                    )
                    text_color = "#ffffff"
                elif not is_defined:
                    text_color = None  # no text for undefined
                elif not is_available:
                    text_color = "grey"
                else:
                    text_color = self._fg_color

                # Focus rectangle drawn on ANY cell (including blank/grey)
                if is_focused:
                    self._variant_canvas.create_rectangle(
                        x + 2, y + 2, x + box_w - 2, y + row_h - 2,
                        outline="#ff8800", width=2, dash=(4, 4),
                    )

                # Draw letter text (skip for undefined cells)
                if text_color is not None:
                    display = letter if letter else "?"
                    self._variant_canvas.create_text(
                        x + box_w // 2, y + row_h // 2,
                        text=display, fill=text_color, font=letter_font,
                    )

    def _on_variant_canvas_click(self, event: tk.Event) -> None:
        """Handle click on a variant box in the canvas."""
        self._variant_canvas.focus_set()
        if not self._all_variant_letters:
            return

        box_w = self._char_width * 2

        # Find which letter column was clicked
        col_idx = int(event.x / box_w)
        if col_idx < 0 or col_idx >= len(self._all_variant_letters):
            return
        self._focus_col = col_idx

        # Find which entry row was clicked (match y to tree bbox)
        for iid, entry in self._tree_entry_map.items():
            try:
                bbox = self._plot_tree.bbox(iid)
            except (tk.TclError, ValueError):
                continue
            if not bbox:
                continue
            _, y, _, row_h = bbox
            if y <= event.y < y + row_h:
                # Select this entry in tree
                self._plot_tree.selection_set(iid)
                self._plot_tree.see(iid)
                # Try to activate the focused cell
                self._try_activate_focused()
                self._redraw_variant_grid()
                return

    def _find_nearest_available(self, available: set[str]) -> str:
        """Find nearest available variant letter to the active one.

        Searches left first, then right in the _all_variant_letters list.
        """
        if not available:
            return ""
        if self._active_variant in available:
            return self._active_variant

        try:
            idx = self._all_variant_letters.index(self._active_variant)
        except ValueError:
            idx = 0

        # Search left then right
        for offset in range(1, len(self._all_variant_letters)):
            left_idx = idx - offset
            if left_idx >= 0 and self._all_variant_letters[left_idx] in available:
                return self._all_variant_letters[left_idx]
            right_idx = idx + offset
            if right_idx < len(self._all_variant_letters) and self._all_variant_letters[right_idx] in available:
                return self._all_variant_letters[right_idx]

        # Fallback
        return next(iter(available))

    def _populate_variant_panel(self, entry: PlotEntry) -> None:
        """Update variant state for the given entry and redraw the grid.

        If the active variant is not available for this entry, picks the
        nearest available variant.  The active variant persists across
        tree navigation when possible.
        """
        available_with_data: set[str] = set()
        for v in entry.variants:
            is_avail = (
                (v.result_key, v.sub_config) in self._current_availability
                or (v.result_key, "*") in self._current_availability
            )
            if is_avail:
                available_with_data.add(v.letter)

        if self._active_variant not in available_with_data and available_with_data:
            self._active_variant = self._find_nearest_available(available_with_data)

        self._redraw_variant_grid()

    def _on_variant_clicked(self, letter: str) -> None:
        """Handle variant selection (from canvas click or keyboard)."""
        selection = self._plot_tree.selection()
        if not selection:
            return
        iid = selection[0]
        if not iid.startswith("entry_"):
            return
        entry = self._tree_entry_map.get(iid)
        if not entry:
            return

        # Only act if the variant is defined and available for the selected entry
        variant = next((v for v in entry.variants if v.letter == letter), None)
        if variant is None:
            return  # not defined
        is_available = (
            (variant.result_key, variant.sub_config) in self._current_availability
            or (variant.result_key, "*") in self._current_availability
        )
        if not is_available:
            return  # defined but no data

        self._active_variant = letter
        self._active_entry_iid = iid
        self._viewer_settings.last_variant = letter
        self._redraw_variant_grid()
        self._file_index = 0
        self._clear_figure_cache()
        self._trigger_replot()

    def _on_variant_left(self, event: tk.Event) -> str:
        """Navigate focus cursor left in the variant grid.

        Moves to ANY cell position (including empty/undefined ones).
        At the leftmost position, returns focus to the tree.
        """
        if self._focus_col <= 0:
            # At leftmost -- return focus to tree
            self._plot_tree.focus_set()
            return "break"
        self._focus_col -= 1
        self._try_activate_focused()
        self._redraw_variant_grid()
        return "break"

    def _on_variant_right(self, event: tk.Event) -> str:
        """Navigate focus cursor right in the variant grid.

        Moves to ANY cell position (including empty/undefined ones).
        """
        if not self._all_variant_letters:
            return "break"
        if self._focus_col >= len(self._all_variant_letters) - 1:
            return "break"  # at rightmost
        self._focus_col += 1
        self._try_activate_focused()
        self._redraw_variant_grid()
        return "break"

    def _get_selected_entry_available_variants(self) -> set[str]:
        """Return variant letters that are both defined and have data for the selected entry."""
        selection = self._plot_tree.selection()
        if selection and selection[0].startswith("entry_"):
            entry = self._tree_entry_map.get(selection[0])
            if entry:
                result: set[str] = set()
                for v in entry.variants:
                    if (
                        (v.result_key, v.sub_config) in self._current_availability
                        or (v.result_key, "*") in self._current_availability
                    ):
                        result.add(v.letter)
                return result
        return set()

    def _on_variant_key_up(self, event: tk.Event) -> str:
        """Handle Up / Shift+Up in the variant panel.

        - Up: jump to prev row with any available data. Show focus variant
          if available, otherwise find nearest available and activate it.
        - Shift+Up: jump to prev row that has available data at the
          current focus column specifically.
        """
        shift_held = bool(event.state & 0x1)
        if shift_held:
            self._move_to_next_with_focus_col(-1)
        else:
            self._move_to_next_available_row(-1)
        return "break"

    def _on_variant_key_down(self, event: tk.Event) -> str:
        """Handle Down / Shift+Down in the variant panel.

        - Down: jump to next row with any available data. Show focus variant
          if available, otherwise find nearest available and activate it.
        - Shift+Down: jump to next row that has available data at the
          current focus column specifically.
        """
        shift_held = bool(event.state & 0x1)
        if shift_held:
            self._move_to_next_with_focus_col(1)
        else:
            self._move_to_next_available_row(1)
        return "break"

    def _get_visible_entries(self) -> list[str]:
        """Return flat list of entry iids in open branches."""
        visible: list[str] = []
        for group_iid in self._plot_tree.get_children():
            if self._plot_tree.item(group_iid, "open"):
                for entry_iid in self._plot_tree.get_children(group_iid):
                    visible.append(entry_iid)
        return visible

    def _move_tree_selection(self, direction: int) -> None:
        """Move tree selection by *direction* (-1 = up, +1 = down), skipping disabled entries."""
        selection = self._plot_tree.selection()
        if not selection:
            self._restore_or_select_first_entry()
            return

        current = selection[0]
        visible = self._get_visible_entries()

        if current not in visible:
            self._restore_or_select_first_entry()
            return

        idx = visible.index(current)
        step = 1 if direction > 0 else -1
        new_idx = idx + step

        while 0 <= new_idx < len(visible):
            if not self._is_entry_disabled(visible[new_idx]):
                self._plot_tree.selection_set(visible[new_idx])
                self._plot_tree.see(visible[new_idx])
                self._plot_tree.event_generate("<<TreeviewSelect>>")
                return
            new_idx += step

    def _move_to_next_with_focus_col(self, direction: int) -> None:
        """Jump to next/prev row that has available data at the focus column.

        The focus column stays fixed; only rows where that specific
        variant letter has data are considered.
        """
        if self._focus_col < 0 or self._focus_col >= len(self._all_variant_letters):
            return
        focus_letter = self._all_variant_letters[self._focus_col]

        visible = self._get_visible_entries()
        selection = self._plot_tree.selection()
        if not selection or selection[0] not in visible:
            return
        idx = visible.index(selection[0])
        new_idx = idx + direction

        while 0 <= new_idx < len(visible):
            iid = visible[new_idx]
            entry = self._tree_entry_map.get(iid)
            if entry:
                # Check if this entry has an available variant at focus_letter
                for v in entry.variants:
                    if v.letter == focus_letter and (
                        (v.result_key, v.sub_config) in self._current_availability
                        or (v.result_key, "*") in self._current_availability
                    ):
                        self._plot_tree.selection_set(iid)
                        self._plot_tree.see(iid)
                        self._active_variant = focus_letter
                        self._active_entry_iid = iid
                        self._viewer_settings.last_variant = focus_letter
                        self._viewer_settings.last_entry = entry.number
                        self._file_index = 0
                        self._clear_figure_cache()
                        self._trigger_replot()
                        self._redraw_variant_grid()
                        return
            new_idx += direction

    def _move_tree_to_next_with_active(self, direction: int) -> None:
        """Move tree selection to next/prev entry that has the active variant.

        Only stops at non-disabled entries whose variant set includes
        ``_active_variant``.
        """
        visible = self._get_visible_entries()
        selection = self._plot_tree.selection()
        if not selection or selection[0] not in visible:
            return

        idx = visible.index(selection[0])
        step = 1 if direction > 0 else -1
        new_idx = idx + step

        while 0 <= new_idx < len(visible):
            iid = visible[new_idx]
            if not self._is_entry_disabled(iid):
                entry = self._tree_entry_map.get(iid)
                if entry and any(
                    v.letter == self._active_variant
                    and (
                        (v.result_key, v.sub_config) in self._current_availability
                        or (v.result_key, "*") in self._current_availability
                    )
                    for v in entry.variants
                ):
                    self._plot_tree.selection_set(iid)
                    self._plot_tree.see(iid)
                    self._plot_tree.event_generate("<<TreeviewSelect>>")
                    return
            new_idx += step

    def _get_current_variant_index(self) -> int:
        """Return index of the active variant in _all_variant_letters, or 0."""
        if self._active_variant in self._all_variant_letters:
            return self._all_variant_letters.index(self._active_variant)
        return 0

    def _show_variant_panel(self) -> None:
        """Show the variant canvas."""
        self._update_variant_canvas_width()
        self._redraw_variant_grid()

    def _hide_variant_panel(self) -> None:
        """Hide the variant canvas."""
        self._variant_canvas.configure(width=0)
        self._variant_canvas.delete("all")

    # ------------------------------------------------------------------
    # Focus management
    # ------------------------------------------------------------------

    def _on_canvas_focus_in(self, event: tk.Event) -> None:
        """Handle variant canvas receiving focus."""
        self._focus_col = max(0, self._focus_col)  # ensure valid
        # Hide the plot-tree selection while focus is in the variant
        # canvas. Scoped to PlotTree.Treeview so other trees keep their
        # blue selection.
        style = ttk.Style()
        style.map(
            PLOT_TREE_STYLE,
            background=[
                ("selected !focus", self._bg_color),
                ("selected", self._bg_color),
            ],
            foreground=[
                ("selected !focus", self._fg_color),
                ("selected", self._fg_color),
            ],
        )
        self._redraw_variant_grid()

    def _on_tree_focus_in(self, event: tk.Event) -> None:
        """Handle plot tree receiving focus."""
        self._focus_col = -1  # focus is in tree, not canvas
        # Restore the plot-tree selection highlight (still scoped to
        # PlotTree.Treeview).
        style = ttk.Style()
        style.map(
            PLOT_TREE_STYLE,
            background=[
                ("selected !focus", "#2074d5"),
                ("selected", "#2074d5"),
            ],
            foreground=[
                ("selected !focus", "#ffffff"),
                ("selected", "#ffffff"),
            ],
        )
        self._redraw_variant_grid()

    def _try_activate_focused(self) -> None:
        """If the focused cell has an available variant, make it the active plot."""
        if self._focus_col < 0 or self._focus_col >= len(self._all_variant_letters):
            return
        letter = self._all_variant_letters[self._focus_col]

        selection = self._plot_tree.selection()
        if not selection:
            return
        iid = selection[0]
        entry = self._tree_entry_map.get(iid)
        if not entry:
            return

        # Check if this variant is defined AND available
        variant = next((v for v in entry.variants if v.letter == letter), None)
        if variant is None:
            return  # undefined -- do nothing
        is_available = (
            (variant.result_key, variant.sub_config) in self._current_availability
            or (variant.result_key, "*") in self._current_availability
        )
        if not is_available:
            return  # no data -- do nothing

        # Activate this plot
        self._active_entry_iid = iid
        self._active_variant = letter
        self._viewer_settings.last_variant = letter
        self._viewer_settings.last_entry = entry.number
        self._file_index = 0
        self._clear_figure_cache()
        self._trigger_replot()

    def _move_tree_selection_from_canvas(
        self, direction: int, skip_disabled: bool = True,
    ) -> None:
        """Move tree selection up/down while keeping focus in canvas.

        When *skip_disabled* is True, disabled (greyed-out) entries are
        skipped.  When False, every visible entry is a valid stop
        (used by Shift+arrow to allow landing on blank/grey rows).
        """
        visible = self._get_visible_entries()
        selection = self._plot_tree.selection()
        if not selection or selection[0] not in visible:
            if visible:
                self._plot_tree.selection_set(visible[0])
            return
        idx = visible.index(selection[0])
        new_idx = idx + direction
        while 0 <= new_idx < len(visible):
            if not skip_disabled or not self._is_entry_disabled(visible[new_idx]):
                self._plot_tree.selection_set(visible[new_idx])
                self._plot_tree.see(visible[new_idx])
                return
            new_idx += direction

    def _move_to_next_available_row(self, direction: int) -> None:
        """Move to the next row that has any available data, then activate.

        If the focus variant (_focus_col) is available on the new row,
        activate it.  Otherwise find the nearest available variant on
        that row and activate that instead.  The dashed rectangle stays
        at _focus_col regardless.
        """
        visible = self._get_visible_entries()
        selection = self._plot_tree.selection()
        if not selection or selection[0] not in visible:
            return
        idx = visible.index(selection[0])
        new_idx = idx + direction

        while 0 <= new_idx < len(visible):
            iid = visible[new_idx]
            entry = self._tree_entry_map.get(iid)
            if entry:
                # Check if this row has any available variant
                available_letters = self._entry_available_letters(entry)
                if available_letters:
                    self._plot_tree.selection_set(iid)
                    self._plot_tree.see(iid)
                    # Try focus_col variant first
                    focus_letter = (
                        self._all_variant_letters[self._focus_col]
                        if 0 <= self._focus_col < len(self._all_variant_letters)
                        else ""
                    )
                    if focus_letter in available_letters:
                        self._active_variant = focus_letter
                    else:
                        self._active_variant = self._find_nearest_available(
                            available_letters
                        )
                    self._active_entry_iid = iid
                    self._viewer_settings.last_variant = self._active_variant
                    self._viewer_settings.last_entry = entry.number
                    self._file_index = 0
                    self._clear_figure_cache()
                    self._trigger_replot()
                    self._redraw_variant_grid()
                    return
            new_idx += direction

    def _entry_available_letters(self, entry: PlotEntry) -> set[str]:
        """Return the set of variant letters with data for an entry."""
        result: set[str] = set()
        for v in entry.variants:
            if (
                (v.result_key, v.sub_config) in self._current_availability
                or (v.result_key, "*") in self._current_availability
            ):
                result.add(v.letter)
        return result

    # ------------------------------------------------------------------
    # Plot display
    # ------------------------------------------------------------------

    def _get_active_variant(self, entry: PlotEntry) -> PlotVariant | None:
        """Return the PlotVariant matching the active variant letter."""
        for v in entry.variants:
            if v.letter == self._active_variant:
                return v
        # Fall back to first variant
        return entry.variants[0] if entry.variants else None
