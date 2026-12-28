"""Non-modal color/order picker for a project's ``plot_settings.yaml``.

This is the GUI editor that replaces the old plain-text
``PlotSettingsEditor``.  It treats the project ``plot_settings.yaml`` as a
plain STRUCTURED data file (pyyaml load -> dict -> dump with
``sort_keys=False``).  The window is **non-modal** so it can be used at the
same time as the result viewer: every user edit writes the file **live**
(debounced) and calls an ``on_apply`` callback (the viewer re-renders = live
preview) while the window stays open — there is no Apply button.

The window loads the file and renders a two-pane layout: a LEFT
``ttk.Treeview`` selector lists every present section (fixed order, not
reorderable) and the RIGHT pane shows the selected section's reorderable
``ttk.Treeview``, each entry with a composite ``[pos][neg]`` swatch image
next to its name.  Editing interactions:
reorder (drag + Alt-arrow), per-row color dialog (double-click), and
multi-level **Undo/Redo** over the in-memory working dict — each mutation
schedules a debounced live write + ``on_apply``.  **Close** keeps all
changes (flushes the pending live write); **Cancel** reverts to the on-open
file text.  The file is written only after an edit, through a temp file
(:func:`flextool._atomic_write.write_text_atomic`): opening and closing the
window without an edit leaves it byte for byte as it was, comments included
(pyyaml does not keep comments, so an edit writes the file without them).  A
file that cannot be read or parsed opens a window that says why and offers
Close only: it is never written.

On open, the entity tabs are seeded additively from the solved
``output_parquet`` dispatch (falling back to the project input DB(s) only
when there is no dispatch output yet), with newly-discovered entries given a
one-time std-dev order (see ``_order_new_names_by_std``).  The discovery runs on
a worker thread after the window is shown (names from the result folders'
mapping files; result values only to order new names) and merges when it ends;
it does not itself write the file (only user actions do).
"""

from __future__ import annotations

import copy
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk

import yaml

# The logger first: it was created before every class of the picker.
from flextool._yaml_file import parse_yaml
from flextool.gui.dialogs.plot_settings_picker._helpers import (
    _CATEGORY_SECTIONS,
    _ENTITY_CLASSES,
    logger,
)
from flextool.gui.dialogs.plot_settings_picker._color_picker import (
    ColorPickerDialog,
    _to_hex,
    _to_rgb255,
)
from flextool._atomic_write import write_text_atomic
from flextool.gui.dialogs.plot_settings_picker._discovery import _PickerDiscovery
from flextool.scenario_comparison.plot_settings_seed import dump_plot_settings


# The ``("categories", "dispatch")`` category is ENGINE-FIXED order (see the
# module docstring for the stack): its special columns are pinned by the
# engine — positive specials at the top, negative specials at the bottom — with
# the movable flowGroup entity bands stacked near the zero axis in between.  In
# the picker it is therefore rendered as a NON-reorderable list that mirrors
# that stack, with a synthetic, immovable divider row marking where the flow
# bands stack.  ``_DIVIDER_TAG`` tags the divider row (a Treeview tag used for
# its distinct highlight); ``_DIVIDER_TEXT`` is the display-only label — it is
# NEVER a key in ``self._data`` and must never be treated as an entity.
_DISPATCH_SECTION = ("categories", "dispatch")
_DIVIDER_TAG = "flowgroups_divider"
_DIVIDER_TEXT = "flowGroups"
# Sentinel marking the divider's position in the dispatch display sequence.
_DIVIDER = object()

# Swatch geometry (pixels).  Entity rows show two boxes (positive | gap |
# negative); categories / scenarios show one.  ``_SWATCH_GAP`` separates the
# two boxes; ``_SWATCH_PAD_L`` / ``_SWATCH_PAD_R`` inset the boxes from the
# (indicator-less) cell edge and from the row name.
_SWATCH_H = 14
_SWATCH_W = 14  # width of ONE box
_SWATCH_GAP = 4  # transparent gap between the positive and negative boxes
_SWATCH_PAD_L = 3  # small left inset
_SWATCH_PAD_R = 6  # gap after the boxes, before the row name
_SWATCH_BORDER = (0x80, 0x80, 0x80)  # gray 1px frame so swatches read on any bg


def _swatch_width(two_box: bool) -> int:
    """Total swatch image width for a two-box (entity) or single row."""
    boxes = _SWATCH_W * 2 + _SWATCH_GAP if two_box else _SWATCH_W
    return _SWATCH_PAD_L + boxes + _SWATCH_PAD_R


def _resolve_pos_neg(value) -> tuple[object, object | None]:
    """Split an entity entry into ``(pos_value, neg_value_or_None)``.

    A bare color -> ``(color, None)`` (pos == neg).  A mapping
    ``{color, neg_color}`` -> ``(color, neg_color)``; a mapping with only
    ``color`` -> ``(color, None)``.
    """
    if isinstance(value, dict):
        return value.get("color"), value.get("neg_color")
    return value, None




class PlotSettingsPicker(_PickerDiscovery, tk.Toplevel):
    """Non-modal color/order picker for a project ``plot_settings.yaml``.

    Parameters
    ----------
    parent:
        Owning widget; the window is ``transient`` to it but NOT modal
        (no ``grab_set``), so the result viewer stays usable.
    settings_path:
        Path to the project ``plot_settings.yaml`` (already seeded by the
        caller via ``seed_plot_settings``).
    on_apply:
        Optional zero-arg callback invoked after every live write
        (debounced, on each user edit), on Close, and after a Cancel
        restore, so an opener with a live preview (the result viewer)
        re-renders with the current on-disk colors.  Pass ``None`` for no
        live preview (the PNG batch dialog).
    """

    # Debounce for the live write + re-render: a burst of edits (e.g. a
    # hue drag committed through several handler calls) collapses into one
    # write after the last change settles.
    _LIVE_UPDATE_MS = 250

    def __init__(
        self,
        parent: tk.Misc,
        settings_path: Path,
        on_apply: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.title("Colors and order")
        self._settings_path = Path(settings_path)
        self._on_apply = on_apply
        # Pending debounced live-update ``after`` id (None = none pending).
        self._live_after_id: str | None = None

        # Non-modal: transient (stacks with the parent, no taskbar entry on
        # some WMs) but NO grab_set / wait_window — the viewer stays live.
        self.transient(parent)

        # Every swatch PhotoImage, by ``(positive hex, negative hex or None,
        # two boxes)``: drawn once per distinct look and reused by every row and
        # rebuild (undo / redo); the references also keep Tk from GC'ing them
        # (a GC'd image renders blank in the Treeview cell).
        self._swatches: dict[tuple[str, str | None, bool], tk.PhotoImage] = {}

        # Per-tree reorder bookkeeping: maps a Treeview to the
        # ``(*keys,)`` path of its section in the working dict (e.g.
        # ``("entities", "unit")`` or ``("scenarios",)``) so a reorder can
        # rewrite exactly that section.  Drag state distinguishes a MOVE
        # drag (press began on an already-selected row → move the whole
        # selection) from a native draw-select drag (press on an unselected
        # row → let ttk extend the selection).  ``_drag_anchor`` is the
        # pressed row; ``_drag_moved`` records whether the drag actually
        # reordered (so a click-without-move can collapse the selection).
        self._tree_section: dict[ttk.Treeview, tuple[str, ...]] = {}
        self._drag_move: dict[ttk.Treeview, bool] = {}
        self._drag_anchor: dict[ttk.Treeview, str | None] = {}
        self._drag_moved: dict[ttk.Treeview, bool] = {}
        # Whether a tree's rows carry a positive AND negative color
        # (entities) or a single color (categories / scenarios).  Drives
        # the double-click edit dialog and the swatch rebuild.
        self._tree_composite: dict[ttk.Treeview, bool] = {}
        # Trees rendered in a FIXED (engine-pinned) order — currently only the
        # dispatch category.  Their rows are never reorderable (drag / Alt-move
        # are no-ops) and never synced back to ``self._data``; the specials'
        # colors stay editable.  ``_divider_items`` holds every synthetic
        # divider row as ``(tree, item_id)`` so it can be recognised (and
        # skipped) everywhere a tree row maps back to an entity.
        self._fixed_order_trees: set[ttk.Treeview] = set()
        self._divider_items: set[tuple[ttk.Treeview, str]] = set()
        # Lazily-built italic font for the divider row (None until first use);
        # a copy of TkDefaultFont so it tracks the theme's default face/size.
        self._divider_font: object | None = None

        # Working state = parsed dict; snapshot the original TEXT for Cancel.
        # ``_written``: the file was written since the window opened (Cancel
        # then restores the on-open text; else it leaves the file alone).
        self._written = False
        # A color dialog is open (its ``wait_window`` runs ``after`` callbacks).
        self._dialog_open = False
        self._original_text, unreadable = self._read_text()
        if unreadable is None:
            self._data, unreadable = self._parse(self._original_text)
        if unreadable is not None:
            self._build_unreadable_view(unreadable)
            return
        # Populate the scenarios section from the project's output folders so
        # the always-shown scenarios tab is useful before any comparison run.
        # Add-only; Cancel still restores the on-disk text untouched.
        self._merge_scenarios_from_folders()
        # Fill the category sections the project file lacks (a file seeded
        # before e.g. ``ramp_envelope_bands`` existed) from the bundled default, so
        # their colors are editable.  Add-only; Cancel restores the file.
        self._merge_categories_from_default()
        # Dispatch-aggregator flowGroup set (display filter only — never
        # touches ``self._data``): parquet ``group_aggregate`` names ∪ input-DB
        # ``flow_aggregator`` ∈ {dispatch_plots_only, both}, set when the
        # discovery thread ends and reused by every (re)build (including
        # undo/redo) so the flowGroup tab lists only dispatch aggregators; a
        # non-aggregator flowGroup stays in the file but is not drawn.  Empty
        # (until then, or when nothing is found) disables the filter.
        self._dispatch_flowgroup_aggregators: set[str] = set()

        # In-memory edit history (deep copies of ``self._data``).  Every
        # mutator calls ``_snapshot()`` (push pre-edit state, clear redo)
        # before it changes ``self._data``; undo/redo move states between
        # the two stacks and rebuild every tab from ``self._data``.  This
        # history is independent of the on-disk Cancel snapshot above.
        self._undo_stack: list[dict] = []
        self._redo_stack: list[dict] = []
        # Set by undo/redo button construction; refreshed by
        # ``_update_history_buttons`` to reflect stack emptiness.
        self._undo_button: ttk.Button | None = None
        self._redo_button: ttk.Button | None = None

        # ── Sizing ────────────────────────────────────────────────
        from flextool.gui.ui_metrics import get_metrics

        _metrics = get_metrics(self)
        cw = _metrics.cw
        lh = _metrics.lh
        # The two-pane layout (a narrow left category selector + one entity
        # list) needs only ~half the old notebook width.  Height: 80% of the
        # work area; centred on the parent, inside the screen.
        from flextool.gui.ui_metrics import fit_to_screen, work_area
        fit_to_screen(self, cw * 59, int(work_area(parent)[3] * 0.8), near=parent)
        self.resizable(True, True)
        self.minsize(cw * 22, lh * 16)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self._tree_style = self._make_tree_style()

        # ── Two-pane category-list + entity-list layout ───────────
        # A horizontal ``PanedWindow`` (user-resizable sash): the LEFT pane is
        # a narrow, single-select category selector (fixed order — a selector
        # only, never reorderable); the RIGHT pane holds one entity Treeview
        # per category, of which only the selected category's tree is shown.
        self._paned = ttk.PanedWindow(self, orient="horizontal")
        self._paned.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 4))

        left = ttk.Frame(self._paned)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self._category_list = ttk.Treeview(
            left, show="tree", selectmode="browse",
        )
        self._category_list.grid(row=0, column=0, sticky="nsew")
        _cat_scroll = ttk.Scrollbar(
            left, orient="vertical", command=self._category_list.yview,
        )
        _cat_scroll.grid(row=0, column=1, sticky="ns")
        self._category_list.configure(yscrollcommand=_cat_scroll.set)
        # Pure selector: selection swaps the visible right-pane tree.  NO
        # drag / Alt-arrow / move bindings are attached here.
        self._category_list.bind(
            "<<TreeviewSelect>>", self._on_category_select,
        )

        # Right pane: a container holding every category's entity tree; only
        # the selected one is shown (grid / grid_remove) so per-tree state
        # persists across selections.
        self._entity_container = ttk.Frame(self._paned)
        self._entity_container.columnconfigure(0, weight=1)
        self._entity_container.rowconfigure(0, weight=1)

        self._paned.add(left, weight=0)
        self._paned.add(self._entity_container, weight=1)

        # Category-selector state (exposed for tests): display order + the
        # per-category entity tree / frame / left-list item, and the title of
        # the currently-shown category.
        self._category_order: list[str] = []
        self._category_trees: dict[str, ttk.Treeview] = {}
        self._category_frames: dict[str, ttk.Frame] = {}
        self._category_items: dict[str, str] = {}
        self._current_category: str | None = None

        self._build_panes()

        # ── Buttons ───────────────────────────────────────────────
        # Buttons are CREATED in tab-traversal order (Undo → Redo → Cancel →
        # Close) — Tk's focus traversal follows the parent's child order.
        # ``grid`` then places them visually (left cluster / flexible spacer /
        # right cluster), decoupling the on-screen layout from the traversal
        # order.  Edits now write the file LIVE (debounced), so there is no
        # Apply button; Refresh is gone too — the on-open discovery already
        # seeds every listable entity add-only (stale entries are harmless).
        btn_frame = ttk.Frame(self)
        btn_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(4, 10))
        btn_frame.columnconfigure(2, weight=1)  # spacer between clusters

        self._undo_button = ttk.Button(
            btn_frame, text="Undo", command=self._on_undo,
        )
        self._undo_button.grid(row=0, column=0)
        self._redo_button = ttk.Button(
            btn_frame, text="Redo", command=self._on_redo,
        )
        self._redo_button.grid(row=0, column=1, padx=(5, 0))
        ttk.Button(
            btn_frame, text="Cancel", command=self._on_cancel,
        ).grid(row=0, column=3, padx=(5, 0))
        ttk.Button(
            btn_frame, text="Close", command=self._on_close,
        ).grid(row=0, column=4, padx=(5, 0))
        self._update_history_buttons()

        # The entity discovery's progress line (gridded below the hint strip;
        # created first so the hint stays the last child).
        self._discovery_status = ttk.Label(
            self, text="Reading the entities of the result folders\u2026", foreground="gray", anchor="w",
        )

        # ── Keyboard-shortcut hint strip: wraps at the window's width, so a narrow window cuts none of it ──
        self._hint_label = ttk.Label(
            self,
            text=(
                "Enter: edit selected row    "
                "Alt+↑ / Alt+↓: move row    drag: reorder    "
                "Changes apply live    "
                "Ctrl+Z: undo    Ctrl+Y: redo    Esc: close (keeps changes)"
            ),
            foreground="gray",
            anchor="w",
            justify="left",
            wraplength=cw * 55,
        )
        self._hint_label.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 8))
        self._hint_label.bind(
            "<Configure>", lambda e: self._hint_label.configure(wraplength=max(cw * 10, e.width)), add="+",
        )

        # The entity discovery: on a worker thread, merged when it ends
        # (``_poll_discovery``); the status line says it is still reading.
        self._discovery_status.grid(row=3, column=0, sticky="ew", padx=12, pady=(0, 8))
        self._discovery_result: tuple | None = None
        self._discovery_error: BaseException | None = None
        self._discovery_thread: threading.Thread | None = None
        self._start_discovery()

        # Edits are written live, so Escape and the window ``X`` KEEP the
        # user's changes (flush the pending write + close) — only the
        # explicit Cancel button reverts to the on-open text.
        self.bind("<Escape>", lambda _e: self._on_close())
        self.bind("<Control-z>", lambda _e: self._on_undo())
        self.bind("<Control-y>", lambda _e: self._on_redo())
        self.bind("<Control-Shift-Z>", lambda _e: self._on_redo())
        self.protocol("WM_DELETE_WINDOW", lambda: self._on_close())

    # ── File I/O ──────────────────────────────────────────────────
    def _read_text(self) -> tuple[str, str | None]:
        """``(file text, None)``, or ``("", why it cannot be read)``.  A file
        that does not exist reads as empty (the caller seeds it before)."""
        try:
            return self._settings_path.read_text(encoding="utf-8"), None
        except FileNotFoundError:
            return "", None
        except UnicodeDecodeError as exc:
            reason = f"it is not UTF-8 text ({exc.reason})"
        except OSError as exc:
            reason = f"it could not be opened ({exc.strerror or exc})"
        logger.warning("Cannot read %s: %s", self._settings_path, reason)
        return "", reason

    def _parse(self, text: str) -> tuple[dict, str | None]:
        """``(the settings mapping, None)``, or ``({}, why it is not one)``;
        an empty file is an empty mapping."""
        try:
            parsed = parse_yaml(text)
        except yaml.YAMLError as exc:
            reason = f"it is not valid YAML: {exc}"
        else:
            if parsed is None or isinstance(parsed, dict):
                return parsed or {}, None
            reason = "it does not hold a mapping of settings"
        logger.warning("Cannot read %s: %s", self._settings_path, reason)
        return {}, reason

    def _write(self) -> None:
        """Dump the working dict back to the project file (atomically)."""
        write_text_atomic(self._settings_path, dump_plot_settings(self._data))
        self._written = True

    def _build_unreadable_view(self, reason: str) -> None:
        """The window for a file that cannot be read: why, and Close.  The
        file is never written; the user fixes it in a text editor."""
        self.columnconfigure(0, weight=1)
        ttk.Label(
            self,
            text=(f"{self._settings_path} cannot be read: {reason}\n\n"
                  "Fix the file in a text editor (or delete it to start from the "
                  "default colours) and open this window again. FlexTool leaves "
                  "the file as it is."),
            justify="left", anchor="w", wraplength=600,
        ).grid(row=0, column=0, sticky="ew", padx=12, pady=12)
        ttk.Button(self, text="Close", command=self.destroy).grid(
            row=1, column=0, sticky="e", padx=12, pady=(0, 12),
        )
        self.bind("<Escape>", lambda _e: self.destroy())
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    # ── Entity discovery (worker thread) ──────────────────────────
    _DISCOVERY_POLL_MS = 50

    def _start_discovery(self) -> None:
        """Run :meth:`_discover` on a worker thread with the names the file's
        entity sections hold now; :meth:`_poll_discovery` merges the result."""
        entities = self._data.get("entities")
        entities = entities if isinstance(entities, dict) else {}
        known = {cls: set(section) for cls, section in entities.items() if isinstance(section, dict)}

        def work() -> None:
            try:
                self._discovery_result = self._discover(known)
            except Exception as exc:  # shown in the window, logged with its traceback
                logger.error("Entity discovery failed: %s", exc, exc_info=True)
                self._discovery_error = exc

        self._discovery_thread = threading.Thread(target=work, name="plot-settings-discovery", daemon=True)
        self._discovery_thread.start()
        self.after(self._DISCOVERY_POLL_MS, self._poll_discovery)

    def _busy(self) -> bool:
        """Whether a color dialog or a drag is in progress (the panes must
        not be rebuilt under it)."""
        return self._dialog_open or any(self._drag_move.values())

    def _poll_discovery(self) -> None:
        """Merge the discovery once its thread has ended (and no edit is in
        progress): the new names into the working dict and every undo / redo
        state, the flowGroup filter, and the panes rebuilt."""
        if not self.winfo_exists():
            return
        thread = self._discovery_thread
        if thread is None:
            return
        if thread.is_alive() or self._busy():
            self.after(self._DISCOVERY_POLL_MS, self._poll_discovery)
            return
        self._discovery_thread = None
        if self._discovery_result is None:
            self._discovery_status.configure(
                text=f"Could not read the entities of the result folders: {self._discovery_error}",
            )
            return
        self._discovery_status.grid_remove()
        discovered, std_by_entity, aggregators = self._discovery_result
        changed = False
        for state in (self._data, *self._undo_stack, *self._redo_stack):
            changed = self._merge_discovered(state, discovered, std_by_entity) or changed
        if changed or aggregators != self._dispatch_flowgroup_aggregators:
            self._dispatch_flowgroup_aggregators = aggregators
            self._rebuild_panes()

    # ── Swatches ──────────────────────────────────────────────────
    def _make_swatch(self, pos, neg=None, reserve_neg: bool = False) -> tk.PhotoImage:
        """The swatch ``PhotoImage`` for one row (drawn once per look, then reused).

        Two fixed columns of boxes: the LEFT (positive) box is always drawn;
        the RIGHT (negative) box is drawn only when *neg* is set.  On entity
        rows pass ``reserve_neg=True`` so the image is always two boxes wide
        even when *neg* is ``None`` — the negative half is left transparent,
        which keeps every row's name text aligned and makes the negative box
        appear/disappear in a fixed column.  Categories / scenarios (no
        negative concept) pass ``reserve_neg=False`` for a single box.

        Each box is a gray frame with the color inside, two rectangle fills.
        The image is kept in ``self._swatches`` under its look, which also
        keeps it from garbage collection (a GC'd image renders blank).
        """
        pos_hex = "#%02x%02x%02x" % _to_rgb255(pos)
        neg_hex = "#%02x%02x%02x" % _to_rgb255(neg) if neg is not None else None
        two_box = neg is not None or reserve_neg
        key = (pos_hex, neg_hex, two_box)
        cached = self._swatches.get(key)
        if cached is not None:
            return cached
        img = tk.PhotoImage(width=_swatch_width(two_box), height=_SWATCH_H)
        border = "#%02x%02x%02x" % _SWATCH_BORDER

        def _fill(x0: int, color: str) -> None:
            x1 = x0 + _SWATCH_W
            img.put(border, to=(x0, 0, x1, _SWATCH_H))
            img.put(color, to=(x0 + 1, 1, x1 - 1, _SWATCH_H - 1))

        _fill(_SWATCH_PAD_L, pos_hex)
        if neg_hex is not None:
            _fill(_SWATCH_PAD_L + _SWATCH_W + _SWATCH_GAP, neg_hex)
        # else: a reserved-but-unset negative box stays transparent, so it is
        # invisible while the column (and name alignment) is kept.

        self._swatches[key] = img
        return img

    # ── Edit history (undo / redo) ────────────────────────────────
    def _snapshot(self) -> None:
        """Push the PRE-edit ``self._data`` onto the undo stack.

        Called by EVERY mutator (color write-back, reorder sync)
        before it changes ``self._data``, so the undo stack always holds the
        states to roll back to.  A fresh edit invalidates any redo history,
        so the redo stack is cleared here.  States are deep copies so later
        in-place edits to ``self._data`` cannot mutate them.
        """
        self._undo_stack.append(copy.deepcopy(self._data))
        self._redo_stack.clear()
        self._update_history_buttons()

    def _on_undo(self) -> None:
        """Roll back one edit: restore the last pre-edit ``self._data``."""
        if not self._undo_stack:
            return
        self._redo_stack.append(copy.deepcopy(self._data))
        self._data = self._undo_stack.pop()
        self._rebuild_panes()
        self._update_history_buttons()
        self._schedule_live_update()

    def _on_redo(self) -> None:
        """Re-apply one undone edit."""
        if not self._redo_stack:
            return
        self._undo_stack.append(copy.deepcopy(self._data))
        self._data = self._redo_stack.pop()
        self._rebuild_panes()
        self._update_history_buttons()
        self._schedule_live_update()

    def _update_history_buttons(self) -> None:
        """Enable/disable Undo/Redo to reflect each stack's emptiness."""
        if self._undo_button is not None:
            self._undo_button.configure(
                state="normal" if self._undo_stack else "disabled",
            )
        if self._redo_button is not None:
            self._redo_button.configure(
                state="normal" if self._redo_stack else "disabled",
            )

    def _rebuild_panes(self) -> None:
        """Discard every entity tree + left-list row and rebuild from
        ``self._data``.

        Used by undo/redo so the displayed trees + swatches exactly
        match the (possibly replaced) working dict — order, colors, and row
        presence.  All per-tree bookkeeping and swatch references are reset
        so stale rows/images cannot leak across a rebuild.  The currently
        selected category is preserved when it still exists, else the first
        category is selected (``_build_panes`` already selects the first).
        """
        prev = self._current_category
        for frame in self._category_frames.values():
            frame.destroy()
        # Clear category bookkeeping BEFORE deleting the left rows so a
        # delete-driven ``<<TreeviewSelect>>`` finds no frames and no-ops.
        self._category_order = []
        self._category_trees = {}
        self._category_frames = {}
        self._category_items = {}
        self._current_category = None
        for item in self._category_list.get_children(""):
            self._category_list.delete(item)
        self._tree_section.clear()
        self._drag_move.clear()
        self._drag_anchor.clear()
        self._drag_moved.clear()
        self._tree_composite.clear()
        self._fixed_order_trees.clear()
        self._divider_items.clear()
        self._build_panes()
        if prev is not None and prev in self._category_trees:
            self._show_category(prev)

    # ── Pane construction ─────────────────────────────────────────
    def _make_tree_style(self) -> str:
        """Return a Treeview style whose item layout drops the disclosure
        indicator, so leaf rows start flush-left (no ~18px indent) — the
        swatch carries its own small inset instead.  Falls back to the
        default ``"Treeview"`` style if the layout override is rejected.
        """
        name = "PlotSettingsPicker.Treeview"
        style = ttk.Style(self)
        try:
            style.layout(name, style.layout("Treeview"))
            style.layout(
                f"{name}.Item",
                [("Treeitem.padding", {"sticky": "nswe", "children": [
                    ("Treeitem.image", {"side": "left", "sticky": ""}),
                    ("Treeitem.text", {"side": "left", "sticky": ""}),
                ]})],
            )
        except tk.TclError:
            return "Treeview"
        return name

    def _build_panes(self) -> None:
        """Populate the left category selector and the right entity trees.

        Entity-class categories (nodeGroup / flowGroup / unit / connection /
        node / storage) are ALWAYS shown — even when empty — so it is visible that a
        class has no entities (the on-open discovery seeds any it can).  The
        scenarios category is ALWAYS shown too, and last.  Category
        subsections appear only when present.  The first category (nodeGroup)
        is selected by default.
        """
        entities = self._data.get("entities")
        entities = entities if isinstance(entities, dict) else {}
        for cls in _ENTITY_CLASSES:
            section = entities.get(cls)
            rows = list(section.items()) if isinstance(section, dict) else []
            self._add_category(
                title=cls,
                rows=rows,
                composite=True,
                section_path=("entities", cls),
            )

        categories = self._data.get("categories")
        if isinstance(categories, dict):
            for name in _CATEGORY_SECTIONS:
                section = categories.get(name)
                if isinstance(section, dict) and section:
                    self._add_category(
                        title=name,
                        rows=list(section.items()),
                        composite=False,
                        section_path=("categories", name),
                    )

        # Scenarios is ALWAYS shown, and last — users rarely edit it, but it
        # must be discoverable so scenario-comparison colors are editable even
        # before a comparison run (populated from output folders on open).
        scenarios = self._data.get("scenarios")
        scenarios = scenarios if isinstance(scenarios, dict) else {}
        self._add_category(
            title="scenarios",
            rows=list(scenarios.items()),
            composite=False,
            section_path=("scenarios",),
        )

        # Default selection = the first category (nodeGroup).
        if self._category_order:
            self._show_category(self._category_order[0])

    def _add_category(
        self,
        title: str,
        rows: list[tuple[str, object]],
        composite: bool,
        section_path: tuple[str, ...],
    ) -> None:
        """Register a category: append it to the LEFT selector and build its
        RIGHT-pane entity Treeview (initially hidden except the first).

        The entity tree is built exactly as the old notebook tab was — same
        widgets, same per-tree bookkeeping, same drag / Alt-arrow / edit
        bindings — so all reorder / color-edit behaviour is unchanged; only
        the container differs (a swapped grid cell instead of a notebook tab).
        """
        # Display filter (rows only — ``self._data`` is never touched, so the
        # file still round-trips every flowGroup): the flowGroup tab lists ONLY
        # dispatch aggregators (parquet ``group_aggregate`` ∪ input-DB
        # ``flow_aggregator`` ∈ {dispatch_plots_only, both}).  When the
        # aggregator set is empty (no DB and no parquet aggregates discovered —
        # e.g. a pre-solve project with an unreadable DB) the filter is disabled
        # so we never wrongly hide every flowGroup.
        aggregators = getattr(self, "_dispatch_flowgroup_aggregators", None)
        if section_path == ("entities", "flowGroup") and aggregators:
            rows = [(name, value) for name, value in rows if name in aggregators]

        # Left selector row (pure selector — no reorder bindings attached).
        item = self._category_list.insert("", "end", text=title)
        self._category_items[title] = item

        # Right-pane entity tree (same construction as the old tab).
        frame = ttk.Frame(self._entity_container)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        tree = ttk.Treeview(
            frame, show="tree", selectmode="extended", style=self._tree_style,
        )
        tree.grid(row=0, column=0, sticky="nsew")

        vscroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        vscroll.grid(row=0, column=1, sticky="ns")
        tree.configure(yscrollcommand=vscroll.set)

        hscroll = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        hscroll.grid(row=1, column=0, sticky="ew")
        tree.configure(xscrollcommand=hscroll.set)

        if section_path == _DISPATCH_SECTION:
            # Render the stack top→bottom with the flowGroups divider between
            # the positive and negative specials.  The specials are reorderable
            # WITHIN each sign group (positives among themselves above the
            # divider, negatives among themselves below), but a row may not
            # cross the divider and the divider itself never moves — enforced in
            # the reorder paths via the divider row index (see
            # ``_clamp_insert_for_divider``).  The tree is therefore NOT added
            # to ``_fixed_order_trees``.
            self._insert_dispatch_rows(tree, rows)
        else:
            for name, value in rows:
                if composite:
                    pos, neg = _resolve_pos_neg(value)
                    image = self._make_swatch(pos, neg, reserve_neg=True)
                else:
                    image = self._make_swatch(value, None)
                tree.insert("", "end", text=str(name), image=image)

        # Register for reordering and wire drag + keyboard moves.
        self._tree_section[tree] = section_path
        self._drag_move[tree] = False
        self._drag_anchor[tree] = None
        self._drag_moved[tree] = False
        self._tree_composite[tree] = composite
        tree.bind("<ButtonPress-1>", self._on_drag_start)
        tree.bind("<B1-Motion>", self._on_drag_motion)
        tree.bind("<ButtonRelease-1>", self._on_drag_end)
        tree.bind("<Alt-Up>", self._on_key_move_up)
        tree.bind("<Alt-Down>", self._on_key_move_down)
        tree.bind("<Double-Button-1>", self._on_row_double_click)
        tree.bind("<Return>", self._on_row_return)
        tree.bind("<FocusIn>", self._on_tree_focus_in)

        # All frames share the one container cell; built hidden and shown on
        # selection (grid / grid_remove) so per-tree state survives swaps.
        frame.grid(row=0, column=0, sticky="nsew")
        frame.grid_remove()

        self._category_order.append(title)
        self._category_trees[title] = tree
        self._category_frames[title] = frame

    # ── Dispatch category: engine-fixed order + flowGroups divider ────
    @staticmethod
    def _order_dispatch_rows(
        rows: list[tuple[str, object]],
    ) -> list[object]:
        """Order the dispatch section rows into the two sign groups + divider.

        The dispatch plot's special columns split into a POSITIVE group (above
        the zero axis) and a NEGATIVE group (below it); the flowGroups divider
        marks the boundary where the movable flowGroup bands stack.  A special
        can be reordered WITHIN its sign group but never crosses the divider (a
        positive special is always positive).  So the picker renders the
        positive specials, then the divider sentinel, then the negative
        specials — each group in the FILE's top-to-bottom key order, which is
        the visual top-to-bottom stack order the engine honors
        (``categories.dispatch`` order → ``special_order`` in
        ``dispatch_data._order_dispatch_columns``).  Only rows actually present
        are emitted.  Any entry that is neither a positive nor a negative
        special (defensive — should not occur) is appended just BEFORE the
        divider so it never masquerades as a negative band.

        Returns a display sequence of ``(name, value)`` tuples with the
        :data:`_DIVIDER` sentinel marking the divider position.
        """
        from flextool.scenario_comparison.constants import (
            NEGATIVE_SPECIAL,
            POSITIVE_SPECIAL,
        )

        present = dict(rows)
        pos_set = set(POSITIVE_SPECIAL)
        neg_set = set(NEGATIVE_SPECIAL)
        # Preserve the file's key order within each sign group (that IS the
        # visual top-to-bottom order the engine renders).
        pos = [n for n, _v in rows if n in pos_set]
        neg = [n for n, _v in rows if n in neg_set]
        # Any unclassified defensive extras keep their raw file order.
        unknown = [n for n, _v in rows if n not in pos_set and n not in neg_set]

        seq: list[object] = [(n, present[n]) for n in pos]
        seq += [(n, present[n]) for n in unknown]
        seq.append(_DIVIDER)
        seq += [(n, present[n]) for n in neg]
        return seq

    def _insert_dispatch_rows(
        self, tree: ttk.Treeview, rows: list[tuple[str, object]],
    ) -> None:
        """Insert the fixed-order dispatch rows plus the flowGroups divider.

        Real special rows carry a single-box swatch (dispatch is not
        composite) and are color-editable; the synthetic divider row carries
        the distinct ``_DIVIDER_TAG`` highlight, no swatch, and is recorded in
        ``self._divider_items`` so it is skipped everywhere a row maps back to
        an entity (it is display-only — never written to ``self._data``).
        """
        self._configure_divider_tag(tree)
        for entry in self._order_dispatch_rows(rows):
            if entry is _DIVIDER:
                iid = tree.insert(
                    "", "end", text=_DIVIDER_TEXT, tags=(_DIVIDER_TAG,),
                )
                self._divider_items.add((tree, iid))
            else:
                name, value = entry
                image = self._make_swatch(value, None)
                tree.insert("", "end", text=str(name), image=image)

    def _configure_divider_tag(self, tree: ttk.Treeview) -> None:
        """Style the divider tag: a contrasting band + italic text.

        A muted blue-gray background reads as a divider against the default
        (light) ttk Treeview row background in both the classic and modern
        themes.  The italic font is a copy of ``TkDefaultFont`` (so it tracks
        the theme's default face / size); font creation is guarded so a Tk
        without font introspection still gets the background highlight.
        """
        if self._divider_font is None:
            try:
                from flextool.gui.ui_metrics import derived_font

                self._divider_font = derived_font(tree, "TkDefaultFont", slant="italic")
            except tk.TclError:
                self._divider_font = ""  # sentinel: font unavailable
        opts = {"background": "#c8d4e0", "foreground": "#1a1a1a"}
        if self._divider_font:
            opts["font"] = self._divider_font
        tree.tag_configure(_DIVIDER_TAG, **opts)

    def _is_divider(self, tree: ttk.Treeview, item: str) -> bool:
        """True iff *item* in *tree* is the synthetic flowGroups divider row."""
        return (tree, item) in self._divider_items

    def _divider_index(self, tree: ttk.Treeview) -> int | None:
        """Row index of *tree*'s flowGroups divider, or ``None`` if it has none.

        Used by the reorder paths to keep a special on its own side of the
        divider (positives above, negatives below) and to keep the divider
        itself pinned.  A tree without a divider (every non-dispatch tree)
        returns ``None``, so the sign-group clamp is a no-op there.
        """
        for i, iid in enumerate(tree.get_children("")):
            if (tree, iid) in self._divider_items:
                return i
        return None

    def _clamp_insert_for_divider(
        self,
        tree: ttk.Treeview,
        order: list[str],
        selected: list[str],
        remaining: list[str],
        insert_at: int,
    ) -> int:
        """Clamp *insert_at* so the moved block stays on its side of the divider.

        *insert_at* is an index into *remaining* (the non-selected rows, which
        always include the divider).  A block of positive specials (currently
        above the divider) is clamped so it lands at or above the divider's slot
        in *remaining*; a block of negatives (below) is clamped so it lands just
        below it.  A move that would cross is thus clamped to the boundary (no
        crossing), never rejected.  The divider is never in *selected*, so it
        never moves.  No-op for trees without a divider.
        """
        div_idx = self._divider_index(tree)
        if div_idx is None:
            return insert_at
        div_iid = order[div_idx]
        if div_iid not in remaining:
            return insert_at  # divider defensively selected — leave untouched
        div_rem_idx = remaining.index(div_iid)
        sel_idx = [order.index(r) for r in selected]
        if not sel_idx:
            return insert_at
        if max(sel_idx) < div_idx:
            # Positives: keep the block at/above the divider's slot.
            return min(insert_at, div_rem_idx)
        if min(sel_idx) > div_idx:
            # Negatives: keep the block just below the divider's slot.
            return max(insert_at, div_rem_idx + 1)
        return insert_at

    def _show_category(self, title: str) -> None:
        """Show *title*'s entity tree, hiding the previously shown one.

        Also reflects the selection in the left selector so a programmatic
        show (default open, undo/redo restore) and a user click stay in sync.
        """
        if title not in self._category_frames:
            return
        if (
            self._current_category is not None
            and self._current_category != title
            and self._current_category in self._category_frames
        ):
            self._category_frames[self._current_category].grid_remove()
        self._category_frames[title].grid()
        self._current_category = title
        item = self._category_items.get(title)
        if (
            item is not None
            and self._category_list.exists(item)
            and self._category_list.selection() != (item,)
        ):
            self._category_list.selection_set(item)

    def _on_category_select(self, _event=None) -> None:
        """Left-list selection changed → show that category's entity tree."""
        sel = self._category_list.selection()
        if not sel:
            return
        self._show_category(self._category_list.item(sel[0], "text"))

    # ── Reordering (drag + keyboard) ──────────────────────────────
    def _selected_rows(self, tree: ttk.Treeview) -> list[str]:
        """Current selection in top-to-bottom row order (focus as fallback)."""
        sel = set(tree.selection())
        if not sel:
            f = tree.focus()
            if f:
                sel = {f}
        return [r for r in tree.get_children("") if r in sel]

    def _reorder_selection_block(
        self, tree: ttk.Treeview, insert_at: int,
    ) -> bool:
        """Place the selected rows as a contiguous block at *insert_at*.

        *insert_at* is an index into the rows that are NOT selected (so the
        block is dropped between them).  Preserves each row's value, keeps
        the selection, and returns True iff the order actually changed.
        """
        order = list(tree.get_children(""))
        # The flowGroups divider is display-only: never part of a moved block
        # (so an arrow-key selection that landed on it can't drag it).
        selected = [
            r for r in self._selected_rows(tree)
            if not self._is_divider(tree, r)
        ]
        if not selected:
            return False
        remaining = [r for r in order if r not in set(selected)]
        # Keep the block on its side of the divider (no-op without a divider).
        insert_at = self._clamp_insert_for_divider(
            tree, order, selected, remaining, insert_at,
        )
        insert_at = max(0, min(insert_at, len(remaining)))
        new_order = remaining[:insert_at] + selected + remaining[insert_at:]
        if new_order == order:
            return False
        for i, row in enumerate(new_order):
            tree.move(row, "", i)
        tree.selection_set(selected)
        tree.focus(selected[0])
        return True

    def _on_drag_start(self, event: tk.Event) -> str | None:
        """Begin a MOVE drag whenever the press lands on a row.

        Pressing an already-selected row moves the whole selection.
        Pressing an UNSELECTED row (no Shift/Ctrl) first collapses the
        selection onto that row, then moves it — so a drag started on a
        not-yet-selected item picks it up, as users expect, instead of
        ttk's native range draw-select.  Either way we return ``"break"``
        to own the selection and keep it intact for the drag.

        Shift/Ctrl presses are left to ttk's default handler so extend /
        toggle multi-selection still works (the user builds a selection,
        then drags it as a block).  A press on empty space is native too.
        """
        tree = event.widget
        if tree not in self._tree_section:
            return None
        # Fixed-order (dispatch) trees never reorder — let ttk's native
        # ButtonPress run (selection / focus) but prime no move drag.
        if tree in self._fixed_order_trees:
            self._drag_move[tree] = False
            self._drag_moved[tree] = False
            self._drag_anchor[tree] = None
            return None
        row = tree.identify_row(event.y) or None
        self._drag_moved[tree] = False
        # The flowGroups divider is display-only — never selected or dragged.
        # Swallow the press (``"break"``) so ttk's native handler does not
        # select it, and prime no move.
        if row and self._is_divider(tree, row):
            self._drag_move[tree] = False
            self._drag_anchor[tree] = None
            return "break"
        # Shift (0x0001) / Control (0x0004) → let ttk extend/toggle select.
        if getattr(event, "state", 0) & 0x0005:
            self._drag_move[tree] = False
            self._drag_anchor[tree] = None
            return None
        if row:
            if row not in set(tree.selection()):
                tree.selection_set(row)
                tree.focus(row)
            # Returning "break" suppresses ttk's default ButtonPress handler,
            # which is what normally gives the tree KEYBOARD focus — without
            # this the Alt-Up / Alt-Down reorder bindings (which require the
            # tree to hold keyboard focus) never fire after a click.
            tree.focus_set()
            self._drag_move[tree] = True
            self._drag_anchor[tree] = row
            return "break"
        self._drag_move[tree] = False
        self._drag_anchor[tree] = None
        return None

    def _on_drag_motion(self, event: tk.Event) -> None:
        """Move the selection to follow the cursor (move drags only)."""
        tree = event.widget
        if tree in self._fixed_order_trees:
            return  # engine-fixed order — no reorder drag
        if not self._drag_move.get(tree):
            return  # native draw-select drag — do not interfere
        target = tree.identify_row(event.y)
        if not target:
            return
        order = list(tree.get_children(""))
        selected = set(self._selected_rows(tree))
        target_idx = order.index(target)
        # Number of non-selected rows above the hovered row = the insertion
        # slot that lands the block JUST ABOVE the target.
        above = sum(1 for r in order[:target_idx] if r not in selected)
        # Decide above/below from the cursor's position within the hovered
        # row: upper half drops before it, lower half after.  Using the row
        # midpoint (not an unconditional "+1") is what makes the TOP slot
        # reachable — hovering the upper half of the first row gives
        # insert_at == 0.  When the row has no geometry (scrolled off), fall
        # back to "below" (the previous behaviour).
        if target in selected:
            insert_at = above
        else:
            bbox = tree.bbox(target)
            drop_below = True
            if bbox:
                _bx, by, _bw, bh = bbox
                drop_below = event.y >= by + bh / 2
            insert_at = above + 1 if drop_below else above
        if self._reorder_selection_block(tree, insert_at):
            self._drag_moved[tree] = True
            tree.see(target)

    def _on_drag_end(self, event: tk.Event) -> None:
        """Finish a drag: persist a move, or collapse a no-move click."""
        tree = event.widget
        was_move = self._drag_move.get(tree)
        self._drag_move[tree] = False
        if not was_move:
            return
        if self._drag_moved.get(tree):
            section_path = self._tree_section.get(tree)
            if section_path is not None:
                self._sync_section_order_from_tree(section_path, tree)
        else:
            # A plain click on a selected row (no drag) collapses the
            # multi-selection down to that one row, as a normal click would.
            anchor = self._drag_anchor.get(tree)
            if anchor and tree.exists(anchor):
                tree.selection_set(anchor)
                tree.focus(anchor)

    def _on_key_move_up(self, event: tk.Event) -> str:
        """Alt+Up: move the selected row(s) up one position."""
        return self._key_move(event.widget, -1)

    def _on_key_move_down(self, event: tk.Event) -> str:
        """Alt+Down: move the selected row(s) down one position."""
        return self._key_move(event.widget, +1)

    def _key_move(self, tree: ttk.Treeview, delta: int) -> str:
        """Shift the selected row(s) by ``delta`` as a group; persist order.

        Returns ``"break"`` so Tk's default Alt-arrow handling does not
        also fire.
        """
        if tree not in self._tree_section:
            return "break"
        # Fixed-order trees are engine-pinned — Alt-move is a no-op.
        if tree in self._fixed_order_trees:
            return "break"
        order = list(tree.get_children(""))
        # The flowGroups divider never moves and is never part of the block;
        # drop it from the selection so it can't be Alt-moved even when it holds
        # focus from arrow-key navigation.
        selected = [
            r for r in self._selected_rows(tree)
            if not self._is_divider(tree, r)
        ]
        if not selected:
            return "break"
        sset = set(selected)
        first = order.index(selected[0])
        last = order.index(selected[-1])
        if delta < 0 and first == 0:
            return "break"
        if delta > 0 and last == len(order) - 1:
            return "break"
        # Unselected rows above the block; the block jumps one such row
        # up (insert_at - 1) or down (insert_at + 1) among the others.
        before = sum(1 for r in order[:first] if r not in sset)
        insert_at = before - 1 if delta < 0 else before + 1
        if self._reorder_selection_block(tree, insert_at):
            tree.see(selected[0] if delta < 0 else selected[-1])
            self._sync_section_order_from_tree(self._tree_section[tree], tree)
        return "break"

    def _sync_section_order_from_tree(
        self, section_path: tuple[str, ...], tree: ttk.Treeview,
    ) -> None:
        """Rebuild ``section_path`` in the working dict to match the tree.

        The new dict preserves each entry's VALUE (bare color or
        ``{color, neg_color}``) and only reorders the keys to match the
        tree's current top-to-bottom row order.  Centralised so 6.5's
        undo can reuse it.
        """
        # Resolve the existing section mapping (the value source of truth).
        section = self._data
        for key in section_path:
            if not isinstance(section, dict):
                return
            section = section.get(key)
        if not isinstance(section, dict):
            return

        # Tree row order, by name (column #0 text).  Skip any synthetic
        # divider row so its display-only label ("flowGroups") can never leak
        # into the working dict as an entity (defensive — fixed-order trees
        # are never synced, but a stray divider must not round-trip).
        ordered_names = [
            tree.item(iid, "text")
            for iid in tree.get_children("")
            if not self._is_divider(tree, iid)
        ]
        # Rebuild preserving values; keep any keys not represented as rows
        # (defensive — should not happen) appended in their original order.
        rebuilt: dict[str, object] = {}
        for name in ordered_names:
            if name in section:
                rebuilt[name] = section[name]
        for name, value in section.items():
            if name not in rebuilt:
                rebuilt[name] = value

        # A reorder that did not actually change the key order (e.g. a press
        # + release with no motion) is a no-op — do not record an undo step.
        if list(rebuilt.keys()) == list(section.keys()):
            return

        # Record the pre-edit state, then write back into the parent
        # container so the change is in-place for the live write / Close dump.
        self._snapshot()
        parent = self._data
        for key in section_path[:-1]:
            parent = parent[key]
        parent[section_path[-1]] = rebuilt
        self._schedule_live_update()

    # ── Color editing (double-click / Enter) ──────────────────────
    def _restore_tree_focus(self, tree: ttk.Treeview, item: str) -> None:
        """Return keyboard focus to *tree* and re-select/refocus *item*.

        Called after a color dialog closes so the focus lands back in the
        list and Enter can edit the next row, or Alt+Up / Alt+Down move it,
        without a click.  The window manager may give the focus to another
        window as the dialog goes (the modal Png settings dialog this window
        was opened from, which takes the grab back), so this window takes it
        back first.
        """
        try:
            self.focus_force()
        except tk.TclError:
            pass
        tree.focus_set()
        if item and tree.exists(item):
            tree.selection_set(item)
            tree.focus(item)
            tree.see(item)

    def _on_tree_focus_in(self, event: tk.Event) -> None:
        """Activate a row when the tree gains focus (e.g. via Tab).

        Without an active row the arrow / Alt-arrow keys have nothing to act
        on.  Tk's item-focus persists across focus changes, so reuse the
        last-active row when it still exists, otherwise activate the first.
        """
        tree = event.widget
        if tree not in self._tree_section:
            return
        item = tree.focus()
        if not item or not tree.exists(item):
            children = tree.get_children("")
            if not children:
                return
            item = children[0]
        tree.focus(item)
        tree.selection_set(item)
        tree.see(item)

    def _on_row_return(self, event: tk.Event) -> str:
        """Enter on a row opens its color editor (keyboard parity with the
        double-click)."""
        tree = event.widget
        if tree not in self._tree_section:
            return ""
        item = tree.focus() or (
            tree.selection()[0] if tree.selection() else ""
        )
        if not item:
            return "break"
        self._edit_row_color(tree, item)
        return "break"

    def _on_row_double_click(self, event: tk.Event) -> str:
        """Open the color editor for the double-clicked row.

        Resolves the row under the cursor; a double-click on empty space is
        ignored.  Returns ``"break"`` so the click is consumed and does not
        feed the drag/select bindings from 6.3.
        """
        tree = event.widget
        if tree not in self._tree_section:
            return ""
        item = tree.identify_row(event.y)
        if not item:
            return "break"
        # A double-click must not leave a stale move-drag primed.
        self._drag_move[tree] = False
        self._edit_row_color(tree, item)
        return "break"

    def _section_dict(self, section_path: tuple[str, ...]) -> dict | None:
        """Resolve a section path to its mapping in the working dict."""
        section = self._data
        for key in section_path:
            if not isinstance(section, dict):
                return None
            section = section.get(key)
        return section if isinstance(section, dict) else None

    def _edit_row_color(self, tree: ttk.Treeview, item: str) -> None:
        """Open the appropriate color dialog and write the result back."""
        # The synthetic flowGroups divider is display-only — never editable.
        if self._is_divider(tree, item):
            return
        section_path = self._tree_section[tree]
        section = self._section_dict(section_path)
        if section is None:
            return
        name = tree.item(item, "text")
        if name not in section:
            return
        value = section[name]

        if self._tree_composite.get(tree, False):
            self._edit_entity_color(tree, item, section, name, value)
        else:
            self._edit_single_color(tree, item, section, name, value)

    def _edit_entity_color(
        self,
        tree: ttk.Treeview,
        item: str,
        section: dict,
        name: str,
        value,
    ) -> None:
        """Edit a pos/neg entity entry via the modal lock dialog."""
        pos_val, neg_val = _resolve_pos_neg(value)
        # A bare entry (no explicit negative) opens LINKED.
        linked = neg_val is None
        pos_hex = _to_hex(pos_val)
        neg_hex = _to_hex(neg_val if neg_val is not None else pos_val)

        self._dialog_open = True
        try:
            dialog = ColorPickerDialog(self, name, pos_hex, neg_hex, linked)
            self.wait_window(dialog)
        finally:
            self._dialog_open = False
        self._restore_tree_focus(tree, item)
        if dialog.result is None:
            return  # Cancel: no change.

        new_pos, new_neg = dialog.result
        # Record the pre-edit state before mutating the working dict.
        self._snapshot()
        if new_neg is None:
            section[name] = new_pos
            self._rebuild_row_swatch(tree, item, new_pos, None)
        else:
            section[name] = {"color": new_pos, "neg_color": new_neg}
            self._rebuild_row_swatch(tree, item, new_pos, new_neg)
        self._schedule_live_update()

    def _edit_single_color(
        self,
        tree: ttk.Treeview,
        item: str,
        section: dict,
        name: str,
        value,
    ) -> None:
        """Edit a single-color (category / scenario) entry.

        Uses the same embedded picker as entities but in single mode (the
        negative chooser + link checkbox are hidden), so categories /
        scenarios get the same look without a negative concept.
        """
        cur = _to_hex(value)
        self._dialog_open = True
        try:
            dialog = ColorPickerDialog(self, name, cur, cur, True, single=True)
            self.wait_window(dialog)
        finally:
            self._dialog_open = False
        self._restore_tree_focus(tree, item)
        if dialog.result is None:
            return  # Cancel: no change.
        new_color = dialog.result[0]
        # Record the pre-edit state before mutating the working dict.
        self._snapshot()
        section[name] = new_color
        self._rebuild_row_swatch(tree, item, new_color, None)
        self._schedule_live_update()

    def _rebuild_row_swatch(
        self,
        tree: ttk.Treeview,
        item: str,
        pos,
        neg,
    ) -> None:
        """Re-attach a row's swatch image in place (:meth:`_make_swatch`)."""
        image = self._make_swatch(
            pos, neg, reserve_neg=self._tree_composite.get(tree, False),
        )
        tree.item(item, image=image)


    # ── Live update (debounced) ───────────────────────────────────
    def _schedule_live_update(self) -> None:
        """Debounce a live write + re-render after a user mutation.

        Cancels any pending update and schedules a fresh one, so a burst of
        edits (e.g. a color-drag committed through several handler calls)
        collapses into a single write once the changes settle.  Guarded
        against a destroyed window (the ``after`` call raises then).
        """
        if self._live_after_id is not None:
            try:
                self.after_cancel(self._live_after_id)
            except tk.TclError:
                pass
            self._live_after_id = None
        try:
            self._live_after_id = self.after(
                self._LIVE_UPDATE_MS, self._flush_live_update,
            )
        except tk.TclError:
            self._live_after_id = None

    def _flush_live_update(self) -> None:
        """Write the working dict to disk and re-render the live preview.

        This is the debounced live commit: it never touches
        ``self._original_text`` (the on-open baseline), so a later Cancel can
        still revert every change made since the dialog opened.
        """
        self._live_after_id = None
        self._write()
        if self._on_apply is not None:
            self._on_apply()

    # ── Buttons ───────────────────────────────────────────────────
    def _on_close(self) -> None:
        """Close, KEEPING all changes: write a pending live update first.

        Bound to the Close button, the window ``X``, and Escape.  Because
        edits are written live, only an edit not yet written (the debounce
        pending) is written now, with the re-render; with no edit the file is
        not touched (entities discovered on open are written with the next
        edit, never by themselves).
        """
        if self._live_after_id is not None:
            try:
                self.after_cancel(self._live_after_id)
            except tk.TclError:
                pass
            self._flush_live_update()
        self.destroy()

    def _on_cancel(self) -> None:
        """Revert to the on-open file text, revert the preview, and close.

        Cancels the pending live write and, when the file was written since
        the window opened, restores the byte-for-byte on-open text (undoing
        every live write) and re-renders so the preview matches.  With nothing
        written the file is left alone.
        """
        if self._live_after_id is not None:
            try:
                self.after_cancel(self._live_after_id)
            except tk.TclError:
                pass
            self._live_after_id = None
        if self._written:
            try:
                write_text_atomic(self._settings_path, self._original_text)
            except OSError as exc:
                logger.warning(
                    "Cannot restore %s on cancel: %s", self._settings_path, exc,
                )
            if self._on_apply is not None:
                self._on_apply()
        self.destroy()
