"""The Result viewer (:class:`ResultViewer`): a non-modal window for browsing and displaying result plots.
``__init__`` sets the viewer's state and builds the window; the class keeps the scenario list, refreshing the viewer
scenarios and closing.

The rest is in the mixins of this package, one topic each (``_layout``, ``_plot_tree``, ``_variants``,
``_navigation``, ``_render``, ``_view_state``, ``_plot_load``, ``_comparison``, ``_dispatch``); ``_helpers`` holds
the logger and the module-level helpers they share.
"""
from __future__ import annotations

import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import ttk
from typing import TYPE_CHECKING

import pandas as pd

from flextool import project_paths
from flextool.gui.data_models import ProjectSettings
from flextool.gui.plot_config_reader import PlotEntry, PlotGroup
from flextool.gui.settings_io import save_project_settings
from flextool.gui.ui_metrics import PLOT_TREE_STYLE
from flextool.scenario_comparison.data_models import DispatchMappings, TimeSeriesResults
from flextool.gui.result_viewer._helpers import _is_dispatch_iid, logger
from flextool.gui.result_viewer._layout import LayoutMixin
from flextool.gui.result_viewer._plot_tree import PlotTreeMixin
from flextool.gui.result_viewer._variants import VariantsMixin
from flextool.gui.result_viewer._navigation import NavigationMixin
from flextool.gui.result_viewer._render import RenderMixin
from flextool.gui.result_viewer._view_state import ViewStateMixin
from flextool.gui.result_viewer._plot_load import PlotLoadMixin
from flextool.gui.result_viewer._comparison import ComparisonMixin
from flextool.gui.result_viewer._dispatch import DispatchMixin

if TYPE_CHECKING:
    from flextool.plot_outputs.plan import PlotPlan


__all__ = ["ResultViewer"]


class ResultViewer(
    LayoutMixin,
    PlotTreeMixin,
    VariantsMixin,
    NavigationMixin,
    RenderMixin,
    ViewStateMixin,
    PlotLoadMixin,
    ComparisonMixin,
    DispatchMixin,
    tk.Toplevel,
):
    """Non-modal window for browsing and displaying result plots.

    This window provides scenario selection, a plot tree parsed from
    the YAML config, a variant panel, and a placeholder for future
    matplotlib plot rendering.
    """

    def __init__(
        self,
        master: tk.Tk,
        project_path: Path,
        settings: ProjectSettings,
        scenario_db_map: dict[str, Path] | None = None,
        desired_viewer_scenarios: list[str] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("Result Viewer")

        self._project_path = project_path
        self._settings = settings
        self._scenario_db_map = scenario_db_map or {}
        self._viewer_settings = settings.viewer_settings

        # Plot config data
        self._plot_groups: list[PlotGroup] = []
        # Map tree item iid -> PlotEntry for quick lookup
        self._tree_entry_map: dict[str, PlotEntry] = {}
        # All unique variant letters across all config entries (created once)
        self._all_variant_letters: list[str] = []
        # Tooltip toplevel
        self._tooltip: tk.Toplevel | None = None

        # Focus model:
        #   _focus_col: variant letter index the cursor is on (-1 = in tree, not canvas)
        #   _active_entry_iid: which entry is currently displayed (solid blue)
        #   _active_variant: which variant letter is displayed (solid blue)
        self._focus_col: int = -1  # -1 means focus is in the tree
        self._active_entry_iid: str = ""
        self._active_variant: str = self._viewer_settings.last_variant or ""

        # Mode variable: "single", "comparison", "network"
        self._mode = tk.StringVar(value=self._viewer_settings.last_mode or "single")

        # File navigation state
        self._file_index = 0
        self._file_count = 1

        # Per-variant slider state.
        # Starts are session-local (not persisted): {letter: start}.
        # Durations are persisted in settings.<plot>.variant_durations and
        # are looked up there directly — see ``_active_plot_settings``.
        self._variant_start_state: dict[str, int] = {}
        self._last_slider_variant: str | None = None

        # Template-supplied default durations (per variant letter).
        # Populated in ``_populate_plot_tree`` whenever the YAML config is
        # (re)loaded. Values are int or the sentinel string ``"all"``.
        self._template_default_durations: dict[str, int | str] = {}

        # Guard flag — when True, ``_on_time_range_changed``'s persistence
        # path is skipped. Set around programmatic ``_duration_var.set(...)``
        # calls inside ``_update_time_range`` so a data-driven clamp does
        # not overwrite the user's saved intent.
        self._suppress_duration_save: bool = False

        # Pending after() id for debounced duration save, or None if no
        # save is currently scheduled.
        self._duration_save_after_id: str | None = None

        # Caches for parquet pipeline.
        #
        # ``_parquet_cache_key`` is a free-form tuple (not a fixed
        # ``(scenario, result_key)`` tuple) so
        # both single-scenario reads and the comparison-mode lazy
        # plan-parquet union can share the slot.  Concretely:
        #
        # * single mode key:    ``(scenario, result_key)``
        # * comparison-union:   ``("_comparison_union", result_key,
        #                         sub_config, viewer_scenarios_tuple)``
        #
        # ``_parquet_cache_df`` holds the unioned DataFrame so repeated
        # renders for the same plot don't re-read the per-scenario plan
        # parquets.  The key prefix disambiguates the two flavours so
        # cache lookups never alias.
        self._yaml_cache: dict[Path, dict] = {}
        self._break_times_cache: "dict[str, pd.MultiIndex | None]" = {}
        # Per scenario folder: its UnitContext (node.unit_of_measure), None when every node is MWh.
        self._unit_ctx_cache: dict = {}
        self._parquet_cache_key: tuple = ("", "")
        self._parquet_cache_df: pd.DataFrame | None = None

        # Live plan cache: PlotPlan computed from full data, reused across
        # slider changes.  Cleared on entry/variant/scenario change.
        self._live_plan: 'PlotPlan | None' = None
        self._live_plan_key: tuple[str, str, str] = ("", "", "")

        # One-shot flag: when set, the next single-mode render bypasses any
        # pre-computed DISK plot-plan and recomputes the live plan from the
        # freshly-read template.  Set by :meth:`_on_change_colors` after a
        # color edit when the cached/disk plan cannot be recolored in place
        # (e.g. a legacy disk plan written before the plan carried
        # ``color_category`` / ``color_entity_class`` hints — an in-place
        # rebuild there silently reverts to palette colors and ignores the
        # edited ``plot_settings.yaml``).  Cleared once consumed.
        self._force_plan_recompute: bool = False

        # Cross-scenario axis-bounds manifest.  Loaded lazily on first
        # use and reloaded whenever the on-disk file's mtime advances
        # (so batch runs in the background pick up naturally on the next
        # render).  ``None`` means no manifest was found on disk;
        # callers fall back to the per-plan ranges in that case.
        self._axis_manifest: dict | None = None
        self._axis_manifest_mtime: float = 0.0

        # Guard against recursive replots from time range updates
        self._updating_time_range = False

        # Async figure building
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="plot")
        self._render_gen = 0  # incremented on each replot; stale results discarded
        # Pending "Rendering…" placeholder after() id. The placeholder is
        # shown only if a render takes longer than _PLACEHOLDER_DELAY_MS, so
        # quick switches flip straight between figures (better for spotting
        # plot-to-plot differences) instead of flashing text on every switch.
        self._placeholder_after_id: str | None = None

        # Availability manifest for three-level variant display
        self._current_availability: set[tuple[str, str]] = set()

        # Comparison tree state — the on-disk set the last regen was
        # built for may differ from the viewer's current ticks until a
        # regen is triggered.
        self._comp_needs_regen: bool = False

        # Monotonic generation counter for comparison combine requests.
        # Each user-driven state change bumps this; background workers
        # capture the value at submit time, and the GUI completion
        # callback drops results whose captured gen is no longer the
        # latest. Prevents stale data from leaking onto the plot when
        # the user toggles checkboxes faster than combines complete.
        # Tk callbacks run single-threaded on the main thread, so plain
        # attribute access is safe here.
        self._comp_request_gen: int = 0

        # Viewer scenarios (NOT current scenarios) scheduled for the next
        # comparison combine, set by :meth:`refresh_to_viewer_scenarios`
        # so :meth:`_regenerate_comparison` knows which subdirs to fold
        # into the combined parquets.  ``None`` means "no scheduled
        # refresh — fall back to the legacy current-tree-based path".
        self._scheduled_viewer_scenarios: list[str] | None = None

        # Dispatch mode state
        self._dispatch_mappings: DispatchMappings | None = None
        self._dispatch_results: TimeSeriesResults | None = None
        self._dispatch_scenario: str = ""  # folder name dispatch data is loaded for
        self._dispatch_data_tag: str = ""  # in-data scenario tag (may differ from folder)
        # Per (scenario folder, nodeGroup / node key): the y-range shown so far; per key: the column union
        # (_stable_dispatch_axes).
        self._dispatch_ylims: dict[tuple[str, str], tuple[float, float]] = {}
        self._dispatch_columns: dict[str, list[str]] = {}
        # mtime (ns) of the plot-settings file the frozen dispatch order was
        # derived from; when the file changes (dialog save / live edit) the
        # accumulated order is stale and must be dropped so the next render
        # re-derives it — see _maybe_invalidate_dispatch_order_on_settings_change.
        self._dispatch_order_settings_mtime: int | None = None
        # Last dispatch iid actually rendered (node / nodeGroup).  A live
        # colors/order edit refreshes via _trigger_replot, which normally reads
        # the tree selection; this is the fallback when the selection is empty
        # so the dispatch plot still updates.
        self._last_dispatch_iid: str | None = None
        # Dispatch node-child iid → node name.  A node can be a member of
        # several nodeGroups, so its child iids must be unique per parent
        # (Treeview iids are global); this map recovers the node name from
        # the unique iid for the renderer.
        self._dispatch_node_iids: dict[str, str] = {}

        # ── Font metrics for DPI-aware sizing ────────────────────────
        from flextool.gui.ui_metrics import get_metrics
        _metrics = get_metrics(self)
        cw: int = _metrics.cw
        lh: int = _metrics.lh

        # ── Window sizing & positioning ──────────────────────────────
        self._line_height = lh
        self._char_width = cw
        self.minsize(cw * 80, lh * 30)

        master.update_idletasks()
        main_x = master.winfo_x()
        main_y = master.winfo_y()
        main_w = master.winfo_width()
        screen_w = master.winfo_screenwidth()
        screen_h = master.winfo_screenheight()

        # Confine the default placement to the monitor the main window is on.
        # winfo_screenwidth/height span ALL monitors, so sizing to them
        # stretches this window across every display in a multi-monitor
        # setup. Park this window on the main window's monitor first, then
        # probe that monitor's work area (see current_monitor_bounds).
        from flextool.gui.ui_metrics import current_monitor_bounds
        self.geometry(f"+{main_x}+{main_y}")
        bounds = current_monitor_bounds(self)
        # Reserve taskbar/dock space: screeninfo reports the full monitor
        # rectangle, so the margin is subtracted here for both paths.
        if bounds is not None:
            mon_x, mon_y, mon_w, mon_h = bounds
        else:
            mon_x, mon_y, mon_w, mon_h = 0, 0, screen_w, screen_h
        usable_h = mon_h - lh * 4

        # Tile to the right of the main window only when the right-hand gap is
        # genuinely roomy — at least half the monitor. The old bar (cw*80, the
        # bare-minimum window width) tiled into a cramped sliver whenever the
        # main window left any gap at all; on a single 1920-wide display that
        # right strip is too narrow to be useful. Below the bar (the common
        # case, incl. a maximized main window that would otherwise push this
        # off the right edge into an unrecoverable black box) we overlap the
        # main window instead, leaving the leftmost ~10% uncovered; that
        # position is always fully on-screen.
        mon_right = mon_x + mon_w
        viewer_x = main_x + main_w
        right_room = mon_right - viewer_x
        if viewer_x >= mon_x and right_room >= mon_w // 2:
            self.geometry(f"{right_room}x{usable_h}+{viewer_x}+{mon_y}")
        else:
            left_gap = mon_x + int(mon_w * 0.10)
            viewer_w = mon_right - left_gap
            self.geometry(f"{viewer_w}x{usable_h}+{left_gap}+{mon_y}")

        # Restore the saved geometry for the current monitor configuration,
        # clamped so a value saved at a different resolution does not run
        # off-screen. Overrides the default placement above.
        from flextool.gui.ui_metrics import monitor_signature, resolve_saved_geometry
        clamped = resolve_saved_geometry(
            self._viewer_settings.window_geometry,
            monitor_signature(self),
            screen_w, screen_h,
            min_w=cw * 80, min_h=lh * 30,
        )
        if clamped is not None:
            try:
                self.geometry(clamped)
            except tk.TclError:
                pass

        # ── Build layout ─────────────────────────────────────────────
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self._paned = ttk.PanedWindow(self, orient="horizontal")
        self._paned.grid(row=0, column=0, sticky="nsew")

        self._build_left_column()
        self._build_right_column()

        # ── Configure tree tags and selection highlight ──────────────
        self._plot_tree.tag_configure("disabled", foreground="grey")

        # Make the plot-tree selection stand out in both light and dark
        # themes. Scoped to PlotTree.Treeview so the main window's
        # "selected !focus" -> blue mapping on the global Treeview style
        # is not overwritten when this viewer opens.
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

        # Theme-aware colors for variant grid
        self._fg_color = style.lookup("TLabel", "foreground") or "black"
        self._bg_color = style.lookup("TLabel", "background") or "white"

        # ── Resolve config paths ─────────────────────────────────────
        self._single_config_path = self._resolve_config_path(
            self._settings.single_plot_settings.config_file,
            "templates/default_plots.yaml",
        )
        # Comparison mode now reads the same merged config as single mode;
        # entries with ``scenario_rule`` set carry the comparison-mode info.
        self._comparison_config_path = self._resolve_config_path(
            self._settings.comparison_plot_settings.config_file,
            "templates/default_plots.yaml",
        )

        # ── Initial population ───────────────────────────────────────
        self._populate_scenarios()
        self._on_mode_changed()

        # ── Tab focus cycling ────────────────────────────────────────
        self._scenario_listbox.bind("<Tab>", self._focus_plot_tree)
        self._plot_tree.bind("<Tab>", self._focus_variant_canvas)

        # ── Global key bindings ──────────────────────────────────────
        # Use bind_all so these work even when child widgets (Treeview,
        # Listbox) have focus — they consume Prior/Next for scrolling
        # before Toplevel bindings fire (especially on Windows).
        # Their commands outlive the window, so they are released when it is destroyed (_release_tk_hooks).
        self._global_bindings: list[tuple[str, str]] = [
            (seq, self.bind_all(seq, handler))
            for seq, handler in (
                ("<Prior>", self._on_prev_file_event),
                ("<Next>", self._on_next_file_event),
                ("<Left>", self._on_prev_file_event),
                ("<Right>", self._on_next_file_event),
            )
        ]
        self.bind("<Destroy>", self._release_tk_hooks, add="+")

        # Panel focus shortcuts: s = Scenarios, p = Plots
        # Bind on specific widgets so Treeview type-ahead doesn't consume them
        for w in (self._plot_tree, self._variant_canvas, self._scenario_listbox):
            w.bind("<Key-s>", self._on_focus_scenarios_event)
            w.bind("<Key-p>", self._on_focus_plots_event)
        # Also bind at toplevel level for when buttons/controls have focus
        self.bind("<Key-s>", self._on_focus_scenarios_event)
        self.bind("<Key-p>", self._on_focus_plots_event)

        # ── Window close ─────────────────────────────────────────────
        self.protocol("WM_DELETE_WINDOW", self.close)

        # ── Restore saved sash positions after layout is ready ───────
        self.after(50, self._restore_sash_position)

        # ── Cold-open auto-refresh ───────────────────────────────────
        # When the main window passed an explicit "desired viewer
        # scenarios" set, reconcile against
        # ``_metadata.json`` and rebuild the combined parquets only when
        # the two differ.  ``None`` skips the reconciliation and leaves
        # whatever's on disk untouched.
        if desired_viewer_scenarios is not None:
            self.after(0, lambda d=list(desired_viewer_scenarios):
                       self.refresh_to_viewer_scenarios(d))

    # ------------------------------------------------------------------
    # Config path resolution
    # ------------------------------------------------------------------

    def _resolve_config_path(self, user_config: str, default_relative: str) -> Path:
        """Resolve a plot config path.

        If *user_config* is set and exists, use it.  Otherwise fall back
        to the bundled default that ships with the package (no longer a
        repo-root path — works in wheel installs).
        """
        if user_config:
            p = Path(user_config)
            if p.is_absolute() and p.is_file():
                return p
            # Try relative to project
            candidate = self._project_path / user_config
            if candidate.is_file():
                return candidate

        # ``default_relative`` historically pointed at the repo-root
        # ``templates/`` dir; the canonical YAML now lives inside the
        # package as ``schemas/`` and is fetched via
        # ``package_data_path`` so wheel installs find it too.
        from flextool._resources import package_data_path
        basename = Path(default_relative).name
        return package_data_path(f"schemas/{basename}")

    # ------------------------------------------------------------------
    # Scenario discovery
    # ------------------------------------------------------------------

    def _folder_keys(self, folders: list[str]) -> list[str]:
        """The settings keys (``N|scenario``) of the result folders *folders*, read with their run records
        (``scenario_key.folder_key``): the viewer lists folders, the settings hold keys."""
        from flextool.scenario_key import folder_key

        parquet_dir = project_paths.parquet_dir(self._project_path)
        return [folder_key(parquet_dir / f, self._settings.bare_output_owners) for f in folders]

    def _key_folders(self, keys: list[str]) -> list[str]:
        """The result folders of the settings keys *keys* (``scenario_key.key_folder``)."""
        from flextool.scenario_key import key_folder

        return [key_folder(k, self._settings.bare_output_owners) for k in keys]

    def _scan_scenarios(self) -> list[str]:
        """List the result folders in output_parquet/ that are checked.

        The checked set and the order in project settings hold the keys ``<source_number>|<scenario_name>``
        (``scenario_key``); the viewer's own identifier is the folder, so each folder is read with its run record
        (:meth:`_folder_keys`) and each saved key resolved to its folder (:meth:`_key_folders`).

        Order is taken from ``settings.executed_scenario_order``: saved
        folders that are listed come first (in saved order), followed by
        newly-listed folders in alphabetical order.  The settings list is
        rewritten to match (drops folders gone from disk, appends new ones;
        a folder on disk that is not listed now, e.g. unticked in the main
        window, keeps its place) and persisted via the debounced save path.

        A folder whose latest run did not succeed (its run record says
        running, failed, interrupted, killed or crashed, or that it wrote no
        parquet) is left out of the result, also when an earlier run's
        parquet is still there.  It is dropped after the ordering merge, so
        it keeps its place in ``executed_scenario_order`` for when a run
        succeeds again.  Results written by a later FlexTool are
        listed after a warning dialog, once per folder in a session.
        """
        from flextool.gui.scenario_lists import folder_results_usable, later_results_warnings
        parquet_dir = project_paths.parquet_dir(self._project_path)
        if not parquet_dir.is_dir():
            return []
        on_disk = sorted(
            d.name for d in parquet_dir.iterdir()
            if d.is_dir() and not d.name.startswith("_")
        )
        keys = dict(zip(on_disk, self._folder_keys(on_disk)))
        listed = on_disk
        checked_keys = set(self._settings.checked_executed_scenarios)
        if checked_keys:
            listed = [s for s in on_disk if keys[s] in checked_keys]

        # The saved order keeps every folder still on disk, listed or not (one unticked in the main window keeps
        # its place); newly listed folders go at the end.
        on_disk_set = set(on_disk)
        kept = [s for s in dict.fromkeys(self._key_folders(list(self._settings.executed_scenario_order)))
                if s in on_disk_set]
        kept_set = set(kept)
        merged = kept + [s for s in listed if s not in kept_set]
        listed_set = set(listed)
        resolved = [s for s in merged if s in listed_set]

        merged_keys = [keys[s] for s in merged]
        if self._settings.executed_scenario_order != merged_keys:
            self._settings.executed_scenario_order = merged_keys
            try:
                self._schedule_settings_save()
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Failed to schedule executed_scenario_order save",
                    exc_info=True,
                )

        usable = [s for s in resolved if folder_results_usable(parquet_dir / s)]
        warnings = later_results_warnings([parquet_dir / s for s in usable])
        if warnings:
            from flextool.gui.dialogs import message_box
            message_box.tell(self, "Results of a later FlexTool", *warnings, kind="warning",
                             docs="results.md#results-of-an-earlier-flextool")
        return usable

    def _populate_scenarios(self) -> None:
        """Populate the scenario listbox."""
        self._scenario_listbox.delete(0, "end")
        scenarios = self._scan_scenarios()
        for name in scenarios:
            self._scenario_listbox.insert("end", name)

        if not scenarios:
            return

        # Try to restore last selected scenario
        target = self._viewer_settings.last_scenario
        idx = 0
        if target and target in scenarios:
            idx = scenarios.index(target)

        self._scenario_listbox.selection_set(idx)
        self._scenario_listbox.see(idx)
        self._scenario_listbox.event_generate("<<ListboxSelect>>")

    def show_scenario_in_single_mode(self, folder: str) -> None:
        """Switch to single mode and select the result folder *folder* in the list (its entries are folders).

        Used by the main window's "view" button so a click on one
        executed scenario lands the user on its single-mode view. The
        plot entry/variant restoration that follows is driven by the
        viewer's existing last-entry/last-variant tracking, which is
        intentionally not scenario-specific.
        """
        if self._mode.get() != "single":
            self._mode.set("single")
            self._on_mode_changed()
        try:
            entries = list(self._scenario_listbox.get(0, "end"))
        except tk.TclError:
            return
        if folder not in entries:
            return
        idx = entries.index(folder)
        self._scenario_listbox.selection_clear(0, "end")
        self._scenario_listbox.selection_set(idx)
        self._scenario_listbox.see(idx)
        self._scenario_listbox.event_generate("<<ListboxSelect>>")

    # ------------------------------------------------------------------
    # Scenario selection
    # ------------------------------------------------------------------

    def _get_selected_scenarios(self) -> list[str]:
        """Return the list of currently selected scenario names."""
        if self._mode.get() == "comparison":
            return self._get_comparison_scenarios()
        indices = self._scenario_listbox.curselection()
        return [self._scenario_listbox.get(i) for i in indices]

    def _on_scenario_selected(self, _event: tk.Event | None = None) -> None:
        """Handle scenario listbox selection change."""
        scenarios = self._get_selected_scenarios()
        if scenarios:
            self._viewer_settings.last_scenario = scenarios[0]

        mode = self._mode.get()
        if mode == "network":
            self._render_network()
            return
        if mode == "dispatch":
            # Re-populate dispatch tree (nodeGroups may differ per scenario)
            self._dispatch_scenario = ""  # force reload
            self._populate_dispatch_tree()
            # Trigger replot if something is selected
            selection = self._plot_tree.selection()
            if selection and _is_dispatch_iid(selection[0]):
                if scenarios:
                    self._display_dispatch_iid(scenarios[0], selection[0])
            return
        if mode == "comparison":
            # Scenario selection is informational in comparison mode
            self._trigger_replot()
            return

        # Single mode
        self._update_tree_availability()
        # Re-select entry if current one became disabled
        selection = self._plot_tree.selection()
        if selection and self._is_entry_disabled(selection[0]):
            self._restore_or_select_first_entry()
        else:
            # The variants this scenario has of the entry: the active one moves to the nearest it has.
            entry = self._tree_entry_map.get(selection[0]) if selection else None
            if entry is not None:
                self._populate_variant_panel(entry)
            self._trigger_replot()

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def _on_update(self) -> None:
        """Backward-compatible alias for :meth:`refresh_to_viewer_scenarios`.

        The contract is that the main window's
        "Update view scenarios" button is the only path that rebuilds the
        combined comparison parquets, and the main window now calls
        :meth:`refresh_to_viewer_scenarios` directly with an explicit
        desired set.  This shim remains so any older call sites or
        diagnostic tools that still reference ``_on_update`` keep working
        — it derives ``desired`` from the persisted main-window-checked
        list.
        """
        from flextool.scenario_key import (
            parse_key, resolve_subdir_for_read,
        )
        bare_owners = self._settings.bare_output_owners
        desired: list[str] = []
        for entry in self._settings.checked_executed_scenarios:
            try:
                src_num, scen_name = parse_key(entry)
            except ValueError:
                continue
            desired.append(
                resolve_subdir_for_read(bare_owners, src_num, scen_name)
            )
        self.refresh_to_viewer_scenarios(desired)

    def _read_metadata_scenarios(self) -> list[str]:
        """Return the scenario list recorded in ``_metadata.json``.

        Empty list when the file is missing, unreadable, or doesn't
        contain a ``scenarios`` array.  This is the canonical record of
        the *viewer scenarios* set (the scenarios materialised into the
        combined comparison parquets).
        """
        import json as _json
        meta_path = (
            project_paths.parquet_comparison_dir(self._project_path)
            / "_metadata.json"
        )
        if not meta_path.is_file():
            return []
        try:
            with open(meta_path, encoding="utf-8") as f:
                payload = _json.load(f)
        except (OSError, _json.JSONDecodeError):
            return []
        scenarios = payload.get("scenarios")
        if not isinstance(scenarios, list):
            return []
        return [str(s) for s in scenarios if isinstance(s, str)]

    def refresh_to_viewer_scenarios(self, desired: list[str]) -> None:
        """Reconcile the on-disk viewer-scenarios set with *desired*.

        Entry point invoked by the main window's
        "Update view scenarios" button (and the cold-open path inside
        :meth:`__init__`).  Compares *desired* against the scenarios
        recorded in ``output_parquet_comparison/_metadata.json``:

        * **Differs:** schedule *desired* as the next combine target and
          kick off :meth:`_regenerate_comparison`.  When that finishes,
          ``_metadata.json`` is rewritten and the comparison tree
          repopulates so the viewer reflects the new viewer scenarios.
        * **Matches:** no rebuild needed; just refresh the plot
          tree + figure so any stale availability is recomputed.
        """
        self.config(cursor="watch")
        try:
            self.update_idletasks()
        except tk.TclError:
            pass

        # Clear caches that depend on scenario contents — both the
        # rebuild-and-no-rebuild paths benefit from a fresh slate.
        self._yaml_cache.clear()
        self._break_times_cache.clear()
        self._unit_ctx_cache.clear()
        self._current_availability = set()
        self._clear_live_plan()
        self._dispatch_scenario = ""
        self._dispatch_mappings = None
        self._dispatch_results = None
        self._dispatch_ylims.clear()
        self._dispatch_columns.clear()
        self._dispatch_node_iids.clear()
        self._plot_canvas._cache.clear()
        self._parquet_cache_key = ("", "")
        self._parquet_cache_df = None
        # Force the shared axis-bounds manifest to reload on the next
        # render — a batch run may have just rewritten it.
        self._axis_manifest = None
        self._axis_manifest_mtime = 0.0

        self._populate_scenarios()
        if self._mode.get() == "comparison":
            self._populate_comparison_checkboxes()

        current_meta = set(self._read_metadata_scenarios())
        desired_set = set(desired)
        if current_meta != desired_set:
            # Schedule the rebuild for *exactly* the desired set, then
            # kick off the combine.  ``_on_comparison_ready`` will
            # repopulate the plot tree once the parquets land.
            self._scheduled_viewer_scenarios = list(desired)
            self._settings.scenarios_changed = False
            self._comp_needs_regen = True
            self._regenerate_comparison(list(desired))
        else:
            # Sets match — no rebuild, just refresh availability + plot.
            self._comp_needs_regen = False
            self._on_mode_changed()

        try:
            self.config(cursor="")
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    # Window close
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the window: persist the settings (while the project folder exists — a deleted or renamed project
        is never written back) and free its resources.  The window button and the main window (project switch,
        delete, layout reset) close it here."""
        self._hide_tooltip()
        self._render_gen += 1  # invalidate in-flight builds
        self._executor.shutdown(wait=False)
        self._clear_live_plan()

        # Cancel any pending debounced save — the ``save_project_settings``
        # call below already covers the latest variant_durations state.
        if self._duration_save_after_id is not None:
            try:
                self.after_cancel(self._duration_save_after_id)
            except (tk.TclError, ValueError):
                pass
            self._duration_save_after_id = None

        # Save window geometry (keyed by monitor configuration) and sashes
        from flextool.gui.ui_metrics import monitor_signature
        self._viewer_settings.layout_cw = self._char_width
        self._viewer_settings.window_geometry[monitor_signature(self)] = self.geometry()
        try:
            # Saved only when the divider was dragged off the default: an untouched default stays a share of
            # the window (default_left_pane_px), whatever size the window opens at next time.
            position = self._paned.sashpos(0)
            if self._default_left_px is None or abs(position - self._default_left_px) > 2:
                self._viewer_settings.left_pane_width = position
        except (tk.TclError, IndexError):
            pass
        try:
            self._viewer_settings.scenario_pane_height = self._left_paned.sashpos(0)
        except (tk.TclError, IndexError):
            pass

        # Persist all settings
        if self._project_path.is_dir():
            try:
                save_project_settings(self._project_path, self._settings)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to save viewer settings on close", exc_info=True)

        # Clean up matplotlib resources
        self._plot_canvas.cleanup()

        self.destroy()

    def _release_tk_hooks(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        """The window is being destroyed (closed, or destroyed by the main window): release what Tcl holds of it —
        the ``bind_all`` commands and the traces of the Start / Duration variables — so the closed viewer, with
        its loaded results, can be freed."""
        if event.widget is not self:
            return
        from flextool.gui.dialogs._modal_base import release_all_bindings, retire_variable

        bindings, self._global_bindings = self._global_bindings, []
        release_all_bindings(self, bindings)
        for var in (self._start_var, self._duration_var):
            retire_variable(var)
