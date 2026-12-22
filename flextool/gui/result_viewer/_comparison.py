"""Comparison mode: its display, the comparison scenarios tree and its check state, regenerating the combined parquets
and their metadata.

A mixin of :class:`flextool.gui.result_viewer.ResultViewer`.
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path

import pandas as pd

from flextool import project_paths
from flextool.gui.plot_config_reader import PlotEntry, PlotVariant
from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.color_template import resolve_plot_settings_path
from flextool.gui.result_viewer._helpers import _scenario_unit_context, logger, merge_order


class ComparisonMixin:
    """The result viewer's comparison mode."""

    # ------------------------------------------------------------------
    # Comparison mode
    # ------------------------------------------------------------------

    def _display_comparison_from_single(
        self,
        entry: PlotEntry,
        variant: PlotVariant,
        single_cfg: PlotConfig,
    ) -> None:
        """Render comparison via merged-config (prototype) path.

        The single-mode config carries ``scenario_rule`` (and optionally
        ``comparison_overrides``).  We:

        1. Read each viewer scenario's **raw** result parquet and union
           them with ``scenario`` as the outermost col-MultiIndex level.
        2. Derive a comparison-mode PlotConfig by prepending ``s`` to the
           column part of ``index_types`` and ``scenario_rule`` to the
           column part of ``rules``, then merging in
           ``comparison_overrides``.
        3. Run ``compute_live_plan`` against the unioned raw frame with
           the derived config and render.

        No per-scenario plan parquet is read on this path — the dim-rule
        pivot logic is applied directly to the raw union, which is the
        only shape the augmented config knows how to interpret.
        """
        from flextool.scenario_comparison.plan_union import (
            derive_comparison_config, union_raw_data,
        )
        from flextool.plot_outputs.plan import (
            build_figure_from_plan, compute_live_plan,
        )

        viewer_scenarios = self._get_comparison_viewer_scenarios()
        checked = set(self._get_comparison_scenarios())

        df = union_raw_data(
            self._project_path, list(viewer_scenarios), variant.result_key,
        )
        if df is None:
            self._plot_canvas.show_message(
                f"No raw parquet for {variant.result_key}\n"
                f"in viewer scenarios."
            )
            return

        # Filter to currently-ticked scenarios (visibility toggle).
        if (
            checked
            and isinstance(df.columns, pd.MultiIndex)
            and "scenario" in df.columns.names
        ):
            mask = df.columns.get_level_values("scenario").isin(checked)
            df = df.loc[:, mask]

        if df.empty:
            self._plot_canvas.show_message(f"Empty data for {variant.result_key}")
            return

        try:
            cmp_cfg = derive_comparison_config(single_cfg)
        except (ValueError, TypeError) as exc:
            logger.warning(
                "derive_comparison_config failed for %s: %s",
                variant.result_key, exc,
            )
            self._plot_canvas.show_message(
                f"Cannot derive comparison config for {variant.result_key}\n"
                f"({exc})"
            )
            return

        break_times = self._load_comparison_break_times(viewer_scenarios)
        plot_name = cmp_cfg.plot_name or variant.full_name

        plan_key = (
            "_comparison_merged", variant.result_key, variant.sub_config,
            tuple(sorted(checked)),
        )
        if self._live_plan_key == plan_key and self._live_plan is not None:
            plan = self._live_plan
        else:
            plan = compute_live_plan(
                df, cmp_cfg, plot_name, break_times,
                color_path=resolve_plot_settings_path(self._project_path),
                result_key=variant.result_key,
                unit_ctx={s: _scenario_unit_context(self, s) for s in viewer_scenarios},
            )
            self._live_plan = plan
            self._live_plan_key = plan_key

        if plan is None:
            self._plot_canvas.show_message(
                f"compute_live_plan returned None for {variant.result_key}"
            )
            return

        self._apply_axis_manifest(plan, variant.result_key, variant.sub_config)
        self._update_time_range(len(plan.processed_df))
        start = self._start_var.get()
        duration = self._duration_var.get()
        plot_rows = (start, start + duration)
        paged, area = self._fit_plan(plan)
        self._update_file_nav()
        fig = build_figure_from_plan(paged, self._file_index, plot_rows, area)
        if fig is not None:
            self._plot_canvas.display_figure(fig)
            logger.info(
                "Comparison %s (merged-config): file %d/%d",
                variant.result_key, self._file_index, paged.total_file_count,
            )
        else:
            self._plot_canvas.show_message(
                f"build_figure_from_plan returned None for {variant.result_key}"
            )

    def _display_comparison(self, entry: PlotEntry, variant: PlotVariant) -> None:
        """Render comparison plot from the merged single-mode config.

        Comparison rendering is driven by the ``scenario_rule`` field on
        the single-mode config (see :mod:`flextool.scenario_comparison.plan_union`)
        or, alternatively, by ``map_dimensions_for_plots`` supplied in
        ``comparison_overrides`` (which makes ``scenario_rule`` irrelevant).
        Configs that carry neither have no comparison view and surface a
        clear message instead of trying to render something undefined.
        """
        from flextool.scenario_comparison.plan_union import has_comparison_view
        single_cfg = self._load_single_plot_config(
            variant.result_key, variant.sub_config,
        )
        if single_cfg is None:
            self._plot_canvas.show_message(f"No config for {variant.result_key}")
            return
        if not has_comparison_view(single_cfg):
            self._plot_canvas.show_message(
                f"No comparison rendering for {variant.result_key}\n"
                f"(no `scenario_rule` or `comparison_overrides."
                f"map_dimensions_for_plots` in default_plots.yaml)."
            )
            return
        self._display_comparison_from_single(entry, variant, single_cfg)

    def _load_comparison_break_times(
        self, viewer_scenarios: list[str] | None = None,
    ) -> "pd.MultiIndex | None":
        """The union of the timeline break steps ``(period, time)`` of the viewer scenarios.

        The scenarios share one time axis, so a break of one scenario also cuts the others' lines.  Read from the
        per-scenario ``output_parquet/<scen>/timeline_breaks.parquet`` files; without viewer scenarios, from the
        combined ``output_parquet_comparison/timeline_breaks.parquet`` (a CLI comparison run).  Cached per set of
        selected scenarios.
        """
        from flextool.plot_outputs.format_helpers import load_timeline_breaks

        scenarios = sorted(viewer_scenarios or [])
        cache_key = "_comparison:" + "\x1f".join(scenarios)
        if cache_key in self._break_times_cache:
            return self._break_times_cache[cache_key]
        if scenarios:
            dirs = [project_paths.parquet_dir(self._project_path) / scen for scen in scenarios]
        else:
            dirs = [project_paths.parquet_comparison_dir(self._project_path)]
        breaks = load_timeline_breaks(*dirs)
        result = breaks if len(breaks) else None
        self._break_times_cache[cache_key] = result
        return result

    # ------------------------------------------------------------------
    # Comparison scenarios tree (viewer-mode check state)
    # ------------------------------------------------------------------

    # Unicode check glyphs — matches the main window's input/executed trees.
    _COMP_CHECK_ON = "\u25a0"   # ■
    _COMP_CHECK_OFF = "\u25a1"  # □

    def _get_comparison_scenarios(self) -> list[str]:
        """Return list of checked scenario names for comparison."""
        result: list[str] = []
        for iid in self._comp_tree.get_children():
            values = self._comp_tree.item(iid, "values")
            if values and values[0] == self._COMP_CHECK_ON:
                result.append(values[1])
        return result

    def _populate_comparison_checkboxes(self) -> None:
        """Populate the comparison scenarios tree with current check state.

        Restores check state in this order:

        1. ``settings.comp_viewer_scenarios`` — the user's last-known ticks
           inside the viewer (saved on every click / space toggle).
        2. Otherwise fall back to ``_metadata.json`` (the last-run
           comparison's scenarios) so a freshly-opened project still
           reflects what was actually generated.
        """
        # Clear existing rows
        for iid in self._comp_tree.get_children():
            self._comp_tree.delete(iid)

        scenarios = self._scan_scenarios()
        if not scenarios:
            return

        checked_from_settings = [
            s for s in self._key_folders(list(self._settings.comp_viewer_scenarios)) if s in scenarios
        ]
        if checked_from_settings:
            checked_set: set[str] = set(checked_from_settings)
        else:
            import json
            meta_path = project_paths.parquet_comparison_dir(self._project_path) / "_metadata.json"
            checked_set = set()
            if meta_path.exists():
                try:
                    with open(meta_path, encoding="utf-8") as f:
                        checked_set = set(json.load(f).get("scenarios", []))
                except (json.JSONDecodeError, OSError):
                    pass

        for name in scenarios:
            glyph = self._COMP_CHECK_ON if name in checked_set else self._COMP_CHECK_OFF
            self._comp_tree.insert(
                "", "end", iid=name, values=(glyph, name),
            )

    def _save_comparison_check_state(self) -> None:
        """Persist the current viewer-comparison check state to settings.

        The settings object is shared with the main window (passed into
        the viewer's constructor), but the main window only persists on
        its own lifecycle events — we save here so the state survives a
        viewer crash or mode switch.
        """
        self._settings.comp_viewer_scenarios = self._folder_keys(self._get_comparison_scenarios())
        try:
            from flextool.gui.settings_io import save_project_settings
            save_project_settings(self._project_path, self._settings)
        except Exception:
            logger.warning("Could not persist comp_viewer_scenarios", exc_info=True)

    def _set_comp_check(self, name: str, checked: bool) -> None:
        """Flip the check glyph on one row."""
        if not self._comp_tree.exists(name):
            return
        glyph = self._COMP_CHECK_ON if checked else self._COMP_CHECK_OFF
        self._comp_tree.set(name, "check", glyph)

    def _on_comp_tree_toggled(self, _changed: list[str]) -> None:
        """CheckTreeController callback: filter-only replot after a toggle.

        Persisting the tick set + replotting is delegated to
        :meth:`_on_comp_check_state_changed` (which saves once).  We no
        longer regenerate the combined parquets from this path — that's
        the main-window button's job.
        """
        self._on_comp_check_state_changed()

    def _on_comp_tree_ctrl_a(self, _event: tk.Event) -> str:
        """Ctrl-A selects every row (does not alter check state)."""
        children = self._comp_tree.get_children()
        if children:
            self._comp_tree.selection_set(children)
            self._comp_tree.focus(children[0])
        return "break"

    def _on_comp_tree_reordered(self, new_order: list[str]) -> None:
        """Persist a new tree order (the rows shown take their new places; a folder not shown keeps its place,
        ``merge_order``) and refresh comparison figures."""
        saved = self._key_folders(list(self._settings.executed_scenario_order))
        parquet_dir = project_paths.parquet_dir(self._project_path)
        existing = {f for f in saved if (parquet_dir / f).is_dir()} | set(new_order)
        merged = merge_order(saved, list(new_order), existing)
        self._settings.executed_scenario_order = self._folder_keys(merged)
        self._schedule_settings_save()
        # Re-render so the figures reflect the new order. The comparison
        # combine itself doesn't need to re-run (data is unchanged); the
        # figure-side ordering is driven by ``_get_comparison_scenarios``.
        self._clear_live_plan()
        self._trigger_replot()

    def _on_comp_tree_alt_up(self, _event: tk.Event) -> str:
        sel = list(self._comp_tree.selection())
        if not sel:
            return "break"
        children = list(self._comp_tree.get_children())
        try:
            indices = sorted(children.index(iid) for iid in sel)
        except ValueError:
            return "break"
        if indices[0] == 0:
            return "break"
        for idx in indices:
            self._comp_tree.move(children[idx], "", idx - 1)
        self._on_comp_tree_reordered(list(self._comp_tree.get_children()))
        return "break"

    def _on_comp_tree_alt_down(self, _event: tk.Event) -> str:
        sel = list(self._comp_tree.selection())
        if not sel:
            return "break"
        children = list(self._comp_tree.get_children())
        try:
            indices = sorted(
                (children.index(iid) for iid in sel), reverse=True,
            )
        except ValueError:
            return "break"
        if indices[0] >= len(children) - 1:
            return "break"
        for idx in indices:
            self._comp_tree.move(children[idx], "", idx + 1)
        self._on_comp_tree_reordered(list(self._comp_tree.get_children()))
        return "break"

    def _on_comp_check_state_changed(self) -> None:
        """Handle a user-driven comparison check-state change.

        Contract: toggling a row in the viewer's Scenarios tree
        is purely a *current scenarios* filter — it never triggers a
        rebuild of the combined parquets and never widens or narrows the
        axis-bounds set (the latter is frozen by the axis manifest's
        scoping).  The figure simply hides or reveals the toggled
        scenario's lines/bars/area and the persisted state is saved so
        the next session reopens with the same ticks.
        """
        # Persist the new tick set.  ``_save_comparison_check_state``
        # writes it to ``settings.comp_viewer_scenarios``, which is now
        # exclusively the *current scenarios* record (the viewer
        # scenarios live in ``_metadata.json``).
        self._save_comparison_check_state()
        # The cached plan is keyed on the checked tuple; clear so the
        # next replot rebuilds against the filtered DataFrame.
        self._clear_live_plan()
        self._trigger_replot()

    def _regenerate_comparison(self, scenario_names: list[str]) -> None:
        """Update the comparison-mode metadata and refresh the viewer.

        The lazy plan-parquet union makes this a metadata-only operation
        instead of a multi-GB cross-scenario raw-data combine:

        1. Write ``output_parquet_comparison/_metadata.json`` with the
           viewer scenarios.
        2. Drop in-memory caches that depend on the viewer-scenarios
           set (figure cache, axis manifest, the unioned
           plan-parquet cache).
        3. Hand off to :meth:`_on_comparison_ready` to repopulate the
           comparison tree and the plot tree.

        The unit-of-work moves entirely to render time: when the user
        opens a plot, :meth:`_display_comparison_from_single` reads each
        viewer scenario's raw parquet, derives a comparison config from
        the single-mode rules + ``scenario_rule``, and renders.

        ``_comp_request_gen`` is still bumped so any in-flight async
        work from earlier rebuilds doesn't clobber the current state
        on completion — kept for forward-compatibility if async work
        is reintroduced here.
        """
        # Bump the generation counter — current state-change supersedes
        # any earlier in-flight async render that hasn't completed yet.
        self._comp_request_gen += 1
        gen = self._comp_request_gen

        self._plot_canvas.show_message("Updating comparison data...")

        try:
            self._write_comparison_metadata(list(scenario_names))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to write comparison metadata: %s", exc, exc_info=True,
            )
            self._on_comparison_failed(gen, exc)
            return

        self._on_comparison_ready(gen)

    def _write_comparison_metadata(self, scenario_names: list[str]) -> None:
        """Atomically write ``output_parquet_comparison/_metadata.json``.

        The metadata file is the canonical record of the viewer-scenarios
        set; downstream callers (axis manifest filtering, the dispatch
        metadata and the lazy plan-parquet union) read it to
        decide which per-scenario subdirs to consult.
        """
        import json
        import tempfile

        comp_dir = project_paths.parquet_comparison_dir(self._project_path)
        comp_dir.mkdir(parents=True, exist_ok=True)
        meta_path = comp_dir / "_metadata.json"
        payload = {"scenarios": list(scenario_names)}

        fd, tmp_name = tempfile.mkstemp(
            dir=str(comp_dir), prefix="_metadata_", suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with open(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            tmp_path.replace(meta_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _on_comparison_ready(self, gen: int) -> None:
        """Called on main thread when comparison parquets are ready.

        Drops the result if a newer state-change has been queued since
        this combine was submitted; otherwise refreshes caches, refreshes
        the comparison tree (to reflect the new viewer scenarios), and
        triggers a replot.
        """
        if gen != self._comp_request_gen:
            # A newer request has superseded this one; ignore the stale
            # result so the plot keeps the latest selection in flight.
            return
        self._comp_needs_regen = False
        self._scheduled_viewer_scenarios = None
        self._break_times_cache.clear()
        self._unit_ctx_cache.clear()
        self._clear_live_plan()
        self._current_availability = set()
        # Drop the unioned plan-parquet cache; the viewer
        # scenarios set just changed so the cached union no longer
        # matches.
        self._parquet_cache_key = ("", "")
        self._parquet_cache_df = None
        # The axis manifest is keyed on disk; ``_get_axis_manifest``
        # picks up file rewrites by mtime, but invalidating the cached
        # view here forces a fresh read on the next render.
        self._axis_manifest = None
        self._axis_manifest_mtime = 0.0
        # The viewer scenarios set just changed on disk — re-render the
        # comparison tree so its rows match ``_metadata.json`` again.
        if self._mode.get() == "comparison":
            self._populate_comparison_checkboxes()
        self._populate_plot_tree()
        # Try to display current selection
        self._trigger_replot()

    def _on_comparison_failed(self, gen: int, exc: BaseException) -> None:
        """Called on main thread when a comparison combine raised.

        Suppresses the error message if a newer request has superseded
        this one — the in-flight render shouldn't be clobbered by a
        stale failure.
        """
        if gen != self._comp_request_gen:
            return
        self._scheduled_viewer_scenarios = None
        self._plot_canvas.show_message(f"Comparison update failed:\n{exc}")
