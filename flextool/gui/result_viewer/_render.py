"""Rendering: the time range controls and their saved durations, colors and the plot settings template, the live
plan, building figures (async, placeholder), fitting to the plot area, replot and the network graph.

A mixin of :class:`flextool.gui.result_viewer.ResultViewer`.
"""
from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from typing import TYPE_CHECKING

from flextool import project_paths
from flextool.gui.network_graph import NetworkGraphUnavailable, build_network_figure
from flextool.gui.plot_config_reader import PlotEntry, PlotVariant
from flextool.gui.settings_io import save_project_settings
from flextool.plot_outputs.color_template import resolve_plot_settings_path
from flextool.sqlite_url import sqlite_url_string
from flextool.gui.result_viewer._helpers import (
    _DISPATCH_VIEWS, _is_dispatch_iid, _scenario_unit_context, logger,
)

if TYPE_CHECKING:
    from flextool.gui.data_models import PlotSettings


class RenderMixin:
    """The result viewer's figure rendering."""

    # ------------------------------------------------------------------
    # Time range controls
    # ------------------------------------------------------------------

    def _active_plot_settings(self) -> 'PlotSettings':  # type: ignore[name-defined]
        """Return the PlotSettings for the active mode (single vs comparison).

        ``dispatch`` and ``network`` modes also use the single settings as
        a sane fallback — they do not surface their own duration controls.
        """
        if self._mode.get() == "comparison":
            return self._settings.comparison_plot_settings
        return self._settings.single_plot_settings

    def _resolve_initial_duration(self, letter: str, data_length: int) -> int:
        """Compute the duration to show the FIRST time *letter* is viewed.

        Resolution order (short-circuits on the first match):

        1. If ``letter`` is already in ``settings.variant_durations`` →
           saved user intent wins, even on a fresh GUI session.
        2. Else if ``letter`` is in ``self._template_default_durations``:
              - value ``"all"`` → resolve to ``data_length`` (or 168 if
                ``data_length <= 0``);
              - integer value → use that integer.
           The resolved int is then persisted into
           ``settings.variant_durations[letter]`` and a settings save is
           triggered so the user's first sighting becomes the new baseline.
        3. Else fall back to 168, except for ``'w'`` which preserves the
           legacy "full timeline" behaviour when no template default exists.
        """
        plot_settings = self._active_plot_settings()
        saved = plot_settings.variant_durations
        if letter in saved:
            try:
                return int(saved[letter])
            except (TypeError, ValueError):
                pass

        template = self._template_default_durations
        if letter in template:
            tmpl_val = template[letter]
            if isinstance(tmpl_val, str) and tmpl_val.strip().lower() == "all":
                resolved = data_length if data_length > 0 else 168
            else:
                try:
                    resolved = int(tmpl_val)
                except (TypeError, ValueError):
                    resolved = 168
            saved[letter] = int(resolved)
            self._schedule_settings_save()
            return int(resolved)

        if letter == 'w':
            return data_length if data_length > 0 else 168
        return 168

    def _update_time_range(self, data_length: int) -> None:
        """Update the Start slider and Duration spinbox for *data_length* rows.

        Saves the current start under the previous variant letter and
        restores the values for the current variant letter. Durations are
        resolved against persisted settings (and template defaults on the
        first sighting); see :meth:`_resolve_initial_duration`.

        The spinbox value MAY be clamped down to ``data_length`` for
        display, but the persisted user intent in
        ``settings.variant_durations[letter]`` is *not* overwritten by
        that clamp — the ``_suppress_duration_save`` guard ensures the
        trace callback ignores the programmatic write.
        """
        self._updating_time_range = True
        plot_settings = self._active_plot_settings()
        try:
            # ── Save outgoing variant's start state ──
            prev = getattr(self, '_last_slider_variant', None)
            current = self._active_variant or 'h'
            if prev is not None and prev != current:
                self._variant_start_state[prev] = self._start_var.get()
                # Outgoing duration is already in plot_settings — last
                # user-driven write came through the trace handler and
                # was already persisted (or scheduled to be).

            # ── Restore or initialise incoming variant's slider state ──
            if current != prev:
                # Determine duration: settings → template → fallback.
                if current in plot_settings.variant_durations:
                    saved_dur = int(plot_settings.variant_durations[current])
                else:
                    saved_dur = self._resolve_initial_duration(current, data_length)
                # Determine start: session-local dict, default 0.
                saved_start = self._variant_start_state.get(current, 0)

                self._suppress_duration_save = True
                try:
                    self._duration_var.set(int(saved_dur))
                finally:
                    self._suppress_duration_save = False
                self._start_var.set(saved_start)
            self._last_slider_variant = current

            # The user's chosen duration is preserved as-is regardless
            # of how short the current scenario's data is — the renderer
            # simply leaves empty space on the right when data ends
            # before the chosen duration. This keeps the time axis
            # stable when the user toggles between scenarios with
            # different model horizons.
            self._duration_var.get()

            # Spinbox values include the standard steps (always; we no
            # longer trim to <= data_length so the user can dial up to
            # whatever they want).
            self._duration_spin.configure(
                values=tuple(self._duration_steps), state="normal",
            )

            # Start slider ranges over the full data_length so the user
            # can scroll through the actual data window.
            max_start = max(0, data_length - 1)
            self._start_scale.configure(to=max(max_start, 1))
            if max_start <= 0:
                self._start_var.set(0)
                self._start_scale.configure(state="disabled")
            else:
                self._start_scale.configure(state="normal")
                if self._start_var.get() > max_start:
                    self._start_var.set(max_start)
        finally:
            self._updating_time_range = False

    def _on_change_colors(self) -> None:
        """Open the non-modal colors/order picker; preview on each Apply.

        Always edits the PROJECT's ``plot_settings.yaml`` (seeding it from
        the bundled default if absent), never the bundled package file.
        The picker is NON-MODAL (usable alongside the viewer), so the
        recolor must run on each of its Apply / Save / Cancel actions
        rather than once after a modal close — it is wired in as the
        picker's ``on_apply`` callback (:meth:`_apply_color_settings`).
        """
        from flextool.gui.dialogs.plot_settings_picker import PlotSettingsPicker
        from flextool.gui.project_utils import seed_plot_settings

        # Edit the project copy; seed from the bundled default if missing.
        project_file = seed_plot_settings(self._project_path)

        PlotSettingsPicker(
            self, project_file, on_apply=self._apply_color_settings,
        )

    def _compute_scenario_live_plan(self, scenario, config, plot_name, break_times, result_key, config_name=None):
        """The plan of *scenario*'s result *result_key* computed in memory (no disk plan, or a recompute for the edited
        ``plot_settings.yaml``), with the scenario's units and the years its periods represent."""
        from flextool.plot_outputs.dimension_rules import uses_year_weights
        from flextool.plot_outputs.plan import compute_live_plan

        return compute_live_plan(
            self._load_table(scenario, result_key), config, plot_name, break_times,
            period_weights=self._load_period_weights([scenario]) if uses_year_weights(config) else None,
            color_path=resolve_plot_settings_path(self._project_path),
            result_key=result_key, config_name=config_name,
            unit_ctx=_scenario_unit_context(self, scenario),
        )

    def _reapply_template_to_plan(self, plan, scenario, config, plot_name, break_times, result_key, config_name=None):
        """Re-apply the current ``plot_settings.yaml`` to a loaded disk plan.

        Disk plot-plans are baked at solve time, so their colors/order
        reflect the template AS IT WAS THEN.  Without this, a color/order
        edit saved while viewing one scenario would not appear when the user
        navigates to another scenario (or back to the edited one), because
        each scenario loads its own stale disk plan.

        When the plan carries color hints, rebuild its color map + order in
        place (cheap — no parquet reload).  Legacy hintless plans whose
        config nonetheless asks for template coloring are recomputed from
        scratch so the edit is honored, and so is a plan whose entities the
        settings now list in another order (the order decides its subplots).
        Other plans that don't colour by template are returned untouched.
        """
        from flextool.plot_outputs.plan import plan_order_is_current, rebuild_plan_color_map

        color_path = resolve_plot_settings_path(self._project_path)
        if not plan_order_is_current(plan, color_path):
            return self._compute_scenario_live_plan(scenario, config, plot_name, break_times, result_key, config_name)
        if plan.shared_color_map and (
            plan.color_category is not None
            or plan.color_entity_class is not None
        ):
            try:
                rebuild_plan_color_map(plan, color_path=color_path)
                return plan
            except Exception:  # noqa: BLE001
                logger.warning(
                    "In-place recolor of disk plan failed; recomputing",
                    exc_info=True,
                )
        if config.color_category is not None or config.color_entity_class is not None:
            try:
                return self._compute_scenario_live_plan(
                    scenario, config, plot_name, break_times, result_key, config_name)
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Recompute of disk plan failed; using disk plan as-is",
                    exc_info=True,
                )
        return plan

    def _apply_color_settings(self) -> None:
        """Re-render the displayed plot from the edited ``plot_settings.yaml``.

        The color-template cache is cleared so the edited file is re-read, then
        the live plan's color map is rebuilt in place when it carries color
        hints, else the plan is recomputed from scratch.  Invoked on every
        picker Apply / Save / Cancel.
        """
        # Colors changed → the cached template and any colored figures are
        # stale.  Clear the template cache so the edited file is re-read.
        from flextool.plot_outputs.color_template import (
            _clear_cache,
            resolve_plot_settings_path,
        )
        from flextool.plot_outputs.plan import plan_order_is_current, rebuild_plan_color_map
        _clear_cache()

        # Dispatch plots don't use ``_live_plan``: they freeze their column
        # (stacking) order in a per-nodeGroup cache that reindexes every
        # render (``_display_*_dispatch``), so a freshly derived template
        # order would be overridden by the stale cached order — colors would
        # update on Apply but the ORDER would not, until the viewer is
        # reopened.  Drop the order/ylim caches (set together by
        # ``_stable_dispatch_axes``) so the next dispatch render
        # re-derives its order from the edited ``plot_settings.yaml``.
        self._dispatch_ylims.clear()
        self._dispatch_columns.clear()

        # True in-place recolor/reorder: when a plan is already cached AND
        # it carries color hints (``color_category`` / ``color_entity_class``),
        # rebuild ONLY its shared_color_map (new colors + new file order)
        # from the edited template via those hints — no parquet reload, no
        # dimension-rule / layout / data recompute.  Prefetched
        # figures hold the OLD colors so they must be dropped (but the live
        # plan is preserved).
        #
        # A plan WITHOUT color hints cannot be recolored in place: that path
        # is hit by a legacy DISK plan written before plans carried the hints
        # (they deserialize as ``None``), whose baked color map AND an
        # in-place rebuild both silently ignore the edited ``entities`` /
        # ``categories`` template and revert to palette colors.  For those —
        # and when nothing is rendered yet — force a from-scratch recompute
        # against the freshly read template (bypassing the stale disk plan).
        # So does a plan whose entities the edit lists in another order: the
        # order decides its subplots and the lines of a split subplot.
        plan = self._live_plan
        can_rebuild_in_place = (
            plan is not None
            and plan.shared_color_map
            and (
                plan.color_category is not None
                or plan.color_entity_class is not None
            )
            and plan_order_is_current(plan, resolve_plot_settings_path(self._project_path))
        )
        if can_rebuild_in_place:
            try:
                rebuild_plan_color_map(
                    plan,
                    color_path=resolve_plot_settings_path(self._project_path),
                )
            except Exception:  # noqa: BLE001
                logger.warning(
                    "In-place color rebuild failed; recomputing plan",
                    exc_info=True,
                )
                self._force_plan_recompute = True
                self._clear_live_plan()
                self._trigger_replot()
                return
            self._trigger_replot()
        else:
            # No usable hints (legacy disk plan / no live plan) → recompute
            # from scratch so the edited template is actually honored.
            self._force_plan_recompute = True
            self._clear_live_plan()
            self._trigger_replot()

    def _on_time_range_changed(self, *_args) -> None:
        """Handle Start or Duration change.

        Persists the *unclamped* user intent into
        ``settings.variant_durations`` and triggers a debounced settings
        save (500 ms). Programmatic clamps inside ``_update_time_range``
        bypass this path via ``_suppress_duration_save``.
        """
        if self._updating_time_range:
            return
        try:  # an emptied box (typing a new number) or 0 steps: keep the plot until the window is readable again
            readable = int(self._start_var.get()) >= 0 and int(self._duration_var.get()) > 0
        except (tk.TclError, ValueError):
            readable = False
        if not readable:
            return
        if not self._suppress_duration_save:
            letter = self._active_variant or self._last_slider_variant
            if letter:
                try:
                    intent = int(self._duration_var.get())
                except tk.TclError:
                    intent = None
                if intent is not None and intent > 0:
                    plot_settings = self._active_plot_settings()
                    plot_settings.variant_durations[letter] = intent
                    self._schedule_settings_save()
        # The ramp frequency view shows every period whatever the window: it keeps its page.
        if not (self._mode.get() == "dispatch" and self._dispatch_view_name() == _DISPATCH_VIEWS[2]):
            self._file_index = 0
        self._trigger_replot()

    def _schedule_settings_save(self, delay_ms: int = 500) -> None:
        """Debounced ``save_project_settings`` — coalesce keystroke bursts.

        Cancels any previously scheduled save and schedules a new one
        ``delay_ms`` from now. Saves run on the Tk main thread.
        """
        if self._duration_save_after_id is not None:
            try:
                self.after_cancel(self._duration_save_after_id)
            except (tk.TclError, ValueError):
                pass
            self._duration_save_after_id = None
        try:
            self._duration_save_after_id = self.after(
                delay_ms, self._flush_settings_save,
            )
        except tk.TclError:
            # Window may already be destroyed — fall back to immediate save.
            self._flush_settings_save()

    def _flush_settings_save(self) -> None:
        """Persist project settings now and clear the pending after() id."""
        self._duration_save_after_id = None
        try:
            save_project_settings(self._project_path, self._settings)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to persist variant durations", exc_info=True)

    # ------------------------------------------------------------------
    # Live plan
    # ------------------------------------------------------------------

    def _clear_live_plan(self) -> None:
        """Forget the live plan (structural changes: entry, variant, scenario, recolour from scratch); a slider
        change keeps it (it is slider-independent)."""
        self._live_plan = None
        self._live_plan_key = ("", "", "")

    def _display_from_parquet(self, scenario: str, entry: PlotEntry, variant: PlotVariant) -> None:
        """Build PlotConfig, render Figure, display it.

        The figure is built from a PlotPlan: the live plan, else the saved plan, else one computed from the parquet
        (:func:`compute_live_plan`), on a background thread, displayed on completion.  A plan that cannot be built
        shows the error (with the traceback in the log); a plan without data shows "No plottable data".
        """
        # 1. Config (cached) — synchronous, fast.  The result table is read only when its plan has to be computed.
        if not self._result_path(scenario, variant.result_key).is_file():
            self._plot_canvas.show_message(f"No data: {variant.result_key}.parquet")
            return

        config = self._load_plot_config(variant.result_key, variant.sub_config)
        if config is None:
            self._plot_canvas.show_message(f"No config for {variant.result_key}")
            return

        break_times = self._load_break_times(scenario)
        plot_name = config.plot_name or variant.full_name

        # 1b. Try live plan (cached in memory) or disk plan for instant rendering.
        #     The plan caches dimension rules, layout, and colors; only the
        #     time slice and matplotlib rendering run on each slider change.
        try:
            from flextool.plot_outputs.plan import load_plot_plan
            plan_key = (scenario, variant.result_key, variant.sub_config)
            # A pending color edit may demand a from-scratch recompute that
            # bypasses any cached/disk plan (see _force_plan_recompute).
            force_recompute = self._force_plan_recompute
            self._force_plan_recompute = False
            if (
                not force_recompute
                and self._live_plan_key == plan_key
                and self._live_plan is not None
            ):
                plan = self._live_plan
            else:
                # Try the pre-computed DISK plan first (instant), then
                # compute on-the-fly.  On a forced recompute we skip the
                # disk plan entirely: a legacy disk plan carries no color
                # hints, so its baked colors AND an in-place rebuild both
                # ignore the freshly edited template — only a recompute
                # against the new template honors the edit.
                plan = None
                if not force_recompute:
                    plan_dir = (
                        project_paths.parquet_dir(self._project_path) / scenario
                        / "plot_plans"
                    )
                    plan = load_plot_plan(
                        plan_dir, variant.result_key, variant.sub_config,
                    )
                    if plan is not None:
                        # Disk plans are baked at solve time, so they carry
                        # whatever colors/order plot_settings.yaml had THEN.
                        # Re-apply the CURRENT template so an edit saved while
                        # viewing one scenario shows on every scenario (and
                        # when navigating back), not just the edited one.
                        plan = self._reapply_template_to_plan(
                            plan, scenario, config, plot_name, break_times, variant.result_key,
                            variant.sub_config)
                if plan is None:
                    plan = self._compute_scenario_live_plan(
                        scenario, config, plot_name, break_times, variant.result_key,
                            variant.sub_config)
                self._live_plan = plan
                self._live_plan_key = plan_key

            if plan is not None:
                # Apply cross-scenario axis override every render (cheap
                # dict lookup).  This handles the case where the manifest
                # finished loading AFTER the plan was cached as well as
                # the normal freshly-loaded plan.
                self._apply_axis_manifest(
                    plan, variant.result_key, variant.sub_config,
                )
                # The slider range is the plan's own rows (aggregated / weekly plots have fewer)
                self._update_time_range(plan.n_rows)
                start = self._start_var.get()
                duration = self._duration_var.get()
                plot_rows = (start, start + duration)
                paged, area = self._fit_plan(plan)
                self._update_file_nav()
                # build_figure_from_plan can be slow for plots with many
                # bars / ticks (matplotlib does the heavy lifting). Run it
                # on the background executor and display when ready so the
                # UI thread stays responsive.
                self._render_gen += 1
                gen = self._render_gen
                self._schedule_placeholder(gen, f"Rendering {variant.full_name}…")
                self._executor.submit(
                    self._build_figure_from_plan_async,
                    gen, paged, self._file_index, plot_rows, variant, area,
                )
                return
        except Exception as exc:
            logger.error("Plot %s: the plot could not be built", variant.result_key, exc_info=True)
            message = f"Plot error: {exc}"
        else:
            message = f"No plottable data for {variant.full_name}"
        self._render_gen += 1           # an earlier build still running must not replace the message
        self._cancel_placeholder()
        self._file_count = 1
        self._file_index = 0
        self._update_file_nav()
        self._plot_canvas.show_message(message)

    def _build_figure_from_plan_async(
        self, generation: int, plan, file_index, plot_rows, variant, area=None,
    ) -> None:
        """Run plan-based figure building on the background executor.

        The plan path is "instant" for most plots, but bar plots
        with hundreds of items per file (matplotlib's barh + per-tick
        formatter loop) can take tens of seconds — long enough for the
        UI to freeze if we run it on the Tk main thread.
        """
        from flextool.plot_outputs.plan import build_figure_from_plan
        t0 = time.perf_counter()
        try:
            fig = build_figure_from_plan(plan, file_index, plot_rows, area)
        except Exception as exc:
            logger.error("Plot %s: the plot could not be built", variant.result_key, exc_info=True)
            self._post_to_main(self._on_figure_error, generation, str(exc))
            return
        t1 = time.perf_counter()
        logger.info(
            "Plot %s: from plan build=%.0fms [file %d/%d, bg thread]",
            variant.result_key, (t1 - t0) * 1000,
            file_index, plan.total_file_count,
        )
        self._post_to_main(self._on_plan_figure_ready, generation, fig, variant)

    def _on_plan_figure_ready(self, generation: int, fig, variant) -> None:
        """Main-thread display callback for a plan-path build."""
        if generation != self._render_gen:
            return  # stale — user moved on
        self._cancel_placeholder()
        if fig is not None:
            self._plot_canvas.display_figure(fig)
        else:
            self._plot_canvas.show_message(f"No plottable data for {variant.full_name}")

    def _on_figure_error(self, generation: int, error_msg: str) -> None:
        """Main-thread callback: show the error (logged with its traceback by the build) if still current."""
        if generation != self._render_gen:
            return
        self._cancel_placeholder()
        self._plot_canvas.show_message(f"Plot error: {error_msg}")

    # ── Deferred "Rendering…" placeholder ────────────────────────────────
    # Showing the placeholder text immediately on every plot switch wipes the
    # current figure, which makes flipping back and forth to spot differences
    # jarring. Instead we keep the previous figure up and only fall back to
    # text if the new render hasn't arrived within this delay.
    _PLACEHOLDER_DELAY_MS = 300

    def _schedule_placeholder(self, generation: int, text: str) -> None:
        """Show *text* on the canvas, but only after _PLACEHOLDER_DELAY_MS.

        Cancels any previously scheduled placeholder first. The fire is gated
        on *generation* so a stale timer never overwrites a newer render.
        """
        self._cancel_placeholder()

        def _fire() -> None:
            self._placeholder_after_id = None
            if generation != self._render_gen:
                return
            try:
                self._plot_canvas.show_message(text)
            except tk.TclError:
                pass  # viewer closed mid-flight

        self._placeholder_after_id = self.after(self._PLACEHOLDER_DELAY_MS, _fire)

    def _cancel_placeholder(self) -> None:
        """Cancel a pending deferred placeholder, if any."""
        if self._placeholder_after_id is not None:
            try:
                self.after_cancel(self._placeholder_after_id)
            except (tk.TclError, ValueError):
                pass
            self._placeholder_after_id = None

    def _supersede_render(self) -> None:
        """A new display starts: a figure still being built on the executor, and its pending placeholder, must not
        replace what this display shows (each display path calls this first)."""
        self._render_gen += 1
        self._cancel_placeholder()

    def _post_to_main(self, fn, *args) -> None:
        """Run ``fn(*args)`` on the Tk thread (from the executor's threads): the viewer's master is the main
        window, whose queue is the only thread-safe way in (``MainWindow.post_to_main``)."""
        self.master.post_to_main(fn, *args)

    def _fit_plan(self, plan) -> tuple:
        """``(paged plan, area)``: *plan* paged to the plot area (fit_area.page_to_area) and the area's ``(width,
        height)`` in inches to draw its pages in.  Sets the file navigation's page count and remembers what fits
        (:attr:`_fit_state`)."""
        from flextool.plot_outputs.fit_area import fit_to_area, page_to_area

        area = self._plot_canvas.available_size_in() or (None, None)
        paged = page_to_area(plan, *area)
        self._file_count = paged.total_file_count
        self._file_index = min(self._file_index, max(0, self._file_count - 1))
        self._fit_state = (plan, paged, self._file_index, fit_to_area(paged, self._file_index, *area))
        return paged, area

    def _on_plot_size_changed(self) -> None:
        """Replot when the plot area's new size fits a different figure: other pages, subplot columns, drawing
        width or free vertical length (the configured sizes are maximums).  A new paging keeps the first subplot
        of the page on screen."""
        from flextool.plot_outputs.fit_area import fit_to_area, page_holding, page_to_area
        from flextool.scenario_comparison.dispatch_plots import step_plot_layout
        from flextool.scenario_comparison.ramp_plots import ramp_histogram_pages, ramp_histogram_size

        if self._fit_state is None:
            return
        mode = self._mode.get()
        size = self._plot_canvas.available_size_in()
        area = size or (None, None)
        if self._fit_state[0] == "step":
            _, configured, layout = self._fit_state
            if mode == "dispatch" and step_plot_layout(area, *configured) != layout:
                self._trigger_replot()
            return
        if self._fit_state[0] == "histogram":
            _, n_periods, pages, page, fig_size = self._fit_state
            if mode != "dispatch" or page != self._file_index:
                return
            new_pages = ramp_histogram_pages(n_periods, area[1])
            new_page = next(i for i, periods in enumerate(new_pages) if pages[page][0] in periods)
            if new_pages != pages or ramp_histogram_size(len(new_pages[new_page]), area) != fig_size:
                self._file_index = new_page
                self._trigger_replot()
            return
        if mode not in ("single", "comparison"):
            return
        plan, paged, page, fit = self._fit_state
        if plan is not self._live_plan or page != self._file_index:
            return
        new_paged = page_to_area(plan, *area)
        new_page = page_holding(new_paged, paged.file_batches[page][0]) if paged.file_batches[page] else page
        if new_paged.file_batches != paged.file_batches or fit_to_area(new_paged, new_page, *area) != fit:
            self._file_index = new_page
            self._trigger_replot()

    def _trigger_replot(self) -> None:
        """Called when scenario, entry, or variant changes."""
        self._supersede_render()
        self._fit_state = None
        scenarios = self._get_selected_scenarios()
        if not scenarios:
            self._plot_canvas.show_message("No scenario selected")
            return

        mode = self._mode.get()

        # Dispatch mode is handled directly by _on_tree_selected
        if mode == "dispatch":
            selection = self._plot_tree.selection()
            # Prefer the live tree selection, but fall back to the
            # last-rendered dispatch iid when the tree has no (plotting)
            # selection — otherwise a live colors/order edit (whose refresh
            # routes through here) would silently no-op and the dispatch plot
            # would not update.  Guard that the iid still exists in the tree.
            if selection and _is_dispatch_iid(selection[0]):
                iid = selection[0]
            else:
                iid = self._last_dispatch_iid
            if iid and self._plot_tree.exists(iid) and _is_dispatch_iid(iid):
                self._display_dispatch_iid(scenarios[0], iid)
            return

        selection = self._plot_tree.selection()
        if not selection or not selection[0].startswith("entry_"):
            self._plot_canvas.show_message("No plot selected")
            return

        entry = self._tree_entry_map.get(selection[0])
        if not entry:
            return

        variant = self._get_active_variant(entry)
        if not variant:
            self._plot_canvas.show_message("No variant selected")
            return

        if mode == "single":
            self._display_from_parquet(scenarios[0], entry, variant)
        elif mode == "comparison":
            self._display_comparison(entry, variant)

    # ------------------------------------------------------------------
    # Network rendering
    # ------------------------------------------------------------------

    def _render_network(self) -> None:
        """Render the network graph for the selected scenario."""
        self._supersede_render()
        scenarios = self._get_selected_scenarios()
        if not scenarios:
            self._plot_canvas.show_message("Select a scenario to display the network graph")
            return

        scenario = scenarios[0]
        db_path = self._scenario_db_map.get(scenario)
        if not db_path:
            self._plot_canvas.show_message(
                f"No database found for scenario '{scenario}'"
            )
            return

        try:
            fig = build_network_figure(sqlite_url_string(db_path), Path(db_path).name)
        except NetworkGraphUnavailable as why:
            self._plot_canvas.show_message(str(why))
            return

        self._plot_canvas.display_figure(fig)
