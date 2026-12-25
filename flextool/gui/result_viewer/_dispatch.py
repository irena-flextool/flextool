"""Dispatch mode: the dispatch tree, its data and metadata, the dispatch views, the ramp views, node and nodeGroup
dispatch plots.

A mixin of :class:`flextool.gui.result_viewer.ResultViewer`.
"""
from __future__ import annotations

import os

import pandas as pd

from flextool import project_paths
from flextool.lean_parquet import read_lean_parquet
from flextool.plot_outputs.color_template import resolve_plot_settings_path
from flextool.plot_outputs.format_helpers import TIMELINE_BREAKS_FILE
from flextool.scenario_comparison.data_models import DispatchMappings, TimeSeriesResults
from flextool.scenario_comparison.db_reader import (
    build_scenario_folders_from_dir,
    collect_parquet_files,
    combine_parquet_files,
)
from flextool.scenario_comparison.dispatch_data import (
    available_dispatch_nodes,
    build_dispatch_tree,
    prepare_dispatch_data,
    prepare_node_dispatch_data,
)
from flextool.scenario_comparison.dispatch_mappings import load_dispatch_mappings
from flextool.scenario_comparison.dispatch_plots import _build_dispatch_figure
from flextool.plot_outputs.unit_labels import dispatch_ylabel
from flextool.gui.result_viewer._helpers import (
    _DISPATCH_GROUP_PREFIX,
    _DISPATCH_NODE_PREFIX,
    _DISPATCH_UNGROUPED_LABEL,
    _DISPATCH_VIEWS,
    NO_DISPATCH_GROUP,
    _is_dispatch_iid,
    _scenario_unit_context,
    logger,
)

#: The most dispatch frames the window keeps (one per scenario folder, node or nodeGroup and order of the plot settings).
_DISPATCH_FRAMES_KEPT = 16


def show_dispatch_or_error(viewer, display, scenario: str, entity: str) -> None:
    """Show the dispatch of *entity* with *display* (the viewer's ``_display_dispatch`` or
    ``_display_node_dispatch``); an error in preparing or drawing it is shown in the plot area and logged with its
    traceback, as a plot's error is, never an empty plot."""
    try:
        display(scenario, entity)
    except Exception as exc:  # noqa: BLE001 - any failure is the plot's error, shown to the user
        logger.error("Dispatch of %s (%s): the plot could not be built", entity, scenario, exc_info=True)
        viewer._plot_canvas.show_message(f"Plot error: {exc}")

class DispatchMixin:
    """The result viewer's dispatch mode."""

    # ------------------------------------------------------------------
    # Dispatch mode
    # ------------------------------------------------------------------

    def _populate_dispatch_tree(self) -> None:
        """Populate the tree with a hierarchical dispatch view.

        Each dispatchable nodeGroup is a parent (``dispatch_<ng>`` iid,
        renders the aggregate group dispatch).  Its member nodes (from
        ``group_node.parquet``, restricted to nodes that have dispatch
        data) are children (``dispatchnode_<node>`` iid, renders an
        individual node dispatch).  A node in several displayed groups
        appears under each.  A catch-all parent "Ungrouped nodes" holds
        every available dispatch node that belongs to no displayed
        nodeGroup.
        """
        # What was shown last (a nodeGroup, or a node under one): selected again when this tree has it.
        keep = self._last_dispatch_target()
        # Clear existing tree and entry map
        for item in self._plot_tree.get_children():
            self._plot_tree.delete(item)
        self._tree_entry_map.clear()
        self._dispatch_node_iids.clear()

        scenarios = self._get_selected_scenarios()
        if not scenarios:
            return

        scenario = scenarios[0]
        parquet_dir = project_paths.parquet_dir(self._project_path) / scenario
        if not parquet_dir.is_dir():
            return

        # Load dispatch groups (groups flagged for dispatch table output).
        # The model's nodeGroupDispatch set is the source of truth; the
        # similarly-named nodeGroupIndicators is for summary indicators
        # and a project may flag either independently.
        dispatch_groups_path = parquet_dir / "nodeGroupDispatch.parquet"
        if not dispatch_groups_path.exists():
            return

        df = read_lean_parquet(dispatch_groups_path)
        if df.empty:
            return

        group_col = 'group' if 'group' in df.columns else 'nodeGroupDispatch'
        flagged_groups = set(df[group_col].unique())

        # group_node.parquet gives nodeGroup→node membership.  Keep only
        # groups that actually have node members.
        gn_df: pd.DataFrame | None = None
        group_node_path = parquet_dir / "group_node.parquet"
        if group_node_path.exists():
            loaded = read_lean_parquet(group_node_path)
            if not loaded.empty and 'group' in loaded.columns:
                gn_df = loaded
                groups_with_nodes = set(loaded['group'].unique())
                flagged_groups &= groups_with_nodes

        node_groups = sorted(flagged_groups)

        # Discover all nodes with dispatch data (the same universe
        # ``prepare_node_dispatch_data`` operates on) so "Ungrouped nodes"
        # can be computed.  Loading the dispatch results here is cheap and
        # idempotent (cached on ``self._dispatch_scenario``).
        available_nodes: list[str] = []
        if self._load_dispatch_data(scenario) and self._dispatch_results is not None:
            available_nodes = available_dispatch_nodes(self._dispatch_results)

        tree = build_dispatch_tree(
            gn_df, node_groups, available_nodes,
            ungrouped_label=_DISPATCH_UNGROUPED_LABEL,
        )

        first_iid: str | None = None
        kept_iid: str | None = None
        for parent_idx, (parent_label, child_nodes) in enumerate(tree):
            parent_iid = f"{_DISPATCH_GROUP_PREFIX}{parent_label}"
            self._plot_tree.insert(
                "", "end", iid=parent_iid, text=parent_label, open=False,
            )
            if first_iid is None:
                first_iid = parent_iid
            for child_idx, node in enumerate(child_nodes):
                # Treeview iids are global, but a node can appear under
                # several groups — so qualify the child iid by its position
                # to keep it unique, and map it back to the node name.
                child_iid = (
                    f"{_DISPATCH_NODE_PREFIX}{parent_idx}_{child_idx}_{node}"
                )
                self._dispatch_node_iids[child_iid] = node
                self._plot_tree.insert(
                    parent_iid, "end", iid=child_iid, text=node,
                )
                if keep == (parent_label, node):
                    kept_iid = child_iid
            if keep == (parent_label, None):
                kept_iid = parent_iid

        # Select what was shown last when this scenario has it, else the first item (a nodeGroup parent — or the
        # "Ungrouped nodes" parent when no nodeGroups are flagged).
        selected = kept_iid or first_iid
        if selected is not None:
            self._plot_tree.selection_set(selected)
            self._plot_tree.see(selected)

    def _last_dispatch_target(self) -> tuple[str, str | None] | None:
        """``(nodeGroup label, node or None)`` of the dispatch item rendered last while it is still in the tree
        (a node's iid is positional, so the pair finds it again in another scenario's tree); ``None`` otherwise."""
        iid = self._last_dispatch_iid
        if not iid or not self._plot_tree.exists(iid):
            return None
        if iid.startswith(_DISPATCH_NODE_PREFIX):
            node = self._dispatch_node_iids.get(iid)
            parent = self._plot_tree.parent(iid)
            if node is None or not parent.startswith(_DISPATCH_GROUP_PREFIX):
                return None
            return parent[len(_DISPATCH_GROUP_PREFIX):], node
        if iid.startswith(_DISPATCH_GROUP_PREFIX):
            return iid[len(_DISPATCH_GROUP_PREFIX):], None
        return None

    def _results_stamp(self, scenario: str) -> dict[str, tuple[int, int]]:
        """Which results the folder *scenario* holds: the time and size of each of its parquet files."""
        folder = project_paths.parquet_dir(self._project_path) / scenario
        try:
            with os.scandir(folder) as entries:
                files = [(e.name, e.stat()) for e in entries if e.name.endswith(".parquet")]
        except OSError:                         # a file went while the folder was read: a run replaces them
            return {}
        return {name: (stat.st_mtime_ns, stat.st_size) for name, stat in sorted(files)}

    def _load_dispatch_data(self, scenario: str) -> bool:
        """Load dispatch data for a scenario, again when its files have changed.  Returns True if successful."""
        stamp, loaded = self._results_stamp(scenario), self._dispatch_stamps.get(scenario)
        if self._dispatch_scenario == scenario and self._dispatch_mappings is not None:
            # The timeline breaks are the last file a run writes: without them it is still replacing the files.
            replacing = not stamp or (TIMELINE_BREAKS_FILE in loaded and TIMELINE_BREAKS_FILE not in stamp)
            if stamp == loaded or replacing:
                return True
        if stamp != loaded:
            self._forget_dispatch_of(scenario)

        parquet_dir = project_paths.parquet_dir(self._project_path) / scenario
        if not parquet_dir.is_dir():
            return False

        # Load dispatch mappings
        raw_mappings = load_dispatch_mappings(parquet_dir)

        # Build DispatchMappings with scenario in index.  Always tag by the
        # folder identity, overwriting any model-scenario tag baked in at
        # write time, so the folder name is the single dispatch identity
        # (matches combine_parquet_files, which re-tags the results the same
        # way).
        mapping_fields: dict[str, pd.DataFrame | None] = {}
        for key, df in raw_mappings.items():
            if df is not None and not df.empty:
                df_copy = df.copy()
                df_copy['scenario'] = scenario
                df_copy = df_copy.set_index('scenario')
                mapping_fields[key] = df_copy
            else:
                mapping_fields[key] = df
        # Data and mappings are now both tagged by the folder identity (``_dispatch_scenario``), which slices them.
        self._dispatch_mappings = DispatchMappings(**mapping_fields)

        # Load TimeSeriesResults
        scenario_folders = build_scenario_folders_from_dir(
            project_paths.parquet_dir(self._project_path), [scenario]
        )
        files_by_name = collect_parquet_files(scenario_folders, output_subdir="")
        combined = combine_parquet_files(files_by_name, num_scenarios=1)
        self._dispatch_results = TimeSeriesResults.from_dict(combined)

        self._dispatch_scenario = scenario
        if stamp != loaded:
            self._dispatch_stamps[scenario] = stamp
        return True

    def _forget_dispatch_of(self, scenario: str) -> None:
        """Drop what was kept of the earlier results of the folder *scenario*, also by the plots of the other modes."""
        for cache in (self._break_times_cache, self._unit_ctx_cache):
            cache.pop(scenario, None)
        if scenario not in self._dispatch_stamps:
            return                                      # its dispatch was not shown yet
        for cache in (self._dispatch_frames, self._dispatch_ylims):
            for key in [key for key in cache if key[0] == scenario]:
                del cache[key]
        self._dispatch_columns.clear()

    def _dispatch_frame(self, kind: str, entity: str, config_order: list[str], special_order: list[str]) -> tuple:
        """``(dispatch frame, inflow)`` of the node or nodeGroup *entity* (*kind* ``"node"`` / ``"group"``) in the loaded
        scenario, stacked in the order of the plot settings.  The frames shown last are kept, at most
        :data:`_DISPATCH_FRAMES_KEPT`, so that moving the time window or going back to an item does not prepare them
        again; another order is another frame, and frames of earlier results are gone (:meth:`_load_dispatch_data`).  The
        caller must not change them."""
        scenario = self._dispatch_scenario
        key = (scenario, kind, entity, tuple(config_order), tuple(special_order))
        if key in self._dispatch_frames:
            self._dispatch_frames.move_to_end(key)
            return self._dispatch_frames[key]
        if kind == "node":
            made = prepare_node_dispatch_data(self._dispatch_results, scenario, entity, config_order=config_order,
                                              special_order=special_order)
        else:
            made = prepare_dispatch_data(self._dispatch_results, self._dispatch_mappings, scenario, entity,
                                         config_order=config_order, special_order=special_order)
        self._dispatch_frames[key] = made
        if len(self._dispatch_frames) > _DISPATCH_FRAMES_KEPT:
            self._dispatch_frames.popitem(last=False)
        return made

    def _render_first_dispatch_figure(self) -> None:
        """Render the first dispatch nodeGroup for the selected scenario.

        Called after ``_populate_dispatch_tree`` to guarantee a figure
        appears on mode entry, since the virtual ``<<TreeviewSelect>>``
        event from programmatic selection isn't always delivered before
        the layout settles.
        """
        scenarios = self._get_selected_scenarios()
        selection = self._plot_tree.selection()
        if scenarios and selection and _is_dispatch_iid(selection[0]):
            self._display_dispatch_iid(scenarios[0], selection[0])
            return
        # Nothing to draw: a message, one page, and no figure of an earlier scenario or node group in a build.
        self._supersede_render()
        self._file_index = 0
        self._file_count = 1
        self._update_file_nav()
        self._plot_canvas.show_message(NO_DISPATCH_GROUP if scenarios else "Select a scenario to view dispatch")

    def _display_dispatch_iid(self, scenario: str, iid: str) -> None:
        """Route a dispatch-tree iid to the right renderer.

        ``dispatchnode_<node>`` → individual node dispatch;
        ``dispatch_<ng>`` → aggregate nodeGroup dispatch.  The node prefix
        is checked first because it also starts with ``dispatch_``.  The
        "Ungrouped nodes" parent is a pure container with no plot of its
        own, so selecting it shows a hint.
        """
        self._supersede_render()
        # One page unless the ramp frequency view pages its periods (it starts from the page shown).
        page = self._file_index
        self._file_count = 1
        self._file_index = 0
        self._update_file_nav()
        if iid.startswith(_DISPATCH_NODE_PREFIX):
            node = self._dispatch_node_iids.get(iid)
            if node is not None:
                self._last_dispatch_iid = iid
                view = self._offer_dispatch_views(scenario, "node", node)
                if view == _DISPATCH_VIEWS[0]:
                    show_dispatch_or_error(self, self._display_node_dispatch, scenario, node)
                else:
                    self._display_ramp(scenario, "node", node, view, page)
            return
        if iid.startswith(_DISPATCH_GROUP_PREFIX):
            label = iid[len(_DISPATCH_GROUP_PREFIX):]
            if label == _DISPATCH_UNGROUPED_LABEL:
                self._plot_canvas.show_message(
                    "Select a node under “Ungrouped nodes” to view "
                    "its dispatch"
                )
                return
            self._last_dispatch_iid = iid
            view = self._offer_dispatch_views(scenario, "group", label)
            if view == _DISPATCH_VIEWS[0]:
                show_dispatch_or_error(self, self._display_dispatch, scenario, label)
            else:
                self._display_ramp(scenario, "group", label, view, page)

    def _dispatch_view_name(self) -> str:
        """The view the user chose for the dispatch-tree items (one of ``_DISPATCH_VIEWS``; Dispatch by default).
        It is kept while an item without the ramp views shows its dispatch (:meth:`_offer_dispatch_views`)."""
        view = getattr(self, "_dispatch_view_choice", None)
        if view is None:
            var = getattr(self, "_dispatch_view", None)
            view = var.get() if var is not None else _DISPATCH_VIEWS[0]
        return view if view in _DISPATCH_VIEWS else _DISPATCH_VIEWS[0]

    def _offer_dispatch_views(self, scenario: str, kind: str, entity: str) -> str:
        """Offer the views the node / nodeGroup *entity* has and return the one to show.

        An entity the scenario's envelope table leaves out (a storage node, a node without a balance) has no
        ramp views: the selector offers only Dispatch and shows it, and the user's choice
        (:meth:`_dispatch_view_name`) comes back on the next item that has them.  Results without the table
        (written before the ramp envelope existed) keep every view, and the ramp views say to run again."""
        choice = self._dispatch_view_name()
        views = _DISPATCH_VIEWS
        if self._ramp_envelope_status(scenario, kind, entity) == "no_entity":
            views = _DISPATCH_VIEWS[:1]
        shown = choice if choice in views else views[0]
        combo = getattr(self, "_dispatch_view_combo", None)
        if combo is not None:
            combo.configure(values=views)
        var = getattr(self, "_dispatch_view", None)
        if var is not None and var.get() != shown:
            # The choice is kept apart, so setting the variable does not lose it.
            self._dispatch_view_choice = choice
            var.set(shown)
        return shown

    def _ramp_envelope_status(self, scenario: str, kind: str, entity: str) -> str:
        """``"ok"`` (the scenario has an envelope for *entity*), ``"no_table"`` (the folder has no envelope
        table: results written before it existed) or ``"no_entity"`` (the table leaves the entity out: a storage
        node or a node without a balance).  ``"no_table"`` too when the dispatch data does not load."""
        from flextool.scenario_comparison.ramp_plots import entity_columns, entity_kind_table, scenario_frame

        if not self._load_dispatch_data(scenario):
            return "no_table"
        frame = scenario_frame(self._dispatch_results, entity_kind_table(kind), self._dispatch_scenario)
        if frame is None:
            return "no_table"
        return "ok" if entity_columns(frame, entity) is not None else "no_entity"

    def _on_dispatch_view_changed(self, _event=None) -> None:
        """Show the selected dispatch-tree item in the newly chosen view."""
        var = getattr(self, "_dispatch_view", None)
        if var is not None:
            self._dispatch_view_choice = var.get()
        self._file_index = 0
        scenarios = self._get_selected_scenarios()
        iid = self._last_dispatch_iid
        if scenarios and iid and self._plot_tree.exists(iid):
            self._display_dispatch_iid(scenarios[0], iid)

    def _display_ramp(self, scenario: str, kind: str, entity: str, view: str, page: int = 0) -> None:
        """Render the ramp envelope (over the Start / Duration window) or the ramp frequency (every period; its
        page *page* when the periods do not fit the plot area) of the node or nodeGroup *entity* (*kind*
        ``"node"`` / ``"group"``)."""
        from flextool.plot_outputs.color_template import load_color_template
        from flextool.scenario_comparison.ramp_plots import (
            build_ramp_envelope_figure,
            build_ramp_histogram_figure,
            entity_columns,
            entity_kind_table,
            histogram_data,
            ramp_band_colors,
            ramp_histogram_pages,
            ramp_histogram_size,
            ramp_rate_unit,
            scenario_frame,
            timestep_hours,
            transition_hours,
        )

        if not self._load_dispatch_data(scenario):
            self._plot_canvas.show_message(f"Could not load dispatch data for {scenario}")
            return
        results = self._dispatch_results
        tag = self._dispatch_scenario
        frame = scenario_frame(results, entity_kind_table(kind), tag)
        if frame is None:
            self._plot_canvas.show_message(
                f"No ramp envelope in {scenario}: the results were written before the ramp envelope existed. "
                "Run the scenario again."
            )
            return
        env = entity_columns(frame, entity)
        if env is None:
            what = "node" if kind == "node" else "nodeGroup"
            self._plot_canvas.show_message(
                f"{entity} has no ramp envelope: the envelope is for {what}s with a balance, and a storage node "
                "or a node without a balance has none."
            )
            return
        template = load_color_template(resolve_plot_settings_path(self._project_path))
        unit = ramp_rate_unit(_scenario_unit_context(self, scenario), **{kind: entity})
        area = self._plot_canvas.available_size_in()
        if view == _DISPATCH_VIEWS[1]:
            self._update_time_range(len(env))
            start = self._start_var.get()
            fig = build_ramp_envelope_figure(
                env, f"{entity} \u2014 {scenario}: ramp envelope", unit=unit,
                colors=ramp_band_colors(template), timeline=(start, start + self._duration_var.get()),
                break_times=self._load_break_times(scenario), area=area,
            )
            if fig is None:
                self._plot_canvas.show_message(f"No ramp data for {entity} in this window")
                return
            self._show_step_figure(fig, area)
        else:
            trans = transition_hours(results, tag, env.index)
            if trans.isna().all():
                self._plot_canvas.show_message(
                    f"No transition hours in {scenario}, so no ramp frequency: "
                    + ("the results were written before the transition hours existed. Run the scenario again."
                       if scenario_frame(results, "transition_hours_dt", tag) is None
                       else "no step of this folder has a single next step.")
                )
                return
            data = histogram_data({tag: env}, {tag: trans}, {tag: timestep_hours(results, tag, env.index)})
            if not data:
                self._plot_canvas.show_message(f"No ramp data for {entity}")
                return
            # The periods that do not fit the plot area's height are pages (File i/N).
            pages = ramp_histogram_pages(len(data), area[1] if area else None)
            self._file_count = len(pages)
            self._file_index = min(page, len(pages) - 1)
            self._update_file_nav()
            periods = pages[self._file_index]
            fig = build_ramp_histogram_figure(data, f"{entity} \u2014 {scenario}: ramp frequency", unit=unit,
                                              area=area, periods=periods)
            self._fit_state = ("histogram", len(data), pages, self._file_index,
                               ramp_histogram_size(len(periods), area))
            self._plot_canvas.display_figure(fig)

    def _show_step_figure(self, fig, area) -> None:
        """Display a dispatch or ramp-envelope figure (one page), remembering the layout that fits *area* (the plot
        area it was drawn for) so that a resize that changes it replots."""
        from flextool.scenario_comparison.dispatch_plots import step_plot_layout

        self._fit_state = ("step", fig.flextool_step_size, step_plot_layout(area, *fig.flextool_step_size))
        self._file_count = 1
        self._file_index = 0
        self._update_file_nav()
        self._plot_canvas.display_figure(fig)

    def _resolve_dispatch_template(self):
        """Load the project plot-settings template + entity stacking order.

        Shared by the nodeGroup and node dispatch renderers so both honor
        the same ``plot_settings.yaml`` colors/order (Stage 4.1).
        """
        from flextool.plot_outputs.color_template import (
            load_color_template,
            resolve_dispatch_colors_and_order,
            template_entity_names,
        )

        template = load_color_template(
            resolve_plot_settings_path(self._project_path)
        )
        _, config_order = resolve_dispatch_colors_and_order(
            template, template_entity_names(template),
        )
        return template, config_order

    def _maybe_invalidate_dispatch_order_on_settings_change(self) -> None:
        """Drop the frozen dispatch order/ylim caches when the settings changed.

        The per-nodeGroup ``_dispatch_columns`` accumulator freezes the stack
        order on a nodeGroup's first render and every later render reindexes to
        it — so an edited ``plot_settings.yaml`` order would be ignored on a
        plain navigate (it only refreshed when the picker's Apply, or a rescan,
        happened to clear the cache).  Stamp the accumulator with the settings
        file's mtime and, whenever it changes (a dialog save or a live edit),
        clear the frozen order + ylims so the next render re-derives them from
        the current ``config_order``.  Cheap ``stat`` per render; no file read.
        """
        try:
            mtime = resolve_plot_settings_path(
                self._project_path
            ).stat().st_mtime_ns
        except OSError:
            return
        if mtime != self._dispatch_order_settings_mtime:
            self._dispatch_columns.clear()
            self._dispatch_ylims.clear()
            self._dispatch_order_settings_mtime = mtime

    def _stable_dispatch_axes(self, scenario: str, key: str, df: pd.DataFrame, inflow, timeline) -> tuple:
        """``(df with the stable columns, ylim)`` of the dispatch plot *key* (a nodeGroup, or a node's
        ``dispatchnode_`` key) of *scenario* over *timeline*.

        The y-range is the scenario's own, widened over the Start / Duration windows shown of it so far (the axis
        stays put while paging), with a 5 % margin; another scenario starts its own.  The columns are the union over
        every render of *key*, in first-seen order (a column missing here is zero), so the legend and the stacking
        stay the same across scenarios."""
        from flextool.scenario_comparison.dispatch_plots import _compute_ylim

        ymin, ymax = _compute_ylim(df, timeline, inflow)
        if (scenario, key) in self._dispatch_ylims:
            old_min, old_max = self._dispatch_ylims[(scenario, key)]
            ymin, ymax = min(old_min, ymin), max(old_max, ymax)
        self._dispatch_ylims[(scenario, key)] = (ymin, ymax)
        columns = self._dispatch_columns.setdefault(key, [])
        columns += [c for c in df.columns if c not in columns]
        margin = (ymax - ymin) * 0.05
        return df.reindex(columns=columns, fill_value=0.0), (ymin - margin, ymax + margin)

    def _display_node_dispatch(self, scenario: str, node: str) -> None:
        """Render and display an individual node dispatch plot."""
        self._maybe_invalidate_dispatch_order_on_settings_change()
        from flextool.plot_outputs.color_template import (
            resolve_dispatch_colors_and_order,
        )

        if not self._load_dispatch_data(scenario):
            self._plot_canvas.show_message(
                f"Could not load dispatch data for {scenario}"
            )
            return

        # Node dispatch threads the same plot_settings.yaml colors/order the
        # group path uses, so the live node plot matches the PNG export.
        template, config_order = self._resolve_dispatch_template()

        # Slice by the in-data scenario tag (may differ from folder name).
        # Thread config_order so the per-node stack follows the picker's
        # order (not just the std-dev fallback), like the nodeGroup path.
        # special_order carries the dispatch specials' file order so the
        # engine stacks the positive/negative specials within each sign group
        # in the order the picker shows.
        special_order = list(
            template.get('categories', {}).get('dispatch', {}).keys()
        )
        df_node, inflow = self._dispatch_frame("node", node, config_order, special_order)

        if (df_node is None or df_node.empty) and (
            inflow is None or inflow.empty
        ):
            self._plot_canvas.show_message(f"No dispatch data for {node}")
            return
        if df_node is None or df_node.empty:
            idx = inflow.index if inflow is not None else pd.RangeIndex(1)
            df_node = pd.DataFrame(index=idx)

        self._update_time_range(len(df_node))

        start = self._start_var.get()
        duration = self._duration_var.get()
        timeline = (start, start + duration)

        node_key = f"{_DISPATCH_NODE_PREFIX}{node}"
        df_node, ylim = self._stable_dispatch_axes(scenario, node_key, df_node, inflow, timeline)

        break_times = self._load_break_times(scenario)

        # Resolve per-column colors from the template (entity / node-level
        # columns + special tokens); unresolved columns fall back to the
        # palette inside ``_build_dispatch_figure``.
        colors, _ = resolve_dispatch_colors_and_order(
            template, [str(c) for c in df_node.columns],
        )

        area = self._plot_canvas.available_size_in()
        fig = _build_dispatch_figure(
            df_node, inflow,
            title=f"{node} — {scenario}",
            ylabel=dispatch_ylabel(_scenario_unit_context(self, scenario), node=node),
            colors=colors,
            timeline=timeline,
            ylim=ylim,
            break_times=break_times,
            area=area,
        )

        if fig is None:
            self._plot_canvas.show_message(f"No plottable data for {node}")
            return
        self._show_step_figure(fig, area)

    def _display_dispatch(self, scenario: str, node_group: str) -> None:
        """Render and display a dispatch plot for a nodeGroup."""
        self._maybe_invalidate_dispatch_order_on_settings_change()
        if not self._load_dispatch_data(scenario):
            self._plot_canvas.show_message(f"Could not load dispatch data for {scenario}")
            return

        # Dispatch colors + stacking order come from the project's
        # ``plot_settings.yaml`` (``entities`` + ``categories.dispatch``),
        # identical to the PNG path, so the live viewer matches the export.
        from flextool.plot_outputs.color_template import resolve_dispatch_colors_and_order

        template, config_order = self._resolve_dispatch_template()
        # Dispatch specials' file order (picker top-to-bottom) so the engine
        # stacks the positive/negative specials within each sign group to
        # match the picker.
        special_order = list(
            template.get('categories', {}).get('dispatch', {}).keys()
        )

        # Prepare dispatch data — slice by the in-data scenario tag, which
        # may differ from the folder name (GUI run-index suffix).
        df_dispatch, inflow = self._dispatch_frame("group", node_group, config_order, special_order)

        if df_dispatch is None or df_dispatch.empty:
            self._plot_canvas.show_message(
                f"No dispatch data for {node_group} in this scenario: its results hold nothing to stack for the "
                "group's nodes.  The run's warnings in its log may say why.")
            return

        self._update_time_range(len(df_dispatch))

        # Get timeline from start/duration controls
        start = self._start_var.get()
        duration = self._duration_var.get()
        timeline = (start, start + duration)

        # The y-axis is THIS scenario's own (_stable_dispatch_axes): unioning it across scenarios of very
        # different magnitude (e.g. a represented-period solve vs an 8760 h trade-only snapshot ~1000x larger)
        # would force the smaller scenario onto the larger one's axis and squash its flows into a flat line.
        df_dispatch, ylim = self._stable_dispatch_axes(scenario, node_group, df_dispatch, inflow, timeline)

        # Load break times
        break_times = self._load_break_times(scenario)

        # Resolve per-column colors from the template (special tokens +
        # entity / composite / node-level columns); unresolved columns fall
        # back to the palette inside ``_build_dispatch_figure``.
        colors, _ = resolve_dispatch_colors_and_order(
            template, [str(c) for c in df_dispatch.columns]
        )

        area = self._plot_canvas.available_size_in()
        fig = _build_dispatch_figure(
            df_dispatch, inflow,
            title=f"{node_group} \u2014 {scenario}",
            ylabel=dispatch_ylabel(_scenario_unit_context(self, scenario), group=node_group),
            colors=colors,
            timeline=timeline,
            ylim=ylim,
            break_times=break_times,
            area=area,
        )

        if fig is None:
            self._plot_canvas.show_message(f"No plottable data for {node_group}")
            return
        self._show_step_figure(fig, area)
