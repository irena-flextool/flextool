"""Dispatch mode: the dispatch tree, its data and metadata, the dispatch views, the ramp views, node and nodeGroup
dispatch plots.

A mixin of :class:`flextool.gui.result_viewer.ResultViewer`.
"""
from __future__ import annotations

import pandas as pd

from flextool import project_paths
from flextool.lean_parquet import read_lean_parquet
from flextool.plot_outputs.color_template import resolve_plot_settings_path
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
from flextool.scenario_comparison.dispatch_mappings import load_dispatch_mappings, resolve_data_scenario_tag
from flextool.scenario_comparison.dispatch_plots import _build_dispatch_figure
from flextool.plot_outputs.unit_labels import dispatch_ylabel
from flextool.gui.result_viewer._helpers import (
    _DISPATCH_GROUP_PREFIX,
    _DISPATCH_NODE_PREFIX,
    _DISPATCH_UNGROUPED_LABEL,
    _DISPATCH_VIEWS,
    _is_dispatch_iid,
    _scenario_unit_context,
    logger,
)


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

        # Select first item (a nodeGroup parent — or the "Ungrouped nodes"
        # parent when no nodeGroups are flagged).
        if first_iid is not None:
            self._plot_tree.selection_set(first_iid)
            self._plot_tree.see(first_iid)

    def _load_dispatch_data(self, scenario: str) -> bool:
        """Load dispatch data for a scenario. Returns True if successful."""
        if self._dispatch_scenario == scenario and self._dispatch_mappings is not None:
            return True  # Already loaded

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
        self._dispatch_mappings = DispatchMappings(**mapping_fields)
        # Data and mappings are now both tagged by the folder identity, so
        # the cached slice key is just the folder name.
        self._dispatch_data_tag = resolve_data_scenario_tag(
            self._dispatch_mappings, scenario,
        )

        # Load TimeSeriesResults
        scenario_folders = build_scenario_folders_from_dir(
            project_paths.parquet_dir(self._project_path), [scenario]
        )
        files_by_name = collect_parquet_files(scenario_folders, output_subdir="")
        combined = combine_parquet_files(files_by_name, num_scenarios=1)
        self._dispatch_results = TimeSeriesResults.from_dict(combined)

        self._dispatch_scenario = scenario
        return True

    def _load_dispatch_metadata(self) -> dict | None:
        """Load cross-scenario dispatch metadata (ylims, columns) if available.

        Resolution order:

        1. If ``output_parquet_comparison/_dispatch_metadata.json`` exists
           AND ``output_parquet_comparison/_metadata.json`` records the
           same viewer-scenarios set as
           :meth:`_get_comparison_viewer_scenarios`, use the combined
           file (authoritative for the locked-in viewer set).
        2. Else compute via
           :func:`union_dispatch_metadata` over the per-scenario
           ``output_parquet/<scenario>/_dispatch_metadata.json`` files.
           Missing per-scenario files contribute nothing (silently
           skipped, like the availability union of
           ``_resolve_comparison_availability``).
        3. Else ``None``.
        """
        if hasattr(self, '_dispatch_metadata_cache'):
            return self._dispatch_metadata_cache

        import json
        from flextool.scenario_comparison.dispatch_plots import (
            union_dispatch_metadata,
        )

        viewer_scenarios = self._get_comparison_viewer_scenarios()
        viewer_set = {str(s) for s in viewer_scenarios}

        combined_path = (
            project_paths.parquet_comparison_dir(self._project_path)
            / "_dispatch_metadata.json"
        )
        if combined_path.exists():
            metadata_scenarios = set(self._read_metadata_scenarios())
            if metadata_scenarios == viewer_set and viewer_set:
                try:
                    with open(combined_path, "r", encoding="utf-8") as f:
                        self._dispatch_metadata_cache = json.load(f)
                    return self._dispatch_metadata_cache
                except (json.JSONDecodeError, OSError):
                    pass  # fall through to union

        if viewer_scenarios:
            try:
                meta = union_dispatch_metadata(
                    self._project_path, list(viewer_scenarios),
                )
                if meta.get("nodeGroups"):
                    self._dispatch_metadata_cache = meta
                    return self._dispatch_metadata_cache
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Failed to union per-scenario dispatch metadata",
                    exc_info=True,
                )

        self._dispatch_metadata_cache = None
        return None

    def _render_first_dispatch_figure(self) -> None:
        """Render the first dispatch nodeGroup for the selected scenario.

        Called after ``_populate_dispatch_tree`` to guarantee a figure
        appears on mode entry, since the virtual ``<<TreeviewSelect>>``
        event from programmatic selection isn't always delivered before
        the layout settles.
        """
        scenarios = self._get_selected_scenarios()
        if not scenarios:
            self._plot_canvas.show_message("Select a scenario to view dispatch")
            return
        selection = self._plot_tree.selection()
        if not selection or not _is_dispatch_iid(selection[0]):
            # No node groups in the tree — nothing to render
            self._plot_canvas.show_message(
                "No dispatch node groups available for this scenario"
            )
            return
        self._display_dispatch_iid(scenarios[0], selection[0])

    def _display_dispatch_iid(self, scenario: str, iid: str) -> None:
        """Route a dispatch-tree iid to the right renderer.

        ``dispatchnode_<node>`` → individual node dispatch;
        ``dispatch_<ng>`` → aggregate nodeGroup dispatch.  The node prefix
        is checked first because it also starts with ``dispatch_``.  The
        "Ungrouped nodes" parent is a pure container with no plot of its
        own, so selecting it shows a hint.
        """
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
                    self._display_node_dispatch(scenario, node)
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
                self._display_dispatch(scenario, label)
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
        frame = scenario_frame(self._dispatch_results, entity_kind_table(kind), self._dispatch_data_tag)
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
        tag = self._dispatch_data_tag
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

    def _display_node_dispatch(self, scenario: str, node: str) -> None:
        """Render and display an individual node dispatch plot."""
        self._maybe_invalidate_dispatch_order_on_settings_change()
        from flextool.plot_outputs.color_template import (
            resolve_dispatch_colors_and_order,
        )
        from flextool.scenario_comparison.dispatch_plots import _compute_ylim

        if not self._load_dispatch_data(scenario):
            self._plot_canvas.show_message(
                f"Could not load dispatch data for {scenario}"
            )
            return

        results = self._dispatch_results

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
        df_node, inflow = prepare_node_dispatch_data(
            results, self._dispatch_data_tag, node, config_order=config_order,
            special_order=special_order,
        )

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

        # Accumulate ylims + column order across scenarios for this node.
        node_key = f"{_DISPATCH_NODE_PREFIX}{node}"
        ymin, ymax = _compute_ylim(df_node, timeline, inflow)
        if node_key in self._dispatch_ylims:
            old_min, old_max = self._dispatch_ylims[node_key]
            self._dispatch_ylims[node_key] = (
                min(old_min, ymin), max(old_max, ymax),
            )
            for col in df_node.columns:
                if col not in self._dispatch_columns[node_key]:
                    self._dispatch_columns[node_key].append(col)
        else:
            self._dispatch_ylims[node_key] = (ymin, ymax)
            self._dispatch_columns[node_key] = list(df_node.columns)

        acc_min, acc_max = self._dispatch_ylims[node_key]
        margin = (acc_max - acc_min) * 0.05
        ylim = (acc_min - margin, acc_max + margin)

        for col in self._dispatch_columns[node_key]:
            if col not in df_node.columns:
                df_node[col] = 0.0
        df_node = df_node[
            [c for c in self._dispatch_columns[node_key] if c in df_node.columns]
        ]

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
        from flextool.scenario_comparison.dispatch_plots import _compute_ylim

        self._maybe_invalidate_dispatch_order_on_settings_change()
        if not self._load_dispatch_data(scenario):
            self._plot_canvas.show_message(f"Could not load dispatch data for {scenario}")
            return

        results = self._dispatch_results
        mappings = self._dispatch_mappings

        # Dispatch colors + stacking order come from the project's
        # ``plot_settings.yaml`` (``entities`` + ``categories.dispatch``),
        # identical to the PNG path, so the live viewer matches the export.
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
        # Dispatch specials' file order (picker top-to-bottom) so the engine
        # stacks the positive/negative specials within each sign group to
        # match the picker.
        special_order = list(
            template.get('categories', {}).get('dispatch', {}).keys()
        )

        # Prepare dispatch data — slice by the in-data scenario tag, which
        # may differ from the folder name (GUI run-index suffix).
        df_dispatch, inflow = prepare_dispatch_data(
            results, mappings, self._dispatch_data_tag, node_group,
            config_order=config_order, special_order=special_order,
        )

        if df_dispatch is None or df_dispatch.empty:
            self._plot_canvas.show_message(f"No dispatch data for {node_group}")
            return

        self._update_time_range(len(df_dispatch))

        # Get timeline from start/duration controls
        start = self._start_var.get()
        duration = self._duration_var.get()
        timeline = (start, start + duration)

        # Accumulate ylims and column order across scenarios for this nodeGroup
        ymin, ymax = _compute_ylim(df_dispatch, timeline, inflow)
        if node_group in self._dispatch_ylims:
            old_min, old_max = self._dispatch_ylims[node_group]
            self._dispatch_ylims[node_group] = (min(old_min, ymin), max(old_max, ymax))
            # Add new columns preserving existing order
            for col in df_dispatch.columns:
                if col not in self._dispatch_columns[node_group]:
                    self._dispatch_columns[node_group].append(col)
        else:
            self._dispatch_ylims[node_group] = (ymin, ymax)
            self._dispatch_columns[node_group] = list(df_dispatch.columns)

        # Apply accumulated ylim with margin
        acc_min, acc_max = self._dispatch_ylims[node_group]
        margin = (acc_max - acc_min) * 0.05
        ylim = (acc_min - margin, acc_max + margin)

        # Ensure consistent column order across scenarios
        for col in self._dispatch_columns[node_group]:
            if col not in df_dispatch.columns:
                df_dispatch[col] = 0.0
        df_dispatch = df_dispatch[[c for c in self._dispatch_columns[node_group] if c in df_dispatch.columns]]

        # Scale the y-axis to THIS scenario's own dispatch, mirroring the
        # per-node path (_display_node_dispatch).  We deliberately do NOT merge
        # the cross-scenario comparison-metadata ylim here: unioning ylims
        # across scenarios of very different magnitude (e.g. a represented-
        # period solve vs an 8760 h trade-only snapshot ~1000x larger) forces
        # the smaller scenario onto the larger one's axis and squashes its
        # flows into a flat line at the bottom.  Per-scenario scaling keeps
        # every nodeGroup dispatch plot readable.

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
