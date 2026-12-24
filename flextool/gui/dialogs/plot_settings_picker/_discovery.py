"""On-open discovery of the plot settings picker: input DBs, executed scenarios, missing category sections and
the entities of the solved dispatch output (input DB fallback), merged add-only into the working dict."""

from __future__ import annotations

import copy

from flextool import project_paths
from flextool.gui.dialogs.plot_settings_picker._helpers import _CATEGORY_SECTIONS, logger
from flextool.sqlite_url import sqlite_url_string


class _PickerDiscovery:
    """Discovery and add-only merge of scenarios, categories and entities (mixin of :class:`PlotSettingsPicker`)."""

    # ── Entity discovery (on-open seeding) ────────────────────────
    def _discover_input_dbs(self) -> list[str]:
        """Return ``sqlite:///`` URLs for the project's input/intermediate DBs.

        The project root is the settings file's parent directory.  Every
        ``*.sqlite`` under ``<project>/input_sources`` and
        ``<project>/intermediate`` is a candidate input DB; URLs are
        returned in a stable (sorted) order so the union is deterministic.
        """
        project_root = self._settings_path.parent
        urls: list[str] = []
        for sub in ("input_sources", "intermediate"):
            db_dir = project_root / sub
            if not db_dir.is_dir():
                continue
            for path in sorted(db_dir.glob("*.sqlite")):
                if path.is_file() and project_paths.is_used(path):
                    urls.append(sqlite_url_string(path))
        return urls

    def _discover_scenario_names(self) -> list[str]:
        """Executed-scenario folder names under ``<project>/output_parquet``.

        These folder names are the scenario identities comparison plots key
        off (the folder name, including any ``_<n>`` source suffix), so using
        them verbatim makes picker-set colors line up with the plot labels.
        ``_``-prefixed manifest dirs are skipped; order is stable (sorted).
        """
        parquet_dir = project_paths.parquet_dir(self._settings_path.parent)
        if not parquet_dir.is_dir():
            return []
        return [
            entry.name
            for entry in sorted(parquet_dir.iterdir())
            if entry.is_dir() and not entry.name.startswith("_")
        ]

    def _merge_scenarios_from_folders(self) -> None:
        """Add newly discovered scenario folder names to the working
        ``scenarios`` section, each with the first tab10 color unused in it
        (add-only — never prunes, never overwrites an existing/edited color).  Called on open so
        the always-shown scenarios tab is immediately useful.
        """
        names = self._discover_scenario_names()
        if not names:
            return
        from flextool.scenario_comparison.config_builder import (
            add_names_with_unused_colors,
        )

        scenarios = self._data.get("scenarios")
        scenarios = scenarios if isinstance(scenarios, dict) else {}
        if add_names_with_unused_colors(scenarios, names, use_tab10=True):
            self._data["scenarios"] = scenarios

    def _merge_categories_from_default(self) -> None:
        """Add every category section of :data:`_CATEGORY_SECTIONS` that the
        working ``categories`` lacks, copied from the bundled
        ``schemas/default_plot_settings.yaml`` (add-only — a section the file
        has, even an empty one, and its colors are never touched).  Called on
        open, like :meth:`_merge_scenarios_from_folders`, so a project whose
        file predates a section (e.g. ``ramp_envelope_bands``) can edit its colors.
        """
        from flextool.plot_outputs.color_template import load_color_template

        # No path = the bundled default (cached; deep-copied below).
        default = load_color_template().get("categories")
        if not isinstance(default, dict):
            return
        categories = self._data.get("categories")
        categories = categories if isinstance(categories, dict) else {}
        missing = [
            name for name in _CATEGORY_SECTIONS
            if name not in categories and isinstance(default.get(name), dict)
        ]
        if not missing:
            return
        for name in missing:
            categories[name] = copy.deepcopy(default[name])
        self._data["categories"] = categories

    def _read_dispatch_names(self) -> tuple[dict[str, set[str]], list[tuple[str, set[str]]]]:
        """The entity names the dispatch output draws, from the mapping files of each result folder only.

        For every executed-scenario folder (``_``-prefixed manifest dirs skipped):
        :func:`~flextool.scenario_comparison.config_builder.discover_dispatch_entities` on its mappings
        (:func:`~flextool.scenario_comparison.dispatch_data.load_scenario_dispatch_mappings`) classifies the names
        into ``nodeGroup`` / ``flowGroup`` / ``unit`` / ``connection`` (processGroup ``group_aggregate`` names —
        e.g. ``Fossil`` — land in ``flowGroup``); the built-in storages the dispatch draws are the ``storage``
        level of ``storage_node_flow_dt_ee``, read from that file's footer.  No result values are read.

        The ``node`` class is intentionally NOT discovered here: ``discover_dispatch_entities`` omits nodes (node
        colors are dataset-coupled), so the node tab stays file-driven.  A folder that cannot be read is logged and
        skipped.  Returns ``({class -> names}, [(folder, its names)])``, the folders in name order.
        """
        parquet_dir = project_paths.parquet_dir(self._settings_path.parent)
        per_class: dict[str, set[str]] = {
            "nodeGroup": set(),
            "flowGroup": set(),
            "unit": set(),
            "connection": set(),
            "storage": set(),
        }
        folders: list[tuple[str, set[str]]] = []
        if not parquet_dir.is_dir():
            return per_class, folders

        from flextool.lean_parquet import lean_parquet_layout
        from flextool.scenario_comparison.config_builder import discover_dispatch_entities
        from flextool.scenario_comparison.dispatch_data import load_scenario_dispatch_mappings

        for scen_dir in sorted(parquet_dir.iterdir()):
            if not scen_dir.is_dir() or scen_dir.name.startswith("_"):
                continue
            scenario = scen_dir.name
            try:
                mappings = load_scenario_dispatch_mappings(parquet_dir, scenario)
                if mappings is None:
                    continue
                discovered = {cls: set(discover_dispatch_entities(mappings, []).get(cls, [])) for cls in per_class}
                storage_file = scen_dir / "storage_node_flow_dt_ee.parquet"
                if storage_file.is_file():
                    layout = lean_parquet_layout(storage_file)
                    if "storage" in layout.col:
                        discovered["storage"].update(layout.level_values("storage"))
            except Exception as exc:  # an unreadable / partial result folder: skipped
                logger.warning("Cannot read the dispatch entities of %s: %s", scenario, exc)
                continue
            names: set[str] = set()
            for cls, found in discovered.items():
                per_class[cls].update(found)
                names.update(found)
            folders.append((scenario, names))
        return per_class, folders

    def _std_of_new_names(self, new_names: set[str], folders: list[tuple[str, set[str]]]) -> dict[str, float]:
        """Per-entity dispatch std devs for ordering *new_names*, read from as few result folders as cover them.

        The folders are taken in order; one whose names include a new name not yet covered is loaded
        (:func:`~flextool.scenario_comparison.dispatch_data.load_dispatch_bundle`) and its std devs accumulated
        (:meth:`_accumulate_dispatch_std`), so a project of many runs of one model loads one folder, and a file
        that already lists every name loads none.  A folder that cannot be loaded is logged and skipped.
        """
        std_by_entity: dict[str, float] = {}
        remaining = set(new_names)
        if not remaining:
            return std_by_entity
        from flextool.scenario_comparison.dispatch_data import load_dispatch_bundle

        parquet_dir = project_paths.parquet_dir(self._settings_path.parent)
        for scenario, names in folders:
            if not names & remaining:
                continue
            remaining -= names
            try:
                bundle = load_dispatch_bundle(parquet_dir, scenario)
            except Exception as exc:  # unreadable / partial parquet bundle
                logger.warning("Cannot load dispatch bundle for %s: %s", scenario, exc)
                continue
            if bundle is not None:
                self._accumulate_dispatch_std(*bundle, scenario, std_by_entity)
            if not remaining:
                break
        return std_by_entity

    def _accumulate_dispatch_std(
        self, mappings, results, scenario: str,
        std_by_entity: dict[str, float],
    ) -> None:
        """Fold per-entity dispatch std devs from one scenario into the map.

        For each dispatch node_group (the ``group`` values of
        ``mappings.dispatch_groups``) the scenario's dispatch DataFrame is
        prepared exactly as the plots build it (``config_order=None``).  Each
        column's std dev (``series.std()``) is attributed to the base entity
        name — any ``_pos`` / ``_neg`` split suffix stripped — and accumulated
        as the MAX across occurrences (node_groups / scenarios) so a per-entity
        value is stable.  ``NaN`` std devs (degenerate single-point series) and
        any prepare failure are skipped, never raising.
        """
        dispatch_groups = getattr(mappings, "dispatch_groups", None)
        if (
            dispatch_groups is None
            or dispatch_groups.empty
            or "group" not in dispatch_groups.columns
        ):
            return

        from flextool.plot_outputs.color_template import _extract_dispatch_entity_name
        from flextool.scenario_comparison.dispatch_data import (
            prepare_dispatch_data,
        )

        for node_group in dispatch_groups["group"].unique():
            try:
                df_dispatch, _ = prepare_dispatch_data(
                    results, mappings, scenario, str(node_group),
                    config_order=None,
                )
            except Exception as exc:  # the order of new names only: logged with its traceback, the window opens
                logger.error(
                    "prepare_dispatch_data failed (%s / %s): %s",
                    scenario, node_group, exc, exc_info=True,
                )
                continue
            if df_dispatch is None or df_dispatch.empty:
                continue
            for col in df_dispatch.columns:
                # The entity of the column (without its _pos / _neg split and its flow suffix, e.g. "line import").
                base = _extract_dispatch_entity_name(str(col)) or str(col)
                try:
                    std = float(df_dispatch[col].std())
                except (TypeError, ValueError):
                    continue
                if std != std:  # NaN
                    continue
                prev = std_by_entity.get(base)
                if prev is None or std > prev:
                    std_by_entity[base] = std

    def _order_new_names_by_std(
        self, new_names, std_by_entity: dict[str, float],
    ) -> list[str]:
        """Order newly-discovered entity names by std dev (one-time default).

        Matches ``_order_dispatch_columns``' remaining / std-dev buckets, which
        sort ASCENDING by std dev with the name as a deterministic secondary
        key (``sorted(..., key=lambda c: (col_std.get(c, 0), c))``), so the
        persisted order of new entries equals the stacking order the dispatch
        render would have produced.  Names with no computed std dev (not a
        dispatch entity, or the DB fallback path where no std is available)
        sort LAST, by name.
        """
        def key(name: str):
            std = std_by_entity.get(name)
            if std is None:
                return (1, 0.0, name)  # no std → after std-bearing, by name
            return (0, std, name)

        return sorted(new_names, key=key)

    def _discover(self, known: dict[str, set[str]]) -> tuple[dict[str, set[str]], dict[str, float], set[str]]:
        """The on-open discovery, run on a worker thread (no Tk, no ``self._data``): ``(names by class, std devs of
        the names *known* lacks, dispatch-aggregator flowGroups)``.

        * Names: the dispatch entities of the solved ``output_parquet`` (:meth:`_read_dispatch_names` — what the
          plots draw); only when there is NO dispatch output (a project not solved yet) the input DBs
          (:meth:`_discover_input_dbs` + :meth:`_fetch_entity_union`), without std devs (new entries then order by
          name).
        * Std devs (:meth:`_std_of_new_names`): only for the names the file's sections (*known*, ``{class ->
          names}``) lack, the one-time order of new entries.
        * Aggregators: the parquet ``group_aggregate`` flowGroups ∪ every input-DB flowGroup whose
          ``flow_aggregator`` is ``dispatch_plots_only`` or ``both``
          (:func:`~flextool.scenario_comparison.input_entity_colors.fetch_flow_aggregator_flowgroups`); a DB that
          cannot be read is logged and skipped.  The set is the flowGroup tab's display filter.
        """
        per_class, folders = self._read_dispatch_names()
        aggregators = set(per_class["flowGroup"])
        urls = self._discover_input_dbs()
        if any(per_class.values()):
            new = {name for cls, names in per_class.items() for name in names - known.get(cls, set())}
            std_by_entity = self._std_of_new_names(new, folders)
        else:
            std_by_entity = {}
            try:
                per_class = self._fetch_entity_union(urls)
            except Exception as exc:  # an input DB that cannot be read: no names, the aggregators still read
                logger.warning("Entity discovery from the input databases failed: %s", exc)

        from flextool.scenario_comparison.input_entity_colors import fetch_flow_aggregator_flowgroups

        for url in urls:
            try:
                aggregators |= fetch_flow_aggregator_flowgroups(url)
            except Exception as exc:  # per-DB read must not break the filter
                logger.warning("flow_aggregator read failed for %s: %s", url, exc)
        return per_class, std_by_entity, aggregators

    def _merge_discovered(
        self, data: dict, discovered: dict[str, set[str]], std_by_entity: dict[str, float],
    ) -> bool:
        """Add the *discovered* entity names to the ``entities`` sections of *data*; whether any was added.

        **Add-only**: newly discovered names (per class) are appended, ORDERED among themselves by std dev
        (:meth:`_order_new_names_by_std` — a one-time default matching the dispatch render's stacking order), each
        with the first palette color unused in its class (:func:`add_names_with_unused_colors`); existing entries —
        including any edited color and the current order — are never touched, and nothing is pruned.  It records
        no undo step and does not write the file (only an edit does); Cancel restores the on-open text.
        """
        from flextool.scenario_comparison.config_builder import (
            add_names_with_unused_colors,
        )

        entities = data.get("entities")
        entities = entities if isinstance(entities, dict) else {}
        changed = False
        for cls, names in discovered.items():
            if not names:
                continue
            section = entities.get(cls)
            section = section if isinstance(section, dict) else {}
            new_names = self._order_new_names_by_std(
                [n for n in names if n not in section], std_by_entity,
            )
            if not new_names:
                continue
            add_names_with_unused_colors(section, new_names, entity_class=cls)
            entities[cls] = section
            changed = True
        if changed:
            data["entities"] = entities
        return changed

    def _fetch_entity_union(self, db_urls: list[str]) -> dict[str, set[str]]:
        """Union per-class entity names across every input DB (one open each).

        Reuses
        :func:`flextool.scenario_comparison.input_entity_colors.fetch_entities_by_class`
        — one :class:`DatabaseMapping` open per DB — and unions the returned
        per-class name sets across DBs.
        """
        from flextool.scenario_comparison.input_entity_colors import (
            RELEVANT_ENTITY_CLASSES,
            fetch_entities_by_class,
        )

        union: dict[str, set[str]] = {
            cls: set() for cls in RELEVANT_ENTITY_CLASSES
        }
        for url in db_urls:
            per_db = fetch_entities_by_class(url)
            for cls, names in per_db.items():
                union[cls].update(names)
        return union

    # NOTE: there is deliberately no "Refresh from DB" action any more.  The
    # on-open discovery (:meth:`_merge_entities_from_sources`) already seeds
    # every listable entity add-only; the manual add+prune refresh was
    # dropped along with its button.  Add-only leaves at most a few stale
    # entries in the file, which are harmless (an unused color/order key never
    # drawn), so nothing prunes them — the simplicity is worth it.
