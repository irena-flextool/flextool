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
        ``scenarios`` section with a default palette color (add-only — never
        prunes, never overwrites an existing/edited color).  Called on open so
        the always-shown scenarios tab is immediately useful.
        """
        names = self._discover_scenario_names()
        if not names:
            return
        from flextool.scenario_comparison.config_builder import (
            assign_palette_colors,
        )

        scenarios = self._data.get("scenarios")
        scenarios = scenarios if isinstance(scenarios, dict) else {}
        new_names = [n for n in names if n not in scenarios]
        if not new_names:
            return
        for name, color in assign_palette_colors(new_names).items():
            scenarios[name] = color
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

    def _discover_dispatch_sources(
        self,
    ) -> tuple[dict[str, set[str]], dict[str, float]]:
        """Discover dispatch entities + per-entity std dev from output parquet.

        PRIMARY discovery source: the solved ``output_parquet`` — i.e. exactly
        what the dispatch plots draw.  For every executed-scenario folder
        (``_``-prefixed manifest dirs skipped) the dispatch bundle is loaded
        with :func:`~flextool.scenario_comparison.dispatch_data.load_dispatch_bundle`
        (the same load sequence the result viewer uses), then:

        * :func:`~flextool.scenario_comparison.config_builder.discover_dispatch_entities`
          classifies the discovered names into ``nodeGroup`` / ``flowGroup`` /
          ``unit`` / ``connection`` (processGroup ``group_aggregate`` names —
          e.g. ``Fossil`` — land in ``flowGroup``), unioned across folders;
          the built-in storages the dispatch draws (``storage_node_flow_dt_ee``)
          land in ``storage``;
        * :meth:`_accumulate_dispatch_std` runs
          :func:`~flextool.scenario_comparison.dispatch_data.prepare_dispatch_data`
          per dispatch node_group and records a per-entity std dev (max across
          node_groups / scenarios) used to order newly-discovered entries.

        The ``node`` class is intentionally NOT discovered here:
        ``discover_dispatch_entities`` omits nodes (node colors are
        dataset-coupled), so the node tab stays file-driven.

        Robust by construction: a missing ``output_parquet``, empty / partial
        scenario folders, unreadable parquet, a scenario with no dispatch
        groups, and per-node_group prepare failures are all skipped — never
        raising.  Returns ``({class -> names}, {entity -> std})`` with empty
        sets/map when nothing is discoverable.  The result is computed once per
        window (the on-open merge and the flowGroup display filter both read it).
        """
        cached = getattr(self, "_dispatch_sources", None)
        if cached is not None:
            return cached
        self._dispatch_sources = self._read_dispatch_sources()
        return self._dispatch_sources

    def _read_dispatch_sources(
        self,
    ) -> tuple[dict[str, set[str]], dict[str, float]]:
        """The discovery of :meth:`_discover_dispatch_sources`, from the output parquet."""
        parquet_dir = project_paths.parquet_dir(self._settings_path.parent)
        per_class: dict[str, set[str]] = {
            "nodeGroup": set(),
            "flowGroup": set(),
            "unit": set(),
            "connection": set(),
            "storage": set(),
        }
        std_by_entity: dict[str, float] = {}
        if not parquet_dir.is_dir():
            return per_class, std_by_entity

        from flextool.scenario_comparison.config_builder import (
            discover_dispatch_entities,
        )
        from flextool.scenario_comparison.dispatch_data import (
            load_dispatch_bundle,
        )

        for scen_dir in sorted(parquet_dir.iterdir()):
            if not scen_dir.is_dir() or scen_dir.name.startswith("_"):
                continue
            scenario = scen_dir.name
            try:
                bundle = load_dispatch_bundle(parquet_dir, scenario)
            except Exception as exc:  # unreadable / partial parquet bundle
                logger.warning(
                    "Cannot load dispatch bundle for %s: %s", scenario, exc,
                )
                continue
            if bundle is None:
                continue
            mappings, results = bundle
            try:
                discovered = discover_dispatch_entities(mappings, [])
            except Exception as exc:
                logger.warning(
                    "discover_dispatch_entities failed for %s: %s",
                    scenario, exc,
                )
                discovered = {}
            for cls in per_class:
                per_class[cls].update(discovered.get(cls, []))
            storage_flow = getattr(results, "storage_node_flow_dt_ee", None)
            if storage_flow is not None and "storage" in storage_flow.columns.names:
                per_class["storage"].update(
                    str(name) for name in storage_flow.columns.unique(level="storage")
                )
            self._accumulate_dispatch_std(
                mappings, results, scenario, std_by_entity,
            )
        return per_class, std_by_entity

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

    def _discover_all_entities(
        self,
    ) -> tuple[dict[str, set[str]], dict[str, float]]:
        """Per-class entity names + per-entity std dev for the on-open merge.

        Source of truth for the add-only on-open merge
        (:meth:`_merge_entities_from_sources`), so the discovery policy lives
        in one place.

        * **PRIMARY** — dispatch entities discovered from the solved
          ``output_parquet`` (:meth:`_discover_dispatch_sources`).  This is
          what the plots actually draw, and it carries the std devs used to
          order new entries.  Node is not covered here (file-driven).
        * **FALLBACK** — only when there is NO dispatch output to discover
          from (e.g. the pre-solve PNG-batch dialog on a project that hasn't
          solved yet) is the input DB consulted (:meth:`_discover_input_dbs`
          + :meth:`_fetch_entity_union`).  The DB fallback yields no std devs
          (new entries then order by name).

        Returns ``({class -> set of names}, {entity -> std})``.  Never raises
        for a missing ``output_parquet`` or DB (both contribute nothing).
        """
        per_class, std_by_entity = self._discover_dispatch_sources()
        if any(per_class.values()):
            return per_class, std_by_entity
        # Fallback: input DB(s).  No std devs → new entries order by name.
        return self._fetch_entity_union(self._discover_input_dbs()), {}

    def _merge_entities_from_sources(self) -> None:
        """Additively seed entities from the solved dispatch output (DB fallback).

        Called on open so the entity tabs are populated immediately (fixes
        the symptom where entities only appeared after a manual "Refresh",
        and where output-only aggregates like ``Fossil`` were never listable).
        Discovery is parquet-first with a DB fallback
        (:meth:`_discover_all_entities`).  **Add-only**: newly discovered
        names (per class) are appended, ORDERED among themselves by std dev
        (:meth:`_order_new_names_by_std` — a one-time default matching the
        dispatch render's stacking order) with a default palette color
        (:func:`assign_palette_colors`); existing entries — including any
        edited color and the current order — are never touched, and nothing
        is pruned.  Node is not seeded from parquet (file-driven; see
        :meth:`_discover_dispatch_sources`).

        Mutates ``self._data['entities']`` in memory only and records NO undo
        step; Cancel reverts via the on-disk text snapshot, exactly like
        :meth:`_merge_scenarios_from_folders`.  Any discovery failure (e.g. a
        corrupt input DB) is logged and skipped so opening the picker is never
        broken.
        """
        try:
            discovered, std_by_entity = self._discover_all_entities()
        except Exception as exc:  # never let discovery break the window open
            logger.warning("Entity discovery on open failed: %s", exc)
            return
        if not any(discovered.values()):
            return

        from flextool.scenario_comparison.config_builder import (
            assign_palette_colors,
        )

        entities = self._data.get("entities")
        entities = entities if isinstance(entities, dict) else {}
        changed = False
        for cls, names in discovered.items():
            if not names:
                continue
            section = entities.get(cls)
            section = section if isinstance(section, dict) else {}
            # Add-only: append names not already present, ordered by std dev;
            # keep existing entries' order + values untouched.
            new_names = self._order_new_names_by_std(
                [n for n in names if n not in section], std_by_entity,
            )
            if not new_names:
                continue
            for name, color in assign_palette_colors(new_names, entity_class=cls).items():
                section[name] = color
            entities[cls] = section
            changed = True
        if changed:
            self._data["entities"] = entities

    def _compute_dispatch_flowgroup_aggregators(self) -> set[str]:
        """flowGroups that are dispatch aggregators (for the display filter).

        The set is the UNION of:

        * the parquet ``group_aggregate`` flowGroup names discovered from the
          solved ``output_parquet`` (:meth:`_discover_dispatch_sources` —
          exactly the aggregates the dispatch plots draw, e.g. ``Fossil``), and
        * every input-DB flowGroup whose ``flow_aggregator`` parameter is
          ``dispatch_plots_only`` or ``both``
          (:func:`~flextool.scenario_comparison.input_entity_colors.fetch_flow_aggregator_flowgroups`,
          one DB open each over :meth:`_discover_input_dbs`).

        Each source is individually guarded so one failing does not lose the
        other; a total failure yields an empty set, which
        :meth:`_add_category` treats as "do not filter" (show all flowGroups).
        """
        aggregators: set[str] = set()
        try:
            per_class, _std = self._discover_dispatch_sources()
            aggregators |= set(per_class.get("flowGroup", set()))
        except Exception as exc:  # parquet discovery must not break the filter
            logger.warning("Dispatch flowGroup discovery failed: %s", exc)

        from flextool.scenario_comparison.input_entity_colors import (
            fetch_flow_aggregator_flowgroups,
        )

        for url in self._discover_input_dbs():
            try:
                aggregators |= fetch_flow_aggregator_flowgroups(url)
            except Exception as exc:  # per-DB read must not break the filter
                logger.warning(
                    "flow_aggregator read failed for %s: %s", url, exc,
                )
        return aggregators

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
