"""Loading plot data: the plot configs, the cross-scenario axis manifest, the parquet files and the timeline breaks.

A mixin of :class:`flextool.gui.result_viewer.ResultViewer`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from flextool import project_paths
from flextool.lean_parquet import read_lean_parquet
from flextool.plot_outputs.config import PlotConfig, PLOT_FIELD_NAMES, _is_single_config, flatten_new_format
from flextool.gui.result_viewer._helpers import logger


class PlotLoadMixin:
    """The result viewer's plot data loading."""

    def _load_single_plot_config(
        self, result_key: str, sub_config: str,
    ) -> PlotConfig | None:
        """Load PlotConfig from the **single-mode** YAML regardless of current mode.

        Used by the merged-config comparison path: when a single-mode
        config carries ``scenario_rule``, comparison view derives the
        comparison config from it via
        :func:`flextool.scenario_comparison.plan_union.derive_comparison_config`.
        """
        return self._load_plot_config_from(
            self._single_config_path, result_key, sub_config,
        )

    def _load_plot_config_from(
        self, config_path: Path, result_key: str, sub_config: str,
    ) -> PlotConfig | None:
        """Load a PlotConfig from a specific YAML file path."""
        if config_path not in self._yaml_cache:
            if not config_path.is_file():
                return None
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
            except (yaml.YAMLError, OSError) as exc:
                logger.error("Failed to read plot config %s: %s", config_path, exc)
                return None
            if not isinstance(data, dict):
                return None
            self._yaml_cache[config_path] = data
        data = self._yaml_cache[config_path]
        plots = data.get("plots")
        if not isinstance(plots, dict):
            return None
        plots = flatten_new_format(plots)
        entry = plots.get(result_key)
        if not isinstance(entry, dict):
            return None
        if _is_single_config(entry):
            if sub_config != "default":
                return None
            raw = entry
        else:
            raw = entry.get(sub_config)
            if not isinstance(raw, dict):
                return None
        unknown_keys = [k for k in raw if k not in PLOT_FIELD_NAMES]
        if unknown_keys:
            logger.debug(
                "Plot config '%s': ignoring unknown setting(s): %s",
                result_key, ", ".join(repr(k) for k in unknown_keys),
            )
        filtered = {k: v for k, v in raw.items() if k in PLOT_FIELD_NAMES}
        if "axis_scale_min_max" in filtered and "axis_bounds" not in filtered:
            filtered["axis_bounds"] = filtered.pop("axis_scale_min_max")
        elif "axis_scale_min_max" in filtered:
            del filtered["axis_scale_min_max"]
        filtered.pop("variant", None)
        try:
            return PlotConfig(**filtered)
        except TypeError as exc:
            logger.error("Failed to create PlotConfig for '%s': %s", result_key, exc)
            return None

    def _load_plot_config(self, result_key: str, sub_config: str) -> PlotConfig | None:
        """Load PlotConfig for a result_key from the active YAML config file."""
        config_path = self._get_config_path_for_mode()

        # Use cached YAML if available
        if config_path not in self._yaml_cache:
            if not config_path.is_file():
                return None
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
            except (yaml.YAMLError, OSError) as exc:
                logger.error("Failed to read plot config %s: %s", config_path, exc)
                return None
            if not isinstance(data, dict):
                return None
            self._yaml_cache[config_path] = data

        data = self._yaml_cache[config_path]
        plots = data.get("plots")
        if not isinstance(plots, dict):
            return None

        # Flatten new-format entries (entry-name grouping) to flat result_key mapping
        plots = flatten_new_format(plots)

        entry = plots.get(result_key)
        if not isinstance(entry, dict):
            return None

        # Determine which raw config dict to use
        if _is_single_config(entry):
            # Direct config: the entry dict IS the plot settings
            if sub_config != "default":
                return None
            raw = entry
        else:
            # Named-config dict: look up the sub_config key
            raw = entry.get(sub_config)
            if not isinstance(raw, dict):
                return None

        # Filter unknown keys and handle backward-compat alias (same as orchestrator)
        unknown_keys = [k for k in raw if k not in PLOT_FIELD_NAMES]
        if unknown_keys:
            logger.debug(
                "Plot config '%s': ignoring unknown setting(s): %s",
                result_key, ", ".join(repr(k) for k in unknown_keys),
            )
        filtered = {k: v for k, v in raw.items() if k in PLOT_FIELD_NAMES}
        if "axis_scale_min_max" in filtered and "axis_bounds" not in filtered:
            filtered["axis_bounds"] = filtered.pop("axis_scale_min_max")
        elif "axis_scale_min_max" in filtered:
            del filtered["axis_scale_min_max"]
        filtered.pop("variant", None)

        try:
            return PlotConfig(**filtered)
        except TypeError as exc:
            logger.error("Failed to create PlotConfig for '%s': %s", result_key, exc)
            return None

    def _get_axis_manifest(self) -> dict | None:
        """Return the cross-scenario axis-bounds manifest (mtime-cached).

        Returns ``None`` when no manifest is available; never raises.
        The on-disk manifest is ``stat``ed on every call: if its mtime is
        newer than the cached copy, the file is re-read.  This lets the
        viewer pick up manifest rewrites from post-run hooks without any
        explicit invalidation.
        """
        manifest_path = (
            project_paths.parquet_dir(self._project_path)
            / "_axis_bounds.json"
        )
        try:
            mtime = manifest_path.stat().st_mtime if manifest_path.is_file() else 0.0
        except OSError:
            mtime = 0.0

        if mtime == 0.0:
            # File missing — drop any previous cached view.
            if self._axis_manifest is not None:
                self._axis_manifest = None
            self._axis_manifest_mtime = 0.0
            return None

        if mtime <= self._axis_manifest_mtime and self._axis_manifest is not None:
            return self._axis_manifest

        try:
            from flextool.plot_outputs.shared_manifest import (
                load_axis_bounds_manifest,
            )
            self._axis_manifest = load_axis_bounds_manifest(
                self._project_path
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "Failed to load shared axis manifest", exc_info=True,
            )
            self._axis_manifest = None
        self._axis_manifest_mtime = mtime
        return self._axis_manifest

    def _get_axis_active_scenarios(self) -> set[str] | None:
        """Return the scenarios that should contribute to the shared y-axis.

        - In *single* mode the active set is the list of currently-checked
          executed scenarios (from :meth:`_scan_scenarios`).  That list
          reflects the user's own statement of which scenarios are
          relevant for comparison, so it's the natural filter for the
          shared axis — and it updates the moment a checkbox is toggled,
          without needing any file rewrite.
        - In *comparison* mode we return the **viewer scenarios** set —
          the scenarios locked in at the last "Update view scenarios"
          press (i.e. the union currently materialised into the combined
          parquets).  Using this set rather than the currently-ticked
          subset in ``_comp_tree`` is what *freezes* the y-axis as the
          user toggles individual scenarios on/off.  See
          :meth:`_get_comparison_viewer_scenarios`.
        - In *network* / *dispatch* modes the override is not applicable;
          the caller skips it entirely so the return value is irrelevant.

        Returns ``None`` in unsupported modes / on internal errors so the
        caller can early-out rather than forwarding ``None`` to
        :func:`apply_manifest_to_plan` (which would silently union over
        every scenario in the manifest).
        """
        mode = self._mode.get()
        if mode == "single":
            try:
                scenarios = self._scan_scenarios()
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Failed to collect active scenarios for axis manifest",
                    exc_info=True,
                )
                return None
            return set(scenarios)
        if mode == "comparison":
            try:
                return set(self._get_comparison_viewer_scenarios())
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Failed to collect viewer scenarios for axis manifest",
                    exc_info=True,
                )
                return None
        return None

    def _get_comparison_viewer_scenarios(self) -> list[str]:
        """Return the *viewer scenarios* set for comparison mode.

        These are the scenarios locked in at the last "Update view
        scenarios" press — i.e. the set whose results are currently
        materialised into ``output_parquet_comparison/*.parquet``.  The
        canonical record is the ``scenarios`` list in
        ``output_parquet_comparison/_metadata.json``; we fall back to
        ``settings.comp_viewer_scenarios`` (which tracks the live tree
        state) only when the metadata is missing or unreadable, since
        that's the closest available approximation on a cold open.

        This set is **not** the currently-ticked subset in ``_comp_tree``
        — that's the *current scenarios*, which the caller toggles freely
        without changing the axis scope.
        """
        import json as _json

        meta_path = (
            project_paths.parquet_comparison_dir(self._project_path)
            / "_metadata.json"
        )
        if meta_path.is_file():
            try:
                with open(meta_path, encoding="utf-8") as f:
                    payload = _json.load(f)
                scenarios = payload.get("scenarios")
                if isinstance(scenarios, list):
                    return [str(s) for s in scenarios if isinstance(s, str)]
            except (OSError, _json.JSONDecodeError):
                logger.warning(
                    "Could not read comparison metadata at %s",
                    meta_path, exc_info=True,
                )
        # Fall back to the persisted viewer-tree state.
        return self._key_folders(list(self._settings.comp_viewer_scenarios))

    def _apply_axis_manifest(
        self, plan, result_key: str, sub_config: str,
    ) -> None:
        """Override a plan's subplot_y_ranges from the shared manifest.

        No-op when the manifest is missing or has no matching entry.
        Safe to call on every render — the override is a cheap dict
        lookup.  Mutates the plan in place before handing it to
        ``build_figure_from_plan`` so the call site doesn't need a new
        parameter.

        In *single* mode the override is filtered to the set of currently
        checked executed scenarios: as the user toggles checkboxes the
        next render naturally picks up a new union.

        In *comparison* mode the override is filtered to the **viewer
        scenarios** set (the scenarios locked in at the last "Update view
        scenarios" press — see :meth:`_get_comparison_viewer_scenarios`).
        That keeps the y-axis frozen while the user toggles individual
        scenarios on/off in the comparison tree: ticking changes
        visibility only, never axes.

        If :meth:`_get_axis_active_scenarios` returns ``None`` (network /
        dispatch mode, or an exception inside the helper) we skip the
        override entirely rather than forwarding ``None`` to
        :func:`apply_manifest_to_plan` — the latter treats ``None`` as
        "union over every scenario in the manifest", which would silently
        defeat the scoped filter.
        """
        if plan is None:
            return
        manifest = self._get_axis_manifest()
        if manifest is None:
            return
        active = self._get_axis_active_scenarios()
        if active is None:
            # Non-supported mode (or active-set lookup failed): the
            # caller shouldn't be using the shared-manifest override at
            # all.  See the docstring above for why we can't pass
            # ``None`` on through.
            return
        try:
            from flextool.plot_outputs.shared_manifest import (
                apply_manifest_to_plan,
            )
            apply_manifest_to_plan(
                plan, manifest, result_key, sub_config,
                scenarios=active,
            )
        except Exception:  # noqa: BLE001
            # Never let manifest application break the viewer — the
            # fallback is the plan's own per-scenario y-ranges.
            logger.warning(
                "Failed to apply axis manifest for %s/%s",
                result_key, sub_config, exc_info=True,
            )

    def _load_parquet(self, scenario: str, result_key: str) -> pd.DataFrame | None:
        """Load a parquet file for the given scenario and result_key.

        Per-scenario parquets have 'scenario' as the top column MultiIndex
        level (added at write time).  Strip it so the DataFrame matches the
        dimension rules in the plot config.  Caches the last loaded DataFrame.
        """
        cache_key = (scenario, result_key)
        if cache_key == self._parquet_cache_key and self._parquet_cache_df is not None:
            return self._parquet_cache_df
        path = project_paths.parquet_dir(self._project_path) / scenario / f"{result_key}.parquet"
        if not path.exists():
            return None
        df = read_lean_parquet(path)
        if isinstance(df.columns, pd.MultiIndex) and 'scenario' in df.columns.names:
            df = df.droplevel('scenario', axis=1)
        self._parquet_cache_key = cache_key
        self._parquet_cache_df = df
        return df

    def _load_break_times(self, scenario: str) -> "pd.MultiIndex | None":
        """The scenario's timeline break steps ``(period, time)``, cached per scenario; ``None`` when none."""
        if scenario in self._break_times_cache:
            return self._break_times_cache[scenario]
        from flextool.plot_outputs.format_helpers import load_timeline_breaks

        breaks = load_timeline_breaks(project_paths.parquet_dir(self._project_path) / scenario)
        result = breaks if len(breaks) else None
        self._break_times_cache[scenario] = result
        return result
