"""
Plot Outputs Orchestrator
=========================

Entry point for the plot_outputs module.

plot_dict_of_dataframes() — public entry point
  - Parses settings into PlotConfig
  - Computes the plans of every plot (the plan package) and draws the image files from them

prepare_plot_data() — public, returns Figures without saving
"""
import os
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import logging
from flextool import project_paths
from flextool.common_utils.viewer_failures import ViewerFailures
from flextool.plot_outputs.format_helpers import generate_split_filename, write_plot_data_csv
from flextool.plot_outputs.config import (
    PLOT_FIELD_NAMES, REMOVED_RESULT_TABLES, PlotConfig, _is_single_config, flatten_new_format,
)
from flextool.plot_outputs.color_template import plot_settings_write_plot_data

logger = logging.getLogger(__name__)
logging.getLogger('matplotlib.category').disabled = True
matplotlib.rcParams['axes.spines.top'] = False
matplotlib.rcParams['axes.spines.right'] = False


def _extract_period_weights(results_dict: dict):
    """Pull years_represented weights out of results_dict if present.

    Returns a Series (period → weight) when the frame has a single column,
    or a DataFrame (period × scenario) when the frame carries scenario in
    its column MultiIndex.  Returns None when the key is absent or empty.
    """
    df = results_dict.get('years_represented__d')
    if df is None or df.empty:
        return None
    # Drop the 'scenario' level on the row index if present (per-scenario parquets).
    if isinstance(df.index, pd.MultiIndex) and 'scenario' in df.index.names:
        df = df.droplevel('scenario')
    if isinstance(df.columns, pd.MultiIndex) and 'scenario' in df.columns.names:
        # Collapse the inner 'years_represented' level; keep scenario as cols.
        other_levels = [n for n in df.columns.names if n != 'scenario']
        wide = df.droplevel(other_levels, axis=1) if other_levels else df
        # Deduplicate identical scenario columns from any extra row-level leftovers.
        wide = wide.loc[:, ~wide.columns.duplicated()]
        return wide
    if df.shape[1] == 1:
        return df.iloc[:, 0]
    return df


def rows_window(cfg: PlotConfig, plot_rows: tuple[int, int] | None) -> tuple[int, int] | None:
    """*plot_rows* when the plot's time rows are cut to that window, else ``None``.

    Only a time chart without 'i' rows and without ``full_timeline`` is cut; the others draw all their rows
    (chunk averages, the full timeline).
    """
    dims = cfg.map_dimensions_for_plots
    rules = (dims[1] or '') if len(dims) >= 2 else ''
    if 't' in rules and 'i' not in rules and not cfg.full_timeline:
        return plot_rows
    return None


def prepare_plot_data(
    df: pd.DataFrame,
    plot_config: PlotConfig,
    plot_name: str = '',
    plot_rows: tuple[int, int] = (0, 167),
    break_times: pd.MultiIndex | None = None,
    only_file_index: int | None = None,
    period_weights=None,
    color_path: Path | None = None,
    keep_plot_data: bool = False,
    result_key: str | None = None,
    unit_ctx=None,
) -> tuple[list[tuple[str, plt.Figure]], int]:
    """The figures of the plans of one result with one plot configuration, as the result viewer draws them; the time
    charts over the rows *plot_rows*.

    Returns ``(figures, number of files)`` where figures is a list of (title, Figure) pairs, one per file; with
    *only_file_index*, that file only.  Figures are NOT saved or closed; the caller is responsible for that.
    With *keep_plot_data*, each Figure carries the data drawn into it as ``flextool_plot_batch`` (see
    :func:`format_helpers.write_plot_data_csv`).  The unit tokens of the axis labels are filled for MWh, or per subplot
    from the nodes of *result_key*'s data when *unit_ctx* (a :class:`~flextool.process_outputs._output_meta.UnitContext`,
    or one per compared scenario) has a node in another unit (:mod:`flextool.plot_outputs.unit_labels`).
    """
    from flextool.plot_outputs.plan import compute_member_plans
    from flextool.plot_outputs.plan._render import build_figure_from_plan, file_title, subplot_tables

    if df.empty:
        return [], 0
    cfg = plot_config
    plans = compute_member_plans(df, cfg, plot_name or cfg.plot_name or 'plot', break_times, period_weights, color_path,
                                 result_key, unit_ctx)
    files = [(plan, i) for plan in plans for i in range(plan.total_file_count)]
    window = rows_window(cfg, plot_rows)
    figures = []
    for number, (plan, i) in enumerate(files):
        if only_file_index is not None and number != only_file_index:
            continue
        fig = build_figure_from_plan(plan, i, window)
        if fig is None:
            continue
        if keep_plot_data:
            fig.flextool_plot_batch = subplot_tables(
                plan, plan.file_batches[i], slice(None) if window is None else slice(*window))
        figures.append((file_title(plan, i), fig))
    return figures, len(files)


def plot_data_wanted(write_plot_data: bool, color_path: Path | None) -> bool:
    """Whether to write the plotted data as CSV: the flag, or ``write_plot_data: true`` in the plot settings file."""
    if write_plot_data:
        return True
    return plot_settings_write_plot_data(color_path)


def plot_dict_of_dataframes(results_dict, plot_dir, plot_settings,
        active_settings=('default',), plot_rows=(0, 167), delete_existing_plots=True,
        plot_file_format='png', only_first_file=False,
        break_times: pd.MultiIndex | None = None,
        color_path: Path | None = None,
        write_plot_data: bool = False,
        unit_ctx=None):
    """
    Plot dataframes from a dictionary according to key suffixes.

    Args:
        results_dict: Dictionary of pandas DataFrames
        plot_dir: Directory to save PNG files
        plot_settings: Dict mapping result keys to plot configuration
        active_settings: List of named configs to activate (default ['default'])
        plot_rows: Row slice to apply for time-series plots
        delete_existing_plots: If True, delete all existing plots in plot_dir (default True)
        write_plot_data: Also write the data drawn in each plot file as a CSV with the same stem.  Also on when
            the plot settings file at *color_path* has a top-level ``write_plot_data: true``.
        unit_ctx: The run's UnitContext (or one per compared scenario): the axis labels' unit tokens follow the
            nodes' unit_of_measure (see plot_outputs.unit_labels); None fills them for MWh.
    """
    write_plot_data = plot_data_wanted(write_plot_data, color_path)

    # Flatten new-format entries (entry-name grouping) to flat result_key mapping
    plot_settings = flatten_new_format(plot_settings)

    # Extract period weights once (for 'y'/'z' rules).  Accept either a Series
    # (period → years) for single-scenario data, or a DataFrame with 'scenario'
    # as the column level for combined/comparison data.
    period_weights = _extract_period_weights(results_dict)

    # Empty plot dir if requested
    if delete_existing_plots:
        for filename in os.listdir(plot_dir):
            file_path = os.path.join(plot_dir, filename)
            if filename == 'config.yaml':
                continue
            if os.path.isfile(file_path):
                os.remove(file_path)

    skipped_files = 0  # track files not plotted due to only_first_file

    # Plot keys without results: one Note line for all (W-0406), the full list in the debug log.  A removed table
    # had its own W-0407 (flatten_new_format).
    missing = [key for key in plot_settings if key not in results_dict and key not in REMOVED_RESULT_TABLES]
    if missing:
        from flextool import run_warnings
        run_warnings.note("W-0406", missing)

    for key in plot_settings:
        if key not in results_dict:
            continue
        df_orig = results_dict[key]
        if df_orig.empty:
            continue

        # Collect active configs for this key
        chosen_settings = []
        entry = plot_settings[key]
        if _is_single_config(entry):
            if 'default' in active_settings:
                chosen_settings.append(('default', entry))
        else:
            for setting_name, setting in entry.items():
                if setting_name in active_settings:
                    chosen_settings.append((setting_name, setting))

        for setting_name, setting in chosen_settings:
            # Parse raw dict into typed PlotConfig; warn about unknown keys
            # Backward compat: map old 'axis_scale_min_max' key to 'axis_bounds'
            # _entry_name is injected by flatten_new_format, not a PlotConfig field
            entry_name = setting.pop('_entry_name', None)
            unknown_keys = [k for k in setting if k not in PLOT_FIELD_NAMES]
            if unknown_keys:
                logging.warning(
                    f"Plot config '{key}': ignoring unknown setting(s): "
                    f"{', '.join(repr(k) for k in unknown_keys)}"
                )
            filtered = {k: v for k, v in setting.items() if k in PLOT_FIELD_NAMES}
            if 'axis_scale_min_max' in filtered and 'axis_bounds' not in filtered:
                filtered['axis_bounds'] = filtered.pop('axis_scale_min_max')
            elif 'axis_scale_min_max' in filtered:
                del filtered['axis_scale_min_max']
            variant = filtered.pop('variant', None)
            cfg = PlotConfig(**filtered)

            # Plot title: explicit plot_name > entry name > result key
            plot_name = cfg.plot_name or entry_name or key

            # Filename: use plot_name, append variant to avoid collisions
            # between e.g. period bars (_p) and totals (_a)
            if variant and not cfg.plot_name:
                file_name = f"{plot_name}_{variant}"
            else:
                file_name = plot_name

            # Use prepare_plot_data for the core logic
            figures, _total_count = prepare_plot_data(
                df_orig, cfg,
                plot_name=plot_name,
                plot_rows=plot_rows,
                break_times=break_times,
                period_weights=period_weights,
                color_path=color_path,
                keep_plot_data=write_plot_data,
                result_key=key,
                unit_ctx=unit_ctx,
            )

            if only_first_file and len(figures) > 1:
                skipped_files += len(figures) - 1
                figures = figures[:1]

            # Save each figure to disk
            for fig_idx, (fig_title, fig) in enumerate(figures, start=1):
                filepath = generate_split_filename(
                    file_name, plot_dir, plot_file_format,
                    file_idx=fig_idx if len(figures) > 1 else None,
                    needs_split=(len(figures) > 1),
                )
                fig.savefig(filepath)
                if write_plot_data:
                    write_plot_data_csv(fig, filepath)
                plt.close(fig)

    if only_first_file and skipped_files > 0:
        logger.warning(
            "'Just one file per plot' active \u2014 %d file(s) not plotted.", skipped_files
        )


def compute_all_plot_plans(
    results_dict: dict,
    plot_settings: dict,
    output_dir,
    active_settings=None,
    plot_rows: tuple = (0, 167),
    break_times=None,
    strip_scenario_level: bool = True,
    color_path: Path | None = None,
    unit_ctx=None,
    failures: ViewerFailures | None = None,
) -> None:
    """Compute and save PlotPlans for all results.

    A result whose plans fail, or the availability list failing, is collected in *failures* and the other results
    go on; without *failures* (a caller with nothing else to write) the collected failures are raised at the end
    (:class:`~flextool.common_utils.viewer_failures.ViewerFilesFailed`).

    *unit_ctx* (the run's UnitContext, or one per compared scenario) fills
    the axis labels' unit tokens from the nodes' unit_of_measure.

    Called after scenario runs / comparison builds so that the viewer
    can load pre-computed plans instead of re-running dimension rules.
    Also writes an ``_availability.json`` manifest listing all
    (result_key, sub_config) pairs that produced valid plans.

    For per-scenario runs (``output_dir`` sits inside
    ``<project>/output_parquet/<scenario>/``) the function also folds the
    resulting subplot y-ranges into a cross-scenario axis-bounds manifest
    at ``<project>/output_parquet/_axis_bounds.json`` so the viewer
    can keep the y-axis stable when switching scenarios.  Comparison /
    cross-scenario output dirs (which don't live under ``output_parquet/``)
    don't need the shared manifest and skip this step.
    """
    import json
    import tempfile
    from pathlib import Path
    from flextool.plot_outputs.plan import compute_plot_plans_for_result
    from flextool.plot_outputs.shared_manifest import ManifestAccumulator

    # Flatten new-format entries (entry-name grouping) to flat result_key mapping
    plot_settings = flatten_new_format(plot_settings)

    # Extract period weights once for 'y'/'z' rule support
    period_weights = _extract_period_weights(results_dict)

    output_dir = Path(output_dir)
    plan_dir = output_dir / "plot_plans"

    # Clean old plans so stale files from previous runs don't linger
    if plan_dir.is_dir():
        import shutil
        shutil.rmtree(plan_dir)
    plan_dir.mkdir(parents=True, exist_ok=True)

    # Decide whether this batch should contribute to the shared axis-bounds
    # manifest.  Only per-scenario output_dirs (parent named ``output_parquet``)
    # get a ManifestAccumulator — comparison dirs have their own axis logic and
    # don't participate in the cross-scenario stability concern.
    #
    # The scenario name is the on-disk folder name (``output_dir.name``),
    # which matches the keys the GUI's ExecutedScenarioManager uses
    # (the bare scenario name when this source owns it, or
    # ``<scenario>_<source_number>`` when another source does).
    manifest_accumulator = None
    manifest_scenario_name: str | None = None
    if output_dir.parent.name == project_paths.name(project_paths.PARQUET):
        # project_path is two levels up: <project>/output_parquet/<scenario>
        project_path = output_dir.parent.parent
        manifest_scenario_name = output_dir.name
        try:
            manifest_accumulator = ManifestAccumulator(project_path)
        except Exception as exc:
            logger.warning(
                "Failed to initialise shared axis-bounds accumulator: %s", exc,
            )
            manifest_accumulator = None
            manifest_scenario_name = None

    available: list[list[str]] = []
    collected = failures if failures is not None else ViewerFailures(f"the plot plans in {output_dir}")

    for key, df in results_dict.items():
        if key not in plot_settings or df.empty:
            continue
        # Strip the scenario column MultiIndex level for per-scenario plans
        # (per-scenario parquets have it from write_outputs).
        # Comparison plans keep the scenario level — the config expects it.
        if strip_scenario_level and isinstance(df.columns, pd.MultiIndex) and 'scenario' in df.columns.names:
            df = df.droplevel('scenario', axis=1)
        with collected.item(f"the plot plans of '{key}'"):
            pairs = compute_plot_plans_for_result(
                df, key, plot_settings, plan_dir,
                plot_rows, break_times, active_settings,
                period_weights=period_weights,
                manifest_accumulator=manifest_accumulator,
                manifest_scenario_name=manifest_scenario_name,
                color_path=color_path,
                unit_ctx=unit_ctx,
            )
            available.extend([k, s] for k, s in pairs)

    # Write availability manifest atomically (write to temp, then rename)
    plan_dir.mkdir(parents=True, exist_ok=True)
    avail_path = plan_dir / "_availability.json"
    with collected.item("the plot plan list (_availability.json)"):
        fd, tmp_path = tempfile.mkstemp(
            dir=str(plan_dir), prefix="_avail_", suffix=".tmp",
        )
        try:
            with open(fd, "w", encoding='utf-8') as f:
                json.dump({"available": available}, f)
            Path(tmp_path).replace(avail_path)
        except BaseException:
            Path(tmp_path).unlink(missing_ok=True)
            raise

    # Write the cross-scenario axis-bounds manifest (only populated for
    # per-scenario runs — see manifest_accumulator setup above).
    if manifest_accumulator is not None:
        manifest_accumulator.write()

    if failures is None:
        collected.raise_collected()
