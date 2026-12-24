"""
Plot Outputs Orchestrator
=========================

compute_all_plot_plans() — the plans of every plot, computed once: saved for the result viewer, and returned for the image
files

write_plot_files() — the image files, drawn from those plans
"""
import json
import logging
import os
import tempfile
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from flextool import project_paths
from flextool._atomic_write import retry_sharing
from flextool.common_utils.viewer_failures import ViewerFailures
from flextool.plot_outputs.color_template import plot_settings_write_plot_data
from flextool.plot_outputs.config import (
    REMOVED_RESULT_TABLES, PlotConfig, _is_single_config, flatten_new_format, plot_config, unknown_settings,
)
from flextool.plot_outputs.dimension_rules import period_weights, uses_year_weights
from flextool.plot_outputs.format_helpers import generate_split_filename, write_plot_data_csv
from flextool.plot_outputs.long_table import LongTable
from flextool.plot_outputs.plan import PlotPlan, build_figure_from_plan
from flextool.plot_outputs.plan._render import file_title, subplot_tables
from flextool.plot_outputs.shared_manifest import ManifestAccumulator

#: The result table with the years each period represents.
YEARS_TABLE = 'years_represented__d'

logger = logging.getLogger(__name__)
logging.getLogger('matplotlib.category').disabled = True
matplotlib.rcParams['axes.spines.top'] = False
matplotlib.rcParams['axes.spines.right'] = False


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


def file_figures(plans: list[PlotPlan], window: tuple[int, int] | None = None, keep_plot_data: bool = False,
                 ) -> Iterator[tuple[str, plt.Figure]]:
    """``(title, figure)`` of every image file of *plans* (the plans of one plot, one per file member) that has something to
    draw; time charts over the rows *window* (:func:`rows_window`).  The caller saves and closes the figures.

    With *keep_plot_data*, each figure carries the data drawn into it as ``flextool_plot_batch`` (see
    :func:`~flextool.plot_outputs.format_helpers.write_plot_data_csv`)."""
    rows = slice(None) if window is None else slice(*window)
    for plan in plans:
        for i, batch in enumerate(plan.file_batches):
            fig = build_figure_from_plan(plan, i, window)
            if fig is None:
                continue
            if keep_plot_data:
                fig.flextool_plot_batch = subplot_tables(plan, batch, rows)
            yield file_title(plan, i), fig


def plot_data_wanted(write_plot_data: bool, color_path: Path | None) -> bool:
    """Whether to write the plotted data as CSV: the flag, or ``write_plot_data: true`` in the plot settings file."""
    if write_plot_data:
        return True
    return plot_settings_write_plot_data(color_path)


class PlotFiles(NamedTuple):
    """What the image files of one plot are drawn from: their name (without number and extension), the configuration (whose
    time charts are cut to the rows shown, :func:`rows_window`), and the plans, one per file member."""

    name: str
    cfg: PlotConfig
    plans: list[PlotPlan]


def write_plot_files(plots: Collection[PlotFiles], plot_dir: str, plot_rows: tuple[int, int] = (0, 167),
                     delete_existing_plots: bool = True, plot_file_format: str = 'png', only_first_file: bool = False,
                     write_plot_data: bool = False, failures: ViewerFailures | None = None) -> None:
    """Draw the image files of *plots* (:func:`compute_all_plot_plans`) into the folder *plot_dir*.

    When there is no plot because their plans failed (*failures*), the image files of an earlier run stay.  A plot that
    cannot be drawn does not stop the others: it is collected in *failures*, as is each file of an earlier run that cannot
    be deleted (on Windows, open in another program); without *failures* they are raised at the end.

    Args:
        plot_rows: The rows (steps) a time chart is cut to
        delete_existing_plots: Empty the folder of files first (``config.yaml`` stays)
        only_first_file: Only the first file of each plot
        write_plot_data: Also write the data drawn in each file as a CSV with the same stem (:func:`plot_data_wanted`)
    """
    collected = failures if failures is not None else ViewerFailures(f"the plots in {plot_dir}")
    if not plots and collected.failures:
        logger.warning("No plot could be drawn (errors above); image files in %s are those of an earlier run.", plot_dir)
        return
    kept: dict[Path, OSError] = {}      # the files of an earlier run that could not be deleted
    if delete_existing_plots:
        for path in Path(plot_dir).iterdir():
            if path.name != 'config.yaml' and path.is_file():
                try:
                    retry_sharing(path.unlink, missing_ok=True)
                except OSError as exc:
                    kept[path] = exc

    skipped_files = 0
    for name, cfg, plans in plots:
        with collected.item(f"the image files of the plot '{name}'"):
            drawn = file_figures(plans, rows_window(cfg, plot_rows), write_plot_data)
            if only_first_file:
                figures = list(islice(drawn, 1))
                skipped_files += max(0, sum(plan.total_file_count for plan in plans) - 1)
            else:
                figures = list(drawn)
            for fig_idx, (_title, fig) in enumerate(figures, start=1):
                filepath = Path(generate_split_filename(
                    name, plot_dir, plot_file_format,
                    file_idx=fig_idx if len(figures) > 1 else None,
                    needs_split=(len(figures) > 1),
                ))
                try:
                    fig.savefig(filepath)
                except BaseException:
                    if filepath not in kept:            # half a picture
                        filepath.unlink(missing_ok=True)
                    raise
                kept.pop(filepath, None)
                if write_plot_data:
                    write_plot_data_csv(fig, filepath)
                plt.close(fig)
    for path, exc in kept.items():
        with collected.item(f"a plot folder without '{path.name}' (a file of an earlier run, still beside the new ones)"):
            raise exc

    if skipped_files:
        logger.warning("'Just one file per plot' active \u2014 %d file(s) not plotted.", skipped_files)
    if failures is None:
        collected.raise_collected()


def _plot_files(plot_settings: dict, plans: dict[tuple[str, str], list[PlotPlan]]) -> list[PlotFiles]:
    """The *plans* per (result key, configuration name) as the image files are drawn: in the order of the settings."""
    out = []
    for key, entry in plot_settings.items():
        for name, setting in _configurations(entry).items():
            if (key, name) not in plans:
                continue
            if unknown := unknown_settings(setting):
                logger.warning("Plot config '%s': ignoring unknown setting(s): %s", key, ', '.join(map(repr, unknown)))
            # File name: explicit plot_name > entry name > result key; the variant keeps e.g. the period bars (_p) and the
            # totals (_a) of one plot apart.
            file_name = setting.get('plot_name') or setting.get('_entry_name') or key
            if setting.get('variant') and not setting.get('plot_name'):
                file_name = f"{file_name}_{setting['variant']}"
            out.append(PlotFiles(file_name, plot_config(setting), plans[key, name]))
    return out


def compute_all_plot_plans(
    tables: Mapping[str, Callable[[], LongTable | None]],
    plot_settings: dict,
    output_dir: Path | str | None = None,
    active_settings: Collection[str] = (),
    break_times: Iterable[tuple] | None = None,
    color_path: Path | None = None,
    unit_ctx=None,
    failures: ViewerFailures | None = None,
) -> list[PlotFiles]:
    """Compute the plans of all results once: save them for the result viewer in *output_dir*, and return those of the
    configurations named in *active_settings* for the image files (:func:`write_plot_files`).

    *tables* has per result key a function that makes its long table (``None``: nothing to plot), so that only one table at
    a time is in long form.  Without *output_dir* nothing is saved, and only the active configurations are computed.

    A failure costs what failed: a plot that cannot be planned, a plan that cannot be saved (its image is drawn all the
    same), the availability list, the value ranges.  Without the years of the periods, the plots that weight with them are
    left out.  Each failure is collected in *failures*; without it (a caller with nothing else to write) they are raised at
    the end (:class:`~flextool.common_utils.viewer_failures.ViewerFilesFailed`).

    *unit_ctx* (the run's UnitContext, or one per compared scenario) fills
    the axis labels' unit tokens from the nodes' unit_of_measure (see plot_outputs.unit_labels); None fills them for MWh.
    *break_times*: the ``(period, step)`` pairs at which a new time block starts.

    In *output_dir* an ``_availability.json`` manifest lists all
    (result_key, sub_config) pairs that produced valid plans.

    For per-scenario runs (``output_dir`` sits inside
    ``<project>/output_parquet/<scenario>/``) the function also folds the
    resulting subplot y-ranges into a cross-scenario axis-bounds manifest
    at ``<project>/output_parquet/_axis_bounds.json`` so the viewer
    can keep the y-axis stable when switching scenarios.  Comparison /
    cross-scenario output dirs (which don't live under ``output_parquet/``)
    don't need the shared manifest and skip this step.
    """
    from flextool.plot_outputs.plan import config_plans, save_config_plans

    # Flatten new-format entries (entry-name grouping) to flat result_key mapping
    plot_settings = flatten_new_format(plot_settings)
    if active_settings:
        # Plot keys without results: one Note line for all (W-0406), the full list in the debug log.  A removed table
        # had its own W-0407 (flatten_new_format).
        missing = [key for key in plot_settings if key not in tables and key not in REMOVED_RESULT_TABLES]
        if missing:
            from flextool import run_warnings
            run_warnings.note("W-0406", missing)

    collected = failures if failures is not None else ViewerFailures(f"the plot plans in {output_dir}")
    plan_dir = manifest = scenario = None
    if output_dir is not None:
        plan_dir = Path(output_dir) / "plot_plans"
        with collected.item(f"the folder of the plot plans, emptied of an earlier run's ({plan_dir})"):
            _empty_plan_dir(plan_dir)
        if not plan_dir.is_dir():
            plan_dir = None                 # reported above: nothing can be saved, the images are drawn all the same
        manifest, scenario = _axis_manifest(Path(output_dir))
    # The years of the periods, for the 'y' / 'z' rules
    weights, years_read = None, False
    with collected.item(f"the years of the periods ({YEARS_TABLE}), and the plots that weight with them"):
        weights = period_weights(tables[YEARS_TABLE]()) if YEARS_TABLE in tables else None
        years_read = True

    available: list[tuple[str, str]] = []
    drawn: dict[tuple[str, str], list[PlotPlan]] = {}
    for key, make_table in tables.items():
        entry = plot_settings.get(key)
        if not isinstance(entry, dict):
            continue
        settings = {name: setting for name, setting in _configurations(entry).items()
                    if isinstance(setting, dict) and (plan_dir is not None or name in active_settings)}
        table = None
        with collected.item(f"the table '{key}' for its plots"):
            table = make_table() if settings else None
        if table is None:
            continue
        for name, setting in settings.items():
            what = "plot plan and image files" if name in active_settings else "plot plan"
            with collected.item(f"the {what} of '{key}', configuration '{name}'"):
                if not years_read and uses_year_weights(plot_config(setting)):
                    continue
                plans = config_plans(table, key, name, setting, break_times=break_times, period_weights=weights,
                                     color_path=color_path, unit_ctx=unit_ctx)
                if plans is None:
                    continue
                if name in active_settings:
                    drawn[key, name] = [plan for _, plan in plans]
                if plan_dir is not None:
                    available += save_config_plans(plans, plan_dir, key, name, collected, manifest, scenario)

    if plan_dir is not None:
        with collected.item("the plot plan list (_availability.json)"):
            _write_availability(plan_dir, available)
    if manifest is not None:
        with collected.item("the value ranges shared by the scenarios' plots (_axis_bounds.json)"):
            manifest.write()

    if failures is None:
        collected.raise_collected()
    return _plot_files(plot_settings, drawn)


def _configurations(entry: dict) -> dict:
    """The plot configurations of a result in the flat plot settings, by name."""
    return {'default': entry} if _is_single_config(entry) else entry


def _empty_plan_dir(plan_dir: Path) -> None:
    """Make the folder *plan_dir* of the plot plans, without the files of an earlier run.  A file that cannot be removed does
    not keep the others; the first such error is raised at the end."""
    plan_dir.mkdir(parents=True, exist_ok=True)
    first = None
    for path in plan_dir.iterdir():
        try:
            path.unlink()
        except OSError as exc:
            first = first or exc
    if first is not None:
        raise first


def _axis_manifest(output_dir: Path) -> tuple[ManifestAccumulator | None, str | None]:
    """``(shared axis-bounds manifest, scenario name)`` when *output_dir* is the result folder of a scenario (its parent is
    ``output_parquet``), else ``(None, None)``: a comparison has its own axis logic.

    The scenario name is the on-disk folder name, which matches the keys the GUI's ExecutedScenarioManager uses (the bare
    scenario name when this source owns it, or ``<scenario>_<source_number>`` when another source does)."""
    if output_dir.parent.name != project_paths.name(project_paths.PARQUET):
        return None, None
    try:
        return ManifestAccumulator(output_dir.parent.parent), output_dir.name
    except Exception as exc:
        logger.warning("Failed to initialise shared axis-bounds accumulator: %s", exc)
        return None, None


def _write_availability(plan_dir: Path, available: list[tuple[str, str]]) -> None:
    """Write ``_availability.json`` atomically (to a temporary file, then renamed)."""
    plan_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(plan_dir), prefix="_avail_", suffix=".tmp")
    try:
        with open(fd, "w", encoding='utf-8') as f:
            json.dump({"available": available}, f)
        Path(tmp_path).replace(plan_dir / "_availability.json")
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise
