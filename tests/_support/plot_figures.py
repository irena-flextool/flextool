"""The plots of hand-made pandas tables, through the functions that plot the results of a run."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.format_helpers import break_pairs
from flextool.plot_outputs.orchestrator import (
    compute_all_plot_plans, file_figures, plot_data_wanted, rows_window, write_plot_files,
)
from flextool.plot_outputs.plan import PlotPlan, compute_live_plan
from flextool.plot_outputs.plan._members import member_plans
from flextool.process_outputs._plot_frames import long_table, plot_tables


def year_weights(weights: pd.Series | pd.DataFrame | None) -> pl.DataFrame | None:
    """The years each period (index) represents as the 'y' / 'z' rules take them; a frame has a column per scenario."""
    if weights is None:
        return None
    if isinstance(weights, pd.Series):
        weights = weights.to_frame("")
    return pl.DataFrame([(str(period), str(scenario), float(years)) for scenario in weights
                         for period, years in weights[scenario].items()],
                        schema={"period": pl.String, "scenario": pl.String, "weight": pl.Float64}, orient="row")


def live_plan(df: pd.DataFrame, cfg: PlotConfig, plot_name: str, break_times=None, period_weights=None, color_path=None,
              result_key: str | None = None, unit_ctx=None) -> PlotPlan | None:
    """``compute_live_plan`` of the result table *df*."""
    return compute_live_plan(long_table(df), cfg, plot_name, break_times, year_weights(period_weights), color_path,
                             result_key, unit_ctx)


def file_member_plans(df: pd.DataFrame, cfg: PlotConfig, plot_name: str = "plot", break_times=None, period_weights=None,
                      color_path=None, result_key: str | None = None, unit_ctx=None) -> list[PlotPlan]:
    """The plans of the result table *df* plotted with *cfg*, one per file member."""
    return [plan for _, plan in member_plans(
        long_table(df), cfg, plot_name, breaks=break_pairs(break_times), weights=year_weights(period_weights),
        color_path=color_path, result_key=result_key, unit_ctx=unit_ctx) or []]


def result_figures(df: pd.DataFrame, cfg: PlotConfig, plot_name: str = "plot", plot_rows=(0, 167), break_times=None,
                   period_weights=None, color_path=None, keep_plot_data: bool = False, result_key: str | None = None,
                   unit_ctx=None) -> list[tuple]:
    """``(title, figure)`` of every image file of the result table *df* plotted with *cfg*."""
    plans = file_member_plans(df, cfg, plot_name, break_times, period_weights, color_path, result_key, unit_ctx)
    return list(file_figures(plans, rows_window(cfg, plot_rows), keep_plot_data))


def save_plans(results: dict, settings: dict, output_dir: Path, **options) -> Path:
    """Save the plans of the pandas *results* for the viewer; returns the folder of the plans."""
    compute_all_plot_plans(plot_tables(results), settings, output_dir, **options)
    return Path(output_dir) / "plot_plans"


def write_plots(results: dict, plot_dir: str, settings: dict, active_settings=("default",), color_path=None,
                break_times=None, unit_ctx=None, write_plot_data: bool = False, **options) -> None:
    """Write the image files of the pandas *results*, as a run without parquet output does; *options* of
    ``write_plot_files``."""
    plots = compute_all_plot_plans(plot_tables(results), settings, active_settings=active_settings, color_path=color_path,
                                   break_times=break_times, unit_ctx=unit_ctx)
    write_plot_files(plots, plot_dir, write_plot_data=plot_data_wanted(write_plot_data, color_path), **options)
