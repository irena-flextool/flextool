"""The figures of the image files of one plot, as ``plot_dict_of_dataframes`` draws them."""
from __future__ import annotations

import pandas as pd

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.orchestrator import file_figures, rows_window
from flextool.plot_outputs.plan import compute_member_plans


def result_figures(df: pd.DataFrame, cfg: PlotConfig, plot_name: str = "plot", plot_rows=(0, 167), break_times=None,
                   period_weights=None, color_path=None, keep_plot_data: bool = False, result_key: str | None = None,
                   unit_ctx=None) -> list[tuple]:
    """``(title, figure)`` of every image file of the result table *df* plotted with *cfg*."""
    plans = compute_member_plans(df, cfg, plot_name, break_times, period_weights, color_path, result_key, unit_ctx)
    return list(file_figures(plans, rows_window(cfg, plot_rows), keep_plot_data))
