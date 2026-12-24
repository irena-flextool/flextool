"""
Plot Outputs Module
===================

Entry point : orchestrator.plot_dict_of_dataframes()
Config      : config.PlotConfig, config.DIMENSION_RULES
Line plots  : plot_lines
Bar charts  : plot_bars  (figures), plot_bars_detail (the bars of a subplot)
Plans       : plan (what a plot shows, saved for the result viewer; the image files are drawn from it)
Shared util : subplot_helpers, axis_helpers, legend_helpers, format_helpers
Performance : perf
"""
from flextool.plot_outputs.orchestrator import plot_dict_of_dataframes, compute_all_plot_plans

__all__ = ['plot_dict_of_dataframes', 'compute_all_plot_plans']
