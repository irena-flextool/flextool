"""
Plot Outputs Module
===================

Entry point : orchestrator.compute_all_plot_plans(), orchestrator.write_plot_files()
Config      : config.PlotConfig, config.DIMENSION_RULES
Line plots  : plot_lines
Bar charts  : plot_bars  (figures), plot_bars_detail (the bars of a subplot)
Plans       : plan (what a plot shows, saved for the result viewer; the image files are drawn from it)
Shared util : subplot_helpers, axis_helpers, legend_helpers, format_helpers
Performance : perf
"""
from flextool.plot_outputs.orchestrator import compute_all_plot_plans, write_plot_files

__all__ = ['compute_all_plot_plans', 'write_plot_files']
