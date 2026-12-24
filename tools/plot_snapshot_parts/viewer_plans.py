"""The plans the result viewer computes in memory, made by the viewer's own methods.

The viewer's window is never built (no Tk display is needed): a bare ``ResultViewer`` gets the state its plan methods
read, and the method that shows a plot runs until its plan is ready.  Covered:

``comparison``
    Every plot of the plot tree in comparison mode (``_display_comparison``): the union of the scenarios' result files,
    the derived settings, breaks, units, period weights, ``compute_live_plan`` and the shared axis bounds.
``<scenario>``
    Every plot of one scenario computed in memory (``_display_from_parquet`` when a plot-settings edit asks for a
    recompute, or no plan was saved).
``<scenario>_saved``
    The same from the plan the run saved, recoloured from the current plot settings, with the shared axis bounds.

Not covered, since it needs the window: which scenarios are ticked (all are), the page and time-window controls, fitting
to the plot area, drawing to the canvas, and dispatch mode (its frames are not plans).
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path


class _PlanReady(BaseException):
    """Stops a display method once its plan is ready; not an ``Exception``, which the viewer shows as a message."""


class _Canvas:
    """Takes the place of the plot canvas: keeps the message shown instead of a plot."""
    message = ""

    def show_message(self, text: str) -> None:
        self.message = text


class _Value:
    def __init__(self, value) -> None:
        self.value = value

    def get(self):
        return self.value


def _viewer(project: Path, scenarios: list[str], mode: str, config: Path):
    from flextool.gui.result_viewer import ResultViewer

    def plan_ready(_rows: int) -> None:
        raise _PlanReady

    viewer = ResultViewer.__new__(ResultViewer)
    viewer.__dict__.update(
        _project_path=project, _single_config_path=config, _mode=_Value(mode), _plot_canvas=_Canvas(),
        _get_config_path_for_mode=lambda: config, _get_comparison_viewer_scenarios=lambda: list(scenarios),
        _get_comparison_scenarios=lambda: list(scenarios), _scan_scenarios=lambda: list(scenarios),
        _update_time_range=plan_ready, _update_file_nav=lambda: None, _cancel_placeholder=lambda: None,
        _break_times_cache={}, _period_weights_cache={}, _unit_ctx_cache={}, _parquet_cache_key=("", ""),
        _parquet_cache_df=None, _axis_manifest=None, _axis_manifest_mtime=0.0, _live_plan=None,
        _live_plan_key=("", "", ""), _force_plan_recompute=False, _render_gen=0, _file_index=0, _file_count=1)
    return viewer


def viewer_plans(project: Path, scenarios: list[str], config: Path) -> Iterator[tuple[str, str, str, object]]:
    """``(set, result key, sub-config, plan)`` of every plot in the viewer's plot tree, the sets as in the module text;
    the message the viewer shows (a text) in place of the plan where it has none."""
    from flextool.gui.plot_config_reader import parse_plot_config

    plots = [(entry, variant) for group in parse_plot_config(config).groups for entry in group.entries
             for variant in entry.variants]

    def shown(viewer, display, *args) -> object:
        viewer._plot_canvas.message = ""
        viewer._clear_live_plan()
        try:
            display(*args)
        except _PlanReady:
            return viewer._live_plan
        if not viewer._plot_canvas.message:
            raise RuntimeError(f"the viewer neither computed a plan nor showed a message: {display.__name__}{args}")
        return viewer._plot_canvas.message

    viewer = _viewer(project, scenarios, "comparison", config)
    for entry, variant in plots:
        yield ("comparison", variant.result_key, variant.sub_config,
               shown(viewer, viewer._display_comparison, entry, variant))
    for scenario in scenarios:
        viewer = _viewer(project, scenarios, "single", config)
        for saved in (False, True):
            for entry, variant in plots:
                viewer._force_plan_recompute = not saved
                yield (f"{scenario}_saved" if saved else scenario, variant.result_key, variant.sub_config,
                       shown(viewer, viewer._display_from_parquet, scenario, entry, variant))
