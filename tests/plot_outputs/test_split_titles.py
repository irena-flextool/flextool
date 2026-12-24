"""Titles and labels of time charts split into subplots and files, alike in the PNGs and the result viewer.

One node with four units a..d, two steps; at most one line per subplot (four subplots) or three subplots per file.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from flextool.plot_outputs.config import PlotConfig
from tests._support.plot_figures import result_figures
from flextool.plot_outputs.plan import build_figure_from_plan
from tests._support.plot_figures import live_plan

INDEX = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])


def _table() -> pd.DataFrame:
    columns = pd.MultiIndex.from_product([["n"], list("abcd")], names=["node", "unit"])
    return pd.DataFrame([[1.0, 2, 3, 4], [5, 6, 7, 8]], index=INDEX, columns=columns)


def _figures(cfg: PlotConfig, df: pd.DataFrame | None = None, key: str | None = None) -> list:
    """The figures of the PNGs, after a check that the result viewer's have the same titles and labels."""
    df = _table() if df is None else df
    plan = live_plan(df, cfg, "Flows", result_key=key)
    shown = [build_figure_from_plan(plan, i, (0, 2)) for i in range(plan.total_file_count)]
    written = [fig for _, fig in result_figures(df, cfg, "Flows", result_key=key)]
    assert [_texts(f) for f in shown] == [_texts(f) for f in written]
    return written


def _texts(fig) -> tuple:
    return fig.get_suptitle(), [(ax.get_title(), ax.get_ylabel()) for ax in fig.axes]


@pytest.mark.parametrize(("rules", "titles"), [
    ("tt_ml", ["1/2", "2/2"]),                  # no subplot level: the parts are numbered
    ("tt_ul", ["n_1", "n_2"])])                 # a subplot of node n split in two
def test_titles_of_the_parts_of_a_subplot(rules, titles):
    fig, = _figures(PlotConfig(map_dimensions_for_plots=["dt_ee", rules], max_items_per_plot=2))
    assert [ax.get_title() for ax in fig.axes] == titles


def test_a_chart_of_several_files_says_which_file_it_is():
    cfg = PlotConfig(map_dimensions_for_plots=["dt_ee", "tt_mu"], max_subplots_per_file=3)
    first, second = _figures(cfg)
    assert first.get_suptitle() == "Flows ('node' summed) (1/2)" and len(first.axes) == 3
    assert second.get_suptitle() == "Flows ('node' summed) (2/2)" and len(second.axes) == 1


def test_files_are_counted_within_a_file_member():
    """Files per node (n1 with three units, n2 with one), two subplots per file: n1 has two files, n2 one."""
    columns = pd.MultiIndex.from_tuples([("n1", "a"), ("n1", "b"), ("n1", "c"), ("n2", "a")], names=["node", "unit"])
    df = pd.DataFrame([[1.0, 2, 3, 4], [5, 6, 7, 8]], index=INDEX, columns=columns)
    figures = _figures(PlotConfig(map_dimensions_for_plots=["dt_ee", "tt_fu"], max_subplots_per_file=2), df)
    assert [f.get_suptitle() for f in figures] == ["Flows — n1 (1/2)", "Flows — n1 (2/2)", "Flows — n2"]


def test_the_value_axis_shows_the_unit_of_the_table():
    """costs_dt_p is in CUR; the configuration names no label (the shipped weekly costs)."""
    df = pd.DataFrame({"fuel": [1.0, 2.0]}, index=INDEX).rename_axis(columns="category")
    fig, = _figures(PlotConfig(map_dimensions_for_plots=["dt_p", "ui_s"], time_average_duration="168"), df, "costs_dt_p")
    assert fig.axes[0].get_ylabel() == "CUR"
    fig, = _figures(PlotConfig(map_dimensions_for_plots=["dt_p", "ui_s"], ylabel="k CUR"), df, "costs_dt_p")
    assert fig.axes[0].get_ylabel() == "k CUR"
