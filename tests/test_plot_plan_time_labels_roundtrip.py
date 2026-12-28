"""The step and period labels of a time chart's plan come from its frame, also after a save and load; bars have none."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.plan import load_plot_plan, save_plot_plan
from tests._support.plot_figures import live_plan

STEPS = [f"t{i:02d}" for i in range(6)]
PERIODS = ["p1", "p1", "p1", "p2", "p2", "p2"]


@pytest.mark.parametrize(("levels", "index", "periods"), [
    ("dt", pd.MultiIndex.from_arrays([PERIODS, STEPS], names=["period", "time"]), PERIODS),
    ("dt", pd.MultiIndex.from_arrays([PERIODS, STEPS], names=["Solve_Period", "t"]), PERIODS),
    ("st", pd.MultiIndex.from_arrays([["s1"] * 6, STEPS], names=["solve", "time"]), None),
    ("t", pd.Index(STEPS, name="time"), None),
])
def test_labels_survive_save_and_load(tmp_path: Path, levels, index, periods) -> None:
    columns = pd.MultiIndex.from_product([["A", "B"], ["x", "y", "z"]], names=["node", "unit"])
    df = pd.DataFrame(np.arange(36.0).reshape(6, 6), index=index, columns=columns)
    cfg = PlotConfig(map_dimensions_for_plots=[f"{levels}_ee", "x" * (len(levels) - 1) + "t_ul"])
    plan = live_plan(df, cfg, "test")
    save_plot_plan(plan, tmp_path, "rk", "cfg")
    for shown in (plan, load_plot_plan(tmp_path, "rk", "cfg")):
        assert shown.time_index_values == STEPS
        assert shown.period_labels == periods
        assert shown.n_rows == 6


class TestBarChartNoTimeFields:
    def test_bar_chart_time_fields_remain_none_after_roundtrip(self, tmp_path: Path):
        df = pd.DataFrame({"x": [1.0, float("nan"), 0.0], "y": [4.0, 5.0, 6.0]},
                          index=pd.Index(["p1", "p2", "p3"], name="period")).rename_axis(columns="unit")
        plan = live_plan(df, PlotConfig(map_dimensions_for_plots=["d_e", "b_g"]), "bars")
        save_plot_plan(plan, tmp_path, "rk", "bar")
        loaded = load_plot_plan(tmp_path, "rk", "bar")
        assert loaded.chart_type == "bar"
        for shown in (plan, loaded):
            assert shown.time_index_values is None
            assert shown.period_labels is None
        # The empty cell stays apart from the zero.
        assert loaded.frame["s0"].to_list() == [1.0, None, 0.0]
        assert loaded.frame.equals(plan.frame)
        assert (loaded.series, loaded.subplots, loaded.level_orders) == (plan.series, plan.subplots, plan.level_orders)
