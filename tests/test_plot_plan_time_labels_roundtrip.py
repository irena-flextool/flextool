"""The step and period labels of a time chart's plan come from its frame, also after a save and load; bars have none."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.plan import PlotPlan, compute_live_plan, load_plot_plan, save_plot_plan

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
    plan = compute_live_plan(df, cfg, "test")
    save_plot_plan(plan, tmp_path, "rk", "cfg")
    for shown in (plan, load_plot_plan(tmp_path, "rk", "cfg")):
        assert shown.time_index_values == STEPS
        assert shown.period_labels == periods
        assert shown.n_rows == 6


class TestBarChartNoTimeFields:
    def test_bar_chart_time_fields_remain_none_after_roundtrip(self, tmp_path: Path):
        # Build a minimal bar plan by hand — _compute_bar_plan requires
        # more setup than we need for this serialization check.
        df = pd.DataFrame(
            {"x": [1.0, 2.0, 3.0]},
            index=pd.Index(["a", "b", "c"], name="bar"),
        )
        plan = PlotPlan(
            chart_type="bar",
            plot_name="bar_test",
            total_file_count=1,
            processed_df=df,
            effective_plot_specs=[(None, {"rows": [["a"], ["b"], ["c"]], "cols": None})],
            file_batches=[[0]],
            layout_type="bar",
            layout_params={
                "bar_label_width": 1.0,
                "total_label_width": 1.0,
                "legend_width": 2.0,
                "legend_height": 1.0,
                "base_bar_length": 4.0,
                "value_axis_width": 1.0,
            },
        )
        save_plot_plan(plan, tmp_path, "rk", "bar")
        loaded = load_plot_plan(tmp_path, "rk", "bar")
        assert loaded is not None
        assert loaded.chart_type == "bar"
        assert loaded.time_index_values is None
        assert loaded.period_labels is None
