"""The result viewer weights the 'y' / 'z' plot rules by each scenario's ``years_represented__d``, as the PNGs do.

Two scenarios with one entity over two periods: A represents 2 and 3 years, B one year each.  Values 10 (p1) and
20 (p2) in both.  Expected by hand:

* 'y' (weighted sum):     A 10*2 + 20*3 = 80,  B 10 + 20 = 30
* 'z' (weighted average): A 80 / (2 + 3) = 16, B 30 / (1 + 1) = 15

The loaders run on a bare ``ResultViewer`` (no Tk root: only ``_project_path`` and the caches are used).
"""
from __future__ import annotations

import pandas as pd
import pytest

from flextool.gui.result_viewer import ResultViewer
from flextool.lean_parquet import write_lean_parquet
from flextool.plot_outputs.config import PlotConfig

YEARS = {"A": [2.0, 3.0], "B": [1.0, 1.0]}


def _write_scenario(project, scenario: str, years: list[float]) -> None:
    """The scenario's result folder as ``write_outputs`` writes it: a ``scenario`` column level on every table."""
    d = project / "output_parquet" / scenario
    d.mkdir(parents=True)
    periods = pd.Index(["p1", "p2"], name="period")
    flow = pd.DataFrame({"eA": [10.0, 20.0]}, index=periods)
    flow.columns.name = "entity"
    yrs = pd.DataFrame({"years_represented": years}, index=periods)
    yrs.columns.name = "param"
    for df, key in ((flow, "flow__d"), (yrs, "years_represented__d")):
        write_lean_parquet(pd.concat({scenario: df}, axis=1, names=["scenario"]), d / f"{key}.parquet")


class _Canvas:
    def show_message(self, text):
        raise AssertionError(f"unexpected message: {text}")


def _viewer(project) -> ResultViewer:
    rv = ResultViewer.__new__(ResultViewer)
    rv._project_path = project
    rv._break_times_cache = {}
    rv._period_weights_cache = {}
    rv._live_plan_key = None
    rv._live_plan = None
    rv._plot_canvas = _Canvas()
    return rv


@pytest.fixture()
def project(tmp_path):
    for scen, years in YEARS.items():
        _write_scenario(tmp_path, scen, years)
    return tmp_path


def test_weights_are_read_per_scenario(project):
    weights = _viewer(project)._load_period_weights(["A", "B"])
    assert weights.loc["p1", "A"] == 2.0 and weights.loc["p2", "A"] == 3.0
    assert weights.loc["p1", "B"] == 1.0 and weights.loc["p2", "B"] == 1.0


def test_no_table_means_no_weights(tmp_path):
    (tmp_path / "output_parquet" / "A").mkdir(parents=True)
    assert _viewer(tmp_path)._load_period_weights(["A"]) is None


class _Stop(Exception):
    pass


@pytest.mark.parametrize(("rule", "expected"), [("y_b", {"A": 80.0, "B": 30.0}), ("z_b", {"A": 16.0, "B": 15.0})])
def test_comparison_plan_is_weighted(project, monkeypatch, rule, expected):
    """The comparison view's plan holds the weighted values of each scenario."""
    import flextool.plot_outputs.plan as plan_pkg

    real = plan_pkg.compute_live_plan
    built = {}

    def capture(*args, **kwargs):
        built["plan"] = real(*args, **kwargs)
        raise _Stop

    monkeypatch.setattr(plan_pkg, "compute_live_plan", capture)
    rv = _viewer(project)
    rv._get_comparison_viewer_scenarios = lambda: ["A", "B"]
    rv._get_comparison_scenarios = lambda: ["A", "B"]
    cfg = PlotConfig(plot_name="w", map_dimensions_for_plots=["d_e", rule], scenario_rule="g")
    variant = type("V", (), {"result_key": "flow__d", "sub_config": "default", "full_name": "w"})()
    with pytest.raises(_Stop):
        rv._display_comparison_from_single(None, variant, cfg)
    frame = built["plan"].processed_df
    got = {scen: float(frame.loc[:, frame.columns.get_level_values("scenario") == scen].sum().sum())
           for scen in expected}
    assert got == expected


@pytest.mark.parametrize(("rule", "expected"), [("y_b", 80.0), ("z_b", 16.0)])
def test_single_scenario_live_plan_is_weighted(project, rule, expected):
    """A single-scenario plan computed in the viewer (no disk plan, or a recolour recompute) holds the weighted
    value."""
    rv = _viewer(project)
    rv._parquet_cache_key = None
    rv._parquet_cache_df = None
    cfg = PlotConfig(plot_name="w", map_dimensions_for_plots=["d_e", rule])
    df = rv._load_parquet("A", "flow__d")
    plan = rv._compute_scenario_live_plan("A", df, cfg, "w", None, "flow__d")
    assert float(plan.processed_df.sum().sum()) == expected
