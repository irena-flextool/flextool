"""The shipped *Process CO2 emissions* per-period plot (``process_co2_d_eee``, variant ``p``): one bar per process,
its periods stacked.

Fixture: unit u1 emits 10 t in 2030 and 4 t in 2040, connection c1 2 t and 3 t, unit z1 nothing.  By hand: two bars
(u1, c1), each of two segments — u1 from 0 to 10 then 10 to 14, c1 from 0 to 2 then 2 to 5 — and the legend names the
periods; z1, which emits nothing, is not drawn.  The horizon-total variant (``sum_periods``) also draws u1 and c1 only.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from flextool._resources import package_data_path  # noqa: E402
from flextool.plot_outputs.config import PlotConfig, flatten_new_format  # noqa: E402
from flextool.plot_outputs.orchestrator import prepare_plot_data  # noqa: E402


def _shipped_config(variant: str = "default") -> PlotConfig:
    with open(package_data_path("schemas/default_plots.yaml"), encoding="utf-8") as fh:
        plots = yaml.safe_load(fh)["plots"]
    settings = dict(flatten_new_format(plots)["process_co2_d_eee"][variant])
    settings.pop("_entry_name", None)
    settings.pop("comparison_overrides", None)
    settings.pop("variant", None)
    settings.pop("plot_name", None)
    return PlotConfig(plot_name="Process CO2 emissions", **settings)


def _emissions() -> pd.DataFrame:
    cols = pd.MultiIndex.from_tuples(
        [("unit", "u1", "co2", "n1"), ("connection", "c1", "co2", "n1"), ("unit", "z1", "co2", "n1")],
        names=["type", "process", "commodity", "node"],
    )
    return pd.DataFrame(np.array([[10.0, 2.0, 0.0], [4.0, 3.0, 0.0]]),
                        index=pd.Index(["2030", "2040"], name="period"), columns=cols)


def test_process_co2_per_period_stacks_the_periods():
    figures, total = prepare_plot_data(_emissions(), _shipped_config(), plot_name="Process CO2 emissions")

    assert total == 1
    (_name, fig), = figures
    (ax,) = [a for a in fig.axes if a.patches]
    segments = sorted(
        (round(p.get_y(), 6), p.get_x(), p.get_x() + p.get_width())
        for p in ax.patches if isinstance(p, Rectangle) and p.get_width() and p.get_height()
    )
    labels = [t.get_text() for t in ax.get_yticklabels()]
    by_bar = {}
    for y, start, end in segments:
        by_bar.setdefault(y, []).append((start, end))
    assert sorted(labels) == ["c1", "u1"]
    assert sorted(by_bar.values()) == [[(0.0, 2.0), (2.0, 5.0)], [(0.0, 10.0), (10.0, 14.0)]]
    legend = ax.get_legend() or fig.legends[0]
    assert [t.get_text() for t in legend.get_texts()] == ["2030", "2040"]


def test_process_co2_total_draws_only_emitting_processes():
    figures, total = prepare_plot_data(_emissions(), _shipped_config("sum_periods"), plot_name="Process CO2 emissions")

    assert total == 1
    (_name, fig), = figures
    (ax,) = [a for a in fig.axes if a.patches]
    assert sorted(t.get_text() for t in ax.get_yticklabels()) == ["c1", "u1"]
    widths = sorted(p.get_width() for p in ax.patches if isinstance(p, Rectangle) and p.get_width())
    assert widths == [5.0, 14.0]
