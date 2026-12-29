"""One failure around the plot plans costs what failed and no more: the other plans are saved, the images are drawn, and each
failure is reported under its name.

The results: ``a_d_e`` and ``b_d_e`` have one entity over two periods, values 10 and 20; the years are 2 and 3, so the
weighted sum ('y') of a is 10 * 2 + 20 * 3 = 80 (unweighted it would be 30).
"""
from __future__ import annotations

import pandas as pd
import pytest

from flextool.common_utils.viewer_failures import ViewerFailures
from flextool.plot_outputs.orchestrator import YEARS_TABLE, compute_all_plot_plans, write_plot_files
from tests._support.result_frames import plot_tables, table

PERIODS = pd.Index(["p1", "p2"], name="period")
BARS = {"map_dimensions_for_plots": ["d_e", "b_g"]}
WEIGHTED = {"map_dimensions_for_plots": ["d_e", "y_b"]}
BROKEN = {"map_dimensions_for_plots": ["d_e", "b_gg"]}          # a rule too many: ValueError


def _tables() -> dict:
    table = pd.DataFrame({"x": [10.0, 20.0]}, index=PERIODS).rename_axis(columns="unit")
    years = pd.DataFrame({"years_represented": [2.0, 3.0]}, index=PERIODS).rename_axis(columns="param")
    return plot_tables({"a_d_e": table, "b_d_e": table, YEARS_TABLE: years})


def _settings(**configs) -> dict:
    """Both tables with the plot configurations *configs*, each plot named ``<table>_<configuration>``."""
    return {key: {name: {"plot_name": f"{key[0]}_{name}", **rules} for name, rules in configs.items()}
            for key in ("a_d_e", "b_d_e")}


def _run(tmp_path, tables: dict, settings: dict, active=("default",), old=("old.png",)) -> tuple[list[str], list[str], list]:
    """``(images in the folder afterwards, what failed, the plots)`` with the images *old* of an earlier run in the folder."""
    images = tmp_path / "png"
    images.mkdir(exist_ok=True)
    for name in old:
        (images / name).write_bytes(b"old")
    failures = ViewerFailures("test")
    plots = compute_all_plot_plans(tables, settings, tmp_path / "output_parquet" / "S", active, failures=failures)
    write_plot_files(plots, str(images), failures=failures)
    return sorted(p.name for p in images.iterdir()), [what for what, _ in failures.failures], plots


def _raise(*_args, **_kwargs):
    raise PermissionError("locked")


def _available(tmp_path) -> list:
    import json

    return json.loads((tmp_path / "output_parquet" / "S" / "plot_plans" / "_availability.json").read_text("utf-8"))["available"]


def test_a_locked_plan_of_the_earlier_run(tmp_path, monkeypatch):
    """The file that cannot be removed is reported; the others are, the new plans are saved and the images drawn."""
    from pathlib import Path

    plans = tmp_path / "output_parquet" / "S" / "plot_plans"
    plans.mkdir(parents=True)
    for name in ("gone_plan.json", "locked_plan.json", "tail_plan.json"):
        (plans / name).write_text("{}", encoding="utf-8")
    unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: _raise() if self.name == "locked_plan.json" else unlink(self, *a, **k))
    images, failed, _ = _run(tmp_path, _tables(), _settings(default=BARS))
    assert images == ["a_default.png", "b_default.png"]
    assert len(failed) == 1 and "earlier run" in failed[0]
    assert _available(tmp_path) == [["a_d_e", "default"], ["b_d_e", "default"]]
    assert sorted(p.name for p in plans.glob("*.json")) == [
        "_availability.json", "a_d_e__default_plan.json", "b_d_e__default_plan.json", "locked_plan.json"]


def test_a_plan_folder_that_cannot_be_made(tmp_path):
    folder = tmp_path / "output_parquet" / "S"
    folder.mkdir(parents=True)
    (folder / "plot_plans").write_text("a file", encoding="utf-8")
    images, failed, _ = _run(tmp_path, _tables(), _settings(default=BARS))
    assert images == ["a_default.png", "b_default.png"] and len(failed) == 1


def test_the_value_ranges_that_cannot_be_written(tmp_path):
    """A folder stands where the file belongs.  Only time charts have value ranges."""
    (tmp_path / "output_parquet" / "_axis_bounds.json").mkdir(parents=True)
    images, failed, _ = _run(tmp_path, _tables(), _settings(default={"map_dimensions_for_plots": ["t_e", "t_l"]}))
    assert images == ["a_default.png", "b_default.png"]
    assert len(failed) == 1 and "_axis_bounds.json" in failed[0]


def test_unreadable_years_leave_out_the_weighted_plots_only(tmp_path):
    """No weighted plot as a plain sum: it is neither drawn nor saved; the plots without years are."""
    settings = _settings(default=BARS, total=WEIGHTED)
    images, failed, plots = _run(tmp_path, _tables(), settings, ("default", "total"))
    assert images == ["a_default.png", "a_total.png", "b_default.png", "b_total.png"] and not failed
    assert plots[1].plans[0].frame["s0"].to_list() == [80.0]
    images, failed, _ = _run(tmp_path, {**_tables(), YEARS_TABLE: _raise}, settings, ("default", "total"))
    assert images == ["a_default.png", "b_default.png"]
    assert len(failed) == 1 and YEARS_TABLE in failed[0]
    assert _available(tmp_path) == [["a_d_e", "default"], ["b_d_e", "default"]]


@pytest.mark.parametrize("active", [("default",), ("broken", "default")])
def test_a_broken_configuration_costs_its_own_plot_only(tmp_path, active):
    """It stands before the active one: that one is drawn and saved all the same."""
    images, failed, _ = _run(tmp_path, _tables(), _settings(broken=BROKEN, default=BARS), active)
    assert images == ["a_default.png", "b_default.png"]
    assert len(failed) == 2 and all("'broken'" in what for what in failed)
    assert ("image" in failed[0]) == ("broken" in active)
    assert _available(tmp_path) == [["a_d_e", "default"], ["b_d_e", "default"]]


def test_a_plan_that_cannot_be_saved_is_drawn(tmp_path, monkeypatch):
    """a's plan file is locked: a is not offered to the viewer, but has its image; b has both."""
    from flextool.plot_outputs.plan import _compute

    save = _compute.save_plot_plan
    monkeypatch.setattr(_compute, "save_plot_plan", lambda plan, out, key, name: _raise() if key == "a_d_e" else save(
        plan, out, key, name))
    images, failed, _ = _run(tmp_path, _tables(), _settings(default=BARS))
    assert images == ["a_default.png", "b_default.png"]
    assert len(failed) == 1 and "'a_d_e'" in failed[0] and "image" not in failed[0]
    assert _available(tmp_path) == [["b_d_e", "default"]]


def test_the_earlier_images_stay_when_nothing_could_be_planned(tmp_path, caplog):
    """Both plots fail: the images of the earlier run stay, and the log says what they are.  Without a failure, a run with
    nothing to plot has no images."""
    images, failed, _ = _run(tmp_path, _tables(), _settings(default=BROKEN))
    assert images == ["old.png"] and len(failed) == 2 and "earlier run" in caplog.text
    images, failed, _ = _run(tmp_path, _tables(), {})
    assert images == [] and not failed


def test_a_refused_plot_is_named(tmp_path, caplog):
    """Bars side by side beside lines ('l') would be added up: the warning names the plot, its table and configuration."""
    table = pd.DataFrame([[1.0, 2.0]], index=PERIODS[:1], columns=pd.MultiIndex.from_tuples(
        [("u1", "n1"), ("u2", "n2")], names=["unit", "node"]))
    settings = {"Flows": {"group": "g", "order": 1, "c_d_ee": {"per_period": {"map_dimensions_for_plots": ["d_ee", "b_gl"]}}}}
    compute_all_plot_plans(plot_tables({"c_d_ee": table}), settings, active_settings=["per_period"])
    message, = [r.getMessage() for r in caplog.records if "added up" in r.getMessage()]
    assert "'Flows'" in message and "c_d_ee" in message and "per_period" in message


def test_an_empty_table_is_a_result_of_the_run(tmp_path, caplog):
    """The compared scenarios wrote ``b_d_e``, without rows, and no ``c_d_e``: the debug line about plots without results
    names a and c, not b."""
    import logging

    from flextool.scenario_comparison.orchestrator import _plot_tables
    from flextool.scenario_comparison.plan_union import RowMerges

    empty = pd.DataFrame({("S", "x"): [1.0]}, index=PERIODS[:1]).iloc[:0].rename_axis(columns=["scenario", "unit"])
    tables = _plot_tables({"b_d_e": table(empty)}, {"S": tmp_path / "S"}, RowMerges())
    with caplog.at_level(logging.DEBUG, logger="flextool.plot_outputs.orchestrator"):
        assert compute_all_plot_plans(tables, {**_settings(default=BARS), "a_d_e": {}, "c_d_e": BARS},
                                      active_settings=["default"]) == []
    lines = [r.getMessage() for r in caplog.records if "did not write" in r.getMessage()]
    assert lines == ["Plot settings name results this run did not write; not plotted: a_d_e, c_d_e"]
    assert not [r for r in caplog.records if "W-0406" in r.getMessage()]


def test_a_plot_that_fails_while_it_is_drawn_costs_its_own_images(tmp_path, caplog):
    """``axis_bounds: [0, null]`` passes the planner and fails at the axis of the figure.  The other table's images are drawn,
    the earlier run's are gone, and the failure is in the log at once, not only when the call ends."""
    settings = _settings(default=BARS)
    settings["a_d_e"]["default"]["axis_bounds"] = [0, None]
    images, failed, _ = _run(tmp_path, _tables(), settings)
    assert images == ["b_default.png"]
    assert failed == ["the image files of the plot 'a_default'"]
    assert [r.levelname for r in caplog.records if "a_default" in r.getMessage()] == ["ERROR"]


def test_an_image_of_an_earlier_run_that_cannot_be_deleted_is_named(tmp_path, monkeypatch):
    """``old.png`` is open in another program and stays beside the new images; ``a_default.png``, open too, is written anew,
    so nothing of the earlier run is left in it."""
    from pathlib import Path

    unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **k: (
        _raise() if self.name in ("old.png", "a_default.png") else unlink(self, *a, **k)))
    images, failed, _ = _run(tmp_path, _tables(), _settings(default=BARS), old=("old.png", "a_default.png", "gone.png"))
    assert images == ["a_default.png", "b_default.png", "old.png"]
    assert len(failed) == 1 and "'old.png'" in failed[0] and "earlier run" in failed[0]


def test_without_a_collector_the_failures_are_raised_after_the_last_plot(tmp_path):
    from flextool.common_utils.viewer_failures import ViewerFilesFailed

    settings = _settings(default=BARS)
    settings["a_d_e"]["default"]["axis_bounds"] = [0, None]
    plots = compute_all_plot_plans(_tables(), settings, active_settings=("default",))
    with pytest.raises(ViewerFilesFailed, match="a_default"):
        write_plot_files(plots, str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["b_default.png"]


def test_a_plan_file_that_the_viewer_is_reading_is_tried_again(tmp_path, monkeypatch):
    """On Windows a file that another program has open for a moment can be neither deleted nor replaced.  The old plan and
    the plan list are each refused twice: the run goes on without a failure, and no temporary file stays."""
    import os
    from pathlib import Path

    from flextool import _atomic_write

    plans = tmp_path / "output_parquet" / "S" / "plot_plans"
    plans.mkdir(parents=True)
    (plans / "open_plan.json").write_text("{}", encoding="utf-8")
    refused = {"open_plan.json": 2, "_availability.json": 2}

    def busy(operation, name):
        def call(*args, **kwargs):
            target = Path(name(*args)).name
            if refused.get(target, 0):
                refused[target] -= 1
                raise PermissionError(13, "used by another process", target)
            return operation(*args, **kwargs)
        return call

    monkeypatch.setattr(_atomic_write, "_WINDOWS", True)
    monkeypatch.setattr(Path, "unlink", busy(Path.unlink, lambda path, *_: path))
    monkeypatch.setattr(os, "replace", busy(os.replace, lambda _source, target: target))
    images, failed, _ = _run(tmp_path, _tables(), _settings(default=BARS))
    assert failed == [] and images == ["a_default.png", "b_default.png"] and refused == {"open_plan.json": 0, "_availability.json": 0}
    assert sorted(p.name for p in plans.glob("*.json")) == [
        "_availability.json", "a_d_e__default_plan.json", "b_d_e__default_plan.json"]
    assert not list(plans.glob("*.tmp"))
