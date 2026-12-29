"""The result viewer keeps the dispatch frames it has shown: another window or a second look prepares nothing again, but other
results or another order of the plot settings do.

The loaders run on a bare ``ResultViewer`` (no Tk root); the frames are made by a stand-in that counts its calls.
"""
from __future__ import annotations

import os
from collections import OrderedDict

import pandas as pd
import pytest

from flextool.gui.result_viewer import ResultViewer, _dispatch
from flextool.result_table import ResultTable
from tests._support.result_frames import frame, table, write_lean_parquet
from flextool.plot_outputs.format_helpers import write_timeline_breaks


def _write_run(project, scenario: str, value: float, breaks=()) -> None:
    """The result folder *scenario* as a run leaves it: its tables, then the timeline breaks."""
    folder = project / "output_parquet" / scenario
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({(scenario, "n"): [value]}, index=pd.MultiIndex.from_tuples([("p1", "t1")], names=["period", "time"]))
    write_lean_parquet(table.rename_axis(columns=["scenario", "node"]), folder / "node_slack_up_dt_e.parquet")
    (folder / "timeline_breaks.parquet").unlink(missing_ok=True)
    write_timeline_breaks(folder, breaks)


@pytest.fixture()
def viewer(tmp_path, monkeypatch) -> ResultViewer:
    rv = ResultViewer.__new__(ResultViewer)
    rv.__dict__.update(_project_path=tmp_path, _dispatch_scenario="", _dispatch_mappings=None, _dispatch_results=None,
                       _dispatch_stamps={}, _dispatch_frames=OrderedDict(), _dispatch_ylims={}, _dispatch_columns={},
                       _break_times_cache={}, _unit_ctx_cache={}, made=[])

    def made(*args, **_):
        rv.made.append(args[-1])
        return table(pd.DataFrame({"coal": [len(rv.made)]}).rename_axis(columns="flow")), None

    monkeypatch.setattr(_dispatch, "prepare_dispatch_data", made)
    monkeypatch.setattr(_dispatch, "prepare_node_dispatch_data", made)
    for scenario in ("A", "B"):
        _write_run(tmp_path, scenario, 1.0)
    return rv


def _shown(rv, scenario: str, kind: str = "group", entity: str = "g", order=("x", "y")) -> ResultTable:
    assert rv._load_dispatch_data(scenario)
    return rv._dispatch_frame(kind, entity, list(order), ["LossOfLoad"])[0]


def test_a_frame_is_prepared_once(viewer) -> None:
    first = _shown(viewer, "A")
    assert _shown(viewer, "A") is first
    assert _shown(viewer, "B") is not first and _shown(viewer, "A") is first
    assert _shown(viewer, "A", "node") is not first           # a node may have the name of a nodeGroup
    assert len(viewer.made) == 3


def test_another_order_of_the_plot_settings_is_another_frame(viewer) -> None:
    assert _shown(viewer, "A") is not _shown(viewer, "A", order=("y", "x"))


@pytest.mark.parametrize("meanwhile", ["shown", "other scenario shown"])
def test_a_scenario_that_is_run_again_is_read_again(viewer, tmp_path, meanwhile) -> None:
    """Also what was kept beside the frame goes: the breaks, and the value range of the earlier results.  While the run
    replaces the files (no breaks file yet) the earlier results stay."""
    first = _shown(viewer, "A")
    viewer._dispatch_ylims.update({("A", "g"): (0, 1), ("B", "g"): (0, 2)})
    assert viewer._load_break_times("A") is None
    if meanwhile != "shown":
        _shown(viewer, "B")
    breaks_file = tmp_path / "output_parquet" / "A" / "timeline_breaks.parquet"
    before = breaks_file.stat().st_mtime_ns
    if meanwhile == "shown":
        breaks_file.unlink()
        assert _shown(viewer, "A") is first
    _write_run(tmp_path, "A", 2.0, breaks=[("p1", "t9")])
    os.utime(breaks_file, ns=(before + 10**9, before + 10**9))
    assert _shown(viewer, "A") is not first
    assert frame(viewer._dispatch_results.node_slack_up_dt_e)["A", "n"].tolist() == [2.0]
    assert viewer._load_break_times("A") == [("p1", "t9")]
    assert viewer._dispatch_ylims == {("B", "g"): (0, 2)}


def test_tables_replaced_without_a_breaks_file_are_read_again(viewer, tmp_path) -> None:
    """Results from before the breaks file existed: the tables themselves tell a later run apart."""
    folder = tmp_path / "output_parquet" / "A"
    (folder / "timeline_breaks.parquet").unlink()
    first = _shown(viewer, "A")
    assert _shown(viewer, "A") is first
    _write_run(tmp_path, "A", 2.0)
    (folder / "timeline_breaks.parquet").unlink()
    table = folder / "node_slack_up_dt_e.parquet"
    os.utime(table, ns=(table.stat().st_mtime_ns + 10**9,) * 2)
    assert _shown(viewer, "A") is not first
    assert frame(viewer._dispatch_results.node_slack_up_dt_e)["A", "n"].tolist() == [2.0]


def test_breaks_read_before_a_later_run_go_with_the_first_dispatch(viewer, tmp_path) -> None:
    """A plot of single mode kept the breaks; the scenario is run again before its dispatch is shown for the first time."""
    assert viewer._load_break_times("A") is None
    _write_run(tmp_path, "A", 2.0, breaks=[("p1", "t9")])
    _shown(viewer, "A")
    assert viewer._load_break_times("A") == [("p1", "t9")]


def test_the_frames_kept_are_bounded(viewer) -> None:
    for n in range(20):
        _shown(viewer, "A", entity=f"g{n}")
    assert [key[2] for key in viewer._dispatch_frames] == [f"g{n}" for n in range(4, 20)]
    _shown(viewer, "A", entity="g4")                          # shown again: the last to go
    _shown(viewer, "A", entity="g20")
    assert [key[2] for key in viewer._dispatch_frames][-2:] == ["g4", "g20"] and len(viewer._dispatch_frames) == 16


def test_the_shared_columns_do_not_change_the_kept_frame(viewer) -> None:
    """B has gas, A has not: A is drawn with an empty gas column, its kept frame stays as it was."""
    viewer._dispatch_columns["g"] = ["gas"]
    first = _shown(viewer, "A")
    drawn, _ = viewer._stable_dispatch_axes("A", "g", first, None, (0, 1))
    assert frame(drawn).columns.tolist() == ["gas", "coal"] and frame(drawn)["gas"].tolist() == [0.0]
    assert frame(first).columns.tolist() == ["coal"]
