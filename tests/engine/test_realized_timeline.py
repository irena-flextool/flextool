"""The run-scoped realized timeline (``solve/_realized_timeline.py``): the resolution mapper and the running totals.

Expected values are worked out by hand from the cells below (hours on one base timeline).
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.solve._realized_timeline import Cell, RealizedTimeline, TimePoint, resample


def test_resample_power_is_the_duration_weighted_mean() -> None:
    """Two 1 h cells at 10 and 20 MW on a 2 h step: (10·1 + 20·1) / 2 = 15 MW; a 3 h step of a 1 h and a 2 h cell
    (12, 30 MW): (12·1 + 30·2) / 3 = 24 MW; a step no cell covers has no value."""
    assert resample([(0.0, 1.0, 10.0), (1.0, 1.0, 20.0)], [(0.0, 2.0)], "power") == [15.0]
    assert resample([(0.0, 1.0, 12.0), (1.0, 2.0, 30.0)], [(0.0, 3.0)], "power") == [24.0]
    assert resample([(0.0, 1.0, 10.0)], [(5.0, 1.0)], "power") == [None]


def test_resample_energy_splits_pro_rata() -> None:
    """A 2 h cell of 30 MWh on two 1 h steps: 15 MWh each; two 1 h cells (4, 6 MWh) on one 2 h step: 10 MWh."""
    assert resample([(0.0, 2.0, 30.0)], [(0.0, 1.0), (1.0, 1.0)], "energy") == [15.0, 15.0]
    assert resample([(0.0, 1.0, 4.0), (1.0, 1.0, 6.0)], [(0.0, 2.0)], "energy") == [10.0]
    # a cell wholly inside the step counts whole: 0.1 MWh over 3 h is 0.1 (not 0.1·3/3 = 0.10000000000000002)
    assert resample([(0.0, 3.0, 0.1)], [(0.0, 3.0)], "energy") == [0.1]


def test_resample_event_counts_the_starts_inside() -> None:
    """Start-ups 1, 2, 0 in hours 0, 1, 2: a 2 h step from 0 holds 1 + 2 = 3, the next one from 2 holds 0."""
    cells = [(0.0, 1.0, 1.0), (1.0, 1.0, 2.0), (2.0, 1.0, 0.0)]
    assert resample(cells, [(0.0, 2.0), (2.0, 2.0)], "event") == [3.0, 0.0]


def test_resample_level_is_the_value_at_the_boundary() -> None:
    """Levels 5 and 7 MWh at the ends of hours 0 and 1: a 2 h step ends at 7; a step ending at 1.5 h meets no cell
    end."""
    cells = [(0.0, 1.0, 5.0), (1.0, 1.0, 7.0)]
    assert resample(cells, [(0.0, 2.0), (0.0, 1.5)], "level") == [7.0, None]


def test_resample_refuses_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown kind"):
        resample([], [(0.0, 1.0)], "mean")


def _place(period: str, step: str, duration: float) -> "Cell | None":
    """Periods p1 (rank 0) and p2 (rank 1); step ``tN`` starts at hour N − 1; ``x`` cannot be placed."""
    if step == "x":
        return None
    return Cell(period, {"p1": 0, "p2": 1}[period], float(int(step[1:]) - 1), duration)


def _co2(rows: list) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"group": pl.Utf8, "period": pl.Utf8, "value": pl.Float64,
                                      "represented": pl.Float64}, orient="row")


def _cells(tl: RealizedTimeline, period: str, steps: list[str]) -> dict:
    return {period: [tl.cell(period, s, 1.0) for s in steps]}


def test_total_folds_increments_in_write_order_before_the_reader() -> None:
    """roll_0 realizes p1 t1–t2 (3 t, represented 30), roll_1 p1 t3–t4 (4 t, represented null).  A reader starting
    at p1 hour 2 (t3) reads roll_0 only; one starting at p2 reads 3 + 4 = 7 t, represented null (a null stays
    null); a reader that started before roll_1 wrote does not see it, whatever its first step."""
    tl = RealizedTimeline(_place)
    tl.start("roll_0")
    tl.write_total("co2", _co2([("g", "p1", 3.0, 30.0)]), _cells(tl, "p1", ["t1", "t2"]))
    tl.start("early")
    tl.start("roll_1")
    tl.write_total("co2", _co2([("g", "p1", 4.0, None)]), _cells(tl, "p1", ["t3", "t4"]))
    tl.start("late")
    at_t3 = tl.total("co2", solve="late", before=TimePoint(0, 2.0))
    assert at_t3.rows() == [("g", "p1", 3.0, 30.0)]
    assert tl.total("co2", solve="late", before=TimePoint(1, 0.0)).rows() == [("g", "p1", 7.0, None)]
    assert tl.total("co2", solve="early", before=TimePoint(1, 0.0)).rows() == [("g", "p1", 3.0, 30.0)]
    assert tl.total("co2", solve="roll_0", before=TimePoint(1, 0.0)) is None


def test_total_sibling_reads_what_its_parent_could() -> None:
    """A realization sibling reads the totals written before its parent started: its parent writes nothing (the
    sibling realizes the window), and an earlier solve's 5 t reach the sibling's first roll."""
    tl = RealizedTimeline(_place, siblings={"disp_0": "uc_0"})
    tl.start("day0")
    tl.write_total("co2", _co2([("g", "p1", 5.0, 50.0)]), _cells(tl, "p1", ["t1"]))
    tl.start("uc_0")
    tl.start("disp_0")
    assert tl.total("co2", solve="disp_0", before=TimePoint(1, 0.0)).rows() == [("g", "p1", 5.0, 50.0)]


def test_total_last_columns_and_scopes() -> None:
    """Flow-group weight: the latest write wins (2.0 then 3.0), flow and hours add.  Storage use counts per solve
    instance: instance A's 4 MWh are not B's."""
    tl = RealizedTimeline(_place, scope_of={"a_0": "A", "a_1": "A", "b_0": "B"})
    fg = {"group": pl.Utf8, "period": pl.Utf8, "flow": pl.Float64, "hours": pl.Float64, "weight": pl.Float64}
    for i, (solve, weight) in enumerate((("a_0", 2.0), ("a_1", 3.0))):
        tl.start(solve)
        tl.write_total("flowgroup", pl.DataFrame([("g", "p1", -1.0, 24.0, weight)], schema=fg, orient="row"),
                       _cells(tl, "p1", [f"t{i + 1}"]))
    assert tl.total("flowgroup").rows() == [("g", "p1", -2.0, 48.0, 3.0)]
    use = {"node": pl.Utf8, "period": pl.Utf8, "value": pl.Float64}
    tl.write_total("storage_usage", pl.DataFrame([("s", "p1", 4.0)], schema=use, orient="row"),
                   _cells(tl, "p1", ["t2"]))
    assert tl.total("storage_usage", scope="A").rows() == [("s", "p1", 4.0)]
    assert tl.total("storage_usage", scope="B") is None


def test_unplaced_cells_order_by_run_order_only() -> None:
    """An increment whose cells cannot be placed is visible to every reader that starts after it was written."""
    tl = RealizedTimeline(_place)
    tl.start("s0")
    tl.write_total("co2", _co2([("g", "p2", 1.0, 1.0)]), {"p2": [tl.cell("p2", "x", 1.0)]})
    tl.start("s1")
    assert tl.total("co2", solve="s1", before=TimePoint(0, 0.0)).rows() == [("g", "p2", 1.0, 1.0)]


def test_history_resamples_the_series_a_reader_may_read() -> None:
    """Flows 10, 20 MW in hours 0 and 1 (the second rewritten to 30 by a later realization of the same hour) read as
    one 2 h step: (10 + 30) / 2 = 20 MW; a reader that started before the rewrite reads (10 + 20) / 2 = 15 MW."""
    tl = RealizedTimeline(_place)
    tl.start("s0")
    tl.write_series("flow", [(("u",), Cell("p1", 0, 0.0, 1.0), 10.0), (("u",), Cell("p1", 0, 1.0, 1.0), 20.0)])
    tl.start("s1")
    tl.write_series("flow", [(("u",), Cell("p1", 0, 1.0, 1.0), 30.0)])
    tl.start("s2")
    assert tl.history("flow", ("u",), "p1", [(0.0, 2.0)], "power", solve="s2") == [20.0]
    assert tl.history("flow", ("u",), "p1", [(0.0, 2.0)], "power", solve="s1") == [15.0]


def test_history_later_coarse_write_replaces_the_finer_hours() -> None:
    """Flows 10 and 20 MW in hours 0 and 1, then a later 2 h realization of 40 MW over both: a reader after it reads
    40 MW over (0, 2), not a mean of all three cells.  A later 1 h write of 30 MW over hour 1 of a 2 h energy cell of
    40 MWh leaves 20 MWh in hour 0: (0, 2) holds 20 + 30 = 50 MWh."""
    tl = RealizedTimeline(_place)
    tl.start("s0")
    tl.write_series("flow", [(("u",), Cell("p1", 0, 0.0, 1.0), 10.0), (("u",), Cell("p1", 0, 1.0, 1.0), 20.0)])
    tl.start("s1")
    tl.write_series("flow", [(("u",), Cell("p1", 0, 0.0, 2.0), 40.0)])
    tl.write_series("energy", [(("u",), Cell("p1", 0, 0.0, 2.0), 40.0)])
    tl.start("s2")
    tl.write_series("energy", [(("u",), Cell("p1", 0, 1.0, 1.0), 30.0)])
    tl.start("s3")
    assert tl.history("flow", ("u",), "p1", [(0.0, 2.0)], "power", solve="s3") == [40.0]
    assert tl.history("energy", ("u",), "p1", [(0.0, 2.0)], "energy", solve="s3") == [50.0]


def test_point_and_sibling_scope() -> None:
    """``point`` is a step's start on the clock (t3 of p2: rank 1, hour 2).  A realization sibling writes and reads
    the scoped totals of its parent's solve instance, so the parent's later rolls count what the sibling drew."""
    tl = RealizedTimeline(_place, siblings={"disp_0": "uc_0"},
                          scope_of={"uc_0": "X", "uc_1": "X", "disp_0": "X_realized"})
    assert tl.point("p2", "t3") == TimePoint(1, 2.0)
    assert tl.point("p2", "x") is None
    assert tl.scope("disp_0") == "X"
    use = {"node": pl.Utf8, "period": pl.Utf8, "value": pl.Float64}
    tl.start("uc_0")
    tl.start("disp_0")
    tl.write_total("storage_usage", pl.DataFrame([("s", "p1", 4.0)], schema=use, orient="row"),
                   _cells(tl, "p1", ["t1"]))
    tl.start("uc_1")
    assert tl.total("storage_usage", solve="uc_1", scope=tl.scope("uc_1")).rows() == [("s", "p1", 4.0)]
