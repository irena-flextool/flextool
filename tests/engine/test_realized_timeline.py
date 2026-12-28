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


def test_total_folds_increments_in_write_order_before_the_reader() -> None:
    """roll_0 realizes 3 t (represented 30), roll_1 4 t (represented null) of p1.  A reader that started after both
    reads 3 + 4 = 7 t, represented null (a null stays null); a reader that started before roll_1 wrote does not see
    it; roll_0 reads nothing of its own."""
    tl = RealizedTimeline(_place)
    tl.start("roll_0")
    tl.write_total("co2", _co2([("g", "p1", 3.0, 30.0)]))
    tl.start("early")
    tl.start("roll_1")
    tl.write_total("co2", _co2([("g", "p1", 4.0, None)]))
    tl.start("late")
    assert tl.total("co2", solve="late").rows() == [("g", "p1", 7.0, None)]
    assert tl.total("co2", solve="early").rows() == [("g", "p1", 3.0, 30.0)]
    assert tl.total("co2", solve="roll_0") is None


def test_total_sibling_reads_what_its_parent_could() -> None:
    """A realization sibling reads the totals written before its parent started: its parent writes nothing (the
    sibling realizes the window), and an earlier solve's 5 t reach the sibling's first roll."""
    tl = RealizedTimeline(_place, siblings={"disp_0": "uc_0"})
    tl.start("day0")
    tl.write_total("co2", _co2([("g", "p1", 5.0, 50.0)]))
    tl.start("uc_0")
    tl.start("disp_0")
    assert tl.total("co2", solve="disp_0").rows() == [("g", "p1", 5.0, 50.0)]


def test_total_last_columns_and_scopes() -> None:
    """Flow-group weight: the latest write wins (2.0 then 3.0), flow and hours add.  Storage use counts per solve
    instance: instance A's 4 MWh are not B's."""
    tl = RealizedTimeline(_place, scope_of={"a_0": "A", "a_1": "A", "b_0": "B"})
    fg = {"group": pl.Utf8, "period": pl.Utf8, "flow": pl.Float64, "hours": pl.Float64, "weight": pl.Float64}
    for i, (solve, weight) in enumerate((("a_0", 2.0), ("a_1", 3.0))):
        tl.start(solve)
        tl.write_total("flowgroup", pl.DataFrame([("g", "p1", -1.0, 24.0, weight)], schema=fg, orient="row"))
    assert tl.total("flowgroup").rows() == [("g", "p1", -2.0, 48.0, 3.0)]
    use = {"node": pl.Utf8, "period": pl.Utf8, "value": pl.Float64}
    tl.write_total("storage_usage", pl.DataFrame([("s", "p1", 4.0)], schema=use, orient="row"))
    assert tl.total("storage_usage", scope="A").rows() == [("s", "p1", 4.0)]
    assert tl.total("storage_usage", scope="B") is None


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
    tl.write_total("storage_usage", pl.DataFrame([("s", "p1", 4.0)], schema=use, orient="row"))
    tl.start("uc_1")
    assert tl.total("storage_usage", solve="uc_1", scope=tl.scope("uc_1")).rows() == [("s", "p1", 4.0)]


def test_an_instance_counts_the_storage_use_of_the_dispatch_below_it() -> None:
    """The storage rolls st_0 and st_1 (instance S) realize nothing themselves; the dispatch d_0 below st_0 drew 4 MWh and emitted
    3 t.  So st_1 reads 4 MWh used.  d_1 below st_1 is an instance of its own and reads none.  The tonnes that an instance
    emitted itself (own_co2) stay those of its own rolls."""
    parent = {"st_0": "top", "st_1": "top", "d_0": "st_0", "d_1": "st_1"}
    tl = RealizedTimeline(_place, scope_of={"top": "T", "st_0": "S", "st_1": "S", "d_0": "D0", "d_1": "D1"}, parent_roll=parent)
    use = {"node": pl.Utf8, "period": pl.Utf8, "value": pl.Float64}
    tl.start("d_0")
    tl.write_total("storage_usage", pl.DataFrame([("s", "p1", 4.0)], schema=use, orient="row"))
    tl.write_total("own_co2", _co2([("g", "p1", 3.0, 30.0)]).drop("value"))
    for solve, quantity, rows in (("st_1", "storage_usage", [("s", "p1", 4.0)]), ("st_1", "own_co2", None),
                                  ("d_1", "storage_usage", None)):
        tl.start(solve)
        got = tl.total(quantity, solve=solve, scope=tl.scope(solve))
        assert (None if got is None else got.rows()) == rows, (solve, quantity)


def test_resample_power_whole_and_a_cell_alone() -> None:
    """``whole``: a 2 h step that a 1 h cell covers half is no value (a fix only partly inside its window); two 1 h
    cells 10, 30 → 20.  A step one cell covers alone takes its value exactly (0.1 · 3 / 3 would be 0.1 + 2e-17)."""
    assert resample([(0.0, 1.0, 10.0)], [(0.0, 2.0)], "power", whole=True) == [None]
    assert resample([(0.0, 1.0, 10.0)], [(0.0, 2.0)], "power") == [10.0]
    assert resample([(0.0, 1.0, 10.0), (1.0, 1.0, 30.0)], [(0.0, 2.0)], "power", whole=True) == [20.0]
    assert resample([(0.0, 3.0, 0.1)], [(0.0, 3.0), (1.0, 1.0)], "power") == [0.1, 0.1]


def _design_store(place: dict[tuple[str, str], tuple[str, int, float]], design_time: dict):
    """A realized timeline placing ``(period, step)`` at ``(base, rank, hour)`` and the placed clock of a design."""
    from flextool.engine.solve._run_model._market_clock import DesignClock

    def at(period: str, step: str, duration: float):
        hit = place.get((period, step))
        return None if hit is None else Cell(hit[0], hit[1], hit[2], duration)

    tl = RealizedTimeline(at)
    clock = DesignClock(design_time)
    clock.place(tl.cell)
    return tl, clock


def _hourly(**periods: list[str]) -> dict:
    from flextool.engine.input._solve_state import ActiveTimeEntry

    return {p: [ActiveTimeEntry(t, i, "1") for i, t in enumerate(steps)] for p, steps in periods.items()}


def _flow(rows: list[tuple[str, str, float]]) -> dict[str, pl.DataFrame]:
    return {"flow": pl.DataFrame({"process": "u", "source": "u", "sink": "n", "period": [r[0] for r in rows],
                                  "step": [r[1] for r in rows], "value": [r[2] for r in rows]})}


def _values(tl: RealizedTimeline, steps: dict) -> dict[tuple[str, str], float]:
    frame = tl.fixes("m", steps)["flow"]
    return {(p, s): v for p, s, v in zip(frame["period"], frame["step"], frame["value"])}


def test_fixes_cross_a_period_boundary_on_the_step_clock() -> None:
    """Design p1 (t01..t06, rank 0, hours 0..5) then p2 (t01, t02, rank 1, hours 0, 1): design hours 0..7.  A window
    [5, 8) design hours holds p1 t06, p2 t01, p2 t02 (10 MW).  The decision at 6 h is p2's first step on the step
    clock: p1 t06 ends there and expires, p2's fixes stay; a release from p2 t01 drops the rest of the window."""
    place = {**{("p1", f"t{i:02d}"): ("p1", 0, float(i - 1)) for i in range(1, 7)},
             **{("p2", f"t{i:02d}"): ("p2", 1, float(i - 1)) for i in range(1, 3)}}
    design = _hourly(p1=[f"t{i:02d}" for i in range(1, 7)], p2=["t01", "t02"])
    tl, clock = _design_store(place, design)
    writer = _hourly(p1=["t06"], p2=["t01", "t02"])
    slots = clock.window(5.0, 8.0)
    assert [clock.steps[i][:2] for i in slots] == [("p1", "t06"), ("p2", "t01"), ("p2", "t02")]
    tl.write_fixes("m", _flow([("p1", "t06", 10.0), ("p2", "t01", 10.0), ("p2", "t02", 10.0)]),
                   [clock.cells[i] for i in slots], clock.point(8.0), steps=writer)
    assert _values(tl, writer) == {("p1", "t06"): 10.0, ("p2", "t01"): 10.0, ("p2", "t02"): 10.0}
    assert clock.point(6.0) == TimePoint(1, 0.0)
    tl.expire("m", clock.point(6.0))
    assert _values(tl, writer) == {("p2", "t01"): 10.0, ("p2", "t02"): 10.0}
    released = pl.DataFrame({"process": ["u"], "source": ["u"], "sink": ["n"], "period": ["p2"], "step": ["t01"]})
    tl.release("m", {"flow": released}, steps=_hourly(p2=["t01"]))
    assert _values(tl, writer) == {}
    assert tl.fixes("m", writer, decided=True)["flow"]["value"].to_list() == [10.0, 10.0]


def test_a_forecast_copy_reads_its_fan_and_keeps_its_lowering_to_itself() -> None:
    """Forecast f1 branches from p1 (its steps on p1's cells).  A fix of 30 MW on p1 t01, t02 holds at p1 t01 and at
    f1 t02; f1 lowering t02 to 10 is that forecast's data (not written back), p1 lowering t01 to 15 is."""
    place = {("p1", "t01"): ("p1", 0, 0.0), ("p1", "t02"): ("p1", 0, 1.0), ("f1", "t02"): ("p1", 0, 1.0)}
    tl, clock = _design_store(place, _hourly(p1=["t01", "t02"]))
    tl.write_fixes("m", _flow([("p1", "t01", 30.0), ("p1", "t02", 30.0)]), list(clock.cells), clock.point(2.0),
                   steps=_hourly(p1=["t01", "t02"]))
    roll = {"p1": _hourly(p1=["t01"])["p1"], "f1": _hourly(f1=["t02"])["f1"]}
    assert _values(tl, roll) == {("p1", "t01"): 30.0, ("f1", "t02"): 30.0}
    lowered = pl.DataFrame({"process": "u", "source": "u", "sink": "n", "period": ["p1", "f1"],
                            "step": ["t01", "t02"], "before": [30.0, 30.0], "after": [15.0, 10.0]})
    tl.lower("m", {"flow": lowered})
    assert _values(tl, _hourly(p1=["t01", "t02"])) == {("p1", "t01"): 15.0, ("p1", "t02"): 30.0}


def test_a_step_the_fan_holds_itself_takes_its_own_value() -> None:
    """A planning roll holds t02 in p1 (32 MW) and in its reference forecast f1 (29 MW): the fix is p1's own 32, not
    the sum of the two (the step is placed once, on p1's cell)."""
    place = {("p1", "t01"): ("p1", 0, 0.0), ("p1", "t02"): ("p1", 0, 1.0), ("f1", "t02"): ("p1", 0, 1.0)}
    tl, clock = _design_store(place, _hourly(p1=["t01", "t02"]))
    roll = {"p1": _hourly(p1=["t01", "t02"])["p1"], "f1": _hourly(f1=["t02"])["f1"]}
    tl.write_fixes("m", _flow([("f1", "t02", 29.0), ("p1", "t02", 32.0), ("p1", "t01", 30.0)]), list(clock.cells),
                   clock.point(2.0), steps=roll)
    assert _values(tl, _hourly(p1=["t01", "t02"])) == {("p1", "t01"): 30.0, ("p1", "t02"): 32.0}
