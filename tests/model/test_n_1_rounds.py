"""N-1 security solved in rounds, each with the outages that the last solution did not survive (``solve.n_1_solve_method``
*violated_constraints*; ``engine/solve/_orchestration/_repeated_solves.py`` and ``_n_1_rounds.py``, ``engine/model/_n_1_check.py``).

Hand values, CUR per hour.  Equal reactances; an output x at one corner of a triangle taken at another goes 2/3 over the line between them and
1/3 the other way round.

**A.**  Lines ab, ac, cb of 100 MW, 180 MW at B, gA 20 and gB 50 CUR/MWh.  First solve: 2/3 P ≤ 100: P = 150, 3000 + 1500 = 4500.  After any
outage P goes one way: 50 MW too much on each line.  Second solve: P ≤ 100: 2000 + 4000 = 6000.

**V2.**  ab and cb 200 MW, ac 50; gA 20, gC 30 (at C), gB 50; 180 MW at B.  A and C the outputs of gA and gC: ac carries (A - C)/3.
1. A - C ≤ 150: A = 165, C = 15, 3750.  ab out: ac carries A = 165, 115 too much; cb out: ac carries -C.
2. With (ac, ab), A ≤ 50: A = 50, C = 130, 4900.  cb out: ac carries -130, 80 too much, which it did not before.
3. With (ac, cb), C ≤ 50: A = 50, C = 50, B = 80: 1000 + 1500 + 4000 = 6500.

**V3.**  A without gB, an overload costs 1000 and unserved load 10 000 CUR/MWh: P = 150 and 30 unserved, 303 000; then 50 MW of overload on each line
as well: 453 000."""
from __future__ import annotations

import gc
import re
import weakref

import numpy as np
import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._n_1_check import N1Check
from flextool.engine.model._n_1_flows import Steps, rating_scale
from flextool.engine.output._n_1_report import line_report
from flextool.engine.solve._orchestration import _cascade, _n_1_rounds, _repeated_solves
from flextool.engine.solve._orchestration._lp_solver import LpSolver
from flextool.run_record import RunRecorder, set_active, set_log_only_sink
from flextool.run_warnings import tally
from tests.engine._unit_db import FLEXTOOL_ROOT, b64, make_db, unitsize, utf8
from tests.model._n_1_db import ROLLING, SOLVE, STEPS, by_index, dc_model, names, rating_rows, triangle

pytestmark = pytest.mark.solver


def method(name: str) -> list:
    return ["solve", SOLVE, "n_1_solve_method", b64(name)]


VIOLATED = method("violated_constraints")


class _Solves(list):
    """What each solve of a run was: ``(pairs written, steps, objective as solved)``."""

    @property
    def costs(self) -> list[float]:
        return [cost for _pairs, _steps, cost in self]


@pytest.fixture
def solves(monkeypatch) -> _Solves:
    """The solves of the run; within a sub-solve each starts without a trace of the solution before it (its HiGHS model)."""
    out, last, real = _Solves(), [], LpSolver.solve

    def solve(self, data, settings):
        assert not last or last[0] != settings.roll_label or last[1]() is None
        outcome = real(self, data, settings)
        rows = data.n_1_rows
        out.append((None if rows is None else sorted(rows.select(pl.col("p", "o").cast(pl.Utf8)).unique().rows()),
                    None if rows is None else rows["t"].n_unique(), outcome.solution.obj))
        if settings.hold_scaling_line:
            last[:] = [settings.roll_label, weakref.ref(outcome.solution)]
        return outcome

    monkeypatch.setattr(LpSolver, "solve", solve)
    gc.disable()        # the solution must go without the garbage collector
    yield out
    gc.enable()


def _run(tmp_path_factory, alt: str, model: tuple[list, list], *, chain=("init",)) -> list:
    url, scenario = make_db(tmp_path_factory, alt=alt, entities=model[0], values=model[1], base_chain=list(chain))
    return list(run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(alt), keep_solutions=True).values())


def _mw(step, unit: str) -> dict[str, float]:
    rows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == unit)
    return {t: pytest.approx(v * unitsize(step, unit), abs=1e-4) for t, v in rows.select("t", "value").iter_rows()}


def _case_v2(*extra) -> tuple[list, list]:
    lines = {name: (a, b, {"existing": mw, "reactance": 0.1}) for name, a, b, mw in (("ab", "A", "B", 200.0), ("ac", "A", "C", 50.0), ("cb", "C", "B", 200.0))}
    return dc_model(lines, 180.0, units={"gA": 20.0, "gB": 50.0, "gC": 30.0}, extra=extra)


def _statement(capsys) -> str:
    """What the console says at the end of the last sub-solve."""
    start = "N-1 security of solve "
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith(start)][-1].split(": ", 1)[1]


def _ratios(costs: list[float]) -> list[float]:
    return [cost / costs[0] for cost in costs]


@pytest.mark.parametrize("save_memory", [False, pytest.param(True, marks=pytest.mark.release_only)], ids=["in_process", "save_memory"])
def test_one_round(tmp_path_factory, monkeypatch, solves, capsys, save_memory) -> None:
    if save_memory:
        monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    [step] = _run(tmp_path_factory, f"rounds_a_{int(save_memory)}", triangle(extra=[VIOLATED]))
    # ab is as full after ac as after cb: one of them.
    assert [len(pairs) for pairs, _steps, _cost in solves] == [0, 3]
    assert {line for line, _outage in solves[1][0]} == {"ab", "ac", "cb"}
    assert _ratios(solves.costs) == pytest.approx([1.0, 6000.0 / 4500.0], rel=1e-6)
    assert _mw(step, "gA") == dict.fromkeys(STEPS, 100.0) and _mw(step, "gB") == dict.fromkeys(STEPS, 80.0)
    assert _statement(capsys) == "N-1 secure after 2 solves (12 of 24 rows)"


def test_an_outage_that_only_the_new_dispatch_does_not_survive(tmp_path_factory, solves) -> None:
    [step] = _run(tmp_path_factory, "rounds_v2", _case_v2(VIOLATED))
    assert [pairs for pairs, _steps, _cost in solves] == [[], [("ac", "ab")], [("ac", "ab"), ("ac", "cb")]]
    assert _ratios(solves.costs) == pytest.approx([1.0, 4900.0 / 3750.0, 6500.0 / 3750.0], rel=1e-6)
    assert [_mw(step, unit)[STEPS[0]] for unit in ("gA", "gB", "gC")] == [50.0, 80.0, 50.0]


def test_an_overload_that_is_cheaper_than_avoiding_it(tmp_path_factory, solves, capsys, coded_log) -> None:
    extra = [VIOLATED, ["group", "net", "penalty_n_1_overload", b64(1000.0)]]
    [step] = _run(tmp_path_factory, "rounds_v3", triangle(units={"gA": 20.0}, extra=extra))
    assert _ratios(solves.costs) == pytest.approx([1.0, 453.0 / 303.0], rel=1e-6)
    assert _mw(step, "gA") == dict.fromkeys(STEPS, 150.0)
    # Two rows a line, one of each outage: all three lines have 50 MW too much.
    assert _statement(capsys) == "not N-1 secure after 2 solves (12 of 24 rows): up to 50 MW above the rating on ab after ac"


def test_an_overload_in_one_hour_of_a_coarse_step(tmp_path_factory, capsys) -> None:
    """ab and ab2 of 85 MW between A and B, which balance over two hours; ad-db beside them, out of service in the first.  Demand 100 at B.  With f on
    each of the two, ad-db carries f/2 in the second hour: 4 f + f/2 = 200, f = 44.44.  With ab2 out ab carries 2 f = 88.89 in the first hour, 3.889 too
    much, and 5/3 f = 74.07 in the second.  Their mean, 81.48, is within the rating: no row is broken, but the network is not secure."""
    small, big = {"existing": 85.0, "reactance": 0.1}, {"existing": 1000.0, "reactance": 0.1}
    [step] = _run(tmp_path_factory, "rounds_one_hour", dc_model(
        {"ab": ("A", "B", small), "ab2": ("A", "B", small), "ad": ("A", "D", big),
         "db": ("D", "B", {**big, "availability": by_index("time", dict(zip(STEPS, (0.0, 1.0))))})},
        100.0, units={"gA": 20.0}, extra=[VIOLATED, ["group", "two", "new_stepduration", b64(2.0)]],
        entities=[["group", "two", None], ["group__node", ["two", "A"], None], ["group__node", ["two", "B"], None]]))
    report = line_report(step.flex_data, step.solution, Steps(step.flex_data, None))
    assert report.filter(pl.col("overload") > 0.0).select("connection", "time", "overload").rows() == [
        (line, "t0001", pytest.approx(200.0 / 4.5 * 2.0 - 85.0, abs=1e-4)) for line in ("ab", "ab2")]
    assert re.fullmatch(r"not N-1 secure after 1 solve \(0 of \d+ rows\): up to 3\.889 MW above the rating on (ab after ab2|ab2 after ab)",
                        _statement(capsys))


def test_the_tolerance_goes_by_the_rating(tmp_path_factory, capsys) -> None:
    """Case A in GW: lines of 0.1 and a demand of 0.100009, of which gA may give 0.1: 2 + 50 x 0.000009 = 2.00045.  Without the rows 2.00018."""
    lines = {name: (a, b, {"existing": 0.1, "reactance": 0.1}) for name, a, b in (("ab", "A", "B"), ("ac", "A", "C"), ("cb", "C", "B"))}
    for how in ("all_constraints", "violated_constraints"):
        [step] = _run(tmp_path_factory, f"rounds_gw_{how}", dc_model(lines, 0.100009, extra=[method(how)]))
        assert step.obj / 8760.0 == pytest.approx(2.00045, rel=1e-6), how
        assert line_report(step.flex_data, step.solution, Steps(step.flex_data, None))["overload"].max() == 0.0
    assert _statement(capsys).startswith("N-1 secure after 2 solves")


def test_the_tolerance_of_a_line_without_rating() -> None:
    """The largest rating of its network in the step takes the place of a rating of 0 (a line that the solve retires), not that of a line without a
    limit, and no more than the largest flow there: 200 MW beside a line of 1e6; 1 MW in a network where no line may carry anything."""
    rating = np.array([[0.0, 50.0], [100.0, 0.0], [np.inf, np.inf], [0.0, 7.0], [0.0, 1e6]])
    before = np.array([[0.0, 50.0], [-100.0, 0.0], [300.0, 300.0], [0.0, 7.0], [0.0, -200.0]])
    assert rating_scale(rating, before, np.array([1, 1, 1, 2, 3])).tolist() == [[100.0, 50.0], [100.0, 50.0], [np.inf, np.inf], [1.0, 7.0], [1.0, 1e6]]
    assert rating_scale(np.array([[0.0], [1e6]]), np.array([[0.0], [-200.0]]), np.array([1, 1])).tolist() == [[200.0], [1e6]]


def test_the_run_stops_when_the_rounds_do_not_end(tmp_path_factory, monkeypatch) -> None:
    monkeypatch.setattr(_repeated_solves, "MAX_SOLVES", 2)
    written = []
    from flextool.engine.output import _writer
    real = _writer.write_outputs_for_solve
    monkeypatch.setattr(_writer, "write_outputs_for_solve", lambda *args, **kwargs: (written.append(1), real(*args, **kwargs)))
    with pytest.raises(FlexToolConfigError, match=f"solve {SOLVE}.*after 2 solves.*80 MW on ac after the outage of cb.*all_constraints"):
        _run(tmp_path_factory, "rounds_v4", _case_v2(VIOLATED))
    assert written == []


def test_from_the_tenth_solve_on_every_violated_row_is_added(tmp_path_factory, monkeypatch, solves) -> None:
    monkeypatch.setattr(_n_1_rounds, "ADD_EVERY_FROM", 1)
    _run(tmp_path_factory, "rounds_every", triangle(extra=[VIOLATED]))
    assert solves[1][0] == [("ab", "ac"), ("ab", "cb"), ("ac", "ab"), ("cb", "ab")]


def test_a_roll_starts_with_the_pairs_of_the_last_one(tmp_path_factory, solves) -> None:
    steps = _run(tmp_path_factory, "rounds_v5", triangle(extra=[VIOLATED, *ROLLING]))
    assert [len(pairs) for pairs, _steps, _cost in solves] == [0, 3, 3]
    assert [mw for step in steps for mw in _mw(step, "gA").values()] == [100.0, 100.0]


def test_a_first_guess_that_does_not_help_changes_nothing(tmp_path_factory, monkeypatch, solves) -> None:
    """Pairs that never bind, one of them unknown: the row of ac after cb is there and the rest is found."""
    guess = pl.DataFrame({"p": ["ac", "gone"], "o": ["cb", "ab"], "steps": [5, 9]})
    monkeypatch.setattr(_cascade, "n_1_rounds", lambda data, how, label, _guess: _n_1_rounds.n_1_rounds(data, how, label, guess))
    [step] = _run(tmp_path_factory, "rounds_wrong_guess", triangle(extra=[VIOLATED]))
    assert [len(pairs) for pairs, _steps, _cost in solves] == [1, 4] and solves[0][0] == [("ac", "cb")]
    assert _mw(step, "gA") == dict.fromkeys(STEPS, 100.0)


def test_a_first_guess_has_a_limit(tmp_path_factory, monkeypatch, solves) -> None:
    """A pair has 4 rows here (2 steps, 2 directions).  Of two with room for one the pair that was at its limit in more steps."""
    monkeypatch.setattr(_n_1_rounds, "FIRST_GUESS_ROWS", 7)
    guess = pl.DataFrame({"p": ["ab", "ac"], "o": ["ac", "ab"], "steps": [1, 2]})
    monkeypatch.setattr(_cascade, "n_1_rounds", lambda data, how, label, _guess: _n_1_rounds.n_1_rounds(data, how, label, guess))
    _run(tmp_path_factory, "rounds_guess_limit", triangle(extra=[VIOLATED]))
    assert solves[0][0] == [("ac", "ab")]


def test_a_first_guess_takes_no_more_memory_than_its_rows(tmp_path_factory, monkeypatch) -> None:
    """Of 6 pairs in 48 hours, 96 rows each, a guess of one, and one of all with room for one: no table of more than those 48 cells."""
    ents, vals = triangle(extra=[method("all_constraints")])
    vals = [[*v[:3], by_index("period", {"t0001": 48.0})] if v[2] == "timeset_duration" else v for v in vals]
    [step] = _run(tmp_path_factory, "rounds_guess_memory", (ents, vals))
    check, real, heights = N1Check(step.flex_data), pl.DataFrame.join, []
    pairs = step.flex_data.n_1_pair.select(pl.col("p", "o").cast(pl.Utf8), steps=pl.lit(1)).filter(pl.col("p") != pl.col("o"))
    one = pairs.filter((pl.col("p") == "ab") & (pl.col("o") == "ac"))

    def join(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        heights.append(out.height)
        return out

    monkeypatch.setattr(pl.DataFrame, "join", join)
    for guess, limit in ((one, 100_000), (pairs, 100)):
        assert len(check.rows_of_pairs(guess, limit)) == 48
    assert max(heights) == 48


@pytest.mark.parametrize("how, limit, in_rounds", [("automatic", 23, True), ("automatic", 24, False), ("all_constraints", 0, False)])
def test_automatic_goes_by_the_number_of_rows(tmp_path_factory, monkeypatch, solves, how, limit, in_rounds) -> None:
    """3 lines, 2 other outages each, 2 steps, 2 directions: 24 rows."""
    monkeypatch.setattr(_n_1_rounds, "AUTOMATIC_ROWS", limit)
    _run(tmp_path_factory, f"rounds_{how}_{limit}", triangle(extra=[method(how)]))
    assert [pairs is not None for pairs, _steps, _cost in solves] == ([True, True] if in_rounds else [False])


def test_the_lines_are_reinforced(tmp_path_factory, solves) -> None:
    """Demand 150 and gA alone, lines can be built: 50 MW on each of the three, as with all rows."""
    lines = ("ab", "ac", "cb")
    extra = [VIOLATED] + [["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")]
    for line in lines:
        extra += [["connection", line, "invest_method", b64("invest_no_limit")], ["connection", line, "invest_cost", b64(100.0)],
                  ["connection", line, "lifetime_technical", b64(20.0)]]
    [step] = _run(tmp_path_factory, "rounds_invest", triangle(150.0, units={"gA": 20.0}, extra=extra))
    built = {p: v * unitsize(step, p) for p, v in utf8(step.solution.value("v_invest_p")).select("p", "value").iter_rows()}
    assert built == {line: pytest.approx(50.0, abs=1e-3) for line in lines} and len(solves) == 2


def _two_lengths(how: str) -> tuple[list, list]:
    """The model of :func:`test_coarse_steps_of_two_lengths`."""
    big = {"existing": 1000.0, "reactance": 0.1}
    small = {"existing": 30.0, "reactance": 0.1}
    hours = [f"t{i:04d}" for i in range(1, 5)]
    ents, vals = dc_model({"ab": ("A", "B", small), "ab2": ("A", "B", small), "ac": ("A", "C", big), "cb": ("C", "B", big)}, 20.0, units={"gA": 20.0},
                          extra=[["group", "four", "new_stepduration", b64(4.0)], ["group", "two", "new_stepduration", b64(2.0)],
                                 ["group", "net", "penalty_n_1_overload", b64(1000.0)], method(how),
                                 ["node", "C", "inflow", by_index("time", dict(zip(hours, (-160.0, -160.0, 0.0, 0.0))))]],
                          entities=[["group", "four", None], ["group", "two", None], ["group__node", ["four", "A"], None],
                                    ["group__node", ["four", "B"], None], ["group__node", ["two", "C"], None]])
    return ents, [[*v[:3], by_index("period", {"t0001": 4.0})] if v[2] == "timeset_duration" else v for v in vals]


@pytest.mark.parametrize("how", [pytest.param("all_constraints", marks=pytest.mark.release_only), "violated_constraints"])
def test_coarse_steps_of_two_lengths(tmp_path_factory, how) -> None:
    """ab and ab2 (30 MW) between A and B, which balance over 4 hours; ac and cb over C, which balances over 2.  Demand 20 at B, at C 160 in the
    first two hours and 0 in the others; gA alone.  With f on ab and on ab2 and c the demand at C, ac carries (f + c)/2 and cb (f - c)/2, so
    2.5 f = 20 + 80/2: f = 24.
    With ab2 out ab carries 5/3 f = 40, 10 too much, in a row over 4 hours.  With ac out it carries 1.25 f + c/4 = 70 and 30, 40 and 0 too
    much, in rows over 2 hours.  So the overload is 40 in the first two hours and 0 in the others, whose mean, 20, covers the row over 4 hours.
    The same on ab2.  Of ab the first solve adds the row of ac in the first two hours and that of ab2.
    100 MW at 20 CUR/MWh, and 2 lines with 20 MW on average at 1000."""
    [step] = _run(tmp_path_factory, f"rounds_two_lengths_{how}", _two_lengths(how))
    assert step.obj / 8760.0 == pytest.approx(100.0 * 20.0 + 2 * 20.0 * 1000.0, rel=1e-6)


@pytest.mark.parametrize("limit, in_rounds", [(43, True), (44, False)])
def test_a_coarse_step_with_one_row_counts_once(tmp_path_factory, monkeypatch, solves, capsys, limit, in_rounds) -> None:
    """The model above: ab after ab2 and ab2 after ab have one row for the 4 hours, the 10 other pairs one for each 2 hours: 22, in 2 directions."""
    monkeypatch.setattr(_n_1_rounds, "AUTOMATIC_ROWS", limit)
    log: list[str] = []
    set_log_only_sink(log.append)
    try:
        [step] = _run(tmp_path_factory, f"rounds_count_{limit}", _two_lengths("automatic"))
    finally:
        set_log_only_sink(None)
    written = rating_rows(step.flex_data)
    assert [pairs is not None for pairs, _steps, _cost in solves] == ([True] * len(solves) if in_rounds else [False])
    if in_rounds:
        assert 0 < written < 44 and f"({written} of 44 rows)" in _statement(capsys)
        assert any("4 lines x 4 outages x 4 steps, 44 rows" in line for line in log)
        assert f": {written} rows, " in [line for line in log if line.startswith("N-1 security of solve")][-1]
    else:
        assert written == 44 and any("4 lines x 4 outages x 4 steps, 44 rows" in line for line in log)


def test_the_times_of_all_solves_are_counted(tmp_path_factory, monkeypatch) -> None:
    """timings.csv has one build and one solve row of a sub-solve: the solver's time of all its solves, and the rest until the last of them ends."""
    monkeypatch.setenv("FLEXTOOL_PHASE_TIMING", "1")
    spans, real = [], LpSolver.solve

    def solve(self, data, settings):
        outcome = real(self, data, settings)
        spans.append((outcome.started, outcome.ended))
        return outcome

    monkeypatch.setattr(LpSolver, "solve", solve)
    url, scenario = make_db(tmp_path_factory, alt="rounds_times", entities=_case_v2()[0], values=_case_v2(VIOLATED)[1], base_chain=["init"])
    folder = tmp_path_factory.mktemp("rounds_times")
    run_chain_from_db(url, scenario, work_folder=folder)
    rows = pl.read_csv(folder / "solve_data" / "timings.csv").filter(pl.col("phase") == "per_iter")
    seconds = {name: rows.filter(pl.col("subphase") == name)["seconds"].to_list() for name in ("lp_build", "solve")}
    assert len(spans) == 3 and seconds["solve"] == [pytest.approx(sum(end - start for start, end in spans), abs=1e-5)]
    # Between the solves: the check and the next build.
    assert len(seconds["lp_build"]) == 1 and seconds["lp_build"][0] > spans[1][0] - spans[0][1] + spans[2][0] - spans[1][1]


def test_the_messages_are_those_of_the_last_solve(tmp_path_factory, monkeypatch, capsys, coded_log) -> None:
    """Every solve warns with the number of its N-1 rows: the console, the log and the count have the last one, the run log the others too."""
    from flextool import run_warnings
    from flextool.engine._behaviour_changes import mark_once

    real, scaling = LpSolver._build, []

    def build(self, data, settings):
        if mark_once("a message of the build, once per run"):
            run_warnings.warn_grouped("W-0535", [f"{data.n_1_rows.height} rows"], solve=settings.solve_name)
        return real(self, data, settings)

    from flextool.engine.solve._orchestration import _lp_solver
    monkeypatch.setattr(LpSolver, "_build", build)
    monkeypatch.setattr(_lp_solver, "_autoscale_emit_console_summary", lambda **kwargs: scaling.append(kwargs["ranges_pre"]))
    log: list[str] = []
    set_log_only_sink(log.append)
    record = RunRecorder()
    record.folder = tmp_path_factory.mktemp("rounds_status")
    record._status = {"schema": "flextool.run_status", "schema_version": 1, "run_id": record.run_id, "state": "running", "updated_at": None,
                      "outputs": {"parquet_state": "none"}, "solves": [], "solves_omitted": 0, "warnings": [], "warnings_omitted": 0}
    set_active(record)
    try:
        _run(tmp_path_factory, "rounds_messages", _case_v2(VIOLATED))
    finally:
        set_active(None)
        set_log_only_sink(None)
    assert [entry["times_solved"] for entry in record._status["solves"]] == [3]
    assert "4 rows" in coded_log() and "0 rows" not in coded_log() and "2 rows" not in coded_log()
    assert tally()["W-0535"] == 1 and len(scaling) == 1
    held = [line for line in log if "[W-0535]" in line]
    assert [line.split(":")[0] for line in held] == [f"solve {n} of {SOLVE}, solved again" for n in (1, 2)]
    assert "0 rows" in held[0] and "2 rows" in held[1]
    first, *rounds = [line for line in log if line.startswith("N-1 security of solve")]
    assert "3 lines x 3 outages x 2 steps" in first
    assert [line.split(", solve ")[1][:9] for line in rounds] == ["1: 0 rows", "2: 4 rows", "3: 8 rows"]
    assert "115 MW on ac after ab" in rounds[0] and "80 MW on ac after cb" in rounds[1] and "no row left out is violated" in rounds[2]


def test_a_rejected_solve_ends_the_rounds(tmp_path_factory, solves) -> None:
    """No slack at the nodes and more demand than the units can give: infeasible at the first solve, as with all rows."""
    from flextool.engine.input._solve_state import ModelStatusError

    extra = [VIOLATED] + [["node", n, "penalty_method", b64("off")] for n in "ABC"]
    with pytest.raises(ModelStatusError, match="infeasible"):
        _run(tmp_path_factory, "rounds_infeasible", triangle(5000.0, extra=extra))
    assert len(solves) == 1


def _with_benders(how: str) -> tuple[list, list]:
    """Case A as a part of region A of a Benders solve."""
    ents, vals = triangle(entities=[["group__node", ["region_A", n], None] for n in "ABC"])
    return ents, [v for v in vals if v[0] != "timeset"] + [["solve", "lh2_trade_invest", "n_1_solve_method", b64(how)]]


def _run_benders(tmp_path_factory, how: str) -> list:
    ents, vals = _with_benders(how)
    url, scenario = make_db(tmp_path_factory, alt=f"rounds_benders_{how}", entities=ents, values=vals,
                            base_chain=["lh2_three_region", "lh2_three_region_trade_invest"],
                            fixture_json=FLEXTOOL_ROOT / "tests" / "fixtures" / "lh2_three_region_trade_invest.json")
    return list(run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(f"rounds_benders_{how}"), keep_solutions=True).values())


def test_benders_solves_with_every_outage(tmp_path_factory, monkeypatch, solves) -> None:
    """Also with more rows than *automatic* solves at once: the final solve is one, and gA gives the 100 MW that every outage allows."""
    monkeypatch.setattr(_n_1_rounds, "AUTOMATIC_ROWS", 0)
    [step] = _run_benders(tmp_path_factory, "automatic")
    assert step.is_benders and [pairs for pairs, _steps, _cost in solves] == [None]
    output = _mw(step, "gA")
    assert len(output) == 48 and all(mw == 100.0 for mw in output.values())


def test_violated_constraints_is_refused_with_benders(tmp_path_factory, solves) -> None:
    with pytest.raises(FlexToolConfigError, match="solve 'lh2_trade_invest': n_1_solve_method violated_constraints.*benders"):
        _run_benders(tmp_path_factory, "violated_constraints")
    assert solves == []
