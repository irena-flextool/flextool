"""The results of N-1 security in runs whose solves differ: one leaves it out, has other lines, no overload, steps that it only looks ahead to, or
realizes nothing.  Every table is read from the parquet, CSV and Excel files, and the cost line also from the results database.

Hand values with the networks of ``_n_1_db`` (MW, two steps of one hour per period, so an hour stands for 4380 hours of the year).  **Triangle**,
gA alone at 20 CUR/MWh, demand 150: the outage of ab puts 150 on ac and cb, that of ac or cb puts 150 on ab.  With ratings of 100 and a
penalty of 1000 CUR/MWh each line is 50 MW over: 50 000 CUR a line and hour, 438 MCUR a line and year, 438 GWh a year; 150 MW · 8760 h · 20 CUR = 26.28
MCUR a year for gA.  With a ratio of 2 every line is at 150 of 200.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import openpyxl
import pytest

from flextool.engine import run_chain_from_db
from flextool.lean_parquet import read_lean_parquet
from flextool.update_flextool.db_handle import open_database_mapping
from tests.engine._unit_db import FLEXTOOL_ROOT, RunCache, b64, make_db, write_run_outputs
from tests.model._n_1_db import ROLLING, SOLVE, by_index, dc_model, names, triangle
from tests.model.test_n_1_injection import OVERLOAD_10000, _town

pytestmark = pytest.mark.solver

_RUNS = RunCache()
LINES = ("ab", "ac", "cb")
P20, P25 = ("p2020",), ("p2025",)
COST = "N-1 overload penalty"
#: The outage after which each line is fullest; of equal ones the first by name.
WORST = {"ab": "ac", "ac": "ab", "cb": "ab"}
TABLES = ("n_1_loading_dt_e", "n_1_worst_outage_dt_e", "n_1_loading_d_e", "n_1_worst_outage_d_e", "n_1_lost_dt_e", "n_1_lost_d_e",
          "costs_dt_p", "annualized_costs_d_p")
#: The names of the cost tables in the CSV files and the workbook.
SHOWN = {"costs_dt_p": "costs__dt", "annualized_costs_d_p": "annualized_costs__d"}
#: Rolls of one step that look one step ahead.
LOOKING_AHEAD = [[*row[:3], b64(2.0)] if row[2] == "rolling_solve_horizon" else row for row in ROLLING]


def _map(index: str, inner: "dict[str, object]") -> dict:
    """A map in a map: the content of a map parameter."""
    return {"type": "map", "index_type": "str", "index_name": index, "data": [[key, value] for key, value in inner.items()]}


def _solves(**solves: tuple) -> tuple[list, list]:
    """``name = (periods, realized periods, {parameter: value})``: single solves of 2 steps a period, as ``(entities, values)``."""
    values = [["model", "flexTool", "solves", names(list(solves))]]
    for solve, (periods, realized, more) in solves.items():
        given = {"period_timeset": by_index("period", dict.fromkeys(periods, "2day")), "solve_mode": b64("single_solve"),
                 "years_represented": by_index("period", dict.fromkeys(periods, 5.0)), "realized_periods": names(list(realized)), **more}
        values += [["solve", solve, name, value] for name, value in given.items()]
    return [["solve", solve, None] for solve in solves], values


def _triangle(solves: tuple[list, list] = ([], []), **kwargs) -> tuple[list, list]:
    penalty = [] if kwargs.get("method") == "dc_power_flow_n_0" else [["group", "net", "penalty_n_1_overload", b64(1000.0)]]
    return triangle(150.0, units={"gA": 20.0}, extra=[*penalty, *solves[1], *kwargs.pop("extra", ())], entities=[*solves[0], *kwargs.pop("entities", ())], **kwargs)


def _without_n_1(method: str = "n_1") -> dict:
    return {"reduce_network_detail_method": b64(method)}


# ─── the tables as each writer has them ────────────────────────────────────


def _number(text) -> object:
    try:
        return None if text in (None, "") else float(text)
    except ValueError:
        return text


class Written:
    """The results of a run: ``cells[table][column]`` = the values by row; a table that is not there is None."""

    def __init__(self, tmp_path_factory, alt: str, model: tuple[list, list]) -> None:
        steps, work, scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=model[0], values=model[1], results=True)
        self.out = tmp_path_factory.mktemp(f"{alt}_out")
        self.url = "sqlite:///" + (self.out / "results.sqlite").as_posix()
        self.folder = write_run_outputs(steps, work, scenario, self.out, write_methods=("parquet", "csv", "excel", "spinedb"), results_db_url=self.url)
        self.objective = sum(step.solution.obj for step in steps.values()) / 1e6
        [path] = self.out.rglob("*.xlsx")
        book = openpyxl.load_workbook(path)
        self.cells = {name: self._table(name, book) for name in TABLES}
        book.close()

    def _table(self, name: str, book) -> "dict | None":
        """The parquet table, after a check that the CSV file and the sheet have the same cells."""
        file, shown = self.folder / f"{name}.parquet", SHOWN.get(name, name)
        found = [path for path in self.out.rglob("*.csv") if path.stem == shown]
        if not file.exists():
            assert name in SHOWN or (not found and shown not in book.sheetnames), name
            return None
        table = read_lean_parquet(file).without_first_level()
        rows = [list(row) for row in table.values.rows()]
        same = [[x if x is None or isinstance(x, str) else pytest.approx(x, rel=1e-5, abs=1e-6) for x in row] for row in rows]
        periods, levels = set(table.rows["period"]), table.rows.width
        if found:
            with open(found[0], encoding="utf-8", newline="") as stream:
                read = [row for row in csv.reader(stream) if len(row) > 1 and row[1] in periods]
            assert [[_number(x) for x in row[1 + levels:]] for row in read] == same, f"{name}: CSV"
        if shown in book.sheetnames and rows:
            read = [[cell.value for cell in row] for row in book[shown].iter_rows()][-len(rows):]
            assert [[x if isinstance(x, str) else _number(x) for x in row[levels:levels + len(rows[0])]] for row in read] == same, f"{name}: Excel"
        assert name in SHOWN or (found and shown in book.sheetnames), name
        return {column[0] if len(column) == 1 else column: [row[i] for row in rows] for i, column in enumerate(table.columns.rows())}

    def of(self, table: str, parameter: str) -> dict[str, list]:
        """``{connection: values}``."""
        return {line: values for (line, what), values in self.cells[table].items() if what == parameter}


def _near(values: list) -> list:
    return [v if v is None or isinstance(v, str) else pytest.approx(v, rel=1e-6, abs=1e-9) for v in values]


def _each(*values) -> dict[str, list]:
    return {line: _near(list(values)) for line in LINES}


def _insecure(log: str) -> list[str]:
    """What W-0411 says of each solve."""
    return [line.partition("Warning: ")[2].partition(" (")[0] for line in log.splitlines() if "is not N-1 secure" in line]


# ─── one solve has it ──────────────────────────────────────────────────────


@pytest.mark.parametrize("left_out, first", [("n_1", True), *(pytest.param(*case, marks=pytest.mark.release_only) for case in (("n_1", False), ("dc_power_flow", False), ("dc_power_flow", True)))])
def test_one_solve_leaves_n_1_out(tmp_path_factory, coded_log, left_out, first) -> None:
    """The cells of the solve without it are empty, but its cost is 0; the costs of both add up to the objectives."""
    without, there = (("s1", P20), ("s2", P25)) if first else (("s2", P25), ("s1", P20))
    run = Written(tmp_path_factory, f"n1u_{left_out}_{first}", _triangle(_solves(**{
        solve: (periods, periods, _without_n_1(left_out) if solve == without[0] else {}) for solve, periods in sorted([without, there])})))

    def cells(with_it, without_it=None, steps: int = 1) -> list:
        return [without_it] * steps + [with_it] * steps if first else [with_it] * steps + [without_it] * steps

    for parameter, value in (("loading", 1.5), ("flow_after", 150.0), ("rating_after", 100.0), ("overload", 50.0)):
        assert run.of("n_1_loading_dt_e", parameter) == _each(*cells(value, steps=2)), parameter
    for parameter, value in (("loading_max", 1.5), ("overload_hours", 8760.0), ("overload_energy", 438000.0)):
        assert run.of("n_1_loading_d_e", parameter) == _each(*cells(value)), parameter
    for parameter in ("outage", "overload_outage"):
        assert run.of("n_1_worst_outage_dt_e", parameter) == {line: cells(outage, steps=2) for line, outage in WORST.items()}, parameter
        assert run.of("n_1_worst_outage_d_e", parameter) == {line: cells(outage) for line, outage in WORST.items()}, parameter
    assert run.of("n_1_worst_outage_d_e", "time") == {line: cells("t0001") for line in LINES}
    assert run.cells["n_1_lost_dt_e"] is None
    assert run.cells["costs_dt_p"][COST] == _near(cells(150000.0, 0.0, steps=2))
    assert run.cells["annualized_costs_d_p"][COST] == _near(cells(1314.0, 0.0))
    discounted = read_lean_parquet(run.folder / "costs_discounted_d_p.parquet")
    assert sum(discounted.values[c].sum() for c in discounted.values.columns) == pytest.approx(run.objective, rel=1e-9)
    assert _insecure(coded_log()) == [f"solve '{there[0]}' is not N-1 secure: 3 lines, 2 steps, worst 50 MW on ab after ac"]


def _plain(value):
    return {str(i): _plain(v) for i, v in zip(value.indexes, value.values)} if hasattr(value, "indexes") else value


@pytest.mark.nightly_heavy
def test_the_cost_line_in_the_results_database(tmp_path_factory) -> None:
    """Of the run and by line, and the same in a database that is written again from the parquet files."""
    from flextool.process_outputs.write_outputs import write_outputs

    run = Written(tmp_path_factory, "n1u_n_1_True", _triangle(_solves(s1=(P20, P20, _without_n_1()), s2=(P25, P25, {}))))
    again = tmp_path_factory.mktemp("n1u_again")
    shutil.copytree(run.folder, again / "output_parquet" / run.folder.name)
    url = "sqlite:///" + (again / "results.sqlite").as_posix()
    write_outputs(scenario_name=run.folder.name, output_location=str(again), subdir=run.folder.name, write_methods=["spinedb"], results_db_url=url,
                  output_config_path=str(FLEXTOOL_ROOT / "flextool" / "schemas" / "default_plots.yaml"), fallback_output_location=str(again), read_parquet_dir=True)
    for database in (run.url, url):
        with open_database_mapping(database) as db:
            costs = {(value["entity_class_name"], value["entity_byname"][0]): _plain(value["parsed_value"])
                     for value in db.find_parameter_values(parameter_definition_name="cost_annualized")}
            [total] = [_plain(value["parsed_value"])[COST] for value in db.find_parameter_values(parameter_definition_name="cost_discounted_total")]
        assert {entity: of[COST] for entity, of in costs.items() if COST in of} == {
            ("model", "cost"): {"s1": {"p2020": 0.0}, "s2": {"p2025": pytest.approx(1314.0)}},
            **{("connection", line): {"s1": {"p2020": 0.0}, "s2": {"p2025": pytest.approx(438.0)}} for line in LINES}}
        assert total == pytest.approx(6570.0)       # the 5 years of p2025


def test_a_period_that_two_solves_share(tmp_path_factory, coded_log) -> None:
    """s1 leaves N-1 security out of the first two hours of p2020, s2 has it in the next two: an hour is 2190 hours of the year.  The period table has what the hours of
    s2 give."""
    later = {"period_timeset": by_index("period", {"p2020": "later"})}
    entities, values = _solves(s1=(P20, P20, _without_n_1()), s2=(P20, P20, later))
    values += [["timeset", "later", "timeline", b64("y2020")], ["timeset", "later", "timeset_duration", by_index("timestep", {"t0003": 2.0})]]
    run = Written(tmp_path_factory, "n1u_shared", _triangle(([*entities, ["timeset", "later", None]], values)))
    assert run.of("n_1_loading_dt_e", "overload") == _each(None, None, 50.0, 50.0)
    assert run.of("n_1_loading_d_e", "loading_max") == _each(1.5)
    assert run.of("n_1_loading_d_e", "overload_hours") == _each(4380.0)
    assert run.of("n_1_loading_d_e", "overload_energy") == _each(219000.0)
    assert run.of("n_1_worst_outage_d_e", "overload_time") == {line: ["t0003"] for line in LINES}
    assert run.cells["costs_dt_p"][COST] == _near([0.0, 0.0, 150000.0, 150000.0])
    assert run.cells["annualized_costs_d_p"][COST] == _near([657.0])
    assert _insecure(coded_log()) == ["solve 's2' is not N-1 secure: 3 lines, 2 steps, worst 50 MW on ab after ac"]


# ─── the solves have other lines, outages and losses ───────────────────────


def test_the_solves_have_other_lines(tmp_path_factory, coded_log) -> None:
    """cb is out of service in p2020: ab carries the 150 MW alone, its outage loses them, and that of ac loses 0 MW.  In p2025 no outage splits the
    network; ab may carry 200 there, so only ac and cb are over, after ab."""
    entities, values = _triangle(_solves(s1=(P20, P20, {}), s2=(P25, P25, {})),
                                 extra=[["connection", "cb", "availability", by_index("period", {"p2020": 0.0, "p2025": 1.0})]])
    values = [[*v[:3], b64(200.0)] if v[:3] == ["connection", "ab", "existing"] else v for v in values]
    run = Written(tmp_path_factory, "n1u_lines", (entities, values))
    assert run.cells["n_1_lost_dt_e"] == {"ab": _near([150.0, 150.0, None, None]), "ac": [0.0, 0.0, None, None]}
    assert run.cells["n_1_lost_d_e"] == {"ab": _near([150.0, None]), "ac": [0.0, None]}
    assert run.of("n_1_loading_dt_e", "loading") == {"ab": _near([None, None, 0.75, 0.75]), **{line: _near([None, None, 1.5, 1.5]) for line in ("ac", "cb")}}
    assert run.of("n_1_worst_outage_d_e", "outage") == {line: [None, outage] for line, outage in WORST.items()}
    assert run.of("n_1_worst_outage_d_e", "overload_outage") == {"ab": [None, None], "ac": [None, "ab"], "cb": [None, "ab"]}
    assert run.cells["costs_dt_p"][COST] == _near([0.0, 0.0, 100000.0, 100000.0])
    assert _insecure(coded_log()) == ["solve 's2' is not N-1 secure: 2 lines, 2 steps, worst 50 MW on ac after ab"]


@pytest.mark.release_only
def test_the_first_solve_loses_nothing(tmp_path_factory, coded_log) -> None:
    """One line A-B, demand 80 at B.  In p2020 gB gives it, so the outage loses 0 MW, which is not empty; in p2025 gB is away: 80."""
    solves = _solves(s1=(P20, P20, {}), s2=(P25, P25, {}))
    run = Written(tmp_path_factory, "n1u_lost", dc_model(
        {"ab": ("A", "B", {"existing": 100.0, "reactance": 0.1})}, 80.0, units={"gA": 20.0, "gB": 1.0}, entities=solves[0],
        extra=[*solves[1], ["unit", "gB", "availability", by_index("period", {"p2020": 1.0, "p2025": 0.0})]]))
    assert run.cells["n_1_lost_dt_e"] == {"ab": _near([0.0, 0.0, 80.0, 80.0])}
    assert run.cells["n_1_lost_d_e"] == {"ab": _near([0.0, 80.0])}
    with open_database_mapping(run.url) as db:
        by_step, by_period = ([_plain(value["parsed_value"]) for value in db.find_parameter_values(entity_class_name="model", parameter_definition_name=name)]
                              for name in ("n_1_lost_t", "n_1_lost"))
    near_80 = pytest.approx(80.0)
    assert by_step == [{"ab": {"s1": {"p2020": {"t0001": 0.0, "t0002": 0.0}}, "s2": {"p2025": {"t0001": near_80, "t0002": near_80}}}}]
    assert by_period == [{"ab": {"s1": {"p2020": 0.0}, "s2": {"p2025": near_80}}}]
    assert run.cells["n_1_loading_dt_e"] is None and COST not in run.cells["costs_dt_p"]
    assert _insecure(coded_log()) == []


@pytest.mark.parametrize("left_out", ["reserves", "n_1"])
def test_the_outages_of_units_in_one_solve_only(tmp_path_factory, coded_log, left_out) -> None:
    """The town of ``test_n_1_injection`` without L, a reserve that replaces the 100 MW of U.  s1 leaves something out.

    *reserves*: the lines are still checked in s1, where nothing flows on them; in s2 15 of the 100 MW cannot come (35 from B, 50 from C).
    *n_1*: nothing is checked in s1; in s2 the overload is cheaper, 50 MW from each side: 50 on ab, 10 too much, and nothing on cb."""
    method = "reduce_system_detail_method" if left_out == "reserves" else "reduce_network_detail_method"
    entities, values = _solves(s1=(P20, P20, {method: b64(left_out)}), s2=(P25, P25, {}))
    model = _town(last_resort=False).rows(*([OVERLOAD_10000] if left_out == "reserves" else []), *values)
    run = Written(tmp_path_factory, f"n1u_town_{left_out}", ([*model[0], *entities], model[1]))
    flows, outage, overload = run.of("n_1_loading_dt_e", "flow_after"), run.of("n_1_worst_outage_dt_e", "outage"), run.of("n_1_loading_d_e", "overload_hours")
    if left_out == "reserves":
        assert flows == {"ab": _near([0.0, 0.0, -40.0, -40.0]), "ac": _near([0.0, 0.0, -45.0, -45.0]), "cb": _near([0.0, 0.0, 5.0, 5.0])}
        assert outage == {line: [first, first, "U (fast up)", "U (fast up)"] for line, first in WORST.items()}
        assert overload == _each(0.0, 0.0) and COST not in run.cells["costs_dt_p"]
        assert _insecure(coded_log()) == ["solve 's2' is not N-1 secure: reserve does not cover 1 outage, 2 steps, worst 15 MW after U"]
    else:
        assert flows["ab"] == flows["ac"] == _near([None, None, -50.0, -50.0])
        assert flows["cb"] == [None, None, 0.0, 0.0]        # not the noise of the sum
        assert outage == dict.fromkeys(LINES, [None, None, "U (fast up)", "U (fast up)"])
        assert overload == {"ab": _near([None, 8760.0]), "ac": [None, 0.0], "cb": [None, 0.0]}
        assert run.cells["costs_dt_p"][COST] == _near([0.0, 0.0, 50000.0, 50000.0])       # 10 MW at the default penalty of 5000
        assert _insecure(coded_log()) == ["solve 's2' is not N-1 secure: 1 lines, 2 steps, worst 10 MW on ab after U"]


# ─── steps that are only planned ───────────────────────────────────────────


@pytest.mark.release_only
def test_rolls_that_look_ahead(tmp_path_factory, coded_log) -> None:
    """A ratio of 2 in the first hour and 1 in the second.  The first roll sees the overload of the second hour too, but does not realize it."""
    run = Written(tmp_path_factory, "n1u_rolls", _triangle(extra=LOOKING_AHEAD, ratio=by_index("time", {"t0001": 2.0, "t0002": 1.0})))
    assert run.of("n_1_loading_dt_e", "overload") == _each(0.0, 50.0)
    assert run.of("n_1_worst_outage_dt_e", "overload_outage") == {line: [None, outage] for line, outage in WORST.items()}
    assert run.of("n_1_loading_d_e", "overload_hours") == _each(4380.0)
    assert run.of("n_1_loading_d_e", "overload_energy") == _each(219000.0)
    assert run.cells["costs_dt_p"][COST] == _near([0.0, 150000.0])
    assert _insecure(coded_log()) == [f"solve '{SOLVE}' is not N-1 secure: 3 lines, 1 steps, worst 50 MW on ab after ac"]


def test_rolls_that_look_ahead_to_a_loss_without_reserve(tmp_path_factory, coded_log) -> None:
    """U gives 50 MW in the first hour, which can all be replaced, and 100 in the second, of which 85 can."""
    model = _town(last_resort=False, demand={"A": by_index("time", {"t0001": -50.0, "t0002": -100.0})}).rows(OVERLOAD_10000, *LOOKING_AHEAD)
    run = Written(tmp_path_factory, "n1u_rolls_short", model)
    assert run.of("n_1_loading_dt_e", "overload") == _each(0.0, 0.0)
    assert _insecure(coded_log()) == [f"solve '{SOLVE}' is not N-1 secure: reserve does not cover 1 outage, 1 steps, worst 15 MW after U"]


def _ahead() -> tuple[list, list]:
    """One solve of two periods that realizes only p2020, where every line may carry 200 after an outage; in p2025 it is 100."""
    return _triangle(_solves(s1=(P20 + P25, P20, {"n_1_solve_method": b64("violated_constraints")})), ratio=by_index("period", {"p2020": 2.0, "p2025": 1.0}))


def test_an_overload_that_is_only_planned(tmp_path_factory, coded_log) -> None:
    """No overload, no cost line and no warning; an outage without an overload has no name."""
    run = Written(tmp_path_factory, "n1u_ahead", _ahead())
    assert run.of("n_1_loading_dt_e", "loading") == _each(0.75, 0.75)
    assert run.of("n_1_loading_d_e", "loading_max") == _each(0.75)
    for parameter in ("overload_hours", "overload_energy"):
        assert run.of("n_1_loading_d_e", parameter) == _each(0.0), parameter
    assert run.of("n_1_worst_outage_dt_e", "overload_outage") == dict.fromkeys(LINES, [None, None])
    for parameter in ("overload_outage", "overload_outage_kind", "overload_time"):
        assert run.of("n_1_worst_outage_d_e", parameter) == dict.fromkeys(LINES, [None]), parameter
    assert COST not in run.cells["costs_dt_p"] and COST not in run.cells["annualized_costs_d_p"]
    assert _insecure(coded_log()) == []


def test_the_console_speaks_of_every_step_that_a_solve_plans(tmp_path_factory, capsys) -> None:
    """Unlike the tables and the warning, as ``docs/reference/groups.md`` says."""
    entities, values = _ahead()
    url, scenario = make_db(tmp_path_factory, alt="n1u_said", base_chain=["init"], entities=entities, values=values)
    run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp("n1u_said"))
    [line] = [line for line in capsys.readouterr().out.splitlines() if line.startswith("N-1 security of solve")]
    assert line.startswith("N-1 security of solve s1: not N-1 secure after ") and line.endswith(": up to 50 MW above the rating on ab after ac")


@pytest.mark.parametrize("horizon", [pytest.param("no", marks=pytest.mark.release_only), "yes"])
def test_a_run_that_realizes_nothing(tmp_path_factory, coded_log, horizon) -> None:
    """Two forecasts of p2020 and no realized branch, with and without ``output_horizon``: no table of N-1 security, no cost line, no warning, though both
    forecasts have an overload."""
    forecasts = by_index("period", {"p2020": _map("branch", {
        branch: _map("analysis_time", {"t0001": _map("realized", {"no": 0.5})}) for branch in ("up", "down")})})
    run = Written(tmp_path_factory, f"n1u_nothing_{horizon}", _triangle(
        entities=[["group", "forecast", None], ["group__node", ["forecast", "B"], None]],
        extra=[["group", "forecast", "include_stochastics", b64("yes")], ["solve", SOLVE, "dispatch_realization_method", b64("within_solve")],
               ["solve", SOLVE, "stochastic_branches", forecasts], ["model", "flexTool", "output_horizon", b64(horizon)]]))
    # gA 26.28 MCUR and 3 lines of 438 MCUR in the year: the LP has the overloads.
    assert run.objective == pytest.approx(26.28 + 1314.0, rel=1e-6)
    assert [name for name in TABLES if name.startswith("n_1") and run.cells[name] is not None] == []
    assert run.cells["costs_dt_p"]["other operational"] == [] and COST not in run.cells["costs_dt_p"]
    assert COST not in run.cells["annualized_costs_d_p"]
    assert _insecure(coded_log()) == []


# ─── the comparison ────────────────────────────────────────────────────────


@pytest.mark.nightly_heavy
@pytest.mark.parametrize("order", [("none", "secure", "one"), pytest.param(("one", "none", "secure"), marks=pytest.mark.release_only)], ids="-".join)
def test_a_comparison_of_runs_with_and_without_n_1(tmp_path_factory, order) -> None:
    """*one*: only s2 (p2025) has it, with overloads.  *none*: a run of p2020 without it.  *secure*: a run of p2020 without an overload.  The steps of the
    runs are united; the run without has no column, and the cost line only the run with a cost."""
    from flextool._resources import package_data_path
    from flextool.scenario_comparison.db_reader import build_scenario_folders_from_dir, get_scenario_results
    from flextool.scenario_comparison.orchestrator import run as compare

    one_solve = _solves(s1=(P20, P20, {}))
    runs = {"one": Written(tmp_path_factory, "n1u_n_1_True", _triangle(_solves(s1=(P20, P20, _without_n_1()), s2=(P25, P25, {})))),
            "none": Written(tmp_path_factory, "n1u_n_0", _triangle(one_solve, method="dc_power_flow_n_0")),
            "secure": Written(tmp_path_factory, "n1u_secure", _triangle(one_solve, ratio=2.0))}
    base, plots = tmp_path_factory.mktemp("n1u_compared"), tmp_path_factory.mktemp("n1u_plots")
    for name, run in runs.items():
        shutil.copytree(run.folder, base / name)
    folders = build_scenario_folders_from_dir(base, list(order))
    _folders, results = get_scenario_results(parquet_subdir="", scenario_folders=folders)

    def cells(name: str) -> dict:
        table = getattr(results, name)
        return {column: table.values[f"c{i}"].to_list() for i, column in enumerate(table.columns.rows())}

    outages, hours, costs = cells("n_1_worst_outage_dt_e"), cells("n_1_loading_d_e"), cells("annualized_costs_d_p")
    assert list(dict.fromkeys(column[0] for column in outages)) == [name for name in order if name != "none"]
    for line, outage in WORST.items():
        assert outages["one", line, "overload_outage"] == [None, None, outage, outage] and outages["secure", line, "overload_outage"] == [None] * 4
        assert outages["secure", line, "outage"] == [outage, outage, None, None]
        assert hours["one", line, "overload_hours"] == _near([None, 8760.0]) and hours["secure", line, "overload_hours"] == [0.0, None]
    assert {column: _near(values) for column, values in costs.items() if column[1] == COST} == {("one", COST): _near([0.0, 1314.0])}

    compare(db_url=None, parquet_subdir="", plot_dir=str(plots), output_config_path=str(package_data_path("schemas/default_plots.yaml")),
            active_configs=["default"], plot_rows=[0, 167], write_to_xlsx=True, write_dispatch_xlsx=False, dispatch_plots=False, scenario_folders=folders)
    [path] = Path(plots).rglob("*.xlsx")
    book = openpyxl.load_workbook(path)
    rows = [[cell.value for cell in row] for row in book["n_1_worst_outage_dt_e"].iter_rows()]
    book.close()
    assert [row[2:] for row in rows[-4:]] == [list(row) for row in zip(*outages.values(), strict=True)]
