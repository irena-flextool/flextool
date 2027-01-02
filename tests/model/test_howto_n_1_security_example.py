"""The how-to on N-1 security and new lines (``docs/how_to/n_1_security.md``) does what each of its sections says.

``flextool/schemas/canonical_databases/howto_n_1_security.json``: one day of 24 hours at three levels of demand, 8 h of night (east 190,
town 40 MW: 230), 12 h of day (360 + 70: 430) and 4 h of peak, 17-20 (430 + 90: 520).  ``coal_west`` 5 x 150 MW at 20 CUR/MWh,
``gas_east`` 300 MW at 60.  Two paths of two equal lines of 200 MW join west and east, over north and over south, so each carries half of
what coal_west produces, P.  ``town_line`` (100 MW) alone joins the town to east.

Hand values (MW; costs in M CUR a year are 365 days):

    n_0         P <= 400: 230 / 400 / 400.  A day: 8 h * 4600 + 12 h * (8000 + 1800) + 4 h * (8000 + 7200) = 215 200 CUR
    N-1         when a line of one path fails, the other path carries all of P, so P <= 200, or 240 where a line can carry 1.2 of its rating
    n_1_lines   P = 200, and 220 at peak, where gas_east is full: 20 MW too much on each of the four lines, after the loss of the other path
                8 * (4000 + 1800) + 12 * (4000 + 13 800) + 4 * (4400 + 18 000) = 349 600, and 4 h * 4 lines * 20 MW * 1000 = 320 000
    n_1_rating  230 / 240 / 240: 8 * 4600 + 12 * (4800 + 11 400) + 4 * (4800 + 16 800) = 317 600
    west_east   the possible new line, 300 MW between west and east with the reactance of one line: it carries P/2 and each path P/4

The other values are derived in the tests.
"""
from __future__ import annotations

import contextlib
import io

import pytest

from flextool.engine.solve._solver_dispatch import integer_variables
from flextool._resources import package_data_path
from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import uncovered_report
from flextool.lean_parquet import read_lean_parquet
from flextool.update_flextool.initialize_database import initialize_database
from tests.engine._unit_db import write_run_outputs

pytestmark = pytest.mark.solver

RING = ("north_east", "south_east", "west_north", "west_south")
NIGHT = [h for h in range(24) if h < 7 or h == 23]
PEAK = [17, 18, 19, 20]
DAY = [h for h in range(24) if h not in NIGHT and h not in PEAK]
#: Annuity of 1000 CUR/kW over 30 years at 5 %, paid at the start of the year, CUR/MW: 1e6 * 0.05 / (1 - 1.05**-30) / 1.05.
LINE_COST = 61_953.75


def levels(night, day, peak) -> list:
    """The value of each hour of the day."""
    return [night if h in NIGHT else peak if h in PEAK else day for h in range(24)]


#: The steps of the how-to without a rule, or with one that a later step has too: each is a run of the example.
AT_NIGHT = pytest.mark.nightly_heavy


@pytest.fixture(scope="module")
def db_url(tmp_path_factory) -> str:
    sqlite = tmp_path_factory.mktemp("howto_n_1_security") / "n_1_security.sqlite"
    with contextlib.redirect_stdout(io.StringIO()):
        initialize_database(str(package_data_path("schemas/canonical_databases/howto_n_1_security.json")), str(sqlite))
    return f"sqlite:///{sqlite}"


class Results:
    """The result tables of one scenario."""

    def __init__(self, folder, steps) -> None:
        self.folder = folder
        #: ``{outage: the MW that reserve does not cover in each hour}`` (W-0411).
        self.uncovered: dict[str, list[float]] = {}
        for step in steps.values():
            if step.flex_data.n_1_case is not None and (short := uncovered_report(step.flex_data, step.solution, Steps(step.flex_data, None))) is not None:
                for outage, time, mw in short.select("outage", "time", "uncovered").iter_rows():
                    self.uncovered.setdefault(outage, [0.0] * 24)[int(time[1:]) - 1] = mw
        #: ``{solve: its integer variables}``.
        self.integers = {solve: set(integer_variables(step.solution)) for solve, step in steps.items()}

    def cells(self, name: str) -> dict[tuple, list]:
        """``{column labels: the values of the rows}``."""
        table = read_lean_parquet(self.folder / f"{name}.parquet").without_first_level()
        return {column: table.values[f"c{i}"].to_list() for i, column in enumerate(table.columns.rows())}

    def output(self, unit: str) -> list[float]:
        return next(v for k, v in self.cells("unit_outputNode_dt_ee").items() if k[0] == unit)

    def flow(self, connection: str) -> list[float]:
        return next(v for k, v in self.cells("connection_dt_eee").items() if k[0] == connection)

    def of_line(self, table: str, line: str, parameter: str) -> list:
        return self.cells(table)[(line, parameter)]

    def lost(self) -> list[float]:
        return self.cells("n_1_lost_dt_e")[("town_line",)]

    def shortfall(self) -> list[float]:
        found = list(self.cells("nodeGroup_slack_reserve_dt_eeg").values())
        return [v or 0.0 for v in found[0]] if found else [0.0] * 24

    def costs(self) -> dict[str, float]:
        """M CUR a year, the categories that are not 0."""
        return {k[-1]: v[0] for k, v in self.cells("annualized_costs_d_p").items() if v[0]}

    def invested(self, kind: str) -> dict[str, float]:
        """``{entity: MW}`` of the lines (*kind* connection) or units that a solve built."""
        table = read_lean_parquet(self.folder / f"{kind}_capacity_ed_p.parquet")
        column = [c[-1] for c in table.columns.rows()].index("invested")
        return {row[0]: mw for row, mw in zip(table.rows.rows(), table.values[f"c{column}"].to_list(), strict=True) if mw}


@pytest.fixture(scope="module")
def results(tmp_path_factory, db_url):
    """The results of a scenario, solved once per module."""
    from flextool.engine import run_chain_from_db

    done: dict[str, Results] = {}

    def of(scenario: str) -> Results:
        if scenario not in done:
            work = tmp_path_factory.mktemp(f"{scenario}_w")
            steps = run_chain_from_db(db_url, scenario, work_folder=work, keep_solutions=True)
            done[scenario] = Results(write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp(f"{scenario}_o")), steps)
        return done[scenario]

    return of


def near(values):
    return pytest.approx(values, abs=1e-3)


def a_year(cur_a_day: float):
    """M CUR a year."""
    return pytest.approx(cur_a_day * 365 / 1e6, rel=1e-6)


def is_secure(r: Results) -> bool:
    return all(max(r.of_line("n_1_loading_dt_e", line, "overload")) < 1e-3 for line in RING) and max(r.shortfall()) < 1e-3


def assert_online(r: Results, at_least: list[int]) -> None:
    """The generators of coal_west online: that many, or one more in an hour before it is needed, which costs nothing (the costs are in the tests)."""
    online = r.cells("unit_online_dt_e")[("coal_west",)]
    assert all(found > needed - 1e-3 for found, needed in zip(online, at_least, strict=True)), online
    assert max(online) == near(4.0)


# ---------------------------------------------------------------------------
# Can the network stand the loss of a line?


def test_the_cheap_plant_fills_both_paths_without_n_1_security(results) -> None:
    r = results("n_0")
    assert r.output("coal_west") == near(levels(230, 400, 400))
    assert r.output("gas_east") == near(levels(0, 30, 120))
    assert r.costs() == {"other operational": a_year(215_200)}


@AT_NIGHT
def test_a_free_overload_keeps_the_dispatch_and_shows_what_an_outage_does(results) -> None:
    """The path that is left carries all of P: 230, 400, 400 MW on lines of 200."""
    r = results("n_1_check")
    assert r.output("coal_west") == near(levels(230, 400, 400))
    for line in RING:
        assert r.of_line("n_1_loading_dt_e", line, "loading") == near(levels(1.15, 2.0, 2.0))
        assert r.of_line("n_1_loading_dt_e", line, "overload") == near(levels(30, 200, 200))
    other_path = {"west_north": "south_east", "south_east": "north_east"}
    assert {line: r.of_line("n_1_worst_outage_dt_e", line, "outage")[0] for line in other_path} == other_path
    assert r.costs() == {"other operational": a_year(215_200)}


def test_n_1_security_moves_production_to_the_east_and_pays_for_what_does_not_fit(results) -> None:
    r = results("n_1_lines")
    assert r.output("coal_west") == near(levels(200, 200, 220))
    assert r.output("gas_east") == near(levels(30, 230, 300))
    for line in RING:
        assert r.of_line("n_1_loading_dt_e", line, "overload") == near(levels(0, 0, 20))
    assert r.of_line("n_1_loading_d_e", "west_north", "loading_max") == near([1.1])
    assert r.costs() == {"other operational": a_year(349_600), "N-1 overload penalty": a_year(320_000)}
    assert r.lost() == near(levels(40, 70, 90))                         # the town behind its only line


@AT_NIGHT
def test_a_higher_rating_after_an_outage_makes_the_network_secure(results) -> None:
    r = results("n_1_rating")
    assert r.output("coal_west") == near(levels(230, 240, 240))
    assert is_secure(r)
    assert r.costs() == {"other operational": a_year(317_600)}


# ---------------------------------------------------------------------------
# The loss of a plant


def test_a_whole_plant_that_fails_is_more_than_the_others_can_replace(results) -> None:
    """coal_west fails with all of P; gas_east has 300 less its own output left.  P - (300 - gas) = demand - 300 is missing whatever
    the dispatch: 130 by day, 220 at peak.  5000 CUR/MWh * (12 h * 130 + 4 h * 220) = 12.2 M CUR a day."""
    r = results("n_1_plants")
    assert r.shortfall() == near(levels(0, 130, 220))
    # At peak the west can send 480 of the 520 MW after the loss of gas_east, whatever coal_west holds.
    assert r.uncovered == {"coal_west (primary up)": near(levels(0, 130, 220)), "gas_east (primary up)": near(levels(0, 0, 40))}
    assert r.costs() == {"other operational": a_year(317_600), "upward reserve slack penalty": a_year(12_200_000)}


def test_reserve_that_the_lines_cannot_bring_shows_as_an_overload(results) -> None:
    """One generator of 150 MW fails: the others have 750 - 240 - 150 left.  But at peak gas_east fails with 260 or more, and then the west
    has to send all 520 MW: 260 on each path, 20 above 240.  As each line pays for its worst outage only, the dispatch uses these 20 MW
    too: P = 260.  8 * 4600 + 12 * 16 200 + 4 * (5200 + 15 600) = 314 400 and the overload of n_1_lines."""
    r = results("n_1_generators")
    assert r.output("coal_west") == near(levels(230, 240, 260))
    assert r.shortfall() == near([0.0] * 24)
    for line in RING:
        assert r.of_line("n_1_loading_dt_e", line, "overload") == near(levels(0, 0, 20))
        assert r.of_line("n_1_worst_outage_dt_e", line, "overload_outage")[18] == "gas_east (primary up)"
    assert r.costs() == {"other operational": a_year(314_400), "N-1 overload penalty": a_year(320_000)}


@AT_NIGHT
def test_with_only_lines_as_outages_nobody_sees_that_the_reserve_cannot_come(results) -> None:
    r = results("n_1_generators_lines")
    assert r.output("coal_west") == near(levels(230, 240, 240))
    assert is_secure(r)


def test_reserve_in_the_town_makes_the_loss_of_the_plant_harmless(results) -> None:
    """520 - 480 MW must come from the engine of the town after the loss of gas_east.  It costs nothing: the engine stands still."""
    r = results("n_1_engine")
    assert is_secure(r)
    assert r.output("town_engine") == near([0.0] * 24)
    assert r.costs() == {"other operational": a_year(317_600)}


# ---------------------------------------------------------------------------
# A line whose loss splits the network


@AT_NIGHT
def test_half_of_the_supply_of_the_town_fits_in_its_engine(results) -> None:
    """Half of 40 / 70 / 90 MW is at most 45, the engine has 50.  The other half is lost."""
    r = results("n_1_town_half")
    assert is_secure(r)
    assert r.lost() == near(levels(20, 35, 45))
    assert r.costs() == {"other operational": a_year(317_600)}


@AT_NIGHT
def test_all_of_the_supply_of_the_town_does_not(results) -> None:
    """The line brings 70 - g by day and the engine has 50 - g left: 20 MW is missing for every output g, and 40 at peak.
    5000 * (12 * 20 + 4 * 40) = 2 M CUR a day."""
    r = results("n_1_town_all")
    assert r.shortfall() == near(levels(0, 20, 40))
    assert r.lost() == near(levels(0, 20, 40))
    assert r.costs() == {"other operational": a_year(317_600), "upward reserve slack penalty": a_year(2_000_000)}
    # The requirement has one shortfall for all its outages, so the solution may hold too little for the loss of gas_east as well.  coal_west has 750 - 240 MW
    # for its 280, and town_engine 50: that loss could be covered, so it is not named.
    assert r.uncovered == {"town_line (primary up)": near(levels(0, 20, 40))}


# ---------------------------------------------------------------------------
# New lines


@AT_NIGHT
def test_a_linear_new_line_is_built_only_to_free_the_lines_that_exist(results) -> None:
    """Before it has capacity the line holds the angles of west and east equal, so nothing flows over the two paths.  With x MW, P = 2x:
    all 520 MW of the peak from the west need 260 MW, although the network brings 400 without the line.  Cost: 8 * 4600 + 12 * 8600 + 4 *
    10 400 = 181 600 a day, and the line.  Without it 215 200 a day, 78.548 M CUR a year, is less than 66.284 + 16.108."""
    r = results("new_line_linear")
    assert r.invested("connection") == {"west_east": near(260.0)}
    assert r.output("coal_west") == near(levels(230, 430, 520))
    assert r.flow("west_east") == near(levels(115, 215, 260))
    assert r.costs() == {"investment": pytest.approx(260 * LINE_COST / 1e6, rel=1e-6), "other operational": a_year(181_600)}


@AT_NIGHT
def test_a_whole_line_is_not_worth_its_cost_without_n_1_security(results) -> None:
    """33 600 CUR a day saved, 12.264 M CUR a year, against 18.586."""
    r = results("new_line_whole")
    assert r.invested("connection") == {}
    assert r.output("coal_west") == near(levels(230, 400, 400))
    assert r.costs() == {"other operational": a_year(215_200)}


def test_with_n_1_security_the_whole_line_is_worth_it(results) -> None:
    """After the loss of the new line each path carries half of P: P <= 480.  After the loss of a path the new line carries two thirds:
    P <= 1.5 * 360 = 540.  So 40 MW of gas at peak: 8 * 4600 + 12 * 8600 + 4 * (9600 + 2400) = 188 000 a day instead of 317 600."""
    r = results("new_line_whole_n_1")
    assert r.invested("connection") == {"west_east": near(300.0)}
    assert r.output("coal_west") == near(levels(230, 430, 480))
    assert is_secure(r)
    assert r.costs() == {"investment": pytest.approx(300 * LINE_COST / 1e6, rel=1e-6), "other operational": a_year(188_000)}


@AT_NIGHT
def test_start_ups_without_the_new_line(results) -> None:
    """Three generators of coal_west at night (two leave 70 MW, and 50 in the engine, for a loss of 150), and four at peak, where they and the
    engine must replace the 280 MW of gas_east.  Starts: one generator 150 MW * 50 = 7500, gas_east 300 * 30 = 9000."""
    r = results("n_1_start_ups")
    assert is_secure(r)
    assert_online(r, levels(3, 3, 4))
    assert r.costs() == {"other operational": a_year(317_600), "starts": a_year(16_500)}


@pytest.mark.parametrize(("scenario", "mw"), [pytest.param("chain_linear", 260.0, marks=pytest.mark.nightly_heavy), ("chain_whole", 300.0)])
def test_the_dispatch_after_the_investment_is_secure_and_dearer_than_planned(results, scenario: str, mw: float) -> None:
    """By day coal_west needs a fourth generator (450 - 430 is no reserve for 150).  At peak the lines bring at most 480 MW (468 with the
    line of 260 MW, which carries two thirds after the loss of a path: 1.5 * 312), so gas_east runs at its minimum of 90 MW:
    8 * 4600 + 12 * 8600 + 4 * (8600 + 5400) = 196 000 a day and the starts of n_1_start_ups."""
    r = results(scenario)
    assert r.invested("connection") == {"west_east": near(mw)}
    assert r.output("coal_west") == near(levels(230, 430, 430))
    assert r.output("gas_east") == near(levels(0, 0, 90))
    assert_online(r, levels(3, 4, 4))
    assert is_secure(r)
    assert r.costs() == {"investment": pytest.approx(mw * LINE_COST / 1e6, rel=1e-6), "other operational": a_year(196_000),
                         "starts": a_year(16_500)}


def test_the_investment_solves_leave_out_what_the_how_to_says(results) -> None:
    """Whole lines without whole start-ups, then the start-ups, with a yes or no for a generator of coal_west that fails only while one is online
    (*full_subunit_when_online*); the linear one has no integers at all."""
    lines, start_ups = {"v_invest_whole_p", "v_line_in_service"}, {"v_online_integer", "v_any_subunit_online"}
    assert results("chain_whole").integers == {"invest": lines, "dispatch": start_ups}
    assert results("chain_linear").integers == {"invest": set(), "dispatch": start_ups}


# ---------------------------------------------------------------------------
# A rule for the supply of the town


@AT_NIGHT
def test_nothing_is_built_for_the_town_without_a_rule(results) -> None:
    r = results("town_no_rule")
    assert (r.invested("connection"), r.invested("unit")) == ({}, {})


def test_the_rule_builds_the_line_and_ten_megawatts_of_engines(results) -> None:
    """60 MW of line and 10 of engines for the 70 of the rule: 60 * 300 + 10 * 600 = 24 000 (1000 CUR), against 42 000 with engines alone."""
    r = results("town_supply_rule")
    assert r.invested("connection") == {"town_line_2": near(60.0)}
    assert r.invested("unit") == {"new_engine": near(10.0)}
    assert r.costs()["investment"] == pytest.approx(24_000 * LINE_COST / 1e9, rel=1e-6)
    assert is_secure(r)


# ---------------------------------------------------------------------------
# Reserve without a network


@AT_NIGHT
def test_the_island_imports_all_without_a_reserve_requirement(results) -> None:
    assert results("island_import").flow("cable") == near(levels(60, 100, 130))


def test_the_island_keeps_enough_engines_online_for_the_loss_of_its_cable(results) -> None:
    """The engines online must be able to carry all of the demand: 2, 4 and 5 of 30 MW for 60, 100 and 130.  Each runs at 9 MW at least."""
    r = results("island_secure")
    assert r.cells("unit_online_dt_e")[("island_engines",)] == near(levels(2, 4, 5))
    assert r.output("island_engines") == near(levels(18, 36, 45))
    assert r.flow("cable") == near(levels(42, 64, 85))
    assert r.shortfall() == near([0.0] * 24)
