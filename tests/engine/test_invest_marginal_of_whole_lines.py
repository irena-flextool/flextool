"""``invest_marginal`` of a line that is built in whole units: what one more kW of it saves less what it costs, with the other whole lines and the units online as they
are (``process_outputs/out_ancillary.py``).  Positive: more would lower the cost.  It is not 0 at the best number of lines.

**Hand values**, CUR per hour and unit.  gA at A costs 20 CUR/MWh, gB at B 50, the load is at B, so a MW from A to B saves 30.  A unit has 100 MW and costs X per hour
in service.  One CUR per hour and unit over a period of 5 years is 5 * 8760 / 100 / 1000 = 0.438 CUR/kW.  A has 10 MW of load of its own, so its price is the 20 of gA also
where no line is built.

* **Link**, load 180.  X = 2700: one unit saves 3000 and is built, the next 80 * 30 = 2400 and is not.  It is full: 100 * 30 - 2700 = **300**.  X = 2300: two, 180 of 200 MW used, more saves
  nothing: **-2300**.
* **Link that is not built**.  X = 3500: 3000 - 3500 = **-500**: no size pays.  Load 50, X = 1600: a unit saves 50 * 30 = 1500, but the first MW saves more than it costs (3000 - 1600 = 1400 a
  unit).  Such a value says nothing about a line that is not there: **empty**.
* **New AC line** A-B beside A-C-B of 100 MW, equal reactances, load 180, X = 1400: built.  It has 2/3 of the power P and is full at P = 150.  One MW more lets P grow 1.5 MW: 100 * 45 - 1400 = **3100**.
  Not built at X = 1600 (P falls from 180 to 100 without it, 1500 a unit): the value of a free link is 3000 - 1600 > 0, **empty**.  At X = 3500 **-500**.
* **Second AC line** beside A-B and A-C-B, X = 800: built, 72 of 100 MW used: **-800**.
* **More circuits** on the line A-B that exists, beside A-C-B, load 180.  The rating grows and the reactance stays.  With one circuit P = 150 as above; a second one lets P be 180 (A-B carries 120) and
  saves 30 * 30 = 900.  X = 1400: not built.  The first MW would save 45, so the line should be larger, but not by 100 MW: **3100**, shown, for the line is there.  X = 4600: 4500 - 4600 =
  **-100**.  X = 800: built, 120 of 200 MW used: **-800**.
* **N-1**, load 280, three AC lines between A and B, equal reactances: two of 150 MW exist, the whole one has X = 1200.  Without it one line must carry P after an outage: P = 150, 3000 + 6500 =
  9500.  With it the two that are left have P / 2 each, so P = 200: 4000 + 4000 + 1200 = 9200, built.  One MW more of it lets P grow 2 MW: 100 * 60 - 1200 = **4800**.  Without outages it
  would carry 280 / 3 MW, not full: -1200.

**Two periods**, units of 50 MW (one CUR per hour and unit in a period without discounting: 0.876 CUR/kW), X = 1000, load 70 then 130: one unit, then one more.  A unit more would be full in both:
50 * 30 - 1000 = 500 per hour in each.  The unit of the first period serves both: 500 in each of the two, that of the second only the second.  At a ``social_discount_rate`` of 5 % a year k of the run
weighs 1.05 ** -(k + 0.5)."""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.solve._orchestration import _fixed_integers
from tests._support.result_files import result_files
from tests.db_utils import storage_rows
from tests.engine._unit_db import b64, make_db, write_run_outputs
from tests.model._n_1_db import SOLVE, by_index
from tests.model.test_lines_in_service import AB, AC, CB, NEW, RELAXED
from tests.model.test_whole_units import CAN_BUILD, FALLING, GROWING, _model

pytestmark = pytest.mark.solver

#: CUR/kW of one CUR per hour and unit of 100 MW in the 5 years of a period.
PER_KW = 5.0 * 8760.0 / 100.0 / 1000.0
AT_A = ["node", "A", "inflow", b64(-10.0)]


def _outputs(tmp_path_factory, model: tuple[list, list]) -> Path:
    url, scenario = make_db(tmp_path_factory, alt="whole", entities=model[0], values=model[1], base_chain=["init"])
    work, out = tmp_path_factory.mktemp("w"), tmp_path_factory.mktemp("out")
    with result_files(True):
        steps = run_chain_from_db(url, scenario, work_folder=work, keep_solutions=True)
        return write_run_outputs(steps, work, "s", out)


def _value(folder: Path, entity: str = "link", kind: str = "connection") -> "list[float | None]":
    """The value of *entity* in each period, CUR/kW (CUR/kWh)."""
    table = pl.read_parquet(folder / f"dual_invest_effective_{kind}_d_e.parquet")
    [column] = [name for name in table.columns if f"'{entity}'" in name]
    return table[column].to_list()


def _built(folder: Path, entity: str = "link") -> float:
    """The MW of the line that the run builds."""
    table = pl.read_parquet(folder / "connection_capacity_ed_p.parquet")
    [column] = [name for name in table.columns if "'invested'" in name]
    return table.filter(pl.col("connection") == entity)[column].sum()


def _line(link: dict, load: float, x: float, *, lines: "dict | None" = None, extra=(), **kwargs) -> tuple[list, list]:
    method = "regular" if lines is None else "dc_power_flow_n_0"
    return _model(link, load, x=x, lines=lines, extra=[AT_A, *extra], **{"size": 100.0, "method": method, **kwargs})


EXISTS = {**NEW, "existing": 1.0}
BESIDE = {"ac": AC, "cb": CB}


@pytest.mark.parametrize("link, load, x, lines, built, value", [
    pytest.param(CAN_BUILD, 180.0, 2700.0, None, 100.0, 300.0, id="link_full"),
    pytest.param(CAN_BUILD, 180.0, 2300.0, None, 200.0, -2300.0, id="link_not_full"),
    pytest.param(CAN_BUILD, 180.0, 3500.0, None, 0.0, -500.0, id="link_not_built"),
    pytest.param(CAN_BUILD, 50.0, 1600.0, None, 0.0, None, id="link_not_built_half_would_pay"),
    pytest.param(NEW, 180.0, 1400.0, BESIDE, 100.0, 3100.0, id="ac_full"),
    pytest.param(NEW, 180.0, 800.0, {"ab": AB, **BESIDE}, 100.0, -800.0, id="second_ac_not_full"),
    pytest.param(NEW, 180.0, 1600.0, BESIDE, 0.0, None, id="ac_not_built"),
    pytest.param(NEW, 180.0, 3500.0, BESIDE, 0.0, -500.0, id="ac_not_built_never_pays"),
    pytest.param(EXISTS, 180.0, 1400.0, BESIDE, 0.0, 3100.0, id="circuits_half_would_pay"),
    pytest.param(EXISTS, 180.0, 4600.0, BESIDE, 0.0, -100.0, id="circuits_never_pay"),
    pytest.param(EXISTS, 180.0, 800.0, BESIDE, 100.0, -800.0, id="circuits_built_not_full"),
])
def test_the_value_of_more_of_a_whole_line(tmp_path_factory, link, load, x, lines, built, value) -> None:
    folder = _outputs(tmp_path_factory, _line(link, load, x, lines=lines))
    assert _built(folder) == pytest.approx(built)
    assert _value(folder) == [None if value is None else pytest.approx(value * PER_KW, rel=1e-6)]


def _weights(rate: float) -> tuple[float, float]:
    """The hours of each of the two periods, discounted."""
    first, second = (8760.0 * sum((1.0 + rate) ** -(year + 0.5) for year in years) for years in (range(5), range(5, 10)))
    return first, second


#: What the value of a unit of 50 MW of the two periods comes to: 500 CUR in each hour that it serves.
def _two(rate: float) -> list:
    first, second = _weights(rate)
    return [pytest.approx(500.0 * hours / 50.0 / 1000.0, rel=1e-6) for hours in (first + second, second)]


RATE = ["model", "flexTool", "social_discount_rate", b64(0.05)]


@pytest.mark.parametrize("rate", [0.0, 0.05])
def test_a_unit_of_the_first_period_is_worth_what_it_saves_in_both(tmp_path_factory, rate) -> None:
    folder = _outputs(tmp_path_factory, _model(CAN_BUILD, 0.0, loads=GROWING, extra=[AT_A, *([RATE] if rate else [])]))
    assert _built(folder) == pytest.approx(100.0) and _value(folder) == _two(rate)


def _no_presolve(monkeypatch) -> None:
    real = _fixed_integers._solve

    def solve(sol):
        sol.highs.setOptionValue("presolve", "off")
        return real(sol)

    monkeypatch.setattr(_fixed_integers, "_solve", solve)


@pytest.mark.parametrize("presolve", [True, False], ids=["presolve", "no_presolve"])
@pytest.mark.parametrize("limit", ["own", "group"])
def test_a_limit_of_a_later_period_does_not_change_the_value(tmp_path_factory, monkeypatch, limit, presolve) -> None:
    """Load 130 in both periods: two units in the first, as many as the limit on the capacity allows in either.  How the solver divides the value between the limit and the rest of the problem must
    not show: a limit counts in the value of the period of its row, while the capacity of the first period is under that of the second too.  Half of X is an investment cost, paid over 40 years, so that
    it does not pay to build more and retire it at once."""
    if not presolve:
        _no_presolve(monkeypatch)
    most = {"cumulative_max_capacity": by_index("period", {"p2020": 100.0, "p2025": 100.0})}
    half = 500.0 * 8760.0 / 50.0 / 1000.0
    link = {**({"invest_method": "cumulative_limits", **most} if limit == "own" else CAN_BUILD), "fixed_cost": half, "invest_cost": 40.0 * half}
    entities, values = _model(link, 0.0, loads={"p2020": 130.0, "p2025": 130.0}, extra=[AT_A])
    if limit == "group":
        entities += [["group", "lines", None], ["group__connection", ["lines", "link"], None]]
        values += [["group", "lines", "invest_method", b64("cumulative_limits")], ["group", "lines", "cumulative_max_capacity", most["cumulative_max_capacity"]]]
    folder = _outputs(tmp_path_factory, (entities, values))
    assert _built(folder) == pytest.approx(100.0) and _value(folder) == _two(0.0)


@pytest.mark.parametrize("presolve", [True, False], ids=["presolve", "no_presolve"])
def test_a_unit_that_is_retired_does_not_change_the_value_of_another(tmp_path_factory, monkeypatch, presolve) -> None:
    """Load 130 then 70: two units, of which one goes after the first period.  A unit more in the first, with that retirement as it is, is full in both periods: 500 in each."""
    if not presolve:
        _no_presolve(monkeypatch)
    link = {"invest_method": "invest_retire_total", "invest_max_total": 130.0, "retire_max_total": 130.0, "lifetime_method": "reinvest_choice"}
    folder = _outputs(tmp_path_factory, _model(link, 0.0, loads=FALLING, extra=[AT_A]))
    assert _built(folder) == pytest.approx(100.0) and _value(folder) == _two(0.0)


def test_a_line_of_an_earlier_solve_is_there(tmp_path_factory) -> None:
    """X = 2700, load 180 in both periods, each with its own solve: the first builds a unit, the second none.  The line is full in both, 300 in each: shown in the second too, though that solve builds nothing."""
    loads = {"p2020": 180.0, "p2025": 180.0}
    folder = _outputs(tmp_path_factory, _line(CAN_BUILD, 0.0, 2700.0, loads=loads, solves=(SOLVE, "later"), extra=[RATE]))
    assert _built(folder) == pytest.approx(100.0)
    assert _value(folder) == [pytest.approx(300.0 * hours / 100.0 / 1000.0, rel=1e-6) for hours in _weights(0.05)]


def test_a_line_that_comes_later_is_not_there_yet(tmp_path_factory) -> None:
    """Load 50 then 180 at X = 2700, a solve for each period: nothing in the first, where the first MW would save 300 a unit more than it costs; one unit in the second."""
    folder = _outputs(tmp_path_factory, _line(CAN_BUILD, 0.0, 2700.0, loads={"p2020": 50.0, "p2025": 180.0}, solves=(SOLVE, "later")))
    assert _value(folder) == [None, pytest.approx(300.0 * PER_KW, rel=1e-6)]


def test_the_other_investments_of_the_solve_keep_their_values(tmp_path_factory) -> None:
    """Beside the whole link of X = 2700, which is full, so that A has 20 and B 50 CUR/MWh, per MW and hour: a line of any size for 35 saves 30: -5.  A unit at B with 40 CUR/MWh for 15 saves 10: -5; for 4,
    at most 10 MW: +6.  A storage for 2 per MWh, behind a connection of 100 MW without losses, has the same price in all hours: -2.  One CUR per MW and hour is 43.8 CUR/kW."""
    def cost(per_hour: float) -> dict:
        return {"fixed_cost": per_hour * 8.76, "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0}

    entities, values = _line(CAN_BUILD, 180.0, 2700.0)
    units = {"dear": {**cost(15.0), "invest_method": "invest_no_limit"}, "limited": {**cost(4.0), "invest_method": "invest_total", "invest_max_total": 10.0}}
    for unit, given in units.items():
        entities += [["unit", unit, None], ["unit__outputNode", [unit, "B"], None]]
        values += [["unit", unit, "conversion_method", b64("none")], ["unit__outputNode", [unit, "B"], "other_operational_cost", b64(40.0)],
                   *(["unit", unit, name, b64(value)] for name, value in given.items())]
    entities += [["connection", "any", None], ["connection__node__node", ["any", "A", "B"], None]]
    values += [["connection", "any", name, b64(value)] for name, value in {**cost(35.0), "invest_method": "invest_no_limit"}.items()]
    stored = storage_rows("bat", unit_size_energy=100.0, pack=b64, described=True, invest_method="invest_no_limit", fixed_cost_energy=2.0 * 8.76, invest_cost_energy=0.0, discount_rate=0.0,
                          lifetime_technical=40.0, storage_start_end_method="fix_start", storage_state_start=0.0)
    entities += [["node", "bat", None], *stored[0], ["connection", "both_ways", None], ["connection__node__node", ["both_ways", "B", "bat"], None]]
    values += [["node", "bat", "node_type", b64("balance")], *stored[1], ["connection", "both_ways", "existing", b64(100.0)]]
    folder = _outputs(tmp_path_factory, (entities, values))
    assert _value(folder) == [pytest.approx(300.0 * PER_KW, rel=1e-6)]
    assert _value(folder, "bat", "storage") == [pytest.approx(-2.0 * 43.8, rel=1e-6)]
    assert _value(folder, "any") == [pytest.approx(-5.0 * 43.8, rel=1e-6)]
    assert _value(folder, "dear", "unit") == [pytest.approx(-5.0 * 43.8, rel=1e-6)]
    assert _value(folder, "limited", "unit") == [pytest.approx(6.0 * 43.8, rel=1e-6)]


@pytest.mark.parametrize("link, x, built, value", [
    (CAN_BUILD, 2700.0, 180.0, 0.0), ({"invest_method": "invest_total", "invest_max_total": 100.0}, 2700.0, 100.0, 300.0), (CAN_BUILD, 3500.0, 0.0, -500.0),
], ids=["any_size", "at_its_limit", "not_built"])
def test_a_solve_without_whole_units_has_the_values_of_any_investment(tmp_path_factory, link, x, built, value) -> None:
    folder = _outputs(tmp_path_factory, _line(link, 180.0, x, extra=RELAXED))
    assert _built(folder) == pytest.approx(built, abs=1e-6) and _value(folder) == [pytest.approx(value * PER_KW, rel=1e-6, abs=1e-6)]


@pytest.mark.parametrize("x", [2700.0, 3500.0], ids=["built", "not_built"])
def test_the_value_is_empty_when_the_solve_has_no_prices(tmp_path_factory, monkeypatch, x) -> None:
    def fails(_sol):
        raise RuntimeError("no second solve")

    monkeypatch.setattr(_fixed_integers, "_solve", fails)
    assert _value(_outputs(tmp_path_factory, _line(CAN_BUILD, 180.0, x))) == [None]


@pytest.mark.parametrize("rounds", ["violated_constraints", "all_constraints"])
def test_with_n_1_security_the_value_is_that_of_the_secure_solution(tmp_path_factory, rounds) -> None:
    lines = {name: ("A", "B", {"existing": 150.0, "reactance": 0.1}) for name in ("old", "older")}
    extra = [["solve", SOLVE, "n_1_solve_method", b64(rounds)]]
    folder = _outputs(tmp_path_factory, _line(NEW, 280.0, 1200.0, lines=lines, method="dc_power_flow_n_1", extra=extra))
    assert _built(folder) == pytest.approx(100.0) and _value(folder) == [pytest.approx(4800.0 * PER_KW, rel=1e-6)]
