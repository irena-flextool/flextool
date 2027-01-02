"""What the second solve of a problem with integers may not do: give a value to more capacity that the fixed integers leave unused, replace a solution that is not in whole numbers or that costs less, and
fail for a unit count just below a whole number.  In the process of the run and in that of ``--save-memory``.

**Units.**  pB at B: 20 CUR/MWh in units of 100 MW that cost X per hour each; cB gives the rest at 50.  One more unit of pB saves 30 x 100 = 3000 CUR per hour where cB runs.  One CUR per hour and unit is
43 800 h / 100 MW / 1000 = 0.438 CUR/kW (:data:`PER_KW`).

* Load 150, X 3500: 3000 - 3500 = -500, not built.
* A limit of 100 MW, load 250, X 1000: 3000 - 1000 = +2000, built to the limit.

With integer start-ups the second solve has no unit of pB online where none is built, and would give -3500 and 0.  The link A-B between gA at 20 and gB at 50 has the same numbers."""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.output._horizon_dump import _duals_valid
from flextool.engine.solve._subprocess_solve import _highs_subprocess
from tests._support.result_files import result_files
from tests.db_utils import b64_map
from tests.engine._unit_db import b64, make_db, write_run_outputs
from tests.engine.test_invest_marginal_of_whole_lines import AT_A, PER_KW, _value
from tests.engine.test_prices_after_integers import _model
from tests.engine.test_prices_after_integers_save_memory import _prices
from tests.model._n_1_db import SOLVE, by_index, dc_model, names
from tests.model.test_whole_units import CAN_BUILD
from tests.model.test_whole_units import _model as _line_model

pytestmark = pytest.mark.solver

INTEGER = {"startup_method": "integer"}


@pytest.fixture(params=["in_process", "child"])
def route(request, monkeypatch) -> str:
    if request.param == "child":
        monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    return request.param


def _run(tmp_path_factory, model: tuple[list, list], **kwargs) -> tuple[list, Path]:
    url, scenario = make_db(tmp_path_factory, alt="fixed", entities=model[0], values=model[1], base_chain=["init"])
    work, out = tmp_path_factory.mktemp("w"), tmp_path_factory.mktemp("out")
    with result_files(True):
        steps = run_chain_from_db(url, scenario, work_folder=work, keep_solutions=True, **kwargs)
        return list(steps.values()), write_run_outputs(steps, work, "s", out)


def _units(load: float, units: dict[str, tuple[float, float, dict]], *extra) -> tuple[list, list]:
    """*units* ``{name: (CUR/MWh, X, parameters)}``, beside cB, in one period of 5 years."""
    ents, vals = dc_model({"ab": ("A", "B", {"existing": 100.0})}, load, method="regular", units={"cB": 50.0, **{name: cost for name, (cost, _x, _own) in units.items()}})
    vals = [value for value in vals if not (value[0] == "unit" and value[1] in units and value[2] == "existing")]
    for name, (_cost, x, own) in units.items():
        given = {"virtual_unitsize": 100.0, "invest_method": "invest_no_limit", "fixed_cost": x * 8760.0 / 1e5, "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0, **own}
        vals += [["unit", name, parameter, b64(value)] for parameter, value in given.items()]
    vals += [["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods", "realized_periods")]
    vals += [["solve", SOLVE, "solve_mode", b64("single_solve")], ["solve", SOLVE, "solver_mip_gap", b64(0.0)],
             ["solve", SOLVE, "period_timeset", by_index("period", {"p2020": "2day"})], ["solve", SOLVE, "years_represented", by_index("period", {"p2020": 5.0})]]
    return ents, [*vals, *extra]


LIMIT = {"invest_method": "invest_total", "invest_max_total": 100.0}


@pytest.mark.parametrize("load, x, own, by_hand", [
    pytest.param(150.0, 3500.0, {}, -500.0, id="not_built"),
    pytest.param(250.0, 3500.0, {"existing": 1.0}, -500.0, id="beside_an_existing_unit"),
    pytest.param(250.0, 1000.0, LIMIT, 2000.0, id="at_a_limit"),
])
def test_a_unit_with_integer_start_ups_has_no_value(tmp_path_factory, route, load, x, own, by_hand) -> None:
    def value(**startup) -> list:
        steps, folder = _run(tmp_path_factory, _units(load, {"pB": (20.0, x, {**own, **startup})}))
        assert _duals_valid(steps[0].solution)
        return _value(folder, "pB", "unit")

    assert value() == [pytest.approx(by_hand * PER_KW, rel=1e-6)]
    assert value(**INTEGER) == [None]


def test_the_units_beside_it_keep_their_value(tmp_path_factory, route) -> None:
    """Load 150.  pB has one unit of 100 MW online and a second one does not pay.  qB at 30 CUR/MWh for 1000 per unit and hour saves 20 x 100 - 1000 = +1000 on the last 50 MW, and has a limit of 20 MW;
    rB at 30 for 2500 saves 2000 - 2500 = -500 and is not built."""
    others = {"qB": (30.0, 1000.0, {**LIMIT, "invest_max_total": 20.0}), "rB": (30.0, 2500.0, {})}
    steps, folder = _run(tmp_path_factory, _units(150.0, {"pB": (20.0, 3500.0, {"existing": 1.0, **INTEGER}), **others}))
    assert steps[0].solution.fixed_integers == {"v_online_integer"}
    assert [_value(folder, name, "unit") for name in ("pB", "qB", "rB")] == [[None], [pytest.approx(1000.0 * PER_KW, rel=1e-6)], [pytest.approx(-500.0 * PER_KW, rel=1e-6)]]


def test_without_the_integers_in_the_solve_the_unit_has_its_value(tmp_path_factory) -> None:
    left_out = ["solve", SOLVE, "reduce_unit_detail_method", b64("integers")]
    _steps, folder = _run(tmp_path_factory, _units(150.0, {"pB": (20.0, 3500.0, INTEGER)}, left_out))
    assert _value(folder, "pB", "unit") == [pytest.approx(-500.0 * PER_KW, rel=1e-6)]


@pytest.mark.parametrize("method, own", [pytest.param("regular", INTEGER, id="start_ups"), pytest.param("exclusive_mip", {}, id="one_direction")])
@pytest.mark.parametrize("link, x, by_hand", [pytest.param(CAN_BUILD, 3500.0, -500.0, id="not_built"), pytest.param({**CAN_BUILD, **LIMIT}, 1000.0, 2000.0, id="at_a_limit")])
def test_a_connection_with_integers_of_its_own_has_no_value(tmp_path_factory, route, method, own, link, x, by_hand) -> None:
    """Where nothing is built the direction of an *exclusive_mip* connection is any of the two, and at the limit of its capacity the row of the direction binds too."""
    def value(method: str, own: dict, integer: bool) -> list:
        return _value(_run(tmp_path_factory, _line_model({**link, **own}, 250.0, x=x, size=100.0, integer=integer, method=method, extra=[AT_A]))[1])

    assert value("regular", {}, False) == [pytest.approx(by_hand * PER_KW, rel=1e-6)]
    assert value(method, own, False) == [None]
    assert value(method, own, True) == [None]        # also in whole units


@pytest.mark.parametrize("method, has_value", [("round_trip_simultaneous_allowed", True), ("round_trip_exclusive_mip", False)])
def test_a_storage_with_one_direction_inside_has_no_value(tmp_path_factory, method, has_value) -> None:
    """A storage that is not built.  How much its value is without the integers is not looked at: the price of energy in a storage that is not there is not unique."""
    bat = {"storage_method": method, "unit_size_energy": 100.0, "unit_size_flow": 50.0, "invest_method": "invest_no_limit", "fixed_cost_energy": 2.0 * 8.76, "invest_cost_energy": 0.0, "discount_rate": 0.0,
           "lifetime_technical": 40.0, "storage_start_end_method": "fix_start", "storage_state_start": 0.0}
    ents, vals = _units(150.0, {"pB": (20.0, 3500.0, {})})
    _steps, folder = _run(tmp_path_factory, ([*ents, ["storage", "bat", None], ["storage__node", ["bat", "B"], None]], [*vals, *(["storage", "bat", name, b64(given)] for name, given in bat.items())]))
    [value] = _value(folder, "bat", "storage")
    assert (value is not None) == has_value
    assert _value(folder, "pB", "unit") == [pytest.approx(-500.0 * PER_KW, rel=1e-6)]


def _options(**options: str) -> list:
    return ["solve", SOLVE, "solver_arguments", b64_map(options, "solver_argument")]


def test_the_relaxation_that_a_user_asks_for_stays_the_result(tmp_path_factory, route, coded_log, caplog) -> None:
    """Load 500: gB 400 MW at 20 and 100 MW from pB at 30, a quarter of its 400 MW on: 11 000.  In whole units 12 000 is the least, and with the quarter rounded to none 13 000."""
    with caplog.at_level("INFO"):
        [step], folder = _run(tmp_path_factory, _model(500.0, _options(solve_relaxation="true")))
    assert step.solution.obj / 8760.0 == pytest.approx(11000.0, rel=1e-6)
    assert step.solution.value("v_online_integer").filter(pl.col("p").cast(pl.String) == "pB")["value"].to_list() == pytest.approx([0.25] * 2)
    assert not _duals_valid(step.solution) and "W-0670" not in coded_log()
    assert "has no prices (integer variables, and the HiGHS option solve_relaxation leaves the integers out)" in caplog.text
    assert pl.read_parquet(folder / "node_prices_dt_e.parquet").select(pl.exclude("solve", "period", "time")).null_count().row(0) == (2, 2)


def test_a_second_solution_that_costs_more_is_not_used(tmp_path_factory, route, coded_log) -> None:
    """With a tolerance of 0.3 HiGHS takes the quarter of pB for none, at the cost of the quarter; with none on it costs 13 000."""
    [step], _folder = _run(tmp_path_factory, _model(500.0, _options(mip_feasibility_tolerance="0.3")))
    assert step.solution.obj / 8760.0 == pytest.approx(11000.0, rel=1e-6) and not _duals_valid(step.solution)
    [line] = [line for line in coded_log().splitlines() if line.startswith("Warning:") and "W-0670" in line]
    assert "(it costs more than the integer solution)" in line


@pytest.mark.parametrize("units, cost, price", [pytest.param(2.9999994, 5800.0, 20.0, id="within_the_tolerance_of_the_search"), pytest.param(2.999998, 7800.0, 20.0, id="outside")])
def test_a_unit_count_just_below_a_whole_number_has_prices(tmp_path_factory, route, coded_log, units, cost, price) -> None:
    """Load 290 and gB in units of 100 MW.  2.9999994 units: HiGHS has three online, which an LP refuses at its own tolerance.  290 x 20 = 5800.  With 2.999998 two can be on, and pB with at least 200 MW
    leaves gB 90 MW on one unit: 1800 + 6000 = 7800, against 4000 + 90 x 50 = 8500 with cB."""
    ents, vals = _model(290.0)
    vals = [value for value in vals if value[1:3] != ["gB", "existing"]] + [["unit", "gB", "existing", b64(units)], ["unit", "gB", "virtual_unitsize", b64(100.0)]]
    [step], folder = _run(tmp_path_factory, (ents, vals))
    assert step.solution.obj / 8760.0 == pytest.approx(cost, rel=1e-5) and _duals_valid(step.solution) and "W-0670" not in coded_log()
    assert _prices(folder) == pytest.approx([price] * 2, rel=1e-6)


def test_no_basis_is_kept_of_a_solve_with_integers(tmp_path_factory, monkeypatch) -> None:
    """``--warm-start`` with ``--save-memory``: as in process, only a solve without integers leaves its basis."""
    commands, real = [], _highs_subprocess.subprocess.run

    def run(command, **kwargs):
        if "--mps" in command:
            commands.append(command)
        return real(command, **kwargs)

    monkeypatch.setattr(_highs_subprocess.subprocess, "run", run)
    monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")
    monkeypatch.setenv("FLEXTOOL_WARM_START", "1")
    cache = tmp_path_factory.mktemp("cache")
    monkeypatch.setenv("FLEXTOOL_BASIS_CACHE_DIR", str(cache))
    for _again in range(2):
        [step], _folder = _run(tmp_path_factory, _model(410.0))
        assert _duals_valid(step.solution)
    assert len(commands) == 2 and not any({"--basis", "--warm-basis"} & set(command) for command in commands) and not list(cache.iterdir())
    _run(tmp_path_factory, _model(410.0, integer=False))
    assert "--basis" in commands[-1] and len(list(cache.glob("*.bas"))) == 1
