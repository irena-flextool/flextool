"""The energy margins of a node (``energy_margin_multiplier``, ``energy_margin_adder``) in a run: an investment solve,
then a dispatch solve.

docs/reference/nodes.md: in the solve with investment periods, *inflow_multiplier* multiplies the node's demand (its
negative inflow; a positive inflow, a supply, stays as it is) and *inflow_adder* adds demand to every time step, also
on a node without inflow; a solve step that combines time steps (``new_stepduration``) gets the sum of their values.
The dispatch solve sees the real demand.  The emitters by themselves:
``tests/engine/test_energy_margin_emit.py`` and ``test_energy_margin_adder_emit.py``.

The model: scenario ``5weeks_invest_fullYear_dispatch_coal_wind`` of ``tests/fixtures/tests.json`` (existing coal and
wind capacity, investments in both), whose investment solve gets two periods instead of one and 2-h steps, and the node
``farm`` with a constant supply of 40 MW and a line to ``west``.

By hand.  Timeset ``5weeks`` takes the hours 1-4, 9-12, 13-16, 25-28 and 37-40, so ten steps of 2 h per period.  The
demand of ``west`` in a step is the sum of the fixture's two hourly values, e.g. 589 + 537 = 1126 MWh in t0001
(``WEST``); a margin of A MWh per time step adds 2 A.
"""
from __future__ import annotations

import pytest

from tests.engine._unit_db import RunCache, b64, utf8

pytestmark = pytest.mark.solver

INVEST, DISPATCH = "invest_1year_5weeks", "y2020_fullYear_dispatch"
CHAIN = ["init", "west", "coal", "coal_invest", "wind", "wind_invest", "fullYear", "5weeks", "5weeks_only_invest"]
PERIODS = ("p2020", "p2025")
#: The demand of west per 2-h step of the investment solve, MWh.
WEST = {"t0001": 589 + 537, "t0003": 506 + 482, "t0009": 474 + 518, "t0011": 538 + 558, "t0013": 572 + 564,
        "t0015": 553 + 541, "t0025": 436 + 446, "t0027": 436 + 452, "t0037": 807 + 793, "t0039": 780 + 768}
FARM_MW = 40.0

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _num(x: float) -> list:
    return b64(float(x), "float")


def _text(x: str) -> list:
    return b64(x, "str")


def _per_period(values: dict) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [[d, v] for d, v in values.items()]}, "map")


_PERIOD_LIST = b64({"value_type": "str", "index_name": "period", "data": list(PERIODS)}, "array")
ENTITIES = [["node", "farm", None], ["connection", "farm_line", None],
            ["connection__node__node", ["farm_line", "farm", "west"], None]]
MODEL = [["solve", INVEST, "invest_periods", _PERIOD_LIST],
         ["solve", INVEST, "realized_invest_periods", _PERIOD_LIST],
         ["solve", INVEST, "period_timeset", _per_period(dict.fromkeys(PERIODS, "5weeks"))],
         ["solve", INVEST, "years_represented", _per_period(dict.fromkeys(PERIODS, 5.0))],
         ["solve", INVEST, "new_stepduration", _num(2)],
         ["node", "farm", "node_type", _text("balance")], ["node", "farm", "inflow", _num(FARM_MW)],
         ["connection", "farm_line", "existing", _num(100)]]


def _margin(node: str, method: str, value: list) -> list:
    parameter = {"inflow_multiplier": "energy_margin_multiplier", "inflow_adder": "energy_margin_adder"}[method]
    return [["node", node, "energy_margin_method", _text(method)], ["node", node, parameter, value]]


def _run(tmp_path_factory, name: str, values: list) -> dict:
    steps, _work_folder, _scenario = _RUNS.get(tmp_path_factory, alt=f"margin_{name}", values=MODEL + values,
                                               base_chain=CHAIN, entities=ENTITIES)
    assert list(steps) == [INVEST, DISPATCH] and all(s.optimal for s in steps.values())
    return steps


def _inflow(step) -> dict[tuple[str, str, str], float]:
    """``(node, period, time) -> MWh`` of the inflow the solve reads."""
    frame = utf8(step.flex_data_provider.get("solve_data/pdtNodeInflow"))
    cells = {(n, d, t): float(v) for n, d, t, v in frame.select("node", "period", "time", "value").iter_rows()}
    assert len(cells) == frame.height, "duplicate inflow cells"
    return cells


def _of(cells: dict, node: str) -> dict[tuple[str, str], float]:
    return {(d, t): v for (n, d, t), v in cells.items() if n == node}


def _others(cells: dict, node: str) -> dict:
    return {k: v for k, v in cells.items() if k[0] != node}


@pytest.mark.parametrize("margin, demand", [
    # The multiplier is set on the farm too, whose inflow is a supply: it stays as it is.
    pytest.param(_margin("west", "inflow_multiplier", _num(1.5)) + _margin("farm", "inflow_multiplier", _num(1.5)),
                 lambda d, mwh: 1.5 * mwh, id="multiplier"),
    pytest.param(_margin("west", "inflow_adder", _num(200)), lambda d, mwh: mwh + 2 * 200, id="adder"),
    pytest.param(_margin("west", "inflow_adder", _per_period({"p2020": 100.0, "p2025": 300.0})),
                 lambda d, mwh: mwh + 2 * {"p2020": 100, "p2025": 300}[d], id="adder_per_period"),
])
def test_margin_changes_the_demand_of_the_investment_solve_only(tmp_path_factory, request, margin, demand) -> None:
    """The demand of west in each 2-h step and period is the hand value, more than without the margin; no other node
    changes, the dispatch solve reads the same inflow as without it, and the investment solve costs more."""
    base = _run(tmp_path_factory, "none", [])
    step = _run(tmp_path_factory, request.node.callspec.id, margin)
    without, with_margin = _inflow(base[INVEST]), _inflow(step[INVEST])
    assert _of(without, "west") == {(d, t): -mwh for d in PERIODS for t, mwh in WEST.items()}
    assert _of(with_margin, "west") == pytest.approx(
        {(d, t): -demand(d, mwh) for d in PERIODS for t, mwh in WEST.items()}, rel=1e-9)
    assert _of(without, "farm") == {(d, t): 2 * FARM_MW for d in PERIODS for t in WEST}
    assert _others(with_margin, "west") == _others(without, "west")
    dispatch = _inflow(base[DISPATCH])
    assert dispatch[("west", "p2020", "t0001")] == -589.0 and len(_of(dispatch, "west")) == 72
    assert _inflow(step[DISPATCH]) == dispatch, "the margin acts in the dispatch solve"
    assert step[INVEST].obj > base[INVEST].obj + 1.0


def test_adder_creates_demand_on_a_node_without_inflow(tmp_path_factory) -> None:
    """With ``inflow_method`` *no_inflow* west has no inflow row; an adder of 5000 MWh gives it a demand of
    2 × 5000 in every step (more than the existing plants give, so the investment solve costs more)."""
    no_inflow = [["node", "west", "inflow_method", _text("no_inflow")]]
    base = _run(tmp_path_factory, "no_inflow", no_inflow)
    step = _run(tmp_path_factory, "created", no_inflow + _margin("west", "inflow_adder", _num(5000)))
    without, with_margin = _inflow(base[INVEST]), _inflow(step[INVEST])
    assert _of(without, "west") == {}
    assert _of(with_margin, "west") == {(d, t): -10000.0 for d in PERIODS for t in WEST}
    assert _others(with_margin, "west") == _others(without, "west") != {}
    assert _inflow(step[DISPATCH]) == _inflow(base[DISPATCH]), "the margin acts in the dispatch solve"
    assert step[INVEST].obj > base[INVEST].obj + 1.0
