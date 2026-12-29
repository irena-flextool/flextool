"""The large-failure reserve covers one unit of a plant with ``virtual_unitsize`` (``engine/model/_failure.py``, the linear rule; integer
units in ``test_reserve_one_integer_unit_fails.py``).

Hand values, per hour.  A town with a constant load is served by ``plant``, 3 units of 100 MW at 10 CUR/MWh with
``large_failure_ratio`` 1, and by ``g2``, 100 MW at 50 CUR/MWh, which can hold the share ``g2_share`` of its 100 MW as upward reserve.
Reserve costs nothing, a shortfall 5000 CUR/MW.  ``plant`` holds none unless a case says so.  x = output of plant, n = units available.

* **load 240**: one unit of three carries 80, so g2 must hold 80 of its 100: no shortfall.  Without ``virtual_unitsize`` (``existing`` 300)
  the plant fails whole: 240 against 100, 140 short (running g2 instead of the plant takes as much reserve as it saves).
* **own reserve**, plant with ``max_share`` 1: the failing unit takes a third of the plant's own reserve with it, own ≤ 300 − x:
  (x + own) / 3 ≤ own + g2, so x ≤ 200 + g2.  g2 can hold 40: x = 240.  30: x = 230, g2 runs 10.
* **maintenance**, load 200, g2 can hold 90: with 3 units 200/3 fits.  With ``availability`` 2/3 two units run: 200/2 = 100 > 90, so
  x = 180 and g2, 200 MW here with ``max_share`` 0.45, runs 20.
* **circuits**: gA (20 CUR/MWh) at A sends over a link of 2 circuits of 100 MW to B (load 150), where g2 can hold 50: half the
  flow ≤ 50, so the flow is 100 and g2 runs 50.
* **a link kept beyond its lifetime** by the same solve has the 2 circuits that it had: the flow is 100 and g2 runs 50 in the period after it too.  (A plant would
  fail whole there.)
* **online**: linear start-ups at 100 CUR/MW, loads 300, 120, 300.  g2 can hold 100, 50, 100 (its availability).  In step 2 the plant would stay
  online with 3 units.  Each unit online produces at least ``min_load`` m of its size, so u units online mean that one unit loses at least
  min(m, 1/3) · u · 100.  m = 0.4: u = 1.5; stopping and starting 1.5 units costs 15 000, a shortfall 250 000.  m = 0.2: u = 2.5.  One
  more MW of reserve lets 3 MW more stay online: price 3 · 100 = 300 CUR/MW.
  With load 80 in step 2 and one unit of three in maintenance u is 1.5 still: three units can be online, whatever their availability.
* **built in the same solve**, load 240, g2 of 300 MW: an investment solve and a dispatch solve after it.  2 units exist and 40 MW are
  built: 240/2 = 120 in the first solve, 240/2.4 = 100 in the second.  Nothing exists: the new plant fails whole, 240, then 100.
* **two outputs without floors of their own**, both in the group: the online case m = 0.4 with half of each load as heat.  The two outputs together
  are at least 0.4 per unit online: the same units online and the same requirement.
* **a unit with several flows**, 3 units of 100 MW, efficiency 0.5 and minimum output 0.4: the outputs sea (conversion_flow_coeff 1) and heat
  (0.5), the input town (2).  Least input at full output, heat only: 0.5 · 100 / 0.5 / 2 = 50 MW, and three can be online: 50/3 per unit.  With
  a second input outside the group the unit can take its fuel there: no least input.
* **a coarse step**: 3 units of 5 MW run as one flow per day, all available in the first twelve hours and one in the others: 2 on average, so
  half of the day's flow can fail in every hour.
* **a consumer**, downward reserve: 3 units of 100 MW, efficiency 0.5, 0.4 at the minimum output 0.4.  A unit draws 200 MW at full output and
  0.4 · 100 / 0.4 = 100 at its minimum.  Three can be online, so u of them lose at least min(100, 200/3) · u.
* **two outputs**, each at least half of the minimum output 0.4: 20 MW each per unit online, 40 together, but 3 units online may not count
  for more than one full unit of 100: 100/3 per unit, half of it at each output.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.model._reserve import reserve_shortfall_scale
from flextool.engine.output._reserve_report import reserve_requirement_report
from tests.db_utils import named_apart
from tests.engine._lp_rows import assert_same_lp, row_terms
from tests.engine._unit_db import RunCache, b64, build, unitsize, utf8

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SOLVE = "y2020_2day_dispatch"
PROVIDER = "reserve__upDown__unit__node"
LINK = "reserve__upDown__connection__node"
ROLLING = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_jump", b64(1.0)],
           ["solve", SOLVE, "rolling_solve_horizon", b64(1.0)], ["solve", SOLVE, "rolling_duration", b64(-1.0)]]


def _times(values: list[float]) -> list:
    return b64({"index_type": "str", "index_name": "time",
                "data": [[f"t{i + 1:04d}", v] for i, v in enumerate(values)]}, "map")


def _packed(value) -> list:
    return _times(value) if isinstance(value, list) and all(isinstance(v, float) for v in value) else (
        value if isinstance(value, list) else b64(value))


def _town(load, *, plant: dict | None = None, share: float = 0.0, g2: dict | None = None, g2_share: float = 1.0,
          ud: str = "up") -> tuple[list, list]:
    """The town: *plant* and *g2* change the parameters of the units, *share* is the ``max_share`` of the plant."""
    plant = {"virtual_unitsize": 100.0, "existing": 3.0, **(plant or {})}
    g2 = {"existing": 100.0, **(g2 or {})}
    entities = [["node", "town", None], ["group", "g", None], ["group__node", ["g", "town"], None], ["reserve", "rs", None],
                ["reserve__upDown__group", ["rs", ud, "g"], None]]
    values = [["node", "town", "node_type", b64("balance")], ["node", "town", "penalty_up", b64(100000.0)],
              ["node", "town", "inflow", _times([-v for v in load]) if isinstance(load, list) else b64(-load)],
              ["reserve__upDown__group", ["rs", ud, "g"], "reserve_method", b64("large_failure_only")],
              ["reserve__upDown__group", ["rs", ud, "g"], "penalty_reserve", b64(5000.0)],
              [PROVIDER, ["rs", ud, "plant", "town"], "large_failure_ratio", b64(1.0)]]
    for unit, cost, held, parameters in (("plant", 10.0, share, plant), ("g2", 50.0, g2_share, g2)):
        entities += [["unit", unit, None], ["unit__outputNode", [unit, "town"], None],
                     [PROVIDER, ["rs", ud, unit, "town"], None]]
        values += [["unit__outputNode", [unit, "town"], "other_operational_cost", b64(cost)],
                   [PROVIDER, ["rs", ud, unit, "town"], "max_share", b64(held)],
                   *(["unit", unit, name, _packed(v)] for name, v in parameters.items() if v is not None)]
    return entities, values


def _link() -> tuple[list, list]:
    entities, values = _town(150.0, plant={"virtual_unitsize": None, "existing": 400.0}, g2_share=0.5)
    own = [["unit__outputNode", ["plant", "town"], None], [PROVIDER, ["rs", "up", "plant", "town"], None]]
    entities = [e for e in entities if e not in own] + [
        ["node", "a", None], ["connection", "link", None], ["connection__node__node", ["link", "a", "town"], None],
        ["unit__outputNode", ["plant", "a"], None], [LINK, ["rs", "up", "link", "town"], None]]
    values = [v for v in values if v[1] not in (own[0][1], own[1][1])] + [
        ["node", "a", "node_type", b64("balance")], ["unit__outputNode", ["plant", "a"], "other_operational_cost", b64(20.0)],
        ["connection", "link", "existing", b64(2.0)], ["connection", "link", "virtual_unitsize", b64(100.0)],
        [LINK, ["rs", "up", "link", "town"], "large_failure_ratio", b64(1.0)],
        [LINK, ["rs", "up", "link", "town"], "max_share", b64(0.0)]]
    return entities, values


def _steps(n: int) -> list:
    return [["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", float(n)]]}, "map")]]


def _run(tmp_path_factory, alt: str, cases: dict[str, tuple[list, list]], steps: int, extra=(), **kwargs) -> tuple[dict, object]:
    """The solves of a model with the *cases* side by side (every name of case c ends with _c), and its folder."""
    entities, values = [], [*_steps(steps), *extra]
    for case, rows in cases.items():
        named = named_apart(f"_{case}", *rows)
        entities += named[0]
        values += named[1]
    solved, folder, _scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=entities, values=values, **kwargs)
    return solved, folder


def _mw(step, process: str) -> list[float]:
    rows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == process).sort("d", "t")
    return [v * unitsize(step, process) for v in rows["value"]]


def _report(step, case: str, column: str) -> list:
    summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    assert violations.height == 0, violations
    return summary.filter(pl.col("node_group") == f"g_{case}")[column].to_list()


def _near(*values: float) -> list:
    return [pytest.approx(v, abs=1e-5) for v in values]


AVAILABLE = 2.0 / 3.0
_WIDE = {"existing": 200.0}

ONE_STEP = {
    "one_unit": _town(240.0),
    "whole": _town(240.0, plant={"virtual_unitsize": None, "existing": 300.0}),
    "own_40": _town(240.0, share=1.0, g2_share=0.4),
    "own_30": _town(240.0, share=1.0, g2_share=0.3),
    "circuits": _link(),
}


@pytest.mark.parametrize("case, output, g2, shortfall", [
    ("one_unit", 240.0, 0.0, 0.0), ("whole", 240.0, 0.0, 140.0), ("own_40", 240.0, 0.0, 0.0), ("own_30", 230.0, 10.0, 0.0),
    ("circuits", 100.0, 50.0, 0.0)])
def test_one_unit_fails(tmp_path_factory, case, output, g2, shortfall) -> None:
    solved, _folder = _run(tmp_path_factory, "ouf_one", ONE_STEP, 1)
    (step,) = solved.values()
    assert _mw(step, f"plant_{case}") == _near(output)
    assert _mw(step, f"g2_{case}") == _near(g2)
    assert _report(step, case, "shortfall") == _near(shortfall)


def test_the_requirement_and_its_rows(tmp_path_factory) -> None:
    """The report, the shortfall's scale and the coefficients of one unit of three; the plant without units has its old row."""
    solved, _folder = _run(tmp_path_factory, "ouf_one", ONE_STEP, 1)
    (step,) = solved.values()
    assert _report(step, "one_unit", "requirement_n_1") == _near(80.0)
    assert _report(step, "whole", "requirement_n_1") == _near(240.0)
    assert _report(step, "own_40", "counted") == _near(80.0)        # 100 MW provided, less a third of the plant's own 60
    scale = dict(utf8(reserve_shortfall_scale(step.flex_data).frame.lazy().collect()).select("g", "value").iter_rows())
    assert (scale["g_one_unit"], scale["g_whole"], scale["g_circuits"]) == tuple(_near(100.0, 300.0, 100.0))
    rows = row_terms(build(step.flex_data), "reserveBalance_up_n_1_eq")
    by_case = {name.split(",")[2]: {c.split("[")[0]: v for c, v in terms.items()} for name, terms in rows.items()}
    assert by_case["g_whole"] == {"vq_reserve": pytest.approx(300.0), "v_reserve_total": 1.0, "v_flow": pytest.approx(-300.0),
                                  "v_reserve": pytest.approx(-300.0)}
    assert by_case["g_one_unit"] == {"vq_reserve": pytest.approx(100.0), "v_reserve_total": 1.0,
                                     "v_flow": pytest.approx(-100.0 / 3.0), "v_reserve": pytest.approx(-100.0 / 3.0)}


# ─── units in maintenance ──────────────────────────────────────────────────


def _maintenance(availability, *, existing=3.0) -> tuple[list, list]:
    return _town(200.0, plant={"availability": availability, "existing": existing}, g2=_WIDE, g2_share=0.45)


def _by_period(value: float) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [["p2020", value]]}, "map")


def test_a_unit_in_maintenance_does_not_count(tmp_path_factory) -> None:
    solved, _folder = _run(tmp_path_factory, "ouf_maint", {"m": _maintenance([1.0, AVAILABLE])}, 2)
    (step,) = solved.values()
    assert _mw(step, "plant_m") == _near(200.0, 180.0)
    assert _report(step, "m", "requirement_n_1") == _near(200.0 / 3.0, 90.0)


def test_a_rolling_run_has_the_units_of_each_step(tmp_path_factory) -> None:
    solved, _folder = _run(tmp_path_factory, "ouf_maint_roll", {"m": _maintenance([1.0, AVAILABLE])}, 2, ROLLING)
    assert len(solved) == 2
    assert [mw for step in solved.values() for mw in _mw(step, "plant_m")] == _near(200.0, 180.0)


@pytest.mark.parametrize("rolling", [False, True])
def test_a_constant_and_its_maps_give_one_lp(tmp_path_factory, rolling) -> None:
    """``availability`` and ``existing``, which give the number of units, as a constant, a period map and a time map."""
    def model(shape: str, *args, **kwargs) -> list:
        solved, _folder = _run(tmp_path_factory, f"ouf_{shape}_{rolling}", {"m": _maintenance(*args, **kwargs)}, 2,
                               ROLLING if rolling else ())
        return list(solved.values())

    constant = model("constant", AVAILABLE)
    assert [mw for step in constant for mw in _mw(step, "plant_m")] == _near(180.0, 180.0)
    for shape, args, kwargs in (("period", (_by_period(AVAILABLE),), {}), ("time", ([AVAILABLE, AVAILABLE],), {}),
                                ("count", (AVAILABLE,), {"existing": _by_period(3.0)})):
        twin = model(shape, *args, **kwargs)
        assert len(twin) == len(constant)
        for a, b in zip(constant, twin):
            assert_same_lp(a, b)


# ─── linear units online ───────────────────────────────────────────────────


def _online(load, min_load, **plant) -> tuple[list, list]:
    return _town(load if isinstance(load, list) else [300.0, load, 300.0], g2={"availability": [1.0, 0.5, 1.0]},
                 plant={"startup_method": "linear", "startup_cost": 100.0, "min_load": min_load, **plant})


ONLINE = {
    "m40": _online(120.0, 0.4),
    "m20": _online(120.0, 0.2),
    "maintenance": _online(80.0, 0.4, availability=[1.0, AVAILABLE, 1.0]),
}


@pytest.mark.parametrize("case, units", [("m40", 1.5), ("m20", 2.5), ("maintenance", 1.5)])
def test_units_online_lose_at_least_their_minimum_output(tmp_path_factory, case, units) -> None:
    solved, _folder = _run(tmp_path_factory, "ouf_online", ONLINE, 3, results=True)
    (step,) = solved.values()
    online = utf8(step.solution.value("v_online_linear")).filter(pl.col("p") == f"plant_{case}").sort("d", "t")
    assert online["value"].to_list() == _near(3.0, units, 3.0)
    assert _report(step, case, "requirement_n_1") == _near(100.0, 50.0, 100.0)
    assert _report(step, case, "shortfall") == _near(0.0, 0.0, 0.0)


def test_the_reserve_price_with_units_online(tmp_path_factory) -> None:
    """The results' price: one more MW of reserve in step 2 saves stopping and starting 3 MW."""
    from tests._support.result_frames import read_lean_parquet

    _solved, folder = _run(tmp_path_factory, "ouf_online", ONLINE, 3, results=True)
    (file,) = folder.rglob("v_dual_reserve__upDown__group__period__t__*.parquet")
    price = read_lean_parquet(file)
    (column,) = [c for c in price.columns if tuple(map(str, c)) == ("rs_m40", "up", "g_m40")]
    assert price[column].to_list()[1] == pytest.approx(300.0, rel=1e-6)


def test_the_minimum_output_of_each_step(tmp_path_factory) -> None:
    """``min_load`` as a constant and as a time map give one LP."""
    a, b = (next(iter(_run(tmp_path_factory, f"ouf_online_{i}", {"m": _online(120.0, m)}, 3)[0].values()))
            for i, m in enumerate((0.4, [0.4, 0.4, 0.4])))
    assert_same_lp(a, b)


def _consumer() -> tuple[list, list]:
    entities, values = _town(-300.0, ud="down", plant={
        "startup_method": "linear", "min_load": 0.4, "conversion_method": "min_load_efficiency", "efficiency": 0.5,
        "efficiency_at_min_load": 0.4})
    out = ["unit__outputNode", ["plant", "town"], None]
    entities = [["unit__inputNode", *e[1:]] if e == out else e for e in entities] + [
        ["node", "sea", None], ["unit__outputNode", ["plant", "sea"], None]]
    values = [v for v in values if v[:2] != out[:2]] + [
        ["node", "sea", "node_type", b64("balance")], ["node", "sea", "inflow", b64(-120.0)]]
    return entities, values


def _two_outputs() -> tuple[list, list]:
    entities, values = _town(100.0, plant={"startup_method": "linear", "min_load": 0.4})
    entities += [["node", "fuel", None], ["unit__inputNode", ["plant", "fuel"], None], ["node", "heat", None], ["group__node", ["g", "heat"], None], ["unit__outputNode", ["plant", "heat"], None],
                 [PROVIDER, ["rs", "up", "plant", "heat"], None]]
    values += [["node", "fuel", "node_type", b64("balance")], ["node", "fuel", "inflow", b64(200.0)],
               ["node", "heat", "node_type", b64("balance")], ["node", "heat", "inflow", b64(-100.0)],
               [PROVIDER, ["rs", "up", "plant", "heat"], "large_failure_ratio", b64(0.5)],
               [PROVIDER, ["rs", "up", "plant", "heat"], "max_share", b64(0.0)],
               *(["unit__outputNode", ["plant", node], "min_share_of_min_load", b64(0.5)] for node in ("town", "heat"))]
    return entities, values


def test_the_least_loss_of_a_unit_online(tmp_path_factory) -> None:
    """The coefficient per unit online: a consumer's draw, and two outputs with ``large_failure_ratio`` 1 and 0.5."""
    solved, _folder = _run(tmp_path_factory, "ouf_least", {"draw": _consumer(), "two": _two_outputs()}, 1)
    (step,) = solved.values()
    pb = build(step.flex_data)
    for direction, case, per_unit in (("down", "draw", 200.0 / 3.0), ("up", "two", 50.0 / 3.0 + 0.5 * 50.0 / 3.0)):
        (terms,) = row_terms(pb, f"reserve_failure_online_{direction}").values()
        assert {name.split("[")[0]: v for name, v in terms.items()} == {
            "v_reserve_failure": 1.0, "v_online_linear": pytest.approx(-per_unit)}, case
        assert _report(step, case, "requirement_n_1")


def _heat_and_power() -> tuple[list, list]:
    """The plant of the online cases with half of its output as heat at a second node of the group, without floors of its own."""
    entities, values = _online([150.0, 60.0, 150.0], 0.4)
    entities += [["node", "fuel", None], ["unit__inputNode", ["plant", "fuel"], None], ["node", "heat", None],
                 ["group__node", ["g", "heat"], None], ["unit__outputNode", ["plant", "heat"], None],
                 [PROVIDER, ["rs", "up", "plant", "heat"], None]]
    values += [["node", "fuel", "node_type", b64("balance")], ["node", "fuel", "inflow", b64(500.0)], ["node", "fuel", "penalty_down", b64(0.0)],
               ["node", "heat", "node_type", b64("balance")], ["node", "heat", "inflow", _times([-150.0, -60.0, -150.0])],
               ["node", "heat", "penalty_up", b64(100000.0)],
               [PROVIDER, ["rs", "up", "plant", "heat"], "large_failure_ratio", b64(1.0)],
               [PROVIDER, ["rs", "up", "plant", "heat"], "max_share", b64(0.0)]]
    return entities, values


def test_outputs_without_floors_of_their_own_share_the_minimum(tmp_path_factory) -> None:
    solved, _folder = _run(tmp_path_factory, "ouf_chp", {"chp": _heat_and_power()}, 3)
    (step,) = solved.values()
    online = utf8(step.solution.value("v_online_linear")).filter(pl.col("p") == "plant_chp").sort("d", "t")
    assert online["value"].to_list() == _near(3.0, 1.5, 3.0)
    assert _report(step, "chp", "requirement_n_1") == _near(100.0, 50.0, 100.0)


def _converter(*, water: bool) -> tuple[list, list]:
    """A consumer with the outputs sea and heat: one MWh of heat needs half the input, and the input counts twice.  *water*: a second input,
    outside the group."""
    entities, values = _consumer()
    entities += [["node", "heat", None], ["unit__outputNode", ["plant", "heat"], None]]
    values = [v for v in values if v[2] not in ("conversion_method", "efficiency_at_min_load")] + [
        ["node", "heat", "node_type", b64("balance")], ["node", "heat", "inflow", b64(-20.0)],
        ["unit__outputNode", ["plant", "heat"], "conversion_flow_coeff", b64(0.5)],
        ["unit__inputNode", ["plant", "town"], "conversion_flow_coeff", b64(2.0)]]
    if water:
        entities += [["node", "water", None], ["unit__inputNode", ["plant", "water"], None]]
        values += [["node", "water", "node_type", b64("balance")], ["node", "water", "inflow", b64(100.0)],
                   ["node", "water", "penalty_down", b64(0.0)]]
    return entities, values


def test_the_least_input_of_a_unit_with_several_flows(tmp_path_factory) -> None:
    solved, _folder = _run(tmp_path_factory, "ouf_converter", {"one": _converter(water=False), "two": _converter(water=True)}, 1)
    (step,) = solved.values()
    (terms,) = row_terms(build(step.flex_data), "reserve_failure_online_down").values()      # none for the unit with water
    assert {name: v for name, v in terms.items() if name.startswith("v_online_linear[plant_one")} == {
        "v_online_linear[plant_one,p2020,t0001]": pytest.approx(-50.0 / 3.0)}
    assert _report(step, "two", "requirement_n_1")


# ─── capacity built in the same solve ──────────────────────────────────────


@pytest.mark.parametrize("existing, first", [(2.0, 120.0), (0.0, 240.0)])
def test_capacity_of_the_same_solve_is_no_further_unit(tmp_path_factory, existing, first) -> None:
    periods = b64({"value_type": "str", "data": ["p2020"]}, "array")
    sequence = [["model", "flexTool", "solves", b64({"value_type": "str", "data": ["build", SOLVE]}, "array")],
                ["solve", "build", "solve_mode", b64("single_solve")], ["solve", "build", "invest_periods", periods],
                ["solve", "build", "realized_invest_periods", periods],
                ["solve", "build", "period_timeset", b64({"index_type": "str", "data": [["p2020", "2day"]]}, "map")]]
    entities, values = _town(240.0, g2={"existing": 300.0}, plant={
        "existing": existing, "invest_method": "invest_no_limit", "invest_cost": 1.0, "lifetime_technical": 20.0,
        "discount_rate": 0.05})
    rows = named_apart("_b", entities, values)
    solved, _folder, _scenario = _RUNS.get(tmp_path_factory, alt=f"ouf_build_{existing:g}", base_chain=["init"],
                                           entities=[["solve", "build", None], *rows[0]], values=[*_steps(1), *sequence, *rows[1]])
    build_step, dispatch = solved.values()
    assert [_mw(s, "plant_b") for s in (build_step, dispatch)] == [_near(240.0), _near(240.0)]
    assert _report(build_step, "b", "requirement_n_1") == _near(first)
    assert _report(dispatch, "b", "requirement_n_1") == _near(100.0)


# ─── coarse steps and forecasts ────────────────────────────────────────────


def test_a_link_that_the_solve_keeps_has_the_circuits_that_it_had(tmp_path_factory) -> None:
    entities, values = _link()
    kept = {"lifetime_method": "reinvest_choice", "lifetime_technical": 5.0, "life_extension_cost": 0.01, "life_extension_years": 10.0}
    periods = ["p2020", "p2025"]
    values += [["connection", "link", name, b64(value)] for name, value in kept.items()]
    values += [["solve", SOLVE, name, b64({"value_type": "str", "data": periods}, "array")]
               for name in ("invest_periods", "realized_invest_periods", "realized_periods")]
    values += [["solve", SOLVE, name, b64({"index_type": "str", "index_name": "period", "data": [[d, value] for d in periods]}, "map")]
               for name, value in (("period_timeset", "2day"), ("years_represented", 5.0))]
    solved, _folder = _run(tmp_path_factory, "one_unit_link_kept", {"link": (entities, values)}, 2)
    [step] = solved.values()
    assert _mw(step, "g2_link") == _near(50.0, 50.0, 50.0, 50.0)
    assert _report(step, "link", "requirement") == _near(50.0, 50.0, 50.0, 50.0)


def _liquefier(tmp_path_factory, alt: str, **unit):
    """The solve of an hourly model with ``liquefier_A`` between daily nodes, with a large-failure reserve at its output; *unit*: its parameters."""
    from tests.engine.test_coarse_flows import LH2
    from tests.db_utils import scenario_chain

    group, provider = ["rs", "up", "g"], ["rs", "up", "liquefier_A", "lh2_A"]
    entities = [["upDown", "up", None], ["reserve", "rs", None], ["group", "g", None], ["group__node", ["g", "lh2_A"], None],
                ["reserve__upDown__group", group, None], [PROVIDER, provider, None]]
    values = [*(["unit", "liquefier_A", name, value if isinstance(value, list) else b64(value)] for name, value in unit.items()),
              ["reserve__upDown__group", group, "reserve_method", b64("large_failure_only")],
              [PROVIDER, provider, "large_failure_ratio", b64(1.0)], [PROVIDER, provider, "max_share", b64(0.0)]]
    solved, _folder, _scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=scenario_chain(LH2, "lh2_three_region"),
                                           entities=entities, values=values, fixture_json=LH2)
    (step,) = solved.values()
    assert "liquefier_A" in utf8(step.flex_data.process_coarse_step)["p"].to_list()
    _summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    assert violations.height == 0
    return step


def test_a_plant_with_coarse_steps(tmp_path_factory) -> None:
    """``liquefier_A`` (4 units of 50 MW, linear) between daily nodes of an hourly solve: one flow and one number of units online per day.
    ``min_load`` is 0.2 in the first twelve hours of each day and 0.4 in the others: the day's output is only bound by the mean, 0.3, so
    each hour counts the least, 0.2 (< 1/4): 10 MW per unit online."""
    from tests.engine.test_coarse_flows import _tmap_lh2

    step = _liquefier(tmp_path_factory, "ouf_coarse", startup_method="linear", existing=4.0, virtual_unitsize=50.0,
                      min_load=_tmap_lh2(lambda h: 0.2 if h % 24 < 12 else 0.4))
    rows = row_terms(build(step.flex_data), "reserve_failure_online_up")
    assert len(rows) == 168
    assert all(-v == pytest.approx(10.0) for terms in rows.values() for c, v in terms.items() if c.startswith("v_online"))


def test_the_units_of_a_coarse_step_are_those_of_its_mean_availability(tmp_path_factory) -> None:
    from tests.engine.test_coarse_flows import _tmap_lh2

    step = _liquefier(tmp_path_factory, "ouf_coarse_av", existing=3.0, virtual_unitsize=5.0,
                      availability=_tmap_lh2(lambda h: 1.0 if h % 24 < 12 else 1.0 / 3.0))
    rows = row_terms(build(step.flex_data), "reserveBalance_up_n_1_eq")
    assert len(rows) == 168
    assert all(-v == pytest.approx(2.5) for terms in rows.values() for c, v in terms.items() if c.startswith("v_flow["))


def test_forecasts_have_the_units_of_their_period(tmp_path_factory) -> None:
    """A two-day solve with forecasts: every step of every forecast counts 2 of 4 units with ``availability`` 0.5 as a constant, a period map
    or a time map, and gives one LP."""
    from tests.db_utils import scenario_chain
    from tests.engine.test_coarse_flows import STOCH

    group, provider = ["rs", "up", "g"], ["rs", "up", "coal_plant", "demand_node"]
    entities = [["upDown", "up", None], ["reserve", "rs", None], ["group", "g", None], ["group__node", ["g", "demand_node"], None],
                ["reserve__upDown__group", group, None], [PROVIDER, provider, None],
                [PROVIDER, ["rs", "up", "gas_plant", "demand_node"], None]]
    shapes = {"constant": b64(0.5), "period": b64({"index_type": "str", "index_name": "period", "data": [["period1", 0.5]]}, "map"),
              "time": b64({"index_type": "str", "index_name": "time", "data": [[f"t{h:04d}", 0.5] for h in range(1, 8761)]}, "map")}
    models = {}
    for shape, availability in shapes.items():
        solved, _folder, _scenario = _RUNS.get(
            tmp_path_factory, alt=f"ouf_stoch_{shape}", base_chain=scenario_chain(STOCH, "2_day_stochastic_dispatch"),
            entities=entities, fixture_json=STOCH, values=[
                ["unit", "coal_plant", "existing", b64(4.0)], ["unit", "coal_plant", "virtual_unitsize", b64(100.0)],
                ["unit", "coal_plant", "availability", availability],
                ["reserve__upDown__group", group, "reserve_method", b64("large_failure_only")],
                [PROVIDER, provider, "large_failure_ratio", b64(1.0)]])
        models[shape] = list(solved.values())
    first = models["constant"][0]
    rows = row_terms(build(first.flex_data), "reserveBalance_up_n_1_eq")
    assert first.flex_data.dt["d"].n_unique() > 1 and len(rows) == first.flex_data.dt.height
    assert all(-v == pytest.approx(50.0) for terms in rows.values() for c, v in terms.items() if c.startswith("v_flow["))
    for shape in ("period", "time"):
        assert len(models[shape]) == len(models["constant"])
        for a, b in zip(models["constant"], models[shape]):
            assert_same_lp(a, b)
