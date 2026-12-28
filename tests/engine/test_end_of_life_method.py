"""``end_of_life_method``: the end of life of every cohort rounded to a period start, in solved models.

Built from ``tests/fixtures/tests.json`` (alternatives init, west, wind, coal).  The solve ``life_L`` holds p2020, p2025,
p2030 representing 5, 5 and 10 years: their run years are 0, 5, 10, the horizon ends at 20, the seams are
{0, 5, 10, 20}.  A cohort is in service in ``d`` while ``y_on <= y[d] < y_eol``, with ``y_eol`` its end of life
``Y = y_on + lifetime_technical`` rounded: ``previous_seam`` down, ``next_seam`` up, ``closest_seam`` (the default) to
the nearer seam, a tie up.  There is no inflation, so a sum over the periods in service is a sum of their years.

The cases stand side by side: each is a unit of its own that feeds node west, named after its case, and one model holds
all cases that can share it.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine._behaviour_changes import BEHAVIOUR_CHANGES, MARKER_PREFIX
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.preprocess.params._derived import _invest_apply
from flextool.update_flextool.db_handle import open_database_mapping
from tests._support.coded_warnings import capture_coded
from tests.engine._lp_rows import assert_same_part
from tests.engine._unit_db import b64, build, make_db, utf8

pytestmark = pytest.mark.solver

PLANT = "coal_plant"
PERIODS = ["p2020", "p2025", "p2030"]
YEARS = [5.0, 5.0, 10.0]
CHAIN = ["init", "west", "wind", "coal"]
SOLVE = "life_L"
NOTICE_ID = "end_of_life_closest_seam"
NO_COST_ID = "invest_without_cost_offered"

def _map(values: dict, kind: str = "map") -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [[k, v] for k, v in values.items()]}, kind)


def solve_values(solve: str = SOLVE, periods: list[str] = PERIODS, years: list[float] = YEARS,
                 realized: list[str] | None = None, invest: list[str] | None = None,
                 mode: str = "single_solve") -> list:
    """The values of a solve ``solve`` (``solve_mode`` ``mode``) over ``periods`` (timeset 2day) representing
    ``years``."""
    out = [["solve", solve, "period_timeset", _map(dict.fromkeys(periods, "2day"))],
           ["solve", solve, "realized_periods", b64(realized if realized is not None else periods)],
           ["solve", solve, "years_represented", _map(dict(zip(periods, years)))],
           ["solve", solve, "solve_mode", b64(mode, "str")]]
    if invest:
        out.append(["solve", solve, "invest_periods", b64(invest)])
    return out


def model_solves(solves: list[str]) -> list:
    return ["model", "flexTool", "solves", b64(solves)]


def capacity(step, entity: str = PLANT) -> dict[str, float]:
    """``{period: MW}`` of the solve's ``p_entity_all_existing`` of ``entity`` (the capacity the LP builds on)."""
    f = step.flex_data.p_entity_all_existing.frame.filter(pl.col("e").cast(pl.Utf8) == entity)
    return {str(d): float(v) for d, v in f.select("d", "value").iter_rows()}


def _unit(name: str, **parameters) -> tuple[list, list]:
    """The entities and values of a unit *name* that feeds node west: a float, a string (a method) or a period map."""
    kinds = {float: lambda v: b64(v, "float"), str: lambda v: b64(v, "str"), dict: _map}
    values = {"efficiency": 1.0, "existing": 0.0, "lifetime_method": "reinvest_choice", **parameters}
    return ([["unit", name, None], ["unit__outputNode", [name, "west"], None]],
            [["unit", name, param, kinds[type(v)](v)] for param, v in values.items() if v is not None])


def _offer(name: str, life, method: str | None = None, **parameters) -> tuple[list, list]:
    """A unit *name* that may invest 100 MW in every period."""
    return _unit(name, **{"invest_method": "invest_period", "invest_cost": 1000.0,
                          "invest_max_period": dict.fromkeys(PERIODS, 100.0), "lifetime_technical": life,
                          "end_of_life_method": method, **parameters})


def _run(tmp_path_factory, alt: str, solves: list, units: list, markers: dict[str, str] | None = None):
    """``([step, …], what the run printed)`` of the *units* over the rows *solves* (values of solves and of the model); *markers*: the behaviour changes that
    the upgrade left in the database, with the entities that it names."""
    names = list(dict.fromkeys(row[1] for row in solves if row[0] == "solve"))
    url, scenario = make_db(
        tmp_path_factory, alt=alt, base_chain=CHAIN,
        entities=[["solve", s, None] for s in names] + [row for entities, _ in units for row in entities],
        values=[model_solves(names)] + solves + [row for _, values in units for row in values])
    if markers:
        with open_database_mapping(url) as db:
            for change, value in markers.items():
                db.add_item("metadata", name=MARKER_PREFIX + change, value=value)
            db.commit_session("behaviour-change markers")
    with capture_coded() as log:
        steps = run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(f"{alt}_w"), keep_solutions=True)
    return list(steps.values()), log


def _notices(log, change: str) -> list[str]:
    """The full texts of the notices of ``change``."""
    return [text for call in log.calls for text in call.details.values() if BEHAVIOUR_CHANGES[change].summary in text]


def in_service(step, entity: str) -> dict[str, list[str]]:
    """``{decision period: [periods in service]}`` of ``entity``'s investments (the solve's cohort_alive); the
    investment window of the per-solve emit (``edd_invest``) is the same."""
    of_solve = step.flex_data.cohort_alive.filter(pl.col("kind") == "invest").select("e", "d_build", "d")
    of_emit = step.flex_data_provider.get("solve_data/edd_invest").select("entity", "period_history", "period")
    found: list[dict[str, list[str]]] = []
    for frame in (of_solve, of_emit):
        windows: dict[str, list[str]] = {}
        for _e, built, d in sorted(row for row in utf8(frame).iter_rows() if row[0] == entity):
            windows.setdefault(built, []).append(d)
        found.append(windows)
    assert found[0] == found[1], entity
    return found[0]


def _offered(step, entity: str) -> list[str]:
    """The decision periods of ``entity`` in the solve's investment set: those of its investment columns in the LP."""
    offered = step.flex_data.ed_invest_set
    in_set = [] if offered is None else sorted(str(d) for e, d in offered.select("e", "d").iter_rows() if str(e) == entity)
    var = build(step.flex_data)._vars.get("v_invest_p")
    assert in_set == ([] if var is None else sorted(utf8(var.frame).filter(pl.col("p") == entity)["d"]))
    return in_set


def _at_decision(step, table: str, entity: str) -> dict[str, float]:
    """``{decision period: value}`` of the decisions that the solve offers ``entity``, in ``table`` (``[e, d, value]``)."""
    frame = getattr(step.flex_data, table).frame.select("e", "d", "value")
    offered = _offered(step, entity)
    return {str(d): v for e, d, v in frame.iter_rows() if str(e) == entity and str(d) in offered}


# ---------------------------------------------------------------------------
# Constant lifetimes: existing capacity, investments, a construction lead time

#: name: (existing MW, lifetime_technical, end_of_life_method, the periods in service).  Y = lifetime_technical:
#: * 9: closest 10 (10 − 9 < 9 − 5), next 10, previous 5;  12: closest 10 (12 − 10 < 20 − 12), previous 10, next 20;
#: * 7.5: a tie (7.5 − 5 = 10 − 7.5), which goes to the later seam 10, as next_seam does.
EXISTING = {
    "old_9_closest": (110.0, 9.0, "closest_seam", 2), "old_9_next": (120.0, 9.0, "next_seam", 2),
    "old_9_previous": (130.0, 9.0, "previous_seam", 1),
    "old_12_unset": (140.0, 12.0, None, 2), "old_12_closest": (140.0, 12.0, "closest_seam", 2),
    "old_12_previous": (150.0, 12.0, "previous_seam", 2), "old_12_next": (160.0, 12.0, "next_seam", 3),
    "old_7.5_unset": (170.0, 7.5, None, 2), "old_7.5_next": (170.0, 7.5, "next_seam", 2),
}

#: name: (lifetime_technical, end_of_life_method, fixed_cost, {decision period: periods in service}), decided in every
#: period (y_on 0, 5, 10):
#: * 7: Y = 7, 12, 17: closest 5, 10, 20; next 10, 20, 20; previous 5, 10 and 10 = y_on: the last never operates;
#: * 15: Y = 15 (a tie: 20), 20 (a seam), 25 (past the horizon: in service to its end), each as next_seam.
OWN = {d: [d] for d in PERIODS}
INVESTED = {
    "new_7_unset": (7.0, None, 10.0, OWN), "new_7_closest": (7.0, "closest_seam", 10.0, OWN),
    "new_7_previous": (7.0, "previous_seam", 11.0, {d: [d] for d in PERIODS[:2]}),
    "new_7_next": (7.0, "next_seam", 12.0, {"p2020": PERIODS[:2], "p2025": PERIODS[1:], "p2030": PERIODS[2:]}),
    "new_15_unset": (15.0, None, 13.0, {d: PERIODS[i:] for i, d in enumerate(PERIODS)}),
    "new_15_next": (15.0, "next_seam", 13.0, {d: PERIODS[i:] for i, d in enumerate(PERIODS)}),
}

#: The same with a construction lead time of 5 years: decided in p2020 / p2025, in operation from p2025 / p2030 (y_on 5 /
#: 10); decided in p2030, after the horizon.  Lifetime 6: Y = 11 → closest 10 (1 < 9), next 20; Y = 16 → 20 either way.
LEAD = {
    "lead_6_unset": (6.0, None, 14.0, {"p2020": ["p2025"], "p2025": ["p2030"]}),
    "lead_6_next": (6.0, "next_seam", 15.0, {"p2020": ["p2025", "p2030"], "p2025": ["p2030"]}),
}


@pytest.fixture(scope="module")
def constants(tmp_path_factory):
    units = [_unit(name, existing=mw, lifetime_technical=life, end_of_life_method=method)
             for name, (mw, life, method, _) in EXISTING.items()]
    units += [_offer(name, life, method, fixed_cost=cost) for name, (life, method, cost, _) in INVESTED.items()]
    (step,), log = _run(tmp_path_factory, "eol_constants", solve_values(invest=PERIODS), units)
    return step, log


@pytest.fixture(scope="module")
def leads(tmp_path_factory):
    """Apart from ``constants``, in which no unit has a lead time: without one the engine has no frame of the starts of
    operation, and must still leave out what never operates."""
    units = [_offer(name, life, method, fixed_cost=cost, construction_lead_time=5.0) for name, (life, method, cost, _) in LEAD.items()]
    (step,), log = _run(tmp_path_factory, "eol_leads", solve_values(invest=PERIODS), units)
    return step, log


def test_existing_capacity_by_end_of_life_method(constants) -> None:
    step, _ = constants
    count = utf8(step.flex_data.p_process_existing_count.frame)
    for name, (mw, _life, _method, n) in EXISTING.items():
        assert capacity(step, name) == dict(zip(PERIODS, [mw] * n + [0.0] * (3 - n))), name
        units = dict(count.filter(pl.col("p") == name).select("d", "value").iter_rows())
        assert [units.get(d, 0.0) > 0.0 for d in PERIODS] == [i < n for i in range(3)], name


@pytest.mark.parametrize("model, cases", [("constants", INVESTED), ("leads", LEAD)], ids=["no_lead", "lead"])
def test_investment_in_service_by_end_of_life_method(request, model, cases) -> None:
    """Each decision is in service, and pays its fixed cost, in the periods of its rounded life: ``lifetime_fixed_cost =
    fixed_cost [CUR/kW/a] · 1000 · the years of those periods`` (5, 5 and 10).  No other decision is offered: with a lead
    time that of p2030 would start after the horizon."""
    step, _ = request.getfixturevalue(model)
    assert (step.flex_data.ed_invest_commission is None) == (model == "constants")
    years = dict(zip(PERIODS, YEARS))
    for name, (_life, _method, cost, windows) in cases.items():
        assert in_service(step, name) == windows, name
        assert _offered(step, name) == list(windows), name
        assert _at_decision(step, "ed_lifetime_fixed_cost", name) == pytest.approx(
            {d: cost * 1000.0 * sum(years[x] for x in alive) for d, alive in windows.items()}, rel=1e-12), name


@pytest.mark.parametrize("unset, explicit", [
    ("old_12_unset", "old_12_closest"), ("new_7_unset", "new_7_closest"),
    ("old_7.5_unset", "old_7.5_next"), ("new_15_unset", "new_15_next"),     # a tie, a seam, past the horizon
])
def test_the_default_is_closest_seam(constants, unset, explicit) -> None:
    """No end_of_life_method is the same part of the LP as closest_seam, and as next_seam where both round alike."""
    assert_same_part(constants[0], unset, explicit)


def test_investment_that_never_operates_is_not_offered(constants) -> None:
    """The decision of p2030 with lifetime 7 and previous_seam ends at its own start: no investment column, and a warning
    names it once.  The other units keep all their decisions.  No unit of the model has a lead time."""
    step, log = constants
    offered = {name: _offered(step, name) for name in INVESTED}
    assert offered == {name: list(windows) for name, (*_, windows) in INVESTED.items()}
    assert log.names("W-0522") == ["new_7_previous"]
    assert log.detail("W-0522", "new_7_previous") == (
        "unit: investments decided in p2030 (lifetime_technical 7 years, end_of_life_method previous_seam)")
    assert len(log.lines("W-0522")) == 1


def test_the_investment_window_after_a_stochastic_run_in_the_same_process(tmp_path_factory, monkeypatch) -> None:
    """A stochastic run leaves its period years (here of one period, ``other``) in the process.  The next run counts in its
    own: lifetime 7 at the closest seam is in service in its decision period only."""
    earlier = FlexDataProvider()
    earlier.put("solve_data/p_years_d", pl.DataFrame({"period": ["other"], "value": [0.0]}))
    monkeypatch.setattr(_invest_apply, "_FAN_WALK_PROVIDER", earlier)
    monkeypatch.setattr(_invest_apply, "_FAN_WALK_WORKDIR", tmp_path_factory.mktemp("eol_earlier_run"))
    (step,), _log = _run(tmp_path_factory, "eol_after_stochastic", solve_values(invest=PERIODS), [_offer("new_7", 7.0)])
    assert in_service(step, "new_7") == OWN


def test_a_run_of_which_every_investment_never_operates_solves(tmp_path_factory) -> None:
    """previous_seam, decided in p2020 and p2025.  Lifetime 4: Y = 4 → 0 and 9 → 5, each its y_on.  With a lead time of 5
    years: y_on 5 and 10, Y = 9 → 5 and 14 → 10.  The same with the lifetimes 20 / 4 / 3 of p2020 / p2025 / p2030: the
    plant as constructed has that of the period it starts to operate in, 4 and 3 (10 + 3 → 10); the 20 of p2020 would
    give Y = 25.  Nothing is offered, so the solve has no investment set at all, and it solves."""
    units = [_offer("never", 4.0, "previous_seam"),
             _offer("never_lead", 4.0, "previous_seam", construction_lead_time=5.0),
             _offer("never_map", dict(zip(PERIODS, (20.0, 4.0, 3.0))), "previous_seam", construction_lead_time=5.0)]
    (step,), log = _run(tmp_path_factory, "eol_never", solve_values(invest=PERIODS[:2]), units)
    assert log.names("W-0522") == ["never", "never_lead", "never_map"]
    assert step.flex_data.ed_invest_set is None and step.flex_data.ed_invest_commission is None
    assert "v_invest_p" not in build(step.flex_data)._vars


# ---------------------------------------------------------------------------
# Period maps and a construction lead time: every map is read at the period the plant comes online in

#: A plant decided in p2020 with a lead time of 5 years is online in p2025, decided in p2025 in p2030.
LIFE_MAP = dict(zip(PERIODS, (3.0, 20.0, 25.0)))
MAPS = {"invest_cost": dict(zip(PERIODS, (2000.0, 1000.0, 1500.0))),
        "payback_time": dict(zip(PERIODS, (10.0, 4.0, 8.0)))}


@pytest.fixture(scope="module")
def maps(tmp_path_factory):
    """No unit of this model has an end_of_life_method: closest_seam is the default of the database here, and that of the
    engine in the model above, where other units have a method."""
    def lead(name: str, **parameters):
        return _offer(name, **{"construction_lead_time": 5.0, "discount_rate": 0.05, **parameters})

    units = [lead("life_no_payback", life=LIFE_MAP, fixed_cost=10.0),
             lead("life_payback_copy", life=LIFE_MAP, fixed_cost=10.0, payback_time=LIFE_MAP),
             lead("every_map", life=dict(zip(PERIODS, (3.0, 7.0, 30.0))), fixed_cost=11.0, **MAPS),
             lead("cost_online", life=20.0, invest_cost=dict(zip(PERIODS, (0.0, 1000.0, 1000.0)))),
             lead("no_cost_online", life=20.0, invest_cost=dict(zip(PERIODS, (1000.0, 0.0, 0.0))))]
    (step,), log = _run(tmp_path_factory, "eol_maps", solve_values(invest=PERIODS[:2]), units, {NO_COST_ID: "{}"})
    return step, log


def _price(step, entity: str) -> dict[str, float]:
    """``{decision period: a_cap − a_salv}``: the price per year in service of ``entity``'s investment cohorts."""
    rows = step.flex_data.cohort.filter((pl.col("e").cast(pl.Utf8) == entity) & (pl.col("kind") == "invest"))
    return {str(r["d_build"]): r["a_cap"] - r["a_salv"] for r in rows.iter_rows(named=True)}


def _annuity(cost: float, n: float) -> float:
    """CUR/MW/a of ``cost`` CUR/kW over ``n`` years at 5 %, paid at the start of each year (discount_offset_investment
    0)."""
    return cost * 1000.0 * 0.05 / (1.0 - 1.05 ** -n) / 1.05


def test_lead_time_investment_takes_the_lifetime_of_its_online_period(maps) -> None:
    """Lifetimes 3 / 20 / 25.  Decided in p2020 (y_on 5): Y = 5 + 20 = 25, past the horizon: in service in p2025 and p2030
    (15 years); the 3 of the decision period would give 8 → 10, p2025 only.  Decided in p2025 (y_on 10): Y = 35, p2030
    (10 years).  Without payback_time the annuity is over the same 20 and 25 years: 1000 · 1000 · 0.0802426 / 1.05 =
    76 421.51 and 1000 · 1000 · 0.0709525 / 1.05 = 67 573.77 CUR/MW/a, paid in each year in service."""
    step, _ = maps
    assert in_service(step, "life_no_payback") == {"p2020": ["p2025", "p2030"], "p2025": ["p2030"]}
    assert _at_decision(step, "ed_lifetime_fixed_cost", "life_no_payback") == pytest.approx(
        {"p2020": 10.0 * 1000.0 * 15.0, "p2025": 10.0 * 1000.0 * 10.0}, rel=1e-12)
    price = _price(step, "life_no_payback")
    assert price == pytest.approx({"p2020": 76_421.51, "p2025": 67_573.77}, rel=1e-7)
    assert _at_decision(step, "ed_entity_annual_discounted", "life_no_payback") == pytest.approx(
        {"p2020": 15.0 * price["p2020"], "p2025": 10.0 * price["p2025"]}, rel=1e-12)


def test_payback_time_copy_of_the_lifetime_is_the_empty_payback_time(maps) -> None:
    """A payback_time equal to lifetime_technical, as a database migrated by an earlier development build of v81 holds it,
    is the same part of the LP as an empty payback_time: both are read at the period the capacity comes online in."""
    step, _ = maps
    assert_same_part(step, "life_no_payback", "life_payback_copy")
    assert _price(step, "life_payback_copy") == pytest.approx(_price(step, "life_no_payback"), rel=1e-12)


def test_lead_time_investment_reads_every_period_map_at_its_online_period(maps) -> None:
    """invest_cost 2000 / 1000 / 1500 CUR/kW, payback_time 10 / 4 / 8, lifetime_technical 3 / 7 / 30, fixed_cost 11.

    * Decided in p2020 (y_on 5), all of p2025: annuity 1000 · 1000 · 0.05 / (1 − 1.05^-4) / 1.05 = 268 582.70 CUR/MW/a for
      4 years.  Y = 5 + 7 = 12 → 10: in service in p2025, 5 years.  The level price over the life of 7 years is
      268 582.70 · 4 / 7 = 153 475.83 CUR/MW for each year in service: 767 379.14 in all.
    * Decided in p2025 (y_on 10), all of p2030: annuity 1500 · 1000 · 0.05 / (1 − 1.05^-8) / 1.05 = 221 031.16 for 8 years,
      Y = 40: 10 years in the model at the price 221 031.16 · 8 / 30 = 58 941.64: 589 416.43."""
    step, _ = maps
    fd = step.flex_data
    price = {"p2020": _annuity(1000.0, 4.0) * 4.0 / 7.0, "p2025": _annuity(1500.0, 8.0) * 8.0 / 30.0}
    assert price == pytest.approx({"p2020": 153_475.83, "p2025": 58_941.64}, abs=0.01)
    assert _price(step, "every_map") == pytest.approx(price, rel=1e-12)
    total = {"p2020": 5.0 * price["p2020"], "p2025": 10.0 * price["p2025"]}
    assert total == pytest.approx({"p2020": 767_379.14, "p2025": 589_416.43}, abs=0.01)
    for table in ("ed_entity_annual_discounted", "ed_entity_annual_discounted_run"):
        assert _at_decision(step, table, "every_map") == pytest.approx(total, rel=1e-12)
    lines = utf8(fd.edl_invest_lines_run).filter(pl.col("e") == "every_map").select("line", "d", "d_report", "value")
    assert {row[:3]: row[3] for row in lines.iter_rows()} == pytest.approx(     # reported where the operation starts
        {("investment", "p2020", "p2025"): total["p2020"], ("investment", "p2025", "p2030"): total["p2025"]}, rel=1e-12)
    cohorts = fd.cohort.filter((pl.col("kind") == "invest") & (pl.col("e").cast(pl.Utf8) == "every_map")).select(
        pl.col("d_build", "d_on").cast(pl.Utf8), "y_on", "y_life", "y_eol")
    assert sorted(cohorts.iter_rows()) == [
        ("p2020", "p2025", 5.0, 7.0, 10.0), ("p2025", "p2030", 10.0, 30.0, 20.0)]
    assert in_service(step, "every_map") == {"p2020": ["p2025"], "p2025": ["p2030"]}
    assert _at_decision(step, "ed_lifetime_fixed_cost", "every_map") == pytest.approx(
        {"p2020": 11.0 * 1000.0 * 5.0, "p2025": 11.0 * 1000.0 * 10.0}, rel=1e-12)


def test_zero_cost_notice_reads_the_cost_of_the_online_period(maps) -> None:
    """After the upgrade that offers investments without a cost: an invest_cost of 0 only in the decision period p2020 is
    a cost (the plant is online in p2025), one of 0 from p2025 on is none, and the notice names its decisions."""
    (line,) = _notices(maps[1], NO_COST_ID)
    assert "Investment without invest_cost (entity, periods): no_cost_online (p2020, p2025)." in line
    assert "Affected entities: no_cost_online." in line


# ---------------------------------------------------------------------------
# The notice of an upgraded database: the entities whose end of life the default moves

def test_notice_names_each_entity_whose_end_of_life_moves_once(tmp_path_factory) -> None:
    """The chain life_a (p2020, invests) | life_b (p2025, p2030); the marker names every unit but one.  Lifetime 12: Y = 12
    → 10 instead of 20, for the existing cohort, named when the run places it, and for the decision of p2020, named by the
    solve that offers it.  Not named: a tie (7.5 → 10, as next_seam), an end of life past the horizon (23), an explicit
    method, reinvest_automatic (renewed, no end of life), no existing capacity, a unit that the marker does not name."""
    moves = {"lifetime_technical": 12.0}
    units = [_unit("moves_existing", existing=110.0, **moves), _offer("moves_invested", 12.0),
             _unit("quiet_tie", existing=120.0, lifetime_technical=7.5), _offer("quiet_past", 23.0),
             _unit("quiet_explicit", existing=130.0, end_of_life_method="closest_seam", **moves),
             _offer("quiet_explicit_invested", 12.0, "closest_seam"),
             _unit("quiet_automatic", existing=140.0, **moves | {"lifetime_method": "reinvest_automatic"}),
             _unit("quiet_nothing_there", **moves), _unit("unknown", existing=150.0, **moves)]
    names = [entities[0][1] for entities, _ in units if entities[0][1] != "unknown"]
    chain = (solve_values("life_a", ["p2020"], [5.0], invest=["p2020"])
             + solve_values("life_b", ["p2025", "p2030"], [5.0, 10.0]))
    marker = '{"since": 81, "entities": ["%s"]}' % '", "'.join(names)
    _steps, log = _run(tmp_path_factory, "eol_notice", chain, units, {NOTICE_ID: marker})
    existing, invested = _notices(log, NOTICE_ID)
    assert "Affected entities: moves_existing." in existing
    assert ("moves_existing (existing): end of life at year 12 of the run, out of service from p2030 (next_seam: in "
            "service to the end of the horizon).") in existing
    assert "Affected entities: moves_invested." in invested
    assert ("moves_invested (decided in p2020): end of life at year 12 of the run, out of service from p2030 "
            "(next_seam: in service to the end of the horizon).") in invested


def test_no_notice_in_a_database_that_was_not_upgraded(constants) -> None:
    """The constant lifetimes hold ends of life that the default moves, and no marker."""
    assert _notices(constants[1], NOTICE_ID) == []
