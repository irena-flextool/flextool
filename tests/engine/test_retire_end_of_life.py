"""Existing capacity reaches its end of life inside the horizon; retiring part of it before then.

Fixture ``tests.json`` (built from JSON) with the alternatives of ``test_chain_costs``: coal_plant has 500 MW
existing (one unit of 500 MW), fixed_cost 100 CUR/kW/yr, discount_rate 0.05; four periods p2020 … p2035 of 5
years each, so the run years are Y = 0, 5, 10, 15 and the horizon ends at 20.  SINGLE solves all four periods at
once, CHAIN (``invest_solveSequence_5weeks``) solves y2020 … y2035, each its own period and the next one.

End of life (``reinvest_choice`` / ``no_reinvestment``): the run year of the run's first period plus
``lifetime_technical``, one value per entity, in every solve of the run.  Lifetime 15: EOL = 0 + 15 = 15, so the
existing 500 MW operate in p2020, p2025, p2030 (Y < 15) and are gone in p2035 (Y = 15 ≥ 15).

The runs are shared: :func:`kept` (the plant ends, nothing retires), :func:`retired` (100 MW of it retire in p2025; every
parameter a constant), :func:`retired_maps` (the same with period maps, beside a plant whose fixed cost rises) and
:func:`plants` (one solve in which each case is a plant of its own beside coal_plant).
"""
from __future__ import annotations

import copy

import polars as pl
import pytest

from flextool.engine.preprocess.params._cohorts import in_service
from tests.db_utils import b64_map
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import (
    FLEXTOOL_ROOT, RunCache, b64, beside_coal_plant, build, make_db, run, uc, unitsize, utf8, without_realization,
)
from tests.engine.test_chain_costs import (
    F_OPS,
    FIXED,
    MEGA,
    PERIODS,
    Solved,
    _assert_same_results,
    _no_battery_invest,
    _solve,
    _solve_case,
    _solves,
)
from tests.engine.test_user_constraint_capacity_terms import CHAIN, PLANT, SINGLE

FAN = FLEXTOOL_ROOT / "tests" / "fixtures" / "stoch_two_period_invest.json"
_RUNS = RunCache()
KINDS = {"single": _no_battery_invest(SINGLE), "chain": _no_battery_invest(CHAIN)}


def _ed(param, entity: str = PLANT) -> dict[str, float]:
    frame = utf8(param.frame).filter(pl.col("e") == entity)
    return dict(zip(frame["d"].to_list(), frame["value"].to_list()))


def _lifetime(method: str, lifetime: float, entity: str = PLANT) -> list:
    return [["unit", entity, "lifetime_technical", b64(lifetime, "float")],
            ["unit", entity, "lifetime_method", b64(method, "str")]]


NOTICE_ID = "retirement_of_existing_capacity_only"
NOTICE_MARKER = f"flextool_behaviour_change:{NOTICE_ID}"
NO_INVEST = [["unit", PLANT, "invest_method", b64("not_allowed", "str")]]


# ---------------------------------------------------------------------------
# End of life counted from the start of the run
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def kept(tmp_path_factory) -> dict[str, Solved]:
    """reinvest_choice, lifetime 15, no retirement option in the model; the database has the marker of the notice."""
    values = _lifetime("reinvest_choice", 15.0) + NO_INVEST
    return {kind: _solve_case(tmp_path_factory, f"eol_{kind}", values, chain, marker=True, notice=NOTICE_ID,
                              keep_solutions=True)
            for kind, chain in KINDS.items()}


@pytest.mark.solver
def test_existing_capacity_ends_in_the_same_period_in_a_chain(kept) -> None:
    """reinvest_choice, lifetime 15: the pre-existing capacity is 500 MW in p2020 … p2030 and 0 in p2035 in the
    single solve and in every solve of the chain (before: a later solve of the chain counted the lifetime from
    its own first period, so y2030 and y2035 kept 500 MW in p2035)."""
    want = {"p2020": 500.0, "p2025": 500.0, "p2030": 500.0, "p2035": 0.0}
    assert [len(kept[kind].steps) for kind in KINDS] == [1, 4]
    for kind, solved in kept.items():
        for name, step in solved.steps.items():
            got = _ed(step.flex_data.p_entity_pre_existing)
            assert got and got == {d: want[d] for d in got}, (kind, name)
            capacity = _ed(step.flex_data.p_entity_all_existing)
            assert capacity and capacity == {d: want[d] for d in capacity}, (kind, name)


@pytest.mark.solver
def test_chain_reports_fixed_cost_of_existing_capacity_until_its_end_of_life(kept) -> None:
    """The reported fixed cost of the existing 500 MW: 500 · 1e5 · F_ops(d) in p2020 … p2030, nothing in p2035;
    the chain reports what the single solve reports (before: the chain charged it in p2035 too)."""
    single, chain = kept["single"].costs(), kept["chain"].costs()
    _assert_same_results(chain, single)
    discounted = chain["cost_unit_discounted__d"]
    for d in PERIODS:
        rows = discounted[(discounted["period"] == d) & (discounted["unit"] == PLANT)]
        fixed = rows["fixed cost pre-existing"].sum() if len(rows) else 0.0
        want = 0.0 if d == "p2035" else 500.0 * FIXED * F_OPS[d]
        assert fixed * MEGA == pytest.approx(want, rel=1e-7, abs=1e-6), d


@pytest.mark.solver
@pytest.mark.parametrize("chain", [["init", "base", "stoch"], ["init", "base", "stoch", "recourse"]],
                         ids=["none", "recourse"])
def test_fan_in_the_first_period_counts_the_end_of_life_once(tmp_path_factory, chain) -> None:
    """``stoch_two_period_invest``: the fan (high, low) opens in the run's first period p2035 (year 0); p2040
    starts at year 1.  wind (existing 100 MW) with reinvest_choice and lifetime 1 ends at year 0 + 1 = 1, so it
    has 100 MW in p2035 and its branches and nothing in p2040 and its branches, as in the deterministic twin
    (before: the end of life was summed over the two branch periods of p2035, year 2, and wind ran in p2040)."""
    values = _lifetime("reinvest_choice", 1.0, "wind")
    url, scen = make_db(tmp_path_factory, alt=f"eol_fan_{len(chain)}", values=values, base_chain=chain,
                        fixture_json=FAN)
    step = list(without_realization(run(tmp_path_factory, url, scen)).values())[-1]
    pre = _ed(step.flex_data.p_entity_pre_existing, "wind")
    capacity = _ed(step.flex_data.p_entity_all_existing, "wind")
    for d in ("p2035_high", "p2035_low", "p2040_high", "p2040_low"):
        want = 100.0 if d.startswith("p2035") else 0.0
        assert pre[d] == want, d
        assert capacity[d] == want, d
    flow = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "wind")
    assert flow.filter(pl.col("d").str.starts_with("p2040"))["value"].abs().max() == pytest.approx(0.0, abs=1e-9)
    assert flow.filter(pl.col("d").str.starts_with("p2035"))["value"].max() > 0.0


# ---------------------------------------------------------------------------
# Retiring existing capacity before its end of life
# ---------------------------------------------------------------------------
#
# coal_plant retires exactly 100 MW (retire_min_period = retire_max_period = 100 in p2025, 0 elsewhere,
# invest_method retire_period, net_salvage_value 200 so that it has a retirement option).  The retirement removes
# the 100 MW from p2025 until the end of life of the existing capacity; there the whole 500 MW are gone.

SALVAGE = 200.0


def _pins(period: str, mw: float) -> list:
    return b64_map({d: (mw if d == period else 0.0) for d in PERIODS})


def _retire(mw: float = 100.0, period: str = "p2025", *, pinned: bool = True, entity: str = PLANT,
            cls: str = "unit", salvage: float = SALVAGE) -> list:
    low = _pins(period, mw) if pinned else b64_map(dict.fromkeys(PERIODS, 0.0))
    return [[cls, entity, "invest_method", b64("retire_period", "str")],
            [cls, entity, "retire_min_period", low],
            [cls, entity, "retire_max_period", _pins(period, mw)],
            [cls, entity, "net_salvage_value", b64(salvage, "float")]]


def _divest_mw(step, entity: str = PLANT, var: str = "v_divest_p", col: str = "p") -> dict[str, float]:
    from tests.engine._unit_db import unitsize
    if col == "n":
        sizes = utf8(step.flex_data.p_state_unitsize.frame)
        size = float(sizes.filter(pl.col(sizes.columns[0]) == entity)["value"][0])
    else:
        size = unitsize(step, entity)
    if var not in step.solution._vars:
        return {}
    frame = utf8(step.solution.value(var)).filter(pl.col(col) == entity)
    return {d: v * size for d, v in zip(frame["d"].to_list(), frame["value"].to_list())}


def _divest_columns(terms: dict[str, float], entity: str = PLANT, var: str = "v_divest_p") -> list[str]:
    return sorted(c for c in terms if c.startswith(f"{var}[{entity},"))


def _rows_by_period(pb, family: str, entity: str = PLANT) -> dict[str, list[tuple[dict, tuple]]]:
    from tests.engine._lp_rows import row_bounds, row_terms
    terms, bounds = row_terms(pb, family, entity), row_bounds(pb, family, entity)
    out: dict[str, list] = {}
    for name, t in terms.items():
        period = next(d for d in PERIODS if f",{d}," in name or name.endswith(f",{d}]"))
        out.setdefault(period, []).append((t, bounds[name]))
    return out


def _plant(name: str, existing, *, lifetime: float = 30.0, method: str = "reinvest_automatic") -> list:
    """The values of a plant like coal_plant under *name*, with *existing* MW (a constant or a period map)."""
    return [["unit", name, "existing", b64_map(existing) if isinstance(existing, dict) else b64(existing, "float")],
            ["unit", name, "fixed_cost", b64(100.0, "float")], ["unit", name, "discount_rate", b64(0.05, "float")],
            ["unit", name, "invest_cost", b64(400.0, "float")], *_lifetime(method, lifetime, name)]


#: ``existing`` of the plant *idle*: it falls inside the horizon.
FALLING = {"p2020": 500.0, "p2025": 500.0, "p2030": 200.0, "p2035": 200.0}
#: The plant *fresh*, without existing capacity, may build and retire.
FRESH = [*_plant("fresh", 0.0), ["unit", "fresh", "invest_method", b64("invest_retire_no_limit", "str")],
         ["unit", "fresh", "net_salvage_value", b64(SALVAGE, "float")]]
PLANTS, PLANT_VALUES = beside_coal_plant(["ended", "idle", "scrapped", "fresh"])
PLANT_VALUES += (
    _lifetime("reinvest_choice", 15.0) + _retire() + uc(PLANT, 0.3)
    + _plant("ended", 500.0, lifetime=10.0, method="no_reinvestment") + _retire(entity="ended")
    + _plant("idle", FALLING) + _retire(400.0, pinned=False, entity="idle")
    + [["unit", "idle", "availability", b64(0.0, "float")]]
    + _plant("scrapped", 500.0) + _retire(500.0, "p2020", entity="scrapped")
    + FRESH)


@pytest.fixture(scope="module")
def plants(tmp_path_factory):
    """One solve of the four periods; its cases do not touch each other: a retirement is fixed by its plant's own data (or,
    *idle*, by its own capacity), and the asserts read each plant's own rows and costs."""
    with capture_coded() as log:
        solved = _solve_case(tmp_path_factory, "ret_plants", PLANT_VALUES, KINDS["single"], entities=PLANTS, keep_solutions=True)
    (step,) = solved.steps.values()
    return step, build(step.flex_data), solved.costs(), log


@pytest.mark.solver
def test_retirement_counts_until_the_end_of_life(plants) -> None:
    """reinvest_choice, lifetime 15 (EOL year 15 = p2035), 100 MW retired in p2025, with linear unit commitment.
    The capacity in service is 500 / 400 / 400 / 0 MW in p2020 … p2035 (before: −100 MW in p2035, infeasible):
    the retirement options are p2020, p2025 and p2030 (p2035 has no existing capacity left); every maxFlow and
    maxOnline row of p2030 carries the p2025 retirement, no row of p2035 carries one, and p2035's capacity is 0;
    maxRetired_existing_p caps the retired capacity at the 500 MW in p2025 and p2030 (and p2020)."""
    step, pb, _, _ = plants
    retired = _divest_mw(step)
    assert sorted(retired) == ["p2020", "p2025", "p2030"]
    assert retired["p2025"] == pytest.approx(100.0, abs=1e-6)
    assert retired["p2020"] == pytest.approx(0.0, abs=1e-6) and retired["p2030"] == pytest.approx(0.0, abs=1e-6)
    size = unitsize(step, PLANT)
    for family in ("maxFlow", "maxOnline_linear"):
        rows = _rows_by_period(pb, family)
        assert rows["p2030"] and rows["p2035"], family
        for terms, _ in rows["p2030"]:
            assert _divest_columns(terms) == [f"v_divest_p[{PLANT},p2020]", f"v_divest_p[{PLANT},p2025]",
                                              f"v_divest_p[{PLANT},p2030]"], family
        for terms, (_, upper) in rows["p2035"]:
            assert _divest_columns(terms) == [], family
            assert upper == pytest.approx(0.0, abs=1e-9), family
    capped = _rows_by_period(pb, "maxRetired_existing_p")
    assert sorted(capped) == ["p2020", "p2025", "p2030"]
    for period, ((terms, (_, upper)),) in capped.items():
        assert upper == pytest.approx(500.0, rel=1e-12), period
        assert all(v == pytest.approx(size, rel=1e-12) for v in terms.values()), period


@pytest.mark.solver
def test_no_reinvestment_lifetime_ends_the_retirement(plants) -> None:
    """no_reinvestment, lifetime 10 (EOL year 10 = p2030): 100 MW retired in p2025 leave 400 MW in p2025 and nothing
    from p2030 on; p2030 and p2035 are no retirement options of it (before: infeasible)."""
    step, pb, _, _ = plants
    retired = _divest_mw(step, "ended")
    assert sorted(retired) == ["p2020", "p2025"]
    assert retired["p2025"] == pytest.approx(100.0, abs=1e-6)
    rows = _rows_by_period(pb, "maxFlow", "ended")
    for period in ("p2030", "p2035"):
        assert rows[period]
        for terms, (_, upper) in rows[period]:
            assert _divest_columns(terms, "ended") == [] and upper == pytest.approx(0.0, abs=1e-9), period
    assert rows["p2025"] and all(_divest_columns(t, "ended") == ["v_divest_p[ended,p2020]", "v_divest_p[ended,p2025]"]
                                 for t, _ in rows["p2025"])


@pytest.mark.solver
def test_retired_capacity_stays_within_the_existing_capacity(plants, tmp_path_factory) -> None:
    """reinvest_automatic, ``existing`` 500 / 500 / 200 / 200 MW, up to 400 MW retirable in p2025, availability
    0 (the plant never runs, so retiring it only earns the salvage value and saves fixed cost: the solve retires
    as much as it may).  The retirement counts in p2025 … p2035, so maxRetired_existing_p caps it at the smallest
    existing capacity there, 200 MW (the p2030 and p2035 rows bind); the solve retires exactly 200 MW (before:
    no such row, and with availability 0 no capacity row held the retirement back).  The same for coal_plant in a model where
    nothing else retires: no lifetime ends there, and capacity given per period has no salvage value, so the fixed cost alone
    pays for the retirement."""
    values = _retire(400.0, pinned=False) + [["unit", PLANT, "existing", b64_map(FALLING)],
                                             ["unit", PLANT, "availability", b64(0.0, "float")]]
    (alone,) = _RUNS.get(tmp_path_factory, alt="ret_limit", values=values, base_chain=KINDS["single"])[0].values()
    assert alone.optimal
    assert set(utf8(alone.flex_data.cohort)["method"].to_list()) == {"reinvest_automatic"}
    for step, pb, plant in ((plants[0], plants[1], "idle"), (alone, build(alone.flex_data), PLANT)):
        assert _divest_mw(step, plant)["p2025"] == pytest.approx(200.0, rel=1e-9), plant
        capped = _rows_by_period(pb, "maxRetired_existing_p", plant)
        assert {d: rows[0][1][1] for d, rows in capped.items()} == pytest.approx(FALLING, rel=1e-12), plant


@pytest.mark.solver
def test_entity_without_existing_capacity_has_no_retirement(plants, tmp_path_factory) -> None:
    """*fresh*, existing 0, may invest and retire (invest_retire_no_limit, reinvest_automatic): it has no retirement of
    existing capacity, but the capacity it builds can be retired, so no warning names it: beside plants that retire
    existing capacity, and in a chain where nothing does.  There coal_plant with existing 0 and retire_no_limit (no
    investment) has nothing to retire: no retirement variable at all in any solve, and one warning in the run, not one per
    solve."""
    step, _, _, log = plants
    assert utf8(step.solution.value("v_invest_p")).filter(pl.col("p") == "fresh").height == len(PERIODS)
    fd = step.flex_data
    assert "fresh" not in utf8(fd.pd_divest_set)["p"].to_list() and "fresh" not in utf8(in_service(fd).retired_p)["p"].to_list()
    assert utf8(fd.cd_divest_built).filter(pl.col("e") == "fresh").height > 0
    assert log.names("W-0584") == []

    entities, values = beside_coal_plant(["fresh"])
    values += [["unit", PLANT, "existing", b64(0.0, "float")],
               ["unit", PLANT, "invest_method", b64("retire_no_limit", "str")],
               ["unit", PLANT, "net_salvage_value", b64(SALVAGE, "float")], *FRESH]
    url, scen = make_db(tmp_path_factory, alt="ret_nothing", values=values, entities=entities, base_chain=KINDS["chain"])
    with capture_coded() as log:
        steps = run(tmp_path_factory, url, scen)
    assert len(steps) == 4
    for name, step in steps.items():
        assert step.optimal, name
        assert "v_divest_p" not in step.solution._vars, name
        fd = step.flex_data
        assert fd.pd_divest_set is None or fd.pd_divest_set.height == 0, name
        assert set(utf8(fd.cd_divest_built)["e"].to_list()) == {"fresh"}, name
    assert log.lines("W-0584") == ["Warning: retirement option without existing capacity or an investment option "
                                   f"('{PLANT}') [W-0584]"]


def test_minimum_retirements_that_cannot_be_met_are_an_error(tmp_path_factory) -> None:
    """One error with the reason of each plant (before, for *late*: an infeasible LP)::

        late     reinvest_choice, lifetime 15: 100 MW must retire in p2035, but the existing capacity has ended there (year 15)
        large    600 MW must retire in p2025 of the existing 500 MW
        falling  ``existing`` 500 / 500 / 200 / 200 MW, retire_total with retire_min_total 300 MW: a retirement in any period
                 counts until the end of the horizon, so at most min(…, 200, 200) = 200 MW can be retired (the largest
                 existing capacity, 500 MW, is not the limit)

    coal_plant, which may retire 100 of its 500 MW, is not named."""
    from flextool.engine.input._solve_state import FlexToolConfigError
    entities, values = beside_coal_plant(["late", "large", "falling"])
    values += (_retire() + _plant("late", 500.0, lifetime=15.0, method="reinvest_choice") + _retire(period="p2035", entity="late")
               + _plant("large", 500.0) + _retire(600.0, entity="large")
               + _plant("falling", FALLING) + [["unit", "falling", "invest_method", b64("retire_total", "str")],
                                               ["unit", "falling", "retire_min_total", b64(300.0, "float")],
                                               ["unit", "falling", "retire_max_total", b64(1000.0, "float")],
                                               ["unit", "falling", "net_salvage_value", b64(SALVAGE, "float")]])
    with pytest.raises(FlexToolConfigError) as err:
        _RUNS.get(tmp_path_factory, alt="ret_err", values=values, entities=entities, base_chain=KINDS["single"])
    head, _, reasons = str(err.value).partition(": ")
    assert head == "Minimum retirement cannot be met"
    assert PLANT not in reasons
    late, large, falling = (reasons[reasons.index(f"{name} must"):] for name in ("late", "large", "falling"))
    assert late.startswith("late must retire at least 100 (retire_min_period) in p2035, but it has no capacity there")
    assert "its existing capacity ends at year 15 of the run (lifetime_technical); gone from period p2035" in late
    assert large.startswith("large must have retired at least 600 (retire_min_period of this and earlier periods) by p2025, "
                            "more than its existing capacity there (500)")
    assert falling.startswith("falling must retire at least 300 (retire_min_total) in this solve, more than its existing "
                              "capacity allows (at most 200, retiring in p2020)")


@pytest.mark.solver
def test_group_minimum_retirement_above_the_members_existing_capacity_is_an_error(plants) -> None:
    """A group retirement minimum (the group's ``retire_min_total``, set directly on the solve's data) of 600 MW
    over coal_plant's 500 MW existing capacity: building the LP raises an error naming the group."""
    from polar_high import Param

    from flextool.engine.input._solve_state import FlexToolConfigError
    fd = copy.copy(plants[0].flex_data)
    e_dtype = fd.p_entity_pre_existing.frame.schema["e"]
    fd.group_entity = pl.DataFrame({"g": ["retire_grp"], "e": [PLANT]}).with_columns(pl.col("e").cast(e_dtype))
    fd.p_group_retire_min_total = Param(("g",), pl.DataFrame({"g": ["retire_grp"], "value": [600.0]}))
    with pytest.raises(FlexToolConfigError) as err:
        build(fd)
    assert "group retire_grp" in str(err.value) and "500" in str(err.value)


@pytest.mark.solver
def test_storage_retirement_counts_until_the_end_of_life(tmp_path_factory) -> None:
    """The battery storage (existing 50 MWh) with reinvest_choice, lifetime 15, retires 10 MWh in p2025: feasible;
    the state capacity rows of p2030 carry the p2025 retirement, those of p2035 none (capacity 0 there, the
    existing storage has ended), and maxRetired_existing_n caps the retired storage at 50 MWh."""
    values = _lifetime("reinvest_choice", 15.0, "battery") + _retire(10.0, entity="battery", cls="storage")
    values = [[("storage" if v[1] == "battery" else v[0]), *v[1:]] for v in values]
    (step,) = _RUNS.get(tmp_path_factory, alt="ret_storage", values=values, base_chain=KINDS["single"])[0].values()
    assert step.optimal
    retired = _divest_mw(step, "battery", "v_divest_n", "n")
    assert sorted(retired) == ["p2020", "p2025", "p2030"]
    assert retired["p2025"] == pytest.approx(10.0, abs=1e-6)
    pb = build(step.flex_data)
    rows = _rows_by_period(pb, "maxState", "battery")
    assert rows["p2030"] and rows["p2035"]
    for terms, _ in rows["p2030"]:
        assert _divest_columns(terms, "battery", "v_divest_n") == [
            "v_divest_n[battery,p2020]", "v_divest_n[battery,p2025]", "v_divest_n[battery,p2030]"]
    for terms, (_, upper) in rows["p2035"]:
        assert _divest_columns(terms, "battery", "v_divest_n") == [] and upper == pytest.approx(0.0, abs=1e-9)
    capped = _rows_by_period(pb, "maxRetired_existing_n", "battery")
    assert sorted(capped) == ["p2020", "p2025", "p2030"]
    assert all(rows[0][1][1] == pytest.approx(50.0, rel=1e-12) for rows in capped.values())


# ---------------------------------------------------------------------------
# Chains of solves carry the retirements per decision period
# ---------------------------------------------------------------------------


def _in_service(step, entity: str = PLANT) -> dict[str, float]:
    """Capacity in service per period of ``step``: its existing capacity (with the retirements of earlier solves
    still counting) minus its own retirements still counting (``_cohorts.in_service``)."""
    fd = step.flex_data
    capacity = dict(_ed(fd.p_entity_all_existing, entity))
    retired_p = in_service(fd).retired_p
    if retired_p.height > 0:
        retired = _divest_mw(step, entity)
        for d_r, d in utf8(retired_p).filter(pl.col("p") == entity).select("d_divest", "d").iter_rows():
            capacity[d] = capacity.get(d, 0.0) - retired.get(d_r, 0.0)
    return capacity


RETIRED = _lifetime("reinvest_choice", 15.0) + _retire()


@pytest.fixture(scope="module")
def retired(tmp_path_factory) -> dict[str, tuple[Solved, list[str]]]:
    """reinvest_choice, lifetime 15, 100 MW retired in p2025, no lead time, payback time, ramp or online variable: as one
    solve, as the chain y2020 … y2035, and *nested*, an investment solve that decides for all periods over a dispatch
    solve.  Per kind the solves and the lines of W-0584.  The database of the chain has the marker of the notice."""
    nested = (RETIRED + _solves(["cc_invest", "cc_dispatch"])
              + _solve("cc_invest", PERIODS, invest_periods=PERIODS, realized_invest_periods=PERIODS)
              + _solve("cc_dispatch", PERIODS, realized_periods=PERIODS))
    out = {}
    for kind, values, chain, entities in (
            ("single", RETIRED, KINDS["single"], None), ("chain", RETIRED, KINDS["chain"], None),
            ("nested", nested, KINDS["chain"], [["solve", "cc_invest", None], ["solve", "cc_dispatch", None]])):
        with capture_coded() as log:
            solved = _solve_case(tmp_path_factory, f"ret_{kind}", values, chain, entities=entities,
                                 marker=kind == "chain", notice=NOTICE_ID, keep_solutions=True)
        out[kind] = (solved, log.lines("W-0584"))
    return out


#: The fixed cost of *rising*, CUR/kW/yr.
RISING = {"p2020": 100.0, "p2025": 100.0, "p2030": 100.0, "p2035": 200.0}


@pytest.fixture(scope="module")
def retired_maps(tmp_path_factory) -> dict[str, Solved]:
    """:func:`retired` with coal_plant's lifetime, payback time (15 years, its lifetime) and fixed cost as period maps of one
    value, beside the plant *rising*: lifetime 30, past the horizon, reinvest_automatic, fixed cost :data:`RISING`, 100 MW
    retired in p2025.  Every lifetime, payback time and fixed cost of a plant is a map in this model."""
    def flat(value: float) -> list:
        return b64_map(dict.fromkeys(PERIODS, value))

    entities, values = beside_coal_plant(["rising"])
    values += (_retire() + [["unit", PLANT, "lifetime_method", b64("reinvest_choice", "str")],
                            ["unit", PLANT, "lifetime_technical", flat(15.0)], ["unit", PLANT, "payback_time", flat(15.0)],
                            ["unit", PLANT, "fixed_cost", flat(100.0)]]
               + [v for v in _plant("rising", 500.0) if v[2] not in ("fixed_cost", "lifetime_technical")]
               + _retire(entity="rising")
               + [["unit", "rising", "lifetime_technical", flat(30.0)], ["unit", "rising", "fixed_cost", b64_map(RISING)]])
    return {kind: _solve_case(tmp_path_factory, f"ret_maps_{kind}", values, chain, entities=entities, keep_solutions=True)
            for kind, chain in KINDS.items()}


@pytest.mark.solver
def test_chain_carries_the_retirement_until_the_end_of_life(retired, retired_maps) -> None:
    """reinvest_choice, lifetime 15, 100 MW retired in p2025, solved as one solve and as the chain y2020 … y2035, the
    lifetime a constant or a period map (the end of life counts from the run's first period in both).
    Capacity in service 500 / 400 / 400 / 0 MW in p2020 … p2035 in every solve that holds the period (before: the
    chain subtracted the 100 MW from every period of the later solves, so y2030 had −100 MW in p2035 and was
    infeasible); y2030 carries the retirement into p2030 (500 − 100) but not into p2035 (the existing capacity has
    ended).  The reported costs of the chain equal the single solve's."""
    want = {"p2020": 500.0, "p2025": 400.0, "p2030": 400.0, "p2035": 0.0}
    #: The periods in which each solve may retire: existing capacity is there, and the retirement is realized or decided.
    offered = {"single": [["p2020", "p2025", "p2030"]], "chain": [["p2020", "p2025"], ["p2025", "p2030"], ["p2030"], []]}
    for shape, solved_of in (("constant", {kind: retired[kind][0] for kind in KINDS}), ("map", retired_maps)):
        for kind, solved in solved_of.items():
            assert [sorted(_divest_mw(step)) for step in solved.steps.values()] == offered[kind], (shape, kind)
            for name, step in solved.steps.items():
                got = _in_service(step)
                assert got and got == pytest.approx({d: want[d] for d in got}, abs=1e-6), (shape, kind, name)
                for d, mw in _divest_mw(step).items():
                    assert mw == pytest.approx(100.0 if d == "p2025" else 0.0, abs=1e-6), (shape, kind, name, d)
        y2030 = solved_of["chain"].steps["y2030_5week"].flex_data
        assert _ed(y2030.p_entity_retired_carried) == pytest.approx({"p2030": 100.0}), shape
        assert _ed(y2030.p_entity_all_existing) == pytest.approx({"p2030": 400.0, "p2035": 0.0}), shape
    _assert_same_results(retired["chain"][0].costs(), retired["single"][0].costs())


@pytest.mark.solver
def test_nested_dispatch_solve_carries_the_retirement(retired) -> None:
    """An investment solve decides the retirement for p2020 … p2035 (realized, no dispatch) and a dispatch solve
    runs on the capacity it hands over: 500 / 400 / 400 / 0 MW (before: the dispatch solve subtracted the 100 MW in
    p2035 too, −100 MW, infeasible); the reported costs equal the single solve's."""
    nested = retired["nested"][0]
    assert _ed(nested.steps["cc_dispatch"].flex_data.p_entity_all_existing) == pytest.approx(
        {"p2020": 500.0, "p2025": 400.0, "p2030": 400.0, "p2035": 0.0})
    _assert_same_results(nested.costs(), retired["single"][0].costs())


@pytest.mark.solver
@pytest.mark.parametrize("chain", [["init", "base", "stoch"], ["init", "base", "stoch", "recourse"]],
                         ids=["none", "recourse"])
def test_fan_retirement_ends_with_the_existing_capacity(tmp_path_factory, chain) -> None:
    """``stoch_two_period_invest``: wind (existing 100 MW, reinvest_choice, lifetime 1: it ends at year 1 = p2040)
    retires exactly 50 MW in p2035.  The retirement counts in the p2035 branch periods only: no maxFlow row of a
    p2040 branch carries a retirement and their capacity is 0 (before: the end of life was year 2, so the
    retirement and 50 MW stayed in p2040)."""
    pins = b64_map({"p2035": 50.0, "p2040": 0.0})
    values = (_lifetime("reinvest_choice", 1.0, "wind")
              + [["unit", "wind", "invest_method", b64("retire_period", "str")],
                 ["unit", "wind", "retire_min_period", pins], ["unit", "wind", "retire_max_period", pins],
                 ["unit", "wind", "net_salvage_value", b64(SALVAGE, "float")]])
    url, scen = make_db(tmp_path_factory, alt=f"ret_fan_{len(chain)}", values=values, base_chain=chain,
                        fixture_json=FAN)
    step = list(without_realization(run(tmp_path_factory, url, scen)).values())[-1]
    assert step.optimal
    active = utf8(in_service(step.flex_data).retired_p).filter(pl.col("p") == "wind")
    assert {"p2035_high", "p2035_low"} <= set(active["d"].to_list())
    assert not [d for d in active["d"].to_list() if d.startswith("p2040")]
    pb = build(step.flex_data)
    from tests.engine._lp_rows import row_bounds, row_terms
    terms, bounds = row_terms(pb, "maxFlow", "wind"), row_bounds(pb, "maxFlow", "wind")
    p2040 = [n for n in terms if ",p2040_" in n]
    assert p2040
    for name in p2040:
        assert _divest_columns(terms[name], "wind") == [] and bounds[name][1] == pytest.approx(0.0, abs=1e-9)
    assert all(_divest_columns(terms[n], "wind") for n in terms if ",p2035_" in n)


# ---------------------------------------------------------------------------
# Costs of a retirement over its window
# ---------------------------------------------------------------------------


@pytest.mark.solver
@pytest.mark.parametrize("shape", ["constant", "map"])
def test_retirement_costs_stop_at_the_end_of_life(retired, retired_maps, shape) -> None:
    """reinvest_choice, lifetime 15 (EOL year 15), 100 MW retired in p2025: the window of the retirement (and of its
    fixed-cost saving) is p2025 and p2030.  The existing capacity's investment is sunk; it holds its salvage value
    200 · 1000 CUR/MW, received at its end of life (year 15, the start of p2035: net_salvage_value of p2035), as a
    level credit over its 15 service years from the run start at its discount_rate 0.05, paid at year starts
    (discount_offset_investment 0).  Retiring a MW in p2025 receives the salvage value at the start of p2025 and
    gives back every credit of its service years.  By hand (``test_chain_costs`` factors, r = 0.04 / offsets 0.5
    and 0)::

        fixed cost reduction (d)     = −100 · 1e5 · F_ops(d) in p2025 and p2030 (the retired MW until the end of
                                       life of the existing plant)
        a_x = 200 000 · 1.05^−15 · 0.05 / (1 − 1.05^−15) / 1.05 = 8 827.10 CUR/MW/yr
        salvage economic (p2025)     = −100 · 200 000 · 1.04^−5                          (the salvage value received)
        salvage end of life (p2035)  = +100 · a_x · (F_inv(p2020) + F_inv(p2025) + F_inv(p2030))  (credits back, at
                                       the existing plant's end of life)
        salvage pre-existing (p2035) = −500 · a_x · (F_inv(p2020) + F_inv(p2025) + F_inv(p2030))  (the credit of
                                       the user's existing 500 MW, an objective constant)
        fixed cost pre-existing (d)  = 500 · 1e5 · F_ops(d) in p2020 … p2030, 0 in p2035

    The retirement's two lines add up to its settlement −100 · (200 000 · 1.04^−5 − a_x · Σ F_inv); the cost tables
    show them in the one *salvage* line.  Annualized: each line divided by its period's investment factor, −100 ·
    1e5 per year in p2025 and p2030.  The chain
    reports what the single solve reports (the chain's p2025 solve gives back the credit of its history period
    p2020 too)."""
    from tests.engine.test_chain_costs import F_INV
    solved_of = {kind: retired[kind][0] for kind in KINDS} if shape == "constant" else retired_maps
    single, chain = (solved_of[kind].costs() for kind in KINDS)
    window = ["p2025", "p2030"]
    credit = SALVAGE * 1000.0 * 1.05 ** -15.0 * 0.05 / (1.0 - 1.05 ** -15.0) / 1.05
    assert credit == pytest.approx(8_827.10, abs=0.01)
    served = sum(F_INV[d] for d in ("p2020", "p2025", "p2030"))
    lines = {("p2025", "salvage"): -100.0 * SALVAGE * 1000.0 * 1.04 ** -5,
             ("p2035", "salvage"): 100.0 * credit * served,
             ("p2035", "salvage pre-existing"): -500.0 * credit * served}
    for discounted in (chain["cost_unit_discounted__d"], single["cost_unit_discounted__d"]):
        for d in PERIODS:
            rows = discounted[(discounted["period"] == d) & (discounted["unit"] == PLANT)]
            mw = 100.0 if d in window else 0.0
            assert rows["fixed cost reduction of divestments"].sum() * MEGA == pytest.approx(
                -mw * FIXED * F_OPS[d], rel=1e-7, abs=1e-6), d
            want = 0.0 if d == "p2035" else 500.0 * FIXED * F_OPS[d]
            assert rows["fixed cost pre-existing"].sum() * MEGA == pytest.approx(want, rel=1e-7, abs=1e-6), d
            assert rows["retirement"].sum() == pytest.approx(0.0, abs=1e-9), d
        for (d, line), amount in lines.items():
            rows = discounted[(discounted["period"] == d) & (discounted["unit"] == PLANT)]
            assert rows[line].sum() * MEGA == pytest.approx(amount, rel=1e-7), (d, line)
    for annualized in (chain["cost_unit_annualized__d"], single["cost_unit_annualized__d"]):
        for d in PERIODS:
            rows = annualized[(annualized["period"] == d) & (annualized["unit"] == PLANT)]
            for line in ("salvage", "salvage pre-existing"):
                want = lines.get((d, line), 0.0) / F_INV[d]
                assert rows[line].sum() * MEGA == pytest.approx(want, rel=1e-7, abs=1e-6), (d, line)
            mw = 100.0 if d in window else 0.0
            assert rows["fixed cost reduction of divestments"].sum() * MEGA == pytest.approx(
                -mw * FIXED, rel=1e-7, abs=1e-6), d


@pytest.mark.solver
def test_retirement_saves_exactly_the_fixed_cost_of_existing_capacity(plants) -> None:
    """Retiring all 500 MW in p2020 (reinvest_automatic): the fixed cost of the existing capacity
    (500 · 1e5 · F_ops(d) over p2020 … p2035) and the retirement's saving cancel exactly, so the reported total of
    the two is 0 (before: the saving used the investment factor, F_inv = 1.04^0.5 · F_ops, a leftover of 2 %)."""
    discounted = plants[2]["cost_unit_discounted__d"]
    unit = discounted[discounted["unit"] == "scrapped"]
    existing = unit["fixed cost pre-existing"].sum()
    assert existing * MEGA == pytest.approx(500.0 * FIXED * sum(F_OPS[d] for d in PERIODS), rel=1e-7)
    # The CSV rounds each figure (M CUR); the two cancel up to that rounding.
    assert (existing + unit["fixed cost reduction of divestments"].sum()) == pytest.approx(0.0, abs=1e-6 * existing)


@pytest.mark.solver
def test_fixed_cost_map_saving_of_a_chain_equals_the_single_solve(retired_maps) -> None:
    """fixed_cost as the period map 100 / 100 / 100 / 200 CUR/kW/yr (reinvest_automatic), 100 MW retired in p2025:
    the saving is each period's own fixed cost, reported in that period, the same in the chain and the single
    solve.  By hand::

        fixed cost reduction (d) = −100 · 1e5 · F_ops(d) in p2025 and p2030, −100 · 2e5 · F_ops(p2035) in p2035
        annualized: −10, −10, −20 M/yr in p2025, p2030, p2035

    The salvage settlement is what each solve charges: the net salvage value S = 200 000 at the start of p2025 less
    the existing plant's level salvage credits given back, a_x = S·1.05^−30·0.05/(1 − 1.05^−30)/1.05 = 2 866.94
    (lifetime 30, past the horizon) a year over the existing plant's periods the solve sees, F_inv(d) =
    Σ_{y=0..4} 1.04^−(Y_d + y): the single solve all four, −100·(S·1.04^−5 − a_x·Σ_d F_inv(d)) = −12.386426 M;
    the chain's y2025 solve its history p2020 and its own p2025, p2030 (its horizon), −13.123464 M.  It is
    reported as *salvage economic* −100·S·1.04^−5 at p2025 and *salvage replaced* +100·a_x·Σ F_inv at the last
    period p2035 (the plant lives past the horizon; a reinvest_automatic plant is replaced at its end of life), in
    the cost tables' *salvage* line."""
    from tests.engine.test_chain_costs import F_INV
    single, chain = (retired_maps[kind].costs() for kind in KINDS)
    stems = ("cost_unit_discounted__d", "cost_unit_annualized__d")
    fixed_columns = ["fixed cost pre-existing", "fixed cost reduction of divestments"]
    chained, once = ({k: of[k].loc[of[k]["unit"] == "rising", ["period", "unit", *fixed_columns]] for k in stems}
                     for of in (chain, single))
    assert all(len(once[k]) == len(PERIODS) for k in stems)
    _assert_same_results(chained, once)
    a_x = SALVAGE * 1000.0 * 1.05 ** -30 * 0.05 / (1.0 - 1.05 ** -30) / 1.05
    assert a_x == pytest.approx(2_866.94, abs=0.01)
    seen = {"single": list(PERIODS), "chain": ["p2020", "p2025", "p2030"]}
    for kind, results in (("chain", chain), ("single", single)):
        settlement = -100.0 * (SALVAGE * 1000.0 * 1.04 ** -5 - a_x * sum(F_INV[d] for d in seen[kind]))
        rows = results["cost_unit_discounted__d"]
        unit = rows[rows["unit"] == "rising"].set_index("period")
        economic = unit.loc["p2025", "salvage"] * MEGA
        back = unit.loc["p2035", "salvage"] * MEGA
        assert economic == pytest.approx(-100.0 * SALVAGE * 1000.0 * 1.04 ** -5, rel=1e-7), kind
        assert economic + back == pytest.approx(settlement, rel=1e-7), kind
    for results in (chain, single):
        discounted = results["cost_unit_discounted__d"]
        for d in PERIODS:
            rows = discounted[(discounted["period"] == d) & (discounted["unit"] == "rising")]
            want = 0.0 if d == "p2020" else -100.0 * RISING[d] * 1000.0 * F_OPS[d]
            assert rows["fixed cost reduction of divestments"].sum() * MEGA == pytest.approx(
                want, rel=1e-7, abs=1e-6), d
        annualized = results["cost_unit_annualized__d"]
        for d in PERIODS:
            rows = annualized[(annualized["period"] == d) & (annualized["unit"] == "rising")]
            want = 0.0 if d == "p2020" else -100.0 * RISING[d] * 1000.0
            assert rows["fixed cost reduction of divestments"].sum() * MEGA == pytest.approx(
                want, rel=1e-7, abs=1e-6), d


def _swap_values(retire_in: tuple[str, ...]) -> list:
    retire_max = b64_map({d: (500.0 if d in retire_in else 0.0) for d in PERIODS})
    return [["unit", PLANT, "invest_method", b64("invest_retire_period", "str")],
            ["unit", PLANT, "invest_max_period", b64(500.0, "float")],
            ["unit", PLANT, "retire_max_period", retire_max],
            ["unit", PLANT, "net_salvage_value", b64(SALVAGE, "float")]]


@pytest.mark.solver
@pytest.mark.parametrize("kind", ["single", "chain"])
def test_retiring_and_rebuilding_identical_capacity_in_the_last_period(tmp_path_factory, kind) -> None:
    """coal_plant may invest and retire up to 500 MW in every period (invest_retire_period; invest_cost 400 CUR/kW,
    lifetime 30, reinvest_automatic; net_salvage_value 200).  A retired MW of the existing capacity receives the
    full net salvage value at the start of its retirement period (its investment is sunk) and gives back the level
    salvage credits a_x it held over the periods before (the existing plant holds its salvage value as a credit over
    its 30 years); a new MW pays its level yearly price (the annuity less the same salvage credit) for the years it
    operates inside the horizon; both save / pay the same fixed cost.  In p2035, the last period (years 15 … 19),
    the swap gains, per MW (the finite-horizon effect: the years after the horizon are unseen)::

        200 · 1000 · 1.04^−15 − a_x · Σ_{y=0..19} 1.04^−y − (A − a_x) · Σ_{y=15..19} 1.04^−y
          = 111 052.90 − 33 150.78 − 24 781.50 · 2.570816 = 14 193.43 CUR
        A = 400 · 1000 · 0.05 / (1 − 1.05^−30) / 1.05 = 24 781.50 (paid at year starts),
        a_x = 200 · 1000 · 1.05^−30 · 0.05 / (1 − 1.05^−30) / 1.05 = 2 866.94 (the salvage value at the end of
        the plant's 30 years, levelled over them; Σ_{y=0..14} a_x · 1.04^−y = 33 150.78)

    Retirement is allowed in p2035 only (an earlier swap can pay too, which would make the twins differ in more than
    the last period).  So the solve builds the 500 MW limit in p2035 and retires what it does not need, 500 MW less
    what the twin without a retirement option builds there, and its objective is the twin's less that many times
    14 193.43."""
    chain = _no_battery_invest(SINGLE if kind == "single" else CHAIN)
    outcomes = []
    for tag, values in (("case", _swap_values(("p2035",))), ("twin", _swap_values(()))):
        url, scen = make_db(tmp_path_factory, alt=f"swap_{tag}_{kind}", values=values, base_chain=chain)
        outcomes.append(run(tmp_path_factory, url, scen))
    case, twin = outcomes
    assert sorted(case) == sorted(twin)
    af = 0.05 / (1.0 - 1.05 ** -30) / 1.05
    a_x = 200.0 * 1000.0 * 1.05 ** -30 * af
    gain = (200.0 * 1000.0 * 1.04 ** -15 - a_x * sum(1.04 ** -y for y in range(15))
            - 400.0 * 1000.0 * af * sum(1.04 ** -y for y in range(15, 20)))
    assert gain == pytest.approx(14_193.43, abs=0.01)
    swapped = 0
    for name, step in case.items():
        assert step.optimal and twin[name].optimal, name
        if "p2035" not in _divest_mw(step):
            assert step.solution.obj == pytest.approx(twin[name].solution.obj, rel=1e-9), name
            continue
        swapped += 1
        built_twin = _divest_mw(twin[name], var="v_invest_p")["p2035"]
        assert 0.0 < built_twin < 500.0, name
        assert _divest_mw(step, var="v_invest_p")["p2035"] == pytest.approx(500.0, abs=1e-6), name
        retired = _divest_mw(step)["p2035"]
        assert retired == pytest.approx(500.0 - built_twin, abs=1e-6), name
        assert step.solution.obj == pytest.approx(twin[name].solution.obj - retired * gain, rel=1e-9), name
    assert swapped >= 1


@pytest.mark.solver
def test_no_warning_for_retirement_periods_past_the_end_of_life(retired) -> None:
    """reinvest_choice, lifetime 15, retirement options in every period, solved as the chain y2020 … y2035: the
    solve y2035 has no existing capacity left (past its end of life), a valid model, so no solve warns about a
    retirement option without existing capacity (before: y2035 warned)."""
    solved, warned = retired["chain"]
    assert len(solved.steps) == 4
    assert warned == []


# ---------------------------------------------------------------------------
# the behaviour-change notice
# ---------------------------------------------------------------------------


@pytest.mark.solver
@pytest.mark.parametrize("model", ["retired", "kept"])
def test_notice_names_the_entities_of_a_chain_once(request, model) -> None:
    """The chain y2020 … y2035 of an upgraded database: one notice, naming coal_plant, also where it only reaches its end of
    life (reinvest_choice without a retirement option: its end of life now counts from the run's start in the later solves)."""
    solved = request.getfixturevalue(model)["chain"]
    (line,) = (solved[0] if model == "retired" else solved).notices
    assert f"Affected entities: {PLANT}." in line and NOTICE_MARKER in line


@pytest.mark.solver
def test_no_retirement_notice(kept, retired) -> None:
    """Nothing is said of a single solve without a retirement (upgraded database), nor of a retirement in a database that is
    not upgraded."""
    assert kept["single"].notices == []
    assert retired["single"][0].notices == []


def test_notice_is_registered_and_written_by_the_upgrade() -> None:
    from flextool.engine._behaviour_changes import BEHAVIOUR_CHANGES
    from flextool.update_flextool.db_migration import v77

    assert NOTICE_ID in BEHAVIOUR_CHANGES
    assert NOTICE_ID in v77._V77_UNCONDITIONAL_MARKERS
