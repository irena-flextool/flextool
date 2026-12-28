"""Construction lead time on the run calendar.

The start of operation of an investment decision (decision year + ``construction_lead_time``) is rounded to a
period start of the whole run, or to the end of the model horizon, by ``construction_lead_time_method``.  A
decision whose capacity would start to operate after the end of its solve or of the model horizon is not
offered, with a warning.

Built from ``tests/fixtures/tests.json`` (coal_plant, periods p2020 … p2035 five years apart, each representing
5 years: the run calendar puts them at 0, 5, 10 and 15 years and the model horizon ends at 20) and
``stoch_two_period_invest.json`` (peaker, p2035 and p2040 of one year each: horizon end 2).  The cases are units of their
own at west, side by side in one model of constants, one of period maps and one chain with both.

* single solve ``y2020_2035_5week``: p2020 … p2035, all realized, investments in every period;
* chain ``y2020_5week`` (p2020 + p2025, realizes p2020), ``y2025_5week`` (p2025 + p2030, realizes p2025),
  ``y2030_5week`` (p2030 + p2035, realizes p2030), ``y2035_5week`` (p2035).
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import CommissioningLagError
from flextool.engine.preprocess.params._existing import commissioning_year_lf
from tests._support.coded_warnings import capture_coded
from tests.db_utils import b64_map
from tests.engine._lp_rows import assert_same_part
from tests.engine._unit_db import b64, make_db, run, utf8
from tests.engine.test_user_constraint_capacity_terms import CHAIN, SINGLE, STOCH_CHAIN, STOCH_JSON

LEAD = "construction_lead_time"
PERIODS = ["p2020", "p2025", "p2030", "p2035"]


def _unit(name: str, lead, method: str | None = None, **more) -> tuple[list, list]:
    """A unit *name* that may invest in every period, with a constant lead time or a period map of it."""
    values = {"efficiency": 1.0, "existing": 0.0, "discount_rate": 0.05, "invest_cost": 900.0, "lifetime_technical": 30.0,
              "invest_method": "invest_total", "invest_max_total": 150.0, "construction_lead_time_method": method, **more}
    return ([["unit", name, None], ["unit__outputNode", [name, "west"], None]],
            [["unit", name, LEAD, b64_map(lead) if isinstance(lead, dict) else b64(lead)],
             *(["unit", name, k, b64(v)] for k, v in values.items() if v is not None)])


def _run(tmp_path_factory, alt: str, units: list, chain: list) -> dict:
    url, scen = make_db(tmp_path_factory, alt=alt, base_chain=chain, entities=[row for ents, _ in units for row in ents],
                        values=[row for _, vals in units for row in vals])
    return run(tmp_path_factory, url, scen)


def _commission(step, entity: str) -> dict[str, str]:
    """``{decision period: start of operation}`` of the offered decisions of ``entity`` with a lead time."""
    commission = getattr(step.flex_data, "ed_invest_commission", None)
    if commission is None:
        return {}
    rows = utf8(commission).filter(pl.col("e") == entity)
    return dict(zip(rows["d"].to_list(), rows["d_c"].to_list()))


def _offered(step, entity: str) -> list[str]:
    fd = step.flex_data
    if fd.ed_invest_set is None:
        return []
    return sorted(utf8(fd.ed_invest_set).filter(pl.col("e") == entity)["d"].to_list())


def _invest_columns(step, entity: str) -> list[str]:
    if "v_invest_p" not in step.solution._vars:
        return []
    return sorted(utf8(step.solution.value("v_invest_p")).filter(pl.col("p") == entity)["d"].to_list())


def _solve_of(steps: dict, name: str):
    return next(s for k, s in steps.items() if k.startswith(name))


# ---------------------------------------------------------------------------
# Rounding on the run calendar

#: ``{case: (lead time, construction_lead_time_method, the period in which the decisions of p2020 … p2035 start to operate)}``;
#: ``None``: at the end of the horizon (year 20) or later, never.  The decision's year + the lead time, by hand:
#: * 8: 8, 13, 18, 23: previous seam 5, 10, 15, 20; next 10, 15, 20, –; closest 10 (8 − 5 = 3 > 10 − 8 = 2), 15, 20, 20;
#: * 18: 18, 23, …: previous 15, 20; closest 20 (18 − 15 = 3 > 20 − 18 = 2);
#: * 5 and 10 are whole periods, with the default method.
STARTS = {
    "eight_previous": (8.0, "previous_seam", ["p2025", "p2030", "p2035", None]),
    "eight_next": (8.0, "next_seam", ["p2030", "p2035", None, None]),
    "eight_closest": (8.0, "closest_seam", ["p2030", "p2035", None, None]),
    "eight_unset": (8.0, None, ["p2030", "p2035", None, None]),
    "eighteen_previous": (18.0, "previous_seam", ["p2035", None, None, None]),
    "eighteen_closest": (18.0, "closest_seam", [None] * 4),
    "five": (5.0, None, ["p2025", "p2030", "p2035", None]), "ten": (10.0, None, ["p2030", "p2035", None, None])}
#: Period maps, read at the decision period: 10 → 10; 5 + 4 = 9 → 10; 10 + 3 = 13 → 15; 15 + 1 = 16 → 15, its own period.
OWN_LEAD = dict(zip(PERIODS, (10.0, 4.0, 3.0, 1.0)))
OWN_STARTS = ["p2030", "p2030", "p2035", "p2035"]


def _starts(starts: list) -> dict[str, str]:
    return {d: start for d, start in zip(PERIODS, starts) if start is not None}


def _assert_decisions(step, unit: str, want: dict[str, str]) -> None:
    """The decisions of ``unit`` that the solve offers, each with an investment column and, when it is not the decision's own
    period, its start of operation."""
    assert _commission(step, unit) == {d: start for d, start in want.items() if start != d}, unit
    assert _offered(step, unit) == _invest_columns(step, unit) == sorted(want), unit


def test_rounding_on_run_calendar_single_solve(tmp_path_factory) -> None:
    """All lead times are constants; a decision that never operates is not offered."""
    (step,) = _run(tmp_path_factory, "lt_round", [_unit(u, lead, method) for u, (lead, method, _) in STARTS.items()], SINGLE).values()
    for unit, (_, _, starts) in STARTS.items():
        _assert_decisions(step, unit, _starts(starts))


def test_a_period_map_is_read_at_the_decision(tmp_path_factory) -> None:
    """All lead times are period maps: one with a value per period, one that holds the constant 5."""
    units = [_unit("own", OWN_LEAD), _unit("alike", dict.fromkeys(PERIODS, 5.0))]
    (step,) = _run(tmp_path_factory, "lt_maps", units, SINGLE).values()
    _assert_decisions(step, "own", _starts(OWN_STARTS))
    _assert_decisions(step, "alike", _starts(STARTS["five"][2]))


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """``(steps, warnings)`` of the chain with the units of :data:`STARTS`, the period map of ``five`` and ``carry``
    (:func:`test_carry_counts_lifetime_from_start_of_operation`)."""
    units = [_unit(u, lead, method) for u, (lead, method, _) in STARTS.items() if u != "five"]
    # Twins, whose capacity is given: two alike units could share it in any way.
    units += [*(_unit(u, lead, invest_min_total=40.0, invest_max_total=40.0)
                for u, lead in (("five", 5.0), ("five_map", dict.fromkeys(PERIODS, 5.0)))),
              _unit("carry", 5.0, existing=300.0, lifetime_method="reinvest_choice", lifetime_technical=10.0,
                    invest_min_total=100.0, invest_max_total=100.0)]
    with capture_coded() as log:
        return _run(tmp_path_factory, "lt_chain", units, CHAIN), log


def test_rounding_on_run_calendar_chain(chain) -> None:
    """A solve offers the decisions of its own periods that start to operate in it.  The others start in the run after the
    solve, which one warning per solve says with their lead time, or after the horizon, which another says.  With a lead
    time of 10 years no solve of two periods offers a decision."""
    steps, log = chain
    late: dict[str, set] = {"W-0524": set(), "W-0525": set()}
    for k, name in enumerate(("y2020_5week", "y2025_5week", "y2030_5week", "y2035_5week")):
        step, own = _solve_of(steps, name), PERIODS[k:k + 2]
        after_solve = {}
        for unit, (lead, _, starts) in STARTS.items():
            of_run = _starts(starts)
            _assert_decisions(step, unit, {d: of_run[d] for d in own if of_run.get(d) in own})
            if missed := [d for d in own if d in of_run and of_run[d] not in own]:
                after_solve[unit] = (f"unit: construction_lead_time {lead:g} years; investments decided in {', '.join(missed)} "
                                     f"would start to operate after {own[-1]}")
            late["W-0524"] |= {unit} if any(d not in of_run for d in own) else set()
        assert _offered(step, "ten") == [], name
        said = {n: text for call in log.calls if call.code == "W-0525" for n, text in call.details.items()
                if n in STARTS and text.endswith(f"after {own[-1]}")}
        assert said == after_solve, name
        lines = [line for line in log.lines("W-0525") if f"after solve '{name}'; not offered (" in line]
        assert len(lines) == bool(after_solve), (name, lines)
    assert set(log.names("W-0524")) >= late["W-0524"]
    assert log.detail("W-0524", "ten").endswith("would start to operate after the end of period p2035")
    horizon = log.lines("W-0524")
    assert horizon and all(line.startswith("Warning: investments would start after the model horizon; not offered (") for line in horizon)


# ---------------------------------------------------------------------------
# Calendar disagreement


class _StubSource:
    def __init__(self, params):
        self._params = params

    def entities(self, entity_class: str) -> pl.DataFrame:
        if entity_class == "unit":
            return pl.DataFrame({"name": ["nuke"]})
        raise KeyError(entity_class)

    def parameter(self, entity_class: str, name: str) -> pl.DataFrame:
        try:
            return self._params[(entity_class, name)]
        except KeyError:
            raise KeyError((entity_class, name)) from None

    def parameter_default(self, entity_class: str, name: str):
        raise KeyError((entity_class, name))


def _stub(years_represented: dict[str, float], lead: float) -> _StubSource:
    """Solve ``b`` with the period map ``years_represented`` (in time order: each period starts where the years
    before it end) and a lead time ``lead`` for ``nuke``."""
    return _StubSource({
        ("solve", "years_represented"): pl.DataFrame(
            {"name": ["b"] * len(years_represented), "period": list(years_represented),
             "value": list(years_represented.values())}),
        ("unit", LEAD): pl.DataFrame({"name": ["nuke"], "value": [lead]}),
    })


def test_solves_disagree_on_a_period_year() -> None:
    """Solve a puts p2025 at 5 years (p2020 represents 5), solve b at 10 (its history gives p2020 10 years):
    with a lead time this is an error naming the period and both solves; without one it is not used."""
    from flextool.engine.preprocess.params._run_calendar import build_run_calendar, run_calendar_from_frame

    frame = build_run_calendar({"a": [("p2020", 5), ("p2025", 5)],
                                "b": [("p2020", 10), ("p2025", 5), ("p2030", 5)]}, ["a", "b"])
    rc = run_calendar_from_frame(frame)
    assert rc.conflicts == [("p2025", "a", 5.0, "b", 10.0)]
    anchor = pl.LazyFrame({"e": ["nuke"], "d": ["p2025"]})
    piu = ["p2025", "p2030"]
    years = {"p2020": 10.0, "p2025": 5.0, "p2030": 5.0}     # b's own years: p2020 0, p2025 10, p2030 15
    with pytest.raises(CommissioningLagError, match="'a' puts period 'p2025'.*'b'"):
        commissioning_year_lf(_stub(years, 5.0), "b", anchor, piu, run_calendar=rc)
    assert commissioning_year_lf(_stub(years, 0.0), "b", anchor, piu, run_calendar=rc) is None


def test_solve_years_off_the_run_calendar() -> None:
    """The solve's own years must be the run calendar's shifted by one constant: p2025 at 0 and p2030 at 3 do
    not match the run calendar's 5 and 10."""
    from flextool.engine.preprocess.params._run_calendar import build_run_calendar, run_calendar_from_frame

    rc = run_calendar_from_frame(build_run_calendar({"a": [("p2020", 5), ("p2025", 5), ("p2030", 5)]}, ["a"]))
    with pytest.raises(CommissioningLagError, match="'p2030'"):
        commissioning_year_lf(_stub({"p2025": 3.0, "p2030": 5.0}, 5.0), "b",     # p2025 at 0, p2030 at 3
                              pl.LazyFrame({"e": ["nuke"], "d": ["p2025"]}), ["p2025", "p2030"], run_calendar=rc)


def test_solve_counting_from_its_own_start() -> None:
    """A solve that counts years from its own first period (p2025 at 0, p2030 at 5) is the run calendar shifted
    by 5: the p2025 decision with L = 5 starts to operate in p2030, at the solve's year 5."""
    from flextool.engine.preprocess.params._run_calendar import build_run_calendar, run_calendar_from_frame

    rc = run_calendar_from_frame(build_run_calendar({"a": [("p2020", 5), ("p2025", 5), ("p2030", 5)]}, ["a"]))
    out = commissioning_year_lf(_stub({"p2025": 5.0, "p2030": 5.0}, 5.0), "b",     # p2025 at 0, p2030 at 5
                                pl.LazyFrame({"e": ["nuke"], "d": ["p2025"]}), ["p2025", "p2030"],
                                run_calendar=rc).collect()
    assert out.select("d", "d_c", "yr_c", "yr_c_run").rows() == [("p2025", "p2030", 5.0, 10.0)]


# ---------------------------------------------------------------------------
# A constant lead time and the equivalent period map give the same LP


def test_constant_equals_period_map(chain) -> None:
    """In every solve of the chain, also in those that carry the capacity of earlier decisions."""
    steps, _ = chain
    assert len(steps) == 4
    for step in steps.values():
        assert_same_part(step, "five", "five_map")


def test_constant_equals_period_map_with_forecasts(tmp_path_factory) -> None:
    """The fixture's peaker with a constant lead time of 1 year next to a copy of it with a period map: a decision of p2035
    starts to operate in p2040, one of p2040 after the horizon."""
    ents = [["unit", "peaker_map", None], ["unit__outputNode", ["peaker_map", "elec"], None]]
    copied = {"discount_rate": 0.05, "efficiency": 1.0, "existing": 0.0, "invest_cost": 1.0, "invest_max_total": 150.0,
              "invest_method": "invest_total", "lifetime_method": "reinvest_automatic", "lifetime_technical": 1.0,
              "virtual_unitsize": 1.0}
    vals = [["unit", "peaker", LEAD, b64(1.0)], ["unit", "peaker_map", LEAD, b64_map({"p2035": 1.0, "p2040": 1.0})],
            *(["unit", "peaker_map", k, b64(v)] for k, v in copied.items()),
            ["unit__outputNode", ["peaker_map", "elec"], "other_operational_cost", b64(0.0)]]
    url, scen = make_db(tmp_path_factory, alt="lt_stochastic", values=vals, base_chain=STOCH_CHAIN, entities=ents,
                        fixture_json=STOCH_JSON)
    step = list(run(tmp_path_factory, url, scen).values())[0]
    assert _commission(step, "peaker"), "the lead time must move the start of operation"
    assert_same_part(step, "peaker", "peaker_map")


# ---------------------------------------------------------------------------
# The capacity carried to later solves of a chain


def test_carry_counts_lifetime_from_start_of_operation(chain) -> None:
    """carry (existing 300 MW, unit size 300 MW) with reinvest_choice, lifetime 10, L = 5 and exactly 100 MW
    invested over the chain (invest_min_total = invest_max_total = 100).  Solve y2020_5week offers only the p2020
    decision (it starts in p2025, inside the solve), so it builds 100 MW then.  The capacity operates over
    [5, 15): p2025 and p2030.  The existing 300 MW operate over [0, 10): p2020 and p2025.  So the later solves see
    p2025: 400, p2030: 100, p2035: 0.  Counting the lifetime from the decision year ([0, 10)) would drop the
    100 MW from p2030."""
    steps, _ = chain
    first = _solve_of(steps, "y2020_5week")
    us = float(utf8(first.flex_data.p_unitsize.frame).filter(pl.col("p") == "carry")["value"][0])
    inv = utf8(first.solution.value("v_invest_p")).filter(pl.col("p") == "carry")
    assert us == 300.0
    assert dict(zip(inv["d"].to_list(), (inv["value"] * us).to_list())) == pytest.approx({"p2020": 100.0})

    def existing(name: str) -> dict[str, float]:
        frame = utf8(_solve_of(steps, name).flex_data.p_entity_all_existing.frame).filter(pl.col("e") == "carry")
        return dict(zip(frame["d"].to_list(), frame["value"].to_list()))

    assert existing("y2025_5week") == pytest.approx({"p2025": 400.0, "p2030": 100.0})
    assert existing("y2030_5week") == pytest.approx({"p2030": 100.0, "p2035": 0.0})
