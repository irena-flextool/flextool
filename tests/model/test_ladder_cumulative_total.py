"""A tier of ``price_ladder_cumulative`` sells at most its ``quantity`` over all the periods that the scenario solves,
and a purchase counts for the time it stands for: × 8760 / the period's solved hours × ``years_represented``.

Model (:func:`_model`, on the node and units of ``test_co2_cap_fees._spec``): node ``elec`` with demand 1 MW, 1 h steps,
no discounting.  ``coal_u`` (efficiency 1) buys coal: tier ``a`` 10 CUR/MWh up to the quantity, tier ``b`` 60 without
limit (never used).  ``clean`` costs 40 CUR/MWh in p1 and 30 in p2, so coal of tier ``a`` is always wanted and a MWh of
the quantity saves more in p1.

    p1: 4 h, 2 years: one solved MWh stands for w = 2 · 8760/4 = 4 380 MWh;  p2: 2 h, 3 years: w = 3 · 8760/2 = 13 140.
    Demand: 4 · 4 380 + 2 · 13 140 = 43 800 MWh.  Quantity (unless a case says otherwise) 21 900 MWh.

The expected tier ``a`` purchases are in MWh of the solved hours, as ``v_trade`` (unit size 1); an objective is
Σ_d w[d] · (cost of the period's solved hours).

* One period, 168 h, quantity 4 380.  1 year: w = 52.142857, 4 380 / w = 84 of the 168 MWh; (84·10 + 84·40)·w =
  219 000.  5 years: w = 260.714286, 16.8 MWh; (168 + 151.2·40)·w = 1 620 600.  (Before, the limit of the 5 years was
  4 380·5·168/8760 = 420 MWh: 25 times the quantity.)  4 h that stand for half a year: w = 1 095, 4 MWh, the whole
  demand (before: 1 MWh).
* One solve of p1 and p2: p1 4 MWh (17 520), p2 the remaining 4 380 / 13 140 = 1/3; 40·4 380 + (10/3 + 50)·13 140 =
  876 000.  (Before: 6 MWh, the 43 800 MWh of the whole demand.)
* Rolling, 2 h rolls: 1, 2, 5 of the 5 years reached.  21 900/5 = 4 380 → 1 MWh; 8 760 − 4 380 → 1;
  21 900 − 8 760 = 13 140 → 1.  The same under an upper solve of both periods, whose own purchase (4, 1/3) is a plan.
* Two solves ``s1`` {p1} and ``s2`` {p2}: s1 the part of its 2 of 5 years, 8 760 → 2 MWh; s2 21 900 − 8 760 → 1.
  Costs (20 + 80)·4 380 = 438 000 and (10 + 30)·13 140 = 525 600.  With ``clean`` at 9 in p1, s1 buys nothing and s2
  has all 21 900 / 13 140 = 5/3.  The other way round (s2 first) s2 has 3 of 5 years, 13 140 → 1, and s1 the rest,
  8 760 → 2.  Two solves of p2 after s1 both have what s1 left, 13 140 → 1; the second realizes p2.
* A scenario that solves p2 only has the whole quantity: 21 900 / 13 140 = 5/3, also when its ``years_represented``
  lists p1.  Nor does a period get a part that ``rolling_duration`` cuts off: 2 h rolls over p1 and p2 that end after the
  4 h of p1, with 8 760, reach 1/2 and all of it: 4 380 → 1 MWh, twice.  Where it cuts p2 in the middle (5 h), p2 is one
  hour long and reached whole: with 21 900, 4 380 → 1 and 1 MWh in p1, and the 13 140 left → 1 MWh, that hour's demand.
  An upper solve that rolls 2 h over the first 2 of the 4 h of p1, with 8 760, reaches all that is solved: 2 MWh; the 1 h
  rolls below it 1/2 and all: 1 and 1.
* ``s1`` {p1, p2, p3} that realizes p1, then ``s2`` {p2} and ``s3`` {p3}; p3 is 2 h, 3 years, ``clean`` 25.  s1 reaches
  everything: p1 4 MWh (17 520), p2 1/3.  s2: 5 of 8 years, 13 687.5 − 17 520 < 0: nothing.  s3: 21 900 − 17 520 → 1/3.
* ``s1`` and ``s2`` both hold p1 and p2; s1 realizes p1, s2 p2.  s1: 4 and 1/3 as in one solve, 17 520 used.  p1 is then
  finished: what s2 plans there again (4 MWh) is never realized, so it uses nothing of the quantity and has no limit.  s2
  has 21 900 − 17 520 = 4 380 → 1/3 in p2, and the run realizes 17 520 + 4 380, the quantity.
  - ``clean`` at 60 in p2 (a MWh saves 50 there, 30 in p1): both solves give p2 all of it, 21 900 / 13 140 = 5/3, and s1
    buys nothing in p1.  (With p1 weighed again in s2, s2 would keep 8 760 for p1 and buy 1 MWh in p2.)
  - s1 holds p1 only: 2/5 of the quantity, 8 760 → 2 MWh.  s2: 13 140 → 1 MWh in p2, though its plan for p1, 4 MWh, is
    larger than what s1 bought.  (If the 2 MWh above it counted, 4 380 would be left for p2, 1/3 MWh; if all 4 did, less.)
  - s2's p1 is another sample, 2 h without demand: 1/3 MWh in p2 again.  (With s1's 4 MWh weighed again over the hours
    of both samples, 11 680 instead of 17 520, s2 would buy 0.778 MWh: 27 740 of 21 900 in all.)
* A plan in a finished period never stops a solve.  Tier ``a`` alone, ``clean`` 9 in p1, so ``coal_u`` runs there only as it
  must.
  - Must-run 0.5 MW in s1's p1 (2 MWh, 8 760) and 1 MW in s2's p1, another 2 h (2 MWh that stand for 17 520).  s1's plan
    for p2 and s2's purchase there: (21 900 − 8 760) / 13 140 = 1; with a quantity of 13 140: 4 380 / 13 140 = 1/3.
  - Must-run 1 MW, 43 800, p1 of 2 years in s1 (4 MWh, 17 520) and of 4 years in s2 (4 MWh that stand for 35 040): p2 has
    26 280 / 13 140 = 2 MWh, its whole demand.
  - A ladder per period with a total in p1 only, 8 760: s1 realizes p1 (2 MWh) and p2 (must-run 0.5 MW, 1 MWh; ``clean`` 9
    there), s2 holds another 2 h of p2 with a must-run of 1 MW (2 MWh) and realizes p3 (``clean`` 9: nothing of ``a``).
* A storage can bring energy that nobody bought from hours that are planned again: p2 of 1 year, so that a MWh stands for
  4 380 in both periods, a quantity of 17 520, which s1 uses up in p1 (30 saved there, 20 in p2), and a storage of 2 MWh.
  s2 plans 6 MWh of ``a`` in p1, 2 of them for p2, whose ``clean`` then runs 0 MWh instead of 2.  The same when s2 rolls
  (3 h / 3 h): its second roll plans 3 MWh in the last hour of p1.  Any price has this limit, so the docs name it; the
  purchases that are realized are 4 MWh, the quantity.
* p1 split over two solves with p2 between them: ``s1`` realizes its first hours, ``s2`` holds p2, which it realizes, and
  hours of p1, ``s3`` realizes the last hours of p1.
  - Halves; s2 holds the second.  s1: 1 of 5 years, 4 380 → 1 MWh.  s2 reaches everything, 17 520 left, and its p1
    stands for the 2 h still to come (4 380 per MWh): 2 MWh there (8 760), p2 8 760 / 13 140 = 2/3.  s3: 21 900 − 4 380 −
    8 760 = 8 760 → 2 MWh.
  - s1 realizes 3 h, s3 the last; s2 holds another 2 h of p1.  s1: 3/4 · 2/5 of 21 900 = 6 570 → 1.5 MWh.  s2 has 15 330;
    a MWh of its p1 stands for 1 of the 4 h, 8 760 / 4 = 2 190: 2 MWh there (4 380), p2 10 950 / 13 140 = 5/6.  s3 4 380 →
    1 MWh.
  - The same with s2 holding all 4 h of p1, p2 of 1 year and 17 520.  s1: 1.5 of 3 years, 8 760 → 2 MWh.  s2 holds hours
    again that are realized, so p1 counts as if s2 did not hold it: 2.5 of 3 years, 14 600 − 8 760 = 5 840 → 4/3 MWh in
    p2, whatever it plans in p1.  s3: 17 520 − 14 600 = 2 920 → 2/3 MWh.
* Tier ``a`` alone, and ``coal_u`` must run 1 MW in p1 (4 MWh, 17 520 < 21 900).  One solve can; ``s1`` {p1} may use
  8 760, 2 MWh: infeasible, and the message names the ladder.
* p2 with two forecasts (``wind`` 1 MW at 0.5 / 0.2, so 1 / 1.6 MWh of demand are left): each path has the whole
  quantity: p1 4 MWh and 1/3 in each forecast.  After a solve that realized p2 (3 of 5 years, 13 140 → 1 MWh), p1 has the
  8 760 that are left, 2 MWh, and the forecasts, planned again, buy what they need: 1 and 1.6 MWh.
* A solve that realizes the plan of another one gets the part that the plan had.  ``st`` {p1, p2} realizes p1, with
  forecasts (wind 0.5 / 0.2 MW, realized 0) from its first step: its realization holds p1 only, but as ``st`` reached all of
  the quantity it buys the 4 MWh of p1 (17 520), as ``st`` without forecasts would, and a solve of p2 after it 4 380 →
  1/3.  (By its own 2 of 5 years: 2 MWh.)  With tier ``a`` alone and a must-run of 1 MW in p1 it needs the 4 MWh.  A
  realization solve of the author's that rolls with ``st`` (2 h, ``st`` looking ahead over 6 h): 2, 2 and the 4 380 left →
  1/3.  The same for the real-time stage of a market design (2 h rolls) after a day-ahead stage that plans all 6 h.
* The log.  ``s1`` rolls over p1 and p2 (2 h / 2 h) and realizes p2, ``s2`` realizes p1: the rolls reach 1/5, 1/5 and, as p1
  is only planned, 3/5; s2 all.  Purchases 4 380 → 1, 1 (plans), 13 140 → 1, then 21 900 − 13 140 → 2 MWh.

A ladder per period: the quantity is the total from the start of the run to the end of the period.

* p1 8 760, p2 21 900: p1 8 760 / 4 380 = 2 MWh, p2 (21 900 − 8 760) / 13 140 = 1; 100·4 380 + 40·13 140 = 963 600.
  The same as two solves of one period each.  With ``clean`` at 9 in p1 nothing is bought there and p2 has all
  21 900 / 13 140 = 5/3.  No total in p1 (``inf``): p1 4 MWh, p2 1/3, as with one quantity.
* Prices 45 in p1 and 10 in p2: p1 nothing (``clean`` costs 40), p2 5/3; 160·4 380 + (50/3 + 10)·13 140 = 1 051 200.
* Rolling, p1 4 380, p2 17 520: half of p1 reached, 2 190 / 4 380 = 0.5 MWh, then 0.5, then 13 140 / 13 140 = 1.
* Only p2 solved: the entry of p1 has no effect, 5/3.  p1 and p3 (the data of p2) solved, p2 not, totals 8 760, 17 520,
  30 660: p1 2 MWh, p3 (30 660 − 8 760) / 13 140 = 5/3, in one solve and in two.
* ``s1`` {p1, p3}, ``s2`` {p2, p3}, ``s3`` {p3}, each realizing its first period; p3 as p2, ``clean`` 25.  The totals 10 000,
  20 000, 30 000 of p1, p2, p3 rise in the order of the solves' own periods (p1 before p3, p2 before p3) and of the
  ladder (p1 before p2), though the run meets p3 before p2.  s1: p1 10 000 / 4 380; p2 is not reached, so p3 what p3
  adds, 10 000 / 13 140.  s2: p2 (20 000 − 10 000) / 13 140, p3 the same again.  s3: 30 000 − 20 000: the same.
* Totals 8 760 in p1, none in p2, 21 900 in p3 (as p2, ``clean`` 25), one solve each, ``clean`` 9 in p1.  p2 has half the years
  of what the total of p3 adds: 8 760 + 13 140 / 2 = 15 330 → 7/6 MWh; p3 21 900 − 15 330 → 1/2.  The log says "50 %" of
  what is added, not of the total (15 330 are 70 % of it).
* p2 solved before p1, totals 8 760 and 21 900: s2 {p2} what p2 adds, 13 140 → 1 MWh; s1 {p1} 8 760 → 2 MWh.  The same
  from a ladder that lists p2 first, with totals 13 140 in p2 and 21 900 in p1.
* Tier ``a`` listed in p2 only: p1 buys none of it (and ``b`` is dearer than ``clean``), p2 5/3.
* The forecast ``high`` of p2 has a ladder of its own, total 13 140; p1 has no total and p2 (so ``low``) 21 900.  p1
  comes first on both paths but the path through ``high`` holds only 13 140: p1 3 MWh (13 140), ``high`` 0, ``low``
  (21 900 − 13 140) / 13 140 = 2/3.  (A MWh of the quantity saves 30 in p1 on both paths, more than 20 in p2.)
"""
from __future__ import annotations

import logging
import math

import polars as pl
import pytest

from flextool.engine.preprocess import _provider_keys as K
from tests._support.provider import record_totals
from tests.engine import _solve_copy_models as scm
from tests.model.test_co2_cap_fees import _spec

pack, pmap, nested, array = scm.pack, scm.pmap, scm.nested, scm.array
pytestmark = pytest.mark.solver

PERIODS = {"p1": (1, 4), "p2": (5, 2)}          # first step, hours
YEARS = {"p1": 2.0, "p2": 3.0}
CLEAN = {"p1": 40.0, "p2": 30.0}
QUANTITY = 21900.0
CHAIN = [("s1", ["p1"], {}), ("s2", ["p2"], {})]
ROLLING = {"rolling_solve_jump": pack(2.0, "float"), "rolling_solve_horizon": pack(2.0, "float"),
           "solve_mode": pack("rolling_window", "str")}
THIRD = 1.0 / 3.0


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def tiers(rows: list[tuple[str, float, float]]) -> dict:
    """``tier → {price, quantity}`` of ``(tier, price, quantity)`` rows (the content of a map)."""
    return pmap([(name, nested([("price", price), ("quantity", quantity)])) for name, price, quantity in rows],
                index_name="tier")


def tier_a(quantity: float, price: float = 10.0) -> dict:
    return tiers([("a", price, quantity), ("b", 60.0, math.inf)])


def per_period(ladders: dict[str, dict]) -> dict:
    """``period → tier → {price, quantity}``."""
    return pmap([(p, {"type": "map", **ladder}) for p, ladder in ladders.items()], index_name="period")


def _model(ladder: dict, *, periods: dict = PERIODS, years: dict = YEARS, clean: dict = CLEAN,
           solves: "list[tuple[str, list[str], dict]] | None" = None, method: str = "price_ladder_cumulative",
           listed_years: "dict | None" = None, extra: "tuple[list, list] | None" = None) -> dict:
    """The model above.  *solves* ``(name, periods, {parameter: packed value})``, all in ``model.solves`` but those an
    earlier one contains; *listed_years*: the ``years_represented`` of every solve (default: those of its own
    periods); *extra*: more entities and values."""
    spec = _spec(caps=[("co2_max_period", pack(1.0, "float"))])
    solves = solves or [("st", list(periods), {})]
    steps = [f"t{i:03d}" for i in range(1, max(a + h for a, h in periods.values()))]
    spec["entities"] = [e for e in spec["entities"] if not e[0].startswith("group") and e[0] not in ("solve", "timeset")]
    spec["entities"] += [["timeset", f"ts_{p}", None] for p in periods] + [["solve", s, None] for s, *_ in solves]
    clean_cost = ["unit__outputNode", ["clean", "elec"], "other_operational_cost"]
    values = [v for v in spec["parameter_values"]
              if v[0] not in ("group", "solve", "timeset", "timeline", "model", "commodity") and v[:3] != clean_cost]
    values += [["timeline", "tl", "timestep_duration", pack(pmap([(t, 1.0) for t in steps], index_name="time"), "map"),
                "init"],
               [*clean_cost, pack(pmap(list(clean.items()), index_name="period"), "map"), "init"],
               ["commodity", "coal", "price_method", pack(method, "str"), "init"],
               ["commodity", "coal", method, pack(ladder, "map"), "init"]]
    for p, (first, hours) in periods.items():
        values += [["timeset", f"ts_{p}", "timeline", pack("tl", "str"), "init"],
                   ["timeset", f"ts_{p}", "timeset_duration",
                    pack(pmap([(steps[first - 1], float(hours))], index_name="time"), "map"), "init"]]
    contained = [c for _s, _ps, rows in solves for c in rows.get("_contains", ())]
    values.append(["model", "flextool", "solves", array([s for s, *_ in solves if s not in contained]), "init"])
    for name, own, rows in solves:
        rows = {"solve_mode": pack("single_solve", "str"), "realized_periods": array(own),
                "period_timeset": pack(pmap([(p, f"ts_{p}") for p in own], index_name="period"), "map"),
                "years_represented": pack(pmap(list((listed_years or {p: years[p] for p in own}).items()),
                                               index_name="period"), "map"), **rows}
        if (inner := rows.pop("_contains", None)) is not None:
            rows["contains_solves"] = array(inner)
        values += [["solve", name, par, value, "init"] for par, value in rows.items() if value is not None]
    more_entities, more_values = extra or ([], [])
    spec["entities"] += more_entities
    spec["parameter_values"] = values + more_values
    return spec


def _run(spec: dict, folder) -> dict:
    return scm.run_spec(spec, folder)[1]


def bought(step, tier: str = "a") -> dict[str, float]:
    """``{period: MWh}`` of *tier* in *step* (every period with the tier)."""
    frame = step.solution.value("v_trade").with_columns(pl.col("d", "i").cast(pl.Utf8))
    return dict(frame.filter(pl.col("i") == tier).select("d", "value").iter_rows())


def _approx(expected: dict[str, float]):
    return pytest.approx(expected, abs=1e-7)


def _shared_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "W-0408" in r.getMessage() and r.levelno >= logging.WARNING]


@pytest.mark.parametrize("hours, years, expected, cost", [
    (168, 1.0, 84.0, 219_000.0), (168, 5.0, 16.8, 1_620_600.0), (4, 0.5, 4.0, 43_800.0)])
def test_one_period_counts_the_time_it_stands_for(tmp_path, hours, years, expected, cost):
    steps = _run(_model(tier_a(4380.0), periods={"p1": (1, hours)}, years={"p1": years}, clean={"p1": 40.0}), tmp_path)
    (step,) = steps.values()
    assert bought(step) == _approx({"p1": expected})
    assert step.solution.obj == pytest.approx(cost, rel=1e-9)


def test_one_total_over_two_periods(tmp_path, caplog):
    (step,) = _run(_model(tier_a(QUANTITY)), tmp_path).values()
    assert bought(step) == _approx({"p1": 4.0, "p2": THIRD})
    assert step.solution.obj == pytest.approx(876_000.0, rel=1e-9)
    assert _shared_lines(caplog) == []


@pytest.mark.parametrize("nest", [False, True])
def test_rolls_use_the_part_of_the_time_reached(tmp_path, caplog, nest):
    st = ("st", ["p1", "p2"], ROLLING)
    solves = [("up", ["p1", "p2"], {"realized_periods": None, "_contains": ["st"]}), st] if nest else [st]
    steps = list(_run(_model(tier_a(QUANTITY), solves=solves), tmp_path).values())
    if nest:
        assert bought(steps.pop(0)) == _approx({"p1": 4.0, "p2": THIRD})
    assert [bought(s) for s in steps] == [_approx({"p1": 1.0}), _approx({"p1": 1.0}), _approx({"p2": 1.0})]
    assert _shared_lines(caplog) == []


def test_solves_of_their_own_periods_share_the_total_by_years(tmp_path, caplog, monkeypatch):
    """Also the carry: s2 reads the 2 MWh of p1 with the 8 760 MWh they stand for, and the log names the shares once."""
    totals = record_totals(monkeypatch)
    steps = _run(_model(tier_a(QUANTITY), solves=CHAIN), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 2.0}), _approx({"p2": 1.0})]
    assert [s.solution.obj for s in steps.values()] == pytest.approx([438_000.0, 525_600.0], rel=1e-9)
    carried = totals[steps["s1"].solve_name][K.HANDOFF_CUMULATIVE_COMMODITY]
    assert carried.select("tier", "period", "p_ladder_cum_realized_mwh", "represented").rows() == [
        ("a", "p1", pytest.approx(2.0, abs=1e-9), pytest.approx(8760.0, rel=1e-9))]
    (line,) = _shared_lines(caplog)
    assert "shared by solves, each at most: s1 40 %, s2 100 % ('coal')" in line


def test_an_unused_part_moves_on(tmp_path):
    steps = _run(_model(tier_a(QUANTITY), solves=CHAIN, clean={"p1": 9.0, "p2": 30.0}), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 0.0}), _approx({"p2": 5.0 / 3.0})]


def test_the_order_of_the_solves_gives_no_more_than_the_total(tmp_path):
    steps = _run(_model(tier_a(QUANTITY), solves=CHAIN[::-1]), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx({"p2": 1.0}), _approx({"p1": 2.0})]


def test_two_solves_of_one_later_period_both_have_what_is_left(tmp_path):
    steps = _run(_model(tier_a(QUANTITY), solves=[CHAIN[0], ("s2a", ["p2"], {}), ("s2b", ["p2"], {})]), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 2.0}), _approx({"p2": 1.0}), _approx({"p2": 1.0})]


def test_a_scenario_of_one_period_has_the_whole_quantity(tmp_path, caplog):
    """Only the periods that are solved count: p1, which ``years_represented`` lists, is not one of them."""
    (step,) = _run(_model(tier_a(QUANTITY), periods={"p2": PERIODS["p2"]}, clean={"p2": 30.0}, listed_years=YEARS),
                   tmp_path).values()
    assert bought(step) == _approx({"p2": 5.0 / 3.0})
    assert _shared_lines(caplog) == []


@pytest.mark.parametrize("quantity, duration, bought_by", [
    (8760.0, 4.0, [{"p1": 1.0}, {"p1": 1.0}]), (QUANTITY, 5.0, [{"p1": 1.0}, {"p1": 1.0}, {"p2": 1.0}])])
def test_hours_that_the_rolls_do_not_reach_get_no_part(tmp_path, caplog, quantity, duration, bought_by):
    rolls = {**ROLLING, "rolling_duration": pack(duration, "float")}
    steps = _run(_model(tier_a(quantity), solves=[("st", ["p1", "p2"], rolls)]), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx(b) for b in bought_by]
    assert _shared_lines(caplog) == []


def test_an_upper_solve_that_is_cut_plans_with_all_that_is_solved(tmp_path, caplog):
    upper = {**ROLLING, "rolling_duration": pack(2.0, "float"), "realized_periods": None, "_contains": ["st"]}
    lower = {**ROLLING, "rolling_solve_jump": pack(1.0, "float"), "rolling_solve_horizon": pack(1.0, "float")}
    steps = _run(_model(tier_a(8760.0), periods={"p1": PERIODS["p1"]}, clean={"p1": 40.0}, years={"p1": 2.0},
                        solves=[("up", ["p1"], upper), ("st", ["p1"], lower)]), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 2.0}), _approx({"p1": 1.0}), _approx({"p1": 1.0})]
    assert _shared_lines(caplog) == []


def test_nothing_is_left_after_a_solve_that_looked_further_ahead(tmp_path):
    """s2 reaches 5 of the 8 years but s1, which saw all 8, used more than that: s2 may buy nothing (without the lower
    bound 0 it would be infeasible), and s3 has the rest."""
    periods = {**PERIODS, "p3": (7, 2)}
    steps = _run(_model(tier_a(QUANTITY), periods=periods, years={**YEARS, "p3": 3.0}, clean={**CLEAN, "p3": 25.0},
                        solves=[("s1", list(periods), {"realized_periods": array(["p1"])}), ("s2", ["p2"], {}),
                                ("s3", ["p3"], {})]), tmp_path)
    assert [bought(s) for s in steps.values()] == [
        _approx({"p1": 4.0, "p2": THIRD, "p3": 0.0}), _approx({"p2": 0.0}), _approx({"p3": THIRD})]


def _period_timesets(**of: str) -> dict:
    return pack(pmap(list(of.items()), index_name="period"), "map")


def _other_sample(spec: dict, name: str, first: int, hours: int, *, demand: "float | None" = None) -> dict:
    """*spec* with the timeset *name*, *hours* of the 10 steps from t<first> on; *demand* (MW) in those, if given."""
    steps = [f"t{i:03d}" for i in range(1, 11)]
    inflow = [(t, -demand if demand is not None and first <= k < first + hours else -1.0)
              for k, t in enumerate(steps, start=1)]
    keep = [v for v in spec["parameter_values"] if v[0] != "timeline" and (demand is None or v[2] != "inflow")]
    spec["entities"].append(["timeset", name, None])
    spec["parameter_values"] = keep + [
        ["timeline", "tl", "timestep_duration", pack(pmap([(t, 1.0) for t in steps], index_name="time"), "map"), "init"],
        ["timeset", name, "timeline", pack("tl", "str"), "init"],
        ["timeset", name, "timeset_duration", pack(pmap([(steps[first - 1], float(hours))], index_name="time"), "map"),
         "init"]]
    if demand is not None:
        spec["parameter_values"].append(["node", "elec", "inflow", pack(pmap(inflow, index_name="time"), "map"), "init"])
    return spec


BOTH = [(s, ["p1", "p2"], {"realized_periods": array([p])}) for s, p in (("s1", "p1"), ("s2", "p2"))]


@pytest.mark.parametrize("solves, clean_p2, first, second", [
    (BOTH, 30.0, {"p1": 4.0, "p2": THIRD}, THIRD), (BOTH, 60.0, {"p1": 0.0, "p2": 5.0 / 3.0}, 5.0 / 3.0),
    ([CHAIN[0], BOTH[1]], 30.0, {"p1": 2.0}, 1.0)])
def test_what_is_planned_again_in_a_finished_period_uses_no_quota(tmp_path, solves, clean_p2, first, second):
    steps = list(_run(_model(tier_a(QUANTITY), solves=solves, clean={"p1": 40.0, "p2": clean_p2}), tmp_path).values())
    assert bought(steps[0]) == _approx(first)
    assert bought(steps[1])["p2"] == pytest.approx(second, abs=1e-7)


def test_what_a_solve_realized_counts_in_full_whatever_a_later_solve_holds(tmp_path):
    s2 = ("s2", ["p1", "p2"], {**BOTH[1][2], "period_timeset": _period_timesets(p1="ts_q", p2="ts_p2")})
    spec = _other_sample(_model(tier_a(QUANTITY), solves=[BOTH[0], s2]), "ts_q", 7, 2, demand=0.0)
    steps = list(_run(spec, tmp_path).values())
    assert bought(steps[0]) == _approx({"p1": 4.0, "p2": THIRD})
    assert bought(steps[1]) == _approx({"p1": 0.0, "p2": THIRD})


def _must_run(mw: dict[int, float], steps: int = 10) -> "tuple[list, list]":
    """A lower limit of the profile of ``coal_u`` (10 MW): *mw* ``{step: MW}``, on a timeline of *steps* steps."""
    profile = pmap([(f"t{i:03d}", mw.get(i, 0.0) / 10.0) for i in range(1, steps + 1)], index_name="time")
    return ([["profile", "must_run", None], ["unit__node__profile", ["coal_u", "elec", "must_run"], None]],
            [["unit__node__profile", ["coal_u", "elec", "must_run"], "profile_method", pack("lower_limit", "str"), "init"],
             ["profile", "must_run", "profile", pack(profile, "map"), "init"]])


def _again(quantity: float, years_p1: float, mw: dict[int, float], sample: "tuple[int, int]") -> dict:
    """``s2`` holds p1 again, as *sample* ``(first step, hours)`` that stands for *years_p1*, with the must-run *mw*."""
    years = pack(pmap([("p1", years_p1), ("p2", YEARS["p2"])], index_name="period"), "map")
    s2 = ("s2", ["p1", "p2"], {**BOTH[1][2], "period_timeset": _period_timesets(p1="ts_q", p2="ts_p2"),
                               "years_represented": years})
    spec = _model(tiers([("a", 10.0, quantity)]), solves=[BOTH[0], s2], clean={"p1": 9.0, "p2": 30.0},
                  extra=_must_run(mw))
    return _other_sample(spec, "ts_q", *sample)


HALF_THEN_ONE = {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 7: 1.0, 8: 1.0}


@pytest.mark.parametrize("case, first, second", [
    ((QUANTITY, 2.0, HALF_THEN_ONE, (7, 2)), {"p1": 2.0, "p2": 1.0}, {"p1": 2.0, "p2": 1.0}),
    ((13140.0, 2.0, HALF_THEN_ONE, (7, 2)), {"p1": 2.0, "p2": THIRD}, {"p1": 2.0, "p2": THIRD}),
    ((43800.0, 4.0, dict.fromkeys(range(1, 5), 1.0), (1, 4)), {"p1": 4.0, "p2": 2.0}, {"p1": 4.0, "p2": 2.0})])
def test_a_plan_in_a_finished_period_never_stops_a_solve(tmp_path, case, first, second):
    steps = _run(_again(*case), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx(first), _approx(second)]


def test_a_plan_has_no_limit_where_no_total_stands(tmp_path):
    periods = {**PERIODS, "p3": (7, 2)}
    solves = [("s1", ["p1", "p2"], {}), ("s2", ["p2", "p3"], {
        "realized_periods": array(["p3"]), "period_timeset": _period_timesets(p2="ts_q", p3="ts_p3")})]
    only_a = {p: tiers([("a", 10.0, q)]) for p, q in (("p1", 8760.0), ("p2", math.inf), ("p3", math.inf))}
    spec = _model(per_period(only_a), periods=periods, years={**YEARS, "p3": 3.0}, solves=solves,
                  clean={"p1": 40.0, "p2": 9.0, "p3": 9.0}, extra=_must_run({5: 0.5, 6: 0.5, 9: 1.0, 10: 1.0}))
    steps = _run(_other_sample(spec, "ts_q", 9, 2), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 2.0, "p2": 1.0}), _approx({"p2": 2.0, "p3": 0.0})]


@pytest.mark.parametrize("rolls", [{}, {**ROLLING, "rolling_solve_jump": pack(3.0, "float"),
                                       "rolling_solve_horizon": pack(3.0, "float")}])
def test_a_storage_can_bring_energy_that_is_planned_in_a_finished_period(tmp_path, rolls):
    """The limit that the docs name: a change that closes it changes this test and the docs."""
    storage = {"number_of_existing_storages": 1.0, "unit_size_energy": 2.0, "unit_size_flow": 2.0, "efficiency": 1.0,
               "storage_state_start": 0.0}
    values = [["storage", "battery", name, pack(value, "float"), "init"] for name, value in storage.items()]
    values += [["storage", "battery", name, pack(value, "str"), "init"] for name, value in (
        ("storage_binding_method", "bind_forward_only"), ("storage_start_end_method", "fix_start"))]
    spec = _model(tier_a(17520.0), solves=[BOTH[0], ("s2", ["p1", "p2"], {**BOTH[1][2], **rolls})],
                  years={"p1": 2.0, "p2": 1.0},
                  extra=([["storage", "battery", None], ["storage__node", ["battery", "elec"], None]], values))
    spec["entity_alternatives"].append(["storage", ["battery"], "init", True])
    first, *later = _run(spec, tmp_path).values()
    assert bought(first) == _approx({"p1": 4.0, "p2": 0.0})
    assert bought(later[-1]) == _approx({"p1": 3.0 if rolls else 6.0, "p2": 0.0})
    for step, expected in ((first, 2.0), (later[-1], 0.0)):
        flow = step.solution.value("v_flow").with_columns(pl.col("p", "d").cast(pl.Utf8))
        assert flow.filter((pl.col("p") == "clean") & (pl.col("d") == "p2"))["value"].sum() * 10.0 == pytest.approx(
            expected, abs=1e-7)


@pytest.mark.parametrize("quantity, years_p2, hours, again, bought_by", [
    (QUANTITY, 3.0, 2, (3, 2), [{"p1": 1.0}, {"p1": 2.0, "p2": 2.0 * THIRD}, {"p1": 2.0}]),
    (QUANTITY, 3.0, 3, (7, 2), [{"p1": 1.5}, {"p1": 2.0, "p2": 5.0 / 6.0}, {"p1": 1.0}]),
    (17520.0, 1.0, 3, (1, 4), [{"p1": 2.0}, {"p1": 4.0, "p2": 4.0 * THIRD}, {"p1": 2.0 * THIRD}])])
def test_a_solve_between_the_parts_of_a_split_period(tmp_path, quantity, years_p2, hours, again, bought_by):
    """``s1`` realizes the first *hours* of p1, ``s3`` the rest; ``s2`` realizes p2 and holds *again* ``(first step, hours)``
    as p1."""
    solves = [("s1", ["p1"], {}),
              ("s2", ["p1", "p2"], {**BOTH[1][2], "period_timeset": _period_timesets(p1="ts_q", p2="ts_p2")}),
              ("s3", ["p1"], {"period_timeset": _period_timesets(p1="ts_rest")})]
    spec = _model(tier_a(quantity), periods={"p1": (1, hours), "p2": (5, 2)}, years={"p1": 2.0, "p2": years_p2}, solves=solves)
    spec = _other_sample(_other_sample(spec, "ts_q", *again), "ts_rest", hours + 1, 4 - hours)
    assert [bought(s) for s in _run(spec, tmp_path).values()] == [_approx(b) for b in bought_by]


def test_a_solve_whose_share_is_too_small_names_the_ladder(tmp_path):
    from flextool.engine.input._solve_state import ModelStatusError

    entities, values = _must_run(dict.fromkeys(range(1, 5), 1.0), steps=6)

    def spec(solves=None) -> dict:
        return _model(tiers([("a", 10.0, QUANTITY)]), solves=solves, clean={"p1": 40.0, "p2": 9.0},
                      extra=(list(entities), list(values)))

    (step,) = _run(spec(), tmp_path / "one").values()
    assert bought(step) == _approx({"p1": 4.0, "p2": 0.0})
    with pytest.raises(ModelStatusError, match="Add an expensive unlimited last tier"):
        _run(spec(CHAIN), tmp_path / "two")


@pytest.mark.parametrize("years, solves", [
    (YEARS, [("s1", ["p1", "p2"], {"realized_periods": array(["p1"])}), CHAIN[1]]),
    ({"p1": 0.0, "p2": 3.0}, CHAIN)])
def test_no_warning_when_every_solve_may_use_the_whole_quantity(tmp_path, caplog, years, solves):
    """s1 looks ahead over everything; or its period represents no years, so it has no part of the quantity."""
    _run(_model(tier_a(QUANTITY), years=years, solves=solves), tmp_path)
    assert _shared_lines(caplog) == []


def _forecasts(made: "tuple[str, ...]" = ("t005",), realized: "tuple[str, ...]" = ("p1",)) -> "tuple[list, list, dict]":
    """Entities, values and solve rows of a 1 MW wind unit with the forecasts high (0.5) and low (0.2) made at the steps
    *made*; the realized data, no wind, have weight 0, so they are no path.  *realized*: the solve's realized periods."""
    steps = [f"t{i:03d}" for i in range(1, sum(PERIODS["p2"]))]
    entities = [["unit", "wind", None], ["group", "sg", None], ["profile", "wp", None], ["group__unit", ["sg", "wind"], None],
                ["unit__outputNode", ["wind", "elec"], None], ["unit__node__profile", ["wind", "elec", "wp"], None]]
    series = pmap([(b, nested([(at, nested([(t, v) for t in steps if t >= at])) for at in times]))
                   for b, times, v in (("real", sorted({steps[0], *made}), 0.0), ("high", made, 0.5), ("low", made, 0.2))])
    values = [["unit", "wind", "existing", pack(1.0, "float"), "init"],
              ["unit", "wind", "efficiency", pack(1.0, "float"), "init"],
              ["unit__node__profile", ["wind", "elec", "wp"], "profile_method", pack("upper_limit", "str"), "init"],
              ["profile", "wp", "profile", pack(series, "map"), "init"],
              ["group", "sg", "include_stochastics", pack("yes", "str"), "init"]]
    of = {p: [t for t in made if first <= int(t[1:]) < first + hours] for p, (first, hours) in PERIODS.items()}
    branches = pmap([(p, nested([(b, nested([(at, nested([(is_real, weight)])) for at in times]))
                                 for b, is_real, weight in (("real", "yes", 0.0), ("high", "no", 1.0), ("low", "no", 3.0))]))
                     for p, times in of.items() if times])
    return entities, values, {"stochastic_branches": pack(branches, "map"), "realized_periods": array(realized),
                              "dispatch_realization_method": pack("within_solve", "str")}


def _with_wind(spec: dict) -> dict:
    spec["entity_alternatives"].append(["unit", ["wind"], "init", True])
    return spec


def test_every_forecast_path_has_the_whole_total(tmp_path):
    entities, values, rows = _forecasts()
    spec = _model(tier_a(QUANTITY), solves=[("st", ["p1", "p2"], rows)], extra=(entities, values))
    _with_wind(spec)
    (step,) = _run(spec, tmp_path).values()
    assert bought(step) == _approx({"p1": 4.0, "p2_high": THIRD, "p2_low": THIRD})


KNOWN_P2 = {"stochastic_branches": pack(pmap([("p2", nested([("real", nested([("t005", nested([("yes", 1.0)]))]))]))]), "map")}


def test_the_forecasts_of_a_finished_period_use_no_quota(tmp_path):
    entities, values, rows = _forecasts()
    spec = _with_wind(_model(tier_a(QUANTITY), solves=[("s0", ["p2"], KNOWN_P2), ("st", ["p1", "p2"], rows)],
                             extra=(entities, values)))
    before, step = _run(spec, tmp_path).values()
    assert bought(before) == _approx({"p2": 1.0})
    assert bought(step) == _approx({"p1": 2.0, "p2_high": 1.0, "p2_low": 1.6})


def test_the_realization_gets_the_part_that_its_stochastic_solve_had(tmp_path, caplog):
    entities, values, _rows = _forecasts(("t001", "t005"))
    rows = _forecasts(("t001",))[2]
    spec = _with_wind(_model(tier_a(QUANTITY), solves=[("st", ["p1", "p2"], rows), ("s2", ["p2"], KNOWN_P2)],
                             extra=(entities, values)))
    _plan, realization, later = _run(spec, tmp_path / "later").values()
    assert (bought(realization), bought(later)) == (_approx({"p1": 4.0}), _approx({"p2": THIRD}))
    must_run = _must_run(dict.fromkeys(range(1, 5), 1.0), steps=6)
    spec = _with_wind(_model(tiers([("a", 10.0, QUANTITY)]), solves=[("st", ["p1", "p2"], rows)], clean={"p1": 40.0, "p2": 9.0},
                             extra=(entities + must_run[0], values + must_run[1])))
    _plan, realization = _run(spec, tmp_path / "must_run").values()
    assert bought(realization) == _approx({"p1": 4.0})
    assert _shared_lines(caplog) == []


AHEAD = {**ROLLING, "rolling_solve_horizon": pack(6.0, "float")}


def _realized_rolls(steps: dict, solve: str) -> list[dict]:
    return [bought(step) for name, step in steps.items() if name.startswith(solve)]


def test_the_rolls_of_a_realization_solve_get_the_part_of_the_rolls_they_follow(tmp_path, caplog):
    entities, values, rows = _forecasts(("t001", "t003", "t005"), ("p1", "p2"))
    spec = _with_wind(_model(tier_a(QUANTITY), solves=[("st", ["p1", "p2"], {**rows, **AHEAD}), ("real", ["p1", "p2"], AHEAD)],
                             extra=(entities, values)))
    assert _realized_rolls(_run(spec, tmp_path), "real") == [
        _approx({"p1": 2.0}), _approx({"p1": 2.0}), _approx({"p2": THIRD})]
    assert _shared_lines(caplog) == []


def test_the_last_stage_of_a_market_design_gets_the_part_of_the_stages_before_it(tmp_path, caplog):
    design = {"solve_mode": pack("market_design", "str"), "market_stages": array(["da", "rt"])}
    day_ahead = {**AHEAD, "rolling_solve_jump": pack(6.0, "float")}
    spec = _model(tier_a(QUANTITY), solves=[("market", ["p1", "p2"], design), ("da", ["p1", "p2"], day_ahead),
                                            ("rt", ["p1", "p2"], ROLLING)])
    spec["parameter_values"] = [[*v[:3], array(["market"]), v[4]] if v[:3] == ["model", "flextool", "solves"] else v
                                for v in spec["parameter_values"]]
    assert _realized_rolls(_run(spec, tmp_path), "rt") == [
        _approx({"p1": 2.0}), _approx({"p1": 2.0}), _approx({"p2": THIRD})]
    assert _shared_lines(caplog) == []


# ---------------------------------------------------------------------------
# A ladder per period

TOTALS = {"p1": 8760.0, "p2": 21900.0}


def totals_of(totals: dict[str, float]) -> dict:
    return per_period({p: tier_a(q) for p, q in totals.items()})


def test_a_total_per_period(tmp_path, caplog):
    (step,) = _run(_model(totals_of(TOTALS)), tmp_path / "one").values()
    assert bought(step) == _approx({"p1": 2.0, "p2": 1.0})
    assert step.solution.obj == pytest.approx(963_600.0, rel=1e-9)
    steps = _run(_model(totals_of(TOTALS), solves=CHAIN), tmp_path / "two")
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 2.0}), _approx({"p2": 1.0})]
    assert _shared_lines(caplog) == []


def test_an_unused_total_moves_on(tmp_path):
    (step,) = _run(_model(totals_of(TOTALS), clean={"p1": 9.0, "p2": 30.0}), tmp_path).values()
    assert bought(step) == _approx({"p1": 0.0, "p2": 5.0 / 3.0})


def test_no_total_in_a_period_counts_its_purchases_later(tmp_path, caplog):
    """So over two solves the total of p2 is divided between p1 and p2, and the log says so."""
    ladder = totals_of({"p1": math.inf, "p2": QUANTITY})
    (step,) = _run(_model(ladder), tmp_path / "one").values()
    assert bought(step) == _approx({"p1": 4.0, "p2": THIRD})
    assert _shared_lines(caplog) == []
    steps = _run(_model(ladder, solves=CHAIN), tmp_path / "two")
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 2.0}), _approx({"p2": 1.0})]
    (line,) = _shared_lines(caplog)
    assert "shared by solves, each at most: of the total of p2: s1 40 %, s2 100 % ('coal')" in line


def test_the_log_gives_the_part_of_what_a_later_total_adds(tmp_path, caplog):
    periods = {**PERIODS, "p3": (7, 2)}
    steps = _run(_model(totals_of({"p1": 8760.0, "p2": math.inf, "p3": QUANTITY}), periods=periods,
                        years={**YEARS, "p3": 3.0}, clean={"p1": 9.0, "p2": 30.0, "p3": 25.0},
                        solves=[(f"s{k}", [f"p{k}"], {}) for k in (1, 2, 3)]), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 0.0}), _approx({"p2": 7.0 / 6.0}), _approx({"p3": 0.5})]
    (line,) = _shared_lines(caplog)
    assert "each at most: of what the total of p3 adds to that of p1: s2 50 %, s3 100 % ('coal')" in line


def test_the_log_gives_the_largest_part_of_the_rolls(tmp_path, caplog):
    steps = _run(_model(tier_a(QUANTITY), solves=[("s1", ["p1", "p2"], {**ROLLING, **BOTH[1][2]}),
                                                  ("s2", ["p1"], {})]), tmp_path)
    assert [bought(s) for s in steps.values()] == [
        _approx({"p1": 1.0}), _approx({"p1": 1.0}), _approx({"p2": 1.0}), _approx({"p1": 2.0})]
    (line,) = _shared_lines(caplog)
    assert "each at most: s1 60 %, s2 100 % ('coal')" in line


def test_the_price_of_the_period_applies(tmp_path):
    ladder = per_period({"p1": tier_a(TOTALS["p1"], 45.0), "p2": tier_a(TOTALS["p2"], 10.0)})
    (step,) = _run(_model(ladder), tmp_path).values()
    assert bought(step) == _approx({"p1": 0.0, "p2": 5.0 / 3.0})
    assert step.solution.obj == pytest.approx(1_051_200.0, rel=1e-9)


def test_rolls_of_a_period_share_what_it_adds(tmp_path):
    steps = _run(_model(totals_of({"p1": 4380.0, "p2": 17520.0}), solves=[("st", ["p1", "p2"], ROLLING)]), tmp_path)
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 0.5}), _approx({"p1": 0.5}), _approx({"p2": 1.0})]


def test_entries_of_periods_that_are_not_solved_have_no_effect(tmp_path):
    (step,) = _run(_model(totals_of(TOTALS), periods={"p2": PERIODS["p2"]}, clean={"p2": 30.0},
                          listed_years=YEARS), tmp_path / "later").values()
    assert bought(step) == _approx({"p2": 5.0 / 3.0})
    middle = {"periods": {"p1": PERIODS["p1"], "p3": PERIODS["p2"]}, "years": {"p1": 2.0, "p3": 3.0},
              "clean": {"p1": 40.0, "p3": 30.0}, "listed_years": {"p1": 2.0, "p2": 4.0, "p3": 3.0}}
    ladder = totals_of({"p1": 8760.0, "p2": 17520.0, "p3": 30660.0})
    (step,) = _run(_model(ladder, **middle), tmp_path / "middle").values()
    assert bought(step) == _approx({"p1": 2.0, "p3": 5.0 / 3.0})
    steps = _run(_model(ladder, solves=[("s1", ["p1"], {}), ("s3", ["p3"], {})], **middle), tmp_path / "chain")
    assert [bought(s) for s in steps.values()] == [_approx({"p1": 2.0}), _approx({"p3": 5.0 / 3.0})]


def test_the_order_of_the_totals_is_that_of_time(tmp_path):
    """Not that in which the run meets the periods."""
    periods = {**PERIODS, "p3": (7, 2)}
    solves = [("s1", ["p1", "p3"], {"realized_periods": array(["p1"])}),
              ("s2", ["p2", "p3"], {"realized_periods": array(["p2"])}), ("s3", ["p3"], {})]
    steps = _run(_model(totals_of({"p1": 10000.0, "p2": 20000.0, "p3": 30000.0}), periods=periods, solves=solves,
                        years={**YEARS, "p3": 3.0}, clean={**CLEAN, "p3": 25.0}), tmp_path / "ahead")
    part = 10000.0 / 13140.0
    assert [bought(s) for s in steps.values()] == [
        _approx({"p1": 10000.0 / 4380.0, "p3": part}), _approx({"p2": part, "p3": part}), _approx({"p3": part})]
    steps = _run(_model(totals_of(TOTALS), solves=CHAIN[::-1]), tmp_path / "back")
    assert [bought(s) for s in steps.values()] == [_approx({"p2": 1.0}), _approx({"p1": 2.0})]
    steps = _run(_model(totals_of({"p2": 13140.0, "p1": 21900.0}), solves=CHAIN[::-1]), tmp_path / "listed")
    assert [bought(s) for s in steps.values()] == [_approx({"p2": 1.0}), _approx({"p1": 2.0})]


@pytest.mark.parametrize("method, quantity", [("price_ladder_cumulative", QUANTITY), ("price_ladder_annual", 7300.0)])
def test_a_tier_is_sold_only_in_the_periods_that_list_it(tmp_path, method, quantity):
    """The annual quantity 7 300 MWh is 7 300 · 2/8760 = 5/3 MWh in the 2 h of p2, as the cumulative one."""
    ladder = per_period({"p1": tiers([("b", 60.0, math.inf)]), "p2": tier_a(quantity)})
    (step,) = _run(_model(ladder, method=method), tmp_path).values()
    assert bought(step) == _approx({"p2": 5.0 / 3.0})
    assert bought(step, "b") == _approx({"p1": 0.0, "p2": 0.0})
    # p1: 4 h of clean at 40; p2: 5/3 MWh at 10 and 1/3 at 30.
    assert step.solution.obj == pytest.approx(160.0 * 4380.0 + 80.0 / 3.0 * 13140.0, rel=1e-9)


def test_a_forecast_with_a_ladder_of_its_own(tmp_path):
    entities, values, rows = _forecasts()
    ladder = per_period({"p1": tier_a(math.inf), "p2": tier_a(QUANTITY), "p2_high": tier_a(13140.0)})
    spec = _model(ladder, solves=[("st", ["p1", "p2"], rows)], extra=(entities, values))
    _with_wind(spec)
    (step,) = _run(spec, tmp_path).values()
    assert bought(step) == _approx({"p1": 3.0, "p2_high": 0.0, "p2_low": 2.0 * THIRD})


def test_a_total_that_falls_is_an_input_error(tmp_path):
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError) as err:
        _run(_model(totals_of({"p1": 21900.0, "p2": 8760.0}), solves=CHAIN), tmp_path)
    assert str(err.value).startswith("commodity 'coal', parameter 'price_ladder_cumulative': the quantity of tier 'a' "
                                     "falls from 21900 (p1) to 8760 (p2). ")


EMPTY = {"type": "map", "index_type": "str", "data": []}


def test_an_empty_map_gives_nothing(tmp_path):
    """An empty map cancels what a lower alternative gives: as the ladder of a period that is not solved it has no
    effect, and as a tier or a quantity it gives no tier in that period (p1 buys no ``a``) and no total."""
    (step,) = _run(_model(per_period({"p1": EMPTY, "p2": tier_a(QUANTITY)}), periods={"p2": PERIODS["p2"]},
                          clean={"p2": 30.0}, listed_years=YEARS), tmp_path / "period").values()
    assert bought(step) == _approx({"p2": 5.0 / 3.0})
    no_tier = pmap([("a", EMPTY), ("b", nested([("price", 60.0), ("quantity", EMPTY)]))], index_name="tier")
    (step,) = _run(_model(per_period({"p1": no_tier, "p2": tier_a(QUANTITY)})), tmp_path / "tier").values()
    assert bought(step) == _approx({"p2": 5.0 / 3.0})


@pytest.mark.parametrize("ladder, message", [
    (per_period({"p2": tier_a(QUANTITY)}), "no ladder for period 'p1'"),
    (per_period({"p1": EMPTY, "p2": tier_a(QUANTITY)}), "no ladder for period 'p1'"),
    (per_period({"p1": pmap([("a", EMPTY)], index_name="tier"), "p2": tier_a(QUANTITY)}), "no ladder for period 'p1'"),
    (pmap([]), "commodity 'coal' has price_method='price_ladder_cumulative' but no 'price_ladder_cumulative' value"),
    (pmap([("a", nested([("price", None), ("quantity", 5.0)]))], index_name="tier"),
     "tier 'a' of commodity 'coal' has a quantity but no price"),
])
def test_a_solved_period_needs_tiers_and_a_tier_a_price(tmp_path, ladder, message):
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError) as err:
        _run(_model(ladder), tmp_path)
    assert message in str(err.value)
