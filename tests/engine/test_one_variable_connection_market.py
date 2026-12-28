"""A connection with one signed flow (``no_losses_no_variable_cost``, a DC power-flow line) trades at a commodity node as a
*regular* line without losses does: what it takes there is bought and emits, what it gives is sold and removes CO2,
whichever of its two nodes the commodity node is.

The signed flow is two columns, ``v_flow − v_flow_back``.  From 4.0.0 to 4.8.1 the prices, the price ladders, the CO2 price
and the CO2 caps read ``v_flow`` alone: from the connection's second node energy was free, at its first node a sale earned
nothing.

Model: ``lossless_2way`` of ``tests.json``.  ``line`` (200 MW) joins node lw, with the inflow of each case, to ``mkt``, a node
of commodity ``power``.  Balance penalties 1 000 CUR/MWh.  A solve of n steps of 1 h stands for 8 760 h a year, so each step for
8 760 / n.  Every case holds for a *regular* line and for the lossless one written either way.

A profile limits the signed flow, from the first node to the second.  In the same releases it limited ``v_flow`` alone, so the
reverse flow could cancel a *lower_limit* or *fixed* profile, and flow both ways at once could avoid a profile fee.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tests.db_utils import b64, b64_map
from tests.engine._unit_db import RunCache, inactive, write_run_outputs

pytestmark = pytest.mark.solver

LOSSLESS = "no_losses_no_variable_cost"
#: ``{case: (transfer_method, first node, second node)}``.
LINES = {"regular": ("regular", "lw", "mkt"), "lossless": (LOSSLESS, "lw", "mkt"),
         "lossless_from_market": (LOSSLESS, "mkt", "lw"), "one_way": ("unidirectional", "lw", "mkt")}
SOLVE = "lossless_2way_solve"
CO2 = 0.5       # t/MWh of the commodity in the CO2 cases
_RUNS = RunCache()

#: The *regular* line shows that the hand values are those of an ordinary line: at night, since only the others can break.
every_line = pytest.mark.parametrize(
    "line", [pytest.param("regular", marks=pytest.mark.nightly_heavy), "lossless", "lossless_from_market"])


def time_steps(*inflow: float) -> list:
    """One hour per value: the inflow of lw at t0001, t0002, …"""
    hours = {f"t{i:04d}": float(x) for i, x in enumerate(inflow, 1)}
    return [["timeline", "y2020", "timestep_duration", b64_map(dict.fromkeys(hours, 1.0), "time")],
            ["timeset", "lossless2step", "timeset_duration", b64_map({"t0001": float(len(hours))}, "time")],
            ["node", "lw", "inflow", b64_map(hours, "time")]]


def rolls_of_two_hours() -> list:
    """Every hour is seen twice, and realized by the roll that it begins."""
    return [["solve", SOLVE, p, b64(v)] for p, v in (("solve_mode", "rolling_window"), ("rolling_solve_horizon", 2.0),
                                                     ("rolling_solve_jump", 1.0))]


def ladder(kind: str, *tiers: tuple[float, float]) -> list:
    rows = [[str(i), {"type": "map", "index_type": "str", "rank": 1, "index_name": "field",
                      "data": [["price", price], ["quantity", quantity]]}] for i, (price, quantity) in enumerate(tiers, 1)]
    return [["commodity", "power", "price_method", b64(f"price_ladder_{kind}")],
            ["commodity", "power", f"price_ladder_{kind}",
             b64({"index_type": "str", "rank": 2, "index_name": "tier", "data": rows}, "map")]]


def co2_group(**values) -> list:
    return [["commodity", "power", "co2_content", b64(CO2)], *(["group", "co2g", p, b64(v)] for p, v in values.items())]


def solved(tmp_path_factory, line: str, values: list, *, entities: list = (), out: bool = True):
    """``(steps, folder of its written results)`` of the case over *line*."""
    method, first, second = LINES[line]
    rows = [inactive("connection", "ll"), inactive("node", "le"), ["node", "mkt", "node_type", b64("commodity")],
            ["node", "lw", "penalty_up", b64(1000.0)], ["node", "lw", "penalty_down", b64(1000.0)],
            ["connection", "line", "transfer_method", b64(method)], ["connection", "line", "existing", b64(200.0)],
            ["connection", "line", "efficiency", b64(1.0)], *values]
    rows = list({(cls, str(entity), par): [cls, entity, par, value] for cls, entity, par, value in rows}.values())
    names = [["node", "mkt", None], ["commodity", "power", None], ["commodity__node", ["power", "mkt"], None],
             ["connection", "line", None], ["connection__node__node", ["line", first, second], None], *entities]
    if any(entity == "co2g" for _cls, entity, *_rest in values):
        names += [["group", "co2g", None], ["group__node", ["co2g", "mkt"], None]]
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt="line_to_market", values=rows, entities=names,
                                      base_chain=["Base", "lossless_2way"], results=out)
    assert all(step.solution.optimal for step in steps.values())
    return steps, write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp("out")) if out else None


def objectives(steps: dict, per_step: float) -> list[float]:
    """The objective of each solve, in CUR per hour of its steps."""
    return [step.solution.obj / per_step for step in steps.values()]


def costs(folder: Path) -> dict[str, float]:
    """``{cost: M CUR}`` of the whole run, without the zeros (a column is named ``('<scenario>', '<cost>')``)."""
    total = pd.read_parquet(folder / "costs_discounted_d_p.parquet").select_dtypes("number").sum()
    return {column.split("'")[-2]: value for column, value in total.items() if abs(value) > 1e-9}


def check_costs(folder: Path, line: str, expected: dict[str, float]) -> None:
    """The cost tables of the run.  A *regular* line may send energy both ways at once, at no gain: there only purchase and
    sale together are determined."""
    got = costs(folder)
    if line == "regular":
        for table in (got, expected := dict(expected)):
            table["commodity_cost"] = table.get("commodity_cost", 0.0) + table.pop("commodity_sales", 0.0)
    assert got == pytest.approx(expected)


def tonnes(folder: Path) -> float:
    """The CO2 of the run's periods in the results, t/a added up."""
    return pd.read_parquet(folder / "CO2_d.parquet").select_dtypes("number").to_numpy().sum()


# ---------------------------------------------------------------------------
# Price
# ---------------------------------------------------------------------------


@every_line
def test_price(tmp_path_factory, line: str) -> None:
    """lw sells 100 MW at 10 and buys 100 MW at 30: 3 000 − 1 000 CUR/h, times 4 380 h.  Before: −5 000 and 3 000."""
    steps, out = solved(tmp_path_factory, line, [*time_steps(100, -100),
                                                 ["commodity", "power", "price", b64_map({"t0001": 10.0, "t0002": 30.0}, "time")]])
    assert objectives(steps, 4380.0) == pytest.approx([2000.0])
    check_costs(out, line, {"commodity_cost": 13.14, "commodity_sales": -4.38})


@pytest.mark.parametrize("line", ["lossless", "lossless_from_market"])
def test_price_over_a_dc_power_flow_line(tmp_path_factory, line: str) -> None:
    """:func:`test_price` over a line of a ``dc_power_flow_with_angles`` group."""
    dc = [["group", "dcnet", "transfer_method", b64("dc_power_flow_with_angles")], ["group", "dcnet", "reference_node", b64("lw")],
          ["group", "dcnet", "base_MVA", b64(100.0)], ["connection", "line", "reactance", b64(0.1)],
          ["connection", "line", "transfer_method", b64("regular")]]
    steps, _out = solved(
        tmp_path_factory, line, [*time_steps(100, -100), *dc,
                                 ["commodity", "power", "price", b64_map({"t0001": 10.0, "t0002": 30.0}, "time")]],
        entities=[["group", "dcnet", None], *(["group__node", ["dcnet", n], None] for n in ("lw", "mkt"))], out=False)
    assert objectives(steps, 4380.0) == pytest.approx([2000.0])


@pytest.mark.parametrize("line, per_hour", [("lossless", 1000.0), ("lossless_from_market", 4000.0)])
def test_price_per_tonne(tmp_path_factory, line: str, per_hour: float) -> None:
    """lw in MWh, mkt in t: ``efficiency`` 0.5 converts, 0.5 t per MWh towards mkt and 0.5 MWh per t towards lw.  So the 100
    MWh sold at 10 and bought at 30 are 50 t each, 1 500 − 500, or 200 t each, 6 000 − 2 000 CUR/h."""
    steps, _out = solved(tmp_path_factory, line, [
        *time_steps(100, -100), ["commodity", "power", "price", b64_map({"t0001": 10.0, "t0002": 30.0}, "time")],
        ["node", "lw", "unit_of_measure", b64("MWh")], ["node", "mkt", "unit_of_measure", b64("t")],
        ["connection", "line", "efficiency", b64(0.5)]], out=False)
    assert objectives(steps, 4380.0) == pytest.approx([per_hour])


@pytest.mark.parametrize("kind", ["annual", "cumulative"])
@every_line
def test_price_ladder_over_rolls(tmp_path_factory, line: str, kind: str) -> None:
    """Each MW for one of the four hours is 2 190 MWh a year; tier 1 sells 200 of them at 10, tier 2 the rest at 50.  lw needs
    100, has 60 left, needs 100 and 60: 200 net.  Two hours reach half of tier 1, three 150, four all of it.  The rolls buy, net:
    100 − 60 = 40 of 100; −60 + 100 = 40 of 150 − 100; 100 + 60 = 160 of 200 − 40; 60 of 200 − 140.  All in tier 1."""
    steps, out = solved(tmp_path_factory, line, [*time_steps(-100, 60, -100, -60), *rolls_of_two_hours(),
                                                 *ladder(kind, (10.0, 200 * 2190.0), (50.0, 1e30))])
    assert objectives(steps, 2190.0) == pytest.approx([400.0, 400.0, 1600.0, 600.0])
    check_costs(out, line, {"commodity_cost": 200 * 10 * 2190 / 1e6})


# ---------------------------------------------------------------------------
# CO2
# ---------------------------------------------------------------------------


@every_line
def test_co2_price(tmp_path_factory, line: str) -> None:
    """lw sells 100 MW and buys 50 at 20 CUR/MWh, with 0.5 t/MWh at 100 CUR/t: −50 · 20 − 25 · 100 = −3 500 CUR/h."""
    steps, out = solved(tmp_path_factory, line, [
        *time_steps(100, -50), ["commodity", "power", "price", b64(20.0)], *co2_group(co2_method="price", co2_price=100.0)])
    assert objectives(steps, 4380.0) == pytest.approx([-3500.0])
    check_costs(out, line, {"commodity_cost": 4.38, "commodity_sales": -8.76, "co2": -10.95})
    assert tonnes(out) == pytest.approx(-25 * 4380.0)


@every_line
def test_co2_without_a_group_is_reported(tmp_path_factory, line: str) -> None:
    """150 MWh bought in two hours, at 0.5 t/MWh, with no CO2 group: 75 · 4 380 t."""
    _steps, out = solved(tmp_path_factory, line, [
        *time_steps(-100, -50), ["commodity", "power", "price", b64(20.0)], ["commodity", "power", "co2_content", b64(CO2)]])
    assert tonnes(out) == pytest.approx(75 * 4380.0)
    check_costs(out, line, {"commodity_cost": 150 * 20 * 4380 / 1e6})


@pytest.mark.parametrize("cap", ["annual", "cumulative"])
@every_line
def test_a_cap_binds_when_only_the_line_emits(tmp_path_factory, line: str, cap: str) -> None:
    """The cap holds 100 MWh of the 150 that lw needs in two hours: 100 · 20 + 50 · 1 000 CUR/h."""
    steps, out = solved(tmp_path_factory, line, [
        *time_steps(-100, -50), ["commodity", "power", "price", b64(20.0)],
        *co2_group(co2_method=cap, **{f"co2_max_{cap}": 100 * CO2 * 4380.0})])
    assert objectives(steps, 4380.0) == pytest.approx([52000.0])
    assert tonnes(out) == pytest.approx(100 * CO2 * 4380.0)


@pytest.mark.parametrize("cap", ["annual", "cumulative"])
@every_line
def test_a_cap_over_rolls_counts_what_was_bought_less_what_was_sold(tmp_path_factory, line: str, cap: str) -> None:
    """A cap of 200 MWh, by hours reached as in :func:`test_price_ladder_over_rolls`; lw needs 100, has 60, needs 100 and 160; a MWh
    not served costs 1 000, in the last hour 900.  The rolls buy, net: 40; 40; 160 of the 260 (100 · 900 more); 60 of the 160
    (100 · 900 more).  At 20 CUR/MWh: 800, 800, 93 200, 91 200 CUR/h.  The run emits exactly the cap."""
    steps, out = solved(tmp_path_factory, line, [
        *time_steps(-100, 60, -100, -160), *rolls_of_two_hours(), ["commodity", "power", "price", b64(20.0)],
        ["node", "lw", "penalty_up", b64_map({"t0001": 1000.0, "t0002": 1000.0, "t0003": 1000.0, "t0004": 900.0}, "time")],
        *co2_group(co2_method=cap, **{f"co2_max_{cap}": 200 * CO2 * 2190.0})])
    assert objectives(steps, 2190.0) == pytest.approx([800.0, 800.0, 93200.0, 91200.0])
    check_costs(out, line, {"commodity_cost": 260 * 20 * 2190 / 1e6, "commodity_sales": -60 * 20 * 2190 / 1e6,
                            "upward slack penalty": 100 * 900 * 2190 / 1e6})
    assert tonnes(out) == pytest.approx(200 * CO2 * 2190.0)


def two_solves(first_holds: list[str]) -> list:
    """Solve ``s1`` realizes p2020 (t0001, t0002) and holds the periods *first_holds*, then ``s2`` realizes p2025 (t0003, t0004)."""
    timesets = {"p2020": "early", "p2025": "late"}
    rows = [["model", "flexTool", "solves", b64(["s1", "s2"])]]
    for timeset, start in (("early", "t0001"), ("late", "t0003")):
        rows += [["timeset", timeset, "timeline", b64("y2020")],
                 ["timeset", timeset, "timeset_duration", b64_map({start: 2.0}, "time")]]
    for solve, held, realized in (("s1", first_holds, "p2020"), ("s2", ["p2025"], "p2025")):
        rows += [["solve", solve, "solve_mode", b64("single_solve")],
                 ["solve", solve, "period_timeset", b64_map({p: timesets[p] for p in held})],
                 ["solve", solve, "years_represented", b64_map(dict.fromkeys(held, 1.0))],
                 ["solve", solve, "realized_periods", b64([realized])]]
    return rows


TWO_SOLVES = [["solve", "s1", None], ["solve", "s2", None], ["timeset", "early", None], ["timeset", "late", None]]


@every_line
def test_a_cumulative_cap_over_two_solves(tmp_path_factory, line: str) -> None:
    """A cumulative cap of 300 MWh over two periods of a year.  p2020: 60 sold and 150 bought, 90 net, within its half of the cap
    (150): 1 800 CUR/h.  p2025 needs 250 and has 300 − 90 = 210 left: 210 · 20 + 40 · 1 000 = 44 200 CUR/h.  With the purchase left
    out nothing would be short, with the sale left out 100."""
    steps, out = solved(tmp_path_factory, line, [
        *time_steps(60, -150, -150, -100), *two_solves(["p2020"]), ["commodity", "power", "price", b64(20.0)],
        *co2_group(co2_method="cumulative", co2_max_cumulative=300 * CO2 * 4380.0)], entities=TWO_SOLVES)
    assert objectives(steps, 4380.0) == pytest.approx([1800.0, 44200.0])
    assert tonnes(out) == pytest.approx(300 * CO2 * 4380.0)


@every_line
def test_a_solve_does_not_count_on_removal_over_the_line_that_another_solve_realizes(tmp_path_factory, line: str) -> None:
    """A cumulative cap of 100 MWh.  s1 sees that lw gives 200 MWh back in p2025, which s2 realizes: p2020 may still buy only 100 of its
    150, so s1 costs 100 · 20 + 50 · 1 000 − 200 · 20 = 48 000 CUR/h (without the limit on what it realizes itself −1 000).  s2
    gives the 200 back: −4 000."""
    steps, out = solved(tmp_path_factory, line, [
        *time_steps(-100, -50, 100, 100), *two_solves(["p2020", "p2025"]), ["commodity", "power", "price", b64(20.0)],
        *co2_group(co2_method="cumulative", co2_max_cumulative=100 * CO2 * 4380.0)], entities=TWO_SOLVES)
    assert objectives(steps, 4380.0) == pytest.approx([48000.0, -4000.0])
    assert tonnes(out) == pytest.approx((100 - 200) * CO2 * 4380.0)


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------


def with_profile(share: float, method: str, **fees: float) -> list:
    return [["profile", "share", "profile", b64_map({"t0001": share, "t0002": share}, "time")],
            *(["connection__profile", ["line", "share"], p, b64(v)] for p, v in {"profile_method": method, **fees}.items())]


PROFILE = [["profile", "share", None], ["connection__profile", ["line", "share"], None]]
one_direction = pytest.mark.parametrize("line", [pytest.param("one_way", marks=pytest.mark.nightly_heavy), "lossless"])


@pytest.mark.parametrize("method, sent, short, spilled", [("lower_limit", 160, 10, 0), ("fixed", 120, 10, 40)])
@one_direction
def test_a_profile_holds_the_signed_flow(tmp_path_factory, line: str, method: str, sent: int, short: int, spilled: int) -> None:
    """0.3 of 200 MW is 60.  lw has 100 and then 50 MW, sold at 20.  *lower_limit*: it sends 100, and 60 of which 10 are not there.
    *fixed*: 60 and 60, so 40 are spilled first and 10 are short then.  At 1 000 CUR per MWh short or spilled: 6 800 and 47 600."""
    steps, _out = solved(tmp_path_factory, line, [*time_steps(100, 50), ["commodity", "power", "price", b64(20.0)],
                                                  *with_profile(0.3, method)], entities=PROFILE, out=False)
    assert objectives(steps, 4380.0) == pytest.approx([(short + spilled) * 1000 - sent * 20])


@one_direction
def test_a_profile_fee_counts_the_signed_flow(tmp_path_factory, line: str) -> None:
    """An *upper_limit* of 100 MW with a fee of 40 CUR per MWh below it; the market charges 5 for a MWh that it takes, spilling costs
    2.  Sending is cheaper than spilling and paying the fee: 100, and 50 with 50 below.  150 · 5 + 50 · 40 = 2 750 CUR/h."""
    steps, out = solved(tmp_path_factory, line, [
        *time_steps(100, 50), ["commodity", "power", "price", b64(-5.0)], ["node", "lw", "penalty_down", b64(2.0)],
        *with_profile(0.5, "upper_limit", fee_below=40.0)], entities=PROFILE)
    assert objectives(steps, 4380.0) == pytest.approx([2750.0])
    assert sorted(costs(out).values()) == pytest.approx([150 * 5 * 4380 / 1e6, 50 * 40 * 4380 / 1e6])
