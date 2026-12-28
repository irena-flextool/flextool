"""The existing capacity of a ``reinvest_automatic`` entity reaches its end of life and is replaced; retiring it
avoids every replacement still to come (``_existing_salvage.existing_salvage`` /
``_retire_settlement.chain_retirement_costs``), on hand-derived cases.

Model: ``tests.json``, the single solve over p2020 … p2035 (5-year periods, run years 0, 5, 10, 15, horizon end
20), with a unit per case side by side (:data:`PLANTS`): existing capacity of age 0, lifetime_method reinvest_automatic, lifetime_technical L = 10,
invest_method retire_no_limit (retirement only), discount_rate r = 5 %, social_discount_rate i = 5 %,
discount_offset_investment 1, discount_offset_operations 0.5.  The existing plant serves [0, 10); its replacement,
online in p2030 at the values of p2030, serves [10, 20).  Per MW, v = 1/(1+i), C = 1000·invest_cost,
S = 1000·net_salvage_value::

    A = C·r/(1 − (1+r)^−10),  S[a, b) = Σ_{y=a}^{b−1} v^(y+1),  D(t) = v^t
    a_x = S·(1+r)^−10·r/(1 − (1+r)^−10)  (the existing plant's level salvage credit over its 10 years)

The objective's retirement term is −v_divest·unitsize·(divest_salvage + lifetime fixed cost saved); the tests read
``ed_divest_salvage`` (the saving of a retired MW, fixed cost apart):

* invest_cost 400, no salvage: a retirement before p2030 (the existing plant in service) or at p2030 (the
  replacement's own start: never bought) avoids the replacement, A·S[10, 20) = C·v^10 = 245 565.30; one in p2035
  (the replacement at m = 5) pays its contract as it ran, A·S[10, 15) + D(15)·B(5), and gives its price back,
  A·S[10, 20): at r = i both are C·v^10, saving 0.
* no invest_cost, net_salvage_value 200 (the replacement is free and keeps the salvage value, the owner's rule):
  retiring in p2025 receives S·D(5), gives back the existing plant's credits a_x·S[0, 10) = S·v^10 and the free
  replacement's salvage credit −a_x·S[10, 20) = −S·v^20: saving S·(v^5 − v^10 − v^20) = −41 455.31 (a cost).
* no invest_cost, no salvage, fixed_cost 10: no settlement at all (the retirement saves its fixed cost only).
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import b64, make_db, utf8
from tests.engine.test_chain_costs import MEGA, _no_battery_invest, _row, _solve_case
from tests.engine.test_user_constraint_capacity_terms import CHAIN, SINGLE

pytestmark = pytest.mark.solver

R = 0.05
V = 1.0 / 1.05
MODEL = [["model", "flexTool", "social_discount_rate", b64(R, "float")],
         ["model", "flexTool", "discount_offset_investment", b64(1.0, "float")]]


def ann(r: float, n: float) -> float:
    return r / (1.0 - (1.0 + r) ** -n)


def span(a: int, b: int) -> float:
    return sum(V ** (y + 1) for y in range(a, b))


def _unit(name: str, **more) -> tuple[list, list]:
    values = {"efficiency": 1.0, "existing": 100.0, "discount_rate": R, "invest_cost": 0.0, "fixed_cost": 0.0,
              "invest_method": "retire_no_limit", "lifetime_method": "reinvest_automatic", "lifetime_technical": 10.0, **more}
    return ([["unit", name, None], ["unit__outputNode", [name, "west"], None]],
            [["unit", name, k, b64(v)] for k, v in values.items()])


#: ``gain``: its salvage value discounted at r over its life (S·1.05^−10 = 122 782.65 for S 200 000) exceeds its cost C
#: 100 000.  ``rounded_*``: one year of the existing plant remains.
PLANTS = {"priced": dict(existing=110.0, invest_cost=400.0), "free_salvage": dict(existing=120.0, net_salvage_value=200.0),
          "free": dict(existing=130.0, fixed_cost=10.0), "gain": dict(existing=140.0, invest_cost=100.0, net_salvage_value=200.0),
          **{f"rounded_{m}": dict(existing=mw, net_salvage_value=300.0, lifetime_technical=30.0, age_at_model_start=29.0,
                                  end_of_life_method=f"{m}_seam") for m, mw in (("next", 150.0), ("closest", 160.0))}}


@pytest.fixture(scope="module")
def plants(tmp_path_factory):
    """``(FlexData, warnings)`` of the solve with :data:`PLANTS`."""
    units = [_unit(name, **values) for name, values in PLANTS.items()]
    url, scen = make_db(tmp_path_factory, alt="er_plants", base_chain=_no_battery_invest(SINGLE),
                        entities=[row for ents, _ in units for row in ents], values=MODEL + [row for _, vals in units for row in vals])
    with capture_coded() as log:
        (step,) = run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("er_plants_w"), keep_solutions=True).values()
    return step.flex_data, log


def _by_period(param, unit: str) -> dict[str, float]:
    frame = utf8(param.frame).filter(pl.col("e") == unit)
    return dict(zip(frame["d"].to_list(), frame["value"].to_list()))


def _assert_avoids_its_replacement(fd) -> None:
    a = 400_000.0 * ann(R, 10.0)
    avoided = a * span(10, 20)
    assert avoided == pytest.approx(400_000.0 * V ** 10, rel=1e-12)
    assert avoided == pytest.approx(245_565.30, abs=0.01)
    got = _by_period(fd.ed_divest_salvage, "priced")
    assert got["p2020"] == pytest.approx(avoided, rel=1e-12)
    assert got["p2025"] == pytest.approx(avoided, rel=1e-12)
    assert got["p2030"] == pytest.approx(avoided, rel=1e-12)
    assert got.get("p2035", 0.0) == pytest.approx(0.0, abs=1e-6)


def test_retiring_existing_capacity_avoids_its_priced_replacement(plants) -> None:
    _assert_avoids_its_replacement(plants[0])


def test_free_replacement_keeps_its_salvage_value(plants) -> None:
    s = 200_000.0
    a_x = s * 1.05 ** -10 * ann(R, 10.0)
    assert a_x == pytest.approx(15_900.91, abs=0.01)
    assert a_x * span(0, 10) == pytest.approx(s * V ** 10, rel=1e-12)
    want = s * V ** 5 - a_x * span(0, 10) - a_x * span(10, 20)
    assert want == pytest.approx(s * (V ** 5 - V ** 10 - V ** 20), rel=1e-12)
    assert want == pytest.approx(-41_455.31, abs=0.01)
    assert _by_period(plants[0].ed_divest_salvage, "free_salvage")["p2025"] == pytest.approx(want, rel=1e-12)


def test_free_replacement_without_salvage_has_no_settlement(plants) -> None:
    """The retirement saves the fixed cost of every period from its own on (10 · 1000 a year at the middle of
    the year): p2025 10 000·Σ_{y=5..19} v^(y+0.5) = 83 335.72, p2030 48 575.42; nothing else."""
    fd, _ = plants
    assert not any(_by_period(fd.ed_divest_salvage, "free").values())
    saved = _by_period(fd.ed_lifetime_fixed_cost_divest, "free")
    assert saved["p2025"] == pytest.approx(10_000.0 * sum(V ** (y + 0.5) for y in range(5, 20)), rel=1e-12)
    assert saved["p2025"] == pytest.approx(83_335.72, abs=0.01)
    assert saved["p2030"] == pytest.approx(48_575.42, abs=0.01)


@pytest.mark.parametrize("kind, chain", [("single", SINGLE), ("chain", CHAIN)], ids=["single", "chain"])
def test_replacement_is_reported_as_investment_pre_existing(tmp_path_factory, kind, chain) -> None:
    """invest_cost 400, coal_plant's 500 MW kept (no retirement option): the replacement is reported in p2030, the period it
    comes online, as 500 · A·S[10, 20) (M CUR), and annualized as that event divided by p2030's investment factor
    S[10, 15) (nothing in p2035); the same in the chain of solves as in the single solve (the run's existing chain
    is placed once).  Beside it stands ``priced``: retiring it avoids its replacement in this model too, where no unit has
    a net_salvage_value (in that of :data:`PLANTS` others have one)."""
    event = 500.0 * 400_000.0 * ann(R, 10.0) * span(10, 20)
    _, values = _unit("coal_plant", existing=500.0, efficiency=0.4, invest_cost=400.0, invest_method="not_allowed")
    ents, priced = _unit("priced", **PLANTS["priced"])
    solved = _solve_case(tmp_path_factory, f"er_report_{kind}", MODEL + values + priced, _no_battery_invest(chain), entities=ents)
    if kind == "single":
        (step,) = solved.steps.values()
        _assert_avoids_its_replacement(step.flex_data)
    results = solved.costs()
    for table, want in (("cost_unit_discounted__d", event), ("cost_unit_annualized__d", event / span(10, 15))):
        got = {d: _row(results[table], d)["investment pre-existing"] * MEGA for d in ("p2020", "p2025", "p2030", "p2035")}
        assert got == pytest.approx({"p2020": 0.0, "p2025": 0.0, "p2030": want, "p2035": 0.0}, rel=1e-7, abs=1e-6), table


def test_only_a_free_replacement_with_salvage_is_named(plants) -> None:
    """A replacement without an invest_cost keeps its salvage value: one warning names those units, not a priced one, even
    when it gains (``gain``; the owner's rule: no cap and no warning on a priced replacement), nor one without a salvage
    value.  Each unit replaced within the horizon is noted."""
    _, log = plants
    assert len(log.lines("W-0528")) == 1
    assert sorted(log.names("W-0528")) == ["free_salvage", "rounded_closest", "rounded_next"]
    assert set(log.names("W-0520")) >= {"priced", "free_salvage", "free", "gain"}
    assert log.detail("W-0520", "free_salvage").startswith("replaced from year 10 of the run")


@pytest.mark.parametrize("method", ["next", "closest"])
def test_existing_plant_credit_of_a_rounded_life(plants, method) -> None:
    """lifetime 30, age 29, salvage 300: one year of the existing plant remains.  next_seam rounds its end to year 5:
    it serves 5 years and its credits sum to its salvage once, S·v^5 = 235 057.85 (D(5) of the salvage at its
    rounded end of life).  closest_seam rounds it to the run start: it serves no period and holds no credit; its
    replacement serves from the run start."""
    lines = plants[0].edl_existing_credit_lines
    credits = lines.filter(pl.col("e").cast(pl.Utf8) == f"rounded_{method}")["value"].to_list()
    if method == "closest":
        assert not credits
        return
    assert -sum(credits) == pytest.approx(300_000.0 * V ** 5, rel=1e-12)
    assert 300_000.0 * V ** 5 == pytest.approx(235_057.85, abs=0.01)
