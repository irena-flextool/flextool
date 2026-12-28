"""Commodity price ladders in stochastic solves (#32, #41).

#32: a ladder purchase is an operating cost, so in a stochastic solve it carries the probability of its
period's branch (``pdt_branch_weight``, the weight in ``op_factor``), like every other operating cost.
Before the fix every branch counted in full.

#41: the forecast branch periods of a stochastic solve (``period1_upper``, …) are minted per solve, so no
ladder row can be authored for them.  They use the annual ladder of their anchor period (price and tier
quantity together); before the fix purchases in the branches had no price and no tier limit.

#59: a rolling chain's carried realized MWh per tier (``p_ladder_cum_realized_mwh``, populated from the
realized timeline by ``commodity_realized_increment``) is only ever keyed under the REAL period name — the
realized branch keeps the real name, so ``v_trade`` there already is its purchase, but a forecast branch
period of the SAME year has no row of its own there either.  ``_eq_tier_cap_annual`` must give it the
anchor's carried value, the same way it already does for ``p_period_share`` / ``p_f_d_k`` (#89); a
dispatch-parent solve that has an auto-spawned realized-dispatch sibling (OC1 separate_dispatch) must
add none of its own degenerate contribution either — the sibling re-solves the same hours for real and
carries that forward instead.

Vehicle: ``2_day_stochastic_dispatch`` of ``tests/fixtures/stochastics.json`` (one real period ``period1`` = the
period label, which has no dispatch, and four forecast branch periods; a forecasts-only fan).  Each case is a system of
its own beside the others (:func:`_system`): a town of 100 MW, a wind plant of 100 MW and a plant of efficiency 0.8
that burns a commodity of its own, priced flat or by a ladder.  Hand values: a branch buys what its wind (the fixture's
series, with sum W over the 48 h) leaves of the demand, 100 · (48 − W) / 0.8 MWh (:data:`BOUGHT`), so every branch
buys another amount; the two days stand for a year (``years_represented`` 1), a factor of 365 / 2 on each cost, and a
branch has its share of the weights.  The rolling tests use ``1_week_rolling_wind``.  Databases are built from the JSON
fixture (never a checked-in ``.sqlite``); the stochastic branch weights are rewritten in the ``stochastic_branches`` map
for the skewed model.
"""
from __future__ import annotations

import base64
import json
import math
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from tests.db_utils import named_apart
from tests.engine._lp_rows import lp_by_name, row_bounds
from tests.engine._unit_db import b64, build, make_db, run, utf8

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCHASTICS_JSON = REPO_ROOT / "tests" / "fixtures" / "stochastics.json"
CHAIN_2DAY = ["base", "init", "system", "2day"]
CHAIN_ROLL = ["init", "base", "system", "1week_rolling"]
BRANCHES = ("realized", "upper", "lower", "mid")
BRANCH_PERIODS = tuple(f"period1_{b}" for b in BRANCHES)
ALL_PERIODS = ("period1",) + BRANCH_PERIODS
FLAT_PRICE = 16.0
# Input weights 1/2/3/4: the four forecasts renormalise to 0.1/0.2/0.3/0.4 (the period label has no dispatch).
SKEWED = {"realized": 1.0, "upper": 2.0, "lower": 3.0, "mid": 4.0}
SKEWED_BW = {"period1_realized": 0.1, "period1_upper": 0.2, "period1_lower": 0.3, "period1_mid": 0.4}
#: Two days for a year.
ANNUAL = 365.0 / 2.0
#: The sum of the 48 wind values of each branch in the fixture, and the MWh that a system buys in it.
WIND = {"period1_realized": 21.804278, "period1_upper": 43.267821, "period1_lower": 9.275548, "period1_mid": 23.70334}
BOUGHT = {d: 100.0 * (48.0 - w) / 0.8 for d, w in WIND.items()}
#: Tier 1 of the systems with a cap, MWh in the two days: less than three of the branches need (4 840.6, 3 274.5 and
#: 3 037.1), more than ``upper`` does (591.5).  Authored per calendar year: 3 000 · 365 / 2.
CAP = 3000.0


# ---------------------------------------------------------------------------
# Database helpers


def _fixture_json(tmp_path_factory, weights: dict[str, float] | None) -> Path:
    """``stochastics.json``, with the ``2day_dispatch`` branch weights rewritten to ``weights``."""
    if weights is None:
        return STOCHASTICS_JSON
    data = json.loads(STOCHASTICS_JSON.read_text())
    rewritten = False
    for row in data["parameter_values"]:
        if row[0] == "solve" and row[1] == "2day_dispatch" and row[2] == "stochastic_branches":
            spine_map = json.loads(base64.b64decode(row[3][0]))
            for _period, period_map in spine_map["data"]:
                for branch, branch_map in period_map["data"]:
                    for _step, leaf in branch_map["data"]:
                        leaf["data"] = [[leaf["data"][0][0], weights[branch]]]
            row[3] = b64(spine_map, "map")
            rewritten = True
    assert rewritten, "2day_dispatch stochastic_branches not found; the fixture layout changed"
    path = tmp_path_factory.mktemp("stoch_weights") / "stochastics.json"
    path.write_text(json.dumps(data))
    return path


def _tiers(price1: float, quantity1: float, price2: float = 30.0) -> dict:
    """tier → {price, quantity}: tier 1 at ``price1`` up to ``quantity1``, tier 2 at ``price2`` unlimited."""
    def tier(price, quantity):
        return {"type": "map", "index_type": "str", "rank": 1,
                "data": [["price", price], ["quantity", quantity]]}
    return {"type": "map", "index_type": "str", "rank": 2, "index_name": "tier",
            "data": [["1", tier(price1, quantity1)], ["2", tier(price2, math.inf)]]}


def _annual(form: str, tiers: dict) -> list:
    """coal on the annual ladder: ``2d`` (no period index), ``3d_label`` (keyed by ``period1`` only) or
    ``3d_all`` (keyed by ``period1`` and every branch period name)."""
    if form == "2d":
        value = {k: v for k, v in tiers.items() if k != "type"}
    else:
        periods = ("period1",) if form == "3d_label" else ALL_PERIODS
        value = {"index_type": "str", "rank": 3, "index_name": "period",
                 "data": [[p, tiers] for p in periods]}
    return [["commodity", "coal", "price_method", b64("price_ladder_annual", "str")],
            ["commodity", "coal", "price_ladder_annual", b64(value, "map")]]


def _cumulative(tiers: dict) -> list:
    value = {k: v for k, v in tiers.items() if k != "type"}
    return [["commodity", "coal", "price_method", b64("price_ladder_cumulative", "str")],
            ["commodity", "coal", "price_ladder_cumulative", b64(value, "map")]]


def _steps(tmp_path_factory, alt: str, values: list, weights=None, chain=CHAIN_2DAY, entities=None) -> dict:
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=chain, entities=entities,
                        fixture_json=_fixture_json(tmp_path_factory, weights))
    return run(tmp_path_factory, url, scen)


def _last(steps: dict):
    return list(steps.values())[-1]


def _v_trade(step) -> pl.DataFrame:
    return utf8(step.solution.value("v_trade"))


def _system(case: str, pricing: list) -> tuple[list, list]:
    """The system of *case*: commodity ``coal``, node ``market``, unit ``plant``, node ``town``, unit ``wind_farm``, each
    with ``_<case>`` after its name.  *pricing* has the values of the commodity ``coal``."""
    names = ("coal", "market", "plant", "town", "wind_farm")
    entities = [["commodity", "coal", None], ["node", "market", None], ["node", "town", None], ["unit", "plant", None],
                ["unit", "wind_farm", None], ["commodity__node", ["coal", "market"], None],
                ["unit__inputNode", ["plant", "market"], None], ["unit__outputNode", ["plant", "town"], None],
                ["unit__outputNode", ["wind_farm", "town"], None],
                ["unit__node__profile", ["wind_farm", "town", "wind"], None]]
    values = [["node", "market", "node_type", b64("commodity", "str")], ["node", "town", "node_type", b64("balance", "str")],
              ["node", "town", "inflow", b64(-100.0, "float")], ["node", "town", "penalty_up", b64(5000.0, "float")],
              ["node", "town", "penalty_down", b64(5000.0, "float")],
              ["unit", "plant", "efficiency", b64(0.8, "float")], ["unit", "plant", "existing", b64(200.0, "float")],
              ["unit", "wind_farm", "existing", b64(100.0, "float")],
              ["unit__node__profile", ["wind_farm", "town", "wind"], "profile_method", b64("upper_limit", "str")],
              *pricing]
    return named_apart(f"_{case}", entities, values, names=names)


def _systems(cases: dict) -> dict:
    """The entities and values of the systems of *cases* (name: values of its commodity), as arguments of :func:`_steps`."""
    out = {"entities": [], "values": []}
    for case, pricing in cases.items():
        entities, values = _system(case, pricing)
        out["entities"] += entities
        out["values"] += values
    return out


def _cost(step, case: str) -> dict[str, float]:
    """The cost of the system of *case* in the solution, per period: the objective coefficient of each purchase (its
    ladder's, or that of the plant's flow at a flat price) times its value.  Nothing of the demand is unserved."""
    _rows, columns = lp_by_name(step)
    out: dict[str, float] = {}
    for var, d in (("v_trade", 2), ("v_flow", 3), ("vq_state_up", 1)):
        frame = utf8(step.solution.value(var))
        for *names, value in frame.iter_rows():
            if names[0].endswith(f"_{case}"):
                assert var != "vq_state_up" or value == pytest.approx(0.0, abs=1e-9)
                out[names[d]] = out.get(names[d], 0.0) + value * columns[f"{var}[{','.join(map(str, names))}]"][2]
    return out


# ---------------------------------------------------------------------------
# The two models

PRICE = [["commodity", "coal", "price", b64(FLAT_PRICE, "float")]]
UNLIMITED = _tiers(FLAT_PRICE, math.inf)
CAPPED = _tiers(10.0, CAP * ANNUAL)
#: The ladders whose cheap tier is the flat price and unlimited, and those whose tier 1 binds.
AT_FLAT_PRICE = {"every": _annual("3d_all", UNLIMITED), "any": _annual("2d", UNLIMITED), "label": _annual("3d_label", UNLIMITED),
                 "whole": _cumulative(UNLIMITED)}
WITH_CAP = {"every_cap": _annual("3d_all", CAPPED), "any_cap": _annual("2d", CAPPED), "label_cap": _annual("3d_label", CAPPED)}


@pytest.fixture(scope="module")
def skewed(tmp_path_factory):
    """Branch weights 1/2/3/4; every form of ladder beside a flat price; no commodity has a unitsize."""
    return _last(_steps(tmp_path_factory, "ladder_skewed", weights=SKEWED,
                        **_systems({"flat": PRICE, **AT_FLAT_PRICE, **WITH_CAP})))


@pytest.fixture(scope="module")
def uniform(tmp_path_factory):
    """Equal branch weights; ladders keyed by the anchor period only; the fixture's gas has a unitsize of 1000."""
    model = _systems({"label": AT_FLAT_PRICE["label"], "label_cap": WITH_CAP["label_cap"]})
    model["values"].append(["commodity", "gas", "unitsize", b64(1000.0, "float")])
    return _last(_steps(tmp_path_factory, "ladder_uniform", **model))


# ---------------------------------------------------------------------------
# #32 (+ #41 for the forms without the branch periods): a ladder at the flat price costs the flat price


@pytest.mark.parametrize("case", ["flat", *AT_FLAT_PRICE])
def test_ladder_at_flat_price_equals_flat_price_cost(skewed, case) -> None:
    """Each branch costs 16 CUR/MWh · its MWh · 365 / 2 · its weight, whether the price is flat or a ladder's (annual with
    every period, without periods, with the anchor period only; cumulative)."""
    want = {d: FLAT_PRICE * mwh * ANNUAL * SKEWED_BW[d] for d, mwh in BOUGHT.items()}
    assert {d: c for d, c in _cost(skewed, case).items() if c} == pytest.approx(want, rel=1e-6)


def test_ladder_commodity_without_unitsize_counts_as_one_when_another_has_one(uniform) -> None:
    """The ladder's commodity has no ``unitsize`` and gas has 1000: the missing one is 1 ("no value means 1"), so the
    unlimited ladder still costs the flat price, and ``v_trade`` is the MWh bought.  The ladder names the anchor period
    only, and the branches have equal weights."""
    want = {d: FLAT_PRICE * mwh * ANNUAL / 4 for d, mwh in BOUGHT.items()}
    assert {d: c for d, c in _cost(uniform, "label").items() if c} == pytest.approx(want, rel=1e-6)
    trade = _v_trade(uniform).filter((pl.col("c") == "coal_label") & (pl.col("value") > 0.0))
    assert dict(trade.select("d", "value").iter_rows()) == pytest.approx(BOUGHT, rel=1e-6)


def test_ladder_objective_coefficient_carries_branch_weight(skewed) -> None:
    """The objective coefficient of v_trade[c,n,d,i] is price_i · 365 / 2 · the branch's weight, in every form."""
    seen = set()
    for name, (_lb, _ub, cost) in lp_by_name(skewed)[1].items():
        if name.startswith("v_trade["):
            c, _n, d, i = name[name.index("[") + 1:-1].split(",")
            price = {"1": 10.0 if c.endswith("_cap") else FLAT_PRICE, "2": 30.0}[i]
            assert cost == pytest.approx(price * ANNUAL * SKEWED_BW[d], rel=1e-12, abs=0.0), name
            seen.add((c, d, i))
    assert seen == {(f"coal_{case}", d, i) for case in (*AT_FLAT_PRICE, *WITH_CAP) for d in BRANCH_PERIODS for i in "12"}


# ---------------------------------------------------------------------------
# #41: branch periods inherit the anchor period's annual ladder


@pytest.mark.parametrize("model, case", [*(("skewed", case) for case in WITH_CAP), ("uniform", "label_cap")])
def test_branch_periods_inherit_annual_tier_cap(request, model, case) -> None:
    """Tier 1 is limited to 3 000 MWh in each branch (the year's quantity · 2 / 365), whichever periods the ladder names:
    each branch buys the smaller of that and its need at 10, the rest at 30."""
    step = request.getfixturevalue(model)
    rows = row_bounds(build(step.flex_data), "ladder_tier_cap_annual_roll", f"coal_{case},1,")
    assert {name[name.rindex(",") + 1:-1]: ub for name, (_lb, ub) in rows.items()} == pytest.approx(
        dict.fromkeys(BRANCH_PERIODS, CAP), rel=1e-9)
    trade = _v_trade(step).filter((pl.col("c") == f"coal_{case}") & pl.col("d").is_in(list(BRANCH_PERIODS)))
    assert {(d, i): v for d, i, v in trade.select("d", "i", "value").iter_rows() if v} == pytest.approx(
        {(d, i): v for d, mwh in BOUGHT.items() for i, v in (("1", min(mwh, CAP)), ("2", mwh - CAP)) if v > 0.0}, rel=1e-6)


# ---------------------------------------------------------------------------
# #59: a branch period inherits the anchor's carried realized MWh in the next roll


def test_branch_periods_inherit_realized_mwh_carry(uniform) -> None:
    """``_eq_tier_cap_annual`` must give a branch period the anchor's carried ``p_ladder_cum_realized_mwh``
    (the running cross-roll "already bought" total), the same way it already gives it the anchor's
    ``p_period_share`` / ``p_f_d_k`` (#89) -- #59.

    The carried total comes from the run, not from the database, so a "next roll" is simulated by
    authoring it directly on an already-solved single solve's FlexData: ``build()`` builds the LP
    straight from the FlexData it is given, with no re-derivation.

    The carry is authored at the anchor (``period1``) only -- the shape ``commodity_realized_increment``
    actually produces, since the realized branch keeps the real period name (#59) -- and then at every
    period, branches included.  Both leave 3 000 − 900 = 2 100 MWh of tier 1 in each branch; a branch whose
    carry falls through to 0 would have the full 3 000.
    """
    from polar_high import Param

    fd, before = uniform.flex_data, uniform.flex_data.p_ladder_cum_realized_mwh
    try:
        for carried in (("period1",), ALL_PERIODS):
            fd.p_ladder_cum_realized_mwh = Param(("c", "i", "d"), pl.DataFrame({
                "c": ["coal_label_cap"] * len(carried), "i": ["1"] * len(carried), "d": list(carried),
                "value": [0.3 * CAP] * len(carried)}))
            trade = utf8(build(fd).solve().value("v_trade")).filter(
                (pl.col("c") == "coal_label_cap") & (pl.col("i") == "1") & pl.col("d").is_in(list(BRANCH_PERIODS)))
            assert dict(trade.select("d", "value").iter_rows()) == pytest.approx(
                {d: min(mwh, 0.7 * CAP) for d, mwh in BOUGHT.items()}, rel=1e-6), carried
    finally:
        fd.p_ladder_cum_realized_mwh = before


def test_ladders_without_a_limit_have_no_cap_row(uniform) -> None:
    """The same data with every quantity unlimited, as in a model whose only ladder has no limit: no tier is capped, and
    each branch buys all of its need in tier 1."""
    from polar_high import Param

    fd = replace(uniform.flex_data, p_ladder_ann_quantity=Param(
        ("c", "i", "d"), uniform.flex_data.p_ladder_ann_quantity.frame.with_columns(value=pl.lit(math.inf))))
    assert row_bounds(build(uniform.flex_data), "ladder_tier_cap_annual_roll", "") and not row_bounds(build(fd), "ladder_tier_cap_annual_roll", "")
    trade = utf8(build(fd).solve().value("v_trade")).filter((pl.col("c") == "coal_label_cap") & (pl.col("value") > 0.0))
    assert {(d, i): v for d, i, v in trade.select("d", "i", "value").iter_rows()} == pytest.approx(
        {(d, "1"): mwh for d, mwh in BOUGHT.items()}, rel=1e-6)


def test_dispatch_sibling_parent_carries_no_realized_mwh_of_its_own() -> None:
    """The ladder purchases and simulated hours a solve realizes go to the run's realized timeline, except when the
    solve is the parent of an auto-spawned realization sibling (#59 fix 3): the sibling solves the same realized
    hours for real right after it and writes them; adding the parent's own (degenerate, weight-0) part on top would
    count those hours twice.

    Hand-computed oracle (not copied from the function under test): step_duration 10 h at each of two steps, only
    the first realized; ``u`` draws 0.4 MW from ``coal_n`` in t1 and 0.1 MW in t2 (4 + 1 = 5 MWh, the purchase
    ``v_trade`` 5.0).  The realized part is what the realized step draws: ``this_roll = 5.0 · 4 / 5 = 4.0``; on top
    of 7.0 MWh realized earlier that is ``7.0 + 4.0 = 11.0``, and the hours ``3 + 10 = 13``.  The period is 20 h long
    and stands for 5 years, so a MWh stands for 5 · 8760 / 20 = 2190 MWh (the ``represented`` amount): 11 · 2190.
    """
    from flextool.engine.preprocess.flex_data._realized_totals import write_realized_totals
    from flextool.engine.solve._realized_timeline import Cell, RealizedTimeline

    class _NoProvider:
        def has(self, name: str) -> bool:
            return False

        def get(self, name: str):  # pragma: no cover - never called, has() is always False
            raise AssertionError(f"unexpected provider.get({name!r})")

    class _FakeSol:
        def __init__(self, v_trade: pl.DataFrame, v_flow: pl.DataFrame) -> None:
            self._frames = {"v_trade": v_trade, "v_flow": v_flow}
            self._vars = dict.fromkeys(self._frames, True)

        def value(self, name: str):
            return self._frames.get(name)

    from types import SimpleNamespace

    from polar_high import Param

    v_trade = pl.DataFrame({"c": ["coal"], "n": ["coal_n"], "i": [1], "d": ["period1"], "value": [5.0]})
    v_flow = pl.DataFrame({"p": ["u", "u"], "source": ["coal_n", "coal_n"], "sink": ["elec", "elec"],
                           "d": ["period1", "period1"], "t": ["t1", "t2"], "value": [0.4, 0.1]})
    flex_data = SimpleNamespace(
        cnd_ladder=pl.DataFrame({"c": ["coal"], "n": ["coal_n"], "d": ["period1"]}),
        process_source_sink_noEff=pl.DataFrame({"p": ["u"], "source": ["coal_n"], "sink": ["elec"]}),
        ci_ladder_cumulative=pl.DataFrame({"c": ["coal"], "i": [1]}),
        commodity__tier_ann=pl.DataFrame(schema={"c": pl.Utf8, "i": pl.Int64}),
        p_step_duration=Param(("d", "t"), pl.DataFrame(
            {"d": ["period1", "period1"], "t": ["t1", "t2"], "value": [10.0, 10.0]})),
        p_period_share=Param(("d",), pl.DataFrame({"d": ["period1"], "value": [20.0 / 8760.0]})),
        p_years_represented_d=Param(("d",), pl.DataFrame({"d": ["period1"], "value": [5.0]})),
        realized_dispatch=pl.DataFrame({"period": ["period1"], "step": ["t1"]}),
    )
    earlier = {
        "commodity": pl.DataFrame({"commodity": ["coal"], "tier": ["1"], "period": ["period1"],
                                   "p_ladder_cum_realized_mwh": [7.0], "represented": [7.0 * 2190.0]}),
        "sim_hours": pl.DataFrame({"period": ["period1"], "p_ladder_cum_sim_hours": [3.0]}),
    }

    def _totals(sibling_parent: bool) -> tuple[float, float, float]:
        timeline = RealizedTimeline(lambda d, t, dur: Cell(d, 0, 10.0 * (int(t[1:]) - 1), dur))
        timeline.start("earlier")
        for quantity, frame in earlier.items():
            timeline.write_total(quantity, frame)
        timeline.start("roll")
        write_realized_totals(timeline, sol=_FakeSol(v_trade, v_flow), flex_data=flex_data, provider=_NoProvider(),
                              work_folder=Path("/nonexistent"), sibling_parent=sibling_parent)
        ((mwh, represented),) = timeline.total("commodity").filter(pl.col("period") == "period1").select(
            "p_ladder_cum_realized_mwh", "represented").iter_rows()
        hours = timeline.total("sim_hours").filter(pl.col("period") == "period1")["p_ladder_cum_sim_hours"][0]
        return float(mwh), float(represented), float(hours)

    assert _totals(False) == (pytest.approx(11.0, abs=0.0), pytest.approx(11.0 * 2190.0, rel=1e-12),
                              pytest.approx(13.0, abs=0.0))
    # The realization sibling's parent adds nothing of its own: the totals stay exactly the earlier ones.
    assert _totals(True) == (pytest.approx(7.0, abs=0.0), pytest.approx(7.0 * 2190.0, rel=1e-12),
                             pytest.approx(3.0, abs=0.0))


# ---------------------------------------------------------------------------
# Unit tests of the helpers


def _pairs(rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"anchor": pl.Utf8, "br": pl.Utf8}, orient="row")


def test_inherit_anchor_period_helper() -> None:
    from flextool.engine.preprocess.params._branch import inherit_anchor_period

    frame = pl.DataFrame({"c": ["coal", "coal", "gas", "coal"], "i": ["1", "2", "1", "1"],
                          "d": ["p1", "p1", "p1", "p1_hi"], "price": [1.0, 2.0, 3.0, 9.0]})
    pairs = _pairs([("p1", "p1_hi"), ("p1", "p1_lo")])
    out = inherit_anchor_period(frame, pairs, group_keys=("c",))
    got = {(r["c"], r["i"], r["d"]): r["price"] for r in out.iter_rows(named=True)}
    assert got == {
        ("coal", "1", "p1"): 1.0, ("coal", "2", "p1"): 2.0, ("gas", "1", "p1"): 3.0,
        # p1_hi has its own coal curve: kept whole, no anchor tier 2 mixed in; gas is still inherited.
        ("coal", "1", "p1_hi"): 9.0, ("gas", "1", "p1_hi"): 3.0,
        ("coal", "1", "p1_lo"): 1.0, ("coal", "2", "p1_lo"): 2.0, ("gas", "1", "p1_lo"): 3.0,
    }
    assert out.height == len(got)
    assert out.head(frame.height).equals(frame), "authored rows come first, unchanged"
    # Idempotent: a second pass adds nothing.
    assert inherit_anchor_period(out, pairs, group_keys=("c",)).equals(out)
    # No pairs: unchanged.
    assert inherit_anchor_period(frame, None, group_keys=("c",)) is frame
    assert inherit_anchor_period(frame, _pairs([]), group_keys=("c",)) is frame
    # A non-Utf8 period column keeps its dtype.
    enum = pl.Enum(["p1", "p1_hi", "p1_lo"])
    out_enum = inherit_anchor_period(frame.with_columns(pl.col("d").cast(enum)), pairs, group_keys=("c",))
    assert out_enum.schema["d"] == enum and out_enum.height == len(got)


def test_branch_anchor_pairs_helper() -> None:
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.engine.preprocess.params._branch import branch_anchor_pairs

    def provider(rows):
        prov = FlexDataProvider()
        prov.put("solve_data/period__branch",
                 pl.DataFrame(rows, schema={"period": pl.Utf8, "branch": pl.Utf8}, orient="row"))
        return prov

    pb = [("p1", "p1"), ("p1", "p1_hi"), ("p1", "p1_lo"), ("p1", "p1_rlz"), ("p2", "p2")]
    pairs = branch_anchor_pairs(provider(pb), ["p1", "p1_hi", "p1_lo", "p2"])
    # Self rows dropped; a branch period outside the period set (realized / zero weight) gives no pair.
    assert pairs.rows() == [("p1", "p1_hi"), ("p1", "p1_lo")]
    # periods=None (explicit): every branch period, the caller restricts downstream.
    assert branch_anchor_pairs(provider(pb), None).rows() == [("p1", "p1_hi"), ("p1", "p1_lo"), ("p1", "p1_rlz")]
    assert branch_anchor_pairs(provider([("p1", "p1"), ("p2", "p2")]), None) is None
    assert branch_anchor_pairs(None, None) is None
    with pytest.raises(ValueError, match=r"more than one anchor"):
        branch_anchor_pairs(provider(pb + [("p2", "p1_hi")]), None)


def test_branch_weight_per_period() -> None:
    from types import SimpleNamespace

    from polar_high import Param

    from flextool.engine.model._commodity_ladder import _branch_weight

    cnd = pl.DataFrame({"c": ["coal"] * 3, "n": ["m"] * 3, "d": ["p1", "p1_hi", "p9"]})

    def pdt(rows):
        return Param(("d", "t"), pl.DataFrame(rows, schema={"d": pl.Utf8, "t": pl.Utf8, "value": pl.Float64},
                                              orient="row"))

    dt = pl.DataFrame({"d": ["p1", "p1", "p1_hi", "p1_hi"], "t": ["t1", "t2", "t1", "t2"]})
    assert _branch_weight(SimpleNamespace(cnd_ladder=cnd, pdt_branch_weight=None, dt=dt)) is None
    bw = _branch_weight(SimpleNamespace(cnd_ladder=cnd, dt=dt, pdt_branch_weight=pdt(
        [("p1", "t1", 0.0), ("p1", "t2", 0.0), ("p1_hi", "t1", 0.3), ("p1_hi", "t2", 0.3)])))
    # p9 has no dt row (v_trade is 0 there) and gets 1.0.
    assert bw.frame.rows() == [("p1", 0.0), ("p1_hi", 0.3), ("p9", 1.0)]
    with pytest.raises(ValueError, match=r"varies within period\(s\) \['p1_hi'\]"):
        _branch_weight(SimpleNamespace(cnd_ladder=cnd, dt=dt, pdt_branch_weight=pdt(
            [("p1", "t1", 0.0), ("p1_hi", "t1", 0.3), ("p1_hi", "t2", 0.4)])))


# ---------------------------------------------------------------------------
# #59: rolling stochastic fan — a forecast's tier allocation counts its period's realized hours
#
# ``1_week_rolling_wind``: period1 = 168 one-hour steps, rolling horizon 96 h / jump 24 h -> stochastic rolls
# k = 0..6, each fanning into period1_lower / _mid / _upper, each followed by a realization roll that realizes
# its 24 h jump under the label period1.  Stochastic roll k starts with 24k realized hours, so
#     f_d_k[forecast] = (24k + min(96, 168 - 24k)) / 168 = min(24k + 96, 168) / 168
# Gas runs in every realization roll, so the gas ladder carries realized purchases (coal does not run there).
# With the forecast's window-only f_d_k = min(96, 168 - 24k) / 168 and a binding tier, the realized carry
# reaches Q·share·24k/168, so the cap Q·share·(min(96, 168 - 24k) - 24k)/168 went negative from k = 4.

ROLL_FORECASTS = ("period1_lower", "period1_mid", "period1_upper")
ROLL_SOLVE = "1week_rolling"
ROLL_SHARE = 168 / 8760


def _gas_ladder(method: str, quantity1: float) -> list:
    tiers = {k: v for k, v in _tiers(5.0, quantity1, 7.0).items() if k != "type"}
    return [["commodity", "gas", "price_method", b64(method, "str")],
            ["commodity", "gas", method, b64(tiers, "map")]]


def _stochastic_rolls(steps: dict) -> list:
    """The 7 rolls of the rolling week.  Since 4.7.0 each roll realizes its 24 h jump under ``period1`` and looks
    ahead with the forecasts made at the jump end (no realization solve); roll 6 is its jump only."""
    assert list(steps) == [f"{ROLL_SOLVE}_roll_{k}" for k in range(7)]
    return list(steps.values())


def _forecast_f(k: int) -> float:
    return min(24 * k + 96, 168) / 168


def _bought(step, tier: str = "1") -> float:
    """Tier MWh a roll bought in its jump (commodity unitsize 1, the default): its ``period1`` purchase, the realized
    one (the forecasts buy under ``period1_<f>``)."""
    rows = _v_trade(step).filter((pl.col("c") == "gas") & (pl.col("i") == tier))
    assert "period1" in set(rows["d"])
    return float(rows.filter(pl.col("d") == "period1")["value"].sum())


@pytest.fixture(scope="module")
def annual_week(tmp_path_factory) -> list:
    """The rolls of the week with annual ladders only: gas with a tier 1 of 1e6 MWh a year, and a system that buys at a flat
    price beside one with a ladder at that price."""
    model = _systems({"flat": PRICE, "any": AT_FLAT_PRICE["any"]})
    model["values"] += _gas_ladder("price_ladder_annual", 1.0e6)
    return _stochastic_rolls(_steps(tmp_path_factory, "ladder_week_annual", chain=CHAIN_ROLL, **model))


def test_rolling_ladder_at_flat_price_equals_flat_price_cost(annual_week) -> None:
    """Per roll and period (the jump's and each forecast's) the ladder costs what the flat price costs: 16 CUR/MWh for the
    MWh that the plant burns, more than none in each."""
    for k, step in enumerate(annual_week):
        flat, ladder = _cost(step, "flat"), {d: c for d, c in _cost(step, "any").items() if c}
        assert ladder.keys() == {"period1", *(ROLL_FORECASTS if k < 6 else ())} and min(ladder.values()) > 0.0, k
        assert ladder == pytest.approx(flat, rel=1e-9), k


def test_rolling_forecast_annual_cap_counts_realized_hours(annual_week) -> None:
    """Each forecast's annual tier cap is Q·share·f_d_k − realized[period1], with f_d_k counting the realized hours
    (the earlier jumps and this roll's, which the row's path sums with the forecast's purchases): the cap never goes
    negative, and the chain solves to the end of the week.  The last roll (its jump only) has the row on period1,
    f_d_k = 168/168."""
    quantity = 1.0e6  # 2740 MWh per realized day, below the gas a realization roll burns: tier 1 binds
    realization = annual_week
    for k, step in enumerate(realization):
        fd = step.flex_data
        fdk = dict(utf8(fd.p_f_d_k.frame).select("d", "value").iter_rows())
        # the twin (flex_data.p_f_d_k) and the emitted f_d_k.csv (p_co2_f_d_k) agree
        assert fdk == dict(utf8(fd.p_co2_f_d_k.frame).select("d", "value").iter_rows()), k
        share = dict(utf8(fd.p_period_share.frame).select("d", "value").iter_rows())
        realized = sum(_bought(s) for s in realization[:k])
        if k > 0:
            assert realized > 0.0, k
        rows = row_bounds(build(fd), "ladder_tier_cap_annual_roll", "gas,1,")
        rowed = ROLL_FORECASTS if k < 6 else ("period1",)
        assert {nm[nm.rindex(",") + 1:-1] for nm in rows} == set(rowed), k
        for b in rowed:
            assert fdk[b] == pytest.approx(_forecast_f(k), rel=1e-12), (k, b)
            assert share[b] == pytest.approx(ROLL_SHARE, rel=1e-12), (k, b)
            ub = rows[f"ladder_tier_cap_annual_roll[gas,1,{b}]"][1]
            assert ub == pytest.approx(quantity * ROLL_SHARE * _forecast_f(k) - realized, rel=1e-9), (k, b)
            assert ub >= 0.0, (k, b)


# ---------------------------------------------------------------------------
# A rolling fan over two periods: the second period's roll starts after the first period has finished.

TWO_PERIOD_JSON = REPO_ROOT / "tests" / "fixtures" / "stoch_two_period.json"
TWO_PERIOD_CHAIN = ["init", "base", "stoch"]
TWO_PERIOD_FORECASTS = ("high", "low")
FUEL_ENTITIES = [["commodity", "fuel", None], ["node", "fuel_node", None],
                 ["commodity__node", ["fuel", "fuel_node"], None], ["unit__inputNode", ["thermal", "fuel_node"], None]]


def _on_stages(rows: list, solve: str) -> list:
    """The ``solve`` rows of *solve* in *rows* given to both stages of the market design that data version 88 makes of
    a ``separate_dispatch`` solve (``tests.engine._unit_db.as_market_design``), the other rows as they are."""
    out = []
    for r in rows:
        if r[:2] == ["solve", solve]:
            out += [["solve", f"{solve}{suffix}", *r[2:]] for suffix in ("_uc", "_dispatch")]
        else:
            out.append(r)
    return out


def _two_period_rolling_ladder(tmp_path_factory, alt: str, quantity: float) -> dict:
    """``stoch_two_period.json`` as the market design of a rolling ``separate_dispatch`` solve (data version 88: the
    stages ``stoch_2p_uc`` and ``stoch_2p_dispatch``, horizon = jump = 3 h, one roll per period)
    with a forecast fan revealed at the start of each period (realized designation + forecasts high/low), and the
    thermal unit burning ``fuel`` bought on a cumulative ladder (tier 1 at 5 up to ``quantity``, tier 2 at 7
    unlimited).  Each roll of the stochastic stage fans out at the roll's start (a rolling ``within_solve`` roll whose
    horizon is its jump has no forecasts); the realization stage's roll reads the ``realized`` wind series, made at t0001 with the ``high`` values (0.6 in p2035, 0.5 in p2040).  Every
    series is also made at t0004 over p2040 with the same values, so the fan of the p2040 roll reads a forecast made
    at its own start for its whole horizon (item 307)."""
    def at(step: str, realized: str, weight: float) -> dict:
        return {"type": "map", "index_type": "str",
                "data": [[step, {"type": "map", "index_type": "str", "data": [[realized, weight]]}]]}

    branches = {"index_type": "str", "data": [
        [period, {"type": "map", "index_type": "str", "data": [
            ["realized", at(step, "yes", 1.0)], ["high", at(step, "no", 1.0)], ["low", at(step, "no", 3.0)]]}]
        for period, step in (("p2035", "t0001"), ("p2040", "t0004"))]}
    tiers = {k: v for k, v in _tiers(5.0, quantity, 7.0).items() if k != "type"}

    def series(p2035: float, p2040: float) -> dict:
        return {"type": "map", "index_type": "str", "data": [
            ["t0001", {"type": "map", "index_type": "str", "data": [
                [f"t{i:04d}", p2035 if i <= 3 else p2040] for i in range(1, 7)]}],
            ["t0004", {"type": "map", "index_type": "str", "data": [[f"t{i:04d}", p2040] for i in range(4, 7)]}]]}

    wind = {"index_type": "str", "data": [["high", series(0.6, 0.5)], ["low", series(0.2, 0.1)],
                                          ["realized", series(0.6, 0.5)]]}
    from tests.engine._unit_db import as_market_design

    values = [["solve", "stoch_2p", "solve_mode", b64("rolling_window", "str")],
              ["profile", "wprof", "profile", b64(wind, "map")],
              ["solve", "stoch_2p", "rolling_solve_horizon", b64(3.0, "float")],
              ["solve", "stoch_2p", "rolling_solve_jump", b64(3.0, "float")],
              ["solve", "stoch_2p", "stochastic_branches", b64(branches, "map")],
              ["node", "fuel_node", "node_type", b64("commodity", "str")],
              ["commodity", "fuel", "price_method", b64("price_ladder_cumulative", "str")],
              ["commodity", "fuel", "price_ladder_cumulative", b64(tiers, "map")]]
    url, scen = make_db(tmp_path_factory, alt=alt, values=_on_stages(values, "stoch_2p"), entities=FUEL_ENTITIES,
                        base_chain=TWO_PERIOD_CHAIN, fixture_json=TWO_PERIOD_JSON,
                        mutate=lambda d: as_market_design(d, "stoch_2p"))
    return run(tmp_path_factory, url, scen)


def _hand_d_leaf(flex_data, label: str) -> pl.DataFrame:
    """The scenario paths of a fan at ``label``, as a fan defines them: one leaf per forecast holding the forecast
    and the label."""
    d_dtype = flex_data.p_f_d_k.frame.schema["d"]
    return pl.DataFrame({"d": [d for f in TWO_PERIOD_FORECASTS for d in (f"{label}_{f}", label)],
                         "leaf": [f for f in TWO_PERIOD_FORECASTS for _ in range(2)]}).with_columns(
        pl.col("d").cast(d_dtype))


def test_rolling_path_tier_cap_counts_finished_periods(tmp_path_factory) -> None:
    """A scenario path's cumulative tier cap counts the periods earlier rolls finished: one realized past, shared by
    every path, the same past whose purchases ``realized`` subtracts.

    Hand values (q = 1e5 over the two periods of the run; every period is 3 one-hour steps; years_represented 1, the
    fixture sets none, so a MWh stands for 8760/3 = 2920).  The thermal unit burns at least 100 − 60 = 40 MW (demand
    100, wind 100 MW × profile ≤ 0.6) for 3 h = 120 MWh of fuel per period, above any tier-1 cap below, so tier 1
    binds.  Realization roll 0 (p2035 realized) reaches one of the two years, q/2, and buys it all: R_0 = q/2/2920 =
    17.123 MWh.  Roll 1 is the p2040 fan, with p2035 finished (outside its period_in_use).  On each path both years are
    reached: RHS = (q − q/2)/2920 = R_0 again.  Without the finished p2035 in the years reached it would be
    (q/2 − q/2)/2920 = 0."""
    quantity = 1.0e5
    steps = _two_period_rolling_ladder(tmp_path_factory, "ladder_two_period_roll", quantity)
    bought0 = _v_trade(steps["stoch_2p_dispatch_roll_0"]).filter(
        (pl.col("c") == "fuel") & (pl.col("i") == "1"))
    assert set(bought0["d"]) == {"p2035"}
    r0 = float(bought0["value"].sum())
    assert r0 == pytest.approx(quantity / 2 * 3 / 8760, rel=1e-9)

    fd = steps["stoch_2p_uc_roll_1"].flex_data
    assert "p2035" not in set(utf8(fd.period_in_use_set)["d"])
    assert set(utf8(fd.d_leaf).iter_rows()) == set(utf8(_hand_d_leaf(fd, "p2040")).iter_rows())

    rows = row_bounds(build(fd), "ladder_tier_cap_cumulative_roll_path", "fuel,1,")
    assert set(rows) == {f"ladder_tier_cap_cumulative_roll_path[fuel,1,p2040,{f}]" for f in TWO_PERIOD_FORECASTS}
    for name, (_lb, ub) in rows.items():
        assert ub == pytest.approx(quantity / 2 * 3 / 8760, rel=1e-9), name


# ---------------------------------------------------------------------------
# The rolls of a rolling fan carry their scenario paths (``d_leaf``)


def test_rolling_fan_cumulative_tier_cap_per_forecast_path(tmp_path_factory) -> None:
    """Every roll of the rolling week with forecasts keeps one cumulative tier cap per forecast path (this roll's jump
    under ``period1`` and the forecast's hours after it); before, a roll had no scenario paths and pooled the three
    forecasts into one row whose budget summed all their hours.

    Hand values (q = 1e6, years_represented 1): roll k starts after 24k realized hours (the jumps of rolls 0..k−1,
    each realized under ``period1``), realizes 24 more and its forecasts cover min(72, 144 − 24k) more, so each
    path's RHS is q·(24k + min(96, 168 − 24k))/8760 − R_k, R_k = the tier-1 MWh the jumps of rolls 0..k−1 bought
    (read from their solutions).  Roll 0: q·96/8760 = 10 958.904 MWh.  A day buys more gas than its
    q·24/8760 = 2 739.726 MWh share, so the rows bind.  The last roll is its jump only: one row, no path."""
    from tests.engine._lp_rows import row_terms

    quantity = 1.0e6
    steps = _steps(tmp_path_factory, "ladder_roll_cum_paths", _gas_ladder("price_ladder_cumulative", quantity),
                   chain=CHAIN_ROLL)
    realization = _stochastic_rolls(steps)
    family = "ladder_tier_cap_cumulative_roll"
    bought = 0.0
    binding = 0
    for k, step in enumerate(realization[:6]):
        pb = build(step.flex_data)
        assert row_bounds(pb, family, "") == {}, k
        rows = row_bounds(pb, f"{family}_path", "gas,1,")
        assert set(rows) == {f"{family}_path[gas,1,period1,{f.removeprefix('period1_')}]" for f in ROLL_FORECASTS}, k
        want = quantity * (24 * k + min(96, 168 - 24 * k)) / 8760 - bought
        for nm, (_lb, ub) in rows.items():
            assert ub == pytest.approx(want, rel=1e-9), (k, nm)
        for nm, terms in row_terms(pb, f"{family}_path", "gas,1,").items():
            periods = {col.split(",")[2] for col in terms if col.startswith("v_trade[")}
            assert periods == {"period1", f"period1_{nm[nm.rindex(',') + 1:-1]}"}, (k, nm, periods)
        duals = step.solution.constraint_dual(f"{family}_path")["dual"].to_list()
        binding += sum(1 for v in duals if v != 0.0)
        bought += _bought(realization[k])
    assert binding > 0
    pb = build(realization[6].flex_data)
    assert row_bounds(pb, f"{family}_path", "") == {}
    assert set(row_bounds(pb, family, "")) == {f"{family}[gas,1,period1]"}


def _single_reveal_branches() -> list:
    """The ``1week_rolling`` fan revealed once, at t0001: realized designation + forecasts upper/lower/mid."""
    def at(realized: str) -> dict:
        return {"type": "map", "index_type": "str",
                "data": [["t0001", {"type": "map", "index_type": "str", "data": [[realized, 1.0]]}]]}

    branches = {"index_type": "str", "data": [["period1", {"type": "map", "index_type": "str", "data": [
        ["realized", at("yes")], ["upper", at("no")], ["lower", at("no")], ["mid", at("no")]]}]]}
    return ["solve", ROLL_SOLVE, "stochastic_branches", b64(branches, "map")]


def _weekly_wind() -> list:
    """The fixture's ``wind`` profile (alternative 1week_rolling) with each branch's series made at t0001, t0025, ...
    joined into one series made at t0001 for the whole week: each step from the earliest-made series that has it.
    The ``realized`` series do not overlap; a forecast covers the week, as the fan made at t0001 reads it over the
    whole horizon (item 307)."""
    raw = json.loads(STOCHASTICS_JSON.read_text(encoding="utf-8"))
    (value,) = [pv[3] for pv in raw["parameter_values"]
                if pv[:3] == ["profile", "wind", "profile"] and pv[4] == ROLL_SOLVE]
    wind = json.loads(base64.b64decode(value[0]))
    for branch in wind["data"]:
        week: dict = {}
        for _at, made in branch[1]["data"]:
            for t, v in made["data"]:
                week.setdefault(t, v)
        branch[1]["data"] = [["t0001", {"type": "map", "index_type": "str", "data": list(week.items())}]]
    return ["profile", "wind", "profile", b64(wind, "map")]


def test_one_roll_fan_equals_single_solve_fan(tmp_path_factory) -> None:
    """The market design of a rolling ``separate_dispatch`` solve (data version 88) with stages of one roll (horizon =
    jump = 168 h): its stochastic stage's roll is that of the design with single-solve stages over the same week: the
    same scenario paths, and the same per-path cumulative tier cap and cumulative CO2 cap rows.  (Since 4.7.0 a rolling ``within_solve`` roll whose horizon is its jump has no
    forecasts.)  The wind of every branch is given as one series made at t0001 over the whole week (the fixture's
    series, joined), the only analysis time of the fan, which the realization rolls read too."""
    from tests.engine._unit_db import as_market_design

    entities = [["group", "co2_limit", None], ["group__node", ["co2_limit", "gas_market"], None]]
    values = (_gas_ladder("price_ladder_cumulative", 1.0e6) + [_single_reveal_branches(), _weekly_wind()]
              + [["commodity", "gas", "co2_content", b64(0.2, "float")],
                 ["group", "co2_limit", "co2_method", b64("cumulative", "str")],
                 ["group", "co2_limit", "co2_max_cumulative", b64(1.0e7, "float")]])
    one_roll = [["solve", ROLL_SOLVE, "rolling_solve_horizon", b64(168.0, "float")],
                ["solve", ROLL_SOLVE, "rolling_solve_jump", b64(168.0, "float")]]
    single = [["solve", ROLL_SOLVE, "solve_mode", b64("single_solve", "str")]]
    fds, names = {}, {}
    for alt, extra in (("fan_one_roll", one_roll), ("fan_single", single)):
        url, scen = make_db(tmp_path_factory, alt=alt, values=_on_stages(values + extra, ROLL_SOLVE),
                            entities=entities, base_chain=CHAIN_ROLL, fixture_json=STOCHASTICS_JSON,
                            mutate=lambda d: as_market_design(d, ROLL_SOLVE))
        steps = run(tmp_path_factory, url, scen)
        names[alt] = list(steps)
        fds[alt] = steps[f"{ROLL_SOLVE}_uc_roll_0"].flex_data
    assert names == {alt: [f"{ROLL_SOLVE}_uc_roll_0", f"{ROLL_SOLVE}_dispatch_roll_0"] for alt in names}

    def leaves(fd) -> set:
        return set(utf8(fd.d_leaf).iter_rows())

    assert leaves(fds["fan_one_roll"]) == leaves(fds["fan_single"])
    assert {leaf for _d, leaf in leaves(fds["fan_single"])} == {"lower", "mid", "upper"}
    pbs = {alt: build(fd) for alt, fd in fds.items()}
    for family in ("ladder_tier_cap_cumulative_roll_path", "co2_max_cumulative_path"):
        rows = {alt: row_bounds(pb, family, "") for alt, pb in pbs.items()}
        assert len(rows["fan_single"]) == 3, family
        assert set(rows["fan_one_roll"]) == set(rows["fan_single"]), family
        for nm, (_lb, ub) in rows["fan_single"].items():
            assert rows["fan_one_roll"][nm][1] == pytest.approx(ub, rel=1e-12), (family, nm)
