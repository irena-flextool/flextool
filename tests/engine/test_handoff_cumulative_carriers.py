"""Hand-checked parity for the simulated hours and the ladder purchases a solve realizes: its parts
(``realized_increments``, quantities ``sim_hours`` and ``commodity``) of the running totals of the run's realized
timeline, read by the next solves as ``handoff/cum_sim_hours`` and ``handoff/cumulative_commodity``.

The ``work_commodity_ladder_cumulative`` fixture is the natural test:

* 2-day single-period dispatch (48 hourly timesteps × 1 h step duration).
* Coal commodity with a 3-tier price ladder (cumulative variant):
    - tier 1: 20 €/MWh capped at 1,000,000 MWh cumulative,
    - tier 2: 25 €/MWh capped at 1,000,000 MWh cumulative,
    - tier 3: 30 €/MWh, +∞ cap (absorbs overflow).
* Single solve: the totals after it are its own parts.

Hand-derivation
---------------

Per the legacy ladder rolling accumulator algorithm:

    horizon_hrs[p2020]   = Σ_t step_duration[p2020, t]   = 48
    realized_hrs[p2020]  = Σ_t step_duration[p2020, t]   = 48   (all realized)
    fraction[p2020]      = realized_hrs / horizon_hrs    = 1.0

    cum_sim_hours[p2020]                = 48             (this-roll = horizon)
    cumulative_commodity[coal, 1, p2020] = Σ_n v_trade[coal, n, p2020, 1]
                                              × unitsize[coal] × fraction

Both finite tiers share the same 1,000,000 MWh quantity, so both bind
at the same purchase: one MWh of the 48 h stands for 8760 / 48 MWh of
the 1 year that p2020 represents, so ``1,000,000 / (8760 / 48) ≈
5479.452`` MWh use up the whole quantity.  Tier 3 (+∞) absorbs the rest
of the 2-day coal demand.  The exact MWh totals are cross-checked
against ``v_trade`` directly in the test below rather than hard-coded
here.

Tier 3 (quantity = 1e30 infinity sentinel) is intentionally excluded
from the carrier — B1 parity with the legacy
``_load_finite_ladder_tiers`` filter, which only keeps finite tiers.  The
mod's ``p_ladder_cum_realized_mwh`` defaults to 0 for any
unspecified ``(c, i, d)`` triple so an infinite-cap tier's absent
row collapses to the same 0-default the on-disk format produces.

The test asserts the extracted carrier matches the hand-derived
total within machine precision — which is the parity contract for
the in-memory carrier path.
"""
from __future__ import annotations

import polars as pl
import pytest

from polar_high import Problem
from flextool.engine import build_flextool
from flextool.engine.preprocess.flex_data._realized_totals import realized_increments
from flextool.engine.solve._realized_timeline import add_totals
from tests._support.load import clone_provider, load_scenario

pytestmark = pytest.mark.solver


# Scenario in ``tests.json``.
SCENARIO = "coal_ladder_cumulative"


@pytest.fixture(scope="module")
def _fixture(scenario_run):
    """Solve ``coal_ladder_cumulative`` once and return
    ``(sol, increments, run, data, provider)``.

    The same scenario is used by ``test_flex_commodity_ladder_cumulative``
    for objective-level parity; here we focus on the carrier extraction.

    The production call pair: the FlexData is rebuilt with the step's
    provider (a clone, so the session-cached provider is never touched) and
    the realized parts are measured from the same provider and FlexData, as
    the cascade passes them.  ``work_folder`` is the run's empty load
    folder: the extraction reads its inputs from the provider.
    """
    run = scenario_run(SCENARIO)
    provider = clone_provider(run.last.provider)
    data = load_scenario(run, provider=provider)
    pb = Problem()
    build_flextool(pb, data)
    sol = pb.solve()
    assert sol.optimal, "LP must be optimal for the carrier extraction"
    increments = realized_increments(data, sol, provider=provider, work_folder=run.load_folder)
    return sol, increments, run, data, provider


def test_cum_sim_hours_extracted_from_workdir(_fixture):
    """``cum_sim_hours[p2020] == 48`` (Σ step_duration over realized
    timesteps)."""
    _sol, increments, _run, _data, _provider = _fixture
    carrier = increments["sim_hours"]
    assert carrier is not None, (
        "cum_sim_hours must be populated for a fixture with "
        "realized_dispatch + p_step_duration")
    assert carrier.height == 1, (
        f"single period → single carrier row, got {carrier.height}")
    row = carrier.row(0, named=True)
    assert row["period"] == "p2020"
    # 48 timesteps × 1 hour each = 48 hours realized.
    assert abs(row["p_ladder_cum_sim_hours"] - 48.0) < 1e-9, (
        f"hand-derived cum_sim_hours[p2020] = 48; got {row['p_ladder_cum_sim_hours']}")


def test_cumulative_commodity_extracted_from_v_trade(_fixture):
    """``cumulative_commodity[coal, i, p2020]`` matches the
    uniform-split formula: Σ_n v_trade × unitsize × (realized/horizon).

    B1 — infinite-cap tiers (quantity >= 1e29 sentinel) are filtered
    out of the carrier, mirroring legacy
    ``write_ladder_rolling_accumulators`` which only persists rows for
    ``_load_finite_ladder_tiers``.  This fixture has tier-1 and tier-2
    (quantity = 1,000,000 each) finite and tier-3 (quantity = 1e30)
    infinite, so a row materialises for every finite tier -- only the
    infinite tier-3 is excluded.  Both finite tiers bind at the same
    hand-derived cap (module docstring, ≈5479.452 MWh): the 2-day coal
    demand exceeds even their combined cap, so tiers 1 and 2 both
    saturate and the rest spills into the (excluded) tier 3.
    """
    sol, increments, _run, _data, _provider = _fixture
    carrier = increments["commodity"]
    assert carrier is not None, (
        "cumulative_commodity must be populated for a fixture with "
        "v_trade + ci_ladder_cumulative")
    # Fixture: tier-1/2 finite (cap = 1,000,000 MWh each) both
    # materialise; tier-3 is infinite (1e30 sentinel) and excluded.
    assert carrier.height == 2, (
        f"two finite tiers → two carrier rows, got {carrier.height}")
    by_tier = {(r["commodity"], int(r["tier"])): float(r["p_ladder_cum_realized_mwh"])
                  for r in carrier.iter_rows(named=True)}

    # Tier 3 (infinite cap) is intentionally absent — the mod defaults
    # ``p_ladder_cum_realized_mwh`` to 0 for unspecified rows.
    assert ("coal", 3) not in by_tier, (
        "infinite-cap tier 3 must NOT appear in carrier; got "
        f"{by_tier.get(('coal', 3))}")
    # Both finite tiers bind at the same hand-derived cap (module
    # docstring): 1,000,000 × 1.0 × 48 / 8760 ≈ 5479.452054794521.
    expected_cap = 1_000_000.0 * 1.0 * 48.0 / 8760.0
    assert abs(by_tier.get(("coal", 1), 0.0) - expected_cap) < 1e-6, (
        f"tier 1 should bind at {expected_cap}; got {by_tier.get(('coal', 1))}")
    assert abs(by_tier.get(("coal", 2), 0.0) - expected_cap) < 1e-6, (
        f"tier 2 should also bind at {expected_cap}; got {by_tier.get(('coal', 2))}")
    # Each stands for the whole total: 5479.452 MWh of the 48 h, times 8760 / 48 h and the 1 year of p2020.
    assert carrier["represented"].to_list() == [pytest.approx(1_000_000.0, rel=1e-9)] * 2

    # Independent re-derivation from v_trade for the parity
    # cross-check (mirror of the extractor's algorithm, computed
    # without going through the SolveHandoff carrier path).  Restricted
    # to finite tiers (tier-1 and tier-2) to match the carrier's filter.
    v_trade = sol.value("v_trade")
    # All timesteps realized → fraction = 1.0; unitsize defaults to 1.0
    # since p_commodity_unitsize.csv is absent for this fixture.
    expected: dict[tuple[str, int], float] = {}
    for r in v_trade.iter_rows(named=True):
        c = str(r["c"])
        i = int(r["i"])
        v = float(r["value"])
        if c != "coal" or i not in (1, 2):
            continue
        expected[(c, i)] = expected.get((c, i), 0.0) + v
    for key, exp_v in expected.items():
        got = by_tier.get(key)
        assert got is not None, f"missing carrier row for {key}"
        # fraction = 1.0 → carrier mwh == Σ v_trade.
        assert abs(got - exp_v) < 1e-6, (
            f"carrier {key} mismatch vs hand-derived: "
            f"carrier={got}, expected={exp_v}")


def test_running_totals_add_the_solve_part_to_earlier_ones(_fixture):
    """The running total adds the solve's part to what earlier solves realized: ``total_n = total_n−1 + part_n``.

    An earlier solve realized 100 simulated hours in p2019 and bought 12 MWh on (coal, 1, p2019); the totals after
    this solve hold those and its own part on top.
    """
    sol, increments, _run, _data, _provider = _fixture
    earlier_hours = pl.DataFrame([("p2019", 100.0)], schema=["period", "p_ladder_cum_sim_hours"], orient="row")
    earlier_mwh = pl.DataFrame(
        [("coal", "1", "p2019", 12.0, 12.0 * 8760 / 100)],
        schema=["commodity", "tier", "period", "p_ladder_cum_realized_mwh", "represented"], orient="row")
    sim_hours = add_totals("sim_hours", [earlier_hours, increments["sim_hours"]])
    commodity = add_totals("commodity", [earlier_mwh, increments["commodity"]])
    # cum_sim_hours: prior p2019=100 carried; this-roll p2020=48 added.
    csh = {r["period"]: float(r["p_ladder_cum_sim_hours"])
              for r in sim_hours.iter_rows(named=True)}
    assert csh.get("p2019") == 100.0, (
        f"prior cum_sim_hours[p2019]=100 must carry forward; got {csh.get('p2019')}")
    assert abs(csh.get("p2020", 0.0) - 48.0) < 1e-9, (
        f"this-roll cum_sim_hours[p2020]=48; got {csh.get('p2020')}")
    # cumulative_commodity: prior (coal, 1, p2019)=12 carried;
    # this-roll (coal, 1, p2020) is added independently of the prior
    # value — cross-check against the same roll's own v_trade total
    # (hand-derived the same way as test_cumulative_commodity_extracted_from_v_trade)
    # rather than a hard-coded MWh literal.
    cc = {(r["commodity"], int(r["tier"]), r["period"]): float(r["p_ladder_cum_realized_mwh"])
              for r in commodity.iter_rows(named=True)}
    assert cc.get(("coal", 1, "p2019")) == 12.0, (
        f"prior commodity p2019 row must carry; got {cc.get(('coal', 1, 'p2019'))}")
    this_roll_tier1 = (
        sol.value("v_trade")
        .filter((pl.col("c") == "coal") & (pl.col("i") == "1"))["value"].sum()
    )
    assert abs(cc.get(("coal", 1, "p2020"), 0.0) - this_roll_tier1) < 1e-6, (
        f"this-roll (coal, 1, p2020) should equal Σ v_trade[coal,1]="
        f"{this_roll_tier1}; got {cc.get(('coal', 1, 'p2020'))}")
