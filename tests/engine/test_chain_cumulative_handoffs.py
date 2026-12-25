"""Diagnostic for the chain-cumulative carriers populated by
:func:`flextool.engine.preprocess.flex_data.build_handoff_from_solution` through ``run_chain_from_db``.

Exercises the chain-cumulative carrier SHAPE — state passed solve-to-
solve — on the carriers the 4-solve invest+lifetime-renew fixture
actually populates:

* ``realized_cohort`` — the chain-cumulative realized investments, one row per
  cohort (an investment decision); every carried cohort persists with its size.
* ``roll_end_state`` — per-node end-of-roll storage state (battery), from the realized end.
* ``cum_sim_hours`` — per-period simulated-hour totals of the run's realized
  timeline after each solve (grows by one row per realised period).

This fixture has no commodity ladder, no CO2 method, no divest, and no
nested storage fixing, so the CO2 and ladder totals stay empty and the
remaining ``SolveHandoff`` fields (``divest_cumulative``, ``realized_retire``,
``fix_storage``) ``None``.  Explicit ``is None`` assertions on
those serve as a bidirectional regression guard: any future change
that starts populating them — or stops populating the carriers
asserted positive — surfaces here.

Carrier exercised: chain-cumulative invest accumulators on a
4-solve invest+lifetime-renew fixture.
"""
from __future__ import annotations

import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.preprocess import _provider_keys as K
from tests._support.provider import record_totals

pytestmark = pytest.mark.solver


SCENARIO_NAME = "wind_battery_invest_lifetime_renew_4solve"


def test_chain_cumulative_handoffs_accumulate_monotonically(
    scenario_workdir, monkeypatch,
) -> None:
    work = scenario_workdir(SCENARIO_NAME)
    db_path = work / "tests.sqlite"

    totals = record_totals(monkeypatch)
    sols = run_chain_from_db(db_path, scenario_name=SCENARIO_NAME)
    chain_order = list(sols)
    assert chain_order == [
        "y2020_5week", "y2025_5week", "y2030_5week", "y2035_5week",
    ], f"chain order changed unexpectedly: {chain_order}"

    prev: dict[tuple[str, str], float] = {}
    prev_csh_height = 0
    for sub in chain_order:
        h = sols[sub].handoff

        # Populated-by-design carriers.
        assert h.realized_cohort is not None, (
            f"{sub}: realized_cohort unexpectedly None")
        assert sols[sub].realized_end.roll_end_state is not None, (
            f"{sub}: roll_end_state unexpectedly None (battery storage)")
        csh = totals[sub][K.HANDOFF_CUM_SIM_HOURS]
        assert csh is not None, (
            f"{sub}: cum_sim_hours unexpectedly None")

        # Unpopulated-by-design carriers (no commodity ladder, no CO2 method,
        # no divest, no nested storage fixing in this fixture).  Bidirectional
        # regression guard: surface any future flip to populated.
        assert totals[sub][K.HANDOFF_CUMULATIVE_COMMODITY] is None, (
            f"{sub}: cumulative_commodity populated unexpectedly "
            f"(fixture has no commodity ladder)")
        assert totals[sub][K.HANDOFF_CUMULATIVE_CO2] is None, (
            f"{sub}: cumulative_co2 populated unexpectedly "
            f"(fixture has no CO2 method)")
        assert h.divest_cumulative is None, (
            f"{sub}: divest_cumulative populated unexpectedly "
            f"(fixture has no divest)")
        assert h.realized_retire is None, (
            f"{sub}: realized_retire populated unexpectedly "
            f"(fixture has no divest; the rows of a chain that retires are in "
            f"test_retire_built_cohorts)")
        assert not hasattr(h, "fix_storage"), (
            f"{sub}: wide fix_storage field unexpectedly resurrected — "
            f"data flows via the three narrow "
            f"fix_storage_{{quantity,price,usage}} fields")

        rc = h.realized_cohort

        # Unique (entity, cohort) keys — no duplicate-row leakage from
        # the chain-cumulation step.
        assert rc.unique(["entity", "cohort"]).height == rc.height, (
            f"{sub}: realized_cohort has duplicate (entity, cohort) rows")

        # Cross-solve carryover: every cohort of the prior solve's handoff
        # persists in this solve's handoff, its size never smaller (the
        # generation rows of a reinvest_automatic chain have no size).
        cur = {(r["entity"], r["cohort"]): r["size"] for r in rc.iter_rows(named=True)
               if r["kind"] != "generation"}
        missing = set(prev) - set(cur)
        assert not missing, (
            f"{sub}: prior-solve cohorts missing from current handoff: "
            f"{sorted(missing)[:5]} — the chain-cumulative carrier must persist "
            f"all earlier investments.")
        assert all(cur[k] >= v for k, v in prev.items()), (
            f"{sub}: a carried cohort's size shrank")
        prev = cur

        # roll_end_state — battery node only, per-roll v_state at last (d, t).
        rs = sols[sub].realized_end.roll_end_state
        assert "node" in rs.columns and "value" in rs.columns, (
            f"{sub}: roll_end_state missing expected columns; got {rs.columns}")
        assert rs.height >= 1, (
            f"{sub}: roll_end_state empty — battery should produce a row")

        # cum_sim_hours — chain-cumulative per-period; one row added per
        # realised period and non-decreasing per-period values.
        assert csh.height > prev_csh_height, (
            f"{sub}: cum_sim_hours height {csh.height} did not exceed "
            f"prior solve's {prev_csh_height} — one row should be added "
            f"per newly realised period.")
        # The canonical column is ``p_ladder_cum_sim_hours`` (matches the
        # ``solve_data/`` Provider key schema).
        cum_col = "p_ladder_cum_sim_hours"
        assert (csh[cum_col].to_list() == sorted(csh[cum_col].to_list())
                or csh.height == 1), (
            f"{sub}: cum_sim_hours per-period values not monotone")
        prev_csh_height = csh.height
