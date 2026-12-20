"""Diagnostic for the CO2 rolling-handoff carrier through ``run_chain_from_db``.

Mirrors flextool's ``test_co2_rolling_handoff.py`` (which unit-tests
flextool's own ``write_co2_rolling_accumulators`` writer): exercises
the same CARRIER — the rolling cumulative-CO2 accumulator passed
between solves — but through ``run_chain_from_db`` +
``build_handoff_from_solution`` instead of flextool's CSV writer.

The run's realized timeline holds this total (``handoff/cumulative_co2``
as a sub-solve reads it, ``produced_handoff/cumulative_co2`` after it).
None of these fixtures has a CO2 cap with realized tonnes (every one
either uses ``co2_method=period`` without a cap or has no CO2 group at
all), so it stays empty.

This file pins down those facts as a regression guard:

* Multi-solve scenarios have an empty CO2 total after every sub-solve.
* The on-disk ``co2_cum_realized_tonnes.csv`` snapshot is header-
  only (no rolling CO2 group active) and is not clobbered by
  ``run_chain_from_db``.

When polar_high gains support for cumulative CO2 (Phase-2 work
documented in ``audit/handoff_full_parity_gaps.md``), this test
file is the right place to extend with the value-level checks
flextool's unit tests cover (uniform-split realized-MWh
attribution, prior-accumulator carryover, lookahead exclusion,
removal/sink-side subtraction).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.preprocess import _provider_keys as K
from tests._support.provider import record_totals

pytestmark = pytest.mark.solver


# Scenarios chained through both ``co2_method=period`` (5weeks) and
# no-CO2-group (multi_year, 4solve) paths.
SCENARIOS = (
    "5weeks_invest_fullYear_dispatch_coal_wind",  # has group__co2_method
    "wind_battery_invest_lifetime_renew_4solve",   # no CO2 group
    "multi_year",                                  # no CO2 group
)


def _co2_csv_text(work: Path, sub_solve: str) -> str:
    p = work / f"solve_data_{sub_solve}" / "co2_cum_realized_tonnes.csv"
    return p.read_text() if p.exists() else ""


def test_chain_cumulative_co2_handoff_diagnostic(scenario_workdir, monkeypatch) -> None:
    """Three-part diagnostic on the CO2 rolling carrier across every
    available multi-solve fixture:

    1. The realized CO2 total is empty after every sub-solve.
    2. The on-disk ``co2_cum_realized_tonnes.csv`` snapshot is header-
       only — mirrors flextool's
       ``test_writer_no_co2_groups_emits_header_only`` invariant.
    3. ``run_chain_from_db`` does not write that file (no byte drift between
       two consecutive runs).

    Becomes meaningful when a fixture with ``co2_method=total`` lands;
    parts (1) and (2) will then need updating to assert the carrier's
    value-level correctness.
    """
    for scenario_name in SCENARIOS:
        work = scenario_workdir(scenario_name)
        db_path = work / "tests.sqlite"
        totals = record_totals(monkeypatch)
        sols = run_chain_from_db(db_path, scenario_name=scenario_name)
        assert sols, f"{scenario_name}: chain produced no sub-solves"

        # (1) The total is empty — no fixture has a capped CO2 group with realized tonnes.
        assert set(totals) == set(sols), scenario_name
        for sub_solve, after in totals.items():
            assert after[K.HANDOFF_CUMULATIVE_CO2] is None, (
                f"{scenario_name}/{sub_solve}: realized CO2 total unexpectedly populated")

        # (2) Snapshot file is header-only or absent.
        for sub_solve in sols:
            text = _co2_csv_text(work, sub_solve)
            if not text:
                continue
            lines = [ln for ln in text.strip().split("\n") if ln.strip()]
            assert len(lines) <= 1, (
                f"{scenario_name}/{sub_solve}: co2_cum_realized_tonnes.csv has "
                f"{len(lines)} lines, expected header-only:\n{text}"
            )

        # (3) No-clobber: re-running the chain doesn't alter the file.
        pre = {sub: _co2_csv_text(work, sub) for sub in sols}
        run_chain_from_db(db_path, scenario_name=scenario_name)
        post = {sub: _co2_csv_text(work, sub) for sub in sols}
        for sub in sols:
            assert pre[sub] == post[sub], (
                f"{scenario_name}/{sub}: co2_cum_realized_tonnes.csv drifted "
                f"across two run_chain_from_db invocations — polar_high must "
                f"not write this file."
            )
