"""The rolls of a rolling solve share a price ladder's quantity by the hours they reach, less what earlier rolls bought.

Model: ``coal`` of ``tests.json`` (scenario chain init, west, coal) as a rolling solve ``y2020_2day_dispatch`` over
p2020 and p2025, 48 h and one year each, in rolls of 24 h: two rolls per period, four in all.  Coal tier ``1`` costs 20
up to 8 760 MWh, tier ``2`` 50 without limit; the plant burns about 29 000 MWh of coal per roll, so every roll buys all of
tier ``1`` that it may.

* ``price_ladder_annual``: 8 760 MWh a year is 8 760 · 48/8760 = 48 MWh in the 48 h of a period.  The first roll reaches
  half of the period: 24 MWh; the second all of it: 48 − 24 = 24.  The next period starts anew: 24, 24.
* ``price_ladder_cumulative``: 8 760 MWh in all, for the two years.  One MWh of the solved hours stands for 8760/48 =
  182.5 MWh.  Every roll reaches a quarter of the two years more: 2 190 / 182.5 = 12 MWh.

If every roll got its whole period, the rolls would buy 48, 0, 48, 0 (annual) and 24, 0, 24, 0 (cumulative); without
the purchases of the earlier rolls 24, 48, 24, 48 and 12, 24, 36, 48.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from spinedb_api import Array, Map

from tests.db_utils import json_to_db

from flextool.engine import run_chain_from_db
from flextool.update_flextool.db_handle import open_database_mapping

TEST_DIR = Path(__file__).parent
QUANTITY = 8760.0


def _add_within_period_rolling_scenarios(
    db_url: str,
    *,
    ladder_method: str,
    tier1_quantity_mwh: float,
    tier2_price: float,
    scenario_name: str,
    alternative_name: str,
) -> None:
    """Add the scenario *scenario_name* of the module docstring: coal on the ladder *ladder_method* (the name of the
    ``price_method`` and of its parameter) in *alternative_name*, the rolling solve in ``<alternative_name>_rolling``."""
    from spinedb_api import import_data

    ladder = Map(["1", "2"], [Map(["price", "quantity"], [20.0, tier1_quantity_mwh]),
                              Map(["price", "quantity"], [tier2_price, float("inf")])], index_name="tier")
    periods = ["p2020", "p2025"]
    rolling = f"{alternative_name}_rolling"
    chain = ["init", "west", "coal", alternative_name, rolling]
    solve = [("solve_mode", "rolling_window"), ("rolling_solve_horizon", 24.0), ("rolling_solve_jump", 24.0),
             ("period_timeset", Map(periods, ["2day", "2day"], index_name="period")),
             ("realized_periods", Array(periods, value_type=str, index_name="period")),
             ("years_represented", Map(periods, [1.0, 1.0], index_name="period"))]
    with open_database_mapping(db_url) as db_map:
        _, errors = import_data(
            db_map,
            alternatives=[(alternative_name, ""), (rolling, "")],
            scenarios=[(scenario_name, False, "")],
            scenario_alternatives=[(scenario_name, alt, after) for alt, after in zip(chain, [*chain[1:], None])],
            parameter_values=[("commodity", "coal", "price_method", ladder_method, alternative_name),
                              ("commodity", "coal", ladder_method, ladder, alternative_name),
                              *(("solve", "y2020_2day_dispatch", name, value, rolling) for name, value in solve)],
        )
        if errors:
            raise RuntimeError(f"Import errors: {errors}")
        db_map.commit_session(f"Add rolling scenario {scenario_name}")


def _db(tmp_path: Path, method: str) -> str:
    url = json_to_db(TEST_DIR / "fixtures" / "tests.json", tmp_path / "tests.sqlite")
    # An alternative of its own: a ladder that tests.json has in the same alternative would be merged with this one.
    _add_within_period_rolling_scenarios(url, ladder_method=method, tier1_quantity_mwh=QUANTITY, tier2_price=50.0,
                                         scenario_name="rolling_ladder", alternative_name="rolling_ladder")
    return url


@pytest.mark.parametrize("method, per_roll", [("price_ladder_annual", 24.0), ("price_ladder_cumulative", 12.0)])
def test_every_roll_buys_the_part_it_reaches(tmp_path: Path, method: str, per_roll: float) -> None:
    steps = list(run_chain_from_db(_db(tmp_path, method), "rolling_ladder", work_folder=tmp_path / "w",
                                   keep_solutions=True).values())
    tier = pl.col("i").cast(pl.Utf8)
    trades = [step.solution.value("v_trade").filter(pl.col("c").cast(pl.Utf8) == "coal") for step in steps]
    assert [t.filter(tier == "1")["value"].sum() for t in trades] == pytest.approx([per_roll] * 4, rel=1e-9)
    assert all(t.filter(tier == "2")["value"].sum() > 1e4 for t in trades), "tier 1 is not short of the need"
    # The running totals after the last roll: what each period bought, without the unlimited tier, and its hours.
    provider = steps[-1].flex_data_provider
    bought = provider.get("produced_handoff/cumulative_commodity")
    assert bought.select("commodity", "tier", "period").rows() == [("coal", "1", "p2020"), ("coal", "1", "p2025")]
    assert bought["p_ladder_cum_realized_mwh"].to_list() == pytest.approx([2 * per_roll] * 2, rel=1e-9)
    assert dict(provider.get("produced_handoff/cum_sim_hours").rows()) == {"p2020": 48.0, "p2025": 48.0}


# ---------------------------------------------------------------------------
# Cross-solve memory: same-level cold-rebuild must not stack two footprints.
# ---------------------------------------------------------------------------
def test_same_level_cold_rebuild_releases_prior_highs(
    tmp_path, monkeypatch,
) -> None:
    """Within-period rolling cold-rebuild (ladder Params differ each roll →
    ``_IncompatibleUpdate`` → cold rebuild, same ``level_key``) must release
    the PRIOR roll's ``Solution.highs`` BEFORE the next roll builds its LP —
    otherwise two same-level footprints coexist (the DES 7/9
    dispatch-on-dispatch stack).  Structural assertion via the env-gated
    cross-level audit; LP is trivial so no GB needed.
    """
    from flextool.engine.solve import _orchestration

    monkeypatch.setenv("FLEXTOOL_LEVEL_RELEASE_AUDIT", "1")
    _orchestration._memory._LEVEL_RELEASE_AUDIT.clear()

    run_chain_from_db(
        _db(tmp_path, "price_ladder_cumulative"), "rolling_ladder", work_folder=tmp_path / "w",
        warm=True, keep_solutions=False,
    )

    audit = _orchestration._memory._LEVEL_RELEASE_AUDIT
    cold = [r for r in audit if r.get("kind") == "cold_rebuild"]
    assert cold, (
        "no cold-rebuild audit records — scenario did not cold-rebuild "
        "(expected ladder _IncompatibleUpdate per roll)"
    )
    violations = [r for r in cold if r.get("violators")]
    assert not violations, (
        "a prior same-level roll's Solution.highs was still live at a cold "
        "rebuild, stacking two footprints (same-level retention bug). "
        f"Records: {violations}"
    )
