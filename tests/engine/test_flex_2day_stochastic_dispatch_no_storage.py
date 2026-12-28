"""``2_day_stochastic_dispatch`` without storage (``hydro_reservoir.node_type = commodity``): the weights of the fan's
forecasts, which multiply every operating cost.  Four forecasts share one period, 0.25 each; the period label has
none, as it has no dispatch.
"""

import polars as pl

from tests._support.load import load_scenario
import pytest

pytestmark = pytest.mark.solver


# Scenario added to ``stochastics.json`` via
# ``tests/fixtures/_augment_workdir_scenarios.py``.  ``2_day_stochastic_dispatch``
# + alternative ``no_storage_override`` (drains hydro_reservoir state by
# setting ``node_type='commodity'``).
SCENARIO = "2_day_stochastic_dispatch_no_storage"


def test_forecast_weights_without_storage(scenario_run):
    run = scenario_run(SCENARIO, db_fixture="stochastic")
    # The stochastic solve (the realization solve the fan's designation adds runs after it).
    data = load_scenario(run, step="2day_dispatch")

    # Fixture sanity — stochastic data populated.
    assert data.pdt_branch_weight is not None, (
        "pdt_branch_weight should be populated for a stochastic fixture")
    assert data.pd_branch_weight is not None
    assert data.dt_non_anticipativity is not None
    assert data.period_branch_full is not None
    # Genuine 4-forecast fan (realized retagged to a forecast) at weight
    # 0.25 each; the period label period1 has no dispatch (no (d, t) weight
    # row) and a weight-0 period-level row.
    weights = data.pdt_branch_weight.frame
    assert weights.filter(pl.col("d") == "period1").height == 0
    pd_label = data.pd_branch_weight.frame.filter(pl.col("d") == "period1")
    assert pd_label.height == 1
    assert abs(float(pd_label["value"].sum())) < 1e-12
    # The four FORECAST siblings sit on the suffixed periods, 0.25 each.
    siblings_t1 = (weights
        .filter(pl.col("t") == "t0001")
        .filter(pl.col("d").is_in([
            "period1_realized", "period1_upper",
            "period1_lower", "period1_mid"])))
    assert siblings_t1["value"].to_list() == pytest.approx([0.25] * 4, abs=1e-12)
