"""Values the engine reads from the database for a solve, and the readers it takes them from.

* ``test_inmemory_reader_*`` — unit tests for the
  :class:`InMemoryReader` ``InputSource`` Protocol implementation.

* ``test_load_flextool_*`` — edge cases for the source-aware
  ``load_flextool`` entry point.

* ``test_resolved_default_landed`` — v56 None-default policy regression
  matrix: each engine-substituted default must surface as ``None`` via
  ``SpineDbReader.parameter_default`` (engine-side fallback is the
  source of truth).

* A handful of singletons (``test_p_entity_max_units_canonical_test_a_lot``,
  ``test_e_invest_total_method_filter_test_a_lot``,
  ``test_p_entity_max_units_invest_no_limit_y2020_2029_1x10y``,
  ``test_lifetime_no_investment_filters_ed_invest_set``,
  ``test_lifetime_choice_truncates_p_entity_all_existing``,
  ``test_multi_solve_handoff_p_entity_all_existing_chain``,
  ``test_dispatch_only_gate_blanks_invest_cascade``) that check the
  field of a rebuild from the post-solve provider against the FlexData
  the cascade itself built (``run.last_flex_data``) and pin literal
  expected values for invest-cascade / lifetime-cascade behaviour.

Each test runs its scenario's cascade through the session-cached
``scenario_run`` factory (``tests/conftest.py``), built from the
JSON-backed SpineDB fixtures.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine import InMemoryReader, load_flextool
from flextool.engine.preprocess.params import _direct as dp
from polar_high import Param
from tests._support.fields import field_diff
from tests._support.load import clone_provider, load_scenario


# ---------------------------------------------------------------------------
# Helpers


def _rebuild(scenario_run, scenario: str):
    """``(run, rebuilt FlexData, cascade FlexData)`` for the scenario's last step.

    The rebuild is the production loader call on the run's post-solve provider (``load_scenario``); the
    cascade FlexData is the one the cascade itself built and solved (``run.last_flex_data``).
    """
    run = scenario_run(scenario)
    assert run.last_flex_data is not None, f"{scenario}: the cascade kept no FlexData"
    return run, load_scenario(run), run.last_flex_data


def _assert_rebuild_equal(data, cascade, field: str, scenario: str) -> None:
    diff = field_diff(getattr(data, field), getattr(cascade, field))
    assert diff is None, f"{field}: rebuild != cascade on {scenario}: {diff}"


# ---------------------------------------------------------------------------
# Singletons — invest / lifetime cascade literal-value regression guards
#
# Each test checks the field of a rebuild from the post-solve provider against the cascade's own
# FlexData (these used to compare a CSV load with a DB-direct load of the same, DB-derived snapshot,
# which could no longer fail), plus the literal values the docstring pins.


def test_p_entity_max_units_canonical_test_a_lot(scenario_run):
    """`p_entity_max_units` mirrors flextool's
    ``entity_period_calc_params.py:1718-1761`` (max_capacity / unitsize
    per entity × period_in_use) on ``test_a_lot``.

    Pre-fix: DB-direct emitted only entities with explicit
    ``invest_max_period`` (≈3 rows), CSV path had 56.  Post-fix:
    full per-(entity, period) coverage including the
    ``existing + invest_no_limit`` blanket cap and unitsize cascade.
    """
    _, data, cascade = _rebuild(scenario_run, "test_a_lot")
    assert data.p_entity_max_units is not None
    _assert_rebuild_equal(data, cascade, "p_entity_max_units", "test_a_lot")


def test_e_invest_total_method_filter_test_a_lot(scenario_run):
    """`e_invest_total` filters ``entity__invest_method`` by the four
    INVEST_TOTAL enum values (``invest_total / invest_period_total /
    invest_retire_total / invest_retire_period_total``) — NOT by
    ``invest_max_total > 0``.  On
    ``test_a_lot`` every entity uses ``invest_no_limit``, so
    ``e_invest_total`` is empty.
    """
    _, data, cascade = _rebuild(scenario_run, "test_a_lot")
    _assert_rebuild_equal(data, cascade, "e_invest_total", "test_a_lot")


def test_p_entity_max_units_invest_no_limit_y2020_2029_1x10y(scenario_run):
    """Regression for the ``invest_no_limit`` blanket-cap branch.

    On ``y2020_2029_1x10y``:
      * ``coal_plant`` uses ``invest_method=invest_total`` →
        max_capacity = existing(100) + invest_max_total(700) = 800.
      * ``wind_plant`` uses ``invest_method=invest_no_limit`` →
        max_capacity = existing(1000) + p_unconstrained_flow_cap(1e6)
        = 1001000.
      * Both divided by their unitsize cascade values
        (100, 1000) yield 8.0 and 1001.0 — pinned in this test.
    """
    _, data, cascade = _rebuild(scenario_run, "y2020_2029_1x10y")
    assert data.p_entity_max_units is not None
    _assert_rebuild_equal(data, cascade, "p_entity_max_units", "y2020_2029_1x10y")
    # Pin exact values for the coal_plant / wind_plant rows.
    db_rows = {(e, d): v
                for e, d, v in data.p_entity_max_units.frame.iter_rows()}
    assert db_rows[("coal_plant", "p2020")] == pytest.approx(8.0)
    assert db_rows[("wind_plant", "p2020")] == pytest.approx(1001.0)


def test_lifetime_no_investment_filters_ed_invest_set(scenario_run):
    """``lifetime_method=no_investment`` entities whose lifetime
    window has expired must be anti-joined out of ``ed_invest_set``.

    Regression for ``multi_year_wind_no_investment``: ``wind_plant``
    has ``lifetime=10`` and ``no_investment``; with periods at years
    [0, 5, 10, 15] (end of life 0 + 10 = 10) we need ed_invest to drop
    ``(wind_plant, p2030)`` and ``(wind_plant, p2035)`` (yr 10, 15 ≥ 10).
    """
    _, data, cascade = _rebuild(scenario_run, "multi_year_wind_no_investment")
    _assert_rebuild_equal(data, cascade, "ed_invest_set", "multi_year_wind_no_investment")
    db_set = data.ed_invest_set.sort("e", "d")
    # Specifically, wind_plant must NOT appear at p2030 / p2035.
    forbidden_rows = db_set.filter(
        (pl.col("e") == "wind_plant")
        & pl.col("d").is_in(["p2030", "p2035"]))
    assert forbidden_rows.height == 0, (
        f"wind_plant unexpectedly present in ed_invest at expired "
        f"periods: {forbidden_rows}")


def test_lifetime_choice_truncates_p_entity_all_existing(scenario_run):
    """``lifetime_method=reinvest_choice`` truncates
    ``p_entity_all_existing`` past the lifetime expiry.

    Regression for ``wind_battery_invest_lifetime_choice``:
    ``wind_plant`` has ``lifetime=5`` and ``reinvest_choice``; existing
    capacity is 1000 at p2020 (yr=0) but must be 0 at p2025 (yr=5)
    and beyond.  This cascades through ``p_state_existing_capacity``,
    ``p_process_existing_count``, ``p_flow_upper_existing``.
    """
    _, data, cascade = _rebuild(scenario_run, "wind_battery_invest_lifetime_choice")
    _assert_rebuild_equal(data, cascade, "p_entity_all_existing", "wind_battery_invest_lifetime_choice")
    db_pae = data.p_entity_all_existing.frame.sort("e", "d")
    # Spot-check wind_plant at expired periods.
    wp = db_pae.filter(pl.col("e") == "wind_plant").sort("d")
    wp_dict = {row["d"]: row["value"] for row in wp.iter_rows(named=True)}
    assert wp_dict.get("p2020", 0.0) > 0.0
    for d in ("p2025", "p2030", "p2035"):
        assert wp_dict.get(d, 0.0) == 0.0, (
            f"wind_plant at {d} expected 0, got {wp_dict.get(d)}")


def test_multi_solve_handoff_p_entity_all_existing_chain(scenario_run):
    """Multi-solve handoff: the last sub-solve's
    ``p_entity_all_existing`` carries the chained existing capacity from
    prior solves (the post-solve provider's handoff frames), not the raw
    ``entity.existing`` (which represents only the first solve's
    pre-existing capacity).

    Regression for ``wind_battery_invest_lifetime_renew_4solve``
    sub-solve y2035_5week (the 4th in the chain): ``battery`` arrives
    at p2035 with cumulative capacity ≈ 850, ``wind_plant`` ≈ 2289.7
    — neither value is in ``entity.existing`` (raw values are 50 and
    1000 respectively).
    """
    scenario = "wind_battery_invest_lifetime_renew_4solve"
    _, data, cascade = _rebuild(scenario_run, scenario)
    _assert_rebuild_equal(data, cascade, "p_entity_all_existing", scenario)
    db_pae = data.p_entity_all_existing.frame.sort("e", "d")
    # The chained values must be read, not raw entity.existing.
    rows = {(r["e"], r["d"]): r["value"]
             for r in db_pae.iter_rows(named=True)}
    assert rows.get(("battery", "p2035"), 0) > 800, (
        "battery at p2035 should be the chained ~850, not raw 50")
    assert rows.get(("wind_plant", "p2035"), 0) > 2000, (
        "wind_plant at p2035 should be the chained ~2289, not raw 1000")


def test_dispatch_only_gate_blanks_invest_cascade(scenario_run):
    """When the active solve has no ``invest_periods`` (dispatch-only),
    `_load_invest` returns blank — every invest-cascade Param is None.
    The DB-direct path must mirror that: clear the direct and projected
    invest values so dispatch-only solves don't accidentally activate
    invest constraints.

    ``5weeks_invest_fullYear_dispatch_coal_wind`` is the
    canonical regression: it carries an
    ``invest_max_total = 700`` for ``coal_plant`` in the DB, but the
    active ``y2020_fullYear_dispatch`` solve has empty
    ``invest_periods`` so ed_invest is empty.  The load must emit
    ``e_invest_max_total = None`` — not a 1-row frame.
    """
    _, data, cascade = _rebuild(scenario_run, "5weeks_invest_fullYear_dispatch_coal_wind")
    # Every invest cascade field is None on dispatch-only, in the rebuild and in the cascade's FlexData.
    for field in ("e_invest_total", "e_invest_max_total",
                   "e_invest_min_total", "p_entity_max_units",
                   "ed_invest_set"):
        assert getattr(data, field) is None, f"{field} rebuild unexpectedly non-None"
        assert getattr(cascade, field) is None, f"{field} cascade unexpectedly non-None"


# ---------------------------------------------------------------------------
# InMemoryReader unit tests — Protocol exercise without sqlite


def test_inmemory_reader_basic_lookup():
    src = InMemoryReader(
        entities={
            "node": pl.DataFrame({"name": ["n1", "n2", "n3"]}),
            "commodity__node": pl.DataFrame(
                {"commodity": ["coal"], "node": ["n1"]}),
        },
        parameters={
            ("node", "penalty_up"): pl.DataFrame(
                {"name": ["n1", "n2"], "value": [100.0, 200.0]}),
            ("node", "node_type"): pl.DataFrame(
                {"name": ["n1"], "value": ["balance"]}),
        },
        defaults={
            ("node", "penalty_up"): 10000.0,
            ("node", "node_type"): "balance",
        },
    )
    # entities lookup
    assert src.entities("node").height == 3
    assert src.entities("commodity__node").columns == ["commodity", "node"]
    # parameter lookup
    pu = src.parameter("node", "penalty_up")
    assert pu["value"].to_list() == [100.0, 200.0]
    # defaults
    assert src.parameter_default("node", "penalty_up") == 10000.0
    assert src.parameter_default("node", "node_type") == "balance"
    # absent default
    assert src.parameter_default("node", "inflow") is None
    # unknown class / param raise KeyError
    with pytest.raises(KeyError):
        src.entities("zzz_unknown")
    with pytest.raises(KeyError):
        src.parameter("node", "zzz_unknown")


def test_inmemory_reader_drives_direct_param_helper():
    """The Direct Param helpers compose against the InputSource
    Protocol — exercise one end-to-end without sqlite.
    """
    src = InMemoryReader(
        entities={
            "commodity": pl.DataFrame({"name": ["coal", "gas"]}),
        },
        parameters={
            ("commodity", "co2_content"): pl.DataFrame({
                "name": ["coal", "gas"],
                "value": [0.34, 0.20],
            }),
        },
    )
    p = dp.p_co2_content_from_source(src)
    assert isinstance(p, Param)
    assert p.dims == ("c",)
    assert p.frame.sort("c")["value"].to_list() == [0.34, 0.20]


def test_inmemory_reader_none_default_skip():
    """Empty parameter frame → helper returns None (no synthetic rows).

    Mirrors the §4.5 None-skip default policy.
    """
    src = InMemoryReader(
        entities={
            "commodity": pl.DataFrame({"name": ["coal"]}),
        },
        parameters={
            ("commodity", "co2_content"): pl.DataFrame(
                schema={"name": pl.Utf8, "value": pl.Float64},
            ),
        },
    )
    p = dp.p_co2_content_from_source(src)
    assert p is None


# ---------------------------------------------------------------------------
# Source-aware load_flextool — DB-direct override smoke tests


def test_load_flextool_db_reader_override(scenario_run):
    """``load_flextool(folder, provider=..., db_reader=reader)`` produces a
    FlexData where the first-wave Direct fields have been replaced by
    frames sourced from the SpineDB scenario.
    """
    db_data = load_scenario(scenario_run("test_a_lot"))
    # The DB-direct override should populate p_co2_content from the
    # commodity.co2_content parameter even when the CSV path sourced
    # it via _load_co2_price's gating.
    assert db_data.p_co2_content is not None
    co2_frame = db_data.p_co2_content.frame
    assert "c" in co2_frame.columns and "value" in co2_frame.columns
    assert co2_frame.filter(pl.col("c") == "coal")["value"][0] == pytest.approx(0.34)


def test_load_flextool_rejects_invalid_db_reader(scenario_run):
    """``db_reader`` arg must implement the InputSource Protocol."""
    run = scenario_run("coal")
    with pytest.raises(TypeError):
        load_flextool(run.load_folder, provider=clone_provider(run.last.provider), db_reader=object())


# ---------------------------------------------------------------------------
# v56 None-default policy regression guard — schema defaults stay None
#
# Each (entity_class, parameter_name) below historically had a Python
# convention default applied by the engine (1.0 for *_unitsize, 0.0 for
# loss/rate/load/reservation rows).  The v56 audit (see
# _audit_reports/v56_default_audit.md and commit 10d9a21f) committed to
# a "None-default" policy: spinedb_schema.json carries
# ``default_value = None`` for every such row, and consumers fall back
# to the engine's hard-coded substitute at read time (e.g. the min_load
# projections in params/_projection/_process.py).  Regression here would mean a vendored
# JSON drifted *to* a non-None default — silently bypassing the
# engine-side fallback and breaking the contract that the schema only
# declares user-overridable defaults.

# (entity_class, parameter_name, expected_default)
RESOLVED_DEFAULTS = [
    ("unit", "virtual_unitsize", None),
    ("node", "virtual_unitsize", None),
    ("connection", "virtual_unitsize", None),
    ("unit", "min_load", None),
    ("node", "self_discharge_loss", None),
    ("model", "social_discount_rate", None),
    ("reserve__upDown__group", "reservation", None),
]


@pytest.mark.parametrize("entity_class, param_name, expected",
                         RESOLVED_DEFAULTS,
                         ids=[f"{c}.{p}" for c, p, _ in RESOLVED_DEFAULTS])
def test_resolved_default_landed(entity_class, param_name, expected,
                                  scenario_run):
    """v56 None-default policy: each historical Python-convention default
    must surface as ``None`` through ``SpineDbReader.parameter_default``,
    confirming the engine-side substitution path is still the source of
    truth.  The fixture (``test_a_lot``) descends from ``tests.json``,
    one of the three JSON sources that participate in the policy.  A
    future JSON edit that bakes a default back into the schema breaks
    here rather than silently bypassing the engine's fallback.
    """
    reader = scenario_run("test_a_lot").reader()
    actual = reader.parameter_default(entity_class, param_name)
    assert actual == expected, (
        f"{entity_class}.{param_name} default: expected {expected}, "
        f"got {actual!r} — v56 None-default policy regression"
    )
