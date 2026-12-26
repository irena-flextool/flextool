"""Values that make no sense or are almost surely typing mistakes (#170).

``validate_basic_sanity`` (``input_derivation.run``, before the parameter read) stops the run on values the model
cannot use sensibly and warns about values that are likely entered in the wrong unit.  Before the check:
``efficiency 0`` turned coal_plant off, ``efficiency -0.4`` paid it to run, ``capacity_max_coeff -1`` and a minimum
above its maximum ended "infeasible on presolve" without a hint, and ``availability 95`` made more capacity than
there is, all without a word; a negative ``virtual_unitsize`` (reported as ignored) still multiplied the
capacity.  A negative ``existing`` is supported (anti-energy) but warned about.  (``existing`` as a time series or keyed by time steps or numbers is
``validate_period_keys``': ``test_period_key_checks.py``.)

Databases: ``tests/fixtures/tests.json`` + one override alternative on ``init, west, coal`` (coal_plant: input
coal_market, output west, efficiency 0.4, existing 500; model period p2020, timeline t0001..t0072) or on
``init, west, coal, wind, network`` (connection west_east).  Messages are the expected text, written by hand.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.coded_warnings import capture_coded
from tests.db_utils import storage_rows
from tests.engine._unit_db import PLANT_CHAIN, b64, b64_auto, make_db, run

NETWORK_CHAIN = ["init", "west", "coal", "wind", "network"]
PREFIX = "Input values out of range:\n  "


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _f(x: float) -> list:
    return b64(x, "float")


def _map(data: list, index_type: str = "str") -> list:
    return b64({"index_type": index_type, "data": data}, "map")


def _validate(url: str, scenario: str) -> None:
    from flextool.input_derivation._validators import validate_basic_sanity
    from flextool.spinedb_backend import SpineDBBackend

    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping

    with SpineDBBackend(url, scenario) as backend:
        backend._db = StorageViewMapping(backend._db)  # the storages as the run reads them (input_derivation)
        validate_basic_sanity(backend)


def _error(tmp_path_factory, alt: str, values: list, chain: list[str] = PLANT_CHAIN) -> str:
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*make_db(tmp_path_factory, alt=alt, values=values, base_chain=chain))
    return str(err.value)


def test_zero_efficiency_stops_the_run(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="b170_eff0", base_chain=PLANT_CHAIN,
                        values=[["unit", "coal_plant", "efficiency", _f(0.0)]])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert str(err.value) == PREFIX + (
        "unit 'coal_plant' efficiency = 0 (alternative 'b170_eff0'): efficiency must be above 0 (0 gives no output, "
        "a negative value pays the unit to run). Use a fraction such as 0.4.")


def test_negative_connection_efficiency_names_the_period(tmp_path_factory) -> None:
    msg = _error(tmp_path_factory, "b170_conn_eff", [
        ["connection", "west_east", "efficiency", _map([["p2020", 0.9], ["p2030", -0.9]])]], NETWORK_CHAIN)
    assert "connection 'west_east' efficiency = -0.9 (alternative 'b170_conn_eff', at p2030): efficiency must " \
           "be above 0" in msg, msg


@pytest.mark.parametrize("alt, values, expected", [
    ("b170_minload", [["unit", "coal_plant", "min_load", _f(1.5)]],
     "unit 'coal_plant' min_load = 1.5 (alternative 'b170_minload'): min_load is a share of the online capacity "
     "and must lie in [0, 1] (e.g. 0.3 for 30 %)."),
    ("b170_avail_neg", [["unit", "coal_plant", "availability", _f(-0.1)]],
     "unit 'coal_plant' availability = -0.1 (alternative 'b170_avail_neg'): availability must be 0 or above."),
    ("b170_cmax", [["unit__outputNode", ["coal_plant", "west"], "capacity_max_coeff", _f(-1.0)]],
     "unit__outputNode 'coal_plant, west' capacity_max_coeff = -1 (alternative 'b170_cmax'): capacity_max_coeff "
     "must be 0 or above (it is the share of the capacity this output may use)."),
])
def test_out_of_range_values_are_errors(tmp_path_factory, alt, values, expected) -> None:
    assert expected in _error(tmp_path_factory, alt, values)


def test_invest_min_total_above_max_is_an_error(tmp_path_factory) -> None:
    msg = _error(tmp_path_factory, "b170_total", [
        ["unit", "coal_plant", "invest_method", b64("invest_total", "str")],
        ["unit", "coal_plant", "invest_min_total", _f(900.0)],
        ["unit", "coal_plant", "invest_max_total", _f(800.0)]])
    assert ("unit 'coal_plant' invest_min_total = 900 is above invest_max_total = 800 (alternatives 'b170_total', "
            "'b170_total'; invest_method invest_total): no capacity can meet both, so the problem is infeasible. "
            "Lower invest_min_total or raise invest_max_total.") in msg, msg


def test_invest_min_period_above_a_constant_max_is_an_error_per_period(tmp_path_factory) -> None:
    """Before the check this run ended 'infeasible on presolve' (FlexToolSolveError) without a hint."""
    url, scen = make_db(tmp_path_factory, alt="b170_period", base_chain=PLANT_CHAIN, values=[
        ["unit", "coal_plant", "invest_method", b64("invest_period", "str")],
        ["unit", "coal_plant", "invest_cost", _f(400.0)],
        ["unit", "coal_plant", "lifetime_technical", _f(30.0)],
        # the lifetime_method default before data version 86
        ["unit", "coal_plant", "lifetime_method", b64("reinvest_automatic", "str")],
        ["unit", "coal_plant", "invest_min_period", _map([["p2020", 200.0]])],
        ["unit", "coal_plant", "invest_max_period", _f(100.0)]])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert "unit 'coal_plant' invest_min_period = 200 is above invest_max_period = 100 in period p2020" \
        in str(err.value), str(err.value)


def test_min_above_max_is_silent_when_the_method_does_not_use_the_pair(tmp_path_factory) -> None:
    _validate(*make_db(tmp_path_factory, alt="b170_unused", base_chain=PLANT_CHAIN, values=[
        ["unit", "coal_plant", "invest_method", b64("invest_total", "str")],
        ["unit", "coal_plant", "invest_max_total", _f(1000.0)],
        ["unit", "coal_plant", "invest_min_period", _f(200.0)],
        ["unit", "coal_plant", "invest_max_period", _f(100.0)]]))


def test_cumulative_period_in_only_one_map_is_not_compared(tmp_path_factory) -> None:
    _validate(*make_db(tmp_path_factory, alt="b170_cum_apart", base_chain=PLANT_CHAIN, values=[
        ["unit", "coal_plant", "invest_method", b64("cumulative_limits", "str")],
        ["unit", "coal_plant", "cumulative_min_capacity", _map([["p2020", 900.0]])],
        ["unit", "coal_plant", "cumulative_max_capacity", _map([["p2030", 100.0]])]]))


def test_cumulative_min_above_max_in_a_shared_period_is_an_error(tmp_path_factory) -> None:
    msg = _error(tmp_path_factory, "b170_cum", [
        ["unit", "coal_plant", "invest_method", b64("cumulative_limits", "str")],
        ["unit", "coal_plant", "cumulative_min_capacity", _map([["p2020", 900.0]])],
        ["unit", "coal_plant", "cumulative_max_capacity", _map([["p2020", 100.0], ["p2030", 1000.0]])]])
    assert msg == PREFIX + (
        "unit 'coal_plant' cumulative_min_capacity = 900 is above cumulative_max_capacity = 100 in period p2020 "
        "(alternatives 'b170_cum', 'b170_cum'; invest_method cumulative_limits): no capacity can meet both, so the "
        "problem is infeasible. Lower cumulative_min_capacity or raise cumulative_max_capacity."), msg


@pytest.mark.parametrize("name", ["lifetime_technical", "payback_time"])
def test_zero_lifetime_of_an_investing_unit_is_an_error(tmp_path_factory, name) -> None:
    msg = _error(tmp_path_factory, f"b170_life_{name}", [
        ["unit", "coal_plant", "invest_method", b64("invest_no_limit", "str")],
        ["unit", "coal_plant", name, _f(0.0)],
        # the lifetime_method default before data version 86
        ["unit", "coal_plant", "lifetime_method", b64("reinvest_automatic", "str")],
    ])
    assert (f"unit 'coal_plant' {name} = 0 (alternative 'b170_life_{name}'): {name} must be above 0 when the unit "
            f"can invest or retire; with 0 the investment is charged for no years. Give the {name} in years.") in msg


@pytest.mark.parametrize("name", ["lifetime_technical", "payback_time"])
def test_zero_lifetime_without_investment_is_silent(tmp_path_factory, name) -> None:
    _validate(*make_db(tmp_path_factory, alt=f"b170_life_off_{name}", base_chain=PLANT_CHAIN,
                       values=[["unit", "coal_plant", name, _f(0.0)],
                               # the lifetime_method default before data version 86
                               ["unit", "coal_plant", "lifetime_method", b64("reinvest_automatic", "str")]]))


def test_negative_discount_rate_is_an_error(tmp_path_factory) -> None:
    """Before v79 a discount_rate ≤ 0 was read as 5 %; 0 is now 0 % and a negative rate is refused."""
    msg = _error(tmp_path_factory, "le_disc_neg", [["unit", "coal_plant", "discount_rate", _f(-0.01)]])
    assert ("unit 'coal_plant' discount_rate = -0.01 (alternative 'le_disc_neg'): discount_rate must be 0 or above "
            "(0 gives the straight-line annuity invest_cost / payback_time).") in msg, msg


def test_zero_discount_rate_is_silent(tmp_path_factory) -> None:
    _validate(*make_db(tmp_path_factory, alt="le_disc_zero", base_chain=PLANT_CHAIN, values=[
        ["unit", "coal_plant", "invest_method", b64("invest_no_limit", "str")],
        ["unit", "coal_plant", "invest_cost", _f(400.0)],
        ["unit", "coal_plant", "lifetime_technical", _f(30.0)],
        # the lifetime_method default before data version 86
        ["unit", "coal_plant", "lifetime_method", b64("reinvest_automatic", "str")],
        ["unit", "coal_plant", "discount_rate", _f(0.0)]]))


def test_investing_unit_with_a_cost_needs_a_lifetime(tmp_path_factory) -> None:
    msg = _error(tmp_path_factory, "le_life_missing", [
        ["unit", "coal_plant", "invest_method", b64("invest_no_limit", "str")],
        ["unit", "coal_plant", "invest_cost", _f(400.0)]])
    assert ("unit 'coal_plant' has no lifetime_technical, but it can invest (invest_method invest_no_limit) and has "
            "an invest_cost. Give the lifetime_technical in years.") in msg, msg


@pytest.mark.parametrize("alt, values", [
    ("le_life_default", []),
    ("le_life_bounded", [["unit", "coal_plant", "lifetime_method", b64("reinvest_choice", "str")]]),
    ("le_life_retire_stray_cost", [["unit", "coal_plant", "invest_method", b64("retire_no_limit", "str")],
                                   ["unit", "coal_plant", "invest_cost", _f(400.0)]]),
    ("le_life_invest_period_total_salvage", [
        ["unit", "coal_plant", "invest_method", b64("invest_period_total", "str")],
        ["unit", "coal_plant", "invest_max_period", _f(100.0)], ["unit", "coal_plant", "invest_max_total", _f(100.0)],
        ["unit", "coal_plant", "net_salvage_value", _f(100.0)]]),
])
def test_lifetime_not_needed_is_silent(tmp_path_factory, alt, values) -> None:
    """No lifetime_method without investment, reinvest_choice on existing capacity (without a lifetime_technical
    the capacity never ends, whatever the method), a retiring unit with a stray invest_cost (its annuity uses
    net_salvage_value), and an invest_period_total unit with existing capacity and a stray net_salvage_value (it
    cannot retire) need no lifetime."""
    _validate(*make_db(tmp_path_factory, alt=alt, base_chain=PLANT_CHAIN,
                       values=values or [["unit", "coal_plant", "efficiency", _f(0.4)]]))


@pytest.mark.parametrize("alt, values, chain, code, name, cls, detail", [
    ("b170_avail_pct", [["unit", "coal_plant", "availability", _f(95.0)]], PLANT_CHAIN,
     "W-0226", "coal_plant", "unit", "availability = 95 (alternative 'b170_avail_pct')"),
    ("b170_conn_gain", [["connection", "west_east", "efficiency", _f(1.1)]], NETWORK_CHAIN,
     "W-0222", "west_east", "connection", "efficiency = 1.1 (alternative 'b170_conn_gain')"),
    ("b170_vus", [["unit", "coal_plant", "virtual_unitsize", _f(0.0)]], PLANT_CHAIN,
     "W-0224", "coal_plant", "unit", "virtual_unitsize = 0 (alternative 'b170_vus')"),
])
def test_likely_unit_mistakes_warn(tmp_path_factory, alt, values, chain, code, name, cls, detail) -> None:
    with capture_coded() as got:
        _validate(*make_db(tmp_path_factory, alt=alt, values=values, base_chain=chain))
    assert got.names(code, cls=cls) == [name]
    assert got.detail(code, name) == detail


def test_negative_existing_of_a_unit_warns_and_the_run_continues(tmp_path_factory) -> None:
    """Anti-energy units are supported (the anti_energy_plant example), so a warning, not an error."""
    with capture_coded() as got:
        run(tmp_path_factory, *make_db(tmp_path_factory, alt="b170_anti", base_chain=PLANT_CHAIN,
                                       values=[["unit", "coal_plant", "existing", _f(-50.0)]]))
    assert got.names("W-0223", cls="unit") == ["coal_plant"]
    assert got.detail("W-0223", "coal_plant") == "existing = -50 (alternative 'b170_anti')"


def test_negative_existing_in_a_period_map_names_the_period(tmp_path_factory) -> None:
    with capture_coded() as got:
        _validate(*make_db(tmp_path_factory, alt="b170_anti_map", base_chain=PLANT_CHAIN,
                           values=[["unit", "coal_plant", "existing", _map([["p2020", -50.0]])]]))
    assert got.detail("W-0223", "coal_plant") == "existing = -50 (alternative 'b170_anti_map', at p2020)"


#: A storage on ``west`` (the node's storage existing is the storage's count, read through the storage view).
_WEST_STORAGE = storage_rows("west", unit_size_energy=1.0, pack=b64_auto)


def _west_storage(count: float) -> list:
    return [*_WEST_STORAGE[1], ["storage", "west", "number_of_existing_storages", _f(count)]]


def test_negative_existing_of_a_storage_warns(tmp_path_factory) -> None:
    """Named as the storage with its own parameter (the storage view reads the count as its node's ``existing``)."""
    with capture_coded() as got:
        _validate(*make_db(tmp_path_factory, alt="b170_node_neg", base_chain=PLANT_CHAIN, entities=_WEST_STORAGE[0],
                           values=_west_storage(-10.0)))
    assert got.names("W-0223", cls="storage") == ["west"]
    assert got.names("W-0223", cls="node") == []
    assert got.detail("W-0223", "west") == "number_of_existing_storages = -10 (alternative 'b170_node_neg')"


def test_negative_existing_of_a_connection_warns(tmp_path_factory) -> None:
    with capture_coded() as got:
        _validate(*make_db(tmp_path_factory, alt="b170_conn_neg", base_chain=NETWORK_CHAIN,
                           values=[["connection", "west_east", "existing", _f(-100.0)]]))
    assert got.names("W-0223", cls="connection") == ["west_east"]
    assert got.detail("W-0223", "west_east") == "existing = -100 (alternative 'b170_conn_neg')"


def test_zero_existing_is_silent(tmp_path_factory) -> None:
    with capture_coded() as got:
        _validate(*make_db(tmp_path_factory, alt="b170_ex0", base_chain=PLANT_CHAIN, values=[
            ["unit", "coal_plant", "existing", _f(0.0)], *_west_storage(0.0)], entities=_WEST_STORAGE[0]))
    assert "W-0223" not in got.codes()


def test_negative_virtual_unitsize_is_ignored(tmp_path_factory) -> None:
    """The warning says "ignored": the unit is one unit of its existing capacity (unitsize 200, capacity 200), not
    200 units of -5 MW (an anti-energy unit of -1000 MW, which the cascade made of any non-zero value)."""
    import polars as pl

    from tests.engine._unit_db import utf8

    with capture_coded() as got:
        steps = run(tmp_path_factory, *make_db(tmp_path_factory, alt="b170_vu_neg", base_chain=PLANT_CHAIN, values=[
            ["unit", "coal_plant", "existing", _f(200.0)], ["unit", "coal_plant", "virtual_unitsize", _f(-5.0)]]))
    assert got.detail("W-0224", "coal_plant") == "virtual_unitsize = -5 (alternative 'b170_vu_neg')"
    fd = next(iter(steps.values())).flex_data
    unitsize = utf8(fd.p_unitsize.frame).filter(pl.col("p") == "coal_plant")["value"].to_list()
    capacity = utf8(fd.p_entity_all_existing.frame).filter(pl.col("e") == "coal_plant")["value"].to_list()
    assert unitsize == [200.0]
    assert capacity == [200.0]


def test_profile_entered_as_percent_warns(tmp_path_factory) -> None:
    """``warn_profiles_as_percent`` names the profile, its alternative and the first time step above 1.5."""
    with capture_coded() as got:
        run(tmp_path_factory, *make_db(tmp_path_factory, alt="b170_wind_pct", base_chain=["init", "west", "wind"],
                                       values=[["profile", "wind_profile", "profile",
                                                _map([["t0001", 0.3], ["t0002", 35.0]])]]))
    assert got.names("W-0307") == ["wind_profile"]
    assert got.detail("W-0307", "wind_profile") == "35 (alternative 'b170_wind_pct', at t0002)"


def test_period_profile_entered_as_percent_warns(tmp_path_factory) -> None:
    """A profile map named ``period`` (the warning screens every stored value of a limiting profile): 35 in p2020
    is a percent, so W-0307 names the profile, its alternative and the period."""
    with capture_coded() as got:
        run(tmp_path_factory, *make_db(tmp_path_factory, alt="b170_wind_pct_period", base_chain=["init", "west", "wind"],
                                       values=[["profile", "wind_profile", "profile", b64(
                                           {"index_type": "str", "index_name": "period", "data": [["p2020", 35.0]]},
                                           "map")]]))
    assert got.names("W-0307") == ["wind_profile"]
    assert got.detail("W-0307", "wind_profile") == "35 (alternative 'b170_wind_pct_period', at p2020)"


def test_shares_slightly_above_one_are_silent(tmp_path_factory) -> None:
    """Measured or reanalysis capacity factors reach a little above 1 (rounding, over-performance)."""
    with capture_coded() as got:
        run(tmp_path_factory, *make_db(tmp_path_factory, alt="b170_cf", base_chain=["init", "west", "wind"], values=[
            ["profile", "wind_profile", "profile", _map([["t0001", 0.3], ["t0002", 1.0235]])],
            ["unit", "coal_plant", "availability", _f(1.2)]]))
    assert "W-0307" not in got.codes() and "W-0226" not in got.codes(), got.codes()


def test_errors_of_the_input_checks_come_in_one_message(tmp_path_factory) -> None:
    """A profile link without data, an out-of-range value and a mistyped period key: one error, one rerun."""
    url, scen = make_db(tmp_path_factory, alt="b170_all", base_chain=PLANT_CHAIN, values=[
        ["unit", "coal_plant", "efficiency", _f(0.0)],
        ["unit", "coal_plant", "startup_cost", _map([["y2020", 10.0]])]],
        entities=[["profile", "ghost", None], ["unit__node__profile", ["coal_plant", "west", "ghost"], None]])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert str(err.value) == (
        "Map keys that are not periods of any solve in the database:\n  unit 'coal_plant', parameter "
        "'startup_cost' (alternative 'b170_all'): map key 'y2020' is not a period. Did you mean 'p2020'?\nIf a key "
        "is a period of data you keep for other models, add it to model.periods_available."
        "\n\nProfile links without profile data:\n  unit__node__profile (coal_plant, west, ghost): profile 'ghost' "
        "has no value in any alternative, so it holds the flow at 0 (profile_method is upper_limit (the default)). "
        "Give the profile a value in an alternative of the scenario, set profile_method lower_limit or none, or "
        "remove the link."
        "\n\n" + PREFIX + "unit 'coal_plant' efficiency = 0 (alternative 'b170_all'): efficiency must be above 0 "
        "(0 gives no output, a negative value pays the unit to run). Use a fraction such as 0.4.")


# ---------------------------------------------------------------------------
# The age of existing capacity: age_at_model_start, or model.start_year − build_year


@pytest.mark.parametrize("alt, values, expected", [
    ("age_both", [["unit", "coal_plant", "age_at_model_start", _f(3.0)],
                  ["unit", "coal_plant", "build_year", _f(2017.0)],
                  ["model", "flexTool", "start_year", _f(2020.0)]],
     "unit 'coal_plant' has both age_at_model_start 3 and build_year 2017: give one of them (alternative "
     "'age_both')."),
    ("age_no_start", [["unit", "coal_plant", "build_year", _f(2017.0)]],
     "unit 'coal_plant' has build_year 2017 but the model has no start_year: give model.start_year, or use "
     "age_at_model_start (alternative 'age_no_start')."),
    ("age_negative", [["unit", "coal_plant", "age_at_model_start", _f(-2.0)]],
     "unit 'coal_plant' age_at_model_start = -2: the age must be 0 or more (alternative 'age_negative')."),
    ("age_built_late", [["unit", "coal_plant", "build_year", _f(2025.0)],
                        ["model", "flexTool", "start_year", _f(2020.0)]],
     "unit 'coal_plant' build_year 2025 is after model.start_year 2020: capacity built after the model start is "
     "an investment (alternative 'age_built_late')."),
])
def test_existing_age_errors(tmp_path_factory, alt, values, expected) -> None:
    msg = _error(tmp_path_factory, alt, values)
    assert msg == PREFIX + expected, msg


def test_model_start_years_must_agree(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="age_two_starts", base_chain=PLANT_CHAIN, values=[
        ["model", "flexTool", "start_year", _f(2020.0)], ["model", "other", "start_year", _f(2025.0)]],
        entities=[["model", "other", None]])
    with pytest.raises(FlexToolConfigError) as err:
        _validate(url, scen)
    assert str(err.value) == PREFIX + (
        "model.start_year differs between the models of the scenario: flexTool 2020 (alternative 'age_two_starts'), "
        "other 2025 (alternative 'age_two_starts'); give the models one start year.")


def test_age_and_build_year_with_a_start_year_are_silent(tmp_path_factory) -> None:
    _validate(*make_db(tmp_path_factory, alt="age_ok", base_chain=PLANT_CHAIN, values=[
        ["unit", "coal_plant", "build_year", _f(2017.0)], ["unit", "coal_chp", "age_at_model_start", _f(0.0)],
        ["model", "flexTool", "start_year", _f(2020.0)]]))


# ── a maximum the invest_method reads must be given ─────────────────────────────────────────────────────────────
#
# Before the check a missing invest_max_period / invest_max_total read as 0 (no investment, silently; with a minimum
# the problem was infeasible), a missing retire or cumulative maximum as no limit.  Now it is an input error: 0
# forbids, inf sets no limit.  Every method that reads a maximum, without it: one error per missing maximum, in the
# method's order.  The unit mx_unit has no values of its own (coal_plant has explicit zero maxima in the base fixture).
#
# An entity's own method with nothing stored for the limit is an error in every run.  Everything else ran before, so
# it is an error only where the limit would act: in a run that decides investments (_INVESTS; the base chain only
# dispatches).

_MX = [["unit", "mx_unit", None]]
#: The one solve of the base chain invests in its period.
_INVESTS = ["solve", "y2020_2day_dispatch", "invest_periods",
            b64({"value_type": "str", "data": ["p2020"], "index_name": "period"}, "array")]

_READS = {
    "invest_period": ("invest_max_period",),
    "invest_total": ("invest_max_total",),
    "invest_period_total": ("invest_max_period", "invest_max_total"),
    "retire_period": ("retire_max_period",),
    "retire_total": ("retire_max_total",),
    "retire_period_total": ("retire_max_period", "retire_max_total"),
    "invest_retire_period": ("invest_max_period", "retire_max_period"),
    "invest_retire_total": ("invest_max_total", "retire_max_total"),
    "invest_retire_period_total": ("invest_max_period", "invest_max_total", "retire_max_period", "retire_max_total"),
    "cumulative_limits": ("cumulative_max_capacity",),
}
#: What a 0 does, by the first word of the maximum.
_ZERO = {"invest": "forbids the investment", "retire": "forbids the retirement",
         "cumulative": "allows no capacity in service"}


def _mx_error(tmp_path_factory, alt: str, values: list) -> str:
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*make_db(tmp_path_factory, alt=alt, values=values, base_chain=PLANT_CHAIN, entities=_MX))
    return str(err.value)


def _missing_message(cls: str, name: str, method: str, limit: str) -> str:
    return (f"{cls} '{name}' has invest_method {method}, which reads {limit}, but the scenario gives no {limit}. "
            f"Give it a value: 0 {_ZERO[limit.split('_')[0]]}, inf sets no limit.")


@pytest.mark.parametrize("method", list(_READS))
def test_a_missing_maximum_the_method_reads_is_an_error(tmp_path_factory, method) -> None:
    msg = _mx_error(tmp_path_factory, f"mx_{method}", [["unit", "mx_unit", "invest_method", b64(method, "str")]])
    expected = [_missing_message("unit", "mx_unit", method, limit) for limit in _READS[method]]
    assert msg == PREFIX + "\n  ".join(expected), msg


@pytest.mark.parametrize("method", ["not_allowed", "invest_no_limit", "retire_no_limit", "invest_retire_no_limit"])
def test_a_method_without_limits_needs_no_maximum(tmp_path_factory, method) -> None:
    _validate(*make_db(tmp_path_factory, alt=f"mx_free_{method}", base_chain=PLANT_CHAIN, entities=_MX,
                       values=[["unit", "mx_unit", "invest_method", b64(method, "str")]]))


@pytest.mark.parametrize("value", [0.0, float("inf")], ids=["zero", "inf"])
def test_zero_and_inf_are_values_of_a_maximum(tmp_path_factory, value) -> None:
    _validate(*make_db(tmp_path_factory, alt=f"mx_given_{value}", base_chain=PLANT_CHAIN, entities=_MX, values=[
        ["unit", "mx_unit", "invest_method", b64("invest_retire_period_total", "str")],
        *(["unit", "mx_unit", limit, _f(value)] for limit in _READS["invest_retire_period_total"])]))


@pytest.mark.parametrize("value", [0.0, float("inf")], ids=["zero", "inf"])
def test_zero_and_inf_are_values_of_a_cumulative_maximum(tmp_path_factory, value) -> None:
    _validate(*make_db(tmp_path_factory, alt=f"mx_cum_{value}", base_chain=PLANT_CHAIN, entities=_MX, values=[
        ["unit", "mx_unit", "invest_method", b64("cumulative_limits", "str")],
        ["unit", "mx_unit", "cumulative_max_capacity", _f(value)]]))


def test_a_cumulative_minimum_does_not_replace_the_maximum(tmp_path_factory) -> None:
    """Before, one of the two cumulative limits was enough and a missing maximum meant no limit."""
    msg = _mx_error(tmp_path_factory, "mx_cum_min", [
        _INVESTS, ["unit", "mx_unit", "invest_method", b64("cumulative_limits", "str")],
        ["unit", "mx_unit", "cumulative_min_capacity", _f(100.0)]])
    assert msg == PREFIX + _missing_message("unit", "mx_unit", "cumulative_limits", "cumulative_max_capacity"), msg


@pytest.mark.parametrize("method", ["invest_period", "cumulative_limits"])
def test_a_storage_and_a_connection_without_their_maximum(tmp_path_factory, method) -> None:
    """The storage west (named as the storage, not as the node the storage view reads it as) and the connection
    west_east, *method* without its maximum."""
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*make_db(tmp_path_factory, alt=f"mx_storage_{method}", base_chain=NETWORK_CHAIN,
                           entities=_WEST_STORAGE[0],
                           values=[*_west_storage(1.0),
                                   ["storage", "west", "invest_method", b64(method, "str")],
                                   ["connection", "west_east", "invest_method", b64(method, "str")]]))
    msg = str(err.value)
    (limit,) = _READS[method]
    assert _missing_message("connection", "west_east", method, limit) in msg, msg
    assert _missing_message("storage", "west", method, limit) in msg, msg
    assert "node 'west'" not in msg, msg


def test_a_missing_maximum_stops_the_run_before_the_solve(tmp_path_factory) -> None:
    """The run (not only the check) stops in the input checks, before the solve: before, invest_period with
    invest_min_period 100 and no invest_max_period was infeasible (the missing maximum bounded the investment to 0)."""
    url, scen = make_db(tmp_path_factory, alt="mx_run", base_chain=PLANT_CHAIN, entities=_MX, values=[
        ["unit", "mx_unit", "invest_method", b64("invest_period", "str")],
        ["unit", "mx_unit", "invest_cost", _f(400.0)],
        ["unit", "mx_unit", "lifetime_technical", _f(30.0)],
        ["unit", "mx_unit", "invest_min_period", _f(100.0)]])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert _missing_message("unit", "mx_unit", "invest_period", "invest_max_period") in str(err.value)


# ── a group's maximum likewise ───────────────────────────────────────────────────────────────────────────────────
#
# A group's invest_method (value list group_invest_methods, the same limit methods with not_active for "no limits")
# reads the same maxima.  Before, a missing one was no limit (no row), unless another group set the parameter (then
# an error in the model build).  Now it is an input error as for an entity.  The group mx_group has no members: its own
# method with nothing stored for the limit is an error without them too.

_MX_GROUP = [["group", "mx_group", None]]


def _mx_group_error(tmp_path_factory, alt: str, values: list, entities: list | None = None, mutate=None) -> str:
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*make_db(tmp_path_factory, alt=alt, values=values, base_chain=PLANT_CHAIN,
                           entities=[*_MX_GROUP, *(entities or [])], mutate=mutate))
    return str(err.value)


@pytest.mark.parametrize("method", list(_READS))
def test_a_missing_group_maximum_the_method_reads_is_an_error(tmp_path_factory, method) -> None:
    msg = _mx_group_error(tmp_path_factory, f"mxg_{method}",
                          [["group", "mx_group", "invest_method", b64(method, "str")]])
    expected = [_missing_message("group", "mx_group", method, limit) for limit in _READS[method]]
    assert msg == PREFIX + "\n  ".join(expected), msg


@pytest.mark.parametrize("method", ["not_active", "invest_no_limit", "retire_no_limit", "invest_retire_no_limit"])
def test_a_group_method_without_limits_needs_no_maximum(tmp_path_factory, method) -> None:
    _validate(*make_db(tmp_path_factory, alt=f"mxg_free_{method}", base_chain=PLANT_CHAIN, entities=_MX_GROUP,
                       values=[["group", "mx_group", "invest_method", b64(method, "str")]]))


@pytest.mark.parametrize("value", [0.0, float("inf")], ids=["zero", "inf"])
def test_zero_and_inf_are_values_of_a_group_maximum(tmp_path_factory, value) -> None:
    _validate(*make_db(tmp_path_factory, alt=f"mxg_given_{value}", base_chain=PLANT_CHAIN, entities=_MX_GROUP,
                       values=[["group", "mx_group", "invest_method", b64("invest_retire_period_total", "str")],
                               *(["group", "mx_group", limit, _f(value)]
                                 for limit in _READS["invest_retire_period_total"])]))


def test_a_cumulative_minimum_of_a_group_does_not_replace_the_maximum(tmp_path_factory) -> None:
    """The group has a member that may invest."""
    msg = _mx_group_error(tmp_path_factory, "mxg_cum_min", [
        _INVESTS, ["unit", "mx_unit", "invest_method", b64("invest_no_limit", "str")],
        ["group", "mx_group", "invest_method", b64("cumulative_limits", "str")],
        ["group", "mx_group", "cumulative_min_capacity", _f(100.0)]], [*_MX, ["group__unit", ["mx_group", "mx_unit"], None]])
    assert msg == PREFIX + _missing_message("group", "mx_group", "cumulative_limits", "cumulative_max_capacity"), msg


# ── a method that comes from the parameter's default value ──────────────────────────────────────────────────────
#
# An entity without an invest_method of its own takes the default of the definition (shipped: not_allowed).  Before,
# the check read the entities' own values only: a default of invest_period ended in a KeyError in the investment
# bounds, one of cumulative_limits invested without limit.


def _default(cls: str, name: str, value) -> object:
    """A *mutate* of :func:`make_db`: the default of the definition ``cls.name`` is *value*."""
    def mutate(data: dict) -> None:
        (row,) = [row for row in data["parameter_definitions"] if row[:2] == [cls, name]]
        row[2] = b64(value, "str" if isinstance(value, str) else "float")

    return mutate


@pytest.mark.parametrize("method", ["invest_period", "cumulative_limits"])
def test_a_method_from_the_default_needs_its_maximum(tmp_path_factory, method) -> None:
    """The scenario's units: mx_unit without a method of its own, and coal_plant, given not_allowed here."""
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*make_db(tmp_path_factory, alt=f"mx_def_{method}", base_chain=PLANT_CHAIN, entities=_MX,
                           values=[_INVESTS, ["unit", "coal_plant", "invest_method", b64("not_allowed", "str")]],
                           mutate=_default("unit", "invest_method", method)))
    (limit,) = _READS[method]
    assert str(err.value) == PREFIX + _missing_message("unit", "mx_unit", f"{method} (the default)", limit)


def test_a_default_storage_method_names_the_storage_only(tmp_path_factory) -> None:
    """The storage west without a method of its own: the node the storage view reads it as, and the plain nodes, are
    not named."""
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*make_db(tmp_path_factory, alt="mx_def_storage", base_chain=PLANT_CHAIN, entities=_WEST_STORAGE[0],
                           values=[_INVESTS, *_west_storage(1.0)], mutate=_default("storage", "invest_method", "cumulative_limits")))
    assert str(err.value) == PREFIX + _missing_message("storage", "west", "cumulative_limits (the default)",
                                                       "cumulative_max_capacity")


# ── a group limit that is switched on must be given ─────────────────────────────────────────────────────────────
#
# Before, a capacity margin or a non-synchronous limit without its value read as 0 and inertia as no requirement,
# with a warning.

_SWITCHES = {
    "capacity_margin_absolute": ("capacity_margin_method", "absolute", "0 asks for capacity to cover the demand "
                                 "without a margin, -inf sets no requirement"),
    "capacity_margin_relative": ("capacity_margin_method", "relative_of_peak_demand", "0 asks for capacity to cover "
                                 "the demand without a margin, -inf sets no requirement"),
    "inertia_limit": ("has_inertia", "yes", "0 sets no requirement"),
    "non_synchronous_limit": ("has_non_synchronous", "yes", "0 allows no non-synchronous supply without the penalty, "
                              "inf sets no limit"),
}


def _switched(name: str, limit: str, default: bool = False) -> str:
    switch, on, values = _SWITCHES[limit]
    return (f"group '{name}' has {switch} {on}{' (the default)' if default else ''}, which reads {limit}, but the "
            f"scenario gives no {limit}. Give it a value: {values}.")


def _switch(limit: str) -> list:
    switch, on, _values = _SWITCHES[limit]
    return ["group", "mx_group", switch, b64(on, "str")]


#: mx_group holds the balance node west.
_AT_WEST = [["group__node", ["mx_group", "west"], None]]


@pytest.mark.parametrize("limit", list(_SWITCHES))
def test_a_switched_on_group_limit_without_a_value_is_an_error(tmp_path_factory, limit) -> None:
    msg = _mx_group_error(tmp_path_factory, f"sw_{limit}", [_INVESTS, _switch(limit)], _AT_WEST)
    assert msg == PREFIX + _switched("mx_group", limit), msg


def test_the_limits_of_a_group_come_in_one_message(tmp_path_factory) -> None:
    """Three switches of one group; the margin given is that of the other method."""
    msg = _mx_group_error(tmp_path_factory, "sw_all", [
        _INVESTS, *(_switch(x) for x in ("capacity_margin_relative", "inertia_limit", "non_synchronous_limit")),
        ["group", "mx_group", "capacity_margin_absolute", _f(100.0)]], _AT_WEST)
    assert msg == PREFIX + "\n  ".join(_switched("mx_group", x) for x in (
        "capacity_margin_relative", "inertia_limit", "non_synchronous_limit")), msg


@pytest.mark.parametrize("value", [0.0, float("inf"), -float("inf")], ids=["zero", "inf", "minus_inf"])
def test_a_switched_on_group_limit_with_a_value_is_fine(tmp_path_factory, value) -> None:
    """The check asks for a value; a wrong infinity is the parameter read's."""
    _validate(*make_db(tmp_path_factory, alt=f"sw_given_{value}", base_chain=PLANT_CHAIN,
                       entities=[*_MX_GROUP, *_AT_WEST], values=[_INVESTS, *(
        row for limit in ("capacity_margin_absolute", "inertia_limit", "non_synchronous_limit")
        for row in (_switch(limit), ["group", "mx_group", limit, _f(value)]))]))


def test_a_group_limit_switched_off_needs_no_value(tmp_path_factory) -> None:
    _validate(*make_db(tmp_path_factory, alt="sw_off", base_chain=PLANT_CHAIN, entities=[*_MX_GROUP, *_AT_WEST],
                       values=[_INVESTS, ["group", "mx_group", "capacity_margin_method", b64("none", "str")],
                               ["group", "mx_group", "has_inertia", b64("no", "str")],
                               ["group", "mx_group", "has_non_synchronous", b64("no", "str")]]))


def test_switch_and_value_may_come_from_different_alternatives(tmp_path_factory) -> None:
    """The fixture's alternative inertia switches the group electricity on with 200 MWs; here the value is changed in
    an alternative above it, and the switch is not repeated."""
    _validate(*make_db(tmp_path_factory, alt="sw_two", base_chain=["init", "west", "coal", "inertia"], values=[
        ["group", "electricity", "inertia_limit", _map([["p2020", 0.0], ["p2025", 100.0]])]]))


def test_a_switch_from_the_default_needs_its_value(tmp_path_factory) -> None:
    """Every group with a balance node of the scenario (west; the other nodes of the fixture's groups are inactive,
    and coal_market, the node of the CO2 groups and of fuel, is a commodity node) but mx_group, which gives its limit,
    and west_north, switched off."""
    msg = _mx_group_error(tmp_path_factory, "sw_def", [
        ["group", "mx_group", "inertia_limit", _f(100.0)], ["group", "west_north", "has_inertia", b64("no", "str")]],
        _AT_WEST, _default("group", "has_inertia", "yes"))
    assert msg == PREFIX + "\n  ".join(_switched(g, "inertia_limit", default=True)
                                       for g in ("capacity_margin", "electricity")), msg


# ── an empty map gives no value ─────────────────────────────────────────────────────────────────────────────────
#
# An empty map cancels the value of a lower alternative (in a workbook: "(empty)" in the index cell).  Before, the check
# took it for a value: a cancelled cumulative maximum of 800 became a maximum of 0, a cancelled margin 0.

_EMPTY = b64({"index_type": "str", "index_name": "period", "data": []}, "map")


def _below(rows: list):
    """A *mutate* of :func:`make_db`: the values *rows* ``[class, entity, parameter, packed value]`` in the alternative
    ``coal``, below the test's own."""
    def mutate(data: dict) -> None:
        data["parameter_values"] += [[*row, "coal"] for row in rows]

    return mutate


@pytest.mark.parametrize("minimum", [None, 600.0])
def test_a_cancelled_cumulative_maximum_is_not_given(tmp_path_factory, minimum) -> None:
    values = [_INVESTS, ["unit", "mx_unit", "invest_method", b64("cumulative_limits", "str")],
              ["unit", "mx_unit", "cumulative_max_capacity", _EMPTY]]
    if minimum is not None:
        values.append(["unit", "mx_unit", "cumulative_min_capacity", _f(minimum)])
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*make_db(tmp_path_factory, alt=f"em_cum_{minimum}", base_chain=PLANT_CHAIN, entities=_MX,
                           values=values, mutate=_below([["unit", "mx_unit", "cumulative_max_capacity", _f(800.0)]])))
    assert str(err.value) == PREFIX + _missing_message("unit", "mx_unit", "cumulative_limits", "cumulative_max_capacity")


def test_a_maximum_cancelled_in_a_workbook_stops_the_run(tmp_path_factory) -> None:
    """The way of a user: the database with 800 below and the empty map above goes to a workbook, which holds the map
    as "(empty)", and back into a new database, whose run asks for the maximum.  (Before, it stopped too, with a
    message about the name of the map's index level.)"""
    import openpyxl

    from flextool._resources import package_data_path
    from flextool.export_to_tabular.export_to_excel import export_to_excel
    from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
    from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db
    from flextool.update_flextool.initialize_database import initialize_database

    url, scen = make_db(tmp_path_factory, alt="em_xlsx", base_chain=PLANT_CHAIN, values=[
        _INVESTS, ["unit", "coal_plant", "invest_method", b64("cumulative_limits", "str")],
        ["unit", "coal_plant", "cumulative_max_capacity", _EMPTY]],
        mutate=_below([["unit", "coal_plant", "cumulative_max_capacity", _f(800.0)]]))
    folder = tmp_path_factory.mktemp("em_xlsx_book")
    book, back = folder / "model.xlsx", folder / "back.sqlite"
    export_to_excel(url, str(book))
    workbook = openpyxl.load_workbook(str(book), read_only=True)
    try:
        rows = [row for sheet in workbook.worksheets if sheet.title.startswith("unit")
                for row in sheet.iter_rows(values_only=True) if "em_xlsx" in row and "(empty)" in row]
    finally:
        workbook.close()
    assert [("coal_plant" in row) for row in rows] == [True], rows
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(back))
    write_sheet_data_to_db(read_self_describing_excel(str(book), skip_sheets={"navigate", "version"}),
                           f"sqlite:///{back.as_posix()}", purge_first=True, keep_entities=True)
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, f"sqlite:///{back.as_posix()}", scen)
    assert _missing_message("unit", "coal_plant", "cumulative_limits", "cumulative_max_capacity") in str(err.value)


@pytest.mark.parametrize("limit", list(_SWITCHES))
def test_a_cancelled_group_limit_is_not_given(tmp_path_factory, limit) -> None:
    msg = _mx_group_error(tmp_path_factory, f"em_{limit}", [_INVESTS, _switch(limit), ["group", "mx_group", limit, _EMPTY]],
                          _AT_WEST, _below([["group", "mx_group", limit, _f(100.0)]]))
    assert msg == PREFIX + _switched("mx_group", limit), msg


# ── a limit that comes from the parameter's default value ───────────────────────────────────────────────────────
#
# The engine reads the default of a limit for every entity of a class while none of them has a value stored, and never
# for a total.  Where it reads it, the limit is given; elsewhere the message says why the default does not help.


def test_a_default_maximum_that_the_engine_reads_is_given(tmp_path_factory) -> None:
    """cumulative_max_capacity 800 by default, a minimum of 600 on mx_unit, no unit with a maximum of its own."""
    _validate(*make_db(tmp_path_factory, alt="df_cum", base_chain=PLANT_CHAIN, entities=_MX,
                       mutate=_default("unit", "cumulative_max_capacity", 800.0), values=[
        _INVESTS, ["unit", "mx_unit", "invest_method", b64("cumulative_limits", "str")],
        ["unit", "mx_unit", "cumulative_min_capacity", _f(600.0)]]))


@pytest.mark.parametrize("own", [_f(500.0), _EMPTY], ids=["number", "empty_map"])
def test_a_default_maximum_is_not_read_beside_a_value_of_the_class(tmp_path_factory, own) -> None:
    """coal_plant has a value stored (a number, or an empty map): the engine drops the default for mx_unit."""
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*make_db(tmp_path_factory, alt=f"df_beside_{own is _EMPTY}", base_chain=PLANT_CHAIN, entities=_MX,
                           mutate=_default("unit", "cumulative_max_capacity", 800.0), values=[
            _INVESTS, ["unit", "mx_unit", "invest_method", b64("cumulative_limits", "str")],
            ["unit", "coal_plant", "cumulative_max_capacity", own]]))
    assert str(err.value) == PREFIX + _missing_message(
        "unit", "mx_unit", "cumulative_limits", "cumulative_max_capacity") + (
        " The parameter's default, 800, is read only while no unit has a value of its own.")


def test_a_default_total_is_not_read(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*make_db(tmp_path_factory, alt="df_total", base_chain=PLANT_CHAIN, entities=_MX,
                           mutate=_default("unit", "invest_max_total", 50.0), values=[
            _INVESTS, ["unit", "mx_unit", "invest_method", b64("invest_total", "str")]]))
    assert str(err.value) == PREFIX + _missing_message("unit", "mx_unit", "invest_total", "invest_max_total") + (
        " The parameter's default, 50, is not read for this limit.")


@pytest.mark.parametrize("limit", list(_SWITCHES))
def test_a_default_group_limit_that_the_engine_reads_is_given(tmp_path_factory, limit) -> None:
    _validate(*make_db(tmp_path_factory, alt=f"df_{limit}", base_chain=PLANT_CHAIN, entities=[*_MX_GROUP, *_AT_WEST],
                       mutate=_default("group", limit, 0.5), values=[_INVESTS, _switch(limit)]))


# ── a limit without effect stops no run ─────────────────────────────────────────────────────────────────────────


_ROLLS = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
          ["solve", "y2020_2day_dispatch", "rolling_solve_jump", _f(24.0)],
          ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", _f(24.0)]]


@pytest.mark.parametrize("solve", [[], [_INVESTS, *_ROLLS]], ids=["dispatch", "rolling"])
def test_a_run_that_decides_no_investment_needs_no_maximum(tmp_path_factory, solve) -> None:
    """A dispatch solve, and a rolling solve with invest_periods (its rolls build none): a default method, a cumulative
    method with only a minimum and a capacity margin without their limits."""
    alt = "ne_roll" if solve else "ne_disp"
    _validate(*make_db(tmp_path_factory, alt=alt, base_chain=PLANT_CHAIN, entities=[*_MX, *_MX_GROUP, *_AT_WEST],
                       mutate=_default("unit", "invest_method", "invest_retire_period_total"), values=[
        *solve, _switch("capacity_margin_absolute"),
        ["group", "mx_group", "invest_method", b64("cumulative_limits", "str")],
        ["group", "mx_group", "cumulative_min_capacity", _f(100.0)]]))


def test_an_unused_solve_that_invests_does_not_count(tmp_path_factory) -> None:
    """The solve that runs dispatches; y2020_5week invests but is not in model.solves."""
    _validate(*make_db(tmp_path_factory, alt="ne_unused", base_chain=PLANT_CHAIN, entities=[*_MX_GROUP, *_AT_WEST],
                       values=[["solve", "y2020_5week", *_INVESTS[2:]], _switch("capacity_margin_absolute")]))


def test_a_contained_solve_that_invests_counts(tmp_path_factory) -> None:
    msg = _mx_group_error(tmp_path_factory, "ne_contained", [
        ["solve", "y2020_2day_dispatch", "contains_solves", b64("y2020_5week", "str")],
        ["solve", "y2020_5week", *_INVESTS[2:]], _switch("capacity_margin_absolute")], _AT_WEST)
    assert msg == PREFIX + _switched("mx_group", "capacity_margin_absolute"), msg


@pytest.mark.parametrize("nodes", [[], ["coal_market"]], ids=["no_members", "commodity_node"])
def test_a_group_without_a_balance_node_needs_no_limit(tmp_path_factory, nodes) -> None:
    """The rows of the three limits are built from the group's balance nodes."""
    _validate(*make_db(tmp_path_factory, alt=f"ne_nodes_{len(nodes)}", base_chain=PLANT_CHAIN,
                       entities=[*_MX_GROUP, *(["group__node", ["mx_group", n], None] for n in nodes)], values=[
        _INVESTS, *(_switch(x) for x in ("capacity_margin_absolute", "inertia_limit", "non_synchronous_limit"))]))


@pytest.mark.parametrize(("method", "extended", "needed"), [
    (None, False, False), ("not_allowed", False, False), ("not_allowed", True, True), ("retire_no_limit", False, True)])
def test_a_cumulative_group_needs_its_maximum_where_a_member_is_decided(tmp_path_factory, method, extended,
                                                                        needed) -> None:
    """mx_group with a minimum of 100: no member, a member of fixed capacity, one whose life may be extended, one that
    may retire."""
    values = [_INVESTS, ["group", "mx_group", "invest_method", b64("cumulative_limits", "str")],
              ["group", "mx_group", "cumulative_min_capacity", _f(100.0)]]
    entities = [*_MX_GROUP, *_MX]
    if method is not None:
        entities.append(["group__unit", ["mx_group", "mx_unit"], None])
        values.append(["unit", "mx_unit", "invest_method", b64(method, "str")])
    if extended:
        values += [["unit", "mx_unit", name, _f(value)] for name, value in (
            ("lifetime_technical", 30.0), ("life_extension_years", 10.0), ("life_extension_cost", 50.0))]
    db = make_db(tmp_path_factory, alt=f"ne_mem_{method}_{extended}", base_chain=PLANT_CHAIN, entities=entities,
                 values=values)
    if not needed:
        _validate(*db)
        return
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*db)
    assert str(err.value) == PREFIX + _missing_message("group", "mx_group", "cumulative_limits",
                                                       "cumulative_max_capacity")


@pytest.mark.parametrize(("left_out", "missing"), [
    ("inertia_non_synchronous", ()), ("inertia", ("non_synchronous_limit",))])
def test_a_limit_that_every_solve_leaves_out_is_not_needed(tmp_path_factory, left_out, missing) -> None:
    values = [["solve", "y2020_2day_dispatch", "reduce_system_detail_method", b64(left_out, "str")],
              _switch("inertia_limit"), _switch("non_synchronous_limit")]
    db = make_db(tmp_path_factory, alt=f"ne_red_{left_out}", base_chain=PLANT_CHAIN,
                 entities=[*_MX_GROUP, *_AT_WEST], values=values)
    if not missing:
        _validate(*db)
        return
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*db)
    assert str(err.value) == PREFIX + "\n  ".join(_switched("mx_group", x) for x in missing)
