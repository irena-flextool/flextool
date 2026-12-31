"""Values of a type the parameter does not take, and the period coverage of a per-period annual ladder.

``validate_value_types`` (first of ``input_derivation.run``'s checks) compares every explicit value with the shipped
schema's ``parameter_types``.  Before it an array ``inflow`` with ``use_original`` removed the node's demand without
a word, a map whose branches differ in depth crashed the engine reader with a bare ``IndexError``, a map
``reactance`` crashed with a ``TypeError`` and a period map ``virtual_unitsize`` changed the LP.

``validate_period_keys`` checks the period level of a per-period ``price_ladder_annual`` (period → tier → {price,
quantity}) and that it covers the periods of the solves that run.  Before it a ladder without a solve period, or
with a mistyped one, left the commodity free and unlimited in that period (LP equal to a price-0, unlimited tier).

Databases: ``tests/fixtures/tests.json`` + one override alternative.  Schema types (``spinedb_schema.json``):
``node.inflow`` float, map 1, map 3; ``node.penalty_up`` float, map 1, 2, 3; ``connection.reactance`` and
``unit.virtual_unitsize`` float only (the connection ``dc_line`` is added in the override alternative).  Ladder chain ``init, west, coal, ladder_ann_on, 5weeks``: the solve
``y2020_5week`` has ``period_timeset`` p2020, p2025, ``invest_periods`` p2020, p2025, ``realized_periods`` p2020, so the
periods of the solves that run are p2020 and p2025; ``ladder_ann_on`` sets coal's ``price_method`` to
``price_ladder_annual`` with a ladder for p2020, p2025, p2030 and p2035.  Messages are the expected text, written
by hand.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import PLANT_CHAIN, b64, make_db, run

TYPE_HEADER = "Values of a type the parameter does not take:\n  "
KEY_HEADER = "Map keys that are not periods of any solve in the database:\n  "
KEY_ESCAPE = "\nIf a key is a period of data you keep for other models, add it to model.periods_available."
GAP_HEADER = "Period maps without a value for a period of the solves that run:\n  "
LADDER_CHAIN = ["init", "west", "coal", "ladder_ann_on", "5weeks"]
#: A connection active in the override alternative (a value of an inactive entity is not in the scenario).
DC_LINE = [["connection", "dc_line", None]]


def _map(data: list, index_name: str | None = None) -> dict:
    value: dict = {"index_type": "str", "data": data}
    if index_name is not None:
        value["index_name"] = index_name
    return value


def _nested(data: list) -> dict:
    return {"type": "map", **_map(data)}


def _type_check(url: str, scenario: str) -> None:
    from flextool.input_data import load_input
    from flextool.input_derivation._validators import validate_value_types

    validate_value_types(load_input(url, scenario))


def _period_check(url: str, scenario: str) -> None:
    """``validate_period_keys`` as ``input_derivation.run`` calls it."""
    from flextool.input_data import load_input
    from flextool.input_derivation import _validators as v

    data = load_input(url, scenario)
    v.validate_period_keys(data, v.TimeFacts(data))


# ---- value types -----------------------------------------------------------------------------------------------


def test_values_off_the_type_list_are_listed_together(tmp_path_factory) -> None:
    values = [
        ["node", "west", "inflow", b64({"value_type": "float", "data": [-1.0, -1.0]}, "array")],
        ["node", "west", "penalty_up", b64(_map([["p2020", 5.0], ["p2025", _nested([["t0001", 1.0]])]]), "map")],
        ["connection", "dc_line", "reactance", b64(_map([["p2020", 0.1]]), "map")],
        ["unit", "coal_plant", "virtual_unitsize", b64(_map([["p2020", 250.0]]), "map")],
    ]
    url, scen = make_db(tmp_path_factory, alt="vt_bad", values=values, base_chain=PLANT_CHAIN, entities=DC_LINE)
    with pytest.raises(FlexToolConfigError) as err:
        _type_check(url, scen)
    lines = str(err.value).removeprefix(TYPE_HEADER).split("\n  ")
    assert str(err.value).startswith(TYPE_HEADER)
    assert sorted(lines) == sorted([
        "node 'west', parameter 'inflow' (alternative 'vt_bad'): an array; inflow takes a constant, or a map with "
        "1 or 3 index levels.",
        "node 'west', parameter 'penalty_up' (alternative 'vt_bad'): a map whose branches have 1 and 2 index "
        "levels; every branch of a map needs the same number of levels; penalty_up takes a constant, or a map with "
        "1 or 2 or 3 index levels.",
        "connection 'dc_line', parameter 'reactance' (alternative 'vt_bad'): a map with 1 index level; reactance "
        "takes a constant.",
        "unit 'coal_plant', parameter 'virtual_unitsize' (alternative 'vt_bad'): a map with 1 index level; "
        "virtual_unitsize takes a constant.",
    ])


def test_values_on_the_type_list_pass(tmp_path_factory) -> None:
    values = [
        ["node", "west", "inflow", b64(_map([["t0001", -1.0], ["t0002", -2.0]], "time"), "map")],
        ["node", "west", "penalty_up", b64(_map([["p2020", _nested([["t0001", 1.0]])]], "period"), "map")],
        ["connection", "dc_line", "reactance", b64(0.1, "float")],
        ["unit", "coal_plant", "virtual_unitsize", b64(250.0, "float")],
    ]
    url, scen = make_db(tmp_path_factory, alt="vt_good", values=values, base_chain=PLANT_CHAIN, entities=DC_LINE)
    _type_check(url, scen)


def test_time_series_read_as_a_map_and_an_empty_map_off_the_list(tmp_path_factory) -> None:
    """A time series is read as a 1-level time map (``existing`` takes one); one that repeats has no single stamp
    per value and is refused.  An empty map is refused only where no map is allowed."""
    series = b64({"index": {"start": "2020-01-01T00:00:00", "resolution": "1h"}, "data": [500.0, 500.0]},
                 "time_series")
    repeating = b64({"index": {"start": "2020-01-01T00:00:00", "resolution": "1h", "repeat": True},
                     "data": [500.0, 500.0]}, "time_series")
    values = [
        ["unit", "coal_chp", "existing", series],
        ["unit", "coal_plant", "existing", repeating],
        ["unit", "coal_plant", "virtual_unitsize", b64(_map([]), "map")],
    ]
    url, scen = make_db(tmp_path_factory, alt="vt_ts", values=values, base_chain=PLANT_CHAIN)
    with pytest.raises(FlexToolConfigError) as err:
        _type_check(url, scen)
    assert sorted(str(err.value).removeprefix(TYPE_HEADER).split("\n  ")) == sorted([
        "unit 'coal_plant', parameter 'existing' (alternative 'vt_ts'): a time series that repeats or ignores the "
        "year (FlexTool reads a time series as a map of its time stamps, and such a series has no single time stamp "
        "per value); existing takes a constant, or a map with 1 index level.",
        "unit 'coal_plant', parameter 'virtual_unitsize' (alternative 'vt_ts'): an empty map; virtual_unitsize "
        "takes a constant.",
    ])


def test_things_inside_a_map(tmp_path_factory) -> None:
    """An empty map inside a map ends one level below it, and a time series inside a map is one level of its own, but for
    one that repeats: it has no single stamp per value and is named as a time series.  An array is no level: a map that
    holds one is an error also where the parameter takes a map of one level more (``penalty_up``)."""
    index = {"start": "2020-01-01T00:00:00", "resolution": "1h"}
    array = {"type": "array", "value_type": "float", "data": [1.0, 2.0]}
    series = {"type": "time_series", "index": index, "data": [1.0, 2.0]}
    repeating = {"type": "time_series", "index": {**index, "repeat": True}, "data": [1.0, 2.0]}
    values = [
        ["unit", "coal_plant", "existing", b64(_map([["p2020", _nested([])], ["p2025", 5.0]]), "map")],
        ["node", "west", "penalty_up", b64(_map([["p2020", array]]), "map")],
        ["connection", "dc_line", "reactance", b64(_map([["p2020", array]]), "map")],
        ["unit", "coal_plant", "virtual_unitsize", b64(_map([["a", series], ["b", array]]), "map")],
        ["node", "west", "inflow", b64(_map([["a", repeating]]), "map")],
    ]
    url, scen = make_db(tmp_path_factory, alt="vt_in", values=values, base_chain=PLANT_CHAIN, entities=DC_LINE)
    with pytest.raises(FlexToolConfigError) as err:
        _type_check(url, scen)
    assert sorted(str(err.value).removeprefix(TYPE_HEADER).split("\n  ")) == sorted([
        "unit 'coal_plant', parameter 'existing' (alternative 'vt_in'): a map whose branches have 1 and 2 index "
        "levels; every branch of a map needs the same number of levels; existing takes a constant, or a map with 1 "
        "index level.",
        "node 'west', parameter 'penalty_up' (alternative 'vt_in'): a map holding an array under the key 'p2020'; "
        "a map can hold numbers, texts and other maps: give the array as a map with a key for each of its values; "
        "penalty_up takes a constant, or a map with 1 or 2 or 3 index levels.",
        "connection 'dc_line', parameter 'reactance' (alternative 'vt_in'): a map holding an array under the key "
        "'p2020'; a map can hold numbers, texts and other maps: give the array as a map with a key for each of its "
        "values; reactance takes a constant.",
        "unit 'coal_plant', parameter 'virtual_unitsize' (alternative 'vt_in'): a map holding an array under the key "
        "'b'; a map can hold numbers, texts and other maps: give the array as a map with a key for each of its values; "
        "virtual_unitsize takes a constant.",
        "node 'west', parameter 'inflow' (alternative 'vt_in'): a map holding a time series that repeats or ignores "
        "the year (FlexTool reads a time series as a map of its time stamps, and such a series has no single time "
        "stamp per value); inflow takes a constant, or a map with 1 or 3 index levels.",
    ])


def test_a_map_that_holds_something_else_deeper_down(tmp_path_factory) -> None:
    """The message gives every key that leads to the first such thing, also of a solve's parameter that takes arrays."""
    array = {"type": "array", "value_type": "str", "data": ["p2020"]}
    values = [
        ["node", "west", "penalty_up", b64(_map([["p2020", _nested([["t0001", 5.0], ["t0002", array]])]]), "map")],
        ["solve", "y2020_2day_dispatch", "invest_periods", b64(_map([["p2020", array]]), "map")],
        ["unit", "coal_plant", "availability", b64(_map([["p2020", {"type": "duration", "data": "3h"}]]), "map")],
    ]
    url, scen = make_db(tmp_path_factory, alt="vt_deep", values=values, base_chain=PLANT_CHAIN)
    with pytest.raises(FlexToolConfigError) as err:
        _type_check(url, scen)
    assert sorted(str(err.value).removeprefix(TYPE_HEADER).split("\n  ")) == sorted([
        "node 'west', parameter 'penalty_up' (alternative 'vt_deep'): a map holding an array under the key 'p2020' → "
        "'t0002'; a map can hold numbers, texts and other maps: give the array as a map with a key for each of its "
        "values; penalty_up takes a constant, or a map with 1 or 2 or 3 index levels.",
        "solve 'y2020_2day_dispatch', parameter 'invest_periods' (alternative 'vt_deep'): a map holding an array under "
        "the key 'p2020'; a map can hold numbers, texts and other maps: give the array as a map with a key for each of "
        "its values; invest_periods takes a list of values (array), or a map with 2 index levels.",
        "unit 'coal_plant', parameter 'availability' (alternative 'vt_deep'): a map holding a duration under the key "
        "'p2020'; a map can hold numbers, texts and other maps: give one of these instead; availability takes a "
        "constant, or a map with 1 or 2 or 3 index levels.",
    ])


@pytest.mark.parametrize("parameter, deeper", [
    ("penalty_up", [["p2020", 900.0], ["p2025", _nested([["t0001", 900.0]])]]),
    ("inflow", [["t0001", -1.0], ["t0002", _nested([["a", -1.0]])]]),
])
def test_a_branch_deeper_than_the_first_one_stops_the_run(tmp_path_factory, parameter, deeper) -> None:
    """End to end: the reader takes the levels of a map from its first branch, so the check has to come before it."""
    takes = {"penalty_up": "1 or 2 or 3", "inflow": "1 or 3"}[parameter]
    url, scen = make_db(tmp_path_factory, alt="vt_branch", base_chain=PLANT_CHAIN,
                        values=[["node", "west", parameter, b64(_map(deeper), "map")]])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert str(err.value) == TYPE_HEADER + (
        f"node 'west', parameter '{parameter}' (alternative 'vt_branch'): a map whose branches have 1 and 2 index levels; "
        f"every branch of a map needs the same number of levels; {parameter} takes a constant, or a map with {takes} "
        "index levels.")


def test_empty_map_passes_where_a_map_is_allowed(tmp_path_factory) -> None:
    """The Excel import writes an empty map to cancel a lower alternative's value; ``representative_period_weights``
    takes only two-level maps."""
    url, scen = make_db(tmp_path_factory, alt="vt_empty", base_chain=PLANT_CHAIN,
                        values=[["timeset", "2day", "representative_period_weights", b64(_map([]), "map")]])
    _type_check(url, scen)


def test_array_inflow_with_use_original_stops_the_run(tmp_path_factory) -> None:
    """End to end: the array inflow no longer runs without the node's demand."""
    values = [["node", "west", "inflow", b64({"value_type": "float", "data": [-1.0] * 72}, "array")],
              ["node", "west", "inflow_method", b64("use_original", "str")]]
    url, scen = make_db(tmp_path_factory, alt="vt_arr", values=values, base_chain=PLANT_CHAIN)
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert str(err.value) == TYPE_HEADER + (
        "node 'west', parameter 'inflow' (alternative 'vt_arr'): an array; inflow takes a constant, or a map with 1 "
        "or 3 index levels.")


# ---- per-period annual ladder ------------------------------------------------------------------------------------


def _tier(price: float, quantity: float) -> dict:
    return _nested([["price", price], ["quantity", quantity]])


def _ladder(periods: list[str]) -> list:
    return b64(_map([[p, _nested([["1", _tier(20.0, 1e5)], ["2", _tier(25.0, 1e5)]])] for p in periods]), "map")


def test_ladder_without_a_solve_period_stops_the_run(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="lad_gap", base_chain=LADDER_CHAIN,
                        values=[["commodity", "coal", "price_ladder_annual", _ladder(["p2020"])]])
    with pytest.raises(FlexToolConfigError) as err:
        _period_check(url, scen)
    assert str(err.value) == GAP_HEADER + (
        "commodity 'coal', parameter 'price_ladder_annual' (alternative 'lad_gap'): no ladder for period 'p2025', "
        "where the solves that run need one (a tier is sold only in the periods that list it). Give a ladder for "
        "every period, or a two-level ladder (tier → price, quantity) for all periods.")


def test_ladder_with_a_mistyped_period_stops_the_run(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="lad_typo", base_chain=LADDER_CHAIN,
                        values=[["commodity", "coal", "price_ladder_annual",
                                 _ladder(["p2020", "y2025", "p2030", "p2035"])]])
    with pytest.raises(FlexToolConfigError) as err:
        _period_check(url, scen)
    assert str(err.value) == KEY_HEADER + (
        "commodity 'coal', parameter 'price_ladder_annual' (alternative 'lad_typo'): map key 'y2025' is not a "
        "period. Did you mean 'p2025'?") + KEY_ESCAPE + "\n" + GAP_HEADER + (
        "commodity 'coal', parameter 'price_ladder_annual' (alternative 'lad_typo'): no ladder for period 'p2025', "
        "where the solves that run need one (a tier is sold only in the periods that list it). Give a ladder for "
        "every period, or a two-level ladder (tier → price, quantity) for all periods.")


def test_ladder_covering_the_solve_periods_passes(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="lad_good", base_chain=LADDER_CHAIN,
                        values=[["commodity", "coal", "price_ladder_annual", _ladder(["p2020", "p2025"])]])
    _period_check(url, scen)


def test_ladder_of_a_commodity_priced_otherwise_is_not_required_to_cover(tmp_path_factory) -> None:
    """The ladder is not read when ``price_method`` is ``price``: a missing period there is no error."""
    url, scen = make_db(tmp_path_factory, alt="lad_unused", base_chain=LADDER_CHAIN,
                        values=[["commodity", "coal", "price_ladder_annual", _ladder(["p2020"])],
                                ["commodity", "coal", "price_method", b64("price", "str")]])
    _period_check(url, scen)


def test_two_level_fee_ladder_with_float_tiers_has_no_period_level() -> None:
    """``constraint.fee_above`` takes a period + time map or a ladder; a two-level value whose outer level is named
    ``tier`` is a ladder (``is_ladder_path``), so its float tier keys are not period keys."""
    import polars as pl

    from flextool.input_data import KeyLevel, KeyList
    from flextool.input_derivation._validators._period_keys import _period_key_finding

    def finding(outer: str, keys: dict) -> tuple | None:
        frame = pl.DataFrame(keys)
        of_map = KeyList("map", (KeyLevel(outer, "float"), KeyLevel("x", "str")), frame, frame.height)
        return _period_key_finding(of_map, True, {"p2020"}, {"t0001"}, ladder=True)

    assert finding("tier", {"k0": [1.0, 1.0, 2.0], "k1": ["price", "quantity", "price"]}) is None
    # the same keys on an unnamed two-level value (read as period + time) are still numbers
    assert finding("x", {"k0": [1.0], "k1": ["t0002"]}) == ("number", ["1.0"], ["1.0"])
