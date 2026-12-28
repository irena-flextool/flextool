"""Workbook round-trip of ``commodity.price`` in each shape it takes since data version 87: a constant, a period map,
a time map and a stochastic-time map (branch → analysis_time → time).

Builds a database from the live master template (never a checked-in .sqlite), exports it to xlsx, imports the
workbook into a fresh template and compares the values.
"""
from __future__ import annotations

import pytest
from spinedb_api import Map


from tests.db_utils import new_db, plain, round_trip, stored_values


def _stochastic(prices: dict[str, float]) -> Map:
    return Map(indexes=list(prices), index_name="branch", values=[
        Map(["t01"], [Map(["t01", "t02"], [v, v + 1.0], index_name="time")], index_name="analysis_time")
        for v in prices.values()])


VALUES = [
    ("c_const", 12.0),
    ("c_period", Map(["p2030", "p2040"], [10.0, 14.0], index_name="period")),
    ("c_time", Map(["t01", "t02"], [20.0, 22.0], index_name="time")),
    ("c_stoch", _stochastic({"high": 40.0, "low": 20.0, "real": 30.0})),
]


@pytest.fixture(scope="module")
def round_tripped(tmp_path_factory: pytest.TempPathFactory) -> dict:
    folder = tmp_path_factory.mktemp("price_rt")
    url = new_db(folder / "src.sqlite", entities=[("commodity", name) for name, _value in VALUES],
                 parameter_values=[("commodity", name, "price", value, "base") for name, value in VALUES])
    return {byname[0]: value for (cls, byname, name, _alt), value in stored_values(round_trip(url, folder)).items()
            if (cls, name) == ("commodity", "price")}


@pytest.mark.parametrize("name,value", VALUES, ids=[v[0] for v in VALUES])
def test_price_survives_workbook_round_trip(round_tripped, name, value) -> None:
    assert name in round_tripped, f"the price of {name} was lost on the workbook round-trip"
    assert plain(round_tripped[name]) == plain(value)
