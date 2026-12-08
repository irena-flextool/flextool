"""Workbook round-trip of ``commodity.price`` in each shape it takes since data version 87: a constant, a period map,
a time map and a stochastic-time map (branch → analysis_time → time).

Builds a database from the live master template (never a checked-in .sqlite), exports it to xlsx, imports the
workbook into a fresh template and compares the values.
"""
from __future__ import annotations

import pytest
from spinedb_api import Map, from_database, to_database

from flextool._resources import package_data_path
from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database

MASTER_TEMPLATE = package_data_path("schemas/spinedb_schema.json")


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


def _flatten(value) -> object:
    if isinstance(value, Map):
        return tuple((str(i), _flatten(v)) for i, v in zip(value.indexes, value.values))
    return value


@pytest.fixture(scope="module")
def round_tripped(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("price_rt")
    src = out / "src.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(src))
    src_url = f"sqlite:///{src}"
    with open_database_mapping(src_url) as db:
        for name, value in VALUES:
            db.add_entity(entity_class_name="commodity", entity_byname=(name,))
            v, t = to_database(value)
            db.add_parameter_value(entity_class_name="commodity", entity_byname=(name,),
                                   parameter_definition_name="price", alternative_name="base", value=v, type=t)
        db.commit_session("commodity prices")
    xlsx = out / "rt.xlsx"
    export_to_excel(src_url, str(xlsx), include_advanced=True)
    rt = out / "rt.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(rt))
    rt_url = f"sqlite:///{rt}"
    sheets = read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"})
    write_sheet_data_to_db(sheets, rt_url, purge_first=True, keep_entities=True)
    with open_database_mapping(rt_url) as db:
        return {p["entity_byname"][0]: from_database(p["value"], p["type"]) for p in db.get_parameter_value_items()
                if p["entity_class_name"] == "commodity" and p["parameter_definition_name"] == "price"}


@pytest.mark.parametrize("name,value", VALUES, ids=[v[0] for v in VALUES])
def test_price_survives_workbook_round_trip(round_tripped, name, value) -> None:
    assert name in round_tripped, f"the price of {name} was lost on the workbook round-trip"
    assert _flatten(round_tripped[name]) == _flatten(value)
