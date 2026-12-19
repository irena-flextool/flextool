"""Workbook round-trip of the window limits: ``flowGroup.flow_window`` (constant, period map), ``max_window_flow`` /
``min_window_flow`` (constant, period, time and period + time maps), ``constraint.constraint_window`` and
``constraint_period_method`` *window_total*, and ``constraint.constant`` in the time shapes a window_total constraint
takes (as well as a constant and a period map).

Builds the database from the live master template (never a checked-in .sqlite), exports it to xlsx, imports the
workbook into a fresh template and compares every value with its index names.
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


def _period_time(base: float) -> Map:
    return Map(["p2030", "p2040"], [Map(["t01", "t02"], [base, base + 1.0], index_name="time"),
                                    Map(["t01", "t02"], [base + 2.0, base + 3.0], index_name="time")],
               index_name="period")


_PERIOD = Map(["p2030", "p2040"], [24.0, 168.0], index_name="period")
_TIME = Map(["t01", "t02"], [2.0, 3.0], index_name="time")
# (class, entity, parameter, value)
CASES: list[tuple[str, str, str, object]] = [
    ("flowGroup", "fg_const", "flow_window", 24.0),
    ("flowGroup", "fg_const", "max_window_flow", 5.0),
    ("flowGroup", "fg_period", "flow_window", _PERIOD),
    ("flowGroup", "fg_period", "min_window_flow", Map(["p2030", "p2040"], [1.0, 1.5], index_name="period")),
    ("flowGroup", "fg_time", "flow_window", 24.0),
    ("flowGroup", "fg_time", "max_window_flow", _TIME),
    ("flowGroup", "fg_period_time", "flow_window", 168.0),
    ("flowGroup", "fg_period_time", "min_window_flow", _period_time(3.0)),
    ("constraint", "c_const", "constraint_period_method", "window_total"),
    ("constraint", "c_const", "constraint_window", 24.0),
    ("constraint", "c_const", "constant", 160.0),
    ("constraint", "c_period", "constraint_period_method", "window_total"),
    ("constraint", "c_period", "constraint_window", _PERIOD),
    ("constraint", "c_period", "constant", Map(["p2030", "p2040"], [150.0, 140.0], index_name="period")),
    ("constraint", "c_time", "constraint_period_method", "window_total"),
    ("constraint", "c_time", "constraint_window", 24.0),
    ("constraint", "c_time", "constant", Map(["t01", "t02"], [160.0, 120.0], index_name="time")),
    ("constraint", "c_period_time", "constraint_period_method", "window_total"),
    ("constraint", "c_period_time", "constraint_window", 24.0),
    ("constraint", "c_period_time", "constant", _period_time(100.0)),
]
_PARAMS = {(cls, param) for cls, _n, param, _v in CASES}


def _flatten(value: object) -> object:
    if isinstance(value, Map):
        return (value.index_name, tuple((str(i), _flatten(v)) for i, v in zip(value.indexes, value.values)))
    return value


@pytest.fixture(scope="module")
def round_tripped(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("xlsx_window_rt")
    src = out / "src.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(src))
    src_url = f"sqlite:///{src}"
    with open_database_mapping(src_url) as db:
        for cls, name, param, value in CASES:
            if not db.get_item("entity", entity_class_name=cls, name=name):
                db.add_entity(entity_class_name=cls, entity_byname=(name,))
            v, t = to_database(value)
            db.add_parameter_value(entity_class_name=cls, entity_byname=(name,), parameter_definition_name=param,
                                   alternative_name="base", value=v, type=t)
        db.commit_session("window limits")
    xlsx = out / "rt.xlsx"
    export_to_excel(src_url, str(xlsx), include_advanced=True)
    rt = out / "rt.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(rt))
    rt_url = f"sqlite:///{rt}"
    sheets = read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"})
    write_sheet_data_to_db(sheets, rt_url, purge_first=True, keep_entities=True)
    with open_database_mapping(rt_url) as db:
        return {(p["entity_byname"][0], p["parameter_definition_name"]): from_database(p["value"], p["type"])
                for p in db.get_parameter_value_items()
                if (p["entity_class_name"], p["parameter_definition_name"]) in _PARAMS}


@pytest.mark.parametrize("cls,name,param,value", CASES, ids=[f"{c[1]}-{c[2]}" for c in CASES])
def test_window_limit_survives_workbook_round_trip(round_tripped, cls, name, param, value) -> None:
    assert (name, param) in round_tripped, f"{param} of {cls} {name} was lost on the workbook round-trip"
    assert _flatten(round_tripped[(name, param)]) == _flatten(value)
