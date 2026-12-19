"""Workbook round-trip of infinite values (``inf`` / ``-inf``) on every sheet kind.

openpyxl writes a non-finite float as an empty cell, so the export writes the text ``inf`` / ``-inf`` and the import
reads it back as a float.  An ``inf`` inside a time series is how a limit is left out in some time steps (a window
limit on weekdays only), so it must survive on the time sheets as well as on the constant, period, multi-index
and ladder sheets.  Builds the database from the live master template, exports it, imports the workbook into a
fresh template and compares every value with its index names.
"""
from __future__ import annotations

import math

import pytest
from spinedb_api import Map, from_database, to_database

from flextool._resources import package_data_path
from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database

MASTER_TEMPLATE = package_data_path("schemas/spinedb_schema.json")
INF = float("inf")


def _stochastic(first: float) -> Map:
    return Map(["fc1", "real"], [
        Map(["t01"], [Map(["t01", "t02"], [v, 1.0], index_name="time")], index_name="analysis_time")
        for v in (first, 2.0)], index_name="branch")


def _period_time(first: float) -> Map:
    return Map(["p2030"], [Map(["t01", "t02"], [first, 3.0], index_name="time")], index_name="period")


# (class, byname, parameter, value, sheet): each value holds inf or -inf where the sheet kind puts its numbers.
CASES: list[tuple[str, tuple[str, ...], str, object, str]] = [
    ("flowGroup", ("fg_const",), "max_instant_flow", INF, "flowGroup_c"),
    ("flowGroup", ("fg_period",), "max_cumulative_flow", Map(["p2030", "p2040"], [INF, 10.0], index_name="period"),
     "flowGroup_p"),
    # A weekday-only limit: inf in the steps without a limit.
    ("flowGroup", ("fg_time",), "max_instant_flow", Map(["t01", "t02", "t03"], [5.0, INF, 5.0], index_name="time"),
     "flowGroup_t"),
    ("node", ("n_time",), "inflow", Map(["t01", "t02"], [-INF, -4.0], index_name="time"), "node_t"),
    # The window limits: the value at a window's first step, inf / -inf where a window has no limit.
    ("flowGroup", ("fg_window_time",), "max_window_flow",
     Map(["t01", "t02", "t03"], [5.0, INF, 5.0], index_name="time"), "flowGroup_t"),
    ("flowGroup", ("fg_window_pt",), "min_window_flow", _period_time(-INF), "flowGroup_s"),
    # A window_total user constraint's constant per window: a time series and a period + time map.
    ("constraint", ("c_window_time",), "constant", Map(["t01", "t02"], [INF, 10.0], index_name="time"),
     "constraint_sense_t"),
    ("constraint", ("c_window_pt",), "constant", _period_time(INF), "constraint_sense_s_constant"),
    ("node", ("n_stoch",), "penalty_up", _stochastic(INF), "node_s_penalty_up"),
    # unit.efficiency holds a stochastic and a period + time value: the latter goes to unit_pt.
    ("unit", ("u_stoch",), "efficiency", _stochastic(0.4), "unit_s_efficiency"),
    ("unit", ("u_pt",), "efficiency", _period_time(INF), "unit_pt"),
    # A period + time map of a parameter without a stochastic map: its _s sheet.
    ("constraint", ("c_pt",), "fee_above", _period_time(-INF), "constraint_sense_s_fee_above"),
    ("constraint", ("c_ladder",), "fee_below", Map(["1", "2"], [Map(["price", "quantity"], [10.0, 5.0]),
                                                                 Map(["price", "quantity"], [INF, INF])],
                                                   index_name="tier"), "constraint_fee_below"),
]


def _flatten(value: object) -> object:
    if isinstance(value, Map):
        return (value.index_name, tuple((str(i), _flatten(v)) for i, v in zip(value.indexes, value.values)))
    return value


@pytest.fixture(scope="module")
def round_trip(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, set[str]]:
    import openpyxl

    out = tmp_path_factory.mktemp("xlsx_inf_rt")
    src, rt = out / "src.sqlite", out / "rt.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(src))
    with open_database_mapping(f"sqlite:///{src}") as db:
        for cls, byname, param, value, _sheet in CASES:
            if not db.get_item("entity", entity_class_name=cls, entity_byname=byname):
                db.add_entity(entity_class_name=cls, entity_byname=byname)
            v, t = to_database(value)
            db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=param,
                                   alternative_name="base", value=v, type=t)
        db.commit_session("infinite values")
    xlsx = out / "rt.xlsx"
    export_to_excel(f"sqlite:///{src}", str(xlsx), include_advanced=True)
    wb = openpyxl.load_workbook(str(xlsx), read_only=True)
    try:
        sheets = set(wb.sheetnames)
    finally:
        wb.close()
    initialize_database(str(MASTER_TEMPLATE), str(rt))
    write_sheet_data_to_db(read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"}),
                           f"sqlite:///{rt}", purge_first=True, keep_entities=True)
    wanted = {(cls, byname, param) for cls, byname, param, _v, _s in CASES}
    with open_database_mapping(f"sqlite:///{rt}") as db:
        values = {(p["entity_class_name"], tuple(p["entity_byname"]), p["parameter_definition_name"]):
                  from_database(p["value"], p["type"]) for p in db.get_parameter_value_items()
                  if (p["entity_class_name"], tuple(p["entity_byname"]), p["parameter_definition_name"]) in wanted}
    return values, sheets


@pytest.mark.parametrize("cls,byname,param,value,sheet", CASES, ids=[f"{c[4]}-{c[1][0]}" for c in CASES])
def test_infinite_value_survives_workbook_round_trip(round_trip, cls, byname, param, value, sheet) -> None:
    values, sheets = round_trip
    assert sheet in sheets
    got = values.get((cls, byname, param))
    assert got is not None, f"{cls} {byname} {param} was lost on the workbook round-trip"
    assert _flatten(got) == _flatten(value)


def test_the_values_are_infinite() -> None:
    """The cases hold infinities of both signs (a guard on the fixture itself)."""
    leaves: list[float] = []

    def walk(v: object) -> None:
        if isinstance(v, Map):
            for x in v.values:
                walk(x)
        elif isinstance(v, float):
            leaves.append(v)

    for case in CASES:
        walk(case[3])
    assert any(math.isinf(x) and x > 0 for x in leaves) and any(math.isinf(x) and x < 0 for x in leaves)
