"""Workbook round-trip of the window limits: ``flowGroup.flow_window`` (constant, period map), ``max_window_flow`` /
``min_window_flow`` (constant, period, time and period + time maps), ``constraint.constraint_window`` and
``constraint_period_method`` *window_total*, and ``constraint.constant`` in the time shapes a window_total constraint
takes (as well as a constant and a period map).

Builds the database from the live master template (never a checked-in .sqlite), exports it to xlsx, imports the
workbook into a fresh template and compares every value with its index names.
"""
from __future__ import annotations

import pytest
from spinedb_api import Map


from tests.db_utils import new_db, plain, round_trip, stored_values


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


@pytest.fixture(scope="module")
def round_tripped(tmp_path_factory: pytest.TempPathFactory) -> dict:
    folder = tmp_path_factory.mktemp("xlsx_window_rt")
    url = new_db(folder / "src.sqlite", entities=list(dict.fromkeys(row[:2] for row in CASES)),
                 parameter_values=[(*row, "base") for row in CASES])
    return {(byname[0], param): value
            for (_cls, byname, param, _alt), value in stored_values(round_trip(url, folder)).items()}


@pytest.mark.parametrize("cls,name,param,value", CASES, ids=[f"{c[1]}-{c[2]}" for c in CASES])
def test_window_limit_survives_workbook_round_trip(round_tripped, cls, name, param, value) -> None:
    assert (name, param) in round_tripped, f"{param} of {cls} {name} was lost on the workbook round-trip"
    assert plain(round_tripped[(name, param)]) == plain(value)
