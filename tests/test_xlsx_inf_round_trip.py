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
from spinedb_api import Map


from tests.db_utils import new_db, plain, round_trip, stored_values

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


@pytest.fixture(scope="module")
def round_tripped(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, set[str]]:
    import openpyxl

    folder = tmp_path_factory.mktemp("xlsx_inf_rt")
    url = round_trip(new_db(folder / "src.sqlite", entities=list(dict.fromkeys(case[:2] for case in CASES)),
                            parameter_values=[(*case[:4], "base") for case in CASES]), folder)
    wb = openpyxl.load_workbook(folder / "book.xlsx", read_only=True)
    try:
        sheets = set(wb.sheetnames)
    finally:
        wb.close()
    return stored_values(url), sheets


@pytest.mark.parametrize("cls,byname,param,value,sheet", CASES, ids=[f"{c[4]}-{c[1][0]}" for c in CASES])
def test_infinite_value_survives_workbook_round_trip(round_tripped, cls, byname, param, value, sheet) -> None:
    values, sheets = round_tripped
    assert sheet in sheets
    got = values.get((cls, byname, param, "base"))
    assert got is not None, f"{cls} {byname} {param} was lost on the workbook round-trip"
    assert plain(got) == plain(value)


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
