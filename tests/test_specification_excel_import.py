"""Import of FlexTool 3.x specification-format Excel files (``import_old_excel_input.json``).

The importer locates every column by its header name, so a workbook in the
current template layout and one whose columns sit in an older template order
must import to the same values.  Both workbooks here are synthetic and hold
the same data; every expected value below is read off the synthetic inputs by
hand.

Covered behaviours:
* activity column found by header (``Entity Alternative`` / legacy ``is_active``),
  'no' read as inactive;
* parameter cells typed by their header, not by column position (a number in
  a column the current template reserves for a text choice stays a number);
* a period series ('_p') overrides the constant ('_c'); periods the series
  leaves blank keep the constant;
* a blank ``*_min_period`` period is written as 0; other blank periods are
  reported, not invented;
* legacy ``solve_mode`` values;
* missing optional columns and an empty time-series sheet are quiet;
* the same map written by two mappings (reserve_group_t) is a quiet no-op;
* an unknown column header is reported and the import ends with an error.
"""
from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path

import openpyxl
import pytest
from spinedb_api import Map
from spinedb_api.parameter_value import Array

from flextool.process_inputs.read_tabular_with_specification import TabularReader
from flextool.process_inputs.write_to_input_db import write_to_flextool_input_db
from flextool.update_flextool.initialize_database import initialize_database
from flextool.update_flextool.db_handle import open_database_mapping

_PKG = Path(__file__).resolve().parent.parent / "flextool"
_SPEC = _PKG / "process_inputs" / "import_old_excel_input.json"
_V25_TEMPLATE = _PKG / "schemas" / "pre_v26" / "flextool_template_v25.json"


def _current_columns(sheet: str) -> list[str]:
    """Header row of a sheet in the current template layout."""
    return json.loads(_SPEC.read_text(encoding="utf-8"))["tables"][sheet]["layout"]["columns"]


def _row(headers: list[str], **values) -> list:
    """A data row for ``headers`` with ``values`` placed under their header."""
    unknown = set(values) - set(headers)
    assert not unknown, unknown
    return [values.get(h) for h in headers]


def _write_column_sheet(wb: openpyxl.Workbook, name: str, headers: list[str],
                        rows: list[dict]) -> None:
    """Row 1: navigate text, row 2: headers, then data (the template's column sheets)."""
    ws = wb.create_sheet(name)
    ws.append(["navigate"])
    ws.append(headers)
    for values in rows:
        ws.append(_row(headers, **values))


# The model data, shared by both workbooks.  Keys are header names.
_SOLVE_PERIOD_ROWS = [
    dict(alternative="Base", solve="s1", period=p, period_timeset="ts1",
         years_represented=1, realize_dispatch="yes", can_invest="yes")
    for p in ("p1", "p2", "p3")
]
_SOLVE_SEQUENCE_ROWS = [dict(alternative="Base", solve="s1", solve_mode="invest", solver="highs")]
_NODE_C_ROWS = [
    {"alternative": "Base", "node": "n1", "Entity Alternative": "yes", "has_balance": "yes",
     "inflow": -10, "fixed_cost": 5},
    {"alternative": "Base", "node": "n2", "Entity Alternative": "no", "has_balance": "yes"},
]
_NODE_P_ROWS = [
    dict(alternative="Base", node="n1", period="p1", fixed_cost=7, invest_min_period=3,
         annual_flow=1000),
    dict(alternative="Base", node="n1", period="p2"),
    dict(alternative="Base", node="n1", period="p3", fixed_cost=9),
]
_UNIT_C_ROWS = [
    {"alternative": "Base", "unit": "u1", "Entity Alternative": "yes",
     "conversion_method": "constant_efficiency", "existing": 100, "invest_cost": 1000},
]
_UNIT_P_ROWS = [dict(alternative="Base", unit="u1", period=p, invest_cost=800)
                for p in ("p1", "p2", "p3")]
_CONSTRAINT_ROWS = [
    {"alternative": "Base", "constraint": "c1", "Entity Alternative": "yes",
     "sense": "greater_than", "constant": 2},
]
_GROUP_C_ROWS = [dict(alternative="Base", group="g1", capacity_margin=0.05)]
_RESERVE_GROUP_C_ROWS = [dict(alternative="Base", reserve="r1", upDown="up", group="g1",
                              reserve_method="timeseries_only")]


def _write_reserve_group_t(wb: openpyxl.Workbook) -> None:
    """Time-series sheet: header labels in column B, time in column A."""
    ws = wb.create_sheet("reserve_group_t")
    ws.append(["navigate", "alternative", "Base"])
    ws.append([None, "reserve", "r1"])
    ws.append([None, "upDown", "up"])
    ws.append([None, "group", "g1"])
    ws.append(["time", "parameter", "reservation"])
    ws.append(["t1", None, 40])
    ws.append(["t2", None, 50])


def _write_empty_unit_node_t(wb: openpyxl.Workbook) -> None:
    """A time-series sheet with header labels only (no data)."""
    ws = wb.create_sheet("unit_node_t")
    for label in ("alternative", "parameter", "unit", "node"):
        ws.append([None, label])
    ws.append(["time", "input_output"])
    ws.append(["t1"])


def _rename(rows: list[dict], old: str, new: str) -> list[dict]:
    return [{(new if k == old else k): v for k, v in r.items()} for r in rows]


def _current_layout_workbook(path: Path) -> Path:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "solve_period", _current_columns("solve_period"), _SOLVE_PERIOD_ROWS)
    _write_column_sheet(wb, "solve_sequence", _current_columns("solve_sequence"), _SOLVE_SEQUENCE_ROWS)
    _write_column_sheet(wb, "node_c", _current_columns("node_c"), _NODE_C_ROWS)
    _write_column_sheet(wb, "node_p", _current_columns("node_p"), _NODE_P_ROWS)
    _write_column_sheet(wb, "unit_c", _current_columns("unit_c"), _UNIT_C_ROWS)
    _write_column_sheet(wb, "unit_p", _current_columns("unit_p"), _UNIT_P_ROWS)
    _write_column_sheet(wb, "constraint_sense_c", _current_columns("constraint_sense_c"),
                        _CONSTRAINT_ROWS)
    _write_column_sheet(wb, "group_c", _current_columns("group_c"), _GROUP_C_ROWS)
    _write_column_sheet(wb, "reserve_group_c", _current_columns("reserve_group_c"),
                        _RESERVE_GROUP_C_ROWS)
    _write_reserve_group_t(wb)
    _write_empty_unit_node_t(wb)
    wb.save(path)
    return path


def _older_layout_workbook(path: Path, extra_node_column: str | None = None) -> Path:
    """Same data in an older template's column order and names.

    * node_c: ``is_active`` before ``has_balance`` (current: after it).
    * unit_c: ``existing`` in column 8, which the current template gives to
      the text choice ``lifetime_method``.
    * constraint_sense_c: ``sense`` before ``is_active`` (current: after).
    * solve_period: legacy ``period_timeblockSet`` / ``is_realized`` headers and
      no ``realized_invest_periods`` / ``fix_storage_periods`` columns.
    """
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    sp_headers = ["alternative", "solve", "period", "period_timeblockSet", "years_represented",
                  "is_realized", "can_invest"]
    sp_rows = _rename(_rename(_SOLVE_PERIOD_ROWS, "period_timeset", "period_timeblockSet"),
                      "realize_dispatch", "is_realized")
    _write_column_sheet(wb, "solve_period", sp_headers, sp_rows)
    _write_column_sheet(wb, "solve_sequence",
                        ["alternative", "solve", "solve_mode", "solver"], _SOLVE_SEQUENCE_ROWS)
    node_headers = ["alternative", "node", "is_active", "has_balance", "inflow", "fixed_cost"]
    node_rows = _rename(_NODE_C_ROWS, "Entity Alternative", "is_active")
    if extra_node_column:
        node_headers.append(extra_node_column)
        node_rows = [dict(r, **{extra_node_column: 1}) for r in node_rows]
    _write_column_sheet(wb, "node_c", node_headers, node_rows)
    _write_column_sheet(wb, "node_p", ["alternative", "node", "period", "annual_flow",
                                       "invest_min_period", "fixed_cost"], _NODE_P_ROWS)
    unit_headers = ["alternative", "unit", "is_active", "conversion_method", "startup_method",
                    "minimum_time_method", "invest_method", "existing", "invest_cost"]
    assert unit_headers.index("existing") == _current_columns("unit_c").index("lifetime_method")
    _write_column_sheet(wb, "unit_c", unit_headers,
                        _rename(_UNIT_C_ROWS, "Entity Alternative", "is_active"))
    _write_column_sheet(wb, "unit_p", ["alternative", "unit", "period", "invest_cost"], _UNIT_P_ROWS)
    _write_column_sheet(wb, "constraint_sense_c",
                        ["alternative", "constraint", "sense", "is_active", "constant"],
                        _rename(_CONSTRAINT_ROWS, "Entity Alternative", "is_active"))
    _write_column_sheet(wb, "group_c", ["alternative", "group", "output_results",
                                        "has_capacity_margin", "capacity_margin"], _GROUP_C_ROWS)
    _write_column_sheet(wb, "reserve_group_c", _current_columns("reserve_group_c")[:5],
                        _RESERVE_GROUP_C_ROWS)
    _write_reserve_group_t(wb)
    _write_empty_unit_node_t(wb)
    wb.save(path)
    return path


def _import(xlsx: Path, db: Path) -> TabularReader:
    initialize_database(str(_V25_TEMPLATE), str(db))
    reader = TabularReader(str(_SPEC))
    write_to_flextool_input_db(str(xlsx), reader, f"sqlite:///{db}", "excel")
    return reader


def _values(db: Path) -> dict:
    """{(class, entity, parameter, alternative): parsed value} and entity activities."""
    out = {}
    with open_database_mapping(f"sqlite:///{db}") as m:
        for pv in m.find_parameter_values():
            key = (pv["entity_class_name"], "__".join(pv["entity_byname"]),
                   pv["parameter_definition_name"], pv["alternative_name"])
            out[key] = pv["parsed_value"]
        for ea in m.find_entity_alternatives():
            key = (ea["entity_class_name"], "__".join(ea["entity_byname"]), "<active>",
                   ea["alternative_name"])
            out[key] = ea["active"]
    return out


def _as_dict(value) -> dict:
    assert isinstance(value, Map), value
    return dict(zip(value.indexes, value.values))


@pytest.fixture(scope="module")
def imported(tmp_path_factory: pytest.TempPathFactory):
    work = tmp_path_factory.mktemp("spec_import")
    results = {}
    for name, build in (("current", _current_layout_workbook), ("older", _older_layout_workbook)):
        reader = _import(build(work / f"{name}.xlsx"), work / f"{name}.sqlite")
        results[name] = (reader, _values(work / f"{name}.sqlite"))
    return results


@pytest.mark.parametrize("layout", ["current", "older"])
def test_values_read_by_header(imported, layout):
    reader, v = imported[layout]
    assert reader.error_count == 0
    # Activity column located by header; 'no' is inactive.
    assert v[("node", "n1", "<active>", "Base")] is True
    assert v[("node", "n2", "<active>", "Base")] is False
    assert v[("unit", "u1", "<active>", "Base")] is True
    assert v[("constraint", "c1", "<active>", "Base")] is True
    # has_balance / sense are not consumed as the activity column.
    assert v[("node", "n1", "has_balance", "Base")] == "yes"
    assert v[("node", "n2", "has_balance", "Base")] == "yes"
    assert v[("constraint", "c1", "sense", "Base")] == "greater_than"
    assert v[("constraint", "c1", "constant", "Base")] == 2.0
    # Numbers stay numbers wherever their column sits.
    assert v[("unit", "u1", "existing", "Base")] == 100.0
    assert v[("group", "g1", "capacity_margin", "Base")] == 0.05
    assert v[("node", "n1", "inflow", "Base")] == -10.0
    assert v[("unit", "u1", "conversion_method", "Base")] == "constant_efficiency"


@pytest.mark.parametrize("layout", ["current", "older"])
def test_period_series_and_blank_periods(imported, layout):
    _, v = imported[layout]
    # _p overrides _c; the blank p2 keeps the constant 5.
    assert _as_dict(v[("node", "n1", "fixed_cost", "Base")]) == {"p1": 7.0, "p2": 5.0, "p3": 9.0}
    assert _as_dict(v[("unit", "u1", "invest_cost", "Base")]) == {"p1": 800.0, "p2": 800.0,
                                                                  "p3": 800.0}
    # A blank minimum is no minimum: 0.
    assert _as_dict(v[("node", "n1", "invest_min_period", "Base")]) == {"p1": 3.0, "p2": 0.0,
                                                                        "p3": 0.0}
    # Any other blank period is left out (and reported), never invented.
    assert _as_dict(v[("node", "n1", "annual_flow", "Base")]) == {"p1": 1000.0}


@pytest.mark.parametrize("layout", ["current", "older"])
def test_solve_settings(imported, layout):
    _, v = imported[layout]
    assert v[("solve", "s1", "solve_mode", "Base")] == "single_solve"
    for param in ("realized_periods", "invest_periods"):
        value = v[("solve", "s1", param, "Base")]
        assert isinstance(value, Array)
        assert list(value.values) == ["p1", "p2", "p3"]
    assert _as_dict(v[("solve", "s1", "period_timeset", "Base")]) == {
        "p1": "ts1", "p2": "ts1", "p3": "ts1"}
    assert ("solve", "s1", "realized_invest_periods", "Base") not in v
    # reserve_group_t: two mappings write the same map — one value, no error.
    assert _as_dict(v[("reserve__upDown__group", "r1__up__g1", "reservation", "Base")]) == {
        "t1": 40.0, "t2": 50.0}


def test_both_layouts_import_identically(imported):
    assert imported["current"][1] == imported["older"][1]


def test_blank_period_warning_and_status(imported):
    reader, _ = imported["current"]
    # The only warning: annual_flow of n1 has no value for p2 and p3.
    assert reader.warning_count == 1


def test_unknown_column_is_reported(tmp_path, capsys):
    from flextool.process_inputs.write_to_input_db import IncompleteImport

    xlsx = _older_layout_workbook(tmp_path / "unknown.xlsx", extra_node_column="no_such_column")
    initialize_database(str(_V25_TEMPLATE), str(tmp_path / "unknown.sqlite"))
    reader = TabularReader(str(_SPEC))
    # Its values have no parameter to land in: the import ends with an error.
    with pytest.raises(IncompleteImport, match=r"Import finished with \d+ error\(s\)"):
        write_to_flextool_input_db(str(xlsx), reader, f"sqlite:///{tmp_path / 'unknown.sqlite'}", "excel")
    out = capsys.readouterr()
    text = out.out + out.err
    assert "Sheet 'node_c': column 'no_such_column' is not a column of this sheet" in text
    assert reader.warning_count == 2  # the unknown column + the blank annual_flow periods
    assert reader.error_count >= 1
    assert "All data processed successfully!" not in text


def test_no_periods_available_when_solves_cover_the_data(imported):
    for _, v in imported.values():
        assert not any(k[0] == "model" and k[2] == "periods_available" for k in v)


def test_period_data_beyond_the_solves(tmp_path, capsys):
    """Period data for periods no solve uses lands in model.periods_available."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "solve_period", _current_columns("solve_period"),
                        _SOLVE_PERIOD_ROWS[:2])  # solve s1: p1, p2
    _write_column_sheet(wb, "solve_sequence", _current_columns("solve_sequence"),
                        _SOLVE_SEQUENCE_ROWS)
    _write_column_sheet(wb, "node_c", _current_columns("node_c"), _NODE_C_ROWS[:1])
    _write_column_sheet(wb, "node_p", _current_columns("node_p"),
                        [dict(alternative="Base", node="n1", period=p, fixed_cost=7)
                         for p in ("p1", "p3")])
    _write_column_sheet(wb, "unit_c", _current_columns("unit_c"), _UNIT_C_ROWS)
    _write_column_sheet(wb, "unit_p", _current_columns("unit_p"),
                        [dict(alternative="Base", unit="u1", period=p, invest_cost=800)
                         for p in ("p1", "p2", "p3", "p4")])
    xlsx = tmp_path / "beyond.xlsx"
    wb.save(xlsx)
    db = tmp_path / "beyond.sqlite"
    reader = _import(xlsx, db)
    assert reader.error_count == 0
    v = _values(db)
    # node_p is read before unit_p: p3 first seen there, then p4.
    available = v[("model", "from_template", "periods_available", "Base")]
    assert isinstance(available, Array)
    assert list(available.values) == ["p3", "p4"]
    assert "added to model.periods_available" in capsys.readouterr().out


def test_group_cumulative_columns_of_the_3x_template(tmp_path):
    """The FlexTool 3.17+ template's group_c columns ``invest_max_cumulative`` / ``invest_min_cumulative`` (and the
    ``invest_method`` value ``invest_cumulative`` its model read them with) are the group's
    ``cumulative_max_capacity`` / ``cumulative_min_capacity`` with ``cumulative_limits``."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "group_c", _current_columns("group_c"), [
        dict(alternative="Base", group="g1", invest_method="invest_cumulative", invest_max_cumulative=500,
             invest_min_cumulative=100),
        dict(alternative="Base", group="g2", invest_method="cumulative_limits", invest_max_cumulative=40),
    ])
    xlsx = tmp_path / "group_cumulative.xlsx"
    wb.save(xlsx)
    db = tmp_path / "group_cumulative.sqlite"
    reader = _import(xlsx, db)
    assert reader.error_count == 0
    v = _values(db)
    assert v[("group", "g1", "invest_method", "Base")] == "cumulative_limits"
    assert v[("group", "g1", "cumulative_max_capacity", "Base")] == 500.0
    assert v[("group", "g1", "cumulative_min_capacity", "Base")] == 100.0
    assert v[("group", "g2", "invest_method", "Base")] == "cumulative_limits"
    assert v[("group", "g2", "cumulative_max_capacity", "Base")] == 40.0
    assert ("group", "g2", "cumulative_min_capacity", "Base") not in v
    assert not any(k[2] in ("invest_max_cumulative", "invest_min_cumulative") for k in v)


def test_the_workbook_is_opened_once_for_all_its_sheets(tmp_path, monkeypatch):
    import python_calamine

    opened = []
    calamine = python_calamine.CalamineWorkbook

    class CountingWorkbook:
        @staticmethod
        def from_path(path):
            opened.append(Path(path))
            return calamine.from_path(path)

    monkeypatch.setattr(python_calamine, "CalamineWorkbook", CountingWorkbook)
    xlsx = _current_layout_workbook(tmp_path / "current.xlsx")
    _import(xlsx, tmp_path / "current.sqlite")
    assert opened == [xlsx]


def _stored(db: Path) -> dict:
    """{(entity, parameter): the text in the database}."""
    with open_database_mapping(f"sqlite:///{db}") as m:
        return {("__".join(pv["entity_byname"]), pv["parameter_definition_name"]): pv["value"].decode() for pv in m.find_parameter_values()}


def test_the_text_of_whole_numbers_is_what_earlier_versions_wrote(tmp_path):
    """A column of whole numbers in every row is written without decimals, one with a gap or a decimal with them."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "commodity_p", _current_columns("commodity_p"), [
        dict(alternative="Base", commodity="gas", period="p1", price=20), dict(alternative="Base", commodity="gas", period="p2", price=21)])
    _write_column_sheet(wb, "connection_p", _current_columns("connection_p"), [
        dict(alternative="Base", connection="c1", period="p1", invest_cost=5, salvage_value=5),
        dict(alternative="Base", connection="c1", period="p2", invest_cost=5.5)])
    wb.save(tmp_path / "numbers.xlsx")
    _import(tmp_path / "numbers.xlsx", tmp_path / "numbers.sqlite")
    stored = {key: json.loads(text)["data"] for key, text in _stored(tmp_path / "numbers.sqlite").items() if key[0] in ("gas", "c1")}
    assert {key: str(data) for key, data in stored.items()} == {
        ("gas", "price"): "[['p1', 20], ['p2', 21]]", ("c1", "invest_cost"): "[['p1', 5.0], ['p2', 5.5]]",
        ("c1", "salvage_value"): "[['p1', 5.0]]"}


def test_a_value_in_a_row_without_a_period_is_left_out_and_reported(tmp_path, capsys):
    """Until 4.8.3 it became the value of a period named ``nan``, also in ``model.periods_available``."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "commodity_p", _current_columns("commodity_p"), [
        dict(alternative="Base", commodity="gas", period="p1", price=20), dict(alternative="Base", commodity="gas", price=21)])
    wb.save(tmp_path / "gap.xlsx")
    reader = _import(tmp_path / "gap.xlsx", tmp_path / "gap.sqlite")
    v = _values(tmp_path / "gap.sqlite")
    assert _as_dict(v[("commodity", "gas", "price", "Base")]) == {"p1": 20.0}
    assert list(v[("model", "from_template", "periods_available", "Base")].values) == ["p1"]
    assert (reader.error_count, reader.warning_count) == (0, 1)
    assert "Sheet 'commodity_p': 1 value(s) are in rows without a period; they are not imported." in capsys.readouterr().err


def test_an_empty_column_between_the_scenarios_is_no_scenario(tmp_path):
    """Until 4.8.3 the import stopped: "Could not add scenario nan"."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    ws = wb.create_sheet("scenario")
    for row in (["navigate"], [None, "s1", None, "s2"], [None, "Base", None, "Base"], [None, "wind", None, None], [None, None, None, "coal"]):
        ws.append(row)
    wb.save(tmp_path / "scenarios.xlsx")
    _import(tmp_path / "scenarios.xlsx", tmp_path / "scenarios.sqlite")
    with open_database_mapping(f"sqlite:///{tmp_path / 'scenarios.sqlite'}") as m:
        found = {(sa["scenario_name"], sa["rank"]): sa["alternative_name"] for sa in m.find_scenario_alternatives()}
    assert list(found.values()) == ["Base", "wind", "Base", "coal"] and {key[0] for key in found} == {"s1", "s2"}


def test_periods_and_names_given_as_numbers_are_text(tmp_path):
    """Until 4.8.3 a number as a period stopped the import: ``Unknown index type "int"``."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "solve_period", _current_columns("solve_period"), [
        dict(alternative="Base", solve="s1", period=p, period_timeset="ts1", years_represented=5, realize_dispatch="yes") for p in (2025, 2030)])
    _write_column_sheet(wb, "node_c", _current_columns("node_c"), [dict(alternative="Base", node=7, has_balance="yes")])
    _write_column_sheet(wb, "node_p", _current_columns("node_p"), [dict(alternative="Base", node=7, period=p, fixed_cost=c)
                                                                    for p, c in ((2025, 3), (2030, 4))])
    wb.save(tmp_path / "numbers.xlsx")
    reader = _import(tmp_path / "numbers.xlsx", tmp_path / "numbers.sqlite")
    v = _values(tmp_path / "numbers.sqlite")
    assert _as_dict(v[("node", "7", "fixed_cost", "Base")]) == {"2025": 3.0, "2030": 4.0}
    assert list(v[("solve", "s1", "realized_periods", "Base")].values) == ["2025", "2030"]
    assert _as_dict(v[("solve", "s1", "period_timeset", "Base")]) == {"2025": "ts1", "2030": "ts1"}
    assert (reader.error_count, reader.warning_count) == (0, 0)


def test_activity_as_text_number_or_yes_no_cell(tmp_path):
    """0 and no are inactive; yes, 1 and any other number are active."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    cells = {"n1": "yes", "n2": "no", "n3": True, "n4": False, "n5": 1, "n6": 0, "n7": 5}
    _write_column_sheet(wb, "node_c", _current_columns("node_c"), [
        {"alternative": "Base", "node": node, "Entity Alternative": cell} for node, cell in cells.items()])
    wb.save(tmp_path / "activity.xlsx")
    reader = _import(tmp_path / "activity.xlsx", tmp_path / "activity.sqlite")
    v = _values(tmp_path / "activity.sqlite")
    assert [v[("node", node, "<active>", "Base")] for node in cells] == [True, False, True, False, True, False, True]
    assert (reader.error_count, reader.warning_count) == (0, 0)


def test_time_steps_and_periods_keep_the_order_of_the_sheet(tmp_path):
    """The order of a timeline is that of its map.  Until 4.8.3 it was sorted as text: t1, t10, t2."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    steps = [f"t{i}" for i in range(1, 13)]
    _write_column_sheet(wb, "timeline", _current_columns("timeline"), [
        dict(alternative="Base", timeline="year", timestep_name=step, timestep_duration=1) for step in steps])
    _write_column_sheet(wb, "solve_period", _current_columns("solve_period"), [
        dict(alternative="Base", solve="s1", period=p, period_timeset="ts1") for p in ("p2", "p10")])
    wb.save(tmp_path / "order.xlsx")
    _import(tmp_path / "order.xlsx", tmp_path / "order.sqlite")
    v = _values(tmp_path / "order.sqlite")
    assert list(v[("timeline", "year", "timestep_duration", "Base")].indexes) == steps
    assert list(v[("solve", "s1", "period_timeset", "Base")].indexes) == ["p2", "p10"]


def test_the_period_arrays_get_the_order_of_the_maps(tmp_path):
    """The rows of a solve have p10 before p2.  Its maps are put in the order of time, and so are the arrays, which set the order."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "solve_period", _current_columns("solve_period"), [
        dict(alternative="Base", solve="s1", period=p, period_timeset="ts1", years_represented=5, realize_dispatch="yes") for p in ("p10", "p2")])
    wb.save(tmp_path / "turned.xlsx")
    _import(tmp_path / "turned.xlsx", tmp_path / "turned.sqlite")
    v = _values(tmp_path / "turned.sqlite")
    assert list(v[("solve", "s1", "period_timeset", "Base")].indexes) == ["p2", "p10"]
    assert list(v[("solve", "s1", "realized_periods", "Base")].values) == ["p2", "p10"]


def test_a_date_or_a_text_among_numbers_is_left_out_with_its_place(tmp_path, capsys):
    """``fixed_cost`` of ``connection_p`` has no type in the specification: until 4.8.3 a date there stopped the import ("Object of
    type datetime is not JSON serializable"); in the other columns a line of the log gave the number of the column."""
    date = datetime.datetime(2025, 3, 1)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "unit_c", _current_columns("unit_c"), [
        dict(alternative="Base", unit="u1", existing=date), dict(alternative="Base", unit="u2", existing=100),
        dict(alternative="Base", unit="u3", existing="abc")])
    _write_column_sheet(wb, "connection_p", _current_columns("connection_p"), [
        dict(alternative="Base", connection="c1", period="p1", fixed_cost=date), dict(alternative="Base", connection="c1", period="p2", fixed_cost=3)])
    _write_column_sheet(wb, "timeline", _current_columns("timeline"), [
        dict(alternative="Base", timeline="tl", timestep_name=f"t{i}", timestep_duration=datetime.time(1) if i == 2 else 1) for i in (1, 2)])
    ws = wb.create_sheet("node_t")
    for row in ([None, "alternative", "Base", "Base"], [None, "parameter", "inflow", "inflow"], ["time", "node", "n1", "n2"],
                ["t1", None, -1, -2], ["t2", None, -3, datetime.timedelta(hours=1)]):
        ws.append(row)
    wb.save(tmp_path / "date.xlsx")
    reader = _import(tmp_path / "date.xlsx", tmp_path / "date.sqlite")
    v = _values(tmp_path / "date.sqlite")
    assert v[("unit", "u2", "existing", "Base")] == 100.0
    assert not {("unit", "u1", "existing", "Base"), ("unit", "u3", "existing", "Base")} & set(v)
    assert _as_dict(v[("connection", "c1", "fixed_cost", "Base")]) == {"p2": 3.0}
    assert _as_dict(v[("node", "n2", "inflow", "Base")]) == {"t1": -2.0}
    printed = capsys.readouterr().err
    for place in ("Sheet 'unit_c', column 'existing': '2025-03-01 00:00:00' in row 3, 'abc' in row 5: not a number; left out",
                  "Sheet 'connection_p', column 'fixed_cost': '2025-03-01 00:00:00' in row 3: not a number",
                  "Sheet 'timeline', column 'timestep_duration': '01:00:00' in row 4: not a number",
                  "Sheet 'node_t', column 'Base, inflow, n2': '1:00:00' in row 5: not a number"):
        assert place in printed
    assert reader.error_count == 0


def _solve_periods(path: Path, periods: list[str]) -> Path:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "solve_period", _current_columns("solve_period"), [
        dict(alternative="Base", solve="s1", period=p, period_timeset="ts1", years_represented=n) for n, p in enumerate(periods, 1)])
    _write_column_sheet(wb, "commodity_p", _current_columns("commodity_p"), [
        dict(alternative="Base", commodity="gas", period=p, price=n) for n, p in enumerate(periods, 1)])
    wb.save(path)
    return path


def test_periods_are_ascending_with_their_numbers_as_numbers(tmp_path, capsys):
    """The order of the periods of a solve is their order in time.  4.8.3 sorted them as text (p10 before p2)."""
    reader = _import(_solve_periods(tmp_path / "periods.xlsx", ["p10", "p2", "p5"]), tmp_path / "periods.sqlite")
    v = _values(tmp_path / "periods.sqlite")
    for key, values in ((("solve", "s1", "period_timeset", "Base"), ["ts1"] * 3), (("solve", "s1", "years_represented", "Base"), [2, 3, 1]),
                        (("commodity", "gas", "price", "Base"), [2, 3, 1])):
        assert (list(v[key].indexes), list(v[key].values)) == (["p2", "p5", "p10"], values), key
    warnings = [line for line in capsys.readouterr().err.splitlines() if "ascend" in line]
    assert warnings == ["  Warning: Sheet 'solve_period': the periods of s1 (alternative Base) do not ascend by their names; the model takes "
                        "them in the order p2, p5, p10. If this is not the order in time, rename the periods so that they ascend."]
    assert reader.warning_count == 1


@pytest.mark.parametrize("periods", [
    ["p2", "p5", "p10"], ["p2030.25", "p2030.5", "p2030.75"], [2030.25, 2030.5, 2030.75],
    ["2020-24", "2025-29", "2030-39"], ["base", "Future", "later"], [-1, 0, 1]])
def test_periods_in_order_are_kept_without_a_warning(tmp_path, periods):
    reader = _import(_solve_periods(tmp_path / "periods.xlsx", periods), tmp_path / "periods.sqlite")
    v = _values(tmp_path / "periods.sqlite")
    assert list(v[("solve", "s1", "period_timeset", "Base")].indexes) == [str(period) for period in periods]
    assert (reader.error_count, reader.warning_count) == (0, 0)


@pytest.mark.parametrize("periods, order", [
    # Ascending with 8, 9, 10 and 5, 25, 75 as whole numbers: the order of the sheet is kept, and named.
    (["2025.8", "2025.9", "2025.10"], "2025.8, 2025.9, 2025.10"), ([2030.5, 2030.25, 2030.75], "2030.5, 2030.25, 2030.75"),
    ([2030.75, 2030.25, 2030.5], "2030.25, 2030.5, 2030.75"), (["p2030.75", "p2030.5", "p2030.25"], "p2030.25, p2030.5, p2030.75"),
    (["2040-49", "2020-39", "2020-2029"], "2020-39, 2020-2029, 2040-49"),       # the same start: as in the sheet
    (["2025-02-03", "2025-01-15"], "2025-01-15, 2025-02-03"), (["y10a", "y2a", "y1a"], "y1a, y2a, y10a")])
def test_periods_out_of_order_are_put_in_the_order_of_time(tmp_path, capsys, periods, order):
    reader = _import(_solve_periods(tmp_path / "periods.xlsx", periods), tmp_path / "periods.sqlite")
    v = _values(tmp_path / "periods.sqlite")
    assert list(v[("solve", "s1", "period_timeset", "Base")].indexes) == order.split(", ")
    assert (f"the model takes them in the order {order}. If this is not the order in time, rename the periods so that they ascend."
            in capsys.readouterr().err)
    assert (reader.error_count, reader.warning_count) == (0, 1)


@pytest.mark.parametrize("steps, warned", [
    (["t0002", "t0001", "t0003"], "t0002 stands before t0001"), (["t1", "t2", "t10"], None), (["morning", "day", "night"], None)])
def test_time_steps_out_of_order_are_named(tmp_path, capsys, steps, warned):
    """The order of the sheet counts; 4.8.3 sorted the steps."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    _write_column_sheet(wb, "timeline", _current_columns("timeline"), [
        dict(alternative="Base", timeline="tl", timestep_name=step, timestep_duration=1) for step in steps])
    wb.save(tmp_path / "steps.xlsx")
    _import(tmp_path / "steps.xlsx", tmp_path / "steps.sqlite")
    assert list(_values(tmp_path / "steps.sqlite")[("timeline", "tl", "timestep_duration", "Base")].indexes) == steps
    printed = capsys.readouterr().err
    assert (warned in printed) if warned else "ascending" not in printed


def _csv_import(folder: Path, name: str, text: str) -> tuple[TabularReader, dict, str]:
    """The reader, the values and the error of an import of the one file *name*."""
    from flextool.process_inputs.write_to_input_db import IncompleteImport

    folder.mkdir()
    (folder / name).write_text(text, encoding="utf-8")
    db = folder.with_suffix(".sqlite")
    initialize_database(str(_V25_TEMPLATE), str(db))
    reader, error = TabularReader(str(_SPEC)), ""
    try:
        write_to_flextool_input_db(str(folder), reader, f"sqlite:///{db}", "csv")
    except IncompleteImport as exc:
        error = str(exc)
    return reader, _values(db), error


_NODE_P = "navigate,,,,,,\nalternative,node,period,annual_flow,peak_inflow,penalty_down,penalty_up\n"


@pytest.mark.parametrize("row, cause", [
    ("Base,n1,p1,1971000,5,-600,,", "'1971000,5'"),         # the shifted row ends with empty cells
    ("Base,n1,p1,1971000,5,-600,7,8", "'1971000,5'"),       # its last value stands outside the heading row
    ("Base,north, main,p1,1971000,-600,,", "'north, main'"),
    ("Base,n1,p1,x,-600,7.5,8.5,9", None)])
def test_a_csv_row_shifted_by_a_comma_refuses_the_file(tmp_path, capsys, row, cause):
    """4.8.3 refused it too ("Expected 7 fields in line 4, saw 8")."""
    reader, values, error = _csv_import(tmp_path / "csv", "node_p.csv", _NODE_P + "Base,n0,p1,5,,,\n" + row + "\n")
    printed = capsys.readouterr().out
    assert "node_p.csv, line 4: more cells (8) than the heading row (7)" in printed
    assert "a comma inside a cell" in printed and (cause or "") in printed
    assert ("such as" in printed) == (cause is not None)
    assert not [key for key in values if key[0] == "node"]
    assert reader.error_count == 1 and error.startswith("Import finished with 1 error")


def test_empty_cells_at_the_end_of_a_csv_row_are_no_fault(tmp_path, capsys):
    """Fewer cells than the heading row, an empty line of commas, and more commas at the end; the last is named."""
    reader, values, error = _csv_import(
        tmp_path / "csv", "node_p.csv", _NODE_P + "Base,n0,p1,5\n,,,,,,,,,,\n\nBase,n1,p1,1971000,-600,1,1,,,\n")
    assert values[("node", "n0", "annual_flow", "Base")].values[0] == 5.0
    assert values[("node", "n1", "peak_inflow", "Base")].values[0] == -600.0
    assert "node_p.csv, line 6: more cells than the heading row; those beyond it are not imported" in capsys.readouterr().err
    assert (reader.error_count, reader.warning_count, error) == (0, 1, "")


def test_numbers_of_a_csv_file_are_numbers_in_every_column(tmp_path):
    """``fixed_cost`` of ``connection_p`` has no type in the specification, and the block lengths stand in a label column: until
    4.8.3 they were imported as the texts "5" and "24"."""
    folder = tmp_path / "csv"
    folder.mkdir()
    (folder / "timeset_blocks.csv").write_text("navigate,,,\nalternative,timeset,timestep,block_duration\nBase,day,t0001,24\n",
                                               encoding="utf-8")
    headers = _current_columns("connection_p")
    with open(folder / "connection_p.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["navigate"], headers, *([("" if cell is None else cell) for cell in _row(headers, **values)] for values in (
            dict(alternative="Base", connection="c1", period="p1", invest_cost=5, fixed_cost=5),
            dict(alternative="Base", connection="c1", period="p2", invest_cost=6, fixed_cost=6.5)))])
    initialize_database(str(_V25_TEMPLATE), str(tmp_path / "csv.sqlite"))
    write_to_flextool_input_db(str(folder), TabularReader(str(_SPEC)), f"sqlite:///{tmp_path / 'csv.sqlite'}", "csv")
    v = _values(tmp_path / "csv.sqlite")
    assert _as_dict(v[("connection", "c1", "fixed_cost", "Base")]) == {"p1": 5.0, "p2": 6.5}
    assert _as_dict(v[("connection", "c1", "invest_cost", "Base")]) == {"p1": 5.0, "p2": 6.0}
    assert _as_dict(v[("timeset", "day", "timeset_duration", "Base")]) == {"t0001": 24.0}


@pytest.mark.parametrize("lines, warned", [
    # a comma at the end of every line but the heading; 150,200 are two whole numbers side by side
    (["navigate,,,,,,,", "alternative,node,period,annual_flow,peak_inflow,penalty_down,penalty_up", "Base,n1,p1,150,200,,,"], True),
    # notes beside the data, without a heading: also a column with values but no header
    (["navigate,,,,,,,my note", "alternative,node,period,annual_flow,peak_inflow,penalty_down,penalty_up", "Base,n1,p1,150,200,,,my note"], True),
    # the same with a cell for it in the heading row: a column with values but no header
    (["navigate,,,,,,,", "alternative,node,period,annual_flow,peak_inflow,penalty_down,penalty_up,", "Base,n1,p1,150,200,,,my note"], False)])
def test_a_csv_row_no_wider_than_the_first_line_is_read(tmp_path, capsys, lines, warned):
    """4.8.3 read these files: it compared the rows with the first line."""
    reader, values, error = _csv_import(tmp_path / "csv", "node_p.csv", "\n".join(lines) + "\n")
    assert _as_dict(values[("node", "n1", "annual_flow", "Base")]) == {"p1": 150.0}
    assert _as_dict(values[("node", "n1", "peak_inflow", "Base")]) == {"p1": 200.0}
    assert ("node_p.csv, line 3: more cells than the heading row" in capsys.readouterr().err) == warned
    assert (reader.error_count, reader.warning_count, error) == (0, 1 + ("my note" in lines[2] and warned), "")


def test_a_quotation_mark_that_is_not_closed_refuses_the_file(tmp_path, capsys):
    """The rest of the file would be one cell and its rows lost.  A mark inside a name (24" pipe) is a part of it."""
    rows = "Base,n1,p1,150,,,\nBase,{},p1,250,,,\nBase,n3,p1,350,,,\n"
    reader, values, _error = _csv_import(tmp_path / "open", "node_p.csv", _NODE_P + rows.format('"n2'))
    assert "node_p.csv, line 5: unexpected end of data. A quotation mark that is not closed is the likely cause" in capsys.readouterr().out
    assert reader.error_count == 1 and not [key for key in values if key[0] == "node"]
    reader, values, error = _csv_import(tmp_path / "inside", "node_p.csv", _NODE_P + rows.format('24" pipe'))
    assert _as_dict(values[("node", '24" pipe', "annual_flow", "Base")]) == {"p1": 250.0}
    assert _as_dict(values[("node", "n3", "annual_flow", "Base")]) == {"p1": 350.0} and error == ""


def test_many_columns_with_texts_are_named_in_one_warning(tmp_path, capsys):
    """A row of units below the names of 40 profiles; a cell with a blank only is an empty cell."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    ws = wb.create_sheet("profile_t")
    for row in ([None, "alternative"] + ["Base"] * 40, ["time", "profile"] + [f"P{i}" for i in range(40)], [None, None] + ["MW"] * 40,
                ["t1", None] + [0.5] * 40, ["t2", None] + [" "] * 40):
        ws.append(row)
    wb.save(tmp_path / "units.xlsx")
    reader = _import(tmp_path / "units.xlsx", tmp_path / "units.sqlite")
    printed = capsys.readouterr().err
    assert "Sheet 'profile_t', column 'Base, P0': 'MW' in row 3: not a number" in printed
    assert "Sheet 'profile_t': cells that are not numbers are left out in 35 more column(s) too: 'Base, P5', " in printed
    assert (reader.error_count, reader.warning_count) == (0, 6)
    assert _as_dict(_values(tmp_path / "units.sqlite")[("profile", "P39", "profile", "Base")]) == {"t1": 0.5}
