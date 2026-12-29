"""The Excel export with ``--omit-empty-sheets``, and the navigate sheet, which lists the sheets of the workbook without gaps.

A sheet is left out when the writer wrote no data row on it.  A row that only names an entity is a data row: the entity
is part of the model.  The expected sheets are worked out by hand from the model below and that rule.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import openpyxl
import pytest
from openpyxl.worksheet.worksheet import Worksheet

from flextool.cli import cmd_export_to_tabular
from flextool.export_to_tabular.excel_writer import write_navigate_sheet
from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.export_to_tabular.sheet_config import SheetSpec, UnexportableValueError, load_settings
from flextool.process_inputs import detect_excel_format, workbook_metadata_rows
from flextool.process_inputs.cell_workbook import open_cell_workbook
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import BEHAVIOUR_CHANGE_MARKER_PREFIX
from flextool.update_flextool.extensions import METADATA_PREFIX

from tests.db_utils import FIXTURES, b64, b64_map, db_of_workbook, new_db, plain, stored_values

# The module: the package has the function of the same name.
module = importlib.import_module("flextool.export_to_tabular.export_to_excel")

ENTITIES = [
    ("model", "m"), ("solve", "s"), ("timeline", "tl"), ("timeset", "ts"), ("node", "n1", "A node"), ("node", "n2"),
    ("unit", "u"), ("profile", "pr"), ("group", "g"), ("unit__outputNode", ("u", "n1")),
]
VALUES = [
    ("model", "m", "solves", b64(["s"]), "base"),
    ("solve", "s", "solve_mode", "single_solve", "base"),
    ("solve", "s", "period_timeset", b64_map({"p1": "ts"}), "base"),
    ("timeline", "tl", "timestep_duration", b64_map({"t1": 1.0, "t2": 1.0}, "timestep"), "base"),
    ("timeset", "ts", "timeline", "tl", "base"),
    ("timeset", "ts", "timeset_duration", b64_map({"t1": 2.0}, "duration"), "base"),
    ("node", "n1", "penalty_up", 500.0, "base"),
    ("profile", "pr", "profile", b64_map({"t1": 0.5, "t2": 0.7}, "time"), "base"),
]
ACTIVITY = [("node", "n1", "base", True), ("unit", "u", "off", False)]
SCENARIOS = {"scenarios": [("all", True, "Every part"), ("empty", True, "")],
             "scenario_alternatives": [("all", "base", "off"), ("all", "off", None)]}
#: The sheets with a value: model_solve_sequence, solve (solve_mode), solve_period (period_timeset), timeline, timeset_c
#: (timeline), timeset_t (timeset_duration), node_c (penalty_up) and profile_t.  Those with rows that only name an entity
#: (the sheet with the entity existence column of a class has a row for each of its entities): model (m), rolling_parameters
#: (s), unit_c (u), unit_node_c (u, n1), profile_c (pr) and group_c (g).
#: Not there: the sheets of storages, connections, commodities, reserves and constraints (no entity), group_node and the
#: other links, node_p, node_t and node_s_... (penalty_up has only a constant), solve_fixes, solve_s_stochastic_branches,
#: profile_s and timeset_s (no value, and such sheets have no row for an entity without one), ...
KEPT = {
    "navigate", "scenario", "alternative", "model", "model_solve_sequence", "solve", "solve_period",
    "rolling_parameters", "timeline", "timeset_c", "timeset_t", "node_c", "unit_c", "unit_node_c", "profile_c",
    "profile_t", "group_c",
}


def _model(path: Path, values: list = VALUES, entities: list = ENTITIES) -> str:
    return new_db(path, alternatives=["base", "off"], entities=entities, parameter_values=values,
                  entity_alternatives=ACTIVITY, **SCENARIOS)


def _export(url: str, xlsx: Path, **options) -> list[str]:
    """Export and return the names of the sheets."""
    export_to_excel(url, str(xlsx), verbose=False, **options)
    book = openpyxl.load_workbook(xlsx, read_only=True)
    try:
        return book.sheetnames
    finally:
        book.close()


@pytest.fixture(scope="module")
def url(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _model(tmp_path_factory.mktemp("omit") / "model.sqlite")


@pytest.mark.parametrize("include_advanced", [False, True])
def test_a_sheet_stays_when_it_has_a_data_row(url: str, tmp_path: Path, include_advanced: bool) -> None:
    """The empty advanced sheets (model_periods_available, solve_period_period) go too, also when asked for."""
    sheets = _export(url, tmp_path / "book.xlsx", omit_empty_sheets=True, include_advanced=include_advanced)
    assert set(sheets) == KEPT and len(sheets) == len(KEPT)
    assert sheets[0] == "navigate"


def test_the_command_has_the_flag(url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    out = tmp_path / "book.xlsx"
    monkeypatch.setattr(sys, "argv", ["cmd_export_to_tabular", url, str(out), "--omit-empty-sheets"])
    cmd_export_to_tabular.main()
    assert "Total sheets: 17\n" in capsys.readouterr().out  # those of KEPT
    book = openpyxl.load_workbook(out, read_only=True)
    try:
        assert set(book.sheetnames) == KEPT
    finally:
        book.close()


def test_transposed_sheets_and_markers(tmp_path: Path) -> None:
    """An empty transposed sheet has no usual header row, and an array sheet has its numbered rows without any data; both
    count as empty.  With values they stay: the weights of representative periods on timeset_s, an array on
    model_periods_available, which is an advanced sheet.  The marker of a null value is data too: it is what keeps
    solve_fixes and the transposed solve_s_stochastic_branches."""
    values = [row for row in VALUES if row[:3] not in (("model", "m", "solves"), ("profile", "pr", "profile"))]
    without = _export(_model(tmp_path / "without.sqlite", values), tmp_path / "without.xlsx", omit_empty_sheets=True)
    assert set(without) == KEPT - {"model_solve_sequence", "profile_t"}
    more = [*values, ("model", "m", "periods_available", b64(["p1"]), "base"),
            ("timeset", "ts", "representative_period_weights", b64({"index_type": "str", "index_name": "period", "data": [
                ["b1", {"type": "map", "index_type": "str", "index_name": "period", "data": [["b1", 1.0]]}]]}), "base"),
            ("solve", "s", "fixes", b64(None), "base"), ("solve", "s", "stochastic_branches", b64(None), "base")]
    url = _model(tmp_path / "more.sqlite", more)
    sheets = _export(url, tmp_path / "more.xlsx", omit_empty_sheets=True)
    assert set(sheets) - set(without) == {"model_periods_available", "timeset_s", "solve_fixes",
                                          "solve_s_stochastic_branches"}
    back = stored_values(db_of_workbook(tmp_path / "more.xlsx", tmp_path / "back.sqlite"))
    assert back["solve", ("s",), "fixes", "base"] is back["solve", ("s",), "stochastic_branches", "base"] is None
    assert plain(back["model", ("m",), "periods_available", "base"]) == ("array", ("p1",))
    assert {key: plain(v) for key, v in back.items()} == {key: plain(v) for key, v in stored_values(url).items()}


def test_link_sheets_stay_with_their_entities(tmp_path: Path) -> None:
    """A storage linked to a node, neither with a value: storage_c and storage_node name them."""
    more = [*ENTITIES, ("storage", "st"), ("storage__node", ("st", "n2"))]
    sheets = _export(_model(tmp_path / "link.sqlite", entities=more), tmp_path / "link.xlsx", omit_empty_sheets=True)
    assert set(sheets) - KEPT == {"storage_c", "storage_node"} and KEPT < set(sheets)


def test_the_sheets_of_a_selected_group_in_the_settings_stay(url: str, tmp_path: Path, monkeypatch) -> None:
    """The shipped setting is empty.  Here storage_c belongs to the group basics: it stays, empty, when that group is
    exported, and goes when it is not."""
    settings = load_settings()
    assert not settings["always_include_with_groups"]
    monkeypatch.setattr(module, "load_settings",
                        lambda: {**settings, "always_include_with_groups": {"basics": ["storage_c", "storage_node"]}})
    with_basics = _export(url, tmp_path / "a.xlsx", omit_empty_sheets=True, include_groups=["basics", "solve_basics", "model",
                                                                                          "timeline"])
    assert {"storage_c", "storage_node", "node_c"} <= set(with_basics) and "storage_p" not in with_basics
    others = ["solve_basics", "timeline"]
    values = [row for row in VALUES if row[0] in ("solve", "timeline", "timeset")]
    without = _export(_model(tmp_path / "b.sqlite", values), tmp_path / "b.xlsx", omit_empty_sheets=True,
                      include_groups=others)
    assert not {"storage_c", "storage_node"} & set(without) and "solve_period" in without


def test_a_dropped_sheet_with_a_value_stops_the_export(url: str, tmp_path: Path, monkeypatch) -> None:
    """The check of the export reads only the sheets that stay.  A writer that wrongly says that its sheet is empty: the
    value on it is named and no workbook is written."""
    write = module.write_timeseries_sheet_v2
    monkeypatch.setattr(module, "write_timeseries_sheet_v2", lambda *args: write(*args) and False)
    with pytest.raises(UnexportableValueError, match="profile pr profile in alternative base"):
        export_to_excel(url, str(tmp_path / "book.xlsx"), omit_empty_sheets=True, verbose=False)
    assert not (tmp_path / "book.xlsx").exists()


def test_only_the_flag_leaves_sheets_out(url: str, tmp_path: Path) -> None:
    """Without the flag every sheet is there (the schema has more than 100, node_p and storage_c among them), and the
    navigate sheet has no row of an export flag; each flag used has one."""
    full = _export(url, tmp_path / "full.xlsx")
    assert len(full) > 100 and KEPT | {"node_p", "node_t", "storage_c", "connection_node"} < set(full)
    assert _flags(tmp_path / "full.xlsx") == []
    for options in ({"omit_empty_sheets": True}, {"omit_empty_columns": True},
                    {"omit_empty_sheets": True, "omit_empty_columns": True}):
        _export(url, tmp_path / "book.xlsx", **options)
        assert _flags(tmp_path / "book.xlsx") == sorted(f"flextool_export:{name}" for name in options)
        info = detect_excel_format(tmp_path / "book.xlsx")
        assert set(info.export_flags) == set(options) and len(info.export_flags) == len(options)
        assert info.version == FLEXTOOL_DB_VERSION
    assert detect_excel_format(tmp_path / "full.xlsx").export_flags == ()


def _flags(xlsx: Path) -> list[str]:
    wb = open_cell_workbook(xlsx)
    try:
        return [name for name, _value in workbook_metadata_rows(wb, "flextool_export:")]
    finally:
        wb.close()


# == the way back ======================================================================================================


def _content(url: str) -> dict:
    with open_database_mapping(url) as db:
        return {
            "entities": {(e["entity_class_name"], tuple(e["entity_byname"])): e["description"] or ""
                         for e in db.get_items("entity")},
            "activity": {(a["entity_class_name"], tuple(a["entity_byname"]), a["alternative_name"]): a["active"]
                         for a in db.get_items("entity_alternative")},
            "alternatives": {a["name"]: a["description"] or "" for a in db.get_items("alternative")},
            "scenarios": {s["name"]: s["description"] or "" for s in db.get_items("scenario")},
            "chains": {(s["scenario_name"], s["alternative_name"]): s["rank"] for s in db.get_items("scenario_alternative")},
            "metadata": sorted((m["name"], m["value"]) for m in db.get_items("metadata")),
            "values": {key: plain(value) for key, value in stored_values(url).items()},
        }


@pytest.mark.parametrize("options", [{"omit_empty_sheets": True}, {"omit_empty_sheets": True, "omit_empty_columns": True}],
                         ids=["sheets", "sheets and columns"])
@pytest.mark.parametrize("source", [None, "h2_trade_parity.json"], ids=["small model", "h2_trade_parity"])
def test_the_short_workbook_imports_as_the_full_one(tmp_path: Path, source: str | None, options: dict) -> None:
    """The same entities, descriptions, activity, values, alternatives and scenarios.  The export flags describe the
    workbook: they are not in the metadata of the imported database."""
    url = _model(tmp_path / "a.sqlite") if source is None else new_db(tmp_path / "a.sqlite", FIXTURES / source)
    full = _export(url, tmp_path / "full.xlsx")
    short = _export(url, tmp_path / "short.xlsx", **options)
    assert len(short) < len(full) / 2
    back = _content(db_of_workbook(tmp_path / "short.xlsx", tmp_path / "short.sqlite"))
    assert back == _content(db_of_workbook(tmp_path / "full.xlsx", tmp_path / "full.sqlite"))
    assert not [name for name, _value in back["metadata"] if name.startswith("flextool_export")]
    if source is None:
        assert back["values"]["node", ("n1",), "penalty_up", "base"] == 500.0
        assert back["entities"]["node", ("n1",)] == "A node" and ("node", ("n2",)) in back["entities"]
        assert back["activity"] == {("node", ("n1",), "base"): True, ("unit", ("u",), "off"): False}
        assert back["scenarios"] == {"all": "Every part", "empty": ""}
        assert back["alternatives"].keys() == {"base", "off"}


# == the navigate sheet ================================================================================================


def _links(ws: Worksheet) -> dict[int, list[str]]:
    """The links in columns A to D by row; each leads to the sheet it names."""
    rows: dict[int, list[str]] = {}
    for row in ws.iter_rows(min_row=2, max_col=4):
        for cell in row:
            if cell.hyperlink is not None:
                assert (cell.hyperlink.target or cell.hyperlink.ref) == f"#{cell.value}!A1"  # ref: not yet saved
                rows.setdefault(cell.row, []).append(cell.value)
    return rows


@pytest.mark.parametrize("omit", [False, True])
def test_the_navigate_sheet_names_exactly_the_sheets(url: str, tmp_path: Path, omit: bool) -> None:
    sheets = _export(url, tmp_path / "book.xlsx", omit_empty_sheets=omit)
    book = openpyxl.load_workbook(tmp_path / "book.xlsx")
    try:
        names = [name for row in _links(book["navigate"]).values() for name in row]
        assert sorted(names) == sorted(set(sheets) - {"navigate"})
    finally:
        book.close()


def test_the_navigate_sheet_has_no_gaps(url: str, tmp_path: Path) -> None:
    """The rows of the settings that keep a sheet, in their order, and one blank row between the groups; the columns
    stay: profile_t is in the third."""
    _export(url, tmp_path / "book.xlsx", omit_empty_sheets=True)
    book = openpyxl.load_workbook(tmp_path / "book.xlsx")
    try:
        ws = book["navigate"]
        rows = [[ws.cell(row=r, column=c).value for c in (1, 2, 3, 4)] for r in range(1, 22)]
        assert rows == [
            ["Constants", "Periodic", "Timeseries", "Stochastic"],
            ["scenario", None, None, None],
            ["alternative", None, None, None],
            ["model", None, None, None],
            ["model_solve_sequence", None, None, None],
            ["solve", "solve_period", None, None],
            ["rolling_parameters", None, None, None],
            [None] * 4,
            ["timeline", None, None, None],
            ["timeset_c", "timeset_t", None, None],
            [None] * 4,
            ["node_c", None, None, None],
            ["unit_c", None, None, None],
            ["unit_node_c", None, None, None],
            [None] * 4,
            ["profile_c", None, "profile_t", None],
            [None] * 4,
            ["group_c", None, None, None],
            [None] * 4, [None] * 4, [None] * 4,
        ]
        # A blank row has no colour of a group either, a row of a group has it in all four columns.
        assert [ws.cell(row=r, column=1).fill.fill_type for r in (7, 8, 9)] == ["solid", None, "solid"]
        assert ws.cell(row=16, column=4).fill.fill_type == "solid"
    finally:
        book.close()


def test_the_mappings_table_stays_clear_of_the_metadata_rows(tmp_path: Path) -> None:
    """Two links and 12 metadata rows: the version stays in F15 / G15, the rows are F16 to F27, and the table, which has
    texts in columns A to F, starts at row 29, below a blank row.  The import finds all of them."""
    rows = [*((f"{BEHAVIOUR_CHANGE_MARKER_PREFIX}v{i}", str(i)) for i in range(70, 78)),
            (f"{METADATA_PREFIX}reserves", "x"), (f"{METADATA_PREFIX}user_constraints", "y"),
            ("flextool_export:omit_empty_sheets", "yes"), ("flextool_export:omit_empty_columns", "yes")]
    unit_node = SheetSpec("unit_node_c", "constant", ["unit__inputNode", "unit__outputNode"], ["unit", "node"],
                          direction_column="input_output",
                          direction_map={"unit__inputNode": "input", "unit__outputNode": "output"})
    specs = [SheetSpec("navigate", "navigate", [], []), SheetSpec("node_c", "constant", ["node"], ["node"]), unit_node]
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = "navigate"
    write_navigate_sheet(ws, specs, load_settings()["navigate_groups"], version=90, metadata_rows=rows)
    assert _links(ws) == {2: ["node_c"], 3: ["unit_node_c"]}
    assert (ws["F15"].value, ws["G15"].value) == ("FlexTool DB version:", 90)
    assert [(ws.cell(row=r, column=6).value, ws.cell(row=r, column=7).value) for r in range(16, 28)] == rows
    assert [c.value for c in ws[28]] == [None] * 7
    assert ws["A29"].value == "Sheet mappings" and ws["F29"].value == "Orientation"
    assert [[c.value for c in ws[r]][:4] for r in (30, 31)] == [
        ["unit_node_c", "unit__inputNode", "input_output", "input"],
        ["unit_node_c", "unit__outputNode", "input_output", "output"]]
    book.save(tmp_path / "book.xlsx")

    info = detect_excel_format(tmp_path / "book.xlsx")
    assert info.version == 90
    assert info.extensions == {"reserves", "user_constraints"}
    assert info.export_flags == ("omit_empty_sheets", "omit_empty_columns")
    wb = open_cell_workbook(tmp_path / "book.xlsx")
    try:
        assert workbook_metadata_rows(wb, BEHAVIOUR_CHANGE_MARKER_PREFIX) == rows[:8]
    finally:
        wb.close()
