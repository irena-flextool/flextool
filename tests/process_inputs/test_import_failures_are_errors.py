"""An import that cannot read or write part of its input fails with a message naming it (no exit 0 after a warning).

Hand-derived expectations:
- ``tests.json`` holds 11 ``node.penalty_up`` values (battery, csp_heat, desal_heat and eight more nodes, one each).
  Exported, with the header ``penalty_up`` renamed ``penalty_upp`` on the node sheet, the self-describing import
  writes nothing and raises an error with one line for that column (the schema has no such parameter of ``node``; the closest
  is ``penalty_up``): "node has no parameter 'penalty_upp' (did you mean 'penalty_up'?) (11 items)"; the command prints
  it, and ``flextool-read-tabular-input`` leaves its target unchanged.  (What the user is asked: ``test_refused_items.py``.)  The unchanged export imports without a problem.
- A second import of the same workbook with ``purge_first=False`` (``--no-purge``) finds every item already
  there: kept, no problem (``docs/how_to/outputs.md``).
- A sheet ``notes`` with a text cell is no FlexTool sheet (a user's own sheet): the reader leaves it out and prints
  one line naming it, and reads the FlexTool sheets as without it; an empty extra sheet, and one with only the
  export's ``navigate`` link in A1, is left out without a word.  A FlexTool 3.x workbook with such a sheet imports
  with the same one-line note and no warning.
- FlexTool 3.x input: an empty CSV folder, or a workbook without any sheet of the specification, has none of its
  tables (a ``ValueError``, no ``UnboundLocalError``); a ``.ods`` workbook whose changelog is older than the
  importer is refused by the changelog check as a ``.xlsx`` one is; the current-layout ``.ods`` imports the
  values the ``.xlsx`` imports.
- FlexTool 2 import: an entity of a class the schema does not have is listed in the report (it was a DEBUG line).
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import openpyxl
import pytest

from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.input_writer import InputWriteError
from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
from flextool.process_inputs.read_tabular_with_specification import TabularReader
from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db
from flextool.process_inputs.write_to_input_db import (
    IncompleteImport,
    UnsupportedLayoutError,
    write_to_flextool_input_db,
)
from flextool.update_flextool.initialize_database import initialize_database
from tests._support.ods import xlsx_as_ods
from tests.db_utils import new_db
from tests.test_specification_excel_import import _SPEC, _V25_TEMPLATE, _current_layout_workbook, _import, _values

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> Path:
    """``tests.json`` exported to a self-describing workbook."""
    work = tmp_path_factory.mktemp("export")
    src = work / "tests.sqlite"
    new_db(src, FIXTURES / "tests.json")
    xlsx = work / "tests.xlsx"
    export_to_excel(f"sqlite:///{src.as_posix()}", str(xlsx), include_advanced=True, verbose=False)
    return xlsx


@pytest.fixture(scope="module")
def template_db(tmp_path_factory) -> Path:
    db = tmp_path_factory.mktemp("template") / "template.sqlite"
    new_db(db)
    return db


def _renamed_header(exported: Path, path: Path) -> Path:
    """The export with every ``penalty_up`` header cell of the node sheet renamed ``penalty_upp``."""
    wb = openpyxl.load_workbook(exported)
    cells = [cell for cell in (c for row in wb["node_c"].iter_rows() for c in row) if cell.value == "penalty_up"]
    assert cells
    for cell in cells:
        cell.value = "penalty_upp"
    wb.save(path)
    return path


def _write(xlsx: Path, target: Path, *, purge: bool = True) -> None:
    sheets = read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"})
    write_sheet_data_to_db(sheets, f"sqlite:///{target.as_posix()}", purge_first=purge, keep_entities=True)


#: The one line of the misspelled column (the module docstring).
CELL = r"[A-Z]+\d+(?: to [A-Z]+\d+)?"
TYPO_LINE = rf"  - sheet 'node_c', cells ({CELL}(?:, {CELL})*): node has no parameter 'penalty_upp' \(did you mean 'penalty_up'\?\) \(11 items\)"


def test_a_renamed_parameter_header_fails_the_import_with_one_line_for_the_column(exported, template_db, tmp_path):
    typo = _renamed_header(exported, tmp_path / "typo.xlsx")
    target = tmp_path / "typo.sqlite"
    shutil.copyfile(template_db, target)
    with pytest.raises(InputWriteError) as raised:
        _write(typo, target)
    (line,) = [line for line in str(raised.value).splitlines() if line.startswith("  - ")]
    found = re.fullmatch(TYPO_LINE, line)
    assert found
    named = set()
    for first, _, last in (cells.partition(" to ") for cells in found[1].split(", ")):
        column, row = re.fullmatch(r"([A-Z]+)(\d+)", first).groups()
        named |= {f"{column}{at}" for at in range(int(row), int((last or first).removeprefix(column)) + 1)}
    sheet = openpyxl.load_workbook(typo)["node_c"]
    header = next(cell for row in sheet.iter_rows() for cell in row if cell.value == "penalty_upp")
    assert named == {cell.coordinate for cell in sheet[header.column_letter][header.row:] if cell.value is not None}
    assert str(raised.value).startswith("The database refuses 11 items of the workbook:")
    assert target.read_bytes() == template_db.read_bytes()


def test_the_unchanged_export_imports_and_reimports_without_a_problem(exported, template_db, tmp_path):
    target = tmp_path / "ok.sqlite"
    shutil.copyfile(template_db, target)
    _write(exported, target)
    _write(exported, target, purge=False)      # everything is there: kept


def test_the_command_exits_with_the_list(exported, template_db, tmp_path, monkeypatch, capsys):
    from flextool.cli import cmd_read_self_describing_tabular_input

    typo = _renamed_header(exported, tmp_path / "typo.xlsx")
    target = tmp_path / "typo.sqlite"
    shutil.copyfile(template_db, target)
    monkeypatch.setattr(sys, "argv", ["import", str(typo), f"sqlite:///{target.as_posix()}", "--keep-entities"])
    with pytest.raises(SystemExit) as exited:
        cmd_read_self_describing_tabular_input.main()
    assert exited.value.code == 3
    assert re.search(TYPO_LINE, capsys.readouterr().err)


def test_the_workbook_import_leaves_the_target_unchanged(exported, tmp_path, monkeypatch, capsys):
    from flextool.cli import cmd_read_tabular_input

    typo = _renamed_header(exported, tmp_path / "typo.xlsx")
    target = tmp_path / "target.sqlite"
    new_db(target)
    before = target.read_bytes()
    monkeypatch.setattr(sys, "argv", ["flextool-read-tabular-input", f"sqlite:///{target.as_posix()}",
                                      "--tabular-file-path", str(typo)])
    with pytest.raises(SystemExit) as exited:
        cmd_read_tabular_input.main()
    assert exited.value.code == 3
    assert capsys.readouterr().err == "target.sqlite was not changed.\n"
    assert target.read_bytes() == before


def test_a_sheet_of_your_own_is_left_out_with_a_note(exported, tmp_path, capsys):
    plain = read_self_describing_excel(str(exported), skip_sheets={"navigate", "version"})
    capsys.readouterr()
    wb = openpyxl.load_workbook(exported)
    wb.create_sheet("notes")["B3"] = "checked by Ann"
    wb.create_sheet("calc")["C2"] = 42
    wb.create_sheet("empty")
    wb.create_sheet("navigate_only")["A1"] = "navigate"   # an export's sheet whose extension is not installed
    wb.save(tmp_path / "notes.xlsx")
    sheets = read_self_describing_excel(str(tmp_path / "notes.xlsx"), skip_sheets={"navigate", "version"})
    printed = capsys.readouterr().out
    assert [line for line in printed.splitlines() if line.startswith("Note:")] == [
        "Note: the sheet(s) 'notes', 'calc' are not FlexTool sheets and were not imported (an extra sheet of your "
        "own is fine; if one is a FlexTool sheet, check its definition rows)."]
    assert [(s.sheet_name, s.records) for s in sheets] == [(s.sheet_name, s.records) for s in plain]


def _v25_db(path: Path) -> str:
    initialize_database(str(_V25_TEMPLATE), str(path))
    return f"sqlite:///{path.as_posix()}"


def test_an_empty_csv_folder_is_an_error(tmp_path):
    (tmp_path / "csv").mkdir()
    url = _v25_db(tmp_path / "db.sqlite")
    with pytest.raises(ValueError, match="has none of the tables of a FlexTool 3.x input"):
        write_to_flextool_input_db(str(tmp_path / "csv"), TabularReader(str(_SPEC)), url, "csv")


def test_a_workbook_without_specification_sheets_is_an_error(tmp_path):
    wb = openpyxl.Workbook()
    wb.active.title = "other"
    wb.save(tmp_path / "other.xlsx")
    url = _v25_db(tmp_path / "db.sqlite")
    with pytest.raises(ValueError, match="has none of the tables of a FlexTool 3.x input"):
        write_to_flextool_input_db(str(tmp_path / "other.xlsx"), TabularReader(str(_SPEC)), url, "excel")


def test_an_ods_workbook_imports_as_the_xlsx_does(tmp_path):
    xlsx = _current_layout_workbook(tmp_path / "current.xlsx")
    _import(xlsx, tmp_path / "xlsx.sqlite")
    _import(xlsx_as_ods(xlsx, tmp_path / "current.ods"), tmp_path / "ods.sqlite")
    assert _values(tmp_path / "ods.sqlite") == _values(tmp_path / "xlsx.sqlite")


def test_a_sheet_of_your_own_in_a_specification_workbook_is_a_note(tmp_path, capsys):
    xlsx = _current_layout_workbook(tmp_path / "plain.xlsx")
    plain = _import(xlsx, tmp_path / "plain.sqlite")
    wb = openpyxl.load_workbook(xlsx)
    calc = wb.create_sheet("my calc")
    calc["A1"], calc["B2"] = "sum of the year", 42.5
    wb.create_sheet("blank")
    wb.save(tmp_path / "calc.xlsx")
    capsys.readouterr()
    reader = _import(tmp_path / "calc.xlsx", tmp_path / "calc.sqlite")
    printed = capsys.readouterr()
    assert [line for line in printed.out.splitlines() if line.startswith("Note:")] == [
        "Note: the sheet(s) 'my calc' are not FlexTool sheets and were not imported (an extra sheet of your own is "
        "fine; if one is a FlexTool sheet, check its definition rows)."]
    assert reader.warning_count == plain.warning_count and "my calc" not in printed.err
    assert _values(tmp_path / "calc.sqlite") == _values(tmp_path / "plain.sqlite")


@pytest.mark.parametrize("suffix", [".xlsx", ".ods"])
def test_an_old_changelog_is_refused_in_either_format(tmp_path, suffix):
    xlsx = _current_layout_workbook(tmp_path / "old.xlsx")
    wb = openpyxl.load_workbook(xlsx)
    ws = wb.create_sheet("version")
    ws.append(["FlexTool input template"])
    ws.append([])
    ws.append(["Version number", "Date", "Author", "Description"])
    ws.append([10, None, None, "a layout before the importer's oldest (12)"])
    wb.save(xlsx)
    source = xlsx if suffix == ".xlsx" else xlsx_as_ods(xlsx, tmp_path / "old.ods")
    url = _v25_db(tmp_path / "db.sqlite")
    with pytest.raises(UnsupportedLayoutError, match="the input layout of v10"):
        write_to_flextool_input_db(str(source), TabularReader(str(_SPEC)), url, "excel")


def test_a_refused_ft2_entity_is_reported(tmp_path):
    from flextool.process_inputs.write_old_flextool_to_db._helpers import _add_entity
    from flextool.process_inputs.write_old_flextool_to_db._report import ImportStrictError, _Counters
    from flextool.update_flextool.db_handle import open_database_mapping

    url = _v25_db(tmp_path / "db.sqlite")
    with open_database_mapping(url) as db:
        if not db.get_item("alternative", name="Base"):
            db.add_alternative(name="Base")
        counters = _Counters()
        _add_entity(db, "no_such_class", "x", "Base", counters, set(), set())
        _add_entity(db, "node", "n1", "Base", counters, set(), set())
        _add_entity(db, "node", "n1", "Base", counters, set(), set())   # already there: used as it is
        assert [line.split(":")[0] for line in counters.failed] == [
            "no_such_class x", "activity of no_such_class x [Base]"]
        assert counters.entities == 1
        with pytest.raises(ImportStrictError, match="Could not add no_such_class y"):
            _add_entity(db, "no_such_class", "y", "Base", _Counters(strict=True), set(), set())


def test_a_table_that_cannot_be_read_is_an_error_not_a_missing_table(tmp_path):
    folder = tmp_path / "csv"
    folder.mkdir()
    (folder / "node_c.csv").write_bytes(b"\xff\xfe\x00not,a\x00csv\xff")   # there, but not text
    url = _v25_db(tmp_path / "db.sqlite")
    with pytest.raises(IncompleteImport, match=r"Import finished with 1 error"):
        write_to_flextool_input_db(str(folder), TabularReader(str(_SPEC)), url, "csv")


def test_an_empty_version_sheet_has_no_changelog(tmp_path):
    from flextool.process_inputs import read_specification_changelog_version

    wb = openpyxl.Workbook()
    wb.active.title = "version"
    wb.save(tmp_path / "empty_version.xlsx")
    assert read_specification_changelog_version(tmp_path / "empty_version.xlsx") is None
