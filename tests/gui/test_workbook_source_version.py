"""The data version of a workbook input source in the window: the row shows it in parentheses when it is not this
FlexTool's, the tooltip says what to do, right-click offers "Update to current version…" for an older ``.xlsx`` in
the project, and Properties lists the file's data version and extensions.

Tk-free.  Fixtures by hand: a workbook is a ``navigate`` sheet with ``FlexTool DB version:`` in F15 and the version in
G15 (``NAVIGATE_VERSION_CELL``), its extension rows ``flextool_extension:<name>`` below it in F/G, and a ``scenario``
sheet with ``base`` in B2.  Expected values:

* ``old.xlsx`` at version 80 → ``data_version`` 80, mark `` (v80)``; ``new.xlsx`` at this FlexTool's version → mark
  ``""``; a database source → ``data_version`` ``None``;
* a second refresh opens no workbook again; a workbook written since is read again;
* Update is offered only for an internal ``.xlsx``, older, not open for editing: not for an ``.ods``, an external
  reference, a current or a newer one;
* the tooltip of a newer workbook says to update FlexTool, of an older ``.xlsx`` names Update, of an older ``.ods``
  names Convert;
* Properties of ``new.xlsx`` listing reserves: format "FlexTool workbook", data version "<current> (current)",
  extensions "Reserves", one scenario; of ``old.xlsx`` (version 80, before the list at 88): every extension; of a
  database with reserves: "Reserves", not frozen; the Add dialog offers Update Excel for an ``.xlsx`` only.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest

from flextool._resources import package_data_path
from flextool.gui.data_models import InputSourceInfo
from flextool.gui.dialogs import add_dialog, message_box
from flextool.gui.dialogs.source_properties_dialog import source_properties
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.main_window._source_tree import old_workbook_tip, updatable_workbook
from flextool.gui.settings_io import load_project_settings
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.initialize_database import initialize_database

import flextool.process_inputs as process_inputs


def _workbook(path: Path, version: int, extensions: tuple[str, ...] = ()) -> Path:
    wb = openpyxl.Workbook()
    nav = wb.active
    nav.title = "navigate"
    nav.cell(row=15, column=6, value="FlexTool DB version:")
    nav.cell(row=15, column=7, value=version)
    for i, name in enumerate(extensions):
        nav.cell(row=16 + i, column=6, value=f"flextool_extension:{name}")
        nav.cell(row=16 + i, column=7, value="88")
    scenario = wb.create_sheet("scenario")
    scenario["A2"] = "scenario"
    scenario["B2"] = "base"
    wb.save(path)
    wb.close()
    return path


def _manager(tmp_path: Path) -> InputSourceManager:
    (tmp_path / "input_sources").mkdir(exist_ok=True)
    (tmp_path / "output_parquet").mkdir(exist_ok=True)
    return InputSourceManager(tmp_path, load_project_settings(tmp_path))


def _by_name(sources: list[InputSourceInfo]) -> dict[str, InputSourceInfo]:
    return {s.name: s for s in sources}


def test_the_row_shows_an_old_version(tmp_path: Path) -> None:
    mgr = _manager(tmp_path)
    _workbook(tmp_path / "input_sources" / "old.xlsx", 80)
    _workbook(tmp_path / "input_sources" / "new.xlsx", FLEXTOOL_DB_VERSION)
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")),
                        str(tmp_path / "input_sources" / "db.sqlite"))

    sources = _by_name(mgr.refresh())

    assert (sources["old.xlsx"].data_version, sources["old.xlsx"].version_mark) == (80, " (v80)")
    assert (sources["new.xlsx"].data_version, sources["new.xlsx"].version_mark) == (FLEXTOOL_DB_VERSION, "")
    assert (sources["db.sqlite"].data_version, sources["db.sqlite"].version_mark) == (None, "")


def test_a_refresh_reads_only_changed_workbooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    mgr = _manager(tmp_path)
    old = _workbook(tmp_path / "input_sources" / "old.xlsx", 80)
    mgr.refresh()
    opened: list[str] = []
    detect = process_inputs.detect_excel_format
    monkeypatch.setattr(process_inputs, "detect_excel_format", lambda p: opened.append(Path(p).name) or detect(p))

    mgr.refresh()
    assert opened == []

    _workbook(old, 81)
    st = old.stat()
    os.utime(old, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
    assert _by_name(mgr.refresh())["old.xlsx"].data_version == 81
    assert opened == ["old.xlsx"]


def _source(name: str, version: int | None, *, status: str = "ok", external: str | None = None) -> InputSourceInfo:
    return InputSourceInfo(name=name, file_type=Path(name).suffix.lstrip("."), number=1, status=status,
                           external_rel_path=external, data_version=version)


def test_update_is_offered_for_an_older_xlsx_in_the_project() -> None:
    older = FLEXTOOL_DB_VERSION - 1
    assert updatable_workbook(_source("a.xlsx", older))
    assert not updatable_workbook(_source("a.ods", older))
    assert not updatable_workbook(_source("a.xlsx", older, external="../a.xlsx"))
    assert not updatable_workbook(_source("a.xlsx", older, status="editing"))
    assert not updatable_workbook(_source("a.xlsx", FLEXTOOL_DB_VERSION))
    assert not updatable_workbook(_source("a.xlsx", FLEXTOOL_DB_VERSION + 1))
    assert not updatable_workbook(_source("a.sqlite", None))


def test_the_tooltip_says_what_to_do() -> None:
    older, newer = FLEXTOOL_DB_VERSION - 1, FLEXTOOL_DB_VERSION + 1
    assert "update FlexTool to run it" in old_workbook_tip(_source("a.xlsx", newer))
    assert "Update to current version" in old_workbook_tip(_source("a.xlsx", older))
    assert "Convert" in old_workbook_tip(_source("a.ods", older))
    assert "does not rewrite it" in old_workbook_tip(_source("a.xlsx", older, external="../a.xlsx"))


def _rows(source: InputSourceInfo, mgr: InputSourceManager) -> dict[str, str]:
    return dict(source_properties(source, mgr))


def test_properties_of_workbooks(tmp_path: Path) -> None:
    mgr = _manager(tmp_path)
    _workbook(tmp_path / "input_sources" / "new.xlsx", FLEXTOOL_DB_VERSION, ("reserves",))
    _workbook(tmp_path / "input_sources" / "old.xlsx", 80)
    sources = _by_name(mgr.refresh())

    new = _rows(sources["new.xlsx"], mgr)
    assert new["Location"] == str(tmp_path / "input_sources" / "new.xlsx")
    assert new["Type"] == "Excel workbook"
    assert new["Format"] == "FlexTool workbook"
    assert new["Data version"] == f"{FLEXTOOL_DB_VERSION} (current)"
    assert new["Extensions"] == "Reserves"
    assert new["Scenarios"] == "1"
    assert new["Size"].endswith(("kB", "bytes"))
    assert new["Modified"][:4].isdigit()
    assert "Created" in new

    old = _rows(sources["old.xlsx"], mgr)
    assert old["Data version"] == f"80 (this FlexTool: {FLEXTOOL_DB_VERSION})"
    assert old["Extensions"].startswith("every extension")


def test_properties_of_a_database(tmp_path: Path) -> None:
    mgr = _manager(tmp_path)
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")),
                        str(tmp_path / "input_sources" / "db.sqlite"), extensions=("reserves",))
    rows = _rows(_by_name(mgr.refresh())["db.sqlite"], mgr)

    assert rows["Type"] == "SQLite database"
    assert rows["Data version"] == f"{FLEXTOOL_DB_VERSION} (current)"
    assert rows["Extensions"] == "Reserves"
    assert rows["Frozen"] == "no"


@pytest.mark.parametrize(("name", "labels"), [("a.xlsx", ["Convert to database", "Update Excel", "Cancel"]),
                                              ("a.ods", ["Convert to database", "Cancel"])])
def test_the_add_dialog_updates_only_an_xlsx(monkeypatch: pytest.MonkeyPatch, name: str, labels: list[str]) -> None:
    offered: list[str] = []

    def ask(_parent, _title, *_texts, buttons, **_kw):
        offered.extend(label for label, _value in buttons)

    monkeypatch.setattr(message_box, "ask", ask)
    add_dialog._ask_migration_choice(None, name, 80, FLEXTOOL_DB_VERSION)
    assert offered == labels
