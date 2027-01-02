"""``flextool.source_kinds``: what each kind of input source can do, and that the window, the file dialogs and the
project package take a kind from there."""
from __future__ import annotations

from pathlib import Path

import pytest

from flextool import project_paths, source_kinds
from flextool.gui.data_models import InputSourceInfo, ProjectSettings, ScenarioInfo
from flextool.gui.input_sources import InputSourceManager
from flextool.project_package import _common
from flextool.source_kinds import NODAL, ODS, OTHER, SERVER, SQLITE, XLSM, XLSX, SourceKind, is_nodal_file, kind_named, kind_of


@pytest.mark.parametrize("name, kind", [
    ("a.xlsx", XLSX), ("A.XLSX", XLSX), ("a.ods", ODS), ("a.sqlite", SQLITE), ("dir.xlsx/a.Sqlite", SQLITE),
    ("a.duckdb", NODAL), ("a.xlsm", XLSM), ("a.xls", OTHER), ("a.sqlite.bak", OTHER), ("a.txt", OTHER), ("sqlite", OTHER), ("", OTHER)])
def test_the_suffix_in_any_case_gives_the_kind(name, kind):
    assert kind_of(name) is kind
    assert kind_of(Path(name)) is kind


def test_a_kind_is_found_by_its_name():
    assert [kind_named(name) for name in ("xlsx", "ods", "sqlite", "", "xls")] == [XLSX, ODS, SQLITE, OTHER, OTHER]


#: By hand from the window's rules: only an .xlsx is rewritten (FlexTool writes no .ods), only a database is upgraded,
#: frozen and extended, a workbook runs from its conversion.
CAN = {
    XLSX: {"listed", "workbook", "converted_to_run", "converts_to", "rewritten", "editor"},
    ODS: {"listed", "workbook", "converted_to_run", "converts_to", "editor"},
    SQLITE: {"listed", "spine_database", "converts_to", "upgraded", "frozen", "extended", "editor"},
    XLSM: {"workbook"},
    NODAL: {"listed", "converts_to", "only_read"},
    SERVER: set(),
    OTHER: set(),
}


@pytest.mark.parametrize("kind", CAN, ids=lambda kind: kind.name)
def test_what_each_kind_can_do(kind):
    words = {"name", "suffixes", "title", "group"}
    assert {field for field, value in vars(kind).items() if value and field not in words} == CAN[kind]


def test_a_nodal_db_file_is_told_by_its_content(tmp_path):
    """Bytes 8 to 11 of a DuckDB file are ``DUCK``; the name says nothing."""
    for name, content in {"a.sqlite": b"12345678DUCK\x40", "b.duckdb": b"SQLite format 3\0", "c.duckdb": b""}.items():
        (tmp_path / name).write_bytes(content)
    assert [is_nodal_file(tmp_path / name) for name in ("a.sqlite", "b.duckdb", "c.duckdb", "gone.duckdb", ".")] == [
        True, False, False, False, False]


def test_a_workbook_becomes_a_database_and_a_database_a_workbook():
    assert (XLSX.converts_to, ODS.converts_to, SQLITE.converts_to) == ("database", "database", "workbook")
    assert (XLSX.editor, ODS.editor, SQLITE.editor) == ("system", "system", "database editor")


def test_the_filters_of_the_file_dialogs():
    assert source_kinds.source_filetypes() == [
        ("FlexTool inputs", "*.xlsx *.ods *.sqlite *.duckdb"), ("Excel files", "*.xlsx *.ods"),
        ("SQLite databases", "*.sqlite"), ("nodal-db files", "*.duckdb"), ("All files", "*")]
    assert source_kinds.patterns([XLSM, XLSX]) == "*.xlsm *.xlsx"


def test_the_suffixes_in_a_sentence():
    assert source_kinds.suffixes_text(source_kinds.listed_kinds()) == ".xlsx, .ods, .sqlite and .duckdb"
    assert source_kinds.suffixes_text([SQLITE]) == ".sqlite"


def test_a_workbook_is_read_from_its_conversion_and_every_other_file_itself(tmp_path):
    folder = tmp_path / "input_sources"
    assert project_paths.run_database(tmp_path, folder / "a.ods", ODS) == tmp_path / "intermediate" / "a.sqlite"
    assert project_paths.run_database(tmp_path, folder / "a.sqlite", SQLITE) == folder / "a.sqlite"
    assert project_paths.run_database(tmp_path, folder / "a.txt", OTHER) == folder / "a.txt"


def test_a_scenario_has_the_kind_of_its_source(tmp_path):
    assert ScenarioInfo("base", 1, "a.ods", tmp_path / "a.ods").kind is ODS
    assert ScenarioInfo("base", 1, "a.ods", tmp_path / "a.ods", kind=XLSX).kind is XLSX
    manager = InputSourceManager(tmp_path, ProjectSettings())
    manager._sources = [InputSourceInfo("A.XLSX", "xlsx", 1, "ok", ["base"])]
    assert [scenario.kind for scenario in manager.get_all_scenarios()] == [XLSX]


@pytest.fixture
def project(tmp_path) -> Path:
    folder = tmp_path / "input_sources"
    folder.mkdir()
    for name in ("A.XLSX", "b.sqlite", "c.ods", "d.xlsm", "e.new", "f.txt"):
        (folder / name).write_bytes(b"")
    (tmp_path / "outside.new").write_bytes(b"")
    return tmp_path


def _listed(project: Path) -> list[tuple[str, str]]:
    settings = ProjectSettings(external_refs={"outside.new": "outside.new", "gone.sqlite": "gone.sqlite"})
    return [(source.name, source.kind.name) for source in InputSourceManager(project, settings).scan_input_sources()]


def test_a_file_of_no_kind_is_not_listed_and_not_packaged(project):
    assert _listed(project) == [("A.XLSX", "xlsx"), ("b.sqlite", "sqlite"), ("c.ods", "ods"), ("gone.sqlite", "sqlite")]
    carried, left_out = _common._input_files(project)
    assert [path.name for path in carried] == ["A.XLSX", "b.sqlite", "c.ods"]
    assert [path.name for path in left_out] == ["d.xlsm", "e.new", "f.txt"]


def test_one_new_entry_lists_packages_and_offers_a_new_kind(project, monkeypatch):
    new = SourceKind("new", (".new",), "New file", "New files", listed=True)
    monkeypatch.setattr(source_kinds, "KINDS", (*source_kinds.KINDS, new))
    assert _listed(project) == [("A.XLSX", "xlsx"), ("b.sqlite", "sqlite"), ("c.ods", "ods"), ("e.new", "new"),
                                ("outside.new", "new"), ("gone.sqlite", "sqlite")]
    assert [path.name for path in _common._input_files(project)[0]] == ["A.XLSX", "b.sqlite", "c.ods", "e.new"]
    assert ("New files", "*.new") in source_kinds.source_filetypes()
    # Its runs read the file itself; it is no Spine database, so no probe, upgrade or editor takes it.
    settings = ProjectSettings(external_refs={"outside.new": "outside.new"})
    manager = InputSourceManager(project, settings)
    assert manager.database_paths()[-2:] == [project / "input_sources" / "e.new", (project / "outside.new").resolve()]
    assert manager._registered_sqlite_paths() == [project / "input_sources" / "b.sqlite"]
