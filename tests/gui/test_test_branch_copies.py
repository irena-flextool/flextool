"""TEST-BRANCH ONLY (decision D67; reverted with ``flextool/_test_branch.py`` before 4.8.0 reaches main).

The test-branch GUI uses a copy ``<name>.v85test.<ext>`` of each input source, made once next to it, and writes its
results to ``output_*.v85test/`` folders, so a tester's FlexTool 4.7 keeps working on the original files.  Each test
switches the behaviour on as the GUI entry point does (the environment variable), through the GUI's own
:class:`InputSourceManager`, settings I/O and migration step.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from flextool import _test_branch
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.settings_io import load_project_settings, save_project_settings


@pytest.fixture
def active(monkeypatch):
    monkeypatch.setenv(_test_branch.ENV_VAR, "1")


def _fingerprint(path: Path) -> tuple[bytes, int]:
    return path.read_bytes(), path.stat().st_mtime_ns


def _xlsx(path: Path, scenarios: list[str]) -> None:
    """A workbook whose ``scenario`` sheet lists *scenarios* on row 2 from column B (as the GUI reads it)."""
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "scenario"
    ws.append(["scenario"])
    ws.append(["", *scenarios])
    wb.save(path)
    wb.close()


def _project(tmp_path: Path, schema_db_url: str) -> Path:
    project = tmp_path / "P"
    (project / "input_sources").mkdir(parents=True)
    shutil.copy2(schema_db_url.removeprefix("sqlite:///"), project / "input_sources" / "a.sqlite")
    _xlsx(project / "input_sources" / "b.xlsx", ["base", "high"])
    return project


def _mgr(project: Path) -> InputSourceManager:
    return InputSourceManager(project, load_project_settings(project))


def _version(path: Path) -> int:
    from flextool.update_flextool.frozen import read_db_version_ro

    return read_db_version_ro(path)


def _set_version(path: Path, version: int) -> None:
    """As ``tests/gui/test_gui_messages.py::_set_version``: the ``model.version`` default."""
    from spinedb_api import DatabaseMapping, import_data

    db = DatabaseMapping(f"sqlite:///{path}", upgrade=False)
    try:
        with db:
            import_data(db, object_parameters=[["model", "version", version, None, "test"]])
            db.commit_session("test: set version")
    finally:
        db.close()


def test_inactive_changes_nothing(tmp_path, schema_db_url, monkeypatch):
    """Without the switch (command line, other tests) the names and sources are the 4.7 ones."""
    monkeypatch.delenv(_test_branch.ENV_VAR, raising=False)
    project = _project(tmp_path, schema_db_url)
    names = [s.name for s in _mgr(project).refresh()]
    assert names == ["a.sqlite", "b.xlsx"]
    assert sorted(p.name for p in (project / "input_sources").iterdir()) == ["a.sqlite", "b.xlsx"]
    assert _test_branch.out("output_parquet") == "output_parquet"
    assert _test_branch.out_file("results.sqlite") == "results.sqlite"
    assert (project / "settings.yaml").is_file() and not (project / "settings.v85test.yaml").exists()


def test_copies_made_once_and_used_everywhere(tmp_path, schema_db_url, active):
    """First refresh copies a.sqlite and b.xlsx once; the GUI lists only the copies (the scenarios come from the
    copy); a second refresh keeps an edited copy; a deleted copy is made again; the originals never change."""
    project = _project(tmp_path, schema_db_url)
    src = project / "input_sources"
    before = {name: _fingerprint(src / name) for name in ("a.sqlite", "b.xlsx")}

    mgr = _mgr(project)
    sources = mgr.refresh()
    assert [s.name for s in sources] == ["a.v85test.sqlite", "b.v85test.xlsx"]
    assert sources[1].scenarios == ["base", "high"]
    assert mgr.resolve_path(sources[0]) == src / "a.v85test.sqlite"
    assert (src / "a.v85test.sqlite").read_bytes() == before["a.sqlite"][0]

    # A copy is never made again while it exists: the edited copy survives the next refresh.
    _xlsx(src / "b.v85test.xlsx", ["only_in_copy"])
    sources = _mgr(project).refresh()
    assert sources[1].scenarios == ["only_in_copy"]

    # Deleting the copy makes the next refresh copy the original again.
    (src / "b.v85test.xlsx").unlink()
    sources = _mgr(project).refresh()
    assert sources[1].scenarios == ["base", "high"]

    assert {name: _fingerprint(src / name) for name in before} == before
    assert sorted(p.name for p in src.iterdir()) == ["a.sqlite", "a.v85test.sqlite", "b.v85test.xlsx", "b.xlsx"]


def test_log_line_names_the_copy_once(tmp_path, schema_db_url, active, caplog):
    project = _project(tmp_path, schema_db_url)
    _test_branch._announced.clear()
    with caplog.at_level("WARNING", logger="flextool._test_branch"):
        _mgr(project).refresh()
        _mgr(project).refresh()
    used = [r.getMessage() for r in caplog.records if "is used through its copy" in r.getMessage()]
    assert len(used) == 2  # one per source, not one per refresh
    assert any(str(project / "input_sources" / "a.v85test.sqlite") in m and "Delete the copy" in m for m in used)


def test_settings_kept_apart(tmp_path, schema_db_url, active):
    """The 4.7 ``settings.yaml`` seeds ``settings.v85test.yaml`` once and is never written again."""
    project = _project(tmp_path, schema_db_url)
    (project / "settings.yaml").write_text("input_source_numbers:\n  a.sqlite: 7\n", encoding="utf-8")
    before = _fingerprint(project / "settings.yaml")

    settings = load_project_settings(project)
    assert settings.input_source_numbers == {"a.sqlite": 7}
    InputSourceManager(project, settings).refresh()
    save_project_settings(project, settings)

    assert _fingerprint(project / "settings.yaml") == before
    assert "a.v85test.sqlite" in (project / "settings.v85test.yaml").read_text(encoding="utf-8")


def test_external_source_copied_next_to_it(tmp_path, schema_db_url, active):
    project = _project(tmp_path, schema_db_url)
    elsewhere = tmp_path / "data"
    elsewhere.mkdir()
    _xlsx(elsewhere / "ext.xlsx", ["far"])
    before = _fingerprint(elsewhere / "ext.xlsx")
    settings = load_project_settings(project)
    settings.external_refs["ext.xlsx"] = "../data/ext.xlsx"
    mgr = InputSourceManager(project, settings)

    sources = mgr.refresh()
    ext = next(s for s in sources if s.external_rel_path)
    assert (ext.name, ext.external_rel_path, ext.scenarios) == ("ext.v85test.xlsx", "../data/ext.v85test.xlsx",
                                                                ["far"])
    assert mgr.resolve_path(ext) == (elsewhere / "ext.v85test.xlsx").resolve()
    assert _fingerprint(elsewhere / "ext.xlsx") == before


def test_migrate_and_edit_touch_only_the_copy(tmp_path, schema_db_url, active):
    """An older a.sqlite: the GUI's migration plan names only the copy, the GUI's per-file migration step upgrades
    it, and an edit through the path the GUI resolves lands in the copy; the original keeps its bytes, mtime and
    old version."""
    from spinedb_api import DatabaseMapping, import_data

    from flextool.gui.main_window import upgrade_one
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    project = _project(tmp_path, schema_db_url)
    original = project / "input_sources" / "a.sqlite"
    old = FLEXTOOL_DB_VERSION - 1
    _set_version(original, old)
    before = _fingerprint(original)

    mgr = _mgr(project)
    mgr.refresh()
    internal, external, frozen, _notes = mgr.plan_db_migrations()
    copy = project / "input_sources" / "a.v85test.sqlite"
    assert (internal, external, frozen) == ([("a.v85test.sqlite", copy)], [], [])
    result = upgrade_one("a.v85test.sqlite", copy, "plain", None, progress_callback=None, cancel_check=None)
    assert (result.before, result.after, result.failed) == (old, FLEXTOOL_DB_VERSION, False)

    (source,) = [s for s in mgr.refresh() if s.file_type == "sqlite"]
    db = DatabaseMapping(f"sqlite:///{mgr.resolve_path(source)}")
    try:
        with db:
            import_data(db, entities=[["node", "north"]])
            db.commit_session("test: edit")
    finally:
        db.close()

    assert _fingerprint(original) == before
    assert (_version(original), _version(copy)) == (old, FLEXTOOL_DB_VERSION)
    con = sqlite3.connect(f"file:{copy}?mode=ro", uri=True)
    try:
        assert con.execute("SELECT count(*) FROM entity WHERE name = 'north'").fetchone() == (1,)
    finally:
        con.close()


def test_disk_results_of_47_are_not_this_branchs(tmp_path, schema_db_url, active):
    """A 4.7 result folder (``output_parquet/base_1``) is not counted as a result of the test branch."""
    project = _project(tmp_path, schema_db_url)
    (project / "output_parquet" / "base_1").mkdir(parents=True)
    (project / "output_parquet.v85test" / "high_2").mkdir(parents=True)
    assert _mgr(project)._disk_source_counts() == {2: 1}


@pytest.mark.solver
def test_gui_run_writes_separate_result_folders(tmp_path, test_db_url, test_solver_config_dir, active):
    """A run as the GUI starts it (``--output-location <project>``, the switch inherited from the GUI process) on
    the copy writes ``output_parquet.v85test/``, ``output_csv.v85test/``, ``output_excel.v85test/`` and nothing
    under the 4.7 folders; the original input database keeps its bytes and mtime."""
    from flextool._child_python import child_env

    project = tmp_path / "P"
    (project / "input_sources").mkdir(parents=True)
    original = project / "input_sources" / "tests.sqlite"
    shutil.copy2(test_db_url.removeprefix("sqlite:///"), original)
    before = _fingerprint(original)
    (source,) = _mgr(project).refresh()
    assert source.name == "tests.v85test.sqlite"

    result = subprocess.run(
        [sys.executable, "-m", "flextool.cli.cmd_run_flextool",
         f"sqlite:///{project / 'input_sources' / source.name}", "--scenario-name", "base",
         "--solver-config-dir", str(test_solver_config_dir), "--work-folder", str(project / "work" / "base"),
         "--output-location", str(project), "--output-subdir", "base",
         "--write-methods", "parquet", "csv", "excel", "--threads", "1"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=tmp_path, timeout=600,
        env=child_env(PYTHONIOENCODING="utf-8"),
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]

    assert (project / "output_parquet.v85test" / "base" / "_run_status.json").is_file()
    assert any((project / "output_csv.v85test" / "base").iterdir())
    assert any((project / "output_excel.v85test").iterdir())
    for name in ("output_parquet", "output_csv", "output_excel", "output_plots"):
        assert not (project / name).exists(), name
    assert _fingerprint(original) == before
    assert os.environ[_test_branch.ENV_VAR] == "1"
