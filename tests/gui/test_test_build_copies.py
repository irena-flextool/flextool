"""The side-by-side mode of a test build (``flextool.project_paths``, decisions D67 and D68).

A test build (``TEST_BUILD_TAG`` set, here ``v85test``) uses a copy ``<name>.v85test.<ext>`` of each input source,
made once next to it, and writes its results to ``output_*.v85test/`` folders, so the released FlexTool keeps
working on the original files.  A normal build (tag empty) uses the released names and leaves every test copy out
of the input sources.  Each test sets the tag itself and switches the mode on as the GUI entry point does (the
environment variable), through the GUI's own :class:`InputSourceManager`, settings I/O and migration step, so the
tests hold whatever tag the build carries.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from flextool import project_paths
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.settings_io import load_project_settings, save_project_settings


@pytest.fixture
def active(monkeypatch):
    """A test build whose FlexTool window switched the mode on."""
    monkeypatch.setattr(project_paths, "TEST_BUILD_TAG", "v85test")
    monkeypatch.setenv(project_paths.ENV_VAR, "1")


@pytest.fixture
def normal_build(monkeypatch):
    """A normal build (main, a release); the switch set as well, which such a build ignores."""
    monkeypatch.setattr(project_paths, "TEST_BUILD_TAG", "")
    monkeypatch.setenv(project_paths.ENV_VAR, "1")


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


def test_switch_off_changes_nothing(tmp_path, schema_db_url, monkeypatch):
    """A test build without the switch (command line, other tests): the released names and sources."""
    monkeypatch.setattr(project_paths, "TEST_BUILD_TAG", "v85test")
    monkeypatch.delenv(project_paths.ENV_VAR, raising=False)
    project = _project(tmp_path, schema_db_url)
    names = [s.name for s in _mgr(project).refresh()]
    assert names == ["a.sqlite", "b.xlsx"]
    assert sorted(p.name for p in (project / "input_sources").iterdir()) == ["a.sqlite", "b.xlsx"]
    assert project_paths.name(project_paths.PARQUET) == "output_parquet"
    assert project_paths.results_db(project) == project / "results.sqlite"
    assert (project / "settings.yaml").is_file() and not (project / "settings.v85test.yaml").exists()


def test_normal_build_keeps_the_released_names(tmp_path, normal_build):
    """Tag empty: every project name is the FlexTool 4.7 name, even with the switch set, and activating sets
    nothing."""
    root = tmp_path / "P"
    assert [path.relative_to(root).as_posix() for path in (
        project_paths.parquet_dir(root), project_paths.csv_dir(root), project_paths.plots_dir(root),
        project_paths.excel_dir(root), project_paths.plot_comparisons_dir(root),
        project_paths.parquet_comparison_dir(root), project_paths.results_db(root),
        project_paths.settings_file(root))] == [
        "output_parquet", "output_csv", "output_plots", "output_excel", "output_plot_comparisons",
        "output_parquet_comparison", "results.sqlite", "settings.yaml"]
    assert project_paths.project_subdirs() == [
        "input_sources", "converted", "intermediate", "work", "output_plots", "output_parquet", "output_csv",
        "output_excel", "output_plot_comparisons"]
    os.environ.pop(project_paths.ENV_VAR)
    project_paths.activate()
    assert project_paths.ENV_VAR not in os.environ


def test_normal_build_leaves_test_copies_out(tmp_path, schema_db_url, normal_build):
    """Tag empty: a test copy of any test build (``a.v85test.sqlite``, ``b.v84test.xlsx``, a conversion
    ``a.v85test_v85.sqlite``) is not an input source, and nothing is copied."""
    project = _project(tmp_path, schema_db_url)
    src = project / "input_sources"
    shutil.copy2(src / "a.sqlite", src / "a.v85test.sqlite")
    shutil.copy2(src / "a.sqlite", src / "a.v85test_v85.sqlite")
    shutil.move(src / "b.xlsx", src / "b.v84test.xlsx")
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    _set_version(src / "a.v85test.sqlite", FLEXTOOL_DB_VERSION - 1)  # would be planned for migration if listed
    before = sorted(p.name for p in src.iterdir())

    mgr = _mgr(project)
    assert [s.name for s in mgr.refresh()] == ["a.sqlite"]
    assert mgr._registered_sqlite_paths() == [src / "a.sqlite"]
    internal, external, frozen, _notes = mgr.plan_db_migrations()
    assert (internal, external, frozen) == ([], [], [])
    assert sorted(p.name for p in src.iterdir()) == before


def test_a_test_build_leaves_other_builds_copies_out(tmp_path, schema_db_url, active):
    """Tag v85test: a copy of another test build (``b.v84test.xlsx``) is neither listed nor copied again."""
    project = _project(tmp_path, schema_db_url)
    src = project / "input_sources"
    shutil.move(src / "b.xlsx", src / "b.v84test.xlsx")
    assert [s.name for s in _mgr(project).refresh()] == ["a.v85test.sqlite"]
    assert sorted(p.name for p in src.iterdir()) == ["a.sqlite", "a.v85test.sqlite", "b.v84test.xlsx"]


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
    project_paths._announced.clear()
    with caplog.at_level("WARNING", logger="flextool.project_paths"):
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


def _age(path: Path) -> None:
    """Last written long before this FlexTool's schema file: as by the code of an earlier test build."""
    os.utime(path, (1_000_000_000, 1_000_000_000))


def test_copy_migrated_by_an_older_test_build_is_copied_again(tmp_path, schema_db_url, active):
    """A copy at the current version with the storage class of an earlier build (``charge_efficiency``, no
    ``efficiency``), last written before this FlexTool: kept as ``<copy>.v<current>.bak`` and copied again from its
    original (here one version older, which the GUI then migrates as a fresh copy); the original is not changed."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from tests.update_flextool.test_stale_generated_dbs import _old_storage_class

    project = _project(tmp_path, schema_db_url)
    src = project / "input_sources"
    original, copy = src / "a.sqlite", src / "a.v85test.sqlite"
    _set_version(original, FLEXTOOL_DB_VERSION - 1)
    shutil.copy2(schema_db_url.removeprefix("sqlite:///"), copy)
    _old_storage_class(copy)
    _age(copy)
    stale = copy.read_bytes()
    before = _fingerprint(original)

    mgr = _mgr(project)
    assert [s.name for s in mgr.refresh()] == ["a.v85test.sqlite", "b.v85test.xlsx"]
    assert copy.read_bytes() == original.read_bytes()
    assert (src / f"a.v85test.sqlite.v{FLEXTOOL_DB_VERSION}.bak").read_bytes() == stale
    assert _fingerprint(original) == before
    internal, _external, _frozen, notes = mgr.plan_db_migrations()
    assert (internal, notes) == ([("a.v85test.sqlite", copy)], [])

    # The fresh copy is not copied again at the next refresh.
    fresh = _fingerprint(copy)
    mgr.refresh()
    assert _fingerprint(copy) == fresh


def test_copy_whose_difference_this_flextool_made_is_kept(tmp_path, schema_db_url, active):
    """A copy whose schema differs from the full schema but that was written after this FlexTool's schema file (a
    migration by this code, an edit) is the user's: never copied again."""
    from tests.update_flextool.test_stale_generated_dbs import _old_storage_class

    project = _project(tmp_path, schema_db_url)
    copy = project / "input_sources" / "a.v85test.sqlite"
    shutil.copy2(schema_db_url.removeprefix("sqlite:///"), copy)
    _old_storage_class(copy)
    kept = _fingerprint(copy)
    _mgr(project).refresh()
    assert _fingerprint(copy) == kept
    assert not list((project / "input_sources").glob("*.bak"))


def test_original_migrated_by_an_older_test_build_is_reported(tmp_path, schema_db_url, active, caplog):
    """The original itself at the current version with the old storage class: nothing can be copied again, so the
    copy and the original stay as they are; the log and the migration plan's note name the original and the fix."""
    from flextool.gui.message_sources import unreadable_text
    from tests.update_flextool.test_stale_generated_dbs import _old_storage_class

    project = _project(tmp_path, schema_db_url)
    src = project / "input_sources"
    original, copy = src / "a.sqlite", src / "a.v85test.sqlite"
    _old_storage_class(original)
    _age(original)
    shutil.copy2(original, copy)
    before = {p: _fingerprint(p) for p in (original, copy)}

    project_paths._announced.clear()
    mgr = _mgr(project)
    with caplog.at_level("WARNING", logger="flextool.project_paths"):
        mgr.refresh()
        mgr.refresh()
    stale = [r.getMessage() for r in caplog.records if "older test build" in r.getMessage()]
    assert len(stale) == 1 and "a.sqlite" in stale[0] and ".v84.bak" in stale[0]
    _internal, _external, _frozen, notes = mgr.plan_db_migrations()
    assert [(n.kind, n.name, n.path) for n in notes] == [("stale_original", "a.v85test.sqlite", original)]
    title, paragraphs = unreadable_text(notes[0])
    assert "older test build" in title and any("a.sqlite" in p and ".v84.bak" in p for p in paragraphs)
    assert {p: _fingerprint(p) for p in (original, copy)} == before
    assert not list(src.glob("*.bak"))


def test_disk_results_of_47_are_not_this_branchs(tmp_path, schema_db_url, active):
    """A 4.7 result folder (``output_parquet/base_1``) is not counted as a result of the test branch."""
    project = _project(tmp_path, schema_db_url)
    (project / "output_parquet" / "base_1").mkdir(parents=True)
    (project / "output_parquet.v85test" / "high_2").mkdir(parents=True)
    assert _mgr(project)._disk_source_counts() == {2: 1}


@pytest.mark.solver
def test_gui_run_writes_this_builds_result_folders(tmp_path, test_db_url, test_solver_config_dir, monkeypatch):
    """A run as the GUI starts it (``--output-location <project>``, the switch inherited from the GUI process).

    The run process reads the build's own tag.  A test build (tag set) runs on the copy and writes
    ``output_parquet.<tag>/``, ``output_csv.<tag>/``, ``output_excel.<tag>/`` and nothing under the released folders;
    a normal build (tag empty) writes exactly the released folders.  The original input database keeps its bytes
    and mtime either way."""
    from flextool._child_python import child_env

    # The tag the run process reads: the build's own (the suite runs in-process as a normal build, conftest.py).
    tag = subprocess.run(
        [sys.executable, "-c", "from flextool.project_paths import TEST_BUILD_TAG; print(TEST_BUILD_TAG)"],
        capture_output=True, text=True, encoding="utf-8", cwd=tmp_path, env=child_env(), check=True,
    ).stdout.strip()
    monkeypatch.setattr(project_paths, "TEST_BUILD_TAG", tag)
    monkeypatch.setenv(project_paths.ENV_VAR, "1")
    project = tmp_path / "P"
    (project / "input_sources").mkdir(parents=True)
    original = project / "input_sources" / "tests.sqlite"
    shutil.copy2(test_db_url.removeprefix("sqlite:///"), original)
    before = _fingerprint(original)
    (source,) = _mgr(project).refresh()
    assert source.name == (f"tests.{tag}.sqlite" if tag else "tests.sqlite")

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

    mark = f".{tag}" if tag else ""
    assert (project / f"output_parquet{mark}" / "base" / "_run_status.json").is_file()
    assert any((project / f"output_csv{mark}" / "base").iterdir())
    assert any((project / f"output_excel{mark}").iterdir())
    if tag:
        for name in ("output_parquet", "output_csv", "output_excel", "output_plots"):
            assert not (project / name).exists(), name
    else:
        assert not [p.name for p in project.iterdir() if project_paths.is_test_copy(p)]
    assert _fingerprint(original) == before


def _add_files(tmp_path: Path, monkeypatch, names: list[str], copy_name: str = "") -> tuple[Path, list[tuple]]:
    """The Add dialog's "copy files into the project" step on *names*, with *copy_name* typed in its Name field
    (Tk-free: the method runs unbound on a stand-in host); returns the input folder and the messages shown."""
    from types import SimpleNamespace

    from flextool.gui.dialogs import add_dialog

    picked = []
    for name in names:
        (tmp_path / "picked").mkdir(exist_ok=True)
        (tmp_path / "picked" / name).write_bytes(b"db")
        picked.append(str(tmp_path / "picked" / name))
    told: list[tuple] = []
    monkeypatch.setattr(add_dialog, "FilePickerDialog", lambda *a, **k: SimpleNamespace(result=picked))
    monkeypatch.setattr(add_dialog.message_box, "tell", lambda _parent, title, *text, **_k: told.append((title, text)))
    input_dir = tmp_path / "P" / "input_sources"
    input_dir.mkdir(parents=True)
    host = SimpleNamespace(_flextool_root=tmp_path, _input_dir=input_dir, result=False, files_to_convert=[],
                           files_to_update_xlsx=[])
    add_dialog.AddDialog._choose_and_copy(host, tmp_path, SimpleNamespace(get=lambda: copy_name))
    return input_dir, told


def test_add_dialog_refuses_a_name_with_a_test_mark(tmp_path, monkeypatch, normal_build):
    """Normal build: a picked ``plan.v2test.sqlite`` would never be listed, so it is not copied and the message
    says why; ``plan.sqlite`` next to it is copied as before."""
    input_dir, told = _add_files(tmp_path, monkeypatch, ["plan.v2test.sqlite", "plan.sqlite"])
    assert sorted(p.name for p in input_dir.iterdir()) == ["plan.sqlite"]
    titles = [title for title, _text in told]
    assert titles == ["Choose another file name", "File added"]
    assert "'plan.v2test.sqlite' has the mark of a copy made by a FlexTool test version" in told[0][1][0]


def test_add_dialog_refuses_another_test_builds_name(tmp_path, monkeypatch, active):
    """Test build v85test: another build's ``plan.v84test.sqlite`` is refused as well (it would not be listed)."""
    input_dir, told = _add_files(tmp_path, monkeypatch, ["plan.v84test.sqlite"])
    assert list(input_dir.iterdir()) == []
    assert [title for title, _text in told] == ["Choose another file name"]


@pytest.mark.parametrize("typed", ["tutorial", " tutorial.sqlite "])
def test_add_dialog_copies_one_file_under_the_typed_name(tmp_path, monkeypatch, normal_build, typed):
    """A name typed in the copy section names the copy; the file's own extension is kept and a typed one is not
    doubled."""
    input_dir, told = _add_files(tmp_path, monkeypatch, ["seed.sqlite"], copy_name=typed)
    assert [p.name for p in input_dir.iterdir()] == ["tutorial.sqlite"]
    assert told == [("File added", ("'tutorial.sqlite' is copied into the project's input sources.",))]


def test_add_dialog_typed_name_with_several_files_copies_nothing(tmp_path, monkeypatch, normal_build):
    """A typed name is for one file: with two files chosen nothing is copied and the message says why."""
    input_dir, told = _add_files(tmp_path, monkeypatch, ["a.sqlite", "b.sqlite"], copy_name="tutorial")
    assert list(input_dir.iterdir()) == []
    assert [title for title, _text in told] == ["Choose one file"]


def test_add_dialog_empty_name_keeps_the_file_names(tmp_path, monkeypatch, normal_build):
    """With the Name field empty every chosen file keeps its own name."""
    input_dir, told = _add_files(tmp_path, monkeypatch, ["a.sqlite", "b.sqlite"])
    assert sorted(p.name for p in input_dir.iterdir()) == ["a.sqlite", "b.sqlite"]
    assert [title for title, _text in told] == ["Files added"]


def test_add_dialog_template_copy_starts_in_templates(tmp_path, monkeypatch):
    """"Choose and copy templates..." opens the chooser in ``templates`` of the folder FlexTool was started from,
    with the template section's own Name field."""
    from types import SimpleNamespace

    from flextool.gui.dialogs import add_dialog

    (tmp_path / "templates").mkdir()
    calls = []
    name_var = SimpleNamespace(get=lambda: "tutorial")
    host = SimpleNamespace(_flextool_root=tmp_path, _template_name_var=name_var,
                           _choose_and_copy=lambda folder, var: calls.append((folder, var)))
    add_dialog.AddDialog._on_copy_template(host)
    assert calls == [(tmp_path / "templates", name_var)]


def test_add_dialog_template_copy_without_templates_folder(tmp_path, monkeypatch):
    """No ``templates`` folder: nothing is chosen and the message names the missing folder."""
    from types import SimpleNamespace

    from flextool.gui.dialogs import add_dialog

    told: list[tuple] = []
    monkeypatch.setattr(add_dialog.message_box, "tell", lambda _parent, title, *text, **_k: told.append((title, text)))
    calls = []
    host = SimpleNamespace(_flextool_root=tmp_path, _template_name_var=None,
                           _choose_and_copy=lambda *a: calls.append(a))
    add_dialog.AddDialog._on_copy_template(host)
    assert calls == []
    assert [title for title, _text in told] == ["FlexTool's template file is missing"]
    assert str(tmp_path / "templates") in told[0][1][0]


@pytest.mark.parametrize("build", ["normal_build", "active"])
def test_lock_files_and_kept_copies_are_not_sources(tmp_path, schema_db_url, build, request):
    """A migration lock file (``a.sqlite.migrate.lock``) and the copies an upgrade keeps (``a.sqlite.v84.bak``,
    ``b.v84.bak.xlsx``, ``b.v84.2.bak.xlsx``) are never input sources, and a test build makes no copy of them."""
    request.getfixturevalue(build)
    project = _project(tmp_path, schema_db_url)
    src = project / "input_sources"
    shutil.copy2(src / "a.sqlite", src / "a.sqlite.v84.bak")
    (src / "a.sqlite.migrate.lock").write_text("", encoding="utf-8")
    shutil.copy2(src / "b.xlsx", src / "b.v84.bak.xlsx")
    shutil.copy2(src / "b.xlsx", src / "b.v84.2.bak.xlsx")
    names = [s.name for s in _mgr(project).refresh()]
    if build == "active":
        assert names == ["a.v85test.sqlite", "b.v85test.xlsx"]
        assert not [p.name for p in src.iterdir() if ".bak" in p.name and "v85test" in p.name]
    else:
        assert names == ["a.sqlite", "b.xlsx"]
