"""Tests for InputSourceManager numbering, the source registry, ghost rows.

Covers the persistent-identity behaviour that keeps a source's number
stable across settings loss and surfaces deleted-but-not-empty sources:

* a fresh source gets the lowest free number;
* numbers are keyed by the source's path: an internal and an external file
  of the same name keep their own numbers;
* a source whose ``input_source_numbers`` entry was lost reclaims its
  original number from ``source_registry`` (by path, then name) instead of
  drifting onto a new one and orphaning its own results — the renumbering
  bug;
* a deleted file whose result folders survive is emitted as a retired
  "ghost" row carrying its recorded name + result count;
* registry entries are garbage-collected once a number has neither a live
  file nor any results, so empty ghosts never accumulate;
* backups are not listed: ``.bak`` just before the extension, any case
  (``m.20261222_121535.bak.sqlite``, ``m.v84.bak.xlsx``, ``m.v84.2.BAK.xlsx``);
  ``m.sqlite.v84.bak`` has no input-source extension; ``m.bakery.sqlite`` is
  not a backup.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from flextool.gui.data_models import ProjectSettings, SourceRecord
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.settings_io import (
    load_project_settings,
    save_project_settings,
)


def _project(tmp_path: Path) -> Path:
    (tmp_path / "input_sources").mkdir()
    (tmp_path / "output_parquet").mkdir()
    return tmp_path


def _add_file(project: Path, name: str) -> None:
    # An empty file is enough for numbering; scenario reading fails → status
    # "error", which numbering does not depend on.
    (project / "input_sources" / name).write_bytes(b"")


def _add_results(project: Path, scenario: str, number: int, count: int = 1) -> None:
    for i in range(count):
        (project / "output_parquet" / f"{scenario}{i}_{number}").mkdir()


def _mgr(project: Path) -> tuple[InputSourceManager, ProjectSettings]:
    settings = load_project_settings(project)
    return InputSourceManager(project, settings), settings


def test_fresh_source_gets_number_one(tmp_path: Path) -> None:
    project = _project(tmp_path)
    _add_file(project, "examples.sqlite")
    mgr, settings = _mgr(project)

    sources = mgr.refresh()

    assert [s.number for s in sources] == [1]
    assert settings.input_source_numbers == {"input_sources/examples.sqlite": 1}
    assert settings.source_registry["1"] == SourceRecord(
        name="examples.sqlite", path="input_sources/examples.sqlite"
    )


def test_reclaims_original_number_after_settings_loss(tmp_path: Path) -> None:
    """The renumbering bug: registry lets the file keep number 1."""
    project = _project(tmp_path)
    _add_file(project, "examples.sqlite")
    _add_results(project, "scen", number=1, count=3)
    # Registry remembers identity, but the name→number index was lost.
    settings = ProjectSettings()
    settings.source_registry = {
        "1": SourceRecord(name="examples.sqlite", path="input_sources/examples.sqlite")
    }
    mgr = InputSourceManager(project, settings)

    sources = mgr.refresh()

    live = [s for s in sources if not s.retired]
    assert [s.number for s in live] == [1]  # reclaimed, NOT bumped to 2
    assert settings.input_source_numbers == {"input_sources/examples.sqlite": 1}
    assert not [s for s in sources if s.retired]  # no orphan: 1 is live again


def test_without_registry_orphan_results_bump_and_surface_ghost(tmp_path: Path) -> None:
    """Legacy orphan with no recorded identity: file bumps to 2, ghost for 1."""
    project = _project(tmp_path)
    _add_file(project, "examples.sqlite")
    _add_results(project, "scen", number=1, count=2)
    mgr, settings = _mgr(project)

    sources = mgr.refresh()

    live = [s for s in sources if not s.retired]
    ghosts = [s for s in sources if s.retired]
    assert [s.number for s in live] == [2]
    assert len(ghosts) == 1
    ghost = ghosts[0]
    assert ghost.number == 1
    assert ghost.status == "retired"
    assert ghost.result_count == 2
    assert ghost.name == "(source 1)"  # identity unknown


def test_deleted_file_with_results_becomes_named_ghost(tmp_path: Path) -> None:
    project = _project(tmp_path)
    _add_results(project, "scen", number=1, count=1)
    settings = ProjectSettings()
    settings.source_registry = {
        "1": SourceRecord(name="examples.sqlite", path="input_sources/examples.sqlite")
    }
    mgr = InputSourceManager(project, settings)

    sources = mgr.refresh()

    assert len(sources) == 1
    ghost = sources[0]
    assert ghost.retired and ghost.number == 1
    assert ghost.name == "examples.sqlite"
    assert ghost.file_type == "sqlite"
    assert ghost.result_count == 1
    # Registry entry retained while results survive.
    assert "1" in settings.source_registry


def test_registry_gc_when_no_file_and_no_results(tmp_path: Path) -> None:
    project = _project(tmp_path)
    settings = ProjectSettings()
    settings.source_registry = {
        "1": SourceRecord(name="gone.sqlite", path="input_sources/gone.sqlite")
    }
    mgr = InputSourceManager(project, settings)

    sources = mgr.refresh()

    assert sources == []
    assert settings.source_registry == {}  # pruned: nothing backs number 1
    # And it is gone from the persisted file too.
    assert load_project_settings(project).source_registry == {}


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="unlinks a .sqlite that still has an open handle — not permitted on Windows",
)
def test_delete_then_readd_reclaims_number_and_relinks(tmp_path: Path) -> None:
    project = _project(tmp_path)
    _add_file(project, "a.sqlite")
    _add_file(project, "b.sqlite")
    mgr, settings = _mgr(project)
    mgr.refresh()
    assert settings.input_source_numbers == {"input_sources/a.sqlite": 1, "input_sources/b.sqlite": 2}

    # b produced results, then its file is deleted (registry kept).
    _add_results(project, "scen", number=2, count=1)
    (project / "input_sources" / "b.sqlite").unlink()
    mgr.refresh()
    ghosts = [s for s in mgr.refresh() if s.retired]
    assert [g.number for g in ghosts] == [2]

    # Re-adding b reclaims number 2 (matching its results), not a fresh 3.
    _add_file(project, "b.sqlite")
    sources = mgr.refresh()
    live = {s.name: s.number for s in sources if not s.retired}
    assert live == {"a.sqlite": 1, "b.sqlite": 2}
    assert not [s for s in sources if s.retired]


def test_source_registry_round_trips_through_yaml(tmp_path: Path) -> None:
    project = _project(tmp_path)
    settings = ProjectSettings()
    settings.source_registry = {
        "1": SourceRecord(name="a.sqlite", path="input_sources/a.sqlite"),
        "2": SourceRecord(name="b.xlsx", path="../shared/b.xlsx"),
    }
    save_project_settings(project, settings)

    reloaded = load_project_settings(project)
    assert reloaded.source_registry == settings.source_registry


def test_malformed_registry_entries_are_dropped(tmp_path: Path) -> None:
    project = _project(tmp_path)
    (project / "settings.yaml").write_text(
        "source_registry:\n"
        "  '1': {name: ok.sqlite, path: input_sources/ok.sqlite}\n"
        "  notanumber: {name: bad.sqlite}\n"
        "  '2': brokenscalar\n"
    )
    reloaded = load_project_settings(project)
    assert set(reloaded.source_registry) == {"1"}
    assert reloaded.source_registry["1"].name == "ok.sqlite"


def test_delete_results_removes_folders_and_ghost_disappears(tmp_path: Path) -> None:
    project = _project(tmp_path)
    _add_results(project, "scen", number=1, count=3)
    settings = ProjectSettings()
    settings.source_registry = {
        "1": SourceRecord(name="gone.sqlite", path="input_sources/gone.sqlite")
    }
    mgr = InputSourceManager(project, settings)
    assert [s.retired for s in mgr.refresh()] == [True]  # ghost present

    removed = mgr.delete_results(1)

    assert removed == 3
    assert list((project / "output_parquet").iterdir()) == []
    assert mgr.refresh() == []  # ghost gone
    assert settings.source_registry == {}  # entry GC'd


def test_relink_results_moves_folders_to_live_source(tmp_path: Path) -> None:
    project = _project(tmp_path)
    _add_file(project, "examples.sqlite")
    # Orphaned results under number 1; examples will be live under 2.
    _add_results(project, "alpha", number=1, count=1)
    _add_results(project, "beta", number=1, count=1)
    mgr, settings = _mgr(project)
    sources = mgr.refresh()
    live_num = next(s.number for s in sources if not s.retired)
    assert live_num == 2  # bumped past orphaned 1

    moved, conflicts = mgr.relink_results(1, live_num)

    assert moved == 2 and conflicts == []
    parquet = project / "output_parquet"
    assert {p.name for p in parquet.iterdir()} == {"alpha0_2", "beta0_2"}
    # No more orphan: refresh shows only the live source.
    assert [s.retired for s in mgr.refresh()] == [False]


def test_relink_reports_conflicts_without_clobbering(tmp_path: Path) -> None:
    project = _project(tmp_path)
    _add_file(project, "examples.sqlite")
    _add_results(project, "alpha", number=1, count=1)  # -> alpha0_1
    mgr, settings = _mgr(project)
    mgr.refresh()  # examples -> 2
    # Pre-existing target folder for the same scenario under source 2.
    (project / "output_parquet" / "alpha0_2").mkdir()

    moved, conflicts = mgr.relink_results(1, 2)

    assert moved == 0
    assert conflicts == ["alpha0"]
    # Source folder left in place — still an orphan after the conflict.
    assert (project / "output_parquet" / "alpha0_1").is_dir()


def test_reclaim_prefers_path_over_name(tmp_path: Path) -> None:
    project = _project(tmp_path)
    _add_file(project, "data.sqlite")
    _add_results(project, "scen", number=5, count=1)
    settings = ProjectSettings()
    # Same name recorded at a different path under number 9, and the right
    # path under number 5. Path match must win.
    settings.source_registry = {
        "5": SourceRecord(name="data.sqlite", path="input_sources/data.sqlite"),
        "9": SourceRecord(name="data.sqlite", path="elsewhere/data.sqlite"),
    }
    _add_results(project, "other", number=9, count=1)
    mgr = InputSourceManager(project, settings)

    sources = mgr.refresh()

    live = [s for s in sources if not s.retired]
    assert [s.number for s in live] == [5]


def _two_same_named_sources(project: Path) -> Path:
    """``input_sources/model.sqlite`` and the external ``../elsewhere/model.sqlite`` (R05 B1)."""
    _add_file(project, "model.sqlite")
    elsewhere = project.parent / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "model.sqlite").write_bytes(b"")
    return elsewhere / "model.sqlite"


def test_same_named_internal_and_external_sources_keep_their_numbers(tmp_path: Path) -> None:
    """Refresh 1 numbers the internal file 1 and the external 2 (the scan lists internal files first).  Before,
    the numbers were keyed by the file name: the second refresh wrote ``{"model.sqlite": 2}`` and the third swapped
    the two (internal 2, external 1).  Keyed by path they stay 1 / 2."""
    (tmp_path / "project").mkdir()
    project = _project(tmp_path / "project")
    external = _two_same_named_sources(project)
    mgr, settings = _mgr(project)
    mgr.add_external_ref(external)
    for _refresh in range(3):
        rows = mgr.refresh()
        assert [(r.name, r.external_rel_path, r.number) for r in rows] == [
            ("model.sqlite", None, 1), ("model.sqlite", "../elsewhere/model.sqlite", 2)]
    assert settings.input_source_numbers == {"input_sources/model.sqlite": 1, "../elsewhere/model.sqlite": 2}
    # Each source's scenarios carry its own file.
    assert load_project_settings(project).input_source_numbers == settings.input_source_numbers


def test_same_named_sources_reclaim_by_path_after_the_numbers_are_lost(tmp_path: Path) -> None:
    """Only the registry is left: external 1, internal 2 (the reverse of the scan order).  Each reclaims its own
    number by path."""
    (tmp_path / "project").mkdir()
    project = _project(tmp_path / "project")
    _two_same_named_sources(project)
    settings = ProjectSettings()
    settings.external_refs = {"model.sqlite": "../elsewhere/model.sqlite"}
    settings.source_registry = {
        "1": SourceRecord(name="model.sqlite", path="../elsewhere/model.sqlite"),
        "2": SourceRecord(name="model.sqlite", path="input_sources/model.sqlite"),
    }
    mgr = InputSourceManager(project, settings)
    rows = mgr.refresh()
    assert [(r.external_rel_path, r.number) for r in rows] == [(None, 2), ("../elsewhere/model.sqlite", 1)]


def test_a_name_match_never_takes_the_record_of_another_live_path(tmp_path: Path) -> None:
    """The external ``model.sqlite`` has record 1 and is live; a new internal ``model.sqlite`` must not take 1 by
    name.  It gets the lowest free number, 2."""
    (tmp_path / "project").mkdir()
    project = _project(tmp_path / "project")
    _two_same_named_sources(project)
    settings = ProjectSettings()
    settings.external_refs = {"model.sqlite": "../elsewhere/model.sqlite"}
    settings.source_registry = {"1": SourceRecord(name="model.sqlite", path="../elsewhere/model.sqlite")}
    mgr = InputSourceManager(project, settings)
    rows = mgr.refresh()
    assert [(r.external_rel_path, r.number) for r in rows] == [(None, 2), ("../elsewhere/model.sqlite", 1)]


def test_scenarios_carry_their_own_sources_file(tmp_path: Path) -> None:
    (tmp_path / "project").mkdir()
    project = _project(tmp_path / "project")
    external = _two_same_named_sources(project)
    mgr, _settings = _mgr(project)
    mgr.add_external_ref(external)
    mgr.refresh()
    for source in mgr._sources:          # the empty files read no scenarios: give each one
        source.status, source.scenarios = "ok", ["base"]
    assert [(s.name, s.source_number, s.source_path) for s in mgr.get_all_scenarios()] == [
        ("base", 1, project / "input_sources" / "model.sqlite"), ("base", 2, external.resolve())]


def test_file_name_keys_of_earlier_settings_load_as_paths(tmp_path: Path) -> None:
    project = _project(tmp_path)
    (project / "settings.yaml").write_text(
        "input_source_numbers:\n  model.sqlite: 1\n  ext.sqlite: 2\n"
        "external_refs:\n  ext.sqlite: ../x/ext.sqlite\n", encoding="utf-8")
    assert load_project_settings(project).input_source_numbers == {
        "input_sources/model.sqlite": 1, "../x/ext.sqlite": 2}


# ---------------------------------------------------------------------------
# The rest of the window's source identity: by key (path), never by file name
# ---------------------------------------------------------------------------

def test_sources_are_found_and_filtered_by_key(tmp_path: Path) -> None:
    """``source_by_key`` and ``get_all_scenarios(selected keys)``: ticking only the external ``model.sqlite``
    offers only its scenarios (before, the filter was the file name, so both sources' scenarios were listed)."""
    (tmp_path / "project").mkdir()
    project = _project(tmp_path / "project")
    external = _two_same_named_sources(project)
    mgr, _settings = _mgr(project)
    mgr.add_external_ref(external)
    mgr.refresh()
    for source in mgr._sources:
        source.status, source.scenarios = "ok", ["base"]
    internal_src = mgr.source_by_key("input_sources/model.sqlite")
    external_src = mgr.source_by_key("../elsewhere/model.sqlite")
    assert (internal_src.number, external_src.number) == (1, 2)
    assert mgr.source_by_key("model.sqlite") is None
    assert [(s.source_number, s.source_path) for s in mgr.get_all_scenarios(["../elsewhere/model.sqlite"])] == [
        (2, external.resolve())]


def test_checked_sources_of_earlier_settings_load_as_keys(tmp_path: Path) -> None:
    """File names become the path they named, as the numbers do: ``ext.sqlite`` is an external reference."""
    project = _project(tmp_path)
    (project / "settings.yaml").write_text(
        "checked_input_sources:\n- model.sqlite\n- ext.sqlite\n- input_sources/model.sqlite\n"
        "external_refs:\n  ext.sqlite: ../x/ext.sqlite\n", encoding="utf-8")
    assert load_project_settings(project).checked_input_sources == ["input_sources/model.sqlite", "../x/ext.sqlite"]


def test_editing_a_workbook_is_tracked_by_its_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Linux mtime fallback: the internal ``book.xlsx`` opened with Edit and then changed reads as being edited;
    the external ``book.xlsx`` (another file of the same name) does not."""
    project = _project(tmp_path)
    internal = project / "input_sources" / "book.xlsx"
    internal.write_bytes(b"x")
    external = tmp_path / "elsewhere" / "book.xlsx"
    external.parent.mkdir()
    external.write_bytes(b"x")
    mgr, _settings = _mgr(project)
    monkeypatch.setattr(sys, "platform", "linux")
    mgr.mark_as_editing(internal)
    mgr.mark_as_editing(external)
    import os
    stat = internal.stat()
    os.utime(internal, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    assert mgr._check_lock(internal) is True
    assert mgr._check_lock(external) is False


def test_the_intermediate_database_of_two_same_named_workbooks(tmp_path: Path) -> None:
    """``input_sources/book.xlsx`` converts to ``intermediate/book.sqlite``, the external ``book.xlsx`` to
    ``intermediate/book.external.sqlite``: never the same file (before, both wrote ``intermediate/book.sqlite``)."""
    from flextool.project_paths import intermediate_db

    project = tmp_path / "project"
    assert intermediate_db(project, project / "input_sources" / "book.xlsx") == project / "intermediate" / "book.sqlite"
    assert intermediate_db(project, tmp_path / "elsewhere" / "book.xlsx") == (
        project / "intermediate" / "book.external.sqlite")
    # An external file in the project folder itself is external too.
    assert intermediate_db(project, project / "book.xlsx") == project / "intermediate" / "book.external.sqlite"


def test_jobs_of_two_same_named_workbooks_read_their_own_conversion(tmp_path: Path) -> None:
    """``add_jobs``: each job reads its source's intermediate database; ``remove_jobs_for_source`` of the
    internal workbook removes its job and its conversion job only."""
    from flextool.gui.data_models import ScenarioInfo
    from flextool.gui.execution_manager import ExecutionManager, JobType
    from flextool.sqlite_url import sqlite_url_string

    (tmp_path / "project").mkdir()
    project = _project(tmp_path / "project")
    internal = project / "input_sources" / "book.xlsx"
    external = tmp_path / "elsewhere" / "book.xlsx"
    mgr = ExecutionManager(project, ProjectSettings())
    jobs = mgr.add_jobs([ScenarioInfo("base", 1, "book.xlsx", internal),
                         ScenarioInfo("base", 2, "book.xlsx", external)])
    assert [(j.output_subdir, j.input_db_url, j.source_path) for j in jobs] == [
        ("base_1", sqlite_url_string(project / "intermediate" / "book.sqlite"), internal),
        ("base_2", sqlite_url_string(project / "intermediate" / "book.external.sqlite"), external)]
    conversion = mgr.add_auxiliary_job(JobType.CONVERSION, "Convert: book.xlsx", f"conversion:{internal}",
                                       source_path=internal, insert_before_source=True)
    # Inserted right before the first job of its own source.
    assert [j.job_id for j in mgr.get_jobs()] == [conversion.job_id, jobs[0].job_id, jobs[1].job_id]
    mgr.remove_jobs_for_source(internal)
    assert [j.job_id for j in mgr.get_jobs()] == [jobs[1].job_id]


def test_a_database_without_scenarios_lists_none_not_its_alternatives(tmp_path: Path) -> None:
    """The engine runs scenarios only: a Spine database with alternatives ``Base`` and ``extra`` but no scenario
    lists ``[]`` (not the alternatives, whose runs would fail "Scenario 'Base' not found"); with one scenario
    ``s1`` it lists ``["s1"]``; a file that is no database reads as ``None`` (the row's error status)."""
    from flextool.sqlite_url import sqlite_url_string
    from flextool.update_flextool.db_handle import open_database_mapping

    db_file = tmp_path / "plain.sqlite"
    with open_database_mapping(sqlite_url_string(db_file), create=True) as db:
        db.add_alternative(name="extra")
        db.commit_session("alternatives")
    mgr = InputSourceManager(tmp_path, ProjectSettings())
    assert mgr.read_scenarios_sqlite(db_file) == []
    with open_database_mapping(sqlite_url_string(db_file)) as db:
        db.add_scenario(name="s1")
        db.commit_session("scenario")
    assert mgr.read_scenarios_sqlite(db_file) == ["s1"]
    broken = tmp_path / "broken.sqlite"
    broken.write_text("not a database", encoding="utf-8")
    assert mgr.read_scenarios_sqlite(broken) is None


def test_an_ods_workbook_lists_the_scenarios_of_its_scenario_sheet(tmp_path: Path) -> None:
    """An ``.ods`` source lists its scenarios as an ``.xlsx`` does: row 2 of the 'scenario' sheet from column B on
    (``s1``, ``s2``; the empty cell after them ends nothing, it is skipped), with status ``ok``.  It was always an
    error row: the ``.xlsx`` reader opened it.  An ``.ods`` that is no workbook is an error row."""
    from tests._support.ods import write_ods

    project = _project(tmp_path)
    write_ods(project / "input_sources" / "book.ods", {
        "navigate": [["Constants"]],
        "scenario": [["navigate", "Scenario names"], ["index:", "s1", "s2", None]],
    })
    (project / "input_sources" / "damaged.ods").write_bytes(b"not a zip archive")
    mgr, _settings = _mgr(project)
    sources = {s.name: s for s in mgr.refresh()}
    assert (sources["book.ods"].status, sources["book.ods"].scenarios) == ("ok", ["s1", "s2"])
    assert sources["damaged.ods"].status == "error"


def test_backups_are_not_listed(tmp_path: Path) -> None:
    project = _project(tmp_path)
    for name in ("m.sqlite", "m.20261222_121535.bak.sqlite", "m.v84.bak.xlsx", "m.v84.2.BAK.xlsx",
                 "m.sqlite.v84.bak", "m.bakery.sqlite"):
        _add_file(project, name)
    mgr, _settings = _mgr(project)
    assert sorted(s.name for s in mgr.refresh()) == ["m.bakery.sqlite", "m.sqlite"]
