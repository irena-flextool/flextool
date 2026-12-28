"""Converting old storages from the FlexTool window after the upgrade to data version 85
(``flextool.gui.storage_conversion``).

The database is ``tests/update_flextool/_v84_storage_db.py`` (FlexTool 4.7, data version 84): after the upgrade
``bat`` converts to a built-in storage (*round_trip_simultaneous_allowed*) on ``elec`` and ``res`` does not (its node
has two connections).  The upgrade goes through the window's own steps: ``InputSourceManager.plan_db_migrations``, ``main_window.upgrade_one``,
``storage_conversion.after_upgrade`` and, in a test build, ``pending_test_copies`` / ``convert_test_copy``, as the
migration worker calls them.

* A test build (tag ``v85test``, mode on) converts its copy once, logs the summary and keeps the report beside the
  copy; the original never changes; a copy another program keeps busy is converted at the next refresh.
* A normal build (tag empty) never converts by itself: it asks (Tk tests: Convert, Not now, Show report).

Run the Tk tests headless:  xvfb-run -a python -m pytest tests/gui/test_storage_conversion.py --run-gui
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path

import pytest

from flextool import project_paths
from flextool.gui import storage_conversion as sc
from flextool.gui.dialogs.message_box import MessageBox
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.main_window import upgrade_one
from flextool.gui.settings_io import load_project_settings
from tests.update_flextool import _v84_storage_db as v84
from tests.update_flextool._rerun import version_of


@pytest.fixture(scope="module")
def v84_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = v84.build(tmp_path_factory)
    assert version_of(path) == 84
    return path


@pytest.fixture(autouse=True)
def _fresh_session(monkeypatch):
    monkeypatch.setattr(sc, "_declined", set())


@pytest.fixture
def test_build(monkeypatch):
    monkeypatch.setattr(project_paths, "TEST_BUILD_TAG", "v85test")
    monkeypatch.setenv(project_paths.ENV_VAR, "1")


@pytest.fixture
def normal_build(monkeypatch):
    monkeypatch.setattr(project_paths, "TEST_BUILD_TAG", "")
    monkeypatch.setenv(project_paths.ENV_VAR, "1")


def _fingerprint(path: Path) -> tuple[bytes, int]:
    return path.read_bytes(), path.stat().st_mtime_ns


def _project(tmp_path: Path, template: Path) -> Path:
    project = tmp_path / "P"
    v84.copy_to(template, project / "input_sources" / "a.sqlite")
    return project


def _upgrade_all(project: Path) -> tuple[list, list[str]]:
    """The window's migration run (``MainWindow._run_db_migrations_with_ui`` without Tk): plan, upgrade each planned
    file, :func:`after_upgrade`, then convert the pending test copies.  Returns the offers and the lines written to
    the Execution window."""
    mgr = InputSourceManager(project, load_project_settings(project))
    mgr.refresh()
    internal, _external, _frozen, _notes = mgr.plan_db_migrations()
    test_copies = ([p for p in mgr._registered_sqlite_paths() if project_paths.is_copy(p)]
                   if project_paths.active() else [])
    emitted: list[str] = []
    offers = []
    for name, path in internal:
        result = upgrade_one(name, path, "plain", None, progress_callback=None, cancel_check=None)
        assert not result.failed, result.messages
        found = sc.after_upgrade(result, "plain")
        if found is not None:
            offers.append(found)
    for path in sc.pending_test_copies(test_copies):
        sc.convert_test_copy(path, emitted.append)
    return offers, emitted


SUMMARY = ["converted: storage bat (round_trip_simultaneous_allowed) on node elec, from node bat",
           f"not converted: storage res: {v84.RES_REASON}"]


# --- test build: converted once, by itself ---------------------------------------------------------------------------

def test_a_test_build_converts_its_copy_once(tmp_path, v84_template, test_build, caplog):
    project = _project(tmp_path, v84_template)
    src = project / "input_sources"
    original = src / "a.sqlite"
    before = _fingerprint(original)

    with caplog.at_level("WARNING", logger="flextool.gui.storage_conversion"):
        offers, emitted = _upgrade_all(project)
    copy = src / "a.v85test.sqlite"
    assert offers == []
    assert v84.storages(copy) == {"bat": "round_trip_simultaneous_allowed", "res": "node_is_the_storage"}
    assert "bat" not in v84.nodes(copy)
    assert [line.strip() for line in emitted[1:]] == SUMMARY
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert all(line in logged for line in SUMMARY)
    report = src / "a.v85test.flatten_storages.txt"
    assert str(report) in emitted[0]
    assert "bat -> storage bat (round_trip_simultaneous_allowed) on node elec" in report.read_text(encoding="utf-8")
    assert _fingerprint(original) == before
    assert sorted(p.name for p in src.iterdir()) == [
        "a.sqlite", "a.v85test.flatten_storages.json", "a.v85test.flatten_storages.txt", "a.v85test.sqlite"]

    # The next refresh finds the copy current: nothing is upgraded, so nothing is converted again.
    after_first = _fingerprint(copy)
    offers, emitted = _upgrade_all(project)
    assert (offers, emitted) == ([], [])
    assert _fingerprint(copy) == after_first
    assert _fingerprint(original) == before


def test_a_busy_test_copy_is_converted_at_the_next_refresh(tmp_path, v84_template, test_build, monkeypatch):
    """Another program writes to the copy (holds its write lock) during the first refresh: the copy is upgraded but
    its storages are not converted, the Execution window says the next refresh tries again, and the next refresh
    converts it (once)."""
    import sqlite3

    from flextool.update_flextool import flatten_storages as fs

    project = _project(tmp_path, v84_template)
    copy = project / "input_sources" / "a.v85test.sqlite"
    monkeypatch.setattr(fs, "BUSY_TIMEOUT_S", 0.5)
    real_convert = sc.convert_test_copy

    def _while_busy(path, emit):
        writer = sqlite3.connect(path, isolation_level=None)
        try:
            writer.execute("BEGIN IMMEDIATE")
            return real_convert(path, emit)
        finally:
            writer.rollback()
            writer.close()

    monkeypatch.setattr(sc, "convert_test_copy", _while_busy)
    _offers, emitted = _upgrade_all(project)
    (line,) = emitted
    assert line.startswith("a.v85test.sqlite: the storages were not converted (") and "locked" in line
    assert line.endswith("; the next refresh tries again.")
    assert fs.converted_marker(copy) is None
    assert v84.storages(copy)["bat"] == "node_is_the_storage"
    monkeypatch.setattr(sc, "convert_test_copy", real_convert)
    _offers, emitted = _upgrade_all(project)
    assert [line.strip() for line in emitted[1:]] == SUMMARY
    assert v84.storages(copy)["bat"] == "round_trip_simultaneous_allowed"
    assert _upgrade_all(project) == ([], [])


def test_a_normal_build_never_converts_by_itself(tmp_path, v84_template, normal_build):
    project = _project(tmp_path, v84_template)
    db = project / "input_sources" / "a.sqlite"
    mgr = InputSourceManager(project, load_project_settings(project))
    mgr.refresh()
    (planned,), _external, _frozen, _notes = mgr.plan_db_migrations()
    result = upgrade_one(*planned, "plain", None, progress_callback=None, cancel_check=None)
    upgraded = _fingerprint(db)
    found = sc.after_upgrade(result, "plain")
    assert found is not None and list(found.plan.converted) == ["bat"]
    assert found.kept_copy == db.parent / "a.sqlite.v84.bak"
    assert sc.pending_test_copies([db]) == []
    assert _fingerprint(db) == upgraded
    assert v84.storages(db) == {"bat": "node_is_the_storage", "res": "node_is_the_storage"}
    assert sorted(p.name for p in db.parent.iterdir()) == ["a.sqlite", "a.sqlite.v84.bak"]


def test_a_frozen_upgrade_is_never_converted(tmp_path, v84_template, normal_build):
    from flextool.gui.message_sources import UpgradeResult

    db = v84.copy_to(v84_template, tmp_path / "f.sqlite")
    for mode in ("frozen_in_place", "frozen_copy"):
        upgrade = UpgradeResult("f.sqlite", db, 84, 85, None, True, False)
        assert sc.after_upgrade(upgrade, mode) is None


# --- normal build: the question ------------------------------------------------------------------------------------


@pytest.fixture()
def root():
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("No display available")
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture
def offered(tmp_path, v84_template, normal_build):
    """A normal build's database just upgraded, its offer, and the kept copy's bytes."""
    project = _project(tmp_path, v84_template)
    (found,), _emitted = _upgrade_all(project)
    bak = project / "input_sources" / "a.sqlite.v84.bak"
    return found, bak, bak.read_bytes()


def _offer(root: tk.Tk, item, presses: list[str]) -> tuple[bool, list[str]]:
    """Run :func:`offer`, pressing the buttons named in *presses*, each on the next box that opens; returns the
    answer and the texts of the boxes."""
    texts: list[str] = []
    seen: set[str] = set()

    def press() -> None:
        boxes = [w for w in root.winfo_children() if isinstance(w, MessageBox) and str(w) not in seen]
        if not boxes or not boxes[-1].winfo_viewable():
            root.after(20, press)
            return
        box = boxes[-1]
        seen.add(str(box))
        texts.append(box.text)
        box.body.nametowidget(f"buttons.{presses.pop(0)}").invoke()
        if presses:
            root.after(20, press)

    if presses:
        root.after(50, press)
    return sc.offer(root, item), texts


@pytest.mark.gui
def test_convert(root, offered):
    found, bak, bak_bytes = offered
    converted, texts = _offer(root, found, ["convert", "close"])
    assert converted
    assert texts[0].startswith("1 storage can be converted to a built-in storage")
    assert "bat: round_trip_simultaneous_allowed on node elec" in texts[0]
    assert "The copy of the database from before the upgrade, a.sqlite.v84.bak, stays as it is." in texts[0]
    assert "1 other storage stays as it is" in texts[0]
    assert texts[1].startswith("Storages converted") and SUMMARY[0] in texts[1]
    assert v84.storages(found.path) == {"bat": "round_trip_simultaneous_allowed", "res": "node_is_the_storage"}
    assert (found.path.parent / "a.flatten_storages.txt").is_file()
    assert bak.read_bytes() == bak_bytes


@pytest.mark.gui
def test_not_now_is_not_asked_again_this_session(root, offered):
    found, bak, bak_bytes = offered
    before = _fingerprint(found.path)
    converted, texts = _offer(root, found, ["cancel"])
    assert not converted and len(texts) == 1
    converted, texts = _offer(root, found, [])
    assert not converted and texts == []
    assert _fingerprint(found.path) == before
    assert bak.read_bytes() == bak_bytes
    assert not (found.path.parent / "a.flatten_storages.txt").exists()


@pytest.mark.gui
def test_show_report_then_convert(root, offered):
    found, _bak, _bak_bytes = offered
    converted, texts = _offer(root, found, ["report", "close", "convert", "close"])
    assert converted
    assert texts[1].startswith("Storage conversion report: a.sqlite")
    assert "efficiency = 0.81 (A) <- connection link efficiency 0.9" in texts[1]
    assert v84.RES_REASON in texts[1]
    assert texts[2] == texts[0]                 # the same question again
    assert v84.storages(found.path)["bat"] == "round_trip_simultaneous_allowed"


@pytest.mark.gui
def test_the_question_names_the_copy_the_upgrade_kept(root, tmp_path, v84_template, normal_build):
    """An earlier upgrade's copy a.sqlite.v84.bak is there already: this upgrade keeps a.sqlite.v84.2.bak, and the
    question names that one; with no kept copy it says so."""
    import dataclasses

    project = _project(tmp_path, v84_template)
    older = project / "input_sources" / "a.sqlite.v84.bak"
    older.write_bytes(b"an earlier copy")
    (found,), _emitted = _upgrade_all(project)
    assert found.kept_copy == project / "input_sources" / "a.sqlite.v84.2.bak"
    _converted, texts = _offer(root, found, ["cancel"])
    assert "before the upgrade, a.sqlite.v84.2.bak, stays as it is" in texts[0]
    sc._declined.clear()
    _converted, texts = _offer(root, dataclasses.replace(found, kept_copy=None), ["cancel"])
    assert "The upgrade kept no copy of the database from before it." in texts[0]


def test_a_migration_that_raises_ends_its_job_as_failed(tmp_path, monkeypatch) -> None:
    """``_run_db_migrations_with_ui`` whose upgrade raises (not a failed result: an exception): the job's log says
    the migration stopped and why, and the job finishes failed (before: "Migration finished." and success)."""
    from types import SimpleNamespace

    from flextool.gui.main_window import _source_actions as sa

    class _Thread:
        def __init__(self, target, daemon=False):
            self._target = target

        def start(self):
            self._target()

    class _Dialog:
        cancel_requested = False

        def __init__(self, *_a, **_k):
            pass

        def update_status(self, _text):
            pass

        def mark_finished(self):
            pass

    def upgrade_raises(*_a, **_k):
        raise RuntimeError("the database is locked")

    monkeypatch.setattr(sa.threading, "Thread", _Thread)
    monkeypatch.setattr(sa, "MigrationProgressDialog", _Dialog)
    monkeypatch.setattr(sa, "upgrade_one", upgrade_raises)
    monkeypatch.setattr(project_paths, "active", lambda: False)
    lines: list[str] = []
    finished: list[bool] = []
    exec_mgr = SimpleNamespace(add_auxiliary_job=lambda *_a, **_k: SimpleNamespace(job_id=3),
                               append_stdout=lambda _j, line: lines.append(line),
                               finish_job=lambda _j, ok: finished.append(ok))
    sources = SimpleNamespace(plan_db_migrations=lambda: ([("a", tmp_path / "a.sqlite")], [], [], []),
                              _registered_sqlite_paths=lambda: [])
    host = SimpleNamespace(input_source_mgr=sources, _ensure_execution_mgr=lambda: None, execution_mgr=exec_mgr,
                           _show_job=lambda *_a: None, execution_window=None,
                           wait_window=lambda _d: None, current_project="P")
    failures, copy_errors = sa.SourceActionsMixin._run_db_migrations_with_ui(host)
    assert finished == [False]
    assert "\nThe migration stopped: RuntimeError: the database is locked" in lines
    assert lines[-1] == "\nMigration finished with errors."
    assert (failures, copy_errors) == ([], [])
