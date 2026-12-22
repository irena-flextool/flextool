"""How ``settings_io`` writes and reads the GUI's settings files.

* Saves from two threads sharing one settings object (a job's worker recording a scenario's peak memory, the Tk
  thread saving a ticked scenario) never leave a file that loads as defaults; a reader during the saves always reads
  a whole file.
* A save that would write the bytes the file holds leaves the file untouched.
* A file that cannot be parsed is kept as ``<name>.damaged-<date-time>``, logged and reported (``on_unreadable``);
  one that cannot be read at all is not saved over.
* The shared atomic writer: no temp file left, the target replaced whole.
"""
from __future__ import annotations

import random
import threading
from pathlib import Path

import pytest
import yaml

from flextool._atomic_write import write_text_atomic
from flextool.gui import settings_io
from flextool.gui.data_models import GlobalSettings, ProjectSettings, ScenarioRun
from flextool.gui.settings_io import (
    SETTINGS_LOCK,
    load_global_settings,
    load_project_settings,
    save_global_settings,
    save_project_settings,
)
from flextool.project_paths import settings_file

TYPO = "external_refs: [\n"   # an unclosed flow sequence: not YAML


def _project(tmp_path: Path) -> tuple[Path, ProjectSettings]:
    project = tmp_path / "proj"
    project.mkdir()
    settings = ProjectSettings()
    settings.external_refs = {"ext": "/data/model.sqlite"}
    save_project_settings(project, settings)
    return project, settings


def test_saves_from_two_threads_and_a_reader_never_see_a_broken_file(tmp_path):
    # By hand: each save writes a whole file and replaces the old one under one lock, so every load (during and
    # after the saves) finds the mapping with external_refs == {"ext": "/data/model.sqlite"}; the final file holds
    # both threads' last changes: 30 history rows and 30 ticked scenarios.
    project, settings = _project(tmp_path)
    for i in range(50):         # a file of some size: each save takes a few milliseconds
        settings.scenario_resource_history[f"old_{i}"] = ScenarioRun(peak_rss_mb=1.0, runtime_s=1.0, last_run="x")
    rounds = 30
    rng = random.Random(7)
    delays = [[rng.uniform(0, 0.004) for _ in range(rounds)] for _ in range(2)]
    stop = threading.Event()
    unreadable: list[str] = []
    seen_refs: list[dict] = []

    def worker() -> None:       # as ExecutionManager._record_scenario_peak
        for i in range(rounds):
            stop.wait(delays[0][i])
            with SETTINGS_LOCK:
                settings.scenario_resource_history[f"run_{i}"] = ScenarioRun(peak_rss_mb=float(i), runtime_s=1.0,
                                                                             last_run="t")
                save_project_settings(project, settings)

    def tk_thread() -> None:    # a ticked scenario saved on the Tk thread
        for i in range(rounds):
            stop.wait(delays[1][i])
            settings.checked_executed_scenarios.append(f"1|s{i}")
            save_project_settings(project, settings)

    def reader() -> None:
        while not stop.is_set():
            loaded = load_project_settings(project, on_unreadable=lambda reason, _copy: unreadable.append(reason))
            seen_refs.append(loaded.external_refs)

    threads = [threading.Thread(target=f) for f in (worker, tk_thread)]
    read = threading.Thread(target=reader)
    read.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    read.join()
    assert unreadable == []
    assert seen_refs and all(refs == {"ext": "/data/model.sqlite"} for refs in seen_refs)
    final = load_project_settings(project)
    assert sum(k.startswith("run_") for k in final.scenario_resource_history) == rounds
    assert len(final.checked_executed_scenarios) == rounds
    assert not list(project.glob("*.tmp"))


def test_an_unchanged_save_leaves_the_file_untouched(tmp_path):
    project, settings = _project(tmp_path)
    path = settings_file(project)
    path.write_text("# kept\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    before = path.read_bytes()
    save_project_settings(project, load_project_settings(project))
    # The comment makes the text differ, so this save writes (comments are not kept) ...
    assert path.read_bytes() != before
    written = path.read_bytes()
    mtime = path.stat().st_mtime_ns
    save_project_settings(project, load_project_settings(project))
    # ... and the next one, with the same settings, writes nothing.
    assert path.read_bytes() == written and path.stat().st_mtime_ns == mtime


def test_a_damaged_project_file_is_kept_and_reported(tmp_path, caplog):
    project, _settings = _project(tmp_path)
    path = settings_file(project)
    damaged = path.read_text(encoding="utf-8") + TYPO
    path.write_text(damaged, encoding="utf-8")
    reports: list[tuple[str, Path | None]] = []
    loaded = load_project_settings(project, on_unreadable=lambda reason, copy: reports.append((reason, copy)))
    # Defaults, said loudly: one report naming the kept copy, which holds the damaged bytes; a warning in the log.
    assert loaded.external_refs == {}
    assert len(reports) == 1
    reason, copy = reports[0]
    assert reason.startswith("it is not valid YAML")
    assert copy is not None and copy.name.startswith(f"{path.name}.damaged-")
    assert copy.read_text(encoding="utf-8") == damaged
    assert any("cannot be read" in r.getMessage() for r in caplog.records)
    # A second load of the same bytes makes no second copy.
    load_project_settings(project, on_unreadable=lambda reason, copy: reports.append((reason, copy)))
    assert reports[1][1] == copy
    assert sorted(project.glob(f"{path.name}.damaged-*")) == [copy]
    # A save then writes the defaults; the copy stays.
    save_project_settings(project, loaded)
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["external_refs"] == {}
    assert copy.read_text(encoding="utf-8") == damaged


@pytest.mark.parametrize("content, reason", [
    ("- a\n- b\n", "it does not hold a mapping of settings"),
    (b"\xff\xfe not text", "it is not UTF-8 text"),
])
def test_other_unreadable_contents(tmp_path, content, reason):
    project, _settings = _project(tmp_path)
    path = settings_file(project)
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    reports: list[str] = []
    assert load_project_settings(project, on_unreadable=lambda r, _c: reports.append(r)) == ProjectSettings()
    assert len(reports) == 1 and reports[0].startswith(reason)


def test_a_file_that_cannot_be_opened_is_not_saved_over(tmp_path, monkeypatch):
    project, settings = _project(tmp_path)
    path = settings_file(project)
    before = path.read_bytes()
    real = Path.read_bytes

    def refused(self: Path) -> bytes:
        if self == path:
            raise PermissionError(13, "Permission denied")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", refused)
    reports: list[tuple[str, Path | None]] = []
    loaded = load_project_settings(project, on_unreadable=lambda reason, copy: reports.append((reason, copy)))
    assert loaded == ProjectSettings()
    assert reports == [("it could not be opened (Permission denied)", None)]
    save_project_settings(project, loaded)
    assert real(path) == before                       # the defaults were not written over it
    monkeypatch.setattr(Path, "read_bytes", real)
    assert load_project_settings(project).external_refs == {"ext": "/data/model.sqlite"}
    save_project_settings(project, loaded)            # read again: saved as usual
    assert load_project_settings(project).external_refs == {}


def test_a_damaged_global_file_is_kept(tmp_path):
    save_global_settings(tmp_path, GlobalSettings(theme="light"))
    path = tmp_path / settings_io.GLOBAL_SETTINGS_FILENAME
    path.write_text(path.read_text(encoding="utf-8") + TYPO, encoding="utf-8")
    assert load_global_settings(tmp_path) == GlobalSettings()
    assert len(list(tmp_path.glob(f"{path.name}.damaged-*"))) == 1


def test_write_text_atomic_replaces_the_whole_file(tmp_path):
    target = tmp_path / "sub" / "page.md"
    write_text_atomic(target, "one\r\ntwo\n")
    assert target.read_bytes() == b"one\ntwo\n"
    write_text_atomic(target, "three\n")
    assert target.read_bytes() == b"three\n"
    assert sorted(p.name for p in target.parent.iterdir()) == ["page.md"]
