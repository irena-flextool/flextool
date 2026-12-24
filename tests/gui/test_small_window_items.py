"""Small FlexTool-window behaviours, Tk-free (values by hand in each test):

* a workbook opened with Edit and saved is "editing" only until a check finds its modification time unchanged;
* the Png settings list of configurations reads a bare plot entry by the engine's rule (any plot field);
* the executed list sorts its ``DD.MM.YY HH:MM`` times as times;
* a time limit written as a float in settings.yaml is rounded to whole seconds;
* "OS theme" is the desktop's light or dark;
* the Result viewer finds a plot configuration file as the runs do (relative to the working folder) and says in
  the log when it is missing;
* the Spine DB editor's launch output is read as UTF-8.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from flextool._resources import package_data_path


def test_an_edited_workbook_is_editing_until_its_saves_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Edit at mtime m0 → not editing; saved (m1) → editing; checked again without a save → not editing (before:
    editing for the rest of the session, its scenarios gone)."""
    from flextool.gui import input_sources
    from flextool.gui.data_models import ProjectSettings

    monkeypatch.setattr(input_sources.sys, "platform", "linux")
    book = tmp_path / "input_sources" / "model.xlsx"
    book.parent.mkdir()
    book.write_bytes(b"x")
    os.utime(book, (1_000_000, 1_000_000))
    mgr = input_sources.InputSourceManager(tmp_path, ProjectSettings())
    mgr.mark_as_editing(book)
    assert mgr._check_lock(book) is False
    os.utime(book, (1_000_100, 1_000_100))
    assert mgr._check_lock(book) is True
    assert mgr._check_lock(book) is False
    os.utime(book, (1_000_200, 1_000_200))
    assert mgr._check_lock(book) is True


def test_a_bare_plot_entry_is_the_default_configuration(tmp_path: Path):
    """``plot_name`` not first: still a bare entry, so the list is ``['default']`` (before: its two field names)."""
    from flextool.gui.config_parser import parse_plot_configs

    path = tmp_path / "plots.yaml"
    path.write_text("plots:\n  unit_outputNode_dt_ee:\n    map_dimensions_for_plots: [ut_l]\n"
                    "    plot_name: My flows\n  node_dt_e:\n    chunks: {plot_name: A}\n", encoding="utf-8")
    assert parse_plot_configs(path) == ["chunks", "default"]


def test_the_executed_list_sorts_times_as_times():
    """22.12.26 09:00 < 05.01.27 10:00 < 06.01.27 08:00; a row without a time first (as text: 05 < 06 < 22)."""
    from flextool.gui.main_window._trees import TreesMixin

    rows = {"a": ("", "1", "x", "", "05.01.27 10:00"), "b": ("", "1", "y", "", "22.12.26 09:00"),
            "c": ("", "2", "z", "", "06.01.27 08:00"), "d": ("", "2", "w", "", "")}

    class Tree:
        def __init__(self):
            self.order = list(rows)

        def get_children(self):
            return list(self.order)

        def item(self, iid, _what):
            return rows[iid]

        def move(self, iid, _parent, index):
            self.order.remove(iid)
            self.order.insert(index, iid)

    tree = Tree()
    TreesMixin._sort_tree_items(None, tree, col_index=4, numeric=False, by_time=True)
    assert tree.order == ["d", "b", "a", "c"]
    # By source number, then time: source 1 (b 22.12.26, a 05.01.27), source 2 (d none, c 06.01.27).
    TreesMixin._sort_tree_items(None, tree, col_index=1, numeric=True, secondary_col=4)
    assert tree.order == ["b", "a", "d", "c"]


@pytest.mark.parametrize(("written", "loaded"), [("3600.0", 3600), ("90.4", 90), ("120", 120), ("-5.0", 0)])
def test_a_time_limit_written_as_a_float_is_whole_seconds(tmp_path: Path, written: str, loaded: int):
    from flextool.gui.settings_io import load_project_settings

    (tmp_path / "settings.yaml").write_text(f"solver_time_limit: {written}\n", encoding="utf-8")
    assert load_project_settings(tmp_path).solver_time_limit == loaded


def test_os_theme_is_the_desktop_theme(monkeypatch: pytest.MonkeyPatch):
    from flextool.gui import platform_utils

    monkeypatch.setattr(platform_utils, "_OS_THEME", [])
    monkeypatch.setattr(platform_utils, "_os_light_theme", lambda: True)
    assert platform_utils.resolve_theme("os") == "light"
    assert platform_utils.resolve_theme("dark") == "dark"
    monkeypatch.setattr(platform_utils, "_OS_THEME", [])
    monkeypatch.setattr(platform_utils, "_os_light_theme", lambda: None)  # unreadable: dark, as before
    assert platform_utils.resolve_theme("os") == "dark"


def test_the_viewer_finds_the_plot_configuration_as_the_runs_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                caplog: pytest.LogCaptureFixture):
    """Stored ``projects/P/mine.yaml`` (relative to the working folder, as the Png settings dialog stores it): the
    viewer reads that file (before: the bundled one, since it looked in the project folder).  A user's own
    ``projects/P/default_plots.yaml`` is that file, not the bundled one.  A missing file: the bundled one and a
    warning naming the file."""
    from flextool.gui.result_viewer import ResultViewer

    monkeypatch.chdir(tmp_path)
    (tmp_path / "projects" / "P").mkdir(parents=True)
    for name in ("mine.yaml", "default_plots.yaml"):
        (tmp_path / "projects" / "P" / name).write_text("plots: {}\n", encoding="utf-8")
    host = SimpleNamespace(_project_path=tmp_path / "projects" / "P")
    resolve = ResultViewer._resolve_config_path
    assert resolve(host, "projects/P/mine.yaml") == tmp_path / "projects" / "P" / "mine.yaml"
    assert resolve(host, "projects/P/default_plots.yaml") == tmp_path / "projects" / "P" / "default_plots.yaml"
    bundled = package_data_path("schemas/default_plots.yaml")
    assert resolve(host, "templates/default_plots.yaml") == bundled
    with caplog.at_level(logging.WARNING):
        assert resolve(host, "projects/P/gone.yaml") == bundled
    assert any("gone.yaml does not exist" in r.getMessage() for r in caplog.records)


def test_the_db_editor_launch_output_is_read_as_utf8(tmp_path: Path):
    from flextool.gui.db_editor_integration import DbEditorManager

    mgr = DbEditorManager()
    proc = object()
    log = tmp_path / "launch.log"
    log.write_bytes("päivä ✓\n".encode("utf-8"))
    mgr._launch_logs[proc] = log
    assert mgr.read_launch_output(proc) == "päivä ✓\n"
    assert not log.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="the stub child is a POSIX shell script")
def test_the_db_editor_child_is_asked_for_utf8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from flextool.gui import db_editor_integration

    # An editor that crashed at launch (exit 1): the window reads the launch output only of such a child, and the
    # manager discards a cleanly ended child's output (were it read, the test would race that discard).
    script = tmp_path / "editor.sh"
    script.write_text('#!/bin/sh\necho "$PYTHONIOENCODING"\nexit 1\n', encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setattr(db_editor_integration, "spine_toolbox_available", lambda: True)
    monkeypatch.setattr(db_editor_integration, "spine_db_editor_argv", lambda _url: [str(script)])
    mgr = db_editor_integration.DbEditorManager()
    proc = mgr.open_database("sqlite:///x.sqlite", tmp_path / "x.sqlite")
    assert proc.wait(timeout=30) == 1
    assert mgr.read_launch_output(proc).strip() == "utf-8"
