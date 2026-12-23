"""The GUI's Spine DB editor launch uses the current interpreter, not PATH.

``flextool-gui`` started from a venv that is not activated
(``.venv/bin/flextool-gui``) has no venv ``bin`` on PATH, so a
``shutil.which("spine-db-editor")`` lookup reported the editor missing
even though Spine Toolbox was installed (and importable) in that venv.
Every launcher now runs ``<sys.executable> -m
spinetoolbox.spine_db_editor.main <url>...`` after checking that
``spinetoolbox`` is importable.

No window is ever opened: ``subprocess.Popen`` is replaced by a recorder,
and Spine Toolbox is a stub package on ``sys.path`` (so the tests also
run where Spine Toolbox is not installed).
"""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from flextool.cli import cmd_open_results_db
from flextool.gui import db_editor_integration, platform_utils
from flextool.gui.db_editor_integration import DbEditorManager

MODULE = "spinetoolbox.spine_db_editor.main"


class _FakeProc:
    """Stands in for a running editor process."""

    def __init__(self, argv, **kwargs) -> None:
        self.argv = list(argv)
        self.kwargs = kwargs
        self.returncode = None

    def poll(self):
        return self.returncode


@pytest.fixture
def popen_calls(monkeypatch: pytest.MonkeyPatch) -> list[_FakeProc]:
    calls: list[_FakeProc] = []

    def fake_popen(argv, **kwargs):
        proc = _FakeProc(argv, **kwargs)
        calls.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    return calls


@pytest.fixture
def toolbox_stub_no_path(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spine Toolbox importable (stub package) while PATH has no
    ``spine-db-editor`` at all — the non-activated-venv situation."""
    pkg = tmp_path / "site" / "spinetoolbox"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for name in list(sys.modules):
        if name == "spinetoolbox" or name.startswith("spinetoolbox."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    importlib.invalidate_caches()
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))


@pytest.fixture
def toolbox_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "spinetoolbox" or name.startswith("spinetoolbox."):
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_argv_is_current_interpreter_module() -> None:
    assert platform_utils.spine_db_editor_argv("sqlite:///a.sqlite") == [
        sys.executable, "-P", "-m", MODULE, "--", "sqlite:///a.sqlite"]
    assert platform_utils.spine_db_editor_argv(
        ["sqlite:///a.sqlite", "sqlite:///b.sqlite"]) == [
        sys.executable, "-P", "-m", MODULE, "--", "sqlite:///a.sqlite",
        "sqlite:///b.sqlite"]


def test_cli_launcher_shares_the_gui_argv() -> None:
    urls = ["sqlite:///a.sqlite", "sqlite:///b.sqlite"]
    assert (cmd_open_results_db._build_launch_argv(urls)
            == platform_utils.spine_db_editor_argv(urls))


def test_manager_launches_without_editor_on_path(
        toolbox_stub_no_path, popen_calls, tmp_path) -> None:
    mgr = DbEditorManager()
    db_path = tmp_path / "input.sqlite"
    proc = mgr.open_database("sqlite:///input.sqlite", db_path)
    try:
        assert proc is not None, "launch refused although spinetoolbox imports"
        assert [p.argv for p in popen_calls] == [
            [sys.executable, "-P", "-m", MODULE, "--", "sqlite:///input.sqlite"]]
        # Process tracking (by the database's path) and launch-log capture are kept.
        assert mgr.is_editor_running(db_path)
        # Another file of the same name (an external source, another project's results.sqlite) is not open.
        assert not mgr.is_editor_running(tmp_path / "elsewhere" / "input.sqlite")
        assert popen_calls[0].kwargs.get("stderr") == subprocess.STDOUT
        assert proc in mgr._launch_logs
    finally:
        if proc is not None:
            mgr.read_launch_output(proc)  # removes the launch log


def test_manager_opens_several_urls_in_one_editor(
        toolbox_stub_no_path, popen_calls, tmp_path) -> None:
    mgr = DbEditorManager()
    urls = ["sqlite:///a.sqlite", "sqlite:///b.sqlite"]
    proc = mgr.open_database(urls, tmp_path / "a.sqlite")
    try:
        assert proc is not None
        assert popen_calls[0].argv == [sys.executable, "-P", "-m", MODULE, "--", *urls]
    finally:
        if proc is not None:
            mgr.read_launch_output(proc)


def test_manager_warns_when_toolbox_not_importable(
        toolbox_missing, popen_calls, caplog) -> None:
    mgr = DbEditorManager()
    with caplog.at_level("WARNING", logger=db_editor_integration.__name__):
        assert mgr.open_database("sqlite:///x.sqlite", Path("x.sqlite")) is None
    assert popen_calls == []
    assert "spinetoolbox" in caplog.text and sys.executable in caplog.text
    assert not mgr.is_editor_running(Path("x.sqlite"))


def test_opened_since_follows_the_editor_sessions(toolbox_stub_no_path, popen_calls, tmp_path) -> None:
    """A database counts as opened since a time when an editor session of it was open at any moment from then on:
    opened later, still open, or closed later.  Times by hand around 10:00."""
    from datetime import datetime

    def at(hour: int, minute: int) -> datetime:
        return datetime(2026, 12, 23, hour, minute)

    mgr = DbEditorManager()
    before, after, open_, launched = (tmp_path / f"{n}.sqlite" for n in ("before", "after", "open", "launched"))
    mgr.close_session(mgr.record_open(before, at(9, 50)), at(9, 55))
    mgr.close_session(mgr.record_open(after, at(10, 1)), at(10, 2))
    mgr.record_open(open_, at(9, 50))
    proc = mgr.open_database("sqlite:///launched.sqlite", launched)
    try:
        paths = [before, after, open_, launched]
        assert mgr.opened_since(at(10, 0), paths) == [after, open_, launched]
        assert mgr.opened_since(at(10, 3), paths[:3]) == [open_]
        # The launched editor ends: FlexTool sees it closed now, so it was open after 10:00 but not after now.
        popen_calls[0].returncode = 0
        assert mgr.opened_since(at(10, 0), [launched]) == [launched]
        assert not mgr.is_editor_running(launched)
        assert mgr.opened_since(datetime.now().replace(year=2100), [launched]) == []
    finally:
        mgr.read_launch_output(proc)
