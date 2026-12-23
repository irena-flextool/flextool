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


def _editor_like_process(db: Path) -> subprocess.Popen:
    """A process whose command line reads like the editor FlexTool starts (``python ... -m <module> --
    sqlite:///<db>``) while it only sleeps: ``-c`` takes the program, the rest are its arguments."""
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "-m", MODULE, "--", f"sqlite:///{db}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_redetect_finds_an_editor_left_open_and_sees_it_close(tmp_path) -> None:
    """An editor started before this FlexTool (a restart) on ``a.sqlite``: the scan of the running processes records
    one open session for it, none for ``b.sqlite``, and a second scan adds no second one.  When the process ends the
    session closes and ``is_editor_running`` turns false."""
    a, b = tmp_path / "a.sqlite", tmp_path / "b.sqlite"
    a.write_bytes(b"")
    b.write_bytes(b"")
    editor = _editor_like_process(a)
    try:
        mgr = DbEditorManager()
        assert mgr.redetect([a, b]) == [a]
        assert mgr.redetect([a, b]) == []
        assert mgr.is_editor_running(a) and not mgr.is_editor_running(b)
        (session,) = mgr._sessions[a]
        assert session.process is None and session.found_process.pid == editor.pid
    finally:
        editor.kill()
        editor.wait(timeout=10)
    assert not mgr.is_editor_running(a)
    assert session.closed_at is not None


def test_only_editor_command_lines_count(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Of four processes naming ``a.sqlite``, the module run (as FlexTool starts it) and the ``spine-db-editor``
    script (as a user may, on Windows the ``.exe`` launcher) count; a plain Python program and a process FlexTool may
    not read do not."""
    import psutil

    db = tmp_path / "a.sqlite"
    url = f"sqlite:///{db}"

    class _Proc:
        def __init__(self, pid: int, name: str, cmdline: list[str] | None) -> None:
            self.pid, self.info, self._cmdline = pid, {"name": name}, cmdline

        def cmdline(self) -> list[str]:
            if self._cmdline is None:
                raise psutil.AccessDenied(self.pid)
            return self._cmdline

    procs = [
        _Proc(1, "python3", ["python3", "-P", "-m", MODULE, "--", url]),
        _Proc(2, "spine-db-editor.exe", [r"C:\venv\Scripts\spine-db-editor.exe", url]),
        _Proc(3, "python3", ["python3", "other.py", url]),
        _Proc(4, "python", None),
        _Proc(5, "bash", ["bash", "-c", f"spine-db-editor {url}"]),
    ]
    monkeypatch.setattr(db_editor_integration.psutil, "process_iter", lambda attrs: iter(procs))
    found = db_editor_integration.running_editor_databases()
    assert [(p.pid, path) for p, path in found] == [(1, db.resolve()), (2, db.resolve())]
