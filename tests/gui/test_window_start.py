"""The FlexTool window shows before the per-installation files are made, and restores its saved place.

By hand:
* ``ensure_runtime_files`` (stubbed: says "solver option files", then waits for the test) runs on a worker after
  the window is shown: the window is viewable while it waits; after half a second a line at the bottom names the
  step; when it ends the line says "…(first start): done." and goes after a while (0.3 s here).  (Before: it ran
  inside the window's constructor, 10 s or more on a first start with no window; then the line went without "done".)
* Refresh says "Refreshed hh:mm:ss" in the same line, at the time of the press.
* Closing the window while it runs waits for it to end (a database cut off half-written would stay broken).
* A saved main-window size of height 700 for this monitor layout is the window's (before: the settings were reset
  to defaults between reading and using them, and the window took the default height, the screen's less a margin).
  The width is at least the window's natural width, so it is not compared.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_window_start.py --run-gui -n 1
"""
from __future__ import annotations

import threading
import time
import tkinter as tk
from collections.abc import Iterator
from pathlib import Path

import pytest

from flextool.gui import main_window as main_window_module
from flextool.gui.data_models import GlobalSettings
from flextool.gui.settings_io import save_global_settings

pytestmark = pytest.mark.gui


def _pump(window: tk.Tk, seconds: float, until=lambda: False) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end and not until():
        window.update()
        time.sleep(0.02)


@pytest.fixture
def seeding(monkeypatch: pytest.MonkeyPatch) -> dict:
    """A stand-in ``ensure_runtime_files`` that reports one step and waits for ``release``."""
    import flextool.update_flextool as uf

    state = {"release": threading.Event(), "started": threading.Event(), "thread": None}

    def _ensure(progress=None, **_kw):
        state["thread"] = threading.current_thread()
        state["started"].set()
        progress("solver option files")
        state["release"].wait(30)

    monkeypatch.setattr(uf, "ensure_runtime_files", _ensure)
    return state


@pytest.fixture
def window_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    for name in ("_check_polars_async", "_show_project_dialog_if_needed"):
        monkeypatch.setattr(main_window_module.MainWindow, name, lambda self: None)
    (tmp_path / "projects").mkdir()
    made: list[main_window_module.MainWindow] = []

    def make() -> main_window_module.MainWindow:
        try:
            window = main_window_module.MainWindow()
        except tk.TclError:
            pytest.skip("No display available")
        made.append(window)
        return window

    yield make
    for window in made:
        try:
            window._runtime_files_done.set()
            window.destroy()
        except tk.TclError:
            pass


def test_the_window_shows_while_the_files_are_made(window_factory, seeding: dict, monkeypatch):
    from flextool.gui.main_window import _startup

    monkeypatch.setattr(_startup, "FIRST_START_DONE_MS", 300)
    window = window_factory()
    _pump(window, 5, until=lambda: window.winfo_viewable() and seeding["started"].is_set())
    assert window.winfo_viewable()
    assert seeding["thread"] is not threading.main_thread()
    assert not window._runtime_files_done.is_set()

    _pump(window, 0.8)  # past the half second
    label = window._status_line
    assert label.winfo_ismapped()
    assert "solver option files" in label.cget("text")

    seeding["release"].set()
    _pump(window, 5, until=lambda: label.cget("text").endswith("done."))
    assert window._runtime_files_done.is_set()
    assert label.cget("text") == "Setting up FlexTool's files in this folder (first start): done."
    assert label.winfo_ismapped()
    _pump(window, 5, until=lambda: not label.winfo_ismapped())
    assert not label.winfo_ismapped()


def test_refresh_says_when(window_factory, seeding: dict, monkeypatch):
    from datetime import datetime as real_datetime

    from flextool.gui.main_window import _source_actions

    class _At(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime(2026, 12, 23, 14, 5, 9)

    seeding["release"].set()
    window = window_factory()
    _pump(window, 5, until=window._runtime_files_done.is_set)
    monkeypatch.setattr(_source_actions, "datetime", _At)
    window.input_source_mgr = object()
    monkeypatch.setattr(window, "_refresh_input_sources", lambda trigger=None: None)
    window._on_refresh_sources()
    window.update()
    assert window._status_line.cget("text") == "Refreshed 14:05:09"
    assert window._status_line.winfo_ismapped()


def test_closing_waits_for_the_files(window_factory, seeding: dict):
    window = window_factory()
    _pump(window, 5, until=seeding["started"].is_set)
    threading.Timer(0.5, seeding["release"].set).start()
    window._wait_for_runtime_files()
    assert window._runtime_files_done.is_set()


def test_the_saved_place_is_restored(tmp_path: Path, window_factory, seeding: dict):
    from flextool.gui.ui_metrics import monitor_signature

    seeding["release"].set()
    probe = tk.Tk()
    try:
        signature = monitor_signature(probe)
    finally:
        probe.destroy()
    save_global_settings(tmp_path / "projects", GlobalSettings(main_window_geometry={signature: "1180x700+37+41"}))
    window = window_factory()
    _pump(window, 5, until=window.winfo_viewable)
    window.update_idletasks()
    assert window.geometry().split("+")[0].endswith("x700"), window.geometry()
