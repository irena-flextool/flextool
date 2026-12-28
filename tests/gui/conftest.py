"""One X display per pytest-xdist worker for the Tk tests (``--run-gui -n N``).

The workers of one ``xvfb-run -a`` share its display, and with it the keyboard focus, the pointer and the window
stacking: the windows of one worker map under the pointer, take the focus and are destroyed while another worker's
test sends keys.  Beyond keys going to the wrong process, this crashes Tk 8.6.14 (a segmentation fault in
``focus -force``): when the X focus is on the root window (it reverts there when another process's focused window
dies), an Enter event gives a Tk application an *implicit* focus, and the LeaveNotify that ends it clears the
application's focus window but not the display's ``focusPtr``.  Destroying that window leaves ``focusPtr``
dangling, and the next ``focus -force`` reads the freed window (``TkSetFocusWin`` → ``FindDisplayFocusInfo``).
Tk's 8.6 branch after 8.6.14 clears ``focusPtr`` there too.

So each worker starts its own Xvfb (and openbox when the inherited display runs a window manager, as the CI job's
does) before any test module opens Tk, and points ``DISPLAY`` at it; a serial run (``-n 0``) keeps the display it
was given.  Without Xvfb installed the workers keep the shared display.

A test that needs the sv_ttk theme takes ``sv_ttk_root``: one themed Tk root per module, as the GUI has one per
process.  ``sv_ttk.set_theme`` sources the theme (``sv.tcl``, its theme and sprite files, the sprite sheets) into
each new Tk interpreter; a fresh root per test re-reads those files for every case, and on the Windows CI runners
such a read intermittently fails (``couldn't read file ".../sv_ttk/sv.tcl": No error``).

A test that opens a Tk window carries the ``gui`` marker: without it no CI job runs the test on a display (the shards
have none, the GUI job takes the marked tests only), so ``tk.Tk`` fails an unmarked test instead of leaving it skipped.

Every test module's leftover cyclic garbage is collected when the module ends, on the Tk (main) thread: a
``tkinter.Variable`` of a destroyed window collected later on a worker thread (the project hooks of
test_project_change_store_hooks.py, say) waits about a second per variable for a main loop that never runs.
"""
from __future__ import annotations

import gc
import os
import shutil
import subprocess
import time

import pytest

_SCREEN = "1280x1024x24"            # what xvfb-run -a gives
_started: list[subprocess.Popen] = []


def _has_window_manager(display: str) -> bool:
    """Whether an EWMH window manager runs on *display* (read with ``xprop``; no Tk on the inherited display)."""
    if not display or shutil.which("xprop") is None:
        return False
    try:
        out = subprocess.run(["xprop", "-display", display, "-root", "_NET_SUPPORTING_WM_CHECK"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0 and "window id" in out.stdout


def _start_xvfb() -> str:
    """Start an Xvfb on a free display number; returns its ``:N``."""
    read_end, write_end = os.pipe()
    try:
        server = subprocess.Popen(
            ["Xvfb", "-displayfd", str(write_end), "-screen", "0", _SCREEN, "-nolisten", "tcp"],
            pass_fds=(write_end,), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
    finally:
        os.close(write_end)
    _started.append(server)
    with os.fdopen(read_end) as reader:
        number = reader.readline().strip()        # written once the server accepts connections
    if not number.isdigit():
        raise pytest.UsageError("Xvfb did not start for this pytest worker")
    return f":{number}"


def _start_openbox(display: str) -> None:
    """Start openbox on *display* and wait until it has taken the screen."""
    env = {**os.environ, "DISPLAY": display}
    _started.append(subprocess.Popen(["openbox"], env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    deadline = time.monotonic() + 10
    while not _has_window_manager(display):
        if time.monotonic() >= deadline:
            raise pytest.UsageError(f"openbox did not start on {display} for this pytest worker")
        time.sleep(0.05)


@pytest.fixture(scope="module")
def sv_ttk_theme() -> str:
    """The sv_ttk theme of ``sv_ttk_root``; a module overrides this fixture for "light"."""
    return "dark"


@pytest.fixture(scope="module")
def sv_ttk_root(sv_ttk_theme):
    """One Tk root per module with the sv_ttk theme loaded and its fonts read, as the main window sets them up at
    startup (``sv_ttk.set_theme``, then ``scale_theme_fonts`` at 96 DPI).  Tests on it set their own fonts and
    styles; the root is the default root while it lives (no other root is open when a module's first test makes
    it)."""
    import tkinter as tk

    import sv_ttk

    from flextool.gui.platform_utils import scale_theme_fonts

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No display available: {exc}")
    try:
        sv_ttk.set_theme(sv_ttk_theme, root)
        scale_theme_fonts(root, 1.0)
        yield root
    finally:
        root.destroy()


@pytest.fixture
def open_window(tmp_path, monkeypatch):
    """``open_window(project=None, *, startup=False)`` → the real FlexTool window with *project* open, its working folder
    ``tmp_path`` (projects: ``window_kit.make_project``).

    Its start-up is left out (*startup* keeps it) and no process starts: queued runs wait, and what would run the child
    process of a job, the database editor or the system's program for a file fails the test unless the test puts its own
    there.  So does an error in a Tk callback, which Tk only prints."""
    import tkinter as tk
    import traceback

    from types import SimpleNamespace

    from flextool.gui.db_editor_integration import DbEditorManager
    from flextool.gui.execution_manager import ExecutionManager
    from flextool.gui.main_window import MainWindow, _outputs, _source_actions

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(ExecutionManager, "start", lambda self: None)

    windows: list[MainWindow] = []
    errors: list[str] = []

    def refuse(result):
        def started(*args, **_kwargs):
            errors.append(f"the window started a program: {args[1:] or args}")
            return result
        return started

    monkeypatch.setattr(ExecutionManager, "stream_child", refuse(1))
    monkeypatch.setattr(DbEditorManager, "open_database", refuse(SimpleNamespace(poll=lambda: 0, returncode=0)))
    monkeypatch.setattr(_outputs, "open_folder", refuse(None))
    for module in (_outputs, _source_actions):
        monkeypatch.setattr(module, "open_file_in_default_app", refuse(None))

    def open_(project: str | None = None, *, startup: bool = False) -> MainWindow:
        if not startup:
            monkeypatch.setattr(MainWindow, "_startup", lambda self: self._runtime_files_done.set())
        monkeypatch.setattr(MainWindow, "report_callback_exception",
                            lambda self, *exc: errors.append("".join(traceback.format_exception(*exc))))
        try:
            window = MainWindow()
        except tk.TclError as exc:
            pytest.skip(f"No display available: {exc}")
        windows.append(window)
        window.update()
        if project is not None:
            window._switch_project(project)
            window.update()
        return window

    yield open_
    for window in windows:
        try:
            exists = bool(window.winfo_exists())
        except tk.TclError:
            exists = False                      # the test closed it
        if exists:
            window._runtime_files_done.set()
            window._close_result_viewer()
            window.destroy()
        del window
    windows.clear()
    gc.collect()
    assert errors == [], "\n".join(errors)


@pytest.fixture(scope="module", autouse=True)
def _collect_garbage_on_the_tk_thread():
    """The garbage collector runs in whichever thread allocates: a worker thread of a window, or the timer that
    pytest-timeout starts for every test.  Tk aborts the process ("Tcl_AsyncDelete: async handler deleted by the wrong
    thread") when it frees an interpreter there.  So the collector is off while the tests of a module run, and this
    thread collects what the module left (its Tk roots are destroyed by now: this fixture is torn down after them)."""
    gc.disable()
    yield
    gc.collect()
    gc.enable()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item):
    """An unmarked test cannot make a Tk root, in its fixtures neither."""
    if item.get_closest_marker("gui") is not None:
        return (yield)
    import tkinter as tk

    init = tk.Tk.__init__

    def refuse(*_args, **_kwargs) -> None:
        pytest.fail("This test opens a Tk window: mark it with pytest.mark.gui, or no CI job runs it on a display.")

    tk.Tk.__init__ = refuse
    try:
        return (yield)
    finally:
        tk.Tk.__init__ = init


def pytest_configure(config: pytest.Config) -> None:
    if not os.environ.get("PYTEST_XDIST_WORKER") or not config.getoption("--run-gui", default=False):
        return
    if shutil.which("Xvfb") is None:
        return
    with_wm = _has_window_manager(os.environ.get("DISPLAY", "")) and shutil.which("openbox") is not None
    display = _start_xvfb()
    os.environ["DISPLAY"] = display
    os.environ.pop("XAUTHORITY", None)          # the inherited cookie is for the shared display
    if with_wm:
        _start_openbox(display)


def pytest_unconfigure(config: pytest.Config) -> None:
    while _started:
        process = _started.pop()                 # openbox before its display
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
