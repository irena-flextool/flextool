"""Every modal dialog takes its grab only once it is viewable (``ModalGrab``).

On a real window manager a Toplevel is mapped some time after it is created; ``grab_set`` before that raises
``TclError`` ("grab failed: window not viewable"), which escaped the dialog's constructor, so the dialog silently
did nothing.  xvfb maps at once and hides it, so here ``grab_set`` raises on a window that is not viewable, as a
window manager makes it, and records the windows it was called on.  Each dialog must open, take its grab once
viewable and never call ``grab_set`` earlier.  A static check keeps ``grab_set`` in ``_modal_base.py`` only.

Run headless, never on the owner's display:
    xvfb-run -a python -m pytest tests/gui/test_dialog_grabs.py --run-gui -n 0
"""
from __future__ import annotations

import ast
import gc
import time
import tkinter as tk
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tests.gui.assistant.tk_helpers import pump

REPO = Path(__file__).resolve().parents[2]


def test_only_modal_grab_calls_grab_set() -> None:
    """``grab_set`` is called in ``flextool/gui/dialogs/_modal_base.py`` only: every other dialog goes through
    ``ModalGrab``, which waits until the dialog is viewable and hands the grab back when a dialog over it closes."""
    allowed = REPO / "flextool" / "gui" / "dialogs" / "_modal_base.py"
    found = []
    for path in sorted((REPO / "flextool").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if path == allowed:
            assert "grab_set" in source
            continue
        if "grab_set" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "grab_set"):
                found.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert found == []


@pytest.fixture(scope="module")
def root() -> Iterator[tk.Tk]:
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("No display available")
    window.withdraw()
    yield window
    try:
        window.destroy()
    except tk.TclError:
        pass
    del window
    gc.collect()


@pytest.fixture
def host(root: tk.Tk) -> Iterator[tk.Toplevel]:
    window = tk.Toplevel(root)
    window.geometry("900x700+50+50")
    window.update()
    pump(window, lambda: bool(window.winfo_viewable()))
    yield window
    try:
        window.destroy()
    except tk.TclError:
        pass


@pytest.fixture
def window_manager_grab(monkeypatch) -> list[tuple[str, bool]]:
    """``grab_set`` as on a real window manager: it raises on a window that is not viewable yet.  Returns the
    ``(window class, viewable)`` of every call."""
    calls: list[tuple[str, bool]] = []
    original = tk.Misc.grab_set

    def grab_set(self: tk.Misc) -> None:
        viewable = bool(self.winfo_viewable())
        calls.append((type(self).__name__, viewable))
        if not viewable:
            raise tk.TclError("grab failed: window not viewable")
        original(self)

    monkeypatch.setattr(tk.Misc, "grab_set", grab_set)
    return calls


def _check_dialog(host: tk.Toplevel, cls: type, open_dialog: Callable[[], object], timeout: float = 10.0) -> None:
    """Open a dialog of *cls* over *host* (its constructor may wait in ``wait_window``); once it is viewable and
    holds the grab, close it as the window's close button does."""
    state: dict[str, object] = {"held": False, "done": False}
    deadline = time.monotonic() + timeout

    def poll() -> None:
        dialogs = [w for w in host.winfo_children() if isinstance(w, cls)]
        dialog = dialogs[-1] if dialogs else None
        if dialog is not None and dialog.winfo_viewable() and dialog.grab_current() is dialog:
            state["held"] = True
            state["dialog"] = dialog
            _close(dialog)
            state["done"] = True
            return
        if time.monotonic() > deadline:
            for d in dialogs:
                d.destroy()
            state["done"] = True
            return
        host.after(20, poll)

    host.after(20, poll)
    open_dialog()
    pump(host, lambda: bool(state["done"]), timeout=timeout + 2)
    assert state["held"], f"{cls.__name__} never held its grab"
    # Closed: its Tk variables are retired on the Tk thread (unset, ``_tk`` None), so a garbage collection on a
    # worker thread later never calls Tcl for them (dialogs/_modal_base.py, retire_on_destroy).
    live = [name for name, value in vars(state["dialog"]).items()
            if isinstance(value, tk.Variable) and getattr(value, "_tk", None) is not None]
    assert live == [], f"{cls.__name__} left Tk variables unretired: {live}"


def _close(dialog: tk.Toplevel) -> None:
    command = dialog.protocol("WM_DELETE_WINDOW")
    if command:
        dialog.tk.call(command)
    try:
        if dialog.winfo_exists():
            dialog.destroy()
    except tk.TclError:
        pass


def _cases(tmp_path: Path) -> dict[str, tuple[type, Callable[[tk.Misc], object]]]:
    from flextool.gui.data_models import ProjectSettings
    from flextool.gui.dialogs.add_dialog import AddDialog
    from flextool.gui.dialogs.file_picker import FilePickerDialog
    from flextool.gui.dialogs.group_picker import GroupPickerDialog
    from flextool.gui.dialogs.local_solver_settings_dialog import LocalSolverSettingsDialog
    from flextool.gui.dialogs.migration_progress_dialog import MigrationProgressDialog
    from flextool.gui.dialogs.plot_dialog import PlotDialog
    from flextool.gui.dialogs.plot_settings_picker import ColorPickerDialog
    from flextool.gui.dialogs.project_dialog import ProjectDialog
    from flextool.gui.dialogs.project_package_dialog import ExportDialog, ImportDialog
    from flextool.gui.dialogs.update_dialog import UpdateDialog

    project = tmp_path / "project"
    project.mkdir()
    return {
        "project": (ProjectDialog, lambda h: ProjectDialog(h)),
        "plot": (PlotDialog, lambda h: PlotDialog(h, project, ProjectSettings())),
        "group_picker": (GroupPickerDialog, lambda h: GroupPickerDialog(h, [{"name": "g1"}, {"name": "g2"}], [])),
        "file_picker": (FilePickerDialog, lambda h: FilePickerDialog(h, initialdir=tmp_path)),
        "update": (UpdateDialog, lambda h: UpdateDialog(
            h, version="1.0", install_description="a test install", is_git=False, blockers_fn=list,
            check_on_startup=False, update_available=None, check_fn=lambda: False,
            post_to_main=lambda *a, **k: None)),
        "add": (AddDialog, lambda h: AddDialog(h, project)),
        "project_export": (ExportDialog, lambda h: ExportDialog(h, project, solver_config_dir=[],
                                                                target_dir=tmp_path / "out")),
        "project_import": (ImportDialog, lambda h: ImportDialog(h, tmp_path)),
        "local_solver_settings": (LocalSolverSettingsDialog, lambda h: LocalSolverSettingsDialog(h)),
        "migration_progress": (MigrationProgressDialog, lambda h: MigrationProgressDialog(h)),
        "colour_picker": (ColorPickerDialog, lambda h: ColorPickerDialog(h, "coal", "#212121", "#777777", True)),
    }


_NAMES = ("project", "plot", "group_picker", "file_picker", "update", "add", "project_export", "project_import",
          "local_solver_settings", "migration_progress", "colour_picker")


@pytest.mark.gui
@pytest.mark.parametrize("name", _NAMES)
def test_dialog_takes_its_grab_once_viewable(name, host, window_manager_grab, tmp_path) -> None:
    cls, factory = _cases(tmp_path)[name]
    _check_dialog(host, cls, lambda: factory(host))
    own = [viewable for window, viewable in window_manager_grab if window == cls.__name__]
    assert own and all(own), own


@pytest.mark.gui
def test_a_picker_over_a_dialog_gives_its_grab_back(host, window_manager_grab, tmp_path) -> None:
    """The file picker opened from the project import dialog takes the grab; closing it gives the grab back to the
    import dialog (``ModalGrab``'s stack, no hand-written re-grab)."""
    from flextool.gui.dialogs.file_picker import FilePickerDialog
    from flextool.gui.dialogs.project_package_dialog import ImportDialog

    dialog = ImportDialog(host, tmp_path)
    try:
        pump(host, lambda: dialog.grab_current() is dialog, timeout=5)
        picker_held: list[bool] = []

        def close_picker() -> None:
            pickers = [w for w in dialog.winfo_children() if isinstance(w, FilePickerDialog)]
            if pickers and pickers[-1].winfo_viewable() and pickers[-1].grab_current() is pickers[-1]:
                picker_held.append(True)
                _close(pickers[-1])
                return
            dialog.after(20, close_picker)

        dialog.after(20, close_picker)
        dialog._browse()
        assert picker_held == [True]
        pump(host, lambda: dialog.grab_current() is dialog, timeout=5)
    finally:
        _close(dialog)


@pytest.mark.gui
def test_a_check_that_cannot_tell_says_so_and_turns_update_off(host) -> None:
    """The Check button with no network: the check gives ``None`` (could not tell).  The dialog says it could
    not check and turns Update off (it would otherwise run ``git pull`` or ``pip`` on a guess); a check that raises
    reads the same.  A conclusive ``False`` says "up to date" with Update off; ``True`` turns it on.

    The worker thread must not be the one that collects the garbage of earlier tests: a Tk image or variable
    deleted there waits for a Tk main loop the test does not run (about a second each, then ``RuntimeError``),
    so the result could miss the 5 s wait under a loaded parallel run.  ``gc.collect()`` on this thread first."""
    from flextool.gui.dialogs.update_dialog import UpdateDialog

    def offline():
        raise OSError("offline")

    cannot = ("Status: could not check for updates (offline, or no answer from the server).  "
              "Update is off until a check finds a newer version.", "disabled", False)
    for check, expected in ((lambda: None, cannot), (offline, cannot),
                            (lambda: False, ("Status: you are up to date.", "disabled", False)),
                            (lambda: True, ("Status: a newer version is available.", "normal", True))):
        posted: list = []          # the worker posts its result; the test's main loop applies it (as the window)
        dlg = UpdateDialog(host, version="1.0", install_description="a test install", is_git=False,
                           blockers_fn=list, newest_fn=dict, check_on_startup=False, update_available=None, check_fn=check,
                           post_to_main=lambda fn, *a: posted.append((fn, a)))
        try:
            # Not checked yet (the startup check is off): Update is on.
            assert (str(dlg._update_btn.cget("state")), dlg.can_update) == ("normal", True)
            gc.collect()
            dlg._on_check()
            deadline = time.monotonic() + 5
            while not posted and time.monotonic() < deadline:
                time.sleep(0.01)
            fn, args = posted.pop()
            fn(*args)
            host.update()
            assert (dlg._status_var.get(), str(dlg._update_btn.cget("state")), dlg.can_update) == expected
        finally:
            dlg.destroy()
