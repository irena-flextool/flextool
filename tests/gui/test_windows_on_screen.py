"""Every FlexTool window opens inside the screen: ``ui_metrics.fit_to_screen`` sizes and places it on its first show.

The work area is set to 1000 x 700 at (0, 0) (``monitor_work_area`` patched): smaller than several windows ask
for, so a window that is not fitted runs off it.  A fitted window's frame stays inside: left and top at least 0,
right edge (size plus the frame's border) at most 1000, bottom (size plus the two-line frame) at most 700.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_windows_on_screen.py
--run-gui -n 1
"""
from __future__ import annotations

import ast
import re
import time
import tkinter as tk
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tests.gui.assistant.tk_helpers import pump

pytestmark = pytest.mark.gui

REPO = Path(__file__).resolve().parents[2]
AREA = (0, 0, 1000, 700)


@pytest.fixture
def small_screen(monkeypatch: pytest.MonkeyPatch) -> tuple[int, int, int, int]:
    from flextool.gui import ui_metrics

    monkeypatch.setattr(ui_metrics, "monitor_work_area", lambda window, probe=True: AREA)
    return AREA


@pytest.fixture
def host(sv_ttk_root: tk.Tk) -> Iterator[tk.Toplevel]:
    window = tk.Toplevel(sv_ttk_root)
    window.geometry("900x650+40+20")
    window.update()
    yield window
    try:
        window.destroy()
    except tk.TclError:
        pass


def _frame(window: tk.Misc) -> tuple[int, int]:
    from flextool.gui.ui_metrics import get_metrics

    frame_h = get_metrics(window).lh * 2
    return max(2, frame_h // 4), frame_h


def _inside(window: tk.Toplevel) -> tuple[bool, str]:
    window.update_idletasks()
    geometry = window.wm_geometry()
    w, h, x, y = (int(v) for v in re.match(r"(\d+)x(\d+)\+(-?\d+)\+(-?\d+)", geometry).groups())
    frame_w, frame_h = _frame(window)
    ax, ay, aw, ah = AREA
    ok = x >= ax and y >= ay and x + w + frame_w <= ax + aw and y + h + frame_h <= ay + ah
    return ok, geometry


def test_fit_to_screen_by_hand(small_screen, host):
    """A window asking for 1600 x 1200 gets the work area less the frame, at its corner.  Beside a 600 x 650 main
    window placed at (0, 0) a 300 x 400 window goes right of it, at the main window's top and 600 + frame right of
    its left edge (both read from where the window manager put it: a decorated main window can land a few pixels
    off); a 500-wide one does not fit there (600 + frame + 500 > 1000) nor below (650 + frame + 400 > 700): it goes
    to the right edge, 1000 - 500 - frame, at the top."""
    from flextool.gui.ui_metrics import fit_to_screen

    frame_w, frame_h = _frame(host)
    big = tk.Toplevel(host)
    try:
        assert fit_to_screen(big, 1600, 1200) == f"{1000 - frame_w}x{700 - frame_h}+0+0"
    finally:
        big.destroy()
    host.geometry("600x650+0+0")
    host.update()
    host_x, host_y = host.winfo_x(), host.winfo_y()
    assert host_x + 600 + frame_w + 300 <= 1000 and host_y + 400 + frame_h <= 700   # the window fits beside
    beside = tk.Toplevel(host)
    try:
        assert fit_to_screen(beside, 300, 400, near=host, beside=True) == f"300x400+{host_x + 600 + frame_w}+{host_y}"
        assert fit_to_screen(beside, 500, 400, near=host, beside=True) == f"500x400+{1000 - 500 - frame_w}+0"
    finally:
        beside.destroy()


def _open_and_measure(host: tk.Toplevel, cls: type, open_window: Callable[[], object]) -> str:
    """Open a window of *cls* over *host* (a dialog's constructor may wait in ``wait_window``); once it is viewable
    measure it and close it as its close button does."""
    state: dict[str, object] = {}
    deadline = time.monotonic() + 10

    def poll() -> None:
        windows = [w for w in host.winfo_children() if isinstance(w, cls)]
        window = windows[-1] if windows else None
        if window is not None and window.winfo_viewable():
            state["result"] = _inside(window)
            command = window.protocol("WM_DELETE_WINDOW")
            if command:
                window.tk.call(command)
            if window.winfo_exists():
                window.destroy()
            return
        if time.monotonic() > deadline:
            state["result"] = (False, "never viewable")
            return
        host.after(20, poll)

    host.after(20, poll)
    open_window()
    pump(host, lambda: "result" in state, timeout=12)
    ok, geometry = state["result"]
    assert ok, f"{cls.__name__} at {geometry} is not inside {AREA}"
    return geometry


def _windows(tmp_path: Path) -> dict[str, tuple[type, Callable[[tk.Misc], object]]]:
    from flextool.gui.data_models import ProjectSettings
    from flextool.gui.dialogs.add_dialog import AddDialog
    from flextool.gui.dialogs.file_picker import FilePickerDialog
    from flextool.gui.dialogs.group_picker import GroupPickerDialog
    from flextool.gui.dialogs.message_box import MessageBox
    from flextool.gui.dialogs.plot_dialog import PlotDialog
    from flextool.gui.dialogs.plot_settings_picker import ColorPickerDialog, PlotSettingsPicker
    from flextool.gui.dialogs.project_dialog import ProjectDialog
    from flextool.gui.dialogs.update_dialog import UpdateDialog
    from flextool.gui.execution_manager import ExecutionManager
    from flextool.gui.execution_window import ExecutionWindow
    from flextool.gui.output_log_window import OutputLogWindow

    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    settings = tmp_path / "plot_settings.yaml"
    settings.write_text("scenarios: {}\n", encoding="utf-8")

    def message(h):
        box = MessageBox(h, "A title", ("A line of text that is long enough to wrap " * 6,), buttons=(("OK", "ok"),))
        box.show()
        return box

    return {
        "run log": (OutputLogWindow, lambda h: OutputLogWindow(h, "Run log: coal_1")),
        "execution": (ExecutionWindow, lambda h: ExecutionWindow(h, ExecutionManager(tmp_path, ProjectSettings()))),
        "colours": (PlotSettingsPicker, lambda h: PlotSettingsPicker(h, settings)),
        "project": (ProjectDialog, lambda h: ProjectDialog(h)),
        "png settings": (PlotDialog, lambda h: PlotDialog(h, project, ProjectSettings())),
        "group picker": (GroupPickerDialog, lambda h: GroupPickerDialog(h, [{"name": "g1"}], [])),
        "file picker": (FilePickerDialog, lambda h: FilePickerDialog(h, initialdir=tmp_path)),
        "update": (UpdateDialog, lambda h: UpdateDialog(
            h, version="1.0", install_description="a test install", is_git=False, blockers_fn=list,
            check_on_startup=False, update_available=None, check_fn=lambda: False,
            post_to_main=lambda *a, **k: None)),
        "add": (AddDialog, lambda h: AddDialog(h, project)),
        "colour editor": (ColorPickerDialog, lambda h: ColorPickerDialog(h, "coal", "#212121", "#777777", True)),
        "message": (MessageBox, message),
    }


@pytest.mark.parametrize("name", ["run log", "execution", "colours", "project", "png settings", "group picker",
                                  "file picker", "update", "add", "colour editor", "message"])
def test_each_window_opens_inside_the_screen(name, small_screen, host, tmp_path):
    cls, factory = _windows(tmp_path)[name]
    _open_and_measure(host, cls, lambda: factory(host))


#: Toplevel classes placed by their own monitor-fitted code, with the reason.
_OWN_PLACEMENT = {
    "ResultViewer": "sizes itself to the main window's monitor work area (result_viewer/__init__.py)",
    "ChatWindow": "places itself in the work area through assistant/geometry.py",
}


def test_every_window_class_is_fitted_to_the_screen():
    """Each ``tk.Toplevel`` subclass of ``flextool/gui`` calls ``fit_to_screen`` in its module, or is a
    ``ModalBase`` dialog (``ModalBase.show`` calls it), or is in :data:`_OWN_PLACEMENT` with its reason."""
    missing = []
    for path in sorted((REPO / "flextool" / "gui").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = {ast.unparse(base) for base in node.bases}
            if not bases & {"tk.Toplevel", "Toplevel"} or node.name in _OWN_PLACEMENT:
                continue
            if node.name == "ModalBase" or "fit_to_screen(" in source:
                continue
            missing.append(f"{path.relative_to(REPO)}:{node.name}")
    assert missing == []
