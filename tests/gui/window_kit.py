"""Small projects for the real FlexTool window, and the presses a user makes in it.

The window comes from the fixture ``open_window`` (``tests/gui/conftest.py``).  A press here goes to the control, as
the mouse does: mouse events on the button, the row or the heading (:func:`press`, :func:`click_row`,
:func:`click_heading`), an entry of the menu that a right click posted (:func:`choose_entry`), a button of the box or
dialog that opened (:func:`boxes`, :func:`in_dialog`).  A control that is hidden or disabled cannot be pressed: the
helper fails.  Tk thread only.
"""
from __future__ import annotations

import contextlib
import itertools
import tkinter as tk
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from tkinter import ttk

from flextool import project_paths
from flextool.gui.data_models import ProjectSettings
from flextool.gui.dialogs.message_box import MessageBox
from flextool.gui.settings_io import save_project_settings
from flextool.run_record import write_status_atomic

from tests.db_utils import new_db
from tests.gui.assistant.tk_helpers import pump, widgets

# == projects ==========================================================================================================

#: When the runs of :func:`make_result` finished.
RUN_AT = datetime(2026, 12, 22, 14, 2, 40)


def make_database(path: Path, scenarios: Sequence[str]) -> None:
    """A current FlexTool database whose only rows are *scenarios*."""
    new_db(path, **({"scenarios": [(name, True, "") for name in scenarios]} if scenarios else {}))


def make_project(workspace: Path, name: str = "P", *, sources: Mapping[str, Sequence[str]] | None = None,
                 results: Mapping[str, str] | None = None, **settings) -> Path:
    """The project *name* in *workspace*: ``input_sources/<file>`` with the scenarios of each of *sources* (numbered 1, 2,
    … in this order), a finished run per item of *results* (folder → scenario) and *settings* (of ``ProjectSettings``).
    Returns its folder."""
    project = workspace / "projects" / name
    (project / "input_sources").mkdir(parents=True)
    project_paths.parquet_dir(project).mkdir()
    for file, scenarios in (sources or {}).items():
        make_database(project / "input_sources" / file, scenarios)
    for folder, scenario in (results or {}).items():
        make_result(project, folder, scenario)
    if results:         # without the numbers a new source would not take one that a result folder has
        settings["input_source_numbers"] = {
            f"input_sources/{file}": number for number, file in enumerate(sources or {}, start=1)}
    if settings:
        save_project_settings(project, ProjectSettings(**settings))
    return project


def make_result(project: Path, folder: str, scenario: str, *, state: str = "succeeded",
                finished: datetime = RUN_AT) -> Path:
    """The result folder *folder* of a run of *scenario* that ended as *state* at *finished*, as its run record says."""
    path = project_paths.parquet_dir(project) / folder
    path.mkdir(parents=True)
    done = state == "succeeded"
    if done:
        (path / "unit_flow.parquet").write_bytes(b"PAR1")
    at = finished.astimezone().isoformat(timespec="seconds")
    write_status_atomic(path, {
        "run_id": f"run-{folder}", "state": state, "started_at": at, "finished_at": at, "input": {"scenario": scenario},
        "outputs": {"parquet_state": "written" if done else "not_written", "results_format": 2},
    })
    return path


# == what the window shows =============================================================================================


def column(tree: ttk.Treeview, name: str) -> list[str]:
    """The texts of the column *name* of *tree*, from the top."""
    return [str(tree.set(iid, name)) for iid in tree.get_children()]


def row(tree: ttk.Treeview, text: str, name: str = "scenario_name") -> str:
    """The row of *tree* with *text* in the column *name*."""
    (iid,) = [iid for iid in tree.get_children() if str(tree.set(iid, name)) == text]
    return iid


def selected(tree: ttk.Treeview, name: str = "scenario_name") -> list[str]:
    return [str(tree.set(iid, name)) for iid in tree.selection()]


def enabled(widget: tk.Misc) -> bool:
    return str(widget.cget("state")) != "disabled"


def buttons(widget: tk.Misc) -> dict[str, ttk.Button]:
    """The buttons inside *widget* by their text."""
    return {str(w.cget("text")): w for w in widgets(widget) if isinstance(w, ttk.Button)}


# == presses ===========================================================================================================


CLICK = ("<ButtonPress-1>", "<ButtonRelease-1>")
_clock = itertools.count(1000, 1000)


def _mouse(widget: tk.Misc, at: dict[str, int], *events: str) -> None:
    """The mouse *events* at the point *at* of *widget*, 50 ms apart by the clock that Tk tells a double click by, and a
    second after the events before them: two calls never make a double click, one call with two clicks always does."""
    start = next(_clock)
    for i, event in enumerate(events):
        if widget.winfo_exists():               # a double click acts at its second press, and may close the window
            widget.event_generate(event, time=start + 50 * i, **at)


def press(widget: tk.Misc) -> None:
    """A left click in the middle of *widget*."""
    widget.update()
    assert widget.winfo_viewable(), f"{widget} is not on the screen"
    if isinstance(widget, ttk.Widget):
        assert widget.instate(["!disabled"]), f"{widget} is disabled"
    widget.event_generate("<Enter>")
    _mouse(widget, {"x": widget.winfo_width() // 2, "y": widget.winfo_height() // 2}, *CLICK)
    with contextlib.suppress(tk.TclError):      # the press may have closed the window it is in
        widget.update()


def _spot(tree: ttk.Treeview, iid: str, name: str) -> dict[str, int]:
    tree.see(iid)
    tree.update()
    assert tree.winfo_viewable(), f"{tree} is not on the screen"
    x, y, width, height = tree.bbox(iid, name)
    x, y = x + width // 2, y + height // 2
    return {"x": x, "y": y, "rootx": tree.winfo_rootx() + x, "rooty": tree.winfo_rooty() + y}


def click_row(tree: ttk.Treeview, iid: str, name: str, *, times: int = 1) -> None:
    """A left click (*times* 2: a double click) on the cell of row *iid* in the column *name*."""
    at = _spot(tree, iid, name)
    click_at(tree, at["x"], at["y"], times=times)


def click_at(widget: tk.Misc, x: int, y: int, *, times: int = 1) -> None:
    """A left click (*times* 2: a double click) at the point (*x*, *y*) of *widget*."""
    _mouse(widget, {"x": x, "y": y}, *CLICK * times)
    with contextlib.suppress(tk.TclError):
        widget.update()


def drag_rows(tree: ttk.Treeview, first: str, last: str, name: str) -> None:
    """The mouse pressed on row *first*, moved to row *last* and released there."""
    start, end = _spot(tree, first, name), _spot(tree, last, name)
    _mouse(tree, start, "<ButtonPress-1>")
    _mouse(tree, end, "<B1-Motion>", "<ButtonRelease-1>")
    tree.update()


def point_at(tree: ttk.Treeview, iid: str, name: str) -> None:
    """The mouse over the cell of row *iid* in the column *name*."""
    tree.event_generate("<Motion>", **_spot(tree, iid, name))
    tree.update()


def click_heading(tree: ttk.Treeview, name: str) -> None:
    """A left click on the heading of the column *name*."""
    tree.update()
    iid = tree.get_children()[0]
    x, row_top, width, _height = tree.bbox(iid, name)
    at = {"x": x + width // 2, "y": row_top // 2}
    assert tree.identify_region(at["x"], at["y"]) == "heading"
    click_at(tree, at["x"], at["y"])


def open_list(combo: ttk.Combobox) -> str:
    """Open the list of *combo*, as its arrow does; returns the Tk path of the list box."""
    combo.update()
    combo.tk.call("ttk::combobox::Post", combo)
    combo.update()
    return combo.tk.call("ttk::combobox::PopdownWindow", combo) + ".f.l"


def choose(combo: ttk.Combobox, value: str) -> None:
    """Open the list of *combo* and pick *value* in it."""
    listbox, call = open_list(combo), combo.tk.call
    index = [str(v) for v in combo["values"]].index(value)
    call(listbox, "selection", "clear", 0, "end")
    call(listbox, "selection", "set", index)
    call("ttk::combobox::LBSelected", listbox)      # what a click on the line and Enter run
    combo.update()


def close_window(window: tk.Wm) -> None:
    """The close button of the frame of *window*."""
    window.tk.call(window.protocol("WM_DELETE_WINDOW"))


# == menus =============================================================================================================


def right_click(tree: ttk.Treeview, iid: str, name: str) -> tk.Menu:
    """A right click on the cell of row *iid*; returns the menu it posted."""
    before = set(tree.winfo_toplevel().winfo_children())
    tree.event_generate("<Button-3>", **_spot(tree, iid, name))
    return posted_menu(tree.winfo_toplevel(), before)


def posted_menu(window: tk.Misc, before: set[tk.Misc]) -> tk.Menu:
    """The menu on the screen that *window* did not have among its children *before*."""
    (menu,) = [w for w in window.winfo_children() if isinstance(w, tk.Menu) and w not in before]
    pump(window, menu.winfo_ismapped)
    return menu


def entries(menu: tk.Menu) -> list[str]:
    """The labels of *menu*, separators left out."""
    last = menu.index("end")
    return [] if last is None else [
        str(menu.entrycget(i, "label")) for i in range(last + 1) if menu.type(i) != "separator"]


def choose_entry(menu: tk.Menu, *labels: str) -> None:
    """Close *menu* and run the entry that *labels* lead to (the last one; the others are cascades)."""
    window = menu.master
    target = menu
    for i, label in enumerate(labels):
        index = next(k for k in range(target.index("end") + 1)
                     if target.type(k) != "separator" and str(target.entrycget(k, "label")) == label)
        if i < len(labels) - 1:
            target = target.nametowidget(target.entrycget(index, "menu"))
    assert str(target.entrycget(index, "state")) != "disabled", labels[-1]
    menu.tk.call("tk::MenuUnpost", menu)
    target.invoke(index)
    window.update()


# == boxes and dialogs =================================================================================================


def _open_windows(window: tk.Misc, kind: type) -> list[tk.Toplevel]:
    """The windows of class *kind* on the screen; a tooltip, which has no frame, is none."""
    return [w for w in widgets(window) if isinstance(w, kind) and w.winfo_exists() and w.winfo_viewable()
            and not w.wm_overrideredirect()]


def _run_until(window: tk.Misc, done: Callable[[], bool]) -> None:
    """Run the Tk loop until *done()*, or give up.  A modal dialog runs the loop until it is closed, so its ``look`` has
    had its turn when the press returns.  Other windows (the message list, the result viewer, …) return at once: they
    may be on the screen before the first ``look`` is due."""
    with contextlib.suppress(AssertionError):       # the caller says what did not come
        pump(window, done)


@contextlib.contextmanager
def boxes(window: tk.Misc, *answers: str) -> Iterator[list[str]]:
    """The message boxes that open while inside are answered in turn by the buttons *answers* (their Tk names:
    ``"delete"``, ``"cancel"``, ``"close"``).  Yields the texts of the boxes as they come.  A box more than the answers
    is closed and fails the test, and so does an answer that no box asked for."""
    texts: list[str] = []
    left = list(answers)
    unexpected: list[str] = []
    seen: set[str] = set()
    timer: list[str] = []

    def look() -> None:
        for box in _open_windows(window, MessageBox):
            if str(box) in seen:
                continue
            seen.add(str(box))
            timer[:] = [window.after(20, look)]     # a press may open the next box before it returns
            if left:
                texts.append(box.text)
                press(box.nametowidget(f"{box.body}.buttons.{left.pop(0)}"))
            else:
                unexpected.append(box.text)
                box.cancel()
            return
        timer[:] = [window.after(20, look)]

    timer[:] = [window.after(20, look)]
    try:
        yield texts
        _run_until(window, lambda: not left)
    finally:
        window.after_cancel(timer[0])
    assert unexpected == [], "a box nobody expected"
    assert left == [], f"no box asked for {left}; the boxes: {texts}"


@contextlib.contextmanager
def in_dialog(window: tk.Misc, kind: type, act: Callable[[tk.Toplevel], None]) -> Iterator[None]:
    """The first window of class *kind* that opens while inside gets ``act(dialog)`` once it is on the screen.  *act*
    closes it as a user does (the call that opened it may be waiting for that); a window that it leaves open is closed
    here and fails the test, and so does an error in *act*."""
    known = {str(w) for w in _open_windows(window, kind)}
    raised: list[BaseException] = []
    done: list[bool] = []

    def look() -> None:
        new = [w for w in _open_windows(window, kind) if str(w) not in known]
        if not new:
            timer[:] = [window.after(20, look)]
            return
        done.append(True)
        try:
            act(new[0])
            assert not new[0].winfo_exists(), f"the window {new[0].title()!r} is still open"
        except BaseException as exc:  # noqa: BLE001 — raised again in the test
            raised.append(exc)
            if new[0].winfo_exists():
                new[0].destroy()

    timer = [window.after(20, look)]
    try:
        yield
        _run_until(window, lambda: bool(done))
    finally:
        window.after_cancel(timer[0])
    if raised:
        raise raised[0]
    assert done, f"no {kind.__name__} opened"
