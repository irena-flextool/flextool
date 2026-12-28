"""The database extensions in the GUI: the choice for a new database and the extensions of an input source.

:class:`NewDatabaseExtensionsDialog` (:func:`ask_new_database_extensions`) asks which extensions a new database gets
(every extension ticked, as on the command line).  :class:`DatabaseExtensionsDialog` lists FlexTool's extensions,
which of them a database has, and adds the ticked ones with :func:`flextool.update_flextool.extensions.add_extensions`
(what ``flextool-extensions add`` does).  Ticking an extension ticks the ones it needs; unticking one unticks the
ones that need it (:func:`toggled`).
"""
from __future__ import annotations

import contextlib
import io
import logging
import tkinter as tk
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from tkinter import ttk

from flextool.gui.dialogs import message_box
from flextool.gui.dialogs._modal_base import ModalBase
from flextool.update_flextool.extensions import (
    ExtensionInstallError,
    add_extensions,
    extension_names,
    shipped_tags,
    with_dependencies,
)

logger = logging.getLogger(__name__)

DOCS = "flextool_gui_interface.md#database-extensions"


def toggled(selected: Iterable[str], name: str, on: bool,
            dependencies: Mapping[str, Iterable[str]] | None = None) -> frozenset[str]:
    """*selected* with *name* ticked (*on*, with the extensions it needs) or unticked (with the ones that need it)."""
    deps = shipped_tags().dependencies if dependencies is None else dependencies
    selected = frozenset(selected)
    if on:
        return selected | with_dependencies([name], deps)
    return frozenset(other for other in selected if name not in with_dependencies([other], deps))


def _row_text(name: str) -> str:
    tags = shipped_tags()
    needs = tags.dependencies[name]
    return f"{tags.titles[name]} ({name})" + (f", needs {', '.join(needs)}" if needs else "")


class _ExtensionRows:
    """One tick box per extension of this FlexTool in *parent*; *fixed* rows are ticked and disabled, and with
    *locked* every row is disabled."""

    def __init__(self, parent: tk.Misc, selected: Iterable[str], fixed: Iterable[str] = ()) -> None:
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill="x")
        self.vars: dict[str, tk.BooleanVar] = {}
        self.boxes: dict[str, ttk.Checkbutton] = {}
        for name in extension_names():
            var = tk.BooleanVar(master=parent, value=False)
            box = ttk.Checkbutton(self.frame, text=_row_text(name), variable=var,
                                  command=lambda n=name: self._on_toggle(n))
            box.pack(anchor="w")
            self.vars[name] = var
            self.boxes[name] = box
        self.set(selected, fixed)

    def set(self, selected: Iterable[str], fixed: Iterable[str] = (), locked: bool = False) -> None:
        self.fixed = frozenset(fixed)
        ticked = frozenset(selected) | self.fixed
        for name, var in self.vars.items():
            var.set(name in ticked)
            self.boxes[name].state(["disabled"] if locked or name in self.fixed else ["!disabled"])

    def selected(self) -> frozenset[str]:
        return frozenset(name for name, var in self.vars.items() if var.get())

    def _on_toggle(self, name: str) -> None:
        self.set(toggled(self.selected(), name, self.vars[name].get()) | self.fixed, self.fixed)


class NewDatabaseExtensionsDialog(ModalBase):
    """Which extensions a new database gets.  :attr:`result` is the tuple of the ticked names after **Create**
    (every name: the database has every extension), ``None`` after **Cancel**."""

    def __init__(self, parent: tk.Misc, filename: str) -> None:
        super().__init__(parent, "Extensions of the new database")
        self.result: tuple[str, ...] | None = None
        self.heading(self.body, f"Which extensions does {filename} get?")
        self.paragraph(self.body, "An extension is a part of the data structure that a model needs only when it uses "
                       "it. A database without an extension runs as one with it in which none of its parameters has "
                       "a value. You can add an extension later: right-click the input source and choose Database "
                       "extensions.", pady=(self.lh // 2, self.lh // 2))
        self.rows = _ExtensionRows(self.body, extension_names())
        bulk = ttk.Frame(self.body)
        bulk.pack(fill="x", pady=(self.lh // 2, 0))
        ttk.Button(bulk, text="Every extension", command=lambda: self.rows.set(extension_names())).pack(side="left")
        ttk.Button(bulk, text="Core only", command=lambda: self.rows.set(())).pack(side="left", padx=(self.cw, 0))
        row = self.buttons()
        ttk.Button(row, text="Cancel", command=self.cancel).pack(side="right")
        self.create_button = ttk.Button(row, text="Create", command=self.create)
        self.create_button.pack(side="right", padx=(0, self.cw))
        self.show()

    def initial_focus(self) -> tk.Misc | None:
        return getattr(self, "create_button", None)

    def create(self) -> None:
        self.result = tuple(sorted(self.rows.selected()))
        self.close()

    def cancel(self) -> None:
        self.result = None
        self.close()


def ask_new_database_extensions(parent: tk.Misc, filename: str) -> tuple[str, ...] | None:
    """The extensions the new database *filename* gets, or ``None`` when the user cancels."""
    dialog = NewDatabaseExtensionsDialog(parent, filename)
    try:
        dialog.wait_window()
    except tk.TclError:
        pass
    return dialog.result


class DatabaseExtensionsDialog(ModalBase):
    """The extensions of the database *path* (an input source called *name*): installed ones ticked and disabled,
    **Add** adds the ticked others.  *before_add* is asked first and stops the adding when it returns False (the
    caller's check for uncommitted changes in the database editor).  *report* gets the line that says what was
    added (:func:`added_line`; the caller puts it in the job log); it is also logged."""

    def __init__(self, parent: tk.Misc, path: Path, name: str,
                 before_add: Callable[[], bool] | None = None,
                 report: Callable[[str], None] | None = None) -> None:
        super().__init__(parent, "Database extensions")
        self.path = Path(path)
        self.before_add = before_add
        self.report = report
        self.heading(self.body, f"Extensions of {name}")
        self.paragraph(self.body, "Ticked and greyed: the database has it. Tick the ones to add and press Add; an "
                       "extension cannot be removed.", pady=(self.lh // 2, self.lh // 2))
        self.rows = _ExtensionRows(self.body, ())
        self.reason = self.paragraph(self.body, "", pady=(self.lh // 2, 0))
        row = self.buttons()
        ttk.Button(row, text="Close", command=self.cancel).pack(side="right")
        self.add_button = ttk.Button(row, text="Add", command=self.add)
        self.add_button.pack(side="right", padx=(0, self.cw))
        self.refresh()
        self.show()

    def initial_focus(self) -> tk.Misc | None:
        return getattr(self, "add_button", None)

    def refresh(self) -> None:
        """Read the database again: rows, the reason Add is disabled (if it is)."""
        installed, reason = database_extensions(self.path)
        self.rows.set(installed, installed, locked=reason is not None)
        self.reason.configure(text=reason or "")
        self.add_button.state(["disabled"] if reason else ["!disabled"])

    def add(self) -> None:
        names = sorted(self.rows.selected() - self.rows.fixed)
        if not names:
            message_box.tell(self, "Tick an extension", "Tick the extensions to add, or press Close.", docs=DOCS)
            return
        if self.before_add is not None and not self.before_add():
            return
        try:
            with contextlib.redirect_stdout(io.StringIO()):   # its summary line: added_line says it with titles
                added = add_extensions(str(self.path), names)
        except ExtensionInstallError as exc:
            message_box.tell(self, "The extensions were not added", str(exc), kind="error", docs=DOCS)
        except Exception as exc:
            logger.warning("Adding extensions %s to %s failed", names, self.path, exc_info=True)
            message_box.tell(self, "The extensions were not added", f"{self.path.name}: {exc}",
                             "The full error is in the FlexTool log.", kind="error", docs=DOCS)
        else:
            line = added_line(self.path.name, added, names)
            logger.info(line)
            if self.report is not None:
                self.report(line)
        self.refresh()

    def cancel(self) -> None:
        self.close()


def added_line(filename: str, added: Iterable[str], asked: Iterable[str]) -> str:
    """What an **Add** did, with the extensions' titles in FlexTool's order: "Added extensions: Reserves,
    Stochastics to core.sqlite" (*added* includes the extensions the asked ones need), or, when the database had
    them all, that it already has the *asked* ones."""
    titles = shipped_tags().titles
    added = frozenset(added)
    if added:
        return f"Added extensions: {', '.join(titles[n] for n in extension_names() if n in added)} to {filename}"
    asked = frozenset(asked)
    return f"{filename} already has {', '.join(titles[n] for n in extension_names() if n in asked)}"


def database_extensions(path: Path) -> tuple[frozenset[str], str | None]:
    """The extensions the database *path* has, and why none can be added now (``None``: they can)."""
    import sqlite3

    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.extensions import FIRST_VERSION, read_installed_ro
    from flextool.update_flextool.frozen import FrozenCheckError, _connect_ro, read_db_version_ro, read_frozen

    every = frozenset(extension_names())
    version = read_db_version_ro(path)
    if version is not None and version < FIRST_VERSION:
        return every, (f"{path.name} is at data version {version}: it has every extension. Refresh the input sources "
                       "to upgrade it.")
    try:
        con = _connect_ro(path)
        try:
            installed = read_installed_ro(con) & every
        finally:
            con.close()
    except sqlite3.Error as exc:
        return frozenset(), f"{path.name} cannot be read: {exc}"
    if version != FLEXTOOL_DB_VERSION:
        then = ("update FlexTool to add extensions" if version is not None and version > FLEXTOOL_DB_VERSION
                else "refresh the input sources to upgrade it, then add extensions")
        return installed, f"{path.name} is at data version {version}, this FlexTool at {FLEXTOOL_DB_VERSION}: {then}."
    try:
        frozen = read_frozen(path)
    except FrozenCheckError as exc:
        return installed, f"{path.name}: {exc}"
    if frozen is not None:
        return installed, f"{path.name} is frozen: add extensions to an upgraded copy, or unfreeze it first."
    if installed == every:
        return installed, f"{path.name} has every extension."
    return installed, None
