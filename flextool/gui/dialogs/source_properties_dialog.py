"""Right-click → **Properties…** of an input source: where the file is, its size and dates, its FlexTool data version
and the database extensions it has.

:func:`source_properties` reads the rows (no Tk; every read of a database is read-only, and a workbook's format
comes from the manager's cache); :class:`SourcePropertiesDialog` shows them.
"""
from __future__ import annotations

import sqlite3
import tkinter as tk
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from tkinter import ttk
from typing import TYPE_CHECKING

from flextool.gui.data_models import InputSourceInfo
from flextool.gui.dialogs._modal_base import ModalBase
from flextool.source_kinds import EXPERIMENTAL

if TYPE_CHECKING:
    from flextool.gui.input_sources import InputSourceManager


def _size_text(size: int) -> str:
    if size >= 1_000_000:
        return f"{size / 1_000_000:.1f} MB"
    if size >= 1_000:
        return f"{size / 1_000:.1f} kB"
    return f"{size} bytes"


def _time_text(stamp: float) -> str:
    return datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M")


def _extensions_text(names: Iterable[str] | None) -> str:
    """The extensions by title; ``None``: the file predates the extension list, so it has every extension."""
    from flextool.update_flextool.extensions import extension_names, shipped_tags

    if names is None:
        return "every extension (the file is older than the list of extensions)"
    titles = shipped_tags().titles
    known = [titles[name] for name in extension_names() if name in set(names)]
    return ", ".join(known) if known else "none (core only)"


def _version_text(version: int | None) -> str:
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    if version is None:
        return "unknown"
    if version == FLEXTOOL_DB_VERSION:
        return f"{version} (current)"
    return f"{version} (this FlexTool: {FLEXTOOL_DB_VERSION})"


def _database_rows(path: Path) -> list[tuple[str, str]]:
    from flextool.update_flextool.extensions import FIRST_VERSION, read_installed_ro
    from flextool.update_flextool.frozen import FrozenCheckError, _connect_ro, read_db_version_ro, read_frozen

    version = read_db_version_ro(path)
    rows = [("Data version", _version_text(version))]
    if version is not None and version < FIRST_VERSION:
        rows.append(("Extensions", _extensions_text(None)))
    else:
        try:
            con = _connect_ro(path)
            try:
                rows.append(("Extensions", _extensions_text(read_installed_ro(con))))
            finally:
                con.close()
        except sqlite3.Error as exc:
            rows.append(("Extensions", f"cannot be read ({exc})"))
    try:
        frozen = read_frozen(path)
    except FrozenCheckError as exc:
        rows.append(("Frozen", f"cannot be read ({exc})"))
    else:
        rows.append(("Frozen", frozen.describe() if frozen is not None else "no"))
    return rows


def _workbook_rows(path: Path, manager: InputSourceManager) -> list[tuple[str, str]]:
    from flextool.process_inputs import ExcelFormat

    info = manager.workbook_info(path)
    formats = {
        ExcelFormat.SELF_DESCRIBING: "FlexTool workbook",
        ExcelFormat.SPECIFICATION: "FlexTool 3.x specification workbook",
        ExcelFormat.OLD_EXPORT: "old-format export (FlexTool cannot read it back)",
    }
    rows = [("Format", formats.get(info.format, "not a workbook FlexTool recognises")),
            ("Data version", _version_text(info.version))]
    if info.format in (ExcelFormat.SELF_DESCRIBING, ExcelFormat.SPECIFICATION):
        rows.append(("Extensions", _extensions_text(info.extensions)))
    return rows


def source_properties(source: InputSourceInfo, manager: InputSourceManager) -> list[tuple[str, str]]:
    """The ``(label, text)`` rows of the Properties dialog of *source*.  *Created* is the file's creation time where
    the system records it (Windows, macOS), else says it is not recorded."""
    path = manager.resolve_path(source)
    rows = [("Location", str(path)), ("Type", source.kind.title)]
    try:
        st = path.stat()
    except OSError as exc:
        rows.append(("File", f"cannot be read ({exc.strerror or exc})"))
        return rows
    birth = getattr(st, "st_birthtime", None)
    rows += [("Size", _size_text(st.st_size)),
             ("Created", _time_text(birth) if birth is not None else "not recorded on this system"),
             ("Modified", _time_text(st.st_mtime))]
    if source.kind.spine_database:
        rows += _database_rows(path)
    elif source.kind.workbook:
        rows += _workbook_rows(path, manager)
    elif source.kind.only_read:
        rows += [("Data version", _version_text(source.data_version)), ("Use", EXPERIMENTAL)]
        if source.reason:
            rows.append(("Problem", source.reason))
    if source.reason and not source.scenarios:
        rows.append(("Scenarios", "not read"))
        return rows
    known = source.status not in ("old", "newer", "frozen_old")
    rows.append(("Scenarios", str(len(source.scenarios)) if known else "not read (another data version)"))
    return rows


class SourcePropertiesDialog(ModalBase):
    """The properties of the input source *source* (:func:`source_properties`), with a Close button."""

    def __init__(self, parent: tk.Misc, source: InputSourceInfo, manager: InputSourceManager) -> None:
        super().__init__(parent, "Properties")
        self.heading(self.body, source.name)
        grid = ttk.Frame(self.body)
        grid.pack(fill="x", pady=(self.lh // 2, 0))
        for row, (label, text) in enumerate(source_properties(source, manager)):
            ttk.Label(grid, text=label, font=self.text_fonts["bold"]).grid(
                row=row, column=0, sticky="nw", padx=(0, self.cw * 2))
            ttk.Label(grid, text=text, wraplength=self.wrap, justify="left").grid(row=row, column=1, sticky="nw")
        buttons = self.buttons()
        self.close_button = ttk.Button(buttons, text="Close", command=self.cancel)
        self.close_button.pack(side="right")
        self.show()

    def initial_focus(self) -> tk.Misc | None:
        return getattr(self, "close_button", None)

    def cancel(self) -> None:
        self.close()
