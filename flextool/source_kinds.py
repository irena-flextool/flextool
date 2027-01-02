"""What kind of input source a file is, and what FlexTool can do with a source of that kind.

The one place that decides it for the FlexTool window, the project package and the AI assistant
(``tests/test_invariant_guards.py`` refuses a test on a literal suffix there).  A caller asks what the source can do
(``source.kind.upgraded``), not what its suffix is.  The kind is decided when the sources are listed
(``InputSourceManager.scan_input_sources``) and goes with them: ``InputSourceInfo.kind``, ``ScenarioInfo.kind``.
A run has its input as a ``run_input.RunInput``, whose kind is told by the content of the file.

A new kind is a :class:`SourceKind` in :data:`KINDS`: the list of sources, the Add dialog and the project package take
it from there, and every action that it does not name is off.  What is particular to one format is where it is done:
reading its scenarios and telling that it is open in another program in ``InputSourceManager`` (``_read_source``,
``_check_lock``), the address that a run gets in ``ExecutionManager.add_jobs``.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Literal


@dataclass(frozen=True)
class SourceKind:
    """A kind of input source.  What is not named is not possible: a kind says what it can do."""

    #: The kind's name, ``InputSourceInfo.file_type`` and the ``kind`` that the AI assistant gives.
    name: str
    #: The file extensions, in lower case (:func:`kind_of` takes any case).
    suffixes: tuple[str, ...]
    #: What the user reads: the type in the Properties dialog, and the group in the file dialogs' filters.
    title: str
    group: str = ""
    #: A file of ``input_sources/`` of this kind is an input source, listed with its scenarios; it can be added.
    listed: bool = False
    #: A workbook (``process_inputs.detect_excel_format`` tells its format and data version).
    workbook: bool = False
    #: A Spine database in an SQLite file: the sqlite3 probes (version, lock, journals) apply to it.
    spine_database: bool = False
    #: Its scenarios run from a database that it is converted to first (``project_paths.intermediate_db``), not from
    #: the file itself.
    converted_to_run: bool = False
    #: What the Convert button makes of it.
    converts_to: Literal["database", "workbook"] | None = None
    #: A refresh and the start of a run upgrade it to this FlexTool's data version.
    upgraded: bool = False
    #: "Update to current version…" writes the file again at this FlexTool's data version.
    rewritten: bool = False
    #: It can be frozen, and database extensions can be added to it.
    frozen: bool = False
    extended: bool = False
    #: The program that the Edit button opens it in: the Spine DB Editor, or the system's program for the file.
    editor: Literal["database editor", "system"] | None = None
    #: FlexTool runs its scenarios and never writes to it: no upgrade, and no tool that adds data to its input database
    #: (:func:`only_read_text` says so; in the window :data:`NOT_FOR_NODAL`).
    only_read: bool = False


XLSX = SourceKind("xlsx", (".xlsx",), "Excel workbook", "Excel files", listed=True, workbook=True,
                  converted_to_run=True, converts_to="database", rewritten=True, editor="system")
#: FlexTool writes no ``.ods``, so it does not rewrite one.
ODS = SourceKind("ods", (".ods",), "OpenDocument spreadsheet", "Excel files", listed=True, workbook=True,
                 converted_to_run=True, converts_to="database", editor="system")
SQLITE = SourceKind("sqlite", (".sqlite",), "SQLite database", "SQLite databases", listed=True, spine_database=True,
                    converts_to="workbook", upgraded=True, frozen=True, extended=True, editor="database editor")
#: A nodal-db file (a DuckDB database), told by its content (:func:`is_nodal_file`).
NODAL = SourceKind("nodal-db", (".duckdb",), "nodal-db file", "nodal-db files", listed=True, converts_to="workbook",
                   only_read=True)
#: A Spine database on a database server: an address, no file.
SERVER = SourceKind("server", (), "database server")
#: A FlexTool 2 workbook: the Add dialog recognises it and says how to convert it; it is no input source.
XLSM = SourceKind("xlsm", (".xlsm",), "Excel workbook with macros", workbook=True)
#: A file of no kind that FlexTool knows.  It is never listed.  Where one is met all the same it is not converted, so
#: it is read as a database, which fails with that reader's message.
OTHER = SourceKind("other", (), "unknown")

#: Every kind, in the order in which the user reads them.
KINDS: tuple[SourceKind, ...] = (XLSX, ODS, SQLITE, NODAL, XLSM)

#: Why the window does not offer what would write to a nodal-db file, and what it says of each such source.
NOT_FOR_NODAL = "FlexTool only reads nodal-db files: use the Spine database"
EXPERIMENTAL = "Experimental, read only: keep the Spine database."


def kind_of(path: PurePath | str) -> SourceKind:
    """The kind of a file with the name *path*, by its suffix in any case; :data:`OTHER` for a file of none of them.  Of a
    file that is there ask :func:`kind_of_file`."""
    suffix = PurePath(path).suffix.lower()
    return next((kind for kind in KINDS if suffix in kind.suffixes), OTHER)


def kind_of_file(path: Path) -> SourceKind:
    """The kind of the file *path*: a file with the suffix of an input source that holds a DuckDB database is a nodal-db
    file, whichever suffix it is.  Otherwise the suffix decides, as for a file that is missing: a ``.duckdb`` file with
    anything else in it is a nodal-db file that cannot be read."""
    kind = kind_of(path)
    return NODAL if kind.listed and is_nodal_file(path) else kind


#: What :func:`is_nodal_file` found, by the identity and the state of the file.
_looked_at: dict[tuple[int, ...], bool] = {}
_looking = threading.Lock()


def is_nodal_file(path: str | os.PathLike[str]) -> bool:
    """Whether the file *path* is a DuckDB database, by its content. One that Windows lets nobody read while a program
    writes to it is told by its suffix.

    The answer is remembered as long as the file is the same: on Linux, closing it here would end the lock of a reader that
    this program has open on it in another thread (``input_data/nodal.py``), and it was asked before that reader was opened."""
    try:
        with _looking:
            stat = os.stat(path)
            known = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            if known not in _looked_at:
                with open(path, "rb") as file:
                    _looked_at[known] = file.read(12)[8:] == b"DUCK"
            return _looked_at[known]
    except PermissionError:
        return kind_of(Path(path)) is NODAL
    except (OSError, ValueError):
        return False


def wal_of(path: Path) -> Path:
    """The file beside the nodal-db file *path* in which DuckDB keeps changes until they are put into the file itself: it is there
    while a program writes, and stays when that program was killed.  Whoever reads or copies the file thinks of it.  That of a
    symbolic link stands beside the file behind the link (:func:`beside`), so it is none to delete or move: for that see
    :mod:`flextool.source_files`."""
    file = path.resolve()
    return file.with_name(file.name + ".wal")


def beside(path: Path) -> str:
    """Where the :func:`wal_of` of *path* is, in a sentence that has named *path*."""
    return f"beside {path.resolve()}, to which {path.name} is a link" if path.is_symlink() else "beside it"


def unsaved_text(path: Path) -> str:
    """What is said of a nodal-db file that is to be copied while it has a :func:`wal_of`."""
    return (f"{path.name} is not complete: {wal_of(path).name}, {beside(path)}, has changes that are not in the file itself yet. Close "
            f"{path.name} in the program that has it open. If none has, a program was stopped while it saved: open the file there "
            "again and save some change, which puts all of them into the file.")


def file_state(path: Path) -> tuple[int, ...]:
    """What differs when a database file has changed: its modification time and size, and those of its :func:`wal_of`, if any."""
    stat = path.stat()
    state = (stat.st_mtime_ns, stat.st_size)
    try:
        wal = wal_of(path).stat()
    except OSError:
        return state
    return *state, wal.st_mtime_ns, wal.st_size


def only_read_text(path: str | os.PathLike[str]) -> str:
    """What a tool says that writes to an input database and is given the nodal-db file *path*."""
    return (f"{PurePath(path).name} is a nodal-db file. FlexTool runs the scenarios of such a file but cannot change it: "
            "use the Spine database that it was converted from.")


def kind_named(name: str) -> SourceKind:
    """The kind with the name *name* (``InputSourceInfo.file_type``), :data:`OTHER` for another name."""
    return next((kind for kind in KINDS if kind.name == name), OTHER)


def listed_kinds() -> list[SourceKind]:
    """The kinds that are input sources."""
    return [kind for kind in KINDS if kind.listed]


def patterns(kinds: Iterable[SourceKind]) -> str:
    """The file patterns of *kinds* as a file dialog's filter takes them: ``*.xlsx *.ods``."""
    return " ".join(f"*{suffix}" for kind in kinds for suffix in kind.suffixes)


def source_filetypes() -> list[tuple[str, str]]:
    """The filters of a file dialog that picks input sources: all of them, each group, every file."""
    kinds = listed_kinds()
    groups = dict.fromkeys(kind.group for kind in kinds)
    return [("FlexTool inputs", patterns(kinds)),
            *((group, patterns(kind for kind in kinds if kind.group == group)) for group in groups),
            ("All files", "*")]


def suffixes_text(kinds: Iterable[SourceKind]) -> str:
    """The suffixes of *kinds* in a sentence: ``.xlsx, .ods and .sqlite``."""
    *first, last = [suffix for kind in kinds for suffix in kind.suffixes]
    return f"{', '.join(first)} and {last}" if first else last
