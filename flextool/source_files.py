"""Replacing, moving and deleting a file of ``input_sources/``, with what a database program keeps beside it.

A source can be a symbolic link to a file that others use too.  These functions act on the name in the project: of a link, the link
is replaced, moved or deleted, and the file behind it and the files beside that one stay as they are.  Whoever *reads* a nodal-db file
asks ``source_kinds.wal_of`` instead, which goes to the file behind the link.  Whether a name is free, ``os.path.lexists`` tells:
``Path.exists`` is false for a link that leads nowhere, and a copy to that name would go through the link."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from flextool._atomic_write import temp_name

#: What the programs add to the name of a file: DuckDB for changes that are not in the file yet, and SQLite for the same.
_SIDES = (".wal", "-journal", "-wal", "-shm")


def side_files(path: Path) -> list[Path]:
    """The files that belong to the name *path* itself, there or not."""
    return [path.with_name(path.name + side) for side in _SIDES]


def copy_file(source: Path, path: Path) -> None:
    """Make *path* a copy of *source*, also where there is a file or a link of that name."""
    if path.is_symlink():
        copy = temp_name(path)  # (a copy that fails leaves the link)
        try:
            shutil.copy2(source, copy)
            os.replace(copy, path)
        finally:
            copy.unlink(missing_ok=True)
    else:
        shutil.copy2(source, path)
    _delete_sides(path)


def put_in_place(made: Path, path: Path) -> None:
    """Give the complete file *made* the name *path*, also where there is a file or a link of that name."""
    os.replace(made, path)
    _delete_sides(path)


def move_file(path: Path, dest: Path) -> None:
    """Move *path* to the free name *dest*, and what is beside it along: it has changes that are not in the file yet."""
    shutil.move(str(path), str(dest))
    for side, moved in zip(side_files(path), side_files(dest), strict=True):
        if os.path.lexists(side):
            shutil.move(str(side), str(moved))


def delete_file(path: Path) -> None:
    """Delete *path*, if it is there, and what is beside it."""
    path.unlink(missing_ok=True)
    _delete_sides(path)


def _delete_sides(path: Path) -> None:
    """Those of a file that is replaced or gone would damage the next one of that name."""
    for side in side_files(path):
        side.unlink(missing_ok=True)
