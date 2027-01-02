"""Replacing, moving and deleting a file of ``input_sources/``, with what a database program keeps beside it.

A source can be a symbolic link to a file that others use too.  These functions act on the name in the project: of a link, the link
is replaced, moved or deleted, and the file behind it and the files beside that one stay as they are.  Whoever *writes in* the file, as
the upgrade of a database does, works on :func:`file_behind` from the start, as what belongs to it (a copy to put back, a journal, a
lock) stands there.  Whoever reads a nodal-db file asks ``source_kinds.wal_of``, which goes there too.  Whether a name is free, ``os.path.lexists`` tells:
``Path.exists`` is false for a link that leads nowhere, and a copy to that name would go through the link."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from stat import S_IWUSR

from flextool._atomic_write import copy_file_atomic, retry_sharing

#: What the programs add to the name of a file: DuckDB for changes that are not in the file yet, and SQLite for the same.
_SIDES = (".wal", "-journal", "-wal", "-shm")


def file_behind(path: Path) -> Path:
    """The file that a program opens under the name *path*: of a link, the one at the end of the chain of links, there or not."""
    return Path(os.path.realpath(path)) if path.is_symlink() else path


def missing_text(path: Path) -> str:
    """That there is no file to open under the name *path*, in a sentence."""
    return f"{path} is a link to {file_behind(path)}, which is not there." if path.is_symlink() else f"There is no file at {path}."


def side_files(path: Path) -> list[Path]:
    """The files that belong to the name *path* itself, there or not."""
    return [path.with_name(path.name + side) for side in _SIDES]


def leads_to(link: Path, name: Path) -> bool:
    """Whether *link* is a symbolic link to the file or the link *name*, directly or by other links."""
    try:
        wanted = os.lstat(name)
        for _ in range(40):  # (a system follows no more of them either)
            if not link.is_symlink():
                return False
            link = link.parent / os.readlink(link)
            if os.path.samestat(os.lstat(link), wanted):
                return True
    except OSError:  # (one of them is not there)
        pass
    return False


def copy_file(source: Path, path: Path, finish: Callable[[Path], None] | None = None) -> None:
    """Make *path* a copy of *source* that the user may write, also where there is a file or a link of that name.  *finish* gets the copy
    before it has the name.  A copy that fails leaves what was there, with the files beside it."""
    def finished(copy: Path) -> None:
        make_writable(copy)
        if finish is not None:
            finish(copy)

    if not path.is_symlink() and path.exists() and os.path.samefile(source, path):
        raise shutil.SameFileError(f"{source} and {path} are the same file")
    copy_file_atomic(source, path, keep_owner=False, finish=finished)
    _delete_sides(path)


def make_writable(path: Path) -> None:
    """Let the user write the copy *path*, also when the file that it was made of is read-only."""
    path.chmod(path.stat().st_mode | S_IWUSR)


def put_in_place(made: Path, path: Path) -> None:
    """Give the complete file *made* the name *path*, also where there is a file or a link of that name."""
    retry_sharing(lambda: os.replace(made, path))
    _delete_sides(path)


def move_file(path: Path, dest: Path) -> None:
    """Move *path* to the free name *dest*, and what is beside it along: it has changes that are not in the file yet.  A relative link
    leads to the same file from its new folder."""
    here, there = path.parent.resolve(), dest.parent.resolve()
    if path.is_symlink() and here != there and not os.path.isabs(os.readlink(path)):
        target = here / os.readlink(path)
        target = target.parent.resolve() / target.name
        os.symlink(os.path.relpath(target, there) if target.drive == there.drive else target, dest)
        path.unlink()
    else:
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
        retry_sharing(lambda side=side: side.unlink(missing_ok=True))
