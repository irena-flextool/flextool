"""TEST-BRANCH ONLY (decision D67): the test-branch GUI never touches a tester's FlexTool 4.7 files.

Reverted before 4.8.0 is merged to ``main``; the released 4.8.0 keeps the D9 behaviour (migrate in place, keep a
``<name>.v84.bak``).  Everything the test branch does differently is switched on by :func:`activate`, which only the
GUI entry point calls; the variable is inherited by the runs the GUI starts.  Command-line runs never set it, so
they read and write exactly what their arguments name.

While active:

* an input source ``<name>.<ext>`` in a project is used through its copy ``<name>.v85test.<ext>`` next to it, made
  once (:func:`input_files`, :func:`external_refs`); the original is only read, to copy it.  Deleting the copy makes
  the next refresh copy the original again;
* the project settings are ``settings.v85test.yaml``, seeded once from ``settings.yaml`` (:func:`settings_file`);
* result folders and the results database carry the ``.v85test`` mark (:func:`out`, :func:`out_file`): e.g.
  ``output_parquet.v85test/``, ``results.v85test.sqlite``.
"""
from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Iterable
from pathlib import Path, PurePath

logger = logging.getLogger(__name__)

ENV_VAR = "FLEXTOOL_V85TEST"
MARK = ".v85test"

#: Copies already announced in the log this session (one line per file, not one per refresh).
_announced: set[Path] = set()


def activate() -> None:
    """Switch the test-branch behaviour on for this process and the runs it starts."""
    os.environ[ENV_VAR] = "1"


def active() -> bool:
    return os.environ.get(ENV_VAR) == "1"


def out(name: str) -> str:
    """The name of the result folder *name* (``output_parquet``, ``output_csv`` …): ``<name>.v85test`` while active."""
    return name + MARK if active() else name


def out_file(name: str) -> str:
    """The name of the project file *name* (``results.sqlite``): ``<stem>.v85test<suffix>`` while active."""
    if not active():
        return name
    p = PurePath(name)
    return f"{p.stem}{MARK}{p.suffix}"


def is_copy(path: Path) -> bool:
    """Whether *path* is a test copy (or a file the test branch made from one, e.g. ``a.v85test_v85.sqlite``)."""
    return MARK in path.stem


def is_used(path: Path) -> bool:
    """Whether the test branch reads the project database *path* (input source or its conversion): only copies."""
    return not active() or is_copy(path)


def copy_path(original: Path) -> Path:
    return original.with_name(f"{original.stem}{MARK}{original.suffix}")


def _ensure_copy(original: Path) -> Path | None:
    """The copy of *original*, made now when it does not exist; ``None`` when it cannot be made."""
    copy = copy_path(original)
    if not copy.exists():
        try:
            shutil.copy2(original, copy)
        except OSError as exc:
            logger.error("Test branch: could not copy %s to %s (%s); the source is left out.", original, copy, exc)
            return None
        logger.warning("Test branch: copied %s to %s.", original.name, copy.name)
    if copy not in _announced:
        _announced.add(copy)
        logger.warning(
            "Test branch: input source %s is used through its copy %s; %s itself is never changed.  "
            "Delete the copy to copy the original again.", original.name, copy, original.name,
        )
    return copy


def input_files(files: Iterable[Path]) -> list[Path]:
    """The input-source files to list in place of *files* (one folder's files, sorted): each original is replaced
    by its copy (made when missing); a copy whose original is gone stays.  Unchanged while not active."""
    files = list(files)
    if not active():
        return files
    used: list[Path] = []
    for path in files:
        target = path if is_copy(path) else _ensure_copy(path)
        if target is not None and target not in used:
            used.append(target)
    return sorted(used)


def external_refs(refs: dict[str, str], project_path: Path) -> None:
    """Point each external reference of *refs* (name → project-relative POSIX path) at its copy, made when missing.

    Rewrites *refs* in place; they live in ``settings.v85test.yaml`` (:func:`settings_file`), never in the 4.7
    settings.  Unchanged while not active.
    """
    if not active():
        return
    for name, rel in list(refs.items()):
        original = Path(name)
        if is_copy(original):
            continue
        path = (project_path / rel).resolve()
        if not path.is_file():
            continue
        copy = _ensure_copy(path)
        if copy is None:
            continue
        del refs[name]
        refs[copy.name] = (PurePath(rel).parent / copy.name).as_posix()


def settings_file(project_path: Path, name: str) -> Path:
    """The project settings file *name* to read and write: while active ``<stem>.v85test<suffix>``, seeded once
    from the 4.7 file so the project keeps its settings."""
    if not active():
        return project_path / name
    path = project_path / out_file(name)
    original = project_path / name
    if not path.exists() and original.is_file():
        try:
            shutil.copy2(original, path)
        except OSError as exc:
            logger.error("Test branch: could not copy %s to %s (%s).", original, path, exc)
    return path
