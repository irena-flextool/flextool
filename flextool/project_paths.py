"""The names of a project's results folders, results database, settings file and input-source copies.

Every per-project name FlexTool writes or reads goes through this module, so a test build can keep its files apart
from those of the released FlexTool on the same projects.

:data:`TEST_BUILD_TAG` is empty on ``main`` and in every release: each name is then exactly the base name
(``output_parquet``, ``results.sqlite``, ``settings.yaml`` …).  A release-candidate test branch sets it (e.g.
``"v85test"``); the side-by-side mode is then on in the FlexTool window, which calls :func:`activate`, and in the
runs it starts (they inherit :data:`ENV_VAR`).  Command-line runs never set the switch, so they read and write
exactly what their arguments name.  While the mode is on:

* an input source ``<name>.<ext>`` in a project is used through its copy ``<name>.<tag>.<ext>`` next to it, made
  once (:func:`input_files`, :func:`external_refs`); the original is only read, to copy it.  Deleting the copy makes
  the next refresh copy the original again, and so does a copy that an older test build upgraded (kept as
  ``<copy>.v<version>.bak``; :func:`_schema_stale`);
* the project settings are ``settings.<tag>.yaml``, seeded once from ``settings.yaml`` (:func:`settings_file`);
* result folders and the results database carry the tag (:func:`name`): ``output_parquet.<tag>/``,
  ``results.<tag>.sqlite``.

Outside the mode every test copy (``*.v<NN>test.*``, of any test build) is left out of the input sources.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
from collections.abc import Iterable
from pathlib import Path, PurePath

from flextool.source_kinds import SourceKind, kind_of

logger = logging.getLogger(__name__)

#: Empty on ``main`` and in releases; ``v<NN>test`` on a release-candidate test branch.  ``publish.yml`` refuses to
#: build a release while it is set (``tests/test_project_paths.py``).
TEST_BUILD_TAG = ""

#: Set to ``1`` by the FlexTool window of a test build (:func:`activate`) and inherited by the runs it starts.
ENV_VAR = "FLEXTOOL_TEST_BUILD"

# Base names: the names of a normal build, and the names inside a project package.
PARQUET = "output_parquet"
CSV = "output_csv"
PLOTS = "output_plots"
EXCEL = "output_excel"
PLOT_COMPARISONS = "output_plot_comparisons"
PARQUET_COMPARISON = "output_parquet_comparison"
RESULTS_DB = "results.sqlite"
SETTINGS = "settings.yaml"

#: A test copy of any test build, or a file made from one (``a.v85test_v85.sqlite``): the mark in the file stem.
_TEST_COPY = re.compile(r"\.v\d+test(?:[._]|$)")
#: The form a non-empty :data:`TEST_BUILD_TAG` must have, so that every other build recognises its copies.
TAG_FORM = re.compile(r"v\d+test")

#: Copies already announced in the log this session (one line per file, not one per refresh).
_announced: set[Path] = set()
#: Copies whose original an older test build upgraded, already warned about this session.
_warned_stale: set[Path] = set()


def activate() -> None:
    """Switch the side-by-side mode on for this process and the runs it starts (a test build only)."""
    if TEST_BUILD_TAG:
        os.environ[ENV_VAR] = "1"


def active() -> bool:
    return bool(TEST_BUILD_TAG) and os.environ.get(ENV_VAR) == "1"


def name(base: str) -> str:
    """The name of the project folder or file *base* in this build: ``<stem>.<tag><suffix>`` while the mode is on
    (``output_parquet.v85test``, ``results.v85test.sqlite``), else *base*."""
    if not active():
        return base
    p = PurePath(base)
    return f"{p.stem}.{TEST_BUILD_TAG}{p.suffix}"


def parquet_dir(root: str | os.PathLike) -> Path:
    return Path(root) / name(PARQUET)


def csv_dir(root: str | os.PathLike) -> Path:
    return Path(root) / name(CSV)


def plots_dir(root: str | os.PathLike) -> Path:
    return Path(root) / name(PLOTS)


def excel_dir(root: str | os.PathLike) -> Path:
    return Path(root) / name(EXCEL)


def plot_comparisons_dir(root: str | os.PathLike) -> Path:
    return Path(root) / name(PLOT_COMPARISONS)


def parquet_comparison_dir(root: str | os.PathLike) -> Path:
    return Path(root) / name(PARQUET_COMPARISON)


def results_db(root: str | os.PathLike) -> Path:
    return Path(root) / name(RESULTS_DB)


def project_subdirs() -> list[str]:
    """The folders of a new project."""
    return ["input_sources", "converted", "intermediate", "work",
            *(name(base) for base in (PLOTS, PARQUET, CSV, EXCEL, PLOT_COMPARISONS))]


def comparison_workbook(member_count: int) -> str:
    """The file name of the comparison workbook of *member_count* result folders (``scenario_results.py
    --write-to-xlsx``): ``compare_<N>_scens.xlsx``.  Two comparisons of as many folders share it, so the FlexTool
    window records which file its last comparison wrote (``comp_excel_workbook`` of the project settings)."""
    return f"compare_{member_count}_scens.xlsx"


def intermediate_db(project_path: Path, source_path: Path) -> Path:
    """The database a workbook input source *source_path* is converted to before its scenarios run (and that its
    runs read): ``intermediate/<stem>.sqlite`` for a workbook in ``input_sources/``, ``intermediate/<stem>.external
    .sqlite`` for one added from elsewhere, so that an internal and an external workbook of one name never share
    it (two external sources never have one name)."""
    project_path = Path(project_path)
    source_path = Path(source_path)
    internal = source_path.parent == project_path / "input_sources"
    return project_path / "intermediate" / f"{source_path.stem}{'' if internal else '.external'}.sqlite"


def run_database(project_path: Path, source_path: Path, kind: SourceKind) -> Path:
    """The database that the scenarios of the input source *source_path* of kind *kind* are read from: the file
    itself, or the one it is converted to (:func:`intermediate_db`, which may not exist yet)."""
    return intermediate_db(project_path, source_path) if kind.converted_to_run else source_path


def settings_file(project_path: Path) -> Path:
    """The project settings file to read and write: while the mode is on ``settings.<tag>.yaml``, seeded once from
    ``settings.yaml`` so the project keeps its settings."""
    path = Path(project_path) / name(SETTINGS)
    original = Path(project_path) / SETTINGS
    if path != original and not path.exists() and original.is_file():
        try:
            shutil.copy2(original, path)
        except OSError as exc:
            logger.error("Test build: could not copy %s to %s (%s).", original, path, exc)
    return path


def is_backup(path: PurePath) -> bool:
    """Whether *path* is named as a backup: ``.bak`` just before its extension, any case (the copy an upgrade keeps
    of a workbook, ``a.v84.2.bak.xlsx``; a backup made by hand or by a script, ``a.20261222_121535.bak.sqlite``).
    The copy an upgrade keeps of a database, ``a.sqlite.v84.bak``, has no input-source extension at all."""
    return path.stem.lower().endswith(".bak")


def is_test_copy(path: PurePath) -> bool:
    """Whether *path* is a test copy of any test build (``a.v85test.sqlite``) or a file made from one."""
    return _TEST_COPY.search(path.stem) is not None


def is_copy(path: PurePath) -> bool:
    """Whether *path* is a copy of this test build (or a file made from one, e.g. ``a.v85test_v85.sqlite``)."""
    return bool(TEST_BUILD_TAG) and f".{TEST_BUILD_TAG}" in path.stem


def is_listed(path: PurePath) -> bool:
    """Whether a file named like *path* in ``input_sources/`` is listed as an input source by this build: everything
    but backups (:func:`is_backup`) and test copies, and while the mode is on also this build's own copies (an
    original is listed through its copy)."""
    if is_backup(path):
        return False
    return not is_test_copy(path) or (active() and is_copy(path))


def is_used(path: PurePath) -> bool:
    """Whether this build reads the project database *path* (input source or its conversion): while the mode is on
    only its own copies, otherwise everything but test copies."""
    return is_copy(path) if active() else not is_test_copy(path)


def copy_path(original: Path) -> Path:
    return original.with_name(f"{original.stem}.{TEST_BUILD_TAG}{original.suffix}")


def original_path(copy: Path) -> Path | None:
    """The original of this build's copy *copy* (:func:`copy_path` reversed); ``None`` for another name."""
    mark = f".{TEST_BUILD_TAG}"
    if not TEST_BUILD_TAG or not copy.stem.endswith(mark):
        return None
    return copy.with_name(f"{copy.stem[:-len(mark)]}{copy.suffix}")


def _schema_stale(path: Path) -> bool:
    """Whether the database *path* was left at the current data version by an older build of this release: a
    ``.sqlite`` at the current data version whose entity classes, definitions or list members differ from this
    FlexTool's schema with core and the database's installed extensions (``db_migration.head.schema_differs_ro``).  Read read-only; ``False`` when it cannot be
    read."""
    if not kind_of(path).upgraded:
        return False
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.db_migration.head import schema_differs_ro
    from flextool.update_flextool.frozen import read_db_version_ro

    return read_db_version_ro(path) == FLEXTOOL_DB_VERSION and schema_differs_ro(path) is True


def stale_original(copy: Path) -> Path | None:
    """The original of the test copy *copy* when an older test build left both at the current data version
    (:func:`_schema_stale`): the copy cannot be made again from it.  ``None`` otherwise."""
    if not _schema_stale(copy):
        return None
    original = original_path(copy)
    if original is None or not original.is_file() or not _schema_stale(original):
        return None
    return original


def stale_original_text(original: Path) -> str:
    """What to do about an original that an older test build upgraded (:func:`stale_original`)."""
    return (f"{original.name} is at this FlexTool's data version, but an older test build of FlexTool upgraded it: "
            f"its parameters differ from this FlexTool's, so its copy cannot be made again from it.  Rebuild "
            f"{original.name}, or restore it from the copy its upgrade kept beside it ({original.name}.v84.bak, or "
            f"another {original.name}.v<version>.bak); the next refresh then copies it again.")


def _refresh_stale_copy(original: Path, copy: Path) -> None:
    """Keep the copy *copy* that an older test build upgraded (:func:`_schema_stale`) as
    ``<copy>.v<version>.bak`` so that it is copied from *original* again; when *original* is in the same state, only
    warn (once a session).  A frozen copy is left as it is."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.frozen import FrozenCheckError, read_frozen
    from flextool.update_flextool.migration_backup import kept_copy_path

    if not _schema_stale(copy):
        return
    try:
        if read_frozen(copy) is not None:
            return
    except FrozenCheckError:
        return
    if stale_original(copy) is not None:
        if copy not in _warned_stale:
            _warned_stale.add(copy)
            logger.warning("Test build: %s", stale_original_text(original))
        return
    kept = kept_copy_path(copy, FLEXTOOL_DB_VERSION)
    try:
        os.replace(copy, kept)
    except OSError as exc:
        logger.error("Test build: could not move %s to %s (%s); it is used as it is.", copy, kept, exc)
        return
    logger.warning("Test build: %s was upgraded by an older test build of FlexTool; it is kept as %s and %s is "
                   "copied again.", copy.name, kept.name, original.name)


def _ensure_copy(original: Path) -> Path | None:
    """The copy of *original*, made now when it does not exist or an older test build upgraded it
    (:func:`_refresh_stale_copy`); ``None`` when it cannot be made."""
    copy = copy_path(original)
    if copy.exists():
        _refresh_stale_copy(original, copy)
    if not copy.exists():
        try:
            shutil.copy2(original, copy)
        except OSError as exc:
            logger.error("Test build: could not copy %s to %s (%s); the source is left out.", original, copy, exc)
            return None
        logger.warning("Test build: copied %s to %s.", original.name, copy.name)
    if copy not in _announced:
        _announced.add(copy)
        logger.warning(
            "Test build: input source %s is used through its copy %s; %s itself is never changed.  "
            "Delete the copy to copy the original again.", original.name, copy, original.name,
        )
    return copy


def input_files(files: Iterable[Path]) -> list[Path]:
    """The input-source files to list in place of *files* (one folder's files, sorted).

    While the mode is on each original is replaced by its copy (made when missing), a copy whose original is gone
    stays and copies of other test builds are left out; otherwise every test copy is left out.
    """
    files = list(files)
    if not active():
        return [path for path in files if is_listed(path)]
    used: list[Path] = []
    for path in files:
        if not is_listed(path):
            continue
        target = path if is_copy(path) else _ensure_copy(path)
        if target is not None and target not in used:
            used.append(target)
    return sorted(used)


def external_refs(refs: dict[str, str], project_path: Path) -> None:
    """Point each external reference of *refs* (name → project-relative POSIX path) at its copy, made when missing.

    Rewrites *refs* in place; they live in ``settings.<tag>.yaml`` (:func:`settings_file`), never in the released
    build's settings.  Unchanged while the mode is off.
    """
    if not active():
        return
    for ref_name, rel in list(refs.items()):
        if is_copy(PurePath(ref_name)):
            continue
        path = (project_path / rel).resolve()
        if not path.is_file():
            continue
        copy = _ensure_copy(path)
        if copy is None:
            continue
        del refs[ref_name]
        refs[copy.name] = (PurePath(rel).parent / copy.name).as_posix()
