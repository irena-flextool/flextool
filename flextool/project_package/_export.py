"""Writing a project package (:func:`export_project`)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import yaml

from flextool.project_package._common import (
    AXIS_BOUNDS_NAME,
    DROPPED_SETTINGS,
    EXECUTABLE_SUFFIXES,
    INPUT_DIR,
    MANIFEST_NAME,
    Manifest,
    PLOT_SETTINGS_FILE,
    PackageError,
    PackageExistsError,
    RESULTS_DIR,
    RUN_LOG_NAME,
    RUN_STATUS_NAME,
    SETTINGS_FILE,
    SOLVER_CONFIG_DIR,
    _CHUNK,
    _case_clashes,
    _files_under,
    _input_files,
    _load_settings,
    _portability_problem,
    _versions,
)
from flextool.project_package._solver_config import (
    effective_solver_config_files,
    project_solver_config_dirs,
    screen_export_solver_config,
    withheld_file_line,
)
from flextool.project_package._runs import active_run_message, axis_bounds_for_runs, list_runs, scrub_run_status
from flextool.project_package._verify import _in_nested_solver_config
from flextool.source_kinds import SourceKind, kind_of_file, unsaved_text, wal_of


def always_included(project_dir: str | Path, solver_config_dir: object = None) -> dict:
    """What every package of *project_dir* holds: ``{"inputs": [(name, bytes)], "left_out": [names], "external":
    [(name, path, exists)], "settings": bool, "plot_settings": bool, "solver_config_files": {name: path},
    "solver_config_dirs": [folders], "solver_config_withheld": {name: (path, problems)}}`` (*left_out*: the files
    of ``input_sources/`` that are not input sources, :func:`_input_files`; the option files of
    :func:`effective_solver_config_files` for the ladder of :func:`project_solver_config_dirs`, split by
    :func:`screen_export_solver_config`)."""
    project_dir = Path(project_dir)
    settings = _load_settings(project_dir)
    carried, left_out = _input_files(project_dir)
    inputs = [(p.relative_to(project_dir / INPUT_DIR).as_posix(), p.stat().st_size) for p in carried]
    external = []
    for name, rel in (settings.get("external_refs") or {}).items():
        path = (project_dir / rel).resolve()
        external.append((name, path, path.is_file()))
    folders = project_solver_config_dirs(project_dir, solver_config_dir)
    shipped, withheld = screen_export_solver_config(effective_solver_config_files(folders))
    return {
        "inputs": inputs, "left_out": [p.relative_to(project_dir / INPUT_DIR).as_posix() for p in left_out],
        "external": external, "settings": (project_dir / SETTINGS_FILE).is_file(),
        "plot_settings": (project_dir / PLOT_SETTINGS_FILE).is_file(),
        "solver_config_files": shipped, "solver_config_dirs": folders, "solver_config_withheld": withheld,
    }


def _bundled_name(name: str, taken: set[str]) -> str:
    """*name*, or ``<stem>_external<n><suffix>`` when a file of that name is in ``input_sources`` already."""
    if name.lower() not in taken:
        return name
    stem, suffix = Path(name).stem, Path(name).suffix
    n = 1
    while True:
        candidate = f"{stem}_external{'' if n == 1 else n}{suffix}"
        if candidate.lower() not in taken:
            return candidate
        n += 1


def _portable_settings(settings: dict, bundled: dict[str, str], external: dict[str, str],
                       left_out: list[str] | None = None) -> dict:
    """*settings* without the machine-specific keys; bundled external sources point at ``input_sources/``,
    under their own source numbers.  The registry path of an external source left out of the package is blanked
    and its ``input_source_numbers`` and ``checked_input_sources`` entries (keyed by that path) dropped: the path
    named a place on the sender's computer.  Its name and number stay in the registry, so its runs keep their source."""
    out = {k: v for k, v in settings.items() if k not in DROPPED_SETTINGS}
    left_rels = {external[name] for name in (left_out or []) if name in external}
    if not bundled and not left_rels:
        return out
    numbers = {k: v for k, v in (out.get("input_source_numbers") or {}).items() if k not in left_rels}
    registry = {k: dict(v) if isinstance(v, dict) else v for k, v in (out.get("source_registry") or {}).items()}
    for record in registry.values():
        if isinstance(record, dict) and record.get("path") in left_rels:
            record["path"] = ""
    checked = [c for c in out.get("checked_input_sources") or [] if c not in left_rels]
    for old, new in bundled.items():
        rel = external[old]
        new_rel = f"{INPUT_DIR}/{new}"
        if rel in numbers:
            numbers[new_rel] = numbers.pop(rel)
        number = numbers.get(new_rel)
        for key, record in registry.items():
            if isinstance(record, dict) and (record.get("path") == rel or (
                    number is not None and key == str(number))):
                record["path"] = new_rel
                record["name"] = new
        if number is not None and str(number) not in registry:
            registry[str(number)] = {"name": new, "path": new_rel}
        checked = [new_rel if c == rel else c for c in checked]
    if "input_source_numbers" in out or numbers:
        out["input_source_numbers"] = numbers
    if "source_registry" in out or registry:
        out["source_registry"] = registry
    if "checked_input_sources" in out:
        out["checked_input_sources"] = checked
    return out


def _db_facts(path: Path, kind: SourceKind) -> tuple[int | None, str | None]:
    """The data version and the frozen marker value of a database, read-only."""
    if kind.only_read:
        return _nodal_version(path), None
    from flextool.update_flextool import frozen as fz

    version = fz.read_db_version_ro(path)
    try:
        info = fz.read_frozen(path)
    except fz.FrozenCheckError as exc:
        raise PackageError(str(exc)) from exc
    return version, (info.to_value() if info is not None else None)


# ---------------------------------------------------------------------------------------------------------------
# Export


@dataclass
class _Entry:
    arcname: str          # under <Name>/
    source: Path | None   # a file to copy, or None for *data*
    data: bytes | None = None
    #: The modification time to record (default: the source's, or now for *data*).
    mtime_ns: int | None = None
    #: Check that *source* does not change while it is copied (``False`` for a snapshot taken by FlexTool).
    watch: bool = True


def _nodal_version(path: Path) -> int | None:
    """The data version of the nodal-db file *path*, ``None`` for one that cannot be read.  One that a program is writing has
    a part of its data elsewhere, so it is not packed."""
    from flextool._errors import FlexToolConfigError, InputInUseError, InputVersionError
    from flextool.input_data import load_input

    if wal_of(path).exists():
        raise PackageError(f"{unsaved_text(path)} Then export again.")
    try:
        details = load_input(path, alternatives="all", parameters="names", classes=[], lock_timeout=1.0).whole.details
    except InputInUseError as exc:
        if exc.by_flextool:
            raise PackageError(f"FlexTool is still reading {path.name} for something else. Export again in a moment.") from exc
        raise PackageError(f"{path.name} is open in another program. Close it there, and export again.") from exc
    except InputVersionError as exc:
        return exc.found
    except FlexToolConfigError:
        return None
    return details.version if details is not None else None


def _sqlite_has_writer_files(path: Path) -> bool:
    path = path.resolve()  # (SQLite keeps them beside the file behind a link)
    return any(path.with_name(path.name + suffix).exists() for suffix in ("-journal", "-wal"))


def _sqlite_snapshot(path: Path, dest: Path) -> None:
    """A consistent copy of the database *path* in *dest*, read through a read-only connection."""
    from flextool.update_flextool.database_copy import DatabaseCopyError, copy_whole
    from flextool.update_flextool.frozen import _connect_ro
    from flextool.update_flextool.left_journal import JournalLeftError

    try:
        with closing(_connect_ro(path, 30)) as src, closing(sqlite3.connect(dest)) as dst:
            src.backup(dst)
    except JournalLeftError:        # (it can be taken back in the copy)
        try:
            copy_whole(path, dest)
        except DatabaseCopyError as exc:
            raise PackageError(f"{exc} Then export again.") from exc
    except sqlite3.Error as exc:
        raise PackageError(f"Unable to take a consistent copy of {path} ({exc}). It may be in the middle of a "
                           "change: close the program that writes to it (the database editor, an import) and "
                           "export again.") from exc


def _zip_time(mtime_ns: int) -> tuple[int, int, int, int, int, int]:
    stamp = min(max(mtime_ns / 1e9, 315_576_000.0), 4_102_444_800.0)   # zip dates: 1980 to 2107
    return time.localtime(stamp)[:6]


def export_project(
    project_dir: str | Path,
    zip_path: str | Path,
    runs: list[str] | None = None,
    include_external: bool = True,
    *,
    solver_config_dir: object = None,
    progress: Callable[[int, int], None] | None = None,
    overwrite: bool = False,
    scrub_run_records: bool = True,
) -> Manifest:
    """Write the package of *project_dir* to *zip_path*; returns its manifest.

    *runs* are the result runs (folder names under ``output_parquet``) to include: ``None`` or ``[]`` includes
    none; a run that is still being written is refused.  *include_external* copies the external input files into
    ``input_sources/`` of the package (same source numbers).  *solver_config_dir* (one folder or a list,
    highest first) defaults to the project's ladder, :func:`project_solver_config_dirs`.  *progress(done_bytes, total_bytes)* is called while the files are written.
    The zip is written next to *zip_path* and renamed into place when complete; an existing *zip_path* raises
    :class:`PackageExistsError` unless *overwrite*.  *scrub_run_records* (the default) replaces this computer's
    paths, user name and host name in each run's ``_run_status.json`` and leaves ``_run.log`` out.  Every failure
    is a :class:`PackageError`.
    """
    zip_path = Path(zip_path)
    try:
        return _export(Path(project_dir), zip_path, runs, include_external, solver_config_dir, progress,
                       overwrite, scrub_run_records)
    except PackageError:
        raise
    except OSError as exc:
        raise PackageError(f"Unable to write the package {zip_path}: {exc}") from exc


def _export(
    project_dir: Path,
    zip_path: Path,
    runs: list[str] | None,
    include_external: bool,
    solver_config_dir: object,
    progress: Callable[[int, int], None] | None,
    overwrite: bool,
    scrub_run_records: bool,
) -> Manifest:
    project_dir = project_dir.resolve()
    if not project_dir.is_dir():
        raise PackageError(f"No project folder at {project_dir}")
    name = project_dir.name
    if zip_path.resolve().is_relative_to(project_dir):
        raise PackageError("Write the package outside the project folder.")
    if zip_path.exists() and not overwrite:
        raise PackageExistsError(zip_path)
    settings = _load_settings(project_dir)
    available = {r.name: r for r in list_runs(project_dir)}
    runs = list(dict.fromkeys(runs or []))
    unknown = [r for r in runs if r not in available]
    if unknown:
        raise PackageError(f"No result run named {', '.join(unknown)} in {project_dir / RESULTS_DIR}")
    active = [r for r in runs if available[r].active]
    if active:
        raise PackageError(active_run_message(active))

    warnings: list[str] = []
    entries: list[_Entry] = []
    # Only the input sources: a backup, a program, a nested solver_config/ or any other file there stays home.
    inputs, _left_out = _input_files(project_dir)
    taken = {p.name.lower() for p in inputs}
    for path in inputs:
        entries.append(_Entry(f"{INPUT_DIR}/{path.name}", path))
        if path.with_name("~$" + path.name).exists():
            warnings.append(f"{path.name} is open in Excel: the package holds its last saved version.")

    external = {str(k): str(v) for k, v in (settings.get("external_refs") or {}).items()}
    bundled: dict[str, str] = {}
    not_included: list[str] = []
    for ext_name, rel in external.items():
        src = (project_dir / rel).resolve()
        if not include_external or not src.is_file():
            not_included.append(ext_name)
            continue
        packaged = _bundled_name(ext_name, taken)
        taken.add(packaged.lower())
        bundled[ext_name] = packaged
        entries.append(_Entry(f"{INPUT_DIR}/{packaged}", src))
        if src.with_name("~$" + src.name).exists():
            warnings.append(f"{src.name} is open in Excel: the package holds its last saved version.")

    if settings or (project_dir / SETTINGS_FILE).is_file():
        portable = _portable_settings(settings, bundled, external, not_included)
        text = yaml.dump(portable, default_flow_style=False, sort_keys=False, allow_unicode=True)
        entries.append(_Entry(SETTINGS_FILE, None, text.encode("utf-8")))
    if (project_dir / PLOT_SETTINGS_FILE).is_file():
        entries.append(_Entry(PLOT_SETTINGS_FILE, project_dir / PLOT_SETTINGS_FILE))

    opts, withheld = screen_export_solver_config(
        effective_solver_config_files(project_solver_config_dirs(project_dir, solver_config_dir)))
    warnings.extend(withheld_file_line(opt_name, path, problems) for opt_name, (path, problems) in withheld.items())
    for opt_name, path in opts.items():
        entries.append(_Entry(f"{SOLVER_CONFIG_DIR}/{opt_name}", path))

    if runs:
        base = project_dir / RESULTS_DIR
        bounds = axis_bounds_for_runs(project_dir, runs)
        if bounds is not None:
            entries.append(_Entry(f"{RESULTS_DIR}/{AXIS_BOUNDS_NAME}", None, bounds,
                                  (base / AXIS_BOUNDS_NAME).stat().st_mtime_ns))
        for run in runs:
            for path in _files_under(base / run):
                arcname = f"{RESULTS_DIR}/{path.relative_to(base).as_posix()}"
                if path.suffix.lower() in EXECUTABLE_SUFFIXES:
                    warnings.append(f"{arcname} is a program or script: it is not in the package.")
                    continue
                if _in_nested_solver_config(arcname):
                    warnings.append(f"{arcname} is in a solver option folder: it is not in the package.")
                    continue
                if scrub_run_records and path.parent == base / run and path.name == RUN_LOG_NAME:
                    continue
                if scrub_run_records and path.parent == base / run and path.name == RUN_STATUS_NAME:
                    try:
                        status = json.loads(path.read_text(encoding="utf-8"))
                    except ValueError as exc:
                        raise PackageError(f"The run record {path} cannot be read: {exc}") from exc
                    data = json.dumps(scrub_run_status(status, project_dir), indent=2, ensure_ascii=False)
                    entries.append(_Entry(arcname, None, data.encode("utf-8"), path.stat().st_mtime_ns))
                    continue
                entries.append(_Entry(arcname, path))

    rels = [e.arcname for e in entries]
    problems = [p for p in (_portability_problem(rel) for rel in rels) if p] + _case_clashes(rels)
    if problems:
        raise PackageError("These files cannot be packaged, because a package must unpack on Windows, macOS "
                           "and Linux; rename them: " + " ".join(problems))

    versions = _versions()
    manifest = Manifest(
        project=name, created=datetime.now().astimezone().isoformat(timespec="seconds"),
        python=platform.python_version(), platform=sys.platform, results=runs,
        stale_runs=[r for r in runs if available[r].stale], dropped_settings=list(DROPPED_SETTINGS),
        bundled_external=bundled, external_not_included=not_included, solver_config=list(opts),
        run_records_scrubbed=scrub_run_records, export_warnings=warnings, **versions,
    )

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    partial = zip_path.with_name(zip_path.name + ".partial")
    scratch = Path(tempfile.mkdtemp(prefix=".flextool-export-", dir=zip_path.parent))
    try:
        for i, entry in enumerate(entries):
            kind = kind_of_file(entry.source) if entry.source is not None else None
            if kind is None or not (kind.spine_database or kind.only_read):
                continue
            if kind.spine_database and _sqlite_has_writer_files(entry.source):
                snapshot = scratch / f"{i}.sqlite"
                mtime_ns = entry.source.stat().st_mtime_ns
                _sqlite_snapshot(entry.source, snapshot)
                entry.source, entry.mtime_ns, entry.watch = snapshot, mtime_ns, False
            version, frozen_value = _db_facts(entry.source, kind)
            manifest.db_versions[entry.arcname] = version
            if version is None:
                warnings.append(f"The data version of {entry.arcname} could not be read (locked, or not a "
                                "FlexTool database): the receiver is not warned if it is newer than theirs.")
            if frozen_value is not None:
                manifest.frozen[entry.arcname] = frozen_value

        total = sum(e.source.stat().st_size if e.source is not None else len(e.data or b"") for e in entries)
        done = 0
        with zipfile.ZipFile(partial, "w", allowZip64=True) as zf:
            for entry in entries:
                arcname = f"{name}/{entry.arcname}"
                before = entry.source.stat() if entry.source is not None else None
                if entry.mtime_ns is not None:
                    mtime_ns = entry.mtime_ns
                elif before is not None:
                    mtime_ns = before.st_mtime_ns
                else:
                    mtime_ns = time.time_ns()
                info = zipfile.ZipInfo(arcname, _zip_time(mtime_ns))
                info.external_attr = 0o644 << 16
                info.compress_type = (zipfile.ZIP_STORED if arcname.lower().endswith(".parquet")
                                      else zipfile.ZIP_DEFLATED)
                digest = hashlib.sha256()
                size = 0
                with zf.open(info, "w", force_zip64=True) as dst:
                    if entry.source is not None:
                        with open(entry.source, "rb") as src:
                            for chunk in iter(lambda: src.read(_CHUNK), b""):
                                digest.update(chunk)
                                dst.write(chunk)
                                size += len(chunk)
                                done += len(chunk)
                                if progress is not None:
                                    progress(done, total)
                    else:
                        data = entry.data or b""
                        digest.update(data)
                        dst.write(data)
                        size = len(data)
                        done += size
                if entry.source is not None and entry.watch and before is not None:
                    after = entry.source.stat()
                    if after.st_mtime_ns != before.st_mtime_ns or after.st_size != size:
                        raise PackageError(f"{entry.source} changed while it was being exported. Wait until "
                                           "the program writing it is done and export again.")
                manifest.files[arcname] = {"sha256": digest.hexdigest(), "bytes": size, "mtime_ns": mtime_ns}
            zf.writestr(MANIFEST_NAME, json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False),
                        compress_type=zipfile.ZIP_DEFLATED)
        os.replace(partial, zip_path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if progress is not None:
        progress(total, total)
    return manifest

