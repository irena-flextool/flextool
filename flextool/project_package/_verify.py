"""Reading and checking a project package without unpacking it (:func:`read_manifest`, :func:`verify_package`)."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path, PurePosixPath


from flextool.project_package._common import (
    CHECKSUM_NOTE,
    EXECUTABLE_SUFFIXES,
    MANIFEST_NAME,
    Manifest,
    PACKAGE_TOP_LEVEL,
    PLOT_SETTINGS_FILE,
    PackageError,
    SETTINGS_FILE,
    SOLVER_CONFIG_DIR,
    VerifyReport,
    _CHUNK,
    _MAX_MTIME_NS,
    _SOLVER_CONFIG_FOLDER_KEYS,
    _case_clashes,
    _portability_problem,
    _target_db_version,
    _versions,
    component_problem,
    is_newer_version,
    pip_line,
)
from flextool.source_kinds import kind_of


# ---------------------------------------------------------------------------------------------------------------
# Reading and checking a package


def _unfinished_message(zip_path: str | Path) -> str | None:
    if str(zip_path).endswith(".partial"):
        return f"{zip_path} is an unfinished package (its export was stopped); export it again."
    return None


def read_manifest(zip_path: str | Path) -> Manifest:
    """The manifest of a package, without unpacking anything."""
    if (message := _unfinished_message(zip_path)) is not None:
        raise PackageError(message)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            return _manifest_of(zf)
    except (OSError, zipfile.BadZipFile) as exc:
        raise PackageError(f"Unable to read {zip_path}: {exc}") from exc


def _manifest_of(zf: zipfile.ZipFile) -> Manifest:
    try:
        raw = zf.read(MANIFEST_NAME)
    except KeyError:
        raise PackageError("This file is not a FlexTool project package (it has no manifest.json).") from None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PackageError(f"The manifest.json of the package cannot be read: {exc}") from exc
    return Manifest.from_dict(data)


def _unsafe(name: str) -> bool:
    """A member name that is absolute or leaves its folder (zip-slip)."""
    if not name or name.startswith(("/", "\\")) or "\\" in name or re.match(r"^[A-Za-z]:", name):
        return True
    return any(part in ("..", "") for part in PurePosixPath(name).parts) or name != PurePosixPath(name).as_posix()


def _in_nested_solver_config(rel: str) -> bool:
    """Whether the project file *rel* (relative POSIX path) lies in a solver option folder other than the top-level
    ``solver_config/`` (any folder named ``solver_config``, in any case)."""
    folders = rel.split("/")[:-1]
    return any(
        name.casefold() in _SOLVER_CONFIG_FOLDER_KEYS and not (depth == 0 and name == SOLVER_CONFIG_DIR)
        for depth, name in enumerate(folders)
    )


def _content_problem(rel: str) -> str | None:
    """Why the project file *rel* (relative POSIX path under ``<Name>/``) is not one a package may hold: outside the
    entries of :data:`PACKAGE_TOP_LEVEL`, a program or script (:data:`EXECUTABLE_SUFFIXES`), a solver option
    file that is not ``solver_config/<name>.opt``, or a file in a solver option folder elsewhere
    (:func:`_in_nested_solver_config`)."""
    parts = rel.split("/")
    top = parts[0]
    if _in_nested_solver_config(rel):
        return (f"'{rel}': a package may carry solver options only in its top-level {SOLVER_CONFIG_DIR}/ folder "
                "(spelled in lower case).")
    if top not in PACKAGE_TOP_LEVEL or (top in (SETTINGS_FILE, PLOT_SETTINGS_FILE)) != (len(parts) == 1):
        return (f"'{rel}' is not part of a FlexTool project (a package holds only {', '.join(PACKAGE_TOP_LEVEL)}).")
    if PurePosixPath(parts[-1]).suffix.lower() in EXECUTABLE_SUFFIXES:
        return f"'{rel}' is a program or script, which a FlexTool project never holds."
    if top == SOLVER_CONFIG_DIR and (len(parts) != 2 or not parts[1].lower().endswith(".opt")):
        return f"'{rel}': the solver_config folder of a package holds only .opt files."
    return None


def _facts_problem(arcname: str, facts: object) -> str | None:
    """Why the manifest entry *facts* of *arcname* is not a valid ``{"sha256", "bytes", "mtime_ns"}``."""
    if not isinstance(facts, dict) or not isinstance(facts.get("sha256"), str):
        return f"Manifest entry '{arcname}' has no checksum."
    size = facts.get("bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        return f"Manifest entry '{arcname}' has no valid size."
    mtime_ns = facts.get("mtime_ns")
    if mtime_ns is not None and (isinstance(mtime_ns, bool) or not isinstance(mtime_ns, int)
                                 or not 0 <= mtime_ns <= _MAX_MTIME_NS):
        return f"Manifest entry '{arcname}' has a modification time that is not a time ({mtime_ns!r})."
    return None


def _check_members(zf: zipfile.ZipFile, manifest: Manifest) -> list[str]:
    """Problems with the member names and the manifest entries: unsafe or non-portable names, names that differ
    only in case, members not in the manifest, manifest files not there, sizes and times that are not valid."""
    problems = []
    prefix = manifest.project + "/"
    if _unsafe(manifest.project) or "/" in manifest.project:
        problems.append(f"The project name '{manifest.project}' in the manifest is not a folder name.")
    elif (reason := component_problem(manifest.project)) is not None:
        problems.append(f"The project name '{manifest.project}' in the manifest {reason}.")
    names = set()
    for info in zf.infolist():
        if info.filename == MANIFEST_NAME or info.is_dir():
            continue
        names.add(info.filename)
        if _unsafe(info.filename) or not info.filename.startswith(prefix):
            problems.append(f"Member '{info.filename}' would be written outside the project folder.")
        elif info.filename not in manifest.files:
            problems.append(f"Member '{info.filename}' is not listed in the manifest.")
    dests = []
    for listed, facts in manifest.files.items():
        if _unsafe(listed) or not listed.startswith(prefix):
            problems.append(f"Manifest entry '{listed}' would be written outside the project folder.")
            continue
        if listed not in names:
            problems.append(f"File '{listed}' of the manifest is not in the package.")
        reason = _portability_problem(listed[len(prefix):])
        if reason is not None:
            problems.append(f"Member {reason}.")
        reason = _content_problem(listed[len(prefix):])
        if reason is not None:
            problems.append(reason)
        reason = _facts_problem(listed, facts)
        if reason is not None:
            problems.append(reason)
        dests.append(listed[len(prefix):])
    problems.extend(_case_clashes(dests))
    return problems


def _check_hashes(zf: zipfile.ZipFile, manifest: Manifest) -> tuple[list[str], int]:
    problems = []
    checked = 0
    for arcname, facts in manifest.files.items():
        try:
            info = zf.getinfo(arcname)
        except KeyError:
            continue  # reported by _check_members
        digest = hashlib.sha256()
        size = 0
        try:
            with zf.open(info) as src:
                for chunk in iter(lambda: src.read(_CHUNK), b""):
                    digest.update(chunk)
                    size += len(chunk)
        except (zipfile.BadZipFile, OSError) as exc:
            problems.append(f"{arcname}: cannot be read ({exc}).")
            continue
        checked += 1
        if digest.hexdigest() != facts.get("sha256") or size != facts.get("bytes"):
            problems.append(f"{arcname}: the checksum does not match the manifest (the file is damaged).")
    return problems, checked


def version_messages(manifest: Manifest) -> tuple[list[str], list[str]]:
    """``(blocking problems, warnings)`` of the manifest's versions against this FlexTool."""
    problems, warnings = [], []
    target = _target_db_version()
    for path, version in sorted(manifest.db_versions.items()):
        if isinstance(version, int) and version > target:
            problems.append(f"{path} is at FlexTool data version {version}; this FlexTool reads up to version "
                            f"{target}. It cannot be opened: upgrade FlexTool.")
        elif isinstance(version, int) and version < target and kind_of(path).only_read:
            warnings.append(f"{path} is at data version {version}; this FlexTool needs version {target}. A nodal-db file "
                            "cannot be upgraded: its scenarios do not run.")
        elif isinstance(version, int) and version < target:
            frozen = " It is frozen: FlexTool asks before migrating it." if path in manifest.frozen else ""
            warnings.append(f"{path} is at data version {version}; it is migrated to version {target} when the "
                            f"project is opened.{frozen}")
    ours = _versions()["flextool"]
    if is_newer_version(manifest.flextool, ours):
        warnings.append(f"The package was made with FlexTool {manifest.flextool}, newer than this FlexTool "
                        f"({ours}): results and inputs may use features this version lacks.")
    installed = _versions()
    for key, label in (("polar_high", "polar-high"), ("highspy", "highspy")):
        theirs, mine = getattr(manifest, key), installed.get(key)
        if theirs and mine and theirs != mine:
            warnings.append(f"The package was made with {label} {theirs}; this computer has {mine}. A re-run "
                            "can differ slightly.")
    if manifest.stale_runs:
        warnings.append("The input of these runs changed after the run: " + ", ".join(manifest.stale_runs))
    for name in manifest.external_not_included:
        warnings.append(f"Input {name} was not in the package (it was outside the project folder and left out, "
                        "or missing): its scenarios cannot be run again until you add that file.")
    return problems, warnings


def verify_package(zip_path: str | Path) -> VerifyReport:
    """Check a package without unpacking it: member names, every checksum, and the versions."""
    if (message := _unfinished_message(zip_path)) is not None:
        return VerifyReport(None, [message])
    try:
        zf = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        return VerifyReport(None, [f"Unable to read {zip_path}: {exc}"])
    with zf:
        try:
            manifest = _manifest_of(zf)
        except PackageError as exc:
            return VerifyReport(None, [str(exc)])
        problems = _check_members(zf, manifest)
        hash_problems, checked = _check_hashes(zf, manifest)
        version_problems, warnings = version_messages(manifest)
    return VerifyReport(manifest, problems + hash_problems + version_problems, warnings, checked)



def describe_verify(report: VerifyReport) -> list[tuple[str, str]]:
    """The report of :func:`verify_package` as ``(kind, line)`` pairs, *kind* one of ``"info"``, ``"warning"``,
    ``"problem"`` and ``"ok"`` (the last line, only when every check passed): what the package holds and was made
    with, the warnings, the problems.  The terminal's ``flextool-project verify`` and the window's **Verify…** say
    the same."""
    lines: list[tuple[str, str]] = []
    manifest = report.manifest
    if manifest is not None:
        lines.append(("info", f"Project {manifest.project}, created {manifest.created} with FlexTool "
                              f"{manifest.flextool} (polar-high {manifest.polar_high}, highspy {manifest.highspy}, "
                              f"polars {manifest.polars}, spinedb_api {manifest.spinedb_api}, Python "
                              f"{manifest.python}, {manifest.platform})."))
        for path, version in sorted(manifest.db_versions.items()):
            frozen = f", frozen ({manifest.frozen[path]})" if path in manifest.frozen else ""
            lines.append(("info", f"  {path}: data version {version}{frozen}"))
        lines.append(("info", "Result runs: " + (", ".join(manifest.results) if manifest.results else "none")))
        if manifest.solver_config:
            lines.append(("info", "Solver options: " + ", ".join(manifest.solver_config)
                          + f" (unpacked to {SOLVER_CONFIG_DIR}/ of the project; its runs use them ahead of the "
                            "workspace's, with the input database's rules until you trust the project's solver "
                            "option files)"))
        line = pip_line(manifest)
        if line:
            lines.append(("info", f"To run with the same FlexTool and solver libraries: {line}"))
    lines += [("warning", warning) for warning in report.warnings]
    lines += [("problem", problem) for problem in report.problems]
    if report.ok:
        lines.append(("ok", f"OK: {report.checked_files} files match their checksums. {CHECKSUM_NOTE}"))
    return lines
