"""Importing a project package (:func:`import_project`): the project name, unpacking, the settings it
keeps, and what the import tells the user."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import yaml

from flextool import project_paths
from flextool.project_package._common import (
    HELD_SUFFIX,
    ImportReport,
    NameClashError,
    PackageError,
    SETTINGS_FILE,
    SOLVER_CONFIG_DIR,
    _CHUNK,
    _DISK_MARGIN_BYTES,
    _hash_file,
    _rename_with_retry,
    component_problem,
)
from flextool.project_package._solver_config import (
    effective_solver_config_files,
    held_file_line,
    settle_shipped_solver_config,
    solver_config_activation_hint,
)
from flextool.project_package._verify import (
    _check_hashes,
    _check_members,
    _dest_rel,
    _manifest_of,
    _unfinished_message,
    version_messages,
)


# ---------------------------------------------------------------------------------------------------------------
# Import


def name_taken(projects_dir: str | Path, name: str) -> bool:
    """Whether *projects_dir* holds a project (or any entry) called *name*, compared case-insensitively."""
    projects_dir = Path(projects_dir)
    if not projects_dir.is_dir():
        return False
    lowered = name.lower()
    return any(entry.name.lower() == lowered for entry in projects_dir.iterdir())


def suggest_name(projects_dir: str | Path, name: str) -> str:
    """*name* when it is free, else the first free ``<name>_<n>`` (n = 2, 3, ...)."""
    if not name_taken(projects_dir, name):
        return name
    n = 2
    while name_taken(projects_dir, f"{name}_{n}"):
        n += 1
    return f"{name}_{n}"


def invalid_name_reason(name: str) -> str | None:
    """Why *name* cannot be a project folder name (``None`` when it can)."""
    if not name.strip():
        return "Enter a project name."
    if "/" in name or "\\" in name or name in (".", "..") or name.startswith("."):
        return "A project name cannot hold '/' or '\\' or start with '.'."
    if name != name.strip():
        return "A project name cannot start or end with a space."
    reason = component_problem(name)
    if reason is not None:
        return f"A project name cannot be used on Windows when it {reason}."
    return None


def import_project(
    zip_path: str | Path,
    projects_dir: str | Path,
    name: str | None = None,
    *,
    solver_config_dir: object = None,
) -> ImportReport:
    """Unpack the package *zip_path* as project *name* (default: the manifest's name) in *projects_dir*.

    Raises :class:`NameClashError` when the name is taken (case-insensitively) and :class:`PackageError` when a
    member name is unsafe, a checksum does not match or a database is newer than this FlexTool; nothing is written
    then.  A disk without room for the unpacked files, a folder that cannot be written and the like are a
    :class:`PackageError` too; the half-written folder is removed.  The shipped solver option files go to
    ``solver_config/`` of the project, screened (:func:`settle_shipped_solver_config`).  *solver_config_dir* (the
    workspace's folders, highest first; default ``$FLEXTOOL_SOLVER_CONFIG_DIR``, else ``./solver_config``) is
    only compared with them, never written.
    """
    projects_dir = Path(projects_dir)
    try:
        return _import(zip_path, projects_dir, name, solver_config_dir)
    except PackageError:
        raise
    except (OSError, OverflowError, ValueError) as exc:
        raise PackageError(f"Unable to import {zip_path} into {projects_dir}: {exc}") from exc


def _free_bytes(folder: Path) -> int | None:
    probe = folder
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def _import(
    zip_path: str | Path, projects_dir: Path, name: str | None, solver_config_dir: object,
) -> ImportReport:
    if (message := _unfinished_message(zip_path)) is not None:
        raise PackageError(message)
    try:
        zf = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise PackageError(f"Unable to read {zip_path}: {exc}") from exc
    with zf:
        manifest = _manifest_of(zf)
        target_name = manifest.project if name is None else name
        reason = invalid_name_reason(target_name)
        if reason is not None:
            raise PackageError(reason)
        if name_taken(projects_dir, target_name):
            raise NameClashError(target_name, suggest_name(projects_dir, target_name))
        problems = _check_members(zf, manifest)
        if problems:
            raise PackageError("The package is refused: " + " ".join(problems))
        version_problems, warnings = version_messages(manifest)
        if version_problems:
            raise PackageError(" ".join(version_problems))
        needed = sum(facts["bytes"] for facts in manifest.files.values())
        free = _free_bytes(projects_dir)
        if free is not None and needed + _DISK_MARGIN_BYTES > free:
            raise PackageError(f"The project needs {needed / 1e6:.1f} MB unpacked, but the disk of {projects_dir} "
                               f"has {free / 1e6:.1f} MB free. Free some space and import again.")
        hash_problems, _checked = _check_hashes(zf, manifest)
        if hash_problems:
            raise PackageError("The package is damaged; nothing was imported. " + " ".join(hash_problems))

        projects_dir.mkdir(parents=True, exist_ok=True)
        final = projects_dir / target_name
        partial = projects_dir / f".{target_name}.partial"
        if partial.exists():
            shutil.rmtree(partial)
        prefix = manifest.project + "/"
        try:
            partial.mkdir()
            for arcname, facts in manifest.files.items():
                dest = partial / _dest_rel(arcname[len(prefix):])
                if not dest.resolve().is_relative_to(partial.resolve()):
                    raise PackageError(f"Member '{arcname}' would be written outside the project folder.")
                dest.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with zf.open(arcname) as src, open(dest, "wb") as dst:
                    for chunk in iter(lambda: src.read(_CHUNK), b""):
                        digest.update(chunk)
                        dst.write(chunk)
                if digest.hexdigest() != facts.get("sha256"):
                    raise PackageError(f"{arcname}: the checksum changed while unpacking; nothing was imported.")
                mtime_ns = facts.get("mtime_ns")
                if isinstance(mtime_ns, int):
                    os.utime(dest, ns=(mtime_ns, mtime_ns))
            for sub in project_paths.project_subdirs():
                (partial / sub).mkdir(exist_ok=True)
            dropped_refs = _drop_outside_refs(partial)
            held, dropped = settle_shipped_solver_config(partial / SOLVER_CONFIG_DIR, drop_templates=True)
            if name_taken(projects_dir, target_name):
                raise NameClashError(target_name, suggest_name(projects_dir, target_name))
            # A project deleted earlier from this path may still be on this computer's trusted list: the received
            # project must not inherit it (item 240 B3).
            from flextool._solver_config_source import forget_trusted_folder
            forget_trusted_folder(final)
            _rename_with_retry(partial, final)
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise

    if dropped_refs:
        warnings.append(
            "The package's settings named input files outside the project folder; FlexTool left them out: "
            + ", ".join(dropped_refs) + ". Add such a file again in the FlexTool window if you need it.")
    report = ImportReport(target_name, final, manifest, warnings, solver_config_held=held,
                          solver_config_defaults=dropped)
    from flextool._solver_config_source import (
        SOLVER_NAMES,
        split_solver_config_dirs,
        workspace_solver_config_dirs,
    )

    own = final / SOLVER_CONFIG_DIR
    shipped = [(f"{s}.opt", own / f"{s}.opt") for s in SOLVER_NAMES if (own / f"{s}.opt").is_file()]
    shipped += [(file_name, own / (file_name + HELD_SUFFIX)) for file_name in held]
    if shipped:
        workspace = split_solver_config_dirs(solver_config_dir) or workspace_solver_config_dirs()  # type: ignore[arg-type]
        theirs = effective_solver_config_files(workspace)
        for file_name, path in sorted(shipped):
            mine = theirs.get(file_name)
            if mine is None:
                state = "not in workspace"
            elif _hash_file(mine) == _hash_file(path):
                state = "same"
            else:
                state = "different"
                report.solver_config_diffs[file_name] = _short_diff(mine, path)
            report.solver_config.append((file_name, state))
        if held or any(state != "same" for _name, state in report.solver_config):
            report.solver_config_hint = solver_config_activation_hint(final, workspace)
    return report


def _ref_outside(project_dir: Path, rel: object) -> bool:
    """Whether the settings path *rel* (relative to the project folder) is absolute, empty-but-set or leaves
    *project_dir*."""
    if not isinstance(rel, str) or not rel:
        return True
    if PurePosixPath(rel.replace("\\", "/")).is_absolute() or re.match(r"^[A-Za-z]:", rel):
        return True
    root = project_dir.resolve()
    return not (root / rel).resolve().is_relative_to(root)


def _drop_outside_refs(project_dir: Path) -> list[str]:
    """Remove from the unpacked ``settings.yaml`` the input sources that point outside the project folder; return
    their names.

    A package made by :func:`export_project` has no ``external_refs`` (they name files on the sender's computer),
    but a package made by hand could point a source at any file on this computer, which a run would then migrate
    and the assistant read.  Dropped: every ``external_refs`` entry whose path leaves the project, the path
    (not the name or number) of every ``source_registry`` record outside the project, and every
    ``input_source_numbers`` and ``checked_input_sources`` entry keyed by such a path (both are keyed by the
    source's path).
    """
    path = project_dir / SETTINGS_FILE
    if not path.is_file():
        return []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PackageError(f"The project settings ({SETTINGS_FILE}) in the package cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        return []
    dropped: list[str] = []
    refs = data.get("external_refs")
    original_refs = dict(refs) if isinstance(refs, dict) else {}
    if isinstance(refs, dict):
        kept = {k: v for k, v in refs.items() if not _ref_outside(project_dir, v)}
        dropped.extend(str(k) for k in refs if k not in kept)
        data["external_refs"] = kept
    elif refs is not None:
        data["external_refs"] = {}
        dropped.append("external_refs")
    registry = data.get("source_registry")
    if isinstance(registry, dict):
        for record in registry.values():
            if isinstance(record, dict) and record.get("path") and _ref_outside(project_dir, record["path"]):
                record["path"] = ""
                name = str(record.get("name") or "")
                if name and name not in dropped:
                    dropped.append(name)
    numbers = data.get("input_source_numbers")
    outside_numbers = ([k for k in numbers if _ref_outside(project_dir, str(k))]
                       if isinstance(numbers, dict) else [])
    for key in outside_numbers:
        del numbers[key]
    if not dropped and not outside_numbers:
        return []
    if isinstance(data.get("checked_input_sources"), list):
        # Ticked sources are keyed by path (a file name of an earlier FlexTool becomes the path it named): a dropped
        # source is no longer offered; one of the same name in input_sources/ keeps its tick.
        from flextool.scenario_key import path_keyed_sources

        data["checked_input_sources"] = [c for c in path_keyed_sources(data["checked_input_sources"], original_refs)
                                         if not _ref_outside(project_dir, c)]
    mtime_ns = path.stat().st_mtime_ns
    path.write_text(yaml.dump(data, default_flow_style=False, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return dropped


def _short_diff(mine: Path, shipped: Path, limit: int = 40) -> list[str]:
    """The unified diff of two small text files (at most *limit* lines)."""
    import difflib

    def lines(path: Path) -> list[str]:
        try:
            return path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []

    diff = list(difflib.unified_diff(lines(mine), lines(shipped), "workspace", "shipped", lineterm="", n=0))
    return diff[:limit] + (["..."] if len(diff) > limit else [])


def describe_import(report: ImportReport) -> list[str]:
    """Lines that tell the user what an import did (for the CLI and the GUI)."""
    lines = [f"Imported project '{report.name}' to {report.project_path}."]
    if report.manifest.results:
        lines.append("Result runs: " + ", ".join(report.manifest.results))
    lines.extend(report.warnings)
    for name, state in report.solver_config:
        if state == "same":
            lines.append(f"Solver options {name}: the same as this workspace's.")
        elif state == "different":
            diff = report.solver_config_diffs.get(name) or []
            lines.append(f"Solver options {name}: different from this workspace's."
                         + ("\n" + "\n".join(diff) if diff else ""))
        else:
            lines.append(f"Solver options {name}: this workspace uses FlexTool's default.")
    for name, problems in report.solver_config_held.items():
        lines.append(held_file_line(name, problems))
    for name in report.solver_config_defaults:
        lines.append(f"Solver options {name}: an unedited FlexTool template, not unpacked (runs use the "
                     "workspace's file or FlexTool's default).")
    if report.solver_config_hint:
        lines.append(report.solver_config_hint)
    return lines
