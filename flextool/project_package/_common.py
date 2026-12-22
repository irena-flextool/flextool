"""Shared parts of project packages: names and limits, errors, the manifest and the reports, versions, file and
name checks, the project's settings."""
from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from flextool import project_paths


logger = logging.getLogger(__name__)

FORMAT = "flextool.project"
FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"
PACKAGE_SUFFIX = ".flextool.zip"

#: A package holds the base names of a normal build (``flextool.project_paths``), also when a test build makes it.
SETTINGS_FILE = project_paths.SETTINGS
PLOT_SETTINGS_FILE = "plot_settings.yaml"
INPUT_DIR = "input_sources"
RESULTS_DIR = project_paths.PARQUET
SOLVER_CONFIG_DIR = "solver_config"
#: Where an earlier 4.4 development build's import put the shipped solver option files inside the project (not read
#: by a run); the FlexTool window renames it to ``solver_config/`` (:func:`adopt_imported_solver_config`).
IMPORTED_SOLVER_CONFIG_DIR = "imported_solver_config"
#: The suffix of a shipped option file kept back for the user to check (:func:`settle_shipped_solver_config`).
HELD_SUFFIX = ".review"

#: ``settings.yaml`` keys that belong to one machine: left out of a package.
DROPPED_SETTINGS = ("execution_limits", "max_workers", "scenario_resource_history", "external_refs")
#: Project folders and files never packaged: FlexTool makes them again from the results, or they are scratch.
REGENERATED = (
    project_paths.PLOTS, project_paths.CSV, project_paths.EXCEL, project_paths.PLOT_COMPARISONS,
    project_paths.PARQUET_COMPARISON, project_paths.RESULTS_DB, f"{project_paths.RESULTS_DB}.lock", "work", "converted",
    "intermediate",
)
_CHUNK = 1 << 20
#: The run record and the run log of a result run (``flextool.run_record``).
RUN_STATUS_NAME = "_run_status.json"
RUN_LOG_NAME = "_run.log"
#: The shared y-axis ranges of the result viewer, one entry per run (``flextool.plot_outputs.shared_manifest``).
AXIS_BOUNDS_NAME = "_axis_bounds.json"
#: Run states that mean the run may still be writing its folder (``flextool.run_record.effective_state``).
ACTIVE_RUN_STATES = ("running", "unknown")
#: The top-level entries a package may hold under ``<Name>/`` (what :func:`export_project` writes); import refuses a
#: package with anything else.
PACKAGE_TOP_LEVEL = (INPUT_DIR, RESULTS_DIR, SOLVER_CONFIG_DIR, SETTINGS_FILE, PLOT_SETTINGS_FILE)
#: File types import refuses anywhere in a package: programs and scripts that Python, the operating system or a
#: double click would run, none of which a FlexTool project holds.  A project folder opened in FlexTool must not
#: carry code (a ``flextool/__init__.py`` there could replace FlexTool's own).
EXECUTABLE_SUFFIXES = frozenset({
    ".py", ".pyc", ".pyo", ".pyw", ".pyz", ".pyzw", ".pth", ".so", ".pyd", ".dll", ".dylib", ".exe", ".com",
    ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh", ".msi", ".msp", ".scr",
    ".cpl", ".lnk", ".url", ".desktop", ".sh", ".command", ".app", ".jar", ".reg", ".hta",
})
#: Folder names a solver option folder goes by (compared without case: Windows and macOS file systems ignore it).  A
#: package holds solver options only in its top-level ``solver_config/``, which import unpacks to
#: ``imported_solver_config/``, never read by itself.  A folder of such a name deeper in a project (next to an
#: input database in ``input_sources/``) is one FlexTool looks in for option files, so a package must not plant one.
_SOLVER_CONFIG_FOLDER_KEYS = frozenset({SOLVER_CONFIG_DIR.casefold(), IMPORTED_SOLVER_CONFIG_DIR.casefold()})
#: The largest modification time a package may record: the end of year 9999, in ns.
_MAX_MTIME_NS = 253_402_300_799 * 10**9
#: Free space kept on the disk on top of the unpacked size of a package.
_DISK_MARGIN_BYTES = 64 * 10**6
_WINDOWS_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                               *(f"LPT{i}" for i in range(1, 10))})
_WINDOWS_BAD_CHARS = frozenset('<>:"|?*')


class PackageError(RuntimeError):
    """A package cannot be written, read or imported."""


class PackageExistsError(PackageError):
    """The package file exists already and replacing it was not allowed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"{path} exists already.")


class NameClashError(PackageError):
    """A project with the import name exists already; ``suggestion`` is the first free ``<Name>_<n>``."""

    def __init__(self, name: str, suggestion: str) -> None:
        self.name = name
        self.suggestion = suggestion
        super().__init__(f"A project named '{name}' exists already. Import it under another name, e.g. "
                         f"'{suggestion}'.")


@dataclass
class RunInfo:
    """One result run of a project: its folder under ``output_parquet``, its size, and whether it is stale."""

    name: str
    bytes: int
    #: The input file of the run changed after the run read it (``None``: cannot be told).
    stale: bool | None = None
    #: The state of the run record (``flextool.run_record.effective_state``; ``None``: no record).
    state: str | None = None

    @property
    def active(self) -> bool:
        """The run may still be writing its folder: it cannot be packaged now."""
        return self.state in ACTIVE_RUN_STATES


@dataclass
class Manifest:
    """``manifest.json`` of a package."""

    project: str
    created: str
    flextool: str | None = None
    polar_high: str | None = None
    highspy: str | None = None
    polars: str | None = None
    spinedb_api: str | None = None
    python: str = ""
    platform: str = ""
    db_versions: dict[str, int | None] = field(default_factory=dict)
    frozen: dict[str, str] = field(default_factory=dict)
    results: list[str] = field(default_factory=list)
    stale_runs: list[str] = field(default_factory=list)
    dropped_settings: list[str] = field(default_factory=list)
    #: External input files copied into ``input_sources/``: source name -> packaged name.
    bundled_external: dict[str, str] = field(default_factory=dict)
    #: External input files not in the package (left out, or missing at export).
    external_not_included: list[str] = field(default_factory=list)
    solver_config: list[str] = field(default_factory=list)
    #: ``"<Name>/<path>"`` -> ``{"sha256", "bytes", "mtime_ns"}``.
    files: dict[str, dict] = field(default_factory=dict)
    format: str = FORMAT
    format_version: int = FORMAT_VERSION
    #: Whether the run records were stripped of this computer's paths, user and host (and the logs left out).
    run_records_scrubbed: bool = True
    #: Notes of the export (not written to the package): files open in Excel, unreadable data versions.
    export_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "format": self.format, "format_version": self.format_version, "created": self.created,
            "project": self.project, "flextool": self.flextool, "polar_high": self.polar_high,
            "highspy": self.highspy, "polars": self.polars, "spinedb_api": self.spinedb_api,
            "python": self.python, "platform": self.platform, "db_versions": self.db_versions,
            "frozen": self.frozen, "results": self.results, "stale_runs": self.stale_runs,
            "dropped_settings": self.dropped_settings, "bundled_external": self.bundled_external,
            "external_not_included": self.external_not_included, "solver_config": self.solver_config,
            "run_records_scrubbed": self.run_records_scrubbed, "files": self.files,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Manifest:
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise PackageError("This file is not a FlexTool project package (its manifest.json is missing or "
                               "of another kind).")
        version = data.get("format_version")
        if not isinstance(version, int) or version > FORMAT_VERSION:
            raise PackageError(f"The package is of format version {version}; this FlexTool reads version "
                               f"{FORMAT_VERSION} and older. Update FlexTool.")
        project = data.get("project")
        files = data.get("files")
        if not isinstance(project, str) or not project or not isinstance(files, dict):
            raise PackageError("The manifest.json of the package is incomplete (no project name or file list).")
        return cls(
            project=project, created=str(data.get("created") or ""),
            flextool=data.get("flextool"), polar_high=data.get("polar_high"), highspy=data.get("highspy"),
            polars=data.get("polars"), spinedb_api=data.get("spinedb_api"),
            python=str(data.get("python") or ""), platform=str(data.get("platform") or ""),
            db_versions=dict(data.get("db_versions") or {}), frozen=dict(data.get("frozen") or {}),
            results=list(data.get("results") or []), stale_runs=list(data.get("stale_runs") or []),
            dropped_settings=list(data.get("dropped_settings") or []),
            bundled_external=dict(data.get("bundled_external") or {}),
            external_not_included=list(data.get("external_not_included") or []),
            solver_config=list(data.get("solver_config") or []), files=files, format_version=version,
            run_records_scrubbed=bool(data.get("run_records_scrubbed", False)),
        )


@dataclass
class ImportReport:
    """What :func:`import_project` did."""

    name: str
    project_path: Path
    manifest: Manifest
    warnings: list[str] = field(default_factory=list)
    #: ``(file name, "same" | "different" | "not in workspace")`` per shipped ``.opt`` file, compared with the file
    #: of that solver the workspace's runs use.
    solver_config: list[tuple[str, str]] = field(default_factory=list)
    #: Where the shipped solver options are and how they are used ("" when they all equal the workspace's).
    solver_config_hint: str = ""
    #: A short unified diff (workspace -> shipped) per ``.opt`` file that differs.
    solver_config_diffs: dict[str, list[str]] = field(default_factory=dict)
    #: The problems of each shipped file kept as ``<solver>.opt.review`` (not used until the user renames it).
    solver_config_held: dict[str, list[str]] = field(default_factory=dict)
    #: Shipped files that were unedited FlexTool templates: not unpacked (they equal the defaults).
    solver_config_defaults: list[str] = field(default_factory=list)


@dataclass
class VerifyReport:
    """What :func:`verify_package` found."""

    manifest: Manifest | None
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_files: int = 0

    @property
    def ok(self) -> bool:
        return self.manifest is not None and not self.problems


#: What :func:`verify_package`'s report and the CLI say about the checksums.
CHECKSUM_NOTE = ("The checksums detect files damaged on the way, not deliberate changes: the manifest is not "
                 "signed.")



# ---------------------------------------------------------------------------------------------------------------
# Helpers

def default_package_name(project: str, today: datetime | None = None) -> str:
    """``<Name>_<YYYYMMDD>.flextool.zip``."""
    return f"{project}_{(today or datetime.now()).strftime('%Y%m%d')}{PACKAGE_SUFFIX}"


def _versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    from flextool.update_flextool.install_info import flextool_version

    out: dict[str, str | None] = {"flextool": flextool_version()}
    for key, dist in (("polar_high", "polar-high"), ("highspy", "highspy"), ("polars", "polars"),
                      ("spinedb_api", "spinedb_api")):
        try:
            out[key] = version(dist)
        except PackageNotFoundError:
            out[key] = None
    return out


def _version_key(text: str) -> tuple:
    try:
        from packaging.version import Version

        return (0, Version(text))
    except Exception:
        return (1, tuple(int(part) for part in re.findall(r"\d+", text)))


def is_newer_version(theirs: str | None, ours: str | None) -> bool:
    """Whether version *theirs* is newer than *ours* (``False`` when either is unknown)."""
    if not theirs or not ours:
        return False
    a, b = _version_key(theirs), _version_key(ours)
    if a[0] != b[0]:
        return False
    return a[1] > b[1]


def _target_db_version() -> int:
    from flextool.update_flextool import FLEXTOOL_DB_VERSION

    return int(FLEXTOOL_DB_VERSION)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_lock_or_journal(name: str) -> bool:
    """Office and SQLite side files, lock files and run-record temp files: never packaged."""
    return (name.startswith(("~$", ".~lock.", RUN_STATUS_NAME + "."))
            or name.endswith(("-journal", "-wal", "-shm", ".lock")))


def component_problem(part: str) -> str | None:
    """Why *part* cannot be a file or folder name on Windows (``None`` when it can)."""
    if any(c in _WINDOWS_BAD_CHARS or ord(c) < 32 for c in part):
        return 'holds a character Windows does not allow in file names (< > : " | ? * or a control character)'
    if part.endswith((".", " ")):
        return "ends with a dot or a space, which Windows drops"
    if part.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_RESERVED:
        return "is a name Windows reserves for devices (CON, PRN, AUX, NUL, COM1-9, LPT1-9)"
    return None


def _portability_problem(rel: str) -> str | None:
    """Why the relative POSIX path *rel* cannot be written on Windows (``None`` when it can)."""
    for part in rel.split("/"):
        reason = component_problem(part)
        if reason is not None:
            return f"'{rel}': '{part}' {reason}"
    return None


def _case_clashes(rels: list[str]) -> list[str]:
    """Problems of relative POSIX paths that differ only in case, or of a file that is also a folder."""
    problems = []
    seen: dict[str, str] = {}
    folders: dict[str, str] = {}
    for rel in rels:
        parts = rel.split("/")
        for i in range(1, len(parts)):
            folders.setdefault("/".join(parts[:i]).casefold(), "/".join(parts[:i]))
    for rel in rels:
        key = rel.casefold()
        if key in seen:
            problems.append(f"'{seen[key]}' and '{rel}' differ only in case: Windows and macOS keep only one.")
        else:
            seen[key] = rel
        if key in folders:
            problems.append(f"'{rel}' is both a file and the folder of '{folders[key]}/...'.")
    return problems


def _files_under(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and not _is_lock_or_journal(p.name))


def _input_files(project_dir: Path) -> list[Path]:
    """The files under ``input_sources/`` a package carries: all but the test copies of a FlexTool test build
    (``project_paths.is_test_copy``), in every build."""
    return [p for p in _files_under(project_dir / INPUT_DIR) if not project_paths.is_test_copy(p)]


def _folder_bytes(folder: Path) -> int:
    total = 0
    for path in _files_under(folder):
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


def _load_settings(project_dir: Path) -> dict:
    path = project_dir / SETTINGS_FILE
    if not path.is_file():
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise PackageError(f"Unable to read {path}: {exc}") from exc
    if not isinstance(data, dict):
        return {}
    if isinstance(data.get("input_source_numbers"), dict):
        # Keyed by the source's path, as the FlexTool window reads them (a file name key of an earlier FlexTool
        # becomes the path); so are the ticked sources.
        from flextool.scenario_key import path_keyed_numbers

        data["input_source_numbers"] = path_keyed_numbers(data["input_source_numbers"],
                                                          data.get("external_refs") or {})
    if isinstance(data.get("checked_input_sources"), list):
        from flextool.scenario_key import path_keyed_sources

        data["checked_input_sources"] = path_keyed_sources(data["checked_input_sources"],
                                                           data.get("external_refs") or {})
    return data


def pip_line(manifest: Manifest) -> str | None:
    """``pip install flextool==X polar-high==Y highspy==Z polars==W`` for the versions the package was made
    with (``None`` when the FlexTool version is unknown)."""
    if not manifest.flextool:
        return None
    pins = [f"{dist}=={ver}" for dist, ver in (("flextool", manifest.flextool), ("polar-high", manifest.polar_high),
                                              ("highspy", manifest.highspy), ("polars", manifest.polars)) if ver]
    return "pip install " + " ".join(pins)



def _rename_with_retry(src: Path, dst: Path) -> None:
    """``src.rename(dst)``, tried again a few times: on Windows an antivirus scan can hold a new file briefly."""
    for attempt in range(4):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.5)

