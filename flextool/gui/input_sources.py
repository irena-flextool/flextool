from __future__ import annotations

import functools
import logging
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any

from flextool import project_paths, source_files
from flextool.gui.data_models import InputSourceInfo, ProjectSettings, ScenarioInfo
from flextool.gui.settings_io import save_project_settings
from flextool.source_kinds import XLSX, SourceKind, is_nodal_file, kind_of, kind_of_file
from flextool.sqlite_url import sqlite_url_string
from flextool.scenario_key import (
    LEGACY_SOURCE_NUMBER,
    folder_source,
    format_subdir,
)

if TYPE_CHECKING:
    from flextool.process_inputs import ExcelFormatInfo
    from flextool.update_flextool.value_list_history import Finding
    from flextool.update_flextool.shipped_defaults import DefaultDifference

logger = logging.getLogger(__name__)


def _short_lock_wait(method: Callable) -> Callable:
    """The sqlite3 probes in *method*, which runs on the window's thread, wait only ``input_facts.PROBE_WAIT_S`` for a
    file that another program has locked."""

    @functools.wraps(method)
    def with_short_wait(*args: Any, **kwargs: Any) -> Any:
        from flextool.gui import input_facts
        from flextool.update_flextool.frozen import lock_wait

        with lock_wait(input_facts.PROBE_WAIT_S):
            return method(*args, **kwargs)

    return with_short_wait


@dataclass(frozen=True)
class PlanningNote:
    """A file :meth:`InputSourceManager.plan_db_migrations` could not plan for (design
    ``gui_message_list_design.md`` §3.1 "Planning notes").

    *kind* ``"unreadable"``: an external file whose data version cannot be read (skipped); ``"frozen_unreadable"``:
    a file whose frozen marker cannot be read (not migrated); ``"stale_original"`` (a test build only): the original
    of the test copy *name* that an older test build upgraded, so the copy cannot be made again from it
    (:func:`flextool.project_paths.stale_original`; *path* is the original).  The message list shows each as a
    ``database_unreadable`` message while the latest plan has it.  *text* is the technical detail (log line).
    """

    kind: str
    name: str
    path: Path
    text: str


@dataclass(frozen=True)
class NewerDatabase:
    """A sqlite source whose FlexTool data *version* is newer than this FlexTool: the GUI warns about it once."""

    name: str
    path: Path
    version: int


@dataclass(frozen=True)
class FrozenMigration:
    """A frozen sqlite source older than this FlexTool: the user chooses how to migrate it."""

    source_name: str
    path: Path
    label: str
    frozen_version: int | None
    current_version: int | None
    target_version: int
    external: bool


def _relative_posix(target: Path, base: Path) -> str:
    """Return ``target`` as a POSIX path relative to ``base``.

    Falls back to ``os.path.relpath`` when the paths live on the same
    drive but ``target`` is not under ``base`` (common for references
    that go up with ``..``). Returns the absolute POSIX path when the
    paths cannot be related (e.g. different Windows drives).
    """
    import os
    target = target.resolve()
    base = base.resolve()
    try:
        rel = os.path.relpath(str(target), str(base))
    except ValueError:
        return target.as_posix()
    return Path(rel).as_posix()


def _leads_nowhere(path: Path) -> bool:
    """Whether *path* is a link whose file is away (it is listed, so that the user sees why it does not run)."""
    return path.is_symlink() and not path.exists()


class InputSourceManager:
    """Manages input source files and their scenario discovery.

    Scans the ``input_sources/`` subdirectory of a project, reads scenario
    names from xlsx and sqlite files, and keeps track of persistent source
    numbering via project settings.
    """

    def __init__(self, project_path: Path, settings: ProjectSettings) -> None:
        self.project_path = project_path
        self.settings = settings
        self.input_dir = project_path / "input_sources"
        self._sources: list[InputSourceInfo] = []
        # Retired "ghost" rows from the last refresh (file gone, results
        # survive). Kept separate from ``_sources`` (live only) so scenario
        # enumeration ignores them while the UI can still render them.
        self._last_ghosts: list[InputSourceInfo] = []
        # The files opened with the Edit button and their mtime then (Linux workbook fallback of _check_lock)
        self._last_known_mtimes: dict[Path, float] = {}
        # Frozen sources the user chose not to migrate this session: not asked
        # again, shown as "frozen, older version" and not runnable.
        self._frozen_declined: set[Path] = set()
        # W-0490 findings by (check, path), kept while the file's (size, mtime_ns) is unchanged
        # (value_list_findings; TODO(v5.0.0): remove with W-0490).
        #: The files (resolved) that another program had locked at the latest refresh and that were not read since.
        self.locked: set[Path] = set()
        self._locks_asked = False  # the plan of this refresh has asked them
        self._check_cache: dict[tuple[str, Path], tuple[tuple[int, int], Any]] = {}
        # The notes of the latest plan_db_migrations (replaced at each plan; the message list reads them).
        self.planning_notes: list[PlanningNote] = []
        # The sources newer than this FlexTool in the latest plan_db_migrations (the window remembers which it
        # warned about: newer_to_warn).
        self.newer_databases: list[NewerDatabase] = []
        # SHA-256 of frozen files by (path, size, mtime), for the migrated-copy check.
        self._sha_cache: dict[tuple[Path, int, int], str] = {}
        # The format of workbook sources by (path, size, mtime_ns), so a refresh opens only changed workbooks.
        self._workbook_cache: dict[tuple[Path, int, int], ExcelFormatInfo] = {}

    # ── Public API ────────────────────────────────────────────────────

    def scan_input_sources(self) -> list[InputSourceInfo]:
        """List files in the input_sources/ directory plus external references.

        Returns an :class:`InputSourceInfo` for each file of a listed kind
        (``source_kinds``) found inside ``input_sources/``, followed by one
        entry per external reference registered in project settings.
        No scenario reading is performed here.
        """
        # number: assigned later in refresh(); status: updated later
        return [InputSourceInfo(name=name, file_type=kind.name, number=0, status="error", external_rel_path=rel_path)
                for name, _path, kind, rel_path in self._source_files(lambda kind: kind.listed)]

    def _source_files(
        self, wanted: Callable[[SourceKind], bool],
    ) -> Iterator[tuple[str, Path, SourceKind, str | None]]:
        """``(name, path, kind, external path)`` of each file whose kind is *wanted*: the files in ``input_sources/``,
        then the external references (their path as the settings have it; ``None`` for the others).  A reference may be
        gone, and so may the file behind a link."""
        if self.input_dir.is_dir():
            files = [f for f in sorted(self.input_dir.iterdir())
                     if (f.is_file() or _leads_nowhere(f)) and wanted(kind_of_file(f))]
            for path in project_paths.input_files(files):
                yield path.name, path, kind_of_file(path), None
        project_paths.external_refs(self.settings.external_refs, self.project_path)
        for name, rel_path in self.settings.external_refs.items():
            path = (self.project_path / rel_path).resolve()
            kind = kind_of_file(path)
            if wanted(kind):
                yield name, path, kind, rel_path

    def workbook_info(self, filepath: Path) -> ExcelFormatInfo:
        """The format and data version of the workbook *filepath* (``detect_excel_format``), read again only when
        its size or modification time changed."""
        st = filepath.stat()
        key = (filepath, st.st_size, st.st_mtime_ns)
        info = self._workbook_cache.get(key)
        if info is None:
            from flextool.process_inputs import detect_excel_format

            info = detect_excel_format(filepath)
            self._workbook_cache = {k: v for k, v in self._workbook_cache.items() if k[0] != filepath}
            self._workbook_cache[key] = info
        return info

    def source_by_key(self, key: str) -> InputSourceInfo | None:
        """The live source whose :attr:`InputSourceInfo.key` is *key* (``None`` when none is)."""
        return next((s for s in self._sources if s.key == key), None)

    def resolve_path(self, source: InputSourceInfo) -> Path:
        """Return the absolute path to a source's underlying file."""
        if source.external_rel_path:
            return (self.project_path / source.external_rel_path).resolve()
        return self.input_dir / source.name

    def database_paths(self) -> list[Path]:
        """The database each input source of the project is read from: a sqlite file itself, a workbook its
        intermediate database (``project_paths.intermediate_db``, which may not exist yet)."""
        return [project_paths.run_database(self.project_path, self.resolve_path(source), source.kind)
                for source in self.scan_input_sources()]

    def add_external_ref(self, filepath: Path) -> tuple[str, str]:
        """Register an external file as an input source.

        Returns ``(name, rel_path)`` where ``rel_path`` is POSIX-style and
        relative to the project root. Raises ``ValueError`` if a reference
        with the same name is already registered.
        """
        filepath = filepath.resolve()
        rel_path = _relative_posix(filepath, self.project_path)
        name = filepath.name
        if name in self.settings.external_refs:
            raise ValueError(
                f"An external reference named '{name}' is already registered."
            )
        self.settings.external_refs[name] = rel_path
        return name, rel_path

    def remove_external_ref(self, name: str) -> bool:
        """Remove an external reference. Returns True if found and removed."""
        if name in self.settings.external_refs:
            del self.settings.external_refs[name]
            return True
        return False

    def read_scenarios_xlsx(self, filepath: Path) -> list[str] | None:
        """Read scenario names from the 'scenario' sheet in an xlsx file.

        Uses zipfile + xml.etree to read the xlsx directly without openpyxl,
        avoiding any file handle leaks that could prevent LibreOffice from
        opening the file afterwards.

        Reads the 2nd row, skips the first column, and reads cell values
        until an empty cell is encountered.
        """
        import zipfile
        import xml.etree.ElementTree as ET

        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

        try:
            with zipfile.ZipFile(str(filepath), "r") as zf:
                # Find the scenario sheet: read workbook.xml for sheet names
                wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
                sheets = wb_xml.findall(".//s:sheet", ns)
                scenario_sheet_id = None
                for sheet in sheets:
                    if sheet.get("name") == "scenario":
                        # rId attribute links to the actual sheet file
                        scenario_sheet_id = sheet.get(
                            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
                        )
                        break

                if scenario_sheet_id is None:
                    return None

                # Resolve rId to a sheet file path via relationships
                rels_xml = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
                sheet_file = None
                for rel in rels_xml:
                    if rel.get("Id") == scenario_sheet_id:
                        target = rel.get("Target", "")
                        # Target may be relative (e.g. "worksheets/sheet3.xml")
                        # or absolute (e.g. "/xl/worksheets/sheet3.xml")
                        if target.startswith("/"):
                            sheet_file = target.lstrip("/")
                        else:
                            sheet_file = "xl/" + target
                        break

                if sheet_file is None or sheet_file not in zf.namelist():
                    return None

                # Read shared strings (cell values may reference these)
                shared_strings: list[str] = []
                if "xl/sharedStrings.xml" in zf.namelist():
                    ss_xml = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                    for si in ss_xml.findall("s:si", ns):
                        t_elem = si.find("s:t", ns)
                        shared_strings.append(t_elem.text if t_elem is not None and t_elem.text else "")

                # Parse the scenario sheet — find row 2 cells
                sheet_xml = ET.fromstring(zf.read(sheet_file))
                scenarios: list[str] = []

                for row in sheet_xml.findall(".//s:sheetData/s:row", ns):
                    if row.get("r") != "2":
                        continue
                    # Found row 2 — read cells from column B onwards
                    for cell in row.findall("s:c", ns):
                        ref = cell.get("r", "")
                        # Skip column A (ref is exactly "A2", not "AA2", "AB2", etc.)
                        if ref == "A2":
                            continue
                        cell_type = cell.get("t", "")
                        value = ""
                        if cell_type == "s":
                            # Shared string reference
                            v_elem = cell.find("s:v", ns)
                            if v_elem is not None and v_elem.text is not None:
                                idx = int(v_elem.text)
                                value = shared_strings[idx] if idx < len(shared_strings) else ""
                        elif cell_type == "inlineStr":
                            # Inline string: <is><t>text</t></is>
                            is_elem = cell.find("s:is/s:t", ns)
                            if is_elem is not None and is_elem.text is not None:
                                value = is_elem.text
                        else:
                            v_elem = cell.find("s:v", ns)
                            if v_elem is not None and v_elem.text is not None:
                                value = v_elem.text
                        value = value.strip()
                        if value:
                            scenarios.append(value)
                    break

                return scenarios

        except Exception:
            logger.warning("Error reading scenarios from %s", filepath, exc_info=True)
            return None

    def read_scenarios_ods(self, filepath: Path) -> list[str] | None:
        """The scenario names of an ``.ods`` workbook: row 2 of its 'scenario' sheet from column B on, as
        :meth:`read_scenarios_xlsx` reads an ``.xlsx`` (``None`` without the sheet or when the file cannot be read,
        logged).  calamine reads the file and releases it."""
        from flextool.process_inputs.cell_workbook import OdsWorkbook

        try:
            wb = OdsWorkbook(filepath)
            try:
                if "scenario" not in wb.sheetnames:
                    return None
                row = next(wb["scenario"].iter_rows(min_row=2, max_row=2, min_col=2), ())
            finally:
                wb.close()
        except Exception:
            logger.warning("Error reading scenarios from %s", filepath, exc_info=True)
            return None
        return [text for text in (str(v).strip() for v in row if v is not None) if text]

    def _disk_source_counts(self) -> dict[int, int]:
        """Map ``source_number -> number of executed-scenario folders`` on disk.

        Scans ``output_parquet/`` and attributes each result folder to its
        source number (``scenario_key.folder_source``: its run record and
        ``_N`` suffix, honouring legacy bare-owner records). A number present here is "in use" by results even if its
        input file is gone — which is what keeps a ghost row alive and what
        a new source must avoid colliding with.
        """
        parquet_dir = project_paths.parquet_dir(self.project_path)
        counts: dict[int, int] = {}
        if not parquet_dir.is_dir():
            return counts
        owners = self.settings.bare_output_owners
        for entry in parquet_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            n, _ = folder_source(entry, owners)
            if n != LEGACY_SOURCE_NUMBER:
                counts[n] = counts.get(n, 0) + 1
        return counts

    @_short_lock_wait
    def refresh(self) -> list[InputSourceInfo]:
        """Re-scan directory, re-read scenarios, and assign persistent numbers.

        Numbering is reconciled against two persistent records and the
        result folders on disk:

        * ``input_source_numbers`` (live path→number) gives a stable number
          to a source that already has one.
        * ``source_registry`` (number→identity) lets a source whose
          settings entry was lost **reclaim its original number** by
          matching on path (then, for a record of no live source's path, on
          name) — this is what stops a re-added or settings-reset source from
          drifting onto a fresh number and orphaning its own results.
        * otherwise the source gets the lowest positive integer not used by
          any live source or any executed-scenario result folder.

        Numbers whose input file is gone but whose result folders survive
        are emitted as **retired "ghost" rows**. The registry is garbage-
        collected so an entry is dropped once its number has neither a live
        file nor any results. Both records are persisted to settings.yaml.
        Returns live sources followed by ghost rows.
        """
        from flextool.gui.data_models import SourceRecord

        sources = self.scan_input_sources()
        registry = dict(self.settings.source_registry)
        disk_counts = self._disk_source_counts()
        prior_numbers = dict(self.settings.input_source_numbers)

        rel_paths = {id(s): s.key for s in sources}  # the identity: the project-relative path
        assigned: dict[int, InputSourceInfo] = {}  # number -> source

        # Pass A — keep the number a live source already holds (stability).
        pending: list[InputSourceInfo] = []
        for source in sources:
            num = prior_numbers.get(rel_paths[id(source)])
            if num is not None and num not in assigned:
                source.number = num
                assigned[num] = source
            else:
                pending.append(source)

        # Pass B — reclaim an original number from the registry: every source
        # by path first, then by name.  A name match never takes the record of
        # another live source's path (an internal and an external file of the
        # same name), and skips numbers already taken.
        live_paths = set(rel_paths.values())

        def _reclaim(source: InputSourceInfo, by_path: bool) -> int | None:
            if by_path:
                path = rel_paths[id(source)]
                found = (int(k) for k, rec in registry.items() if rec.path and rec.path == path)
            else:
                found = (int(k) for k, rec in registry.items()
                         if rec.name == source.name and rec.path not in live_paths)
            free = sorted(n for n in found if n not in assigned)
            return free[0] if free else None

        for by_path in (True, False):
            still_pending: list[InputSourceInfo] = []
            for source in pending:
                num = _reclaim(source, by_path)
                if num is not None:
                    source.number = num
                    assigned[num] = source
                else:
                    still_pending.append(source)
            pending = still_pending

        # Pass C — allocate the lowest free number, avoiding live sources
        # and any result folders on disk (orphaned results of other files).
        reserved = set(assigned) | set(disk_counts)

        def _next_free() -> int:
            n = 1
            while n in reserved:
                n += 1
            return n

        for source in pending:
            source.number = _next_free()
            assigned[source.number] = source
            reserved.add(source.number)

        # Read scenarios for each live source and determine status.  The plan of this refresh has asked which are locked.
        if not self._locks_asked:
            self._ask_locks()
        self._locks_asked = False
        for source in sources:
            self._read_source(source)

        # Rebuild the live path→number index from scratch so deleted files
        # drop out automatically, and refresh each live source's registry
        # record with its current name + path.
        numbers = {rel_paths[id(s)]: s.number for s in sources}
        for source in sources:
            registry[str(source.number)] = SourceRecord(
                name=source.name, path=rel_paths[id(source)]
            )

        # Emit ghost rows for numbers whose results survive but whose input
        # file is gone, and ensure each such number has a (possibly empty)
        # registry record so it is documented in settings.yaml.
        ghosts: list[InputSourceInfo] = []
        for number in sorted(disk_counts):
            if number in assigned:
                continue  # a live source owns this number
            rec = registry.get(str(number))
            if rec is None:
                rec = SourceRecord()  # legacy orphan: file identity unknown
                registry[str(number)] = rec
            ext = Path(rec.name).suffix.lstrip(".").lower() if rec.name else ""
            ghosts.append(
                InputSourceInfo(
                    name=rec.name or f"(source {number})",
                    file_type=ext,
                    number=number,
                    status="retired",
                    external_rel_path=None,
                    retired=True,
                    result_count=disk_counts[number],
                )
            )

        # Garbage-collect registry entries no longer backed by a live file
        # or any result folders — so empty ghosts never accumulate.
        keep = set(assigned) | set(disk_counts)
        registry = {k: v for k, v in registry.items() if int(k) in keep}

        # Persist reconciled records.
        self.settings.input_source_numbers = numbers
        self.settings.source_registry = registry
        save_project_settings(self.project_path, self.settings)

        self._sources = sources
        self._last_ghosts = ghosts
        return sources + ghosts

    def result_folders_for_number(self, number: int) -> list[tuple[Path, str]]:
        """List ``(folder, scenario_name)`` result dirs owned by *number*.

        Honours legacy bare-owner records, so a bare folder owned by
        *number* is included alongside suffixed folders.
        """
        parquet = project_paths.parquet_dir(self.project_path)
        out: list[tuple[Path, str]] = []
        if not parquet.is_dir():
            return out
        owners = self.settings.bare_output_owners
        for entry in sorted(parquet.iterdir()):
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            n, scen = folder_source(entry, owners)
            if n == number:
                out.append((entry, scen))
        return out

    def _release_bare_owners_for_number(self, number: int) -> None:
        """Drop any legacy bare-owner records pointing at *number*."""
        owners = self.settings.bare_output_owners
        for scen in [k for k, v in owners.items() if v == number]:
            del owners[scen]

    def delete_results(self, number: int) -> int:
        """Delete every result folder attributed to *number*.

        Releases any legacy bare-owner records for the number and persists
        settings. Returns the count of folders removed. The caller should
        refresh afterwards; the now-unbacked registry entry is GC'd then.
        """
        folders = self.result_folders_for_number(number)
        for folder, _scen in folders:
            shutil.rmtree(folder, ignore_errors=True)
        self._release_bare_owners_for_number(number)
        save_project_settings(self.project_path, self.settings)
        return len(folders)

    def relink_results(
        self, old_number: int, new_number: int
    ) -> tuple[int, list[str]]:
        """Re-attribute *old_number*'s result folders to *new_number*.

        Renames each folder to the self-describing ``<scenario>_<new>``
        form. Returns ``(moved_count, conflicts)`` where *conflicts* lists
        scenarios skipped because a folder already existed under the target
        number (or could not be moved). Releases legacy bare-owner records
        for the old number and persists settings.
        """
        parquet = project_paths.parquet_dir(self.project_path)
        moved = 0
        conflicts: list[str] = []
        for folder, scen in self.result_folders_for_number(old_number):
            target = parquet / format_subdir(new_number, scen)
            if target.exists():
                conflicts.append(scen)
                continue
            try:
                folder.rename(target)
                moved += 1
            except OSError as exc:
                conflicts.append(f"{scen} ({exc})")
        self._release_bare_owners_for_number(old_number)
        save_project_settings(self.project_path, self.settings)
        return moved, conflicts

    def _ask_locks(self) -> None:
        """Ask each database of the sources once whether another program has it locked (:attr:`locked`)."""
        from flextool.gui import input_facts

        self.locked = {path.resolve() for _name, path, _kind, _rel_path
                       in self._source_files(lambda kind: kind.listed and not kind.workbook)
                       if input_facts.locked(path, input_facts.PROBE_WAIT_S)}

    def _locked_now(self, path: Path) -> bool:
        """Whether *path*, of which a probe just failed, is locked: since :meth:`_ask_locks` asked it."""
        from flextool.update_flextool.frozen import locked_ro

        if locked_ro(path):
            self.locked.add(path.resolve())
            return True
        return False

    def _read_source(self, source: InputSourceInfo) -> None:
        """Set the status and the scenarios of a live source.  One that another program has open or locked is
        ``editing``: what is in it is not known now (:meth:`read_again` reads it later)."""
        filepath = self.resolve_path(source)
        if not filepath.exists():
            source.status, source.reason = "error", (
                source_files.missing_text(filepath) if filepath.is_symlink() else f"{filepath.name} is not there any more.")
            return
        if source.kind.workbook:
            source.data_version = self.workbook_info(filepath).version

        if self._check_lock(filepath) or filepath.resolve() in self.locked:
            source.status = "editing"
            return
        if source.kind.spine_database:
            self._read_database(source, filepath)
            return
        if source.kind.only_read:
            self._read_nodal(source, filepath)
            return
        scenarios = (self.read_scenarios_xlsx if source.kind is XLSX else self.read_scenarios_ods)(filepath)
        if scenarios is None:
            source.status = "error"
        else:
            source.status, source.scenarios = "ok" if scenarios else "empty", scenarios

    @_short_lock_wait
    def read_again(self, source: InputSourceInfo) -> bool:
        """Read a source that was ``editing`` at the latest refresh, if its file is free now: whether its status is
        known now.  Does not wait for a file that is still locked or that FlexTool itself is reading elsewhere, and upgrades nothing (a database that needs it
        becomes ``old``)."""
        from flextool.gui import input_facts

        filepath = self.resolve_path(source)
        if not source.kind.workbook and input_facts.locked(filepath, 0):
            return False
        if source.kind.only_read and input_facts.being_read(filepath):
            return False
        self.locked.discard(filepath.resolve())
        self._read_source(source)
        return source.status != "editing"

    def get_all_scenarios(
        self, selected_sources: list[str] | None = None
    ) -> list[ScenarioInfo]:
        """Get all scenarios, optionally of the sources whose keys (:attr:`InputSourceInfo.key`) are
        *selected_sources*.

        If *selected_sources* is ``None`` or empty, returns scenarios from
        all sources.
        """
        result: list[ScenarioInfo] = []
        for source in self._sources:
            if selected_sources and source.key not in selected_sources:
                continue
            if source.status != "ok":
                continue
            for scenario_name in source.scenarios:
                result.append(
                    ScenarioInfo(
                        name=scenario_name,
                        source_number=source.number,
                        source_name=source.name,
                        source_path=self.resolve_path(source),
                        kind=source.kind,
                    )
                )
        return result

    def _cached_checks(self, kind: str, check: Callable[[Path], Any], *,
                       unreadable: bool = False) -> list[tuple[Path, Any]]:
        """``(path, check(path))`` of every registered ``.sqlite`` source whose result is truthy, in source order;
        each result is cached by ``(size, mtime_ns)`` (an unchanged file is not read again, a changed or swapped
        one is).  A file that cannot be stat'ed has no entry.  A check that fails (any exception) is never cached:
        the file is read again at the next refresh, and meanwhile its last truthy result stays (a failed read never
        hides a message that was showing); without one, *unreadable* gives ``(path, None)``, else no entry.  A file that
        another program has locked (:attr:`locked`) is not asked, and has no entry but that last result."""
        out: list[tuple[Path, Any]] = []
        for path in self._registered_sqlite_paths():
            try:  # a check never stops a refresh
                stat = path.stat()
            except OSError as exc:
                logger.debug("%s of %s not checked: %s", kind, path, exc)
                continue
            stamp = (stat.st_size, stat.st_mtime_ns)
            cached = self._check_cache.get((kind, path))
            if cached is None or cached[0] != stamp:
                if path.resolve() in self.locked:  # not known now, which is no message
                    if cached is not None and cached[1]:
                        out.append((path, cached[1]))
                    continue
                try:
                    result = check(path)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("%s of %s not checked: %s", kind, path, exc)
                    if cached is not None and cached[1]:
                        out.append((path, cached[1]))
                    elif unreadable:
                        out.append((path, None))
                    continue
                cached = (stamp, result)
                self._check_cache[(kind, path)] = cached
            if cached[1]:
                out.append((path, cached[1]))
        return out

    def value_list_findings(self) -> list[tuple[Path, list[Finding] | None]]:
        """W-0490: ``(path, findings)`` of every registered ``.sqlite`` source (internal and external) that
        :func:`~flextool.update_flextool.value_list_history.possible_value_list_overwrite_ro` flags, in source
        order.  That check is already filtered by the repair record, so a repaired file has no entry.  Cached as
        :meth:`_cached_checks`; findings ``None``: the history could not be read (only a repair record may end
        W-0490, so an unreadable file is not "no finding").  TODO(v5.0.0): remove with W-0490."""
        from flextool.update_flextool import value_list_history

        return self._cached_checks(
            "value list history",
            lambda p: list(value_list_history.possible_value_list_overwrite_ro(p, strict=True)), unreadable=True)

    def changed_defaults(self) -> list[tuple[Path, list[DefaultDifference]]]:
        """``(path, differences)`` of every registered ``.sqlite`` source whose defaults are not FlexTool's, so that a run
        of it stops (:func:`~flextool.gui.input_facts.changed_defaults`), in source order.  Cached as
        :meth:`_cached_checks`; a file that cannot be read now has no entry and is read again at the next refresh.  The
        time does not grow with the database: only the definitions are read."""
        from flextool.gui import input_facts

        return self._cached_checks("defaults", input_facts.changed_defaults)

    @_short_lock_wait
    def plan_db_migrations(
        self,
    ) -> tuple[
        list[tuple[str, Path]],
        list[tuple[str, Path, int, int]],
        list[FrozenMigration],
        list[PlanningNote],
    ]:
        """Probe sqlite input sources for needed FlexTool DB migrations.

        Returns ``(internal_to_migrate, external_to_migrate,
        frozen_to_migrate, planning_notes)``.  Internal entries are
        ``(source_name, abs_path)``; external entries include current and
        target version numbers for the consent dialog.  A frozen source
        (internal or external) older than this FlexTool is never in the
        first two lists: it is in *frozen_to_migrate*, unless the user
        declined it this session or a registered source is already its
        migrated copy.  Every probe reads the file with sqlite3 read-only,
        so planning never changes a database; it removes the migration lock
        files no one holds (:meth:`_remove_leftover_locks`).  A file that another program has locked
        is in no list (:attr:`locked`): it is planned at the next refresh.  The notes (files that could not
        be planned, :class:`PlanningNote`) are also kept in
        :attr:`planning_notes` until the next plan.
        """
        from flextool.gui.db_version_check import (
            _read_flextool_version,
            get_target_flextool_version,
            needs_flextool_migration,
        )
        from flextool.update_flextool.frozen import FrozenCheckError

        internal_to_migrate: list[tuple[str, Path]] = []
        external_to_migrate: list[tuple[str, Path, int, int]] = []
        frozen_to_migrate: list[FrozenMigration] = []
        planning_notes: list[PlanningNote] = []

        target_version = get_target_flextool_version()

        # A link that leads out of the project is the user's to decide about, as an external reference is.
        candidates = [(name, path, rel_path is not None or self._leads_out(path))
                      for name, path, _kind, rel_path in self._source_files(lambda kind: kind.upgraded)
                      if path.is_file()]

        self._remove_leftover_locks(path for _name, path, _external in candidates)
        from flextool.update_flextool.frozen import read_db_version_ro

        self._ask_locks()
        self._locks_asked = True
        newer_databases: list[NewerDatabase] = []
        for name, path, external in candidates:
            if project_paths.active() and project_paths.is_copy(path):
                original = project_paths.stale_original(path)
                if original is not None:
                    planning_notes.append(PlanningNote("stale_original", name, original,
                                                       project_paths.stale_original_text(original)))
            if path.resolve() in self.locked:
                continue
            version = read_db_version_ro(path)
            if version is not None and version > target_version:
                # Never migrated (frozen or not); the caller warns about it.
                newer_databases.append(NewerDatabase(name, path, version))
                continue
            try:
                frozen = self._frozen_needing_migration(path, target_version)
            except FrozenCheckError as exc:
                if not self._locked_now(path):
                    planning_notes.append(PlanningNote("frozen_unreadable", name, path, exc.reason))
                continue
            if frozen is not None:
                info, current, _schema_outdated = frozen
                if path.resolve() in self._frozen_declined:
                    continue
                if self.migrated_copy_of(path) is not None:
                    continue
                if any(p.resolve() in self.locked for p in self._registered_sqlite_paths()):
                    # One of them may be its migrated copy: asked at a later refresh.
                    continue
                frozen_to_migrate.append(FrozenMigration(
                    source_name=name, path=path, label=info.label,
                    frozen_version=info.version, current_version=current,
                    target_version=target_version, external=external,
                ))
                continue
            needs = needs_flextool_migration(path)
            if needs is None and self._locked_now(path):
                continue
            if not external:
                if needs is True:
                    internal_to_migrate.append((name, path))
                elif needs is None:
                    # Migrated all the same: its migration result reports the error (no note).
                    logger.info("%s: could not read its FlexTool version; the migration will surface the error.",
                                name)
                    internal_to_migrate.append((name, path))
                continue
            if needs is True:
                current_version = _read_flextool_version(sqlite_url_string(path))
                if current_version is None:
                    planning_notes.append(PlanningNote(
                        "unreadable", name, path, "its FlexTool version became unreadable between checks"))
                    continue
                external_to_migrate.append(
                    (name, path, current_version, target_version)
                )
            elif needs is None:
                planning_notes.append(PlanningNote("unreadable", name, path, "its FlexTool version cannot be read"))

        for note in planning_notes:
            if note.kind != "stale_original":  # project_paths warned about it
                logger.info("%s: not migrated: %s", note.name, note.text)
        self.planning_notes = list(planning_notes)
        self.newer_databases = newer_databases
        return internal_to_migrate, external_to_migrate, frozen_to_migrate, planning_notes

    def _remove_leftover_locks(self, databases: Iterable[Path]) -> None:
        """Remove the migration lock files in ``input_sources/`` and beside *databases* that no one holds: FlexTool
        4.7 and older left them after every migration, and a crash still does."""
        from flextool._file_lock import remove_if_free
        from flextool.update_flextool.migrate_before_run import LOCK_SUFFIX, migration_lock_path

        locks = {migration_lock_path(path.resolve()) for path in databases}
        if self.input_dir.is_dir():
            locks.update(f.resolve() for f in self.input_dir.iterdir() if f.name.endswith(LOCK_SUFFIX))
        for lock in sorted(locks):
            if lock.is_file() and remove_if_free(lock):
                logger.info("Removed the leftover migration lock file %s.", lock)

    def newer_to_warn(self, warned: set[tuple[Path, int]]) -> list[NewerDatabase]:
        """The newer databases of the latest plan not in *warned* (``(resolved path, version)`` pairs the window
        keeps for the whole session, project switches included); they are added to it now."""
        fresh = [db for db in self.newer_databases if (db.path.resolve(), db.version) not in warned]
        warned.update((db.path.resolve(), db.version) for db in fresh)
        return fresh

    # ── Frozen sources ────────────────────────────────────────────────

    def decline_frozen(self, path: Path) -> None:
        """Remember for this session that the user chose not to migrate a frozen source."""
        self._frozen_declined.add(Path(path).resolve())

    def undecline_frozen(self, path: Path) -> None:
        """Ask again about a frozen source the user declined (the next plan lists it)."""
        self._frozen_declined.discard(Path(path).resolve())

    def frozen_copy_path(self, entry: FrozenMigration) -> Path:
        """Where "Migrate a copy" writes: ``input_sources/<stem>_v<target>.sqlite`` (``_2``, ``_3``… when taken)."""
        stem = Path(entry.source_name).stem
        base = f"{stem}_v{entry.target_version}"
        candidate = self.input_dir / f"{base}.sqlite"
        n = 2
        while os.path.lexists(candidate):
            candidate = self.input_dir / f"{base}_{n}.sqlite"
            n += 1
        return candidate

    def _registered_sqlite_paths(self) -> list[Path]:
        return [path for _name, path, _kind, rel_path in self._source_files(lambda kind: kind.spine_database)
                if path.is_file()]

    def _leads_out(self, path: Path) -> bool:
        """Whether *path* in ``input_sources/`` is a link to a file outside the project folder, where others may use it too.
        (A link to another file of the project leads to a file of the project's own.)"""
        file = source_files.file_behind(path)
        return path.is_symlink() and not any(file.is_relative_to(folder.resolve()) for folder in (self.project_path, self.input_dir))

    def _sha256(self, path: Path) -> str:
        from flextool.update_flextool.frozen import sha256_of

        stat = path.stat()
        key = (path.resolve(), stat.st_size, stat.st_mtime_ns)
        digest = self._sha_cache.get(key)
        if digest is None:
            digest = sha256_of(path)
            self._sha_cache[key] = digest
        return digest

    def migrated_copy_of(self, original: Path) -> Path | None:
        """A registered source that is the migrated copy of *original* as it is now (same SHA-256), or ``None``."""
        from flextool.update_flextool.frozen import FrozenCheckError, read_migrated_from

        resolved = Path(original).resolve()
        copies = []
        for candidate in self._registered_sqlite_paths():
            if candidate.resolve() == resolved or candidate.resolve() in self.locked:
                continue
            try:
                marker = read_migrated_from(candidate)
            except FrozenCheckError:
                continue
            if marker is not None:
                copies.append((candidate, marker))
        if not copies:
            return None
        digest = self._sha256(Path(original))
        for candidate, marker in copies:
            if marker.sha256 == digest:
                return candidate
        return None

    @staticmethod
    def _frozen_needing_migration(path: Path, target_version: int):
        """``(marker, current version, schema outdated)`` of a frozen *path* that needs migrating, else ``None``.

        A frozen file needs migrating when its data version is older than *target_version* (or unreadable), or when
        it is current but its SpineDB schema is an older revision.  One newer than this FlexTool is left alone (the
        engine asks to update FlexTool).  Raises :class:`~flextool.update_flextool.frozen.FrozenCheckError` when the
        marker cannot be read.
        """
        from flextool.update_flextool.frozen import read_db_version_ro, read_frozen, schema_outdated_ro

        info = read_frozen(path)
        if info is None:
            return None
        current = read_db_version_ro(path)
        schema_outdated = schema_outdated_ro(path)
        if current is not None and current >= target_version and not schema_outdated:
            return None
        return info, current, schema_outdated

    def _apply_frozen_status(self, source: InputSourceInfo, filepath: Path) -> None:
        """Set the frozen fields of a sqlite source that is not newer than this FlexTool; a frozen one that needs migrating
        becomes ``frozen_old``.

        A marker that cannot be read leaves the status as it is and says so in the note; of a locked file nothing is
        known (``editing``).
        """
        from flextool.gui.db_version_check import get_target_flextool_version
        from flextool.update_flextool.frozen import FrozenCheckError, read_frozen

        target = get_target_flextool_version()
        try:
            needing = self._frozen_needing_migration(filepath, target)
            info = needing[0] if needing is not None else read_frozen(filepath)
        except FrozenCheckError as exc:
            if self._locked_now(filepath):
                source.status, source.scenarios = "editing", []
            else:
                source.frozen_note = str(exc)
            return
        if info is None:
            return
        source.frozen_label = info.label
        note = f"Frozen: {info.describe()}."
        if needing is not None:
            _info, current, schema_outdated = needing
            if current is not None and current >= target and schema_outdated:
                found = f"version {current} with an older SpineDB schema"
            else:
                found = f"version {current}" if current is not None else "an unreadable version"
            copy = self.migrated_copy_of(filepath)
            if copy is not None:
                note += (f"\nFrozen, older version ({found}; this FlexTool needs {target}). "
                         f"Migrated copy: {copy.name}. Run the copy.")
            else:
                note += (f"\nFrozen, older version ({found}; this FlexTool needs {target}): not runnable. "
                         "Right-click > Migrate frozen database... to choose how to migrate it.")
            source.status = "frozen_old"
            source.scenarios = []
        else:
            note += "\nIt is not migrated in place without asking. Right-click to unfreeze."
        source.frozen_note = note

    def copy_external_to_project(
        self, source_name: str, path: Path | None = None
    ) -> tuple[Path, str | None]:
        """Copy an external sqlite into ``input_sources/`` and drop the ref.  When *path* is a link in
        ``input_sources/`` (:meth:`_leads_out`), the copy of the file behind it takes its place.

        Returns ``(destination_path, error)``. ``error`` is ``None`` on
        success. The caller is responsible for persisting ``self.settings``.
        """
        if path is not None and path.is_symlink():
            return path, self._copy_in(path, path)

        rel_path = self.settings.external_refs.get(source_name)
        if rel_path is None:
            return (Path(), f"External reference '{source_name}' not found.")

        src = (self.project_path / rel_path).resolve()
        dst = self.input_dir / source_name

        if os.path.lexists(dst):
            return (
                dst,
                f"Cannot copy {source_name}: a file with that name "
                f"already exists in input_sources.",
            )

        error = self._copy_in(src, dst)
        if error is None:
            del self.settings.external_refs[source_name]
        return (dst, error)

    @staticmethod
    def _copy_in(src: Path, dst: Path) -> str | None:
        """Copy *src* to *dst* in ``input_sources/``; the error, if any."""
        from flextool.gui.source_copy import copy_source
        from flextool.update_flextool.database_copy import DatabaseCopyError

        try:
            copy_source(src, dst)
        except DatabaseCopyError as exc:
            return str(exc)
        except OSError as exc:
            return f"Failed to copy {dst.name}: {exc}"
        return None

    # ── Private helpers ───────────────────────────────────────────────

    def _read_database(self, source: InputSourceInfo, filepath: Path) -> None:
        """Set the status and the scenarios of a ``.sqlite`` source.  Only a database at this FlexTool's data version
        lists its scenarios (:mod:`flextool.gui.input_facts`); one without scenarios is ``empty``, as a run needs one.
        One that another program has locked is ``editing``, like one whose journal is there."""
        from flextool._errors import FlexToolConfigError
        from flextool.gui import input_facts

        try:
            source.scenarios = list(input_facts.scenarios(filepath))
            source.status = "ok" if source.scenarios else "empty"
        except input_facts.DatabaseBusy as exc:
            logger.info("%s", exc)
            self.locked.add(filepath.resolve())
            source.status = "editing"
            return
        except Exception as exc:  # noqa: BLE001 - no file may stop the window
            other = input_facts.other_version(filepath) if isinstance(exc, FlexToolConfigError) else None
            if other is None and self._locked_now(filepath):
                source.status = "editing"
                return
            if other is None:
                logger.warning("Failed to read the input database %s", filepath, exc_info=True)
                source.status = "error"
            else:
                source.status, source.other_version = other
        self._apply_frozen_status(source, filepath)

    def _read_nodal(self, source: InputSourceInfo, filepath: Path) -> None:
        """Set the status, the data version and the scenarios of a nodal-db source, from one read through the loader, whose
        own sentence says what is wrong with a file that does not run (``InputSourceInfo.reason``)."""
        from flextool._errors import FlexToolConfigError, InputVersionError
        from flextool.gui import input_facts

        source.scenarios, source.reason = [], ""
        if not is_nodal_file(filepath):
            source.status, source.reason = "error", f"{filepath.name} is not a nodal-db file, or it is damaged."
            return
        try:
            source.scenarios = list(input_facts.scenarios(filepath))
            source.data_version = input_facts.data_version(filepath)
            source.reason = input_facts.refused_defaults(filepath)
            source.status = "ok" if source.scenarios else "empty"
        except input_facts.DatabaseBusy as exc:
            logger.info("%s", exc)
            source.status = "editing"
            if exc.by_flextool:
                source.reason = f"FlexTool is still reading {source.name} for something else."
            else:
                self.locked.add(filepath.resolve())
        except InputVersionError as exc:
            source.status = {"older": "old", "newer": "newer"}.get(exc.state, "error")
            source.data_version = source.other_version = exc.found
            source.reason = str(exc)
        except Exception as exc:  # noqa: BLE001 - no file may stop the window
            logger.warning("Failed to read the nodal-db file %s: %s", filepath, exc,
                           exc_info=not isinstance(exc, FlexToolConfigError))
            source.status, source.reason = "error", str(exc)

    def mark_as_editing(self, filepath: Path) -> None:
        """Mark the source file *filepath* (:meth:`resolve_path`) as being edited (store its mtime).

        Called when the Edit button opens a file, so that subsequent
        refreshes can detect ongoing editing via mtime comparison
        (Linux xlsx fallback).
        """
        try:
            self._last_known_mtimes[filepath] = filepath.stat().st_mtime
        except OSError:
            pass

    def _check_lock(self, filepath: Path) -> bool:
        """Detect if the file is currently being edited.

        For .xlsx / .ods files:
        - Windows/macOS: check for ``~$filename`` lock file in same directory.
        - Linux: check for ``.~lock.filename#`` (LibreOffice lock file).
        - Linux fallback: if the file was opened via the Edit button,
          compare ``st_mtime`` against the value seen at the previous check.
          A file saved since then is taken as still being edited, once: the
          new mtime is stored, so the next check (no save in between) finds
          it settled and its scenarios are read again.

        For .sqlite files:
        - Check for a ``<filepath>-wal`` file, or a ``<filepath>-journal`` file of a running program (one that was
          stopped may have left it).

        Returns ``True`` if the file appears to be in an editing state.
        """
        kind = kind_of(filepath)

        if kind.workbook:
            parent = filepath.parent
            name = filepath.name

            # Windows / macOS Excel lock file: ~$<filename>
            excel_lock = parent / f"~${name}"
            if excel_lock.exists():
                return True

            # LibreOffice lock file (Linux): .~lock.<filename>#
            libreoffice_lock = parent / f".~lock.{name}#"
            if libreoffice_lock.exists():
                return True

            # Linux mtime-based fallback for files opened via Edit button
            last_mtime = self._last_known_mtimes.get(filepath)
            if sys.platform not in ("win32", "darwin") and last_mtime is not None:
                try:
                    current_mtime = filepath.stat().st_mtime
                except OSError:
                    return False
                if current_mtime != last_mtime:
                    # Saved since the last check: editing now, settled when the next check sees the same mtime.
                    self._last_known_mtimes[filepath] = current_mtime
                    return True

            return False

        if kind.spine_database:
            from flextool.update_flextool.left_journal import being_written

            filepath = source_files.file_behind(filepath)   # (where SQLite keeps what is beside it)
            return filepath.with_name(filepath.name + "-wal").exists() or being_written(filepath)

        return False
