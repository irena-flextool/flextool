from __future__ import annotations

import logging
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import ttk

from flextool import project_paths
from flextool import run_record
from flextool.gui.check_tree import CHECK_OFF, CHECK_ON
from flextool.gui.data_models import TIMESTAMP_FORMAT, ExecutedScenarioInfo, ProjectSettings, ScenarioInfo
from flextool.process_outputs._csv_sidecars import RUN_ONLY_CSV_FILES
from flextool.safe_names import require_strictly_inside, result_workbook_name
from flextool.scenario_key import (
    folder_source,
    format_key,
    format_subdir,
    key_folder,
    parse_key,
    recorded_scenario,
    release_bare_owner,
    resolve_source_number,
    resolve_subdir_for_read,
    source_file_of,
)

logger = logging.getLogger(__name__)



def row_checkable(info: ExecutedScenarioInfo) -> bool:
    """Whether an executed-scenario row may be checked for plots and comparison (``run_record.results_usable``)."""
    return run_record.results_usable(info.status)


def folder_results_usable(folder: Path) -> bool:
    """Whether the results in a run folder may be offered: :func:`row_checkable` read from the folder itself."""
    return run_record.results_usable(run_record.read_status_file(folder, strict=True))


#: The result folders whose later-FlexTool warning was shown in this session (:func:`later_results_warnings`).
_later_results_warned: set[Path] = set()


def later_results_warnings(folders: list[Path]) -> list[str]:
    """``"<folder name>: <warning>"`` (``run_record.later_version_warning``) of each folder in *folders* whose
    results a later FlexTool wrote and whose warning this session has not shown yet; each is shown once."""
    found: list[str] = []
    for folder in folders:
        key = folder.resolve()
        if key in _later_results_warned:
            continue
        warning = run_record.later_version_warning(run_record.read_status_file(folder))
        if warning is not None:
            _later_results_warned.add(key)
            found.append(f"{folder.name}: {warning}")
    return found


def scenario_workbooks(
    project_path: Path, subdir: str, scenario_name: str, bare_owners: dict[str, int],
) -> list[Path]:
    """The Excel workbooks in ``output_excel/`` that hold the results of the result folder *subdir*.

    The workbook is ``output_<subdir>.xlsx`` (:func:`flextool.safe_names.result_workbook_name`), matched by its
    exact name. Before FlexTool 4.4, the workbook was named after the scenario (``output_<scenario_name>.xlsx``) for
    every source's folder of that scenario, each run overwriting the last one's. Such an old workbook counts as
    *subdir*'s only while no other result folder of the scenario is in ``output_parquet/``: otherwise it may hold
    another folder's results, and is left alone.
    """
    excel_dir = project_paths.excel_dir(project_path)
    found = [p for p in (excel_dir / result_workbook_name(subdir),) if p.is_file()]
    if subdir == scenario_name:
        return found
    old = excel_dir / result_workbook_name(scenario_name)
    if not old.is_file():
        return found
    parquet_root = project_paths.parquet_dir(project_path)
    if (parquet_root / scenario_name).is_dir():
        return found  # the folder that the old name now names exactly
    if parquet_root.is_dir():
        for entry in parquet_root.iterdir():
            if (entry.name != subdir and entry.is_dir() and not entry.name.startswith("_")
                    and folder_source(entry, bare_owners)[1] == scenario_name):
                return found
    return found + [old]


def recorded_comparison_workbook(project_path: Path, settings: ProjectSettings) -> Path | None:
    """The workbook the last comparison Excel of the window wrote (``comp_excel_workbook``, relative to the
    project), or ``None`` without a record or for a record that leaves the project folder.  Whether it exists is
    for the caller to check."""
    if not settings.comp_excel_workbook:
        return None
    workbook = project_path / settings.comp_excel_workbook
    root = project_path.resolve()
    resolved = workbook.resolve()
    return workbook if resolved != root and resolved.is_relative_to(root) else None


#: The check-column glyph of a row that cannot be checked, by its latest run's state: a run that did not
#: succeed (and an abandoned record) shows a cross, a run in progress (or one whose process cannot be found
#: here) an ellipsis, a succeeded run without parquet of its own a dash.  A record that could not be read now
#: (most often one being written) shows the ellipsis, one that is damaged the cross.
STATE_GLYPHS = {
    "failed": "\u2717",       # ✗
    "interrupted": "\u2717",
    "killed": "\u2717",
    "crashed": "\u2717",
    "abandoned": "\u2717",
    "running": "\u2026",      # …
    "unknown": "\u2026",
    "unreadable": "\u2026",
    "malformed": "\u2717",
    "succeeded": "\u2013",    # –
}
#: The executed-tree row tag of a row that cannot be checked (its style), by the same states.
STATE_TAGS = {
    "failed": "run_failed",
    "interrupted": "run_failed",
    "killed": "run_failed",
    "crashed": "run_failed",
    "abandoned": "run_failed",
    "running": "run_running",
    "unknown": "run_running",
    "unreadable": "run_running",
    "malformed": "run_failed",
    "succeeded": "run_no_results",
}


def row_check_glyph(info: ExecutedScenarioInfo, checked: bool) -> str:
    """The check-column text of a row: ``CHECK_ON`` / ``CHECK_OFF`` when it is checkable, else the glyph of its latest run's state."""
    if info.checkable:
        return CHECK_ON if checked else CHECK_OFF
    return STATE_GLYPHS.get(info.run_state or "", "\u2717")


#: The executed-tree tag of a checkable row whose input file changed after its run (italic).
INPUT_CHANGED_TAG = "input_changed"
#: The executed-tree tag of a checkable row whose run has warnings that change what the model did (orange).
WARNED_TAG = "warned"


@dataclass(frozen=True)
class ExecutedRowState:
    """What an executed row shows besides its name: its tags (colour and slant) and its tooltip."""

    tags: tuple[str, ...]
    tooltip: str | None


def run_finished_at(status: Mapping | None) -> float | None:
    """When the run of the record *status* finished (a POSIX time), ``None`` when it has not or is not known."""
    stamp = run_record.parse_iso(status.get("finished_at")) if isinstance(status, Mapping) else None
    return stamp.timestamp() if stamp is not None else None


def _short_time(when: datetime | None, other: datetime) -> str:
    """*when* as ``hh:mm``, with the day (``TIMESTAMP_FORMAT``) when it is not the day of *other*."""
    if when is None:
        return "?"
    when = when.astimezone()
    return when.strftime("%H:%M") if when.date() == other.astimezone().date() else when.strftime(TIMESTAMP_FORMAT)


def input_change_text(change: run_record.InputChange) -> str:
    """The words of an input file that changed after the run: the row tooltip's and the viewer's."""
    return (f"the input file changed after this run (run {_short_time(change.run_started, change.current)}, "
            f"file {_short_time(change.current, change.current)}); FlexTool cannot tell which scenarios the "
            "change affects")


def executed_row_state(info: ExecutedScenarioInfo) -> ExecutedRowState:
    """The state of an executed row, from its run record (and what the window knows of the run).

    A row that cannot be checked takes its state's tag and says why.  A usable one is orange (:data:`WARNED_TAG`)
    when its run has warnings that change what the model did (``run_record.model_warnings``) and italic
    (:data:`INPUT_CHANGED_TAG`) when its input file changed after the run; the tooltip lists the warnings and says
    when the file changed.  A clean run has no tag and no tooltip.
    """
    if not info.checkable:
        return ExecutedRowState(
            (STATE_TAGS.get(info.run_state or "", "run_failed"),),
            f"{info.unusable_reason or 'latest run did not succeed'}.\n"
            "Its results cannot be checked for plots or comparison; click \u25b6 to open its log.",
        )
    lines: list[str] = []
    tags: list[str] = []
    warnings = info.model_warnings
    if warnings:
        tags.append(WARNED_TAG)
        lines.append("1 warning that changes what the model did:" if len(warnings) == 1
                     else f"{len(warnings)} warnings that change what the model did:")
        lines.extend(f"  {line}" for line in warnings)
    if info.input_change is not None and info.input_change.changed:
        tags.append(INPUT_CHANGED_TAG)
        text = input_change_text(info.input_change)
        lines.append(text[0].upper() + text[1:] + ".")
    return ExecutedRowState(tuple(tags), "\n".join(lines) or None)


def _folder_timestamp(folder: Path, status: dict | None) -> str:
    """The row's time: the run's finish (else start) time from its status, else the newest result file's."""
    if status is not None:
        when = run_record.parse_iso(status.get("finished_at")) or run_record.parse_iso(status.get("started_at"))
        if when is not None:
            return when.astimezone().strftime(TIMESTAMP_FORMAT)
    try:
        file_mtimes = [
            f.stat().st_mtime
            for f in folder.iterdir()
            if f.is_file() and f.name not in run_record.RUN_RECORD_FILES
            and not f.name.startswith(run_record.STATUS_TMP_PREFIX)
        ]
        mtime = max(file_mtimes) if file_mtimes else folder.stat().st_mtime
        return datetime.fromtimestamp(mtime).strftime(TIMESTAMP_FORMAT)
    except OSError:
        return ""


class AvailableScenarioManager:
    """Manages the available scenarios list with persistent ordering."""

    def __init__(self, settings: ProjectSettings) -> None:
        self.settings = settings
        self._scenarios: list[ScenarioInfo] = []

    def update_scenarios(self, scenarios: list[ScenarioInfo]) -> list[ScenarioInfo]:
        """Update with new scenario list from InputSourceManager.

        Apply persistent ordering from settings.scenario_order.
        New scenarios (not in saved order) go to the end.
        Scenarios no longer available are removed from the order.
        Returns the ordered list.
        """
        saved_order: list[str] = list(self.settings.scenario_order)
        scenario_by_key: dict[str, ScenarioInfo] = {}
        for s in scenarios:
            scenario_by_key[format_key(s.source_number, s.name)] = s

        ordered: list[ScenarioInfo] = []

        # First: add scenarios that are in the saved order and still available
        for key in saved_order:
            if key in scenario_by_key:
                ordered.append(scenario_by_key.pop(key))

        # Second: append new scenarios (not in saved order) at the end
        for s in scenarios:
            key = format_key(s.source_number, s.name)
            if key in scenario_by_key:
                ordered.append(scenario_by_key.pop(key))

        self._scenarios = ordered
        return ordered

    def get_order(self) -> list[str]:
        """Return current order as list of 'source_number|scenario_name' keys for persistence."""
        return [format_key(s.source_number, s.name) for s in self._scenarios]

    def get_checked_scenarios(self, tree: ttk.Treeview) -> list[ScenarioInfo]:
        """Get scenarios that have checkboxes checked in the treeview."""
        checked: list[ScenarioInfo] = []
        scenario_by_key: dict[str, ScenarioInfo] = {
            format_key(s.source_number, s.name): s for s in self._scenarios
        }
        for item in tree.get_children():
            values = tree.item(item, "values")
            if values and values[0] == CHECK_ON:
                key = format_key(int(values[1]), values[2])
                if key in scenario_by_key:
                    checked.append(scenario_by_key[key])
        return checked

    @property
    def scenarios(self) -> list[ScenarioInfo]:
        """The current ordered list of scenarios."""
        return list(self._scenarios)


class ExecutedScenarioManager:
    """Manages the executed scenarios list with output detection."""

    def __init__(
        self,
        project_path: Path,
        settings: ProjectSettings | None = None,
    ) -> None:
        self.project_path = project_path
        # The ownership map lets us recover (source_number, scenario_name)
        # for bare-named folders. An empty map is fine — bare folders then
        # parse as ``source_number = LEGACY_SOURCE_NUMBER``.
        self._bare_owners: dict[str, int] = (
            settings.bare_output_owners if settings is not None else {}
        )
        # Retain the full settings reference so mutating writers (delete_results)
        # can update it in place when releasing ownership.
        self._settings = settings

    def _source_file(self, source_number: int) -> Path | None:
        """The input file of source *source_number* (``scenario_key.source_file_of``)."""
        if self._settings is None:
            return None
        registry = {number: record.path for number, record in self._settings.source_registry.items()}
        return source_file_of(self.project_path, source_number, registry, self._settings.input_source_numbers)

    def folder_input_change(self, folder: Path) -> run_record.InputChange | None:
        """:func:`run_record.input_change` of the result folder *folder* (``None`` when it cannot be told)."""
        status = run_record.read_status_file(folder, strict=True)
        number, _scenario = folder_source(folder, self._bare_owners)
        return run_record.input_change(status, self._source_file(number))

    def scan_executed(self) -> list[ExecutedScenarioInfo]:
        """Scan output_parquet/ for subdirectories.

        Each subdir is either the bare scenario name (preferred when the
        scenario name is uncontested for this source) or
        ``<scenario_name>_<source_number>`` when another source already
        owns the bare name. Ownership is recorded in project settings and
        is used here to reverse-map bare folders to their source.

        Each row carries its folder's run record (``_run_status.json``): a
        running, failed, interrupted, killed or crashed latest run is listed
        with its state and is not checkable (``row_checkable``), also when
        an earlier run's parquet is still in the folder.  The timestamp is
        the run's finish (else start) time, else that of the newest result
        file.
        """
        parquet_dir = project_paths.parquet_dir(self.project_path)
        if not parquet_dir.is_dir():
            return []

        results: list[ExecutedScenarioInfo] = []
        for entry in sorted(parquet_dir.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name.startswith("_"):
                # Skip manifest files/directories (e.g. _axis_bounds.json).
                continue
            status = run_record.read_status_file(entry, strict=True)
            ts = _folder_timestamp(entry, status)
            run_state = None
            parquet_state = None
            if status is not None:
                run_state = status.get("state")
                if run_state == "running":
                    run_state = run_record.effective_state(status)
                outputs = status.get("outputs")
                parquet_state = outputs.get("parquet_state") if isinstance(outputs, dict) else None

            source_number, scenario_name = resolve_source_number(
                entry.name, self._bare_owners, recorded_scenario(status)
            )
            info = ExecutedScenarioInfo(
                name=scenario_name,
                source_number=source_number,
                timestamp=ts,
                status=status,
                run_state=run_state,
                parquet_state=parquet_state,
                unusable_reason=run_record.describe_unusable(status, run_state),
                folder=entry,
            )
            info.checkable = row_checkable(info)
            if info.checkable and status is not None:
                info.input_change = run_record.input_change(status, self._source_file(source_number))
                info.model_warnings = run_record.model_warnings(status)
            results.append(info)

        return results

    def check_outputs(
        self, scenario_ids: list[tuple[int, str]]
    ) -> dict[str, dict[str, bool]]:
        """For each scenario, check which outputs exist.

        *scenario_ids* is a list of ``(source_number, scenario_name)`` pairs.
        The result dict is keyed by the compound ``"<src#>|<name>"`` key.
        """
        result: dict[str, dict[str, bool]] = {}
        for source_number, name in scenario_ids:
            subdir = resolve_subdir_for_read(self._bare_owners, source_number, name)

            plots_dir = project_paths.plots_dir(self.project_path) / subdir
            has_plots = plots_dir.is_dir() and any(plots_dir.iterdir())

            has_excel = bool(scenario_workbooks(self.project_path, subdir, name, self._bare_owners))

            # Every run writes summary_solve.csv and timings.csv there: the Scenario csvs are the other files.
            csv_dir = project_paths.csv_dir(self.project_path) / subdir
            has_csvs = csv_dir.is_dir() and any(f.name not in RUN_ONLY_CSV_FILES for f in csv_dir.iterdir())

            result[format_key(source_number, name)] = {
                "has_plots": has_plots,
                "has_excel": has_excel,
                "has_csvs": has_csvs,
            }
        return result

    def check_comparison_outputs(
        self, scenario_names: list[str]
    ) -> dict[str, bool]:
        """Check if comparison outputs exist for this set of scenarios.

        Returns: {has_comp_plots: bool, has_comp_excel: bool,
                  has_comp_spinedb: bool}
        """
        comp_dir = project_paths.plot_comparisons_dir(self.project_path)

        has_comp_plots = False

        if comp_dir.is_dir():
            for f in comp_dir.iterdir():
                if f.is_file():
                    if f.suffix.lower() in (".png", ".svg", ".pdf", ".html"):
                        has_comp_plots = True
                        break

        # The workbook the last comparison Excel wrote (its name gives only the member count, so not any
        # compare_*.xlsx).
        workbook = (recorded_comparison_workbook(self.project_path, self._settings)
                    if self._settings is not None else None)
        has_comp_excel = workbook is not None and workbook.is_file()

        # Single project-wide SpineDB results database written during the
        # solve (see write_spinedb). Existence-only check — it accumulates
        # all executed scenarios as separate alternatives.
        has_comp_spinedb = (project_paths.results_db(self.project_path)).is_file()

        return {
            "has_comp_plots": has_comp_plots,
            "has_comp_excel": has_comp_excel,
            "has_comp_spinedb": has_comp_spinedb,
        }

    def comparison_output_times(self) -> dict[str, float | None]:
        """When the comparison outputs were last written (file times): ``comp_plots`` the newest comparison plot,
        ``comp_excel`` the last comparison workbook; ``None`` for one that does not exist."""
        newest: float | None = None
        comp_dir = project_paths.plot_comparisons_dir(self.project_path)
        if comp_dir.is_dir():
            for f in comp_dir.iterdir():
                if f.suffix.lower() in (".png", ".svg", ".pdf", ".html") and f.is_file():
                    try:
                        newest = max(newest or 0.0, f.stat().st_mtime)
                    except OSError:
                        continue
        workbook = (recorded_comparison_workbook(self.project_path, self._settings)
                    if self._settings is not None else None)
        try:
            excel = workbook.stat().st_mtime if workbook is not None else None
        except OSError:
            excel = None
        return {"comp_plots": newest, "comp_excel": excel}

    def delete_results(self, scenario_ids: list[tuple[int, str]]) -> None:
        """Delete all output files for given scenarios.

        Removes ``output_parquet/<subdir>/``, ``output_plots/<subdir>/``,
        ``output_csv/<subdir>/`` and the folder's workbook in ``output_excel/`` (:func:`scenario_workbooks`).
        When the deleted folder is the bare-named one owned by the given
        source, the ownership record is released so another source can
        claim the bare name later.

        The folder of each ``(source_number, scenario_name)`` is found by a forward scan of ``output_parquet/``
        (each entry read with :func:`folder_source`, as the executed list reads it); a pair without a folder on disk
        (already deleted) falls back to :func:`resolve_subdir_for_read`, an idempotent no-op.  Never by the
        scenario name alone: a same-named scenario of another source is another folder.

        Also strips the deleted scenario from the shared axis-bounds
        manifest (``output_parquet/_axis_bounds.json``) so it
        doesn't continue to influence y-axis ranges in the viewer.
        """
        parquet_root = project_paths.parquet_dir(self.project_path)
        on_disk: dict[tuple[int, str], str] = {}
        if parquet_root.is_dir():
            for entry in parquet_root.iterdir():
                if not entry.is_dir() or entry.name.startswith("_"):
                    continue
                on_disk[folder_source(entry, self._bare_owners)] = entry.name

        for source_number, name in scenario_ids:
            subdir = on_disk.get((source_number, name))
            if subdir is None:
                subdir = resolve_subdir_for_read(self._bare_owners, source_number, name)
            was_bare_owner = subdir == name

            # Each folder removed is a scenario's own folder under its output folder (flextool.safe_names).
            parquet_dir = project_paths.parquet_dir(self.project_path) / subdir
            if parquet_dir.is_dir():
                require_strictly_inside(parquet_dir, project_paths.parquet_dir(self.project_path))
                shutil.rmtree(parquet_dir, ignore_errors=True)
                logger.info("Deleted %s", parquet_dir)

            plots_dir = project_paths.plots_dir(self.project_path) / subdir
            if plots_dir.is_dir():
                require_strictly_inside(plots_dir, project_paths.plots_dir(self.project_path))
                shutil.rmtree(plots_dir, ignore_errors=True)
                logger.info("Deleted %s", plots_dir)

            # After the folder is gone, so that an old scenario-named workbook goes with the last folder of its
            # scenario (scenario_workbooks).
            for f in scenario_workbooks(self.project_path, subdir, name, self._bare_owners):
                try:
                    f.unlink()
                    logger.info("Deleted %s", f)
                except OSError as exc:
                    logger.warning("Could not delete %s: %s", f, exc)

            csv_dir = project_paths.csv_dir(self.project_path) / subdir
            if csv_dir.is_dir():
                require_strictly_inside(csv_dir, project_paths.csv_dir(self.project_path))
                shutil.rmtree(csv_dir, ignore_errors=True)
                logger.info("Deleted %s", csv_dir)

            # Strip scenario from the shared axis-bounds manifest.  The
            # manifest uses the on-disk folder name (``subdir``) as the
            # scenario key, matching how ``ManifestAccumulator`` stores it.
            try:
                from flextool.plot_outputs.shared_manifest import (
                    remove_scenario_from_manifest,
                )
                remove_scenario_from_manifest(self.project_path, subdir)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to strip %s from shared axis manifest: %s",
                    subdir, exc,
                )

            if was_bare_owner:
                # Release the bare-name claim. If the ownership record was
                # stale (different source), drop it anyway — the folder is
                # gone, so no other reader could honour the old record.
                if not release_bare_owner(self._bare_owners, source_number, name):
                    if name in self._bare_owners:
                        del self._bare_owners[name]


def prune_dangling_scenario_state(
    settings: ProjectSettings,
    available_keys: set[tuple[int, str]],
    folder_keys: Mapping[str, str],
) -> bool:
    """Drop scenario references from settings that no longer have a backing.

    Rule: a scenario stays in settings.yaml as long as it's EITHER an
    available scenario in some input source OR has on-disk results.
    Once both conditions become false, all references in settings.yaml
    are removed.

    Every scenario list holds compound keys ``<source>|<scenario>`` (``scenario_key``): those of available
    scenarios (``scenario_order``, ``checked_available_scenarios``) are kept while the pair is available; those of
    results (``checked_executed_scenarios``, ``comp_plots_scenarios``, ``comp_excel_scenarios``,
    ``comp_viewer_scenarios``, ``executed_scenario_order``) while the folder they name exists, rewritten to that
    folder's key.  So a folder name an earlier FlexTool stored in one of them (it names its folder:
    ``scenario_key.key_folder``) becomes the folder's key.

    Parameters
    ----------
    settings:
        The project settings to mutate in place.
    available_keys:
        Set of ``(source_number, scenario_name)`` pairs that are present
        in some loaded input source's available-scenarios list.
    folder_keys:
        ``{folder name: its key}`` of every result folder under ``output_parquet/`` (``_``-prefixed entries left
        out), read with the folder's run record (``scenario_key.folder_key``).

    The keys are resolved to folders with the ``bare_output_owners`` of the start; that map is pruned last.

    Returns True if any changes were made.
    """
    changed = False
    owners_snapshot: dict[str, int] = dict(settings.bare_output_owners)

    def _set(attr: str, new: list[str]) -> None:
        nonlocal changed
        if new != getattr(settings, attr):
            setattr(settings, attr, new)
            changed = True

    # Lists of available scenarios: the pair must be available.
    for attr in ("scenario_order", "checked_available_scenarios"):
        _set(attr, [k for k in getattr(settings, attr) if parse_key(k) in available_keys])

    # Lists of results: the folder must exist; the entry becomes its folder's key.
    for attr in ("checked_executed_scenarios", "comp_plots_scenarios", "comp_excel_scenarios",
                 "comp_viewer_scenarios", "executed_scenario_order"):
        folders = (key_folder(k, owners_snapshot) for k in getattr(settings, attr))
        _set(attr, list(dict.fromkeys(folder_keys[f] for f in folders if f in folder_keys)))

    # scenario_resource_history: keyed by output folder.
    new_resource_history = {
        k: v for k, v in settings.scenario_resource_history.items() if k in folder_keys
    }
    if new_resource_history != settings.scenario_resource_history:
        settings.scenario_resource_history = new_resource_history
        changed = True

    # bare_output_owners: drop entries with no backing in either the available scenarios or a folder on disk (bare
    # or suffixed).  Pruned last so the other lists' resolutions used the original ownership map.
    new_owners = {
        scen_name: src for scen_name, src in settings.bare_output_owners.items()
        if (src, scen_name) in available_keys or scen_name in folder_keys
        or format_subdir(src, scen_name) in folder_keys
    }
    if new_owners != settings.bare_output_owners:
        settings.bare_output_owners = new_owners
        changed = True

    return changed
