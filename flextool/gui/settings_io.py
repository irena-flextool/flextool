"""Reading and writing the GUI's settings files: ``<project>/settings.yaml`` (:class:`ProjectSettings`) and
``projects/projects.yaml`` (:class:`GlobalSettings`).

A save writes through a temp file and ``os.replace`` (:func:`flextool._atomic_write.write_text_atomic`) under
:data:`SETTINGS_LOCK`, which every thread that saves (the Tk thread, a job's worker) shares, so two saves never
interleave and the later snapshot is the one on disk; a save that would write the bytes the file already holds
leaves the file untouched.  A file that cannot be read as a mapping is kept as ``<name>.damaged-<date-time>``
before the settings fall back to their defaults, and the caller is told (*on_unreadable*), so the next save never
silently replaces the only copy of the user's settings; a file that cannot be read at all (or copied) is not saved
over until a later load reads it.
"""
from __future__ import annotations

import logging
import math
import shutil
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable

import yaml

from flextool import project_paths
from flextool._atomic_write import retry_sharing, write_text_atomic
from flextool.scenario_key import path_keyed_numbers, path_keyed_sources
from flextool.gui.data_models import (
    DEFAULT_FONT_SIZE_PT,
    SOLVER_SETTINGS_REVISION,
    ExecutionLimits,
    GlobalSettings,
    PlotSettings,
    ProjectSettings,
    ScenarioRun,
    SourceRecord,
    ViewerSettings,
)

GLOBAL_SETTINGS_FILENAME = "projects.yaml"

logger = logging.getLogger(__name__)

#: Held around every save of a settings file, and by a thread that changes a settings object another thread saves
#: (the execution manager's scenario history) for its change and save.  Reentrant: a holder may save.
SETTINGS_LOCK = threading.RLock()

#: The settings files that could not be read and of which no copy could be kept: never saved over, until a load
#: reads them again (:func:`_load_mapping`, :func:`_save_mapping`).
_NOT_SAVED: set[Path] = set()

#: ``on_unreadable(reason, kept_copy)``: the file could not be read; *kept_copy* is the copy kept of it (``None``
#: when the file itself could not be read, so no copy could be made).
OnUnreadable = Callable[[str, "Path | None"], None]

# Values the Solver options dialog can store; ``None`` (not in the tuples) is the dialog's "Default" entry.
PRESOLVE_CHOICES = ("on", "off", "choose")
SCALING_CHOICES = ("off", "solver_only", "basic", "full")
SCALING_GUARD_CHOICES = ("error", "warn", "off")


def _as_geometry_map(raw: object) -> dict[str, str]:
    """Normalise a saved geometry field into a {signature -> geometry} map.

    Accepts the new dict form, or a legacy plain string (from before
    per-monitor-configuration memory) which is migrated under the
    ``"legacy"`` key — used as a layout-agnostic fallback until the window
    is next closed and re-saved under a concrete signature. Anything else
    yields an empty map.
    """
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v}
    if isinstance(raw, str) and raw:
        return {"legacy": raw}
    return {}


def _upgrade_solver_settings(data: dict, settings: ProjectSettings) -> bool:
    """Update the solver settings of a settings.yaml written before :data:`SOLVER_SETTINGS_REVISION`, once.

    Such a file holds the earlier GUI defaults, which cannot be told apart from a deliberate choice: presolve
    ``choose`` becomes the default (nothing sent: presolve on) and scaling ``full`` becomes the default (nothing
    sent: the solve's ``scaling`` governs, as it did before since ``full`` was never sent).  A stored presolve
    ``on`` / ``off`` and the other scaling modes were departures from the old default and are kept.  The stored
    MIP gap is not read.  The revision is set, so the next save records the update and it does not repeat.

    Returns True when GUI runs of the project now solve differently: the old file sent presolve ``choose`` or
    the 0.001 MIP gap.
    """
    revision = data.get("solver_settings_revision")
    if isinstance(revision, int) and not isinstance(revision, bool) and revision >= SOLVER_SETTINGS_REVISION:
        return False
    presolve_was_choose = data.get("presolve", "choose") == "choose"
    mip_gap_was_sent = data.get("solver_mip_gap_set", True) is True
    if settings.presolve == "choose":
        settings.presolve = None
    if settings.scaling == "full":
        settings.scaling = None
    settings.solver_settings_revision = SOLVER_SETTINGS_REVISION
    return presolve_was_choose or mip_gap_was_sent


def solver_defaults_notice(project_name: str) -> str:
    """The one-time notice shown when :func:`load_project_settings` updated a project's old solver settings, as
    the line printed to the terminal and the log."""
    from flextool.engine._behaviour_changes import notice_text

    return notice_text("gui_solver_defaults", "projects", [project_name])


def solver_defaults_message(project_name: str) -> tuple[str, ...]:
    """The same notice as the paragraphs of the message list's "solver settings were updated" message: what
    changed and how to keep the old behaviour (:func:`flextool.engine._behaviour_changes.notice_parts` without its
    "Affected projects" part, which the message's subject line names)."""
    from flextool.engine._behaviour_changes import notice_parts

    parts = notice_parts("gui_solver_defaults", "projects", [project_name])
    return (parts[0], *parts[2:])


def _kept_copy(path: Path, raw: bytes) -> Path:
    """A copy of the unreadable *path* (bytes *raw*): an earlier ``<name>.damaged-*`` copy with the same bytes, else
    a new ``<name>.damaged-<YYYYmmdd-HHMMSS>``."""
    for earlier in sorted(path.parent.glob(f"{path.name}.damaged-*")):
        try:
            if earlier.read_bytes() == raw:
                return earlier
        except OSError:
            continue
    copy = path.with_name(f"{path.name}.damaged-{datetime.now():%Y%m%d-%H%M%S}")
    shutil.copy2(path, copy)
    return copy


def _load_mapping(path: Path, on_unreadable: OnUnreadable | None) -> dict | None:
    """The mapping in the YAML file *path*; ``None`` when it does not exist or cannot be read as a mapping.

    An unreadable file is logged, kept as a copy (:func:`_kept_copy`) and reported to *on_unreadable*.  A file
    another program holds open for a moment (Windows) is read again after the sharing waits first.
    """
    try:
        raw = retry_sharing(path.read_bytes)
    except FileNotFoundError:
        _NOT_SAVED.discard(path)
        return None
    except OSError as exc:
        reason = f"it could not be opened ({exc.strerror or exc})"
        logger.error("%s: %s.  The defaults are used, and the file is not saved over.", path, reason)
        _NOT_SAVED.add(path)
        if on_unreadable is not None:
            on_unreadable(reason, None)
        return None
    _NOT_SAVED.discard(path)
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
        reason = "" if isinstance(data, dict) else "it does not hold a mapping of settings"
    except UnicodeDecodeError as exc:
        reason = f"it is not UTF-8 text ({exc.reason})"
    except yaml.YAMLError as exc:
        reason = f"it is not valid YAML ({' '.join(str(exc).split())})"
    if not reason:
        return data
    try:
        copy = _kept_copy(path, raw)
    except OSError as exc:
        logger.error("%s cannot be read (%s), and no copy of it could be kept (%s): it is not saved over.",
                     path, reason, exc)
        _NOT_SAVED.add(path)
        copy = None
    else:
        logger.warning("%s cannot be read: %s.  The defaults are used; the file was kept as %s.",
                       path, reason, copy.name)
    if on_unreadable is not None:
        on_unreadable(reason, copy)
    return None


def _save_mapping(path: Path, data: dict) -> None:
    """Write *data* as YAML to *path* (under :data:`SETTINGS_LOCK`, atomically), unless the file holds that text or
    is one that could not be read (:data:`_NOT_SAVED`)."""
    if path in _NOT_SAVED:
        logger.warning("%s is not saved: it could not be read when it was loaded.", path)
        return
    text = yaml.dump(data, default_flow_style=False, sort_keys=False)
    try:
        if path.read_text(encoding="utf-8") == text:
            return
    except (OSError, UnicodeDecodeError):
        pass
    write_text_atomic(path, text)


def load_project_settings(
    project_path: Path, *, on_solver_defaults_reset: Callable[[], None] | None = None,
    on_unreadable: OnUnreadable | None = None,
) -> ProjectSettings:
    """Load project settings from settings.yaml in the project directory.

    Returns defaults if the file does not exist or cannot be read; a file that cannot be read is kept as a copy
    and reported to *on_unreadable* (:func:`_load_mapping`).  When the file holds the solver settings
    of an earlier GUI and the update changes how its runs solve, *on_solver_defaults_reset* is called (the
    caller prints :func:`solver_defaults_notice`, lists the message and saves, which records the update).
    """
    data = _load_mapping(project_paths.settings_file(project_path), on_unreadable)
    if data is None:
        return ProjectSettings()

    settings = ProjectSettings()
    settings.auto_generate_scen_plots = data.get(
        "auto_generate_scen_plots", settings.auto_generate_scen_plots
    )
    settings.auto_generate_scen_excels = data.get(
        "auto_generate_scen_excels", settings.auto_generate_scen_excels
    )
    settings.auto_generate_scen_csvs = data.get(
        "auto_generate_scen_csvs", settings.auto_generate_scen_csvs
    )
    settings.auto_generate_comp_plots = data.get(
        "auto_generate_comp_plots", settings.auto_generate_comp_plots
    )
    settings.auto_generate_comp_excel = data.get(
        "auto_generate_comp_excel", settings.auto_generate_comp_excel
    )
    settings.auto_generate_comp_spinedb = data.get(
        "auto_generate_comp_spinedb", settings.auto_generate_comp_spinedb
    )
    # Legacy compat: pre-tiered ``debug: bool`` settings.yaml entries
    # map True→"full" (preserves their old behaviour: tracemalloc +
    # csv-dump) and False→"off".  New entries use ``debug_level``
    # directly.
    if "debug_level" in data:
        _level = data.get("debug_level", settings.debug_level)
        if _level not in ("off", "basic", "full"):
            _level = "off"
        settings.debug_level = _level
    elif "debug" in data:
        settings.debug_level = "full" if bool(data["debug"]) else "off"
    settings.save_memory = bool(data.get("save_memory", settings.save_memory))

    # Solver options — validate each against its allowed set / type and
    # fall back to the dataclass default on anything malformed so a
    # hand-edited settings.yaml can't break the GUI.
    _sll = data.get("solver_log_level", settings.solver_log_level)
    if _sll in ("silent", "normal", "verbose"):
        settings.solver_log_level = _sll
    _stl = data.get("solver_time_limit", settings.solver_time_limit)
    if isinstance(_stl, float) and _stl >= 0 and math.isfinite(_stl):
        _stl = round(_stl)  # a hand-edited 3600.0 or 90.5: whole seconds, as the field holds them
    if isinstance(_stl, int) and not isinstance(_stl, bool) and _stl >= 0:
        settings.solver_time_limit = _stl
    # ``solver_mip_gap`` / ``solver_mip_gap_set`` of older files are ignored (the GUI no longer sets the MIP gap),
    # and so is ``matrix_file_format`` (the option was removed).
    _scl = data.get("scaling")
    if _scl in SCALING_CHOICES:
        settings.scaling = _scl
    _ps = data.get("presolve")
    if _ps in PRESOLVE_CHOICES:
        settings.presolve = _ps
    _sg = data.get("scaling_guard")
    if _sg in SCALING_GUARD_CHOICES:
        settings.scaling_guard = _sg
    if _upgrade_solver_settings(data, settings) and on_solver_defaults_reset is not None:
        on_solver_defaults_reset()

    # Calibrate-investments dialog — validate each field against its
    # allowed set / type and fall back to the dataclass default on
    # anything malformed so a hand-edited settings.yaml can't break the
    # GUI.  bool is an int subclass, so ints/floats exclude it explicitly.
    _c_n_rp = data.get("calib_rp_n_rp", settings.calib_rp_n_rp)
    if isinstance(_c_n_rp, int) and not isinstance(_c_n_rp, bool):
        settings.calib_rp_n_rp = _c_n_rp
    _c_plen = data.get("calib_rp_period_length", settings.calib_rp_period_length)
    if isinstance(_c_plen, int) and not isinstance(_c_plen, bool):
        settings.calib_rp_period_length = _c_plen
    _c_sust = data.get("calib_rp_force_sustained", settings.calib_rp_force_sustained)
    if isinstance(_c_sust, bool):
        settings.calib_rp_force_sustained = _c_sust
    _c_peak = data.get("calib_rp_force_peak", settings.calib_rp_force_peak)
    if isinstance(_c_peak, bool):
        settings.calib_rp_force_peak = _c_peak
    _c_win = data.get("calib_rp_force_window", settings.calib_rp_force_window)
    if _c_win is None or (isinstance(_c_win, int) and not isinstance(_c_win, bool)):
        settings.calib_rp_force_window = _c_win
    _c_mode = data.get("calib_rp_scenario_mode")
    if isinstance(_c_mode, str) and _c_mode in ("detached", "add", "new_scenario"):
        settings.calib_rp_scenario_mode = _c_mode
    else:
        # Legacy migration: the pre-3-way boolean "add to scenario" flag
        # (True -> append to the scenario, False -> leave the alt detached).
        _c_add = data.get("calib_rp_add_to_scenario")
        if isinstance(_c_add, bool):
            settings.calib_rp_scenario_mode = "add" if _c_add else "detached"
    _c_solves = data.get("calib_selected_solves", settings.calib_selected_solves)
    if isinstance(_c_solves, list):
        settings.calib_selected_solves = [
            s for s in _c_solves if isinstance(s, str) and s
        ]
    _c_iter = data.get("calib_max_iterations", settings.calib_max_iterations)
    if isinstance(_c_iter, int) and not isinstance(_c_iter, bool):
        settings.calib_max_iterations = _c_iter
    _c_sizing = data.get("calib_sizing", settings.calib_sizing)
    if _c_sizing in ("timed", "uniform"):
        settings.calib_sizing = _c_sizing
    _c_over = data.get("calib_overshoot_pct", settings.calib_overshoot_pct)
    if isinstance(_c_over, (int, float)) and not isinstance(_c_over, bool):
        settings.calib_overshoot_pct = float(_c_over)
    _c_damp1 = data.get("calib_damping_first", settings.calib_damping_first)
    if isinstance(_c_damp1, (int, float)) and not isinstance(_c_damp1, bool):
        settings.calib_damping_first = float(_c_damp1)
    _c_dampr = data.get("calib_damping_remaining", settings.calib_damping_remaining)
    if isinstance(_c_dampr, (int, float)) and not isinstance(_c_dampr, bool):
        settings.calib_damping_remaining = float(_c_dampr)
    _c_stall = data.get("calib_stall_fraction", settings.calib_stall_fraction)
    if isinstance(_c_stall, (int, float)) and not isinstance(_c_stall, bool):
        settings.calib_stall_fraction = float(_c_stall)
    _c_keep = data.get("calib_keep_artifacts", settings.calib_keep_artifacts)
    if isinstance(_c_keep, bool):
        settings.calib_keep_artifacts = _c_keep


    # Per-number source identity. Keys are stringified numbers; values are
    # {name, path} dicts. Tolerate a hand-edited / malformed map by
    # validating each entry and dropping the rest.
    registry_data = data.get("source_registry", {})
    if isinstance(registry_data, dict):
        registry: dict[str, SourceRecord] = {}
        for num_key, rec in registry_data.items():
            key = str(num_key)
            if not key.isdigit():
                continue
            if isinstance(rec, dict):
                registry[key] = SourceRecord(
                    name=str(rec.get("name", "")),
                    path=str(rec.get("path", "")),
                )
        settings.source_registry = registry

    settings.external_refs = data.get("external_refs", settings.external_refs)
    # Keyed by the source's path; a file name key of an earlier FlexTool becomes the path.
    settings.input_source_numbers = path_keyed_numbers(
        data.get("input_source_numbers") or {}, settings.external_refs
    )
    settings.bare_output_owners = data.get(
        "bare_output_owners", settings.bare_output_owners
    )
    settings.scenario_order = data.get("scenario_order", settings.scenario_order)
    settings.executed_scenario_order = data.get(
        "executed_scenario_order", settings.executed_scenario_order
    )
    settings.comp_plots_scenarios = data.get("comp_plots_scenarios", [])
    settings.comp_excel_scenarios = data.get("comp_excel_scenarios", [])
    settings.comp_excel_workbook = str(data.get("comp_excel_workbook") or "")
    settings.comp_viewer_scenarios = data.get("comp_viewer_scenarios", [])
    # Source keys (paths); a file name of an earlier FlexTool becomes the path, as for the numbers.
    settings.checked_input_sources = path_keyed_sources(
        data.get("checked_input_sources") or [], settings.external_refs
    )
    settings.checked_available_scenarios = data.get("checked_available_scenarios", [])
    settings.checked_executed_scenarios = data.get("checked_executed_scenarios", [])

    def _clean_variant_durations(raw: object) -> dict[str, int]:
        if not isinstance(raw, dict):
            return {}
        cleaned: dict[str, int] = {}
        for k, v in raw.items():
            if isinstance(v, bool):
                # bool is an int subclass — exclude explicitly
                continue
            if isinstance(v, (int, float)):
                cleaned[str(k)] = int(v)
        return cleaned

    single_plot = data.get("single_plot_settings")
    if isinstance(single_plot, dict):
        settings.single_plot_settings = PlotSettings(
            start_time=single_plot.get("start_time", 0),
            duration=single_plot.get("duration", 0),
            config_file=single_plot.get("config_file", ""),
            active_configs=single_plot.get("active_configs", []),
            only_first_file=single_plot.get("only_first_file", False),
            write_plot_data=single_plot.get("write_plot_data", False),
            variant_durations=_clean_variant_durations(
                single_plot.get("variant_durations", {})
            ),
        )

    comp_plot = data.get("comparison_plot_settings")
    if isinstance(comp_plot, dict):
        settings.comparison_plot_settings = PlotSettings(
            start_time=comp_plot.get("start_time", 0),
            duration=comp_plot.get("duration", 0),
            config_file=comp_plot.get("config_file", ""),
            active_configs=comp_plot.get("active_configs", []),
            dispatch_plots=comp_plot.get("dispatch_plots", True),
            only_first_file=comp_plot.get("only_first_file", False),
            write_plot_data=comp_plot.get("write_plot_data", False),
            variant_durations=_clean_variant_durations(
                comp_plot.get("variant_durations", {})
            ),
        )

    viewer = data.get("viewer_settings")
    if isinstance(viewer, dict):
        settings.viewer_settings = ViewerSettings(
            last_scenario=viewer.get("last_scenario", ""),
            last_entry=viewer.get("last_entry", ""),
            last_variant=viewer.get("last_variant", ""),
            last_mode=viewer.get("last_mode", "single"),
            window_geometry=_as_geometry_map(viewer.get("window_geometry")),
            left_pane_width=viewer.get("left_pane_width", 0),
            scenario_pane_height=viewer.get("scenario_pane_height", 0),
            layout_cw=viewer.get("layout_cw", 0),
            cache_gb=viewer.get("cache_gb", 0.5),
        )

    history_data = data.get("scenario_resource_history", {})
    if isinstance(history_data, dict):
        history: dict[str, ScenarioRun] = {}
        for subdir, run_data in history_data.items():
            if not isinstance(run_data, dict):
                continue
            history[str(subdir)] = ScenarioRun(
                peak_rss_mb=float(run_data.get("peak_rss_mb", 0.0)),
                runtime_s=float(run_data.get("runtime_s", 0.0)),
                last_run=str(run_data.get("last_run", "")),
            )
        settings.scenario_resource_history = history

    limits_data = data.get("execution_limits")
    if isinstance(limits_data, dict):
        settings.execution_limits = ExecutionLimits(
            max_cores_per_job=int(limits_data.get(
                "max_cores_per_job", settings.execution_limits.max_cores_per_job
            )),
            memory_cap_per_job_gb=float(limits_data.get(
                "memory_cap_per_job_gb", settings.execution_limits.memory_cap_per_job_gb
            )),
            system_reserve_gb=float(limits_data.get(
                "system_reserve_gb", settings.execution_limits.system_reserve_gb
            )),
            swap_allowance_gb=float(limits_data.get(
                "swap_allowance_gb", settings.execution_limits.swap_allowance_gb
            )),
        )
    mw = data.get("max_workers")
    if isinstance(mw, int) and mw > 0:
        settings.max_workers = mw

    return settings


def save_project_settings(project_path: Path, settings: ProjectSettings) -> None:
    """Save project settings to settings.yaml in the project directory (:func:`_save_mapping`)."""
    with SETTINGS_LOCK:
        _save_mapping(project_paths.settings_file(project_path), asdict(settings))


def load_global_settings(projects_dir: Path) -> GlobalSettings:
    """Load global settings from projects/projects.yaml.

    Returns defaults if the file does not exist or cannot be read; a file that cannot be read is logged and kept
    as a copy (:func:`_load_mapping`).
    """
    data = _load_mapping(projects_dir / GLOBAL_SETTINGS_FILENAME, None)
    if data is None:
        return GlobalSettings()

    theme = data.get("theme", "dark")
    if theme not in ("dark", "light", "os"):
        theme = "dark"

    limits_data = data.get("execution_limits")
    if isinstance(limits_data, dict):
        execution_limits = ExecutionLimits(
            max_cores_per_job=limits_data.get("max_cores_per_job", 1),
            memory_cap_per_job_gb=limits_data.get("memory_cap_per_job_gb", 0.0),
            system_reserve_gb=limits_data.get("system_reserve_gb", 4.0),
            swap_allowance_gb=limits_data.get("swap_allowance_gb", 0.0),
        )
    else:
        execution_limits = ExecutionLimits()

    return GlobalSettings(
        recent_project=data.get("recent_project"),
        theme=theme,
        exec_jobs_sash=data.get("exec_jobs_sash", 0),
        exec_jobs_layout_cw=data.get("exec_jobs_layout_cw", 0),
        exec_jobs_geometry=_as_geometry_map(data.get("exec_jobs_geometry")),
        main_window_geometry=_as_geometry_map(data.get("main_window_geometry")),
        max_workers=data.get("max_workers", 0),
        execution_limits=execution_limits,
        font_size_pt=data.get("font_size_pt", DEFAULT_FONT_SIZE_PT),
        code_font_size_pt=data.get("code_font_size_pt", 0),
        check_updates_on_startup=data.get("check_updates_on_startup", True),
        polars_check_fingerprint=data.get("polars_check_fingerprint", ""),
        assistant_window_geometry=_as_geometry_map(data.get("assistant_window_geometry")),
    )


def save_global_settings(projects_dir: Path, settings: GlobalSettings) -> None:
    """Save global settings to projects/projects.yaml (:func:`_save_mapping`)."""
    with SETTINGS_LOCK:
        _save_mapping(projects_dir / GLOBAL_SETTINGS_FILENAME, asdict(settings))
