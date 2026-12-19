"""Project packages: export a FlexTool project to one zip file, check one, and import one (no Tk).

A package is ``<Name>_<YYYYMMDD>.flextool.zip``.  Every project file is under ``<Name>/``; ``manifest.json`` at the
root lists the FlexTool, solver and library versions, the data version and frozen marker of each input database,
the result runs it holds, the settings it left out, and the SHA-256, size and modification time (``mtime_ns``) of
every file.

What a package holds:

* always: ``input_sources/`` (with the external input files copied in, under the same source numbers, unless the
  caller says not to), ``settings.yaml`` without the machine-specific settings (:data:`DROPPED_SETTINGS`),
  ``plot_settings.yaml``, and the solver option files the project's runs use (``solver_config/``: per solver
  the first ``<solver>.opt`` of the project's ``solver_config`` folder, then the workspace's, leaving out unedited
  FlexTool templates; a file with an option that names a path or another computer is left out and named,
  :func:`screen_export_solver_config`).  Import unpacks them into ``solver_config/`` of the new project,
  where its runs use them ahead of the workspace's files, file by file.  The imported project is not one this
  computer set up (item 240 B3), so its runs give those files the input database's rules until the user trusts
  the project's solver option files; a file with a line those rules refuse is kept as ``<solver>.opt.review``
  (never read by a run) until the user checks it, and the workspace's own files never change;
* the result runs the caller picks (``output_parquet/<run>/``, with ``output_parquet/_axis_bounds.json`` cut to
  those runs).  By default each run record (``_run_status.json``) has this computer's folder paths, user name and
  host name replaced by placeholders and the run log (``_run.log``) is left out (``scrub_run_records=False`` ships
  them as they are).  A run that is still being written is refused;
* never: what FlexTool makes again from the results or uses as scratch (:data:`REGENERATED`), such as
  ``output_csv/``, ``output_plots/`` and ``results.sqlite``, nor SQLite ``-journal`` / ``-wal`` / ``-shm`` files
  and Office lock files, nor the input-source copies of a FlexTool test build (``<name>.v<NN>test.<ext>``).

A ``.sqlite`` input is copied byte for byte (so a released database keeps its SHA-256) unless a ``-journal`` or
``-wal`` file next to it says a writer may be at work; then a consistent copy is taken with the :mod:`sqlite3`
backup API from a read-only connection.  A file that changes while it is copied is refused.  Every member name is
checked against the rules of Windows (reserved names such as ``CON``, the characters ``<>:"|?*``, a trailing dot
or space, names that differ only in case) when writing and when reading a package.

Import checks every checksum before it writes anything, refuses member names that leave the project folder,
unpacks into ``projects/.<name>.partial/``, gives each file its recorded modification time back (so a run's record
still matches its input file) and only then renames the folder into place.  The checksums detect a damaged file,
not a deliberate change: the manifest is not signed.

Reading the databases uses plain :mod:`sqlite3` in read-only mode (:mod:`flextool.update_flextool.frozen`), so an
export never migrates or writes an input file; a frozen database travels as it is and stays frozen.

Modules: ``_common`` (names, errors, manifest and reports, versions, file and name checks), ``_solver_config``
(the solver option files), ``_runs`` (result runs, run record scrubbing), ``_export``, ``_verify`` (reading and
checking a package), ``_import``.
"""
from flextool.project_package._common import (
    FORMAT,
    FORMAT_VERSION,
    MANIFEST_NAME,
    PACKAGE_SUFFIX,
    SETTINGS_FILE,
    PLOT_SETTINGS_FILE,
    INPUT_DIR,
    RESULTS_DIR,
    SOLVER_CONFIG_DIR,
    IMPORTED_SOLVER_CONFIG_DIR,
    HELD_SUFFIX,
    DROPPED_SETTINGS,
    REGENERATED,
    RUN_STATUS_NAME,
    RUN_LOG_NAME,
    AXIS_BOUNDS_NAME,
    ACTIVE_RUN_STATES,
    PACKAGE_TOP_LEVEL,
    EXECUTABLE_SUFFIXES,
    PackageError,
    PackageExistsError,
    NameClashError,
    RunInfo,
    Manifest,
    ImportReport,
    VerifyReport,
    CHECKSUM_NOTE,
    default_package_name,
    is_newer_version,
    component_problem,
    pip_line,
)
from flextool.project_package._solver_config import (
    project_solver_config_dirs,
    effective_solver_config_files,
    settle_shipped_solver_config,
    screen_export_solver_config,
    withheld_file_line,
    TRUST_PROJECT_SETTING,
    held_file_line,
    solver_config_activation_hint,
    adopt_imported_solver_config,
)
from flextool.project_package._runs import (
    list_runs,
    active_run_message,
    axis_bounds_for_runs,
    scrub_run_status,
)
from flextool.project_package._export import (
    always_included,
    export_project,
)
from flextool.project_package._verify import (
    read_manifest,
    version_messages,
    verify_package,
)
from flextool.project_package._import import (
    name_taken,
    suggest_name,
    invalid_name_reason,
    import_project,
    describe_import,
)

__all__ = [
    'ACTIVE_RUN_STATES',
    'AXIS_BOUNDS_NAME',
    'CHECKSUM_NOTE',
    'DROPPED_SETTINGS',
    'EXECUTABLE_SUFFIXES',
    'FORMAT',
    'FORMAT_VERSION',
    'HELD_SUFFIX',
    'IMPORTED_SOLVER_CONFIG_DIR',
    'INPUT_DIR',
    'ImportReport',
    'MANIFEST_NAME',
    'Manifest',
    'NameClashError',
    'PACKAGE_SUFFIX',
    'PACKAGE_TOP_LEVEL',
    'PLOT_SETTINGS_FILE',
    'PackageError',
    'PackageExistsError',
    'REGENERATED',
    'RESULTS_DIR',
    'RUN_LOG_NAME',
    'RUN_STATUS_NAME',
    'RunInfo',
    'SETTINGS_FILE',
    'SOLVER_CONFIG_DIR',
    'TRUST_PROJECT_SETTING',
    'VerifyReport',
    'active_run_message',
    'adopt_imported_solver_config',
    'always_included',
    'axis_bounds_for_runs',
    'component_problem',
    'default_package_name',
    'describe_import',
    'effective_solver_config_files',
    'export_project',
    'held_file_line',
    'import_project',
    'invalid_name_reason',
    'is_newer_version',
    'list_runs',
    'name_taken',
    'pip_line',
    'project_solver_config_dirs',
    'read_manifest',
    'screen_export_solver_config',
    'scrub_run_status',
    'settle_shipped_solver_config',
    'solver_config_activation_hint',
    'suggest_name',
    'verify_package',
    'version_messages',
    'withheld_file_line',
]
