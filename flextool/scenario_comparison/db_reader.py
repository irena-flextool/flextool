"""Load parquet files from scenario folders and combine into TimeSeriesResults.

Functions:
- read_scenario_folders  : read result folder→output location mapping from the Output-info DB
- collect_parquet_files  : gather parquet paths grouped by filename
- combine_parquet_files  : the scenarios' tables of each result side by side
- get_scenario_results   : top-level convenience (returns TimeSeriesResults)
- comparison_members / write_comparison_metadata : the ``_metadata.json`` of the comparison files
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

import polars as pl

from flextool import project_paths
from flextool.update_flextool.db_handle import open_database_mapping

from flextool.lean_parquet import read_lean_parquet
from flextool.result_table import ResultTable
from flextool.scenario_comparison.data_models import _DISPATCH_MAPPING_FILENAMES, TimeSeriesResults
from flextool.scenario_comparison.plan_union import LEFT_OUT, RowMerges, side_by_side
from flextool.scenario_key import recorded_runs

logger = logging.getLogger(__name__)


#: The ``format`` of the ``_metadata.json`` :func:`write_comparison_metadata` writes.  Metadata without it (an
#: older writer) is never taken as matching the current runs.
COMPARISON_METADATA_FORMAT = 2


def new_write_id() -> str:
    """The id of one write of the comparison files: in every table's footer and in ``_metadata.json``."""
    import uuid

    return uuid.uuid4().hex


def comparison_members(member_dirs: dict[str, Path]) -> list[dict]:
    """The run each member folder holds, from its run record read strictly:
    ``[{folder, path, run_id, started_at, finished_at, outputs_written_at}]``.

    *path* is the resolved member folder.  ``run_id`` and ``outputs_written_at`` are set only when the record
    exists and ``run_record.results_usable`` holds for it; a running, failed or damaged record, one that stays
    unreadable for 2 s, and a folder without a record give ``None``.  The times are the record's (for display).
    """
    from flextool.run_record import read_status_settled, results_usable, well_formed

    members = []
    for name, folder in member_dirs.items():
        status = read_status_settled(folder)
        usable = status is not None and results_usable(status)
        shown = status if well_formed(status) else {}
        outputs = shown.get("outputs") or {}
        members.append({"folder": name, "path": str(Path(folder).resolve()),
                        "run_id": shown.get("run_id") if usable else None,
                        "started_at": shown.get("started_at"), "finished_at": shown.get("finished_at"),
                        "outputs_written_at": outputs.get("written_at") if usable else None})
    return members


def settled_members(before: list[dict], member_dirs: dict[str, Path]) -> list[dict]:
    """The members as their run records say now (:func:`comparison_members`).  A member keeps its ``run_id`` only
    when *before* (taken before any of its files was read) has the same folder path, the same ``run_id`` and the
    same ``outputs_written_at``: its results were usable then and now, and neither a run nor a rewrite of its
    outputs came between.  Otherwise its ``run_id`` is ``None``, so the comparison files are not taken as its
    results."""
    now = comparison_members(member_dirs)
    then = {m["folder"]: m for m in before}
    for member in now:
        prev = then.get(member["folder"])
        if (prev is None or prev["run_id"] is None or prev["run_id"] != member["run_id"]
                or prev["outputs_written_at"] != member["outputs_written_at"] or prev["path"] != member["path"]):
            member["run_id"] = None
            member["outputs_written_at"] = None
    return now


def write_comparison_metadata(output_dir: Path | str, scenarios: list[str], members: list[dict],
                              written_at: str, write_id: str) -> None:
    """Write ``_metadata.json`` of the comparison files: the scenario folders, the run each was built from
    (``members``), when the writing started (``written_at``), the id the tables of this write carry in their
    footers (``write_id``) and ``format`` (:data:`COMPARISON_METADATA_FORMAT`), as UTF-8 through a temporary
    file."""
    output_dir = Path(output_dir)
    meta = {"scenarios": list(scenarios), "members": members, "written_at": written_at, "write_id": write_id,
            "format": COMPARISON_METADATA_FORMAT}
    fd, tmp = tempfile.mkstemp(dir=str(output_dir), prefix="_metadata_", suffix=".tmp")
    try:
        with open(fd, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp, output_dir / "_metadata.json")
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_scenario_folders(db_url: str, alternatives: list[str] | None = None) -> dict[str, str]:
    """Read the Output-info database: the result folder of each scenario's run and its output location.

    Parameters
    ----------
    db_url : str
        URL of the Output-info database (a run's ``--output-db-url``)
    alternatives : list of str, optional
        The scenarios to read (``--alternatives``); else the database URL's alternative filter (Spine Toolbox),
        else every alternative.

    Returns
    -------
    dict
        ``{result folder: output location}``; the parquets of a run are in
        ``<output location>/output_parquet/<result folder>/``.  The folder is the run's ``--output-subdir``
        (``scenario_key.recorded_runs``), by default the scenario name; it is the scenario's identity in the
        comparison (``process_outputs/CLAUDE.md``).
    """
    scenario_folders: dict[str, str] = {}

    with open_database_mapping(db_url) as db_map:
        # At the results stage, scenarios have been flattened to alternatives.
        # Get alternative names from URL filter config (set by Spine Toolbox)
        # or fall back to reading all alternatives from the database.
        filter_configs = db_map.get_filter_configs()
        alternative_names: list[str] = list(alternatives or [])
        for cfg in filter_configs if not alternative_names else ():
            if cfg.get('type') == 'alternative_filter':
                alternative_names = cfg['alternatives']
                break
        if not alternative_names:
            alternative_names = [
                a["name"] for a in db_map.get_alternative_items()
            ]

        for alt_name in alternative_names:
            scenario_folders.update(recorded_runs(db_map, alt_name))

    return scenario_folders


def collect_parquet_files(
    scenario_folders: dict[str, str],
    output_subdir: str = project_paths.PARQUET,
) -> dict[str, list[tuple[str, Path]]]:
    """Collect all parquet files from all scenario folders.

    Parameters
    ----------
    scenario_folders : dict
        Dictionary mapping scenario names to folder paths
    output_subdir : str
        Subdirectory within each folder containing parquet files

    Returns
    -------
    dict
        Dictionary mapping filename to list of (scenario_name, file_path) tuples
    """
    files_by_name: dict[str, list[tuple[str, Path]]] = {}

    for scenario_name, folder_path in scenario_folders.items():
        parquet_dir = Path(folder_path) / output_subdir / scenario_name

        if not parquet_dir.exists():
            print(f"Warning: {parquet_dir} does not exist for scenario {scenario_name}")
            continue

        for parquet_file in sorted(parquet_dir.glob("*.parquet")):
            filename = parquet_file.name

            # Skip metadata files (not result variables)
            if filename == 'timeline_breaks.parquet':
                continue

            if filename not in files_by_name:
                files_by_name[filename] = []

            files_by_name[filename].append((scenario_name, parquet_file))

    return files_by_name


def combine_parquet_files(
    files_by_name: dict[str, list[tuple[str, Path]]],
    num_scenarios: int = 0,
    row_order: dict[str, dict[str, pl.DataFrame]] | None = None,
    merges: RowMerges | None = None,
    left_out: dict[str, list[str]] | None = None,
) -> dict[str, ResultTable]:
    """The tables of each result of the scenarios side by side, the scenario as the first column level
    (:func:`~flextool.scenario_comparison.plan_union.side_by_side`).

    The scenario of a column is the name of its folder, not the model scenario in the file, so two folders with the same model
    scenario stay apart.  The dispatch mappings, which have no values, are left out: :mod:`dispatch_mappings` reads them.

    Parameters
    ----------
    files_by_name : dict
        Dictionary mapping filename to list of (scenario_name, file_path) tuples
    num_scenarios : int
        Total number of scenarios being combined (for the log about missing files)
    row_order : dict, optional
        Filled with ``{variable: {scenario: rows}}``: each scenario's own rows in the order of its file.  Pass this to
        ``TimeSeriesResults.from_dict``, so that the table of one scenario has its own rows and order.
    merges : RowMerges, optional
        Takes the merged row orders, for the comparison's plots to reuse.
    left_out : dict, optional
        Filled with ``{variable: scenarios}``: those whose table cannot stand beside the others'
        (:func:`~flextool.scenario_comparison.plan_union.common_levels`).
    """
    combined: dict[str, ResultTable] = {}
    merges = RowMerges() if merges is None else merges
    for filename, scenario_files in files_by_name.items():
        name = filename.replace('.parquet', '')
        if name in _DISPATCH_MAPPING_FILENAMES:
            continue
        read: dict[str, ResultTable] = {}
        for scenario, path in scenario_files:
            try:
                read[scenario] = _last_of_each_row(read_lean_parquet(path))
            except Exception as e:
                print(f"Error reading {path} for scenario {scenario}: {e}")
        if not read:
            print(f"Warning: No valid data found for {filename}")
            continue
        compared = side_by_side(read, name, merges)
        combined[name] = compared.table
        if compared.left_out:
            print(f"{name}: {LEFT_OUT.format(', '.join(compared.left_out))}")
            if left_out is not None:
                left_out[name] = compared.left_out
        if row_order is not None:
            row_order[name] = compared.own_rows
        if len(compared.own_rows) < num_scenarios:
            # A result that only some scenarios write (a feature the others do not use): normal, not a problem.
            logger.debug("Found and combined only %d out of %d possible files for variable '%s' (%d x %d)", len(compared.own_rows),
                         num_scenarios, name, compared.table.rows.height, compared.table.values.width)
    return combined


def _last_of_each_row(table: ResultTable) -> ResultTable:
    """*table* with the last row of each label (overlapping solve windows can write a row again)."""
    if table.is_set:
        raise ValueError("it has no values")
    if not table.rows.is_duplicated().any():
        return table
    places = table.rows.with_row_index("__place").group_by(table.rows.columns).agg(pl.col("__place").last())["__place"]
    return table.at_rows(places.sort())


def build_scenario_folders_from_dir(
    base_dir: Path,
    scenario_names: list[str],
) -> dict[str, str]:
    """Build scenario-to-folder mapping from a directory of per-scenario parquet subdirectories.

    The returned mapping has the same format as :func:`read_scenario_folders`.
    Each scenario maps to ``str(base_dir)`` so that the existing
    ``collect_parquet_files`` / ``combine_dispatch_mappings`` helpers resolve
    the final parquet directory as ``base_dir / scenario_name`` (when called
    with ``output_subdir=""``).

    Parameters
    ----------
    base_dir : Path
        Root directory that contains one subdirectory per scenario, each
        holding ``*.parquet`` files directly.
    scenario_names : list[str]
        Scenario (alternative) names whose subdirectories should be included.

    Returns
    -------
    dict[str, str]
        ``{"scenario_name": str(base_dir), ...}`` for every requested scenario
        whose subdirectory exists under *base_dir*.
    """
    base_dir = Path(base_dir)
    scenario_folders: dict[str, str] = {}
    for name in scenario_names:
        scenario_dir = base_dir / name
        if not scenario_dir.is_dir():
            print(f"Warning: expected scenario directory {scenario_dir} does not exist – skipping")
            continue
        scenario_folders[name] = str(base_dir)
    return scenario_folders


def get_scenario_results(
    db_url: str | None = None,
    parquet_subdir: str = project_paths.PARQUET,
    scenario_folders: dict[str, str] | None = None,
    merges: RowMerges | None = None,
    left_out: dict[str, list[str]] | None = None,
) -> tuple[dict[str, str], TimeSeriesResults]:
    """Load and combine all scenario parquet files into TimeSeriesResults.

    Parameters
    ----------
    db_url : str, optional
        Database URL containing scenario information.  Ignored when
        *scenario_folders* is supplied.
    parquet_subdir : str
        Subdirectory within each scenario folder containing parquet files
    scenario_folders : dict[str, str], optional
        Pre-built scenario-name → folder-path mapping (e.g. from
        :func:`build_scenario_folders_from_dir`).  When provided the
        database is not queried.
    merges, left_out : optional
        As in :func:`combine_parquet_files`

    Returns
    -------
    tuple[dict[str, str], TimeSeriesResults]
        (scenario_folders, results) — folder mapping and combined time-series data
    """
    if scenario_folders is None:
        if db_url is None:
            raise ValueError("Either db_url or scenario_folders must be provided")
        print(f"Reading scenario information from {db_url}...")
        scenario_folders = read_scenario_folders(db_url)
    print(f"Found {len(scenario_folders)} scenarios: {list(scenario_folders.keys())}. Processing...", flush=True)

    files_by_name = collect_parquet_files(scenario_folders, parquet_subdir)
    print(f"Found {len(files_by_name)} unique result variables from parquet subdirectories")

    num_scenarios = len(scenario_folders)
    row_order: dict[str, dict[str, pl.DataFrame]] = {}
    combined_dfs = combine_parquet_files(files_by_name, num_scenarios=num_scenarios, row_order=row_order,
                                         merges=merges, left_out=left_out)

    return scenario_folders, TimeSeriesResults.from_dict(combined_dfs, scenario_rows=row_order)


