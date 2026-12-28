"""Load parquet files from scenario folders and combine into TimeSeriesResults.

Functions:
- read_scenario_folders  : read result folder→output location mapping from the Output-info DB
- collect_parquet_files  : gather parquet paths grouped by filename
- combine_parquet_files  : concat per-scenario parquets into combined DataFrames
- get_scenario_results   : top-level convenience (returns TimeSeriesResults)
- comparison_members / write_comparison_metadata : the ``_metadata.json`` of the comparison files
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

import pandas as pd
from flextool import project_paths
from flextool.update_flextool.db_handle import open_database_mapping

from flextool.lean_parquet import read_lean_parquet
from flextool.scenario_comparison.data_models import TimeSeriesResults
from flextool.process_outputs._pandas_bridge import index_labels
from flextool.scenario_comparison.plan_union import LEFT_OUT, RowMerges, common_levels, matched_levels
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
    row_order: dict[str, dict[str, pd.Index]] | None = None,
    merges: RowMerges | None = None,
    left_out: dict[str, list[str]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Combine parquet files across scenarios into dataframes.

    The parquet files are expected to have scenario information in a multi-index
    column level (highest level), so they are appended along the column axis.

    Parameters
    ----------
    files_by_name : dict
        Dictionary mapping filename to list of (scenario_name, file_path) tuples
    num_scenarios : int
        Total number of scenarios being combined (for warning about missing files)
    row_order : dict, optional
        Filled with ``{variable: {scenario: row index}}``: each scenario's own rows in
        the order of its file.  The combined row index is the union of the scenarios'
        rows in one merged order (:func:`_in_merged_order`); pass this to ``TimeSeriesResults.from_dict`` so a
        per-scenario slice keeps its own rows and order.
    merges : RowMerges, optional
        Takes the merged row orders, for the comparison's plots to reuse.
    left_out : dict, optional
        Filled with ``{variable: scenarios}``: those whose table cannot stand beside the others'
        (:func:`~flextool.scenario_comparison.plan_union.common_levels`).

    Returns
    -------
    dict
        Dictionary mapping filename (without extension) to combined dataframe
    """
    combined_dfs: dict[str, pd.DataFrame] = {}
    merges = RowMerges() if merges is None else merges

    for filename, scenario_files in files_by_name.items():
        variable_name = filename.replace('.parquet', '')

        read: dict[str, pd.DataFrame] = {}

        for scenario_name, file_path in scenario_files:
            try:
                df = read_lean_parquet(file_path)
                # Deduplicate index (can occur with overlapping solve windows)
                if df.index.duplicated().any():
                    df = df[~df.index.duplicated(keep='last')]
                # Re-tag the scenario column level to the folder identity
                # (the loop key) so two folders holding the same model
                # scenario stay distinct and all downstream slicing keys off
                # the folder name.  No-op (and byte-identical) when the
                # baked-in tag already equals the folder, e.g. the DB/CLI
                # path.  See specs/dispatch_scenario_identity_retag.md.
                if (
                    isinstance(df.columns, pd.MultiIndex)
                    and 'scenario' in df.columns.names
                ):
                    src = list(df.columns.get_level_values('scenario').unique())
                    if src != [scenario_name]:
                        df = df.rename(
                            columns={s: scenario_name for s in src},
                            level='scenario',
                        )
                elif (
                    not isinstance(df.columns, pd.MultiIndex)
                    and df.columns.name == 'scenario'
                ):
                    # Entity-less variables (e.g. period-indexed costs ``_p_``)
                    # carry a single-level column index named 'scenario'.  The
                    # MultiIndex branch above skips these, so two folders that
                    # share a baked model tag (``trade_only_shipping_4`` and
                    # ``_2`` both baked as ``trade_only_shipping``) would emit
                    # duplicate columns after the cross-scenario concat and
                    # crash the downstream ``stack``.  Re-tag here too.
                    src = list(df.columns.unique())
                    if src != [scenario_name]:
                        df = df.rename(columns={s: scenario_name for s in src})
                read[scenario_name] = df

            except Exception as e:
                print(f"Error reading {file_path} for scenario {scenario_name}: {e}")
                continue

        if read:
            levels, others = common_levels({s: (df.index.names, df.columns.names) for s, df in read.items()})
            if others:
                print(f"{variable_name}: {LEFT_OUT.format(', '.join(others))}")
                if left_out is not None:
                    left_out[variable_name] = others
            dfs_to_append = [_with_levels(df, *levels) for s, df in read.items() if s not in others]
            own_rows = {s: df.index for s, df in zip((s for s in read if s not in others), dfs_to_append)}
            combined_df = _in_merged_order(pd.concat(dfs_to_append, axis=1), dfs_to_append, variable_name, merges)
            combined_dfs[variable_name] = combined_df
            if row_order is not None:
                row_order[variable_name] = own_rows
            if num_scenarios > 0 and len(dfs_to_append) < num_scenarios:
                # A result that only some scenarios write (a feature the others do not use): normal, not a problem.
                logger.debug("Found and combined only %d out of %d possible files for variable '%s' (shape: %s)",
                             len(dfs_to_append), num_scenarios, variable_name, combined_df.shape)
        else:
            print(f"Warning: No valid data found for {filename}")

    return combined_dfs


def _with_levels(df: pd.DataFrame, row_levels: tuple, column_levels: tuple) -> pd.DataFrame:
    """*df* with the levels *row_levels* and *column_levels* (as many as its own), by :func:`matched_levels`: side by side, pandas
    drops the name of a level that the scenarios name differently, and pairs the levels by position."""
    axes = []
    for own, levels in ((df.index, row_levels), (df.columns, column_levels)):
        if tuple(own.names) != levels:
            if all(None not in names and len(set(names)) == len(names) for names in (own.names, levels)):
                match = matched_levels(own.names, levels)
                own = own.set_names([match[name] for name in own.names])
                own = own.reorder_levels(list(levels)) if own.nlevels > 1 else own
            else:           # a level without a name of its own: there is only the position
                own = own.set_names(list(levels))
        axes.append(own)
    return df.set_axis(axes[0], axis=0).set_axis(axes[1], axis=1)


def _in_merged_order(union: pd.DataFrame, pieces: list[pd.DataFrame], name: str, merges: RowMerges) -> pd.DataFrame:
    """*union* (the scenarios' tables *pieces* of the result *name* side by side) with its rows in the merged order of the
    scenarios (:meth:`~flextool.scenario_comparison.plan_union.RowMerges.merged`)."""
    if all(piece.index.equals(union.index) for piece in pieces):
        return union
    rows = merges.merged([index_labels(piece.index, "level") for piece in pieces], name)
    places = index_labels(union.index, "level").with_row_index("__place")
    return union.iloc[rows.join(places, on=rows.columns, how="left", maintain_order="left")["__place"].to_numpy()]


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
    row_order: dict[str, dict[str, pd.Index]] = {}
    combined_dfs = combine_parquet_files(files_by_name, num_scenarios=num_scenarios, row_order=row_order,
                                         merges=merges, left_out=left_out)

    return scenario_folders, TimeSeriesResults.from_dict(combined_dfs, scenario_rows=row_order)


