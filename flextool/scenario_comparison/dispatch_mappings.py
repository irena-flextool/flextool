"""Load and combine dispatch mapping parquet files across scenarios.

Exports:
    load_dispatch_mappings  — load all mapping files from one scenario folder
    combine_dispatch_mappings — combine across scenarios → DispatchMappings
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.lean_parquet import read_lean_parquet
from flextool.scenario_comparison.data_models import DispatchMappings


def load_dispatch_mappings(parquet_dir: Path) -> dict[str, pl.DataFrame]:
    """The dispatch mappings that the files of one scenario's folder *parquet_dir* hold, by their field of
    :class:`~flextool.scenario_comparison.data_models.DispatchMappings`: the members of each set, a text column per level."""
    parquet_dir = Path(parquet_dir)
    mappings: dict[str, pl.DataFrame] = {}

    # File mapping: key -> (filename, required)
    # node_inflow is excluded — it's already in combined_dfs as 'node_inflow__dt'
    # ``dispatch_groups`` lists the groups that have on-disk dispatch tables.
    # The model has two separate sets — nodeGroupIndicators (summary
    # indicators) and nodeGroupDispatch (dispatch table output) — and a
    # project may flag either independently. We use nodeGroupDispatch
    # because that's the set that gates the actual time-series files
    # the dispatch view consumes.
    file_mapping = {
        'dispatch_groups': ('nodeGroupDispatch.parquet', True),
        'group_node': ('group_node.parquet', True),
        'group_process_node': ('group_process_node.parquet', False),
        # ProcessGroup aggregation files
        'processGroup_Unit_to_group': ('nodeGroupDispatch__processGroup_Unit_to_group.parquet', False),
        'processGroup_Group_to_unit': ('nodeGroupDispatch__processGroup_Group_to_unit.parquet', False),
        'processGroup_Connection': ('nodeGroupDispatch__processGroup_Connection.parquet', False),
        # ProcessGroup member files
        'processGroup_unit_to_node_members': ('nodeGroupDispatch__processGroup__process__unit__to_node.parquet', False),
        'processGroup_node_to_unit_members': ('nodeGroupDispatch__processGroup__process__node__to_unit.parquet', False),
        'processGroup_connection_to_node_members': ('nodeGroupDispatch__processGroup__process__connection__to_node.parquet', False),
        'processGroup_node_to_connection_members': ('nodeGroupDispatch__processGroup__process__node__to_connection.parquet', False),
        # Not_in_aggregate files
        'not_in_aggregate_unit_to_node': ('nodeGroupDispatch__process__unit__to_node_Not_in_aggregate.parquet', False),
        'not_in_aggregate_node_to_unit': ('nodeGroupDispatch__process__node__to_unit_Not_in_aggregate.parquet', False),
        'not_in_aggregate_connection_to_node': ('nodeGroupDispatch__process__connection__to_node_Not_in_aggregate.parquet', False),
        'not_in_aggregate_node_to_connection': ('nodeGroupDispatch__process__node__to_connection_Not_in_aggregate.parquet', False),
        'not_in_aggregate_connection': ('nodeGroupDispatch__connection_Not_in_aggregate.parquet', False),
        # Process fully inside (for internal losses)
        'process_fully_inside': ('nodeGroupDispatch__process_fully_inside.parquet', False),
    }

    for key, (filename, required) in file_mapping.items():
        filepath = parquet_dir / filename
        if filepath.exists():
            try:
                mappings[key] = read_lean_parquet(filepath).rows
            except Exception as exc:  # a damaged file: as a missing one, the others are still used
                print(f"Error reading {filepath}: {exc}")
        elif required:
            print(f"Warning: Required file {filepath} not found")

    # nodeGroupDispatch.parquet stores its single membership column under the
    # set name 'nodeGroupDispatch'; downstream consumers expect 'group'
    # (matching group_node / group_process_node).
    if 'dispatch_groups' in mappings:
        mappings['dispatch_groups'] = mappings['dispatch_groups'].rename({'nodeGroupDispatch': 'group'}, strict=False)

    return mappings


def combine_dispatch_mappings(
    scenario_folders: dict[str, str],
    parquet_subdir: str,
) -> DispatchMappings:
    """The dispatch mappings of all scenarios, from the folders ``<folder>/<parquet_subdir>/<scenario>`` of *scenario_folders*
    (``{scenario: folder}``).

    The column ``scenario`` holds the name of the folder, not the model scenario in the file, so two folders with the same model
    scenario stay apart, as in ``combine_parquet_files``.  A set without a member in any scenario is ``None``."""
    collected: dict[str, list[pl.DataFrame]] = {}
    for scenario, folder in scenario_folders.items():
        for key, members in load_dispatch_mappings(Path(folder) / parquet_subdir / scenario).items():
            if members.height:
                collected.setdefault(key, []).append(members.with_columns(pl.lit(scenario).alias('scenario')))
    return DispatchMappings(**{key: pl.concat(frames, how="diagonal") for key, frames in collected.items()})


def data_scenario_tags(mappings: DispatchMappings) -> list[str]:
    """The scenarios (folder names) that have dispatch groups, in the order of the folders; folders without any are not among
    them."""
    groups = mappings.dispatch_groups
    return [] if groups is None else groups['scenario'].unique(maintain_order=True).to_list()
