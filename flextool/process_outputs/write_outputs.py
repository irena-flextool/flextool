import logging
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend; must precede any pyplot import
import pandas as pd
import polars as pl
import yaml
from flextool import project_paths
from flextool import run_record
from flextool.console_markers import SOLVE_SUMMARY_END as SOLVE_SUMMARY_END, SOLVE_SUMMARY_START as SOLVE_SUMMARY_START

from flextool.lean_parquet import read_lean_parquet, read_lean_parquet_solve_labels, write_lean_parquet
from flextool.process_outputs._sheet_names import excel_sheet_name
from flextool.process_outputs._excel_writer import reserved_sheet_names, write_excel_with_metadata
from flextool.safe_names import check_output_name, require_inside, require_strictly_inside, result_workbook_name
from flextool.process_outputs.solve_order import INVESTMENT_PERIOD_TABLES, period_solve_labels
from flextool.process_outputs._output_meta import (
    datapackage_resource,
    derive_column_meta,
    replay_unit_context,
    row_units,
    write_unit_context,
)
from flextool.process_outputs._unit_context import unit_context_from
from flextool.process_outputs._csv_sidecars import (
    reserved_csv_names,
    summary_solve_row,
    units_rows,
    write_datapackage,
    write_units_csv,
)
from flextool.plot_outputs.orchestrator import plot_dict_of_dataframes
from flextool.plot_outputs.color_template import resolve_plot_settings_path
from flextool.process_outputs.out_ancillary import (
    connection, connection_wards, connection_cf,
    reserves, investment_duals, inertia_results,
    slack_variables, input_sets, dc_power_flow,
    co2_duals, capacity_margin, reserve_requirement, co2_plan,
)
from flextool.process_outputs.out_capacity import (
    cohort_capacity,
    connection_capacity,
    storage_capacity,
    storage_flow_capacity,
    unit_capacity,
)
from flextool.process_outputs.out_costs import (
    generic, cost_summaries, cost_breakdown_by_entity, CO2,
)
from flextool.process_outputs.out_flowgroup import flowGroup_indicators
from flextool.process_outputs.out_market import market_results
from flextool.process_outputs.out_fees import co2_fees, constraint_fees, flowgroup_fees, profile_fees
from flextool.process_outputs.out_flows import (
    unit_outputNode, unit_inputNode,
    unit_cf_outputNode, unit_cf_inputNode,
    unit_VRE_curtailment_and_potential, unit_ramps,
    unit_online_and_startup, connection_online_and_startup, unit_startup_energy,
)
from flextool.process_outputs.out_group import (
    nodeGroup_indicators, nodeGroup_VRE_share,
    nodeGroup_total_inflow, nodeGroup_flows, nodeGroup_ramp_envelope,
)
from flextool.process_outputs.out_node import (
    node_summary, node_additional_results, node_ramp_envelope,
)
from flextool.process_outputs.out_storage import (
    hide_internal_entities,
    storage_flow,
    storage_slack,
    storage_state,
    storage_plan,
    storage_state_rp,
    storage_usage,
)
from flextool.process_outputs._solver_noise import without_negative_zero
from flextool.process_outputs.drop_levels import in_period_order
from flextool.process_outputs.process_results import post_process_results
from flextool.process_outputs.read_parameters import (
    read_parameters_multi,
    read_parameters_static,
    warn_if_run_fields_missing,
)
from flextool.process_outputs.read_sets import (
    read_sets_multi,
    read_sets_static,
)
from flextool.process_outputs.read_variables import read_variables
from flextool.process_outputs.union_realized_slice import (
    has_persisted_slices,
    union_params,
    union_sets,
)
from flextool.process_outputs.write_spinedb import write_spinedb
from flextool.sqlite_url import sqlite_url_string

from flextool.process_outputs._output_settings import (
    _parse_rename_entry as _parse_rename_entry,
    _resolve_settings,
    check_rename_names,
    resolve_output_settings as resolve_output_settings,
)
from flextool.process_outputs._solve_summary import (
    SUMMARY_TITLE as SUMMARY_TITLE,
    print_solve_summary as print_solve_summary,
    solve_summary_lines as solve_summary_lines,
    summary_solve_text,
    write_summary_csv,
)


def _csv_filename(table_name: str, rename_raw: dict, used: dict[str, str]) -> str:
    """Return the CSV file name of *table_name* and record it in *used*.

    ``used`` maps each lower-cased file name already taken in this CSV
    folder to the output that took it.  Two outputs that resolve to the
    same file name (also when they differ only by case, which collides
    on case-insensitive file systems) would silently overwrite each
    other, so a repeat raises ``ValueError`` naming both outputs and the
    ``rename`` entry to change.
    """
    display_name, _ = _parse_rename_entry(rename_raw.get(table_name, table_name))
    csv_filename = display_name + '.csv'
    key = csv_filename.lower()
    if key in used:
        raise ValueError(
            f"Outputs '{used[key]}' and '{table_name}' are both written to "
            f"'{csv_filename}'; one would overwrite the other.  Give them "
            f"distinct display names in the 'rename' section of the output "
            f"settings."
        )
    used[key] = table_name
    return csv_filename


def _replay_table(path: str) -> "pd.DataFrame | pd.Series | pd.Index":
    """A result table read back from its parquet in the shape the solve held it (the parquet writer below
    prepends a ``scenario`` level to a frame or Series and a ``scenario`` column to an Index): a Series stays a
    Series also with one row, an Index (a set such as ``nodeGroupIndicators``) is an Index again, and a frame
    loses its ``scenario`` level."""
    df = read_lean_parquet(path)
    if list(df.columns.names) == ['scenario']:
        return df.squeeze(axis='columns')
    if df.columns.nlevels == 1:
        dims = df.drop(columns='scenario')
        if dims.shape[1] == 1:
            return pd.Index(dims.iloc[:, 0], name=dims.columns[0])
        return pd.MultiIndex.from_frame(dims)
    return df.droplevel('scenario', axis=1)


def _frame_axes(df) -> tuple[list, list]:
    """Return ``(index_level_names, measure_columns)`` for a DataFrame or
    Series — the dimension + measure axes the CSV datapackage describes.

    A Series (e.g. a single-value summary row) has its ``name`` as its one
    measure column, ``'value'`` when unnamed.
    """
    index_names = list(df.index.names)
    if isinstance(df, pd.Series):
        return index_names, [df.name if df.name is not None else 'value']
    return index_names, list(df.columns)


def _provider_lookup_df(provider, parent: str, stem: str):
    """Return the polars frame for ``<parent>/<stem>`` from *provider*,
    or ``None`` when the Provider doesn't carry it.

    Provider key convention matches the emit_* writers' ``_emit(...)``
    callsites — ``"<parent>/<basename-without-csv>"`` (see
    :mod:`flextool.engine.preprocess._provider_io`).  The cascade keeps
    these frames in memory only (no on-disk fallback), so a ``None``
    *provider* yields ``None`` for every key.
    """
    if provider is None:
        return None
    name = f"{parent}/{stem}" if parent else stem
    if provider.has(name):
        return provider.get(name)
    return None


def _backfill_group_indicator_sets(s, output_dir, *, provider=None):
    """Populate ``nodeGroupDispatch`` / ``*Indicators`` from cascade outputs.

    These three sets are derived from per-group user parameters
    (``output_nodeGroup_dispatch`` / ``output_nodeGroup_indicators`` /
    ``output_flowGroup_indicators``).  No FlexData field carries them
    today; ``read_sets`` therefore hardcodes them empty.  Without this
    backfill, every ``nodeGroup_flows`` / ``flowGroup_indicators`` writer
    short-circuits to "empty" and the group_flows__dt / group_flows__d /
    flowGroup CSVs go missing.

    Also backfills ``s.group_process_node`` — the flowGroup membership
    MultiIndex consumed by ``out_flowgroup.flowGroup_indicators`` — from the
    Provider key ``input/flowGroup__process__node``.  ``read_sets`` leaves it
    empty (no FlexData field carries it), so without this backfill the
    flowGroup indicators sum nothing and emit all-zero rows in production.

    Also backfills the 12 ``nodeGroupDispatch__*`` arc-union MultiIndex
    sets emitted by ``flextool/engine/preprocess/emit/_arc_unions/_node_group_dispatch.py``.
    Without these, ``calc_group_flows`` finds zero rows for the unit /
    connection aggregator joins, and ``out_group.nodeGroup_flows`` emits
    only the slack/inflow/loss column families — group_flows__dt loses
    its ``from_unitGroup`` / ``from_unit`` / ``from_connectionGroup`` /
    ``to_connectionGroup`` / per-connection ``internal_losses`` columns.

    Provider-only: reads come from the per-sub-solve
    ``FlexDataProvider`` keyed under ``"input/<basename>"`` /
    ``"solve_data/<basename>"`` — the writer→emitter refactor no longer
    flushes these to disk on the default cascade path, so there is no
    on-disk fallback (matching the B6 ``_arc_unions`` precedent).

    ``provider`` contract (STRICT): on an in-memory output path a
    Provider MUST exist.  This function is only reached on the in-memory
    read path (the disk/parquet re-plot path short-circuits earlier), so
    a ``None`` *provider* is a wiring bug — it would silently drop the
    group-flow output families (``from_unitGroup`` /
    ``from_connectionGroup`` / ``from_unit`` / ``to_connectionGroup``)
    from ``group_flows__dt.csv``.  We therefore RAISE rather than warn-
    and-continue.

    Emptiness is legitimate, but it must be *stated* by a Provider that
    yields nothing for the group keys, NOT by a missing Provider.  An
    in-memory caller with no groups must pass an explicit empty
    ``FlexDataProvider`` — the keyed frames are then absent → the sets
    stay empty without any error, which is the correct tolerant
    behaviour for a genuinely group-less model.
    """
    if provider is None:
        raise ValueError(
            "_backfill_group_indicator_sets: no flex_data_provider was "
            "wired through write_outputs on an in-memory output path.  On "
            "an in-memory path a Provider is REQUIRED: empty group sets "
            "must be stated by an (empty) FlexDataProvider, not by a "
            "missing one.  Production callers must forward "
            "last_step.flex_data_provider; an in-memory run with no groups "
            "must pass an explicit empty FlexDataProvider()."
        )
    for attr, fname in (
        ('nodeGroupDispatch', 'nodeGroupDispatch.csv'),
        ('nodeGroupIndicators', 'nodeGroupIndicators.csv'),
        ('flowGroupIndicators', 'flowGroupIndicators.csv'),
        ('flowAggregator', 'flowAggregator.csv'),
    ):
        stem = fname[:-4]
        df_pl = _provider_lookup_df(provider, "input", stem)
        if df_pl is None:
            continue
        if df_pl.is_empty() or df_pl.width == 0:
            continue
        col0 = df_pl.columns[0]
        vals = df_pl.select(col0).to_series().drop_nulls().to_list()
        if not vals:
            continue
        setattr(s, attr, pd.Index(vals, name='group'))

    # --- flowGroup membership (group_process_node) ---------------------------
    # ``read_sets`` hardcodes ``s.group_process_node`` empty (no FlexData
    # field carries it), so without this backfill ``out_flowgroup`` sums
    # nothing and emits all-zero rows.  Source = the cascade Provider key
    # ``input/flowGroup__process__node`` (3 cols: flowGroup, process, node).
    # ``solve_data/group_process_node`` is ABSENT on the cascade path.  A
    # missing key yields ``None`` here → the set stays empty, which is the
    # correct tolerant behaviour for a group-less model.
    gpn_pl = _provider_lookup_df(provider, "input", "flowGroup__process__node")
    if gpn_pl is not None and not gpn_pl.is_empty() and gpn_pl.width >= 3:
        gpn = gpn_pl.to_pandas()
        gpn.columns = ['group', 'process', 'node']
        s.group_process_node = pd.MultiIndex.from_frame(
            gpn[['group', 'process', 'node']], names=['group', 'process', 'node'])

    # --- 12 nodeGroupDispatch__* arc-union sets (from solve_data/) -----------
    # Each entry: (attr-on-s, filename, csv→multi-index column map).
    # The column map is ``[(csv_col, level_name), ...]`` — same CSV column may
    # appear under multiple level names (e.g. ``unit`` populates both
    # ``process`` and ``unit`` in the unit-aggregator sets where process==unit).
    dispatch_specs = (
        # 4-col / 2-col Not-in-aggregate sets — CSV columns map 1:1 to levels.
        ('nodeGroupDispatch__process_fully_inside',
         'nodeGroupDispatch__process_fully_inside.csv',
         (('group', 'group'), ('process', 'process'))),
        ('nodeGroupDispatch__process__unit__to_node_Not_in_aggregate',
         'nodeGroupDispatch__process__unit__to_node_Not_in_aggregate.csv',
         (('group', 'group'), ('process', 'process'),
          ('unit', 'unit'), ('node', 'node'))),
        ('nodeGroupDispatch__process__node__to_unit_Not_in_aggregate',
         'nodeGroupDispatch__process__node__to_unit_Not_in_aggregate.csv',
         (('group', 'group'), ('process', 'process'),
          ('node', 'node'), ('unit', 'unit'))),
        ('nodeGroupDispatch__process__connection__to_node_Not_in_aggregate',
         'nodeGroupDispatch__process__connection__to_node_Not_in_aggregate.csv',
         (('group', 'group'), ('process', 'process'),
          ('connection', 'connection'), ('node', 'node'))),
        ('nodeGroupDispatch__process__node__to_connection_Not_in_aggregate',
         'nodeGroupDispatch__process__node__to_connection_Not_in_aggregate.csv',
         (('group', 'group'), ('process', 'process'),
          ('node', 'node'), ('connection', 'connection'))),
        ('nodeGroupDispatch__connection_Not_in_aggregate',
         'nodeGroupDispatch__connection_Not_in_aggregate.csv',
         (('group', 'group'), ('connection', 'connection'))),
        # Unit aggregator sets: CSV stores (group, group_aggregate, unit,
        # source, sink); a unit's process name equals its unit name, and the
        # node is the sink for to-node side / source for to-unit side.
        ('nodeGroupDispatch__processGroup__process__unit__to_node',
         'nodeGroupDispatch__group_aggregate__process__unit__to_node.csv',
         (('group', 'group'), ('group_aggregate', 'group_aggregate'),
          ('unit', 'process'), ('unit', 'unit'), ('sink', 'node'))),
        ('nodeGroupDispatch__processGroup__process__node__to_unit',
         'nodeGroupDispatch__group_aggregate__process__node__to_unit.csv',
         (('group', 'group'), ('group_aggregate', 'group_aggregate'),
          ('unit', 'process'), ('source', 'node'), ('unit', 'unit'))),
        # Connection aggregator sets: CSV stores (group, group_aggregate,
        # connection, source, sink); process==connection, node side depends.
        ('nodeGroupDispatch__processGroup__process__connection__to_node',
         'nodeGroupDispatch__group_aggregate__process__connection__to_node.csv',
         (('group', 'group'), ('group_aggregate', 'group_aggregate'),
          ('connection', 'process'), ('connection', 'connection'),
          ('sink', 'node'))),
        ('nodeGroupDispatch__processGroup__process__node__to_connection',
         'nodeGroupDispatch__group_aggregate__process__node__to_connection.csv',
         (('group', 'group'), ('group_aggregate', 'group_aggregate'),
          ('connection', 'process'), ('source', 'node'),
          ('connection', 'connection'))),
        # 2-col projection sets — (group, group_aggregate).
        ('nodeGroupDispatch__processGroup_Unit_to_group',
         'nodeGroupDispatch__group_aggregate_Unit_to_group.csv',
         (('group', 'group'), ('group_aggregate', 'group_aggregate'))),
        ('nodeGroupDispatch__processGroup_Group_to_unit',
         'nodeGroupDispatch__group_aggregate_Group_to_unit.csv',
         (('group', 'group'), ('group_aggregate', 'group_aggregate'))),
        ('nodeGroupDispatch__processGroup_Connection',
         'nodeGroupDispatch__group_aggregate_Connection.csv',
         (('group', 'group'), ('group_aggregate', 'group_aggregate'))),
    )
    for attr, fname, col_map in dispatch_specs:
        stem = fname[:-4]
        df_pl = _provider_lookup_df(provider, "solve_data", stem)
        if df_pl is None or df_pl.is_empty():
            continue
        df = df_pl.to_pandas()
        # Skip if frame is missing any required source column.
        csv_cols = [c for c, _ in col_map]
        if not all(c in df.columns for c in csv_cols):
            continue
        level_names = [lvl for _, lvl in col_map]
        arrays = [df[c].tolist() for c, _ in col_map]
        mi = pd.MultiIndex.from_arrays(arrays, names=level_names)
        setattr(s, attr, mi)


def _group_entity_invest(provider) -> pd.DataFrame:
    """``{(g, e) in group_entity : g in group_invest}`` — the GMPL definition (``flextool.mod``
    l.5194-5198), read from the sub-solve's :class:`FlexDataProvider` snapshot.

    Item 163 addendum: nothing in the polars cascade writes ``input/group_entity_invest.csv`` (only
    the retired GMPL model did, on the first solve), so a fresh run's copy of that file was always
    absent and the group invest cap/floor duals were never spread to their member entities. The
    Provider keys ``solve_data/group_entity`` (``group, entity``) and ``solve_data/group_invest``
    (``group``) are the in-memory equivalents the cascade already builds every run. An absent key on
    either side gives an empty ``(group, entity)`` frame.
    """
    empty = pd.DataFrame(columns=["group", "entity"])
    ge = _provider_lookup_df(provider, "solve_data", "group_entity")
    if ge is None or ge.is_empty() or ge.width < 2:
        return empty
    gi = _provider_lookup_df(provider, "solve_data", "group_invest")
    if gi is None or gi.is_empty() or gi.width < 1:
        return empty
    ge = ge.rename({ge.columns[0]: "group", ge.columns[1]: "entity"}).with_columns(
        pl.col("group").cast(pl.Utf8), pl.col("entity").cast(pl.Utf8),
    )
    gi = gi.rename({gi.columns[0]: "group"}).with_columns(pl.col("group").cast(pl.Utf8))
    joined = ge.join(gi.select("group"), on="group", how="semi")
    if joined.is_empty():
        return empty
    return joined.select(["group", "entity"]).to_pandas()


def _rp_block_first(flex_data, solve_steps) -> "pd.MultiIndex | None":
    """``(period, time)`` of the representative-block starts of the solves at hand (``None`` when unknown)."""
    frames = [fd.rp_block_first for fd in ([st[1] for st in solve_steps] if solve_steps else [flex_data])
              if fd is not None and getattr(fd, "rp_block_first", None) is not None]
    if not frames:
        return None
    rows = pl.concat([f.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)) for f in frames]).unique()
    return pd.MultiIndex.from_arrays([rows["d"].to_list(), rows["t"].to_list()], names=["period", "time"])


def _read_outputs(
    output_dir,
    *,
    flex_data=None,
    solution=None,
    solve_name=None,
    solve_steps=None,
    flex_data_provider=None,
    dispatch_required=True,
):
    """Read solver output files and return (par, s, v).

    ``flex_data`` + ``solution`` are required for the in-memory
    parameter / set reading.  Variables (parquets) are read from
    ``output_raw/`` where the polars-LP write path emits them.

    ``solve_steps`` (multi-solve): an ordered list of
    ``(solve_name, FlexData)`` pairs covering every sub-solve (roll)
    of the orchestration cascade.  When supplied, ``par`` / ``s`` are
    built as the union over every sub-solve's dt axis — matching the
    ``solve``-axis union ``v`` carries from per-sub-solve parquet
    aggregation.  Falls back to the single-``flex_data`` path when
    not supplied (single-solve scenarios).
    """
    # Multi-solve output union (stage 3) — when the per-roll realized
    # param/set slices have been persisted to ``output_dir`` (the
    # ``keep_solutions=False`` memory-flat normal flow,
    # ``persist_realized_slice``), assemble ``par`` / ``s`` by unioning
    # those parquets instead of holding every roll's flex_data/solution
    # in memory.  This is byte-equivalent to the in-memory
    # ``read_parameters_multi`` / ``read_sets_multi`` oracle (the persisted
    # slices are already realized-filtered + post-hack), but works on the
    # default flow where prior steps' flex_data/solution are nulled — so
    # it replaces the broken single-flex_data last-roll fallback.  The
    # last step's ``flex_data`` / ``solution`` supply the static
    # (solve-invariant) attrs + the per-attr shape template.
    # A CSV-dump reload carries no run-level fields of the reported costs: say so (once per output write).
    warn_if_run_fields_missing([st[1] for st in solve_steps] if solve_steps is not None else [flex_data])
    if (
        solve_steps is None
        and flex_data is not None
        and solution is not None
        and has_persisted_slices(output_dir)
    ):
        last_par = read_parameters_static(
            flex_data, solution, solve_name=solve_name or "solve"
        )
        last_s = read_sets_static(
            flex_data, solution, solve_name=solve_name or "solve"
        )
        p = union_params(last_par, output_dir)
        s = union_sets(last_s, output_dir)
        _backfill_group_indicator_sets(s, output_dir, provider=flex_data_provider)
        v = read_variables(output_dir, group_entity_invest=_group_entity_invest(flex_data_provider),
                       dispatch_required=dispatch_required)
        return p, s, v
    if solve_steps is not None:
        if solution is None:
            raise ValueError(
                "_read_outputs requires solution alongside solve_steps."
            )
        p = read_parameters_multi(solve_steps, solution)
        s = read_sets_multi(solve_steps, solution)
        _backfill_group_indicator_sets(s, output_dir, provider=flex_data_provider)
        v = read_variables(output_dir, group_entity_invest=_group_entity_invest(flex_data_provider),
                       dispatch_required=dispatch_required)
        return p, s, v
    if flex_data is None or solution is None:
        raise ValueError(
            "_read_outputs requires flex_data and solution; "
            "the CSV-based read_parameters / read_sets path is gone."
        )
    p = read_parameters_static(flex_data, solution, solve_name=solve_name or "solve")
    s = read_sets_static(flex_data, solution, solve_name=solve_name or "solve")
    _backfill_group_indicator_sets(s, output_dir, provider=flex_data_provider)
    v = read_variables(output_dir, group_entity_invest=_group_entity_invest(flex_data_provider),
                       dispatch_required=dispatch_required)
    return p, s, v


def log_time(log_string, start, timing_recorder=None):
    """Print and record one ``write_outputs`` sub-phase.

    Feeds the ``TimingRecorder`` when supplied.  The ``print(...)`` line
    is kept for human-readable stdout — that's the file most operators
    eyeball.
    """
    elapsed = time.perf_counter() - start
    print(f"---{log_string}: {elapsed:.4f} seconds")
    if timing_recorder is not None:
        timing_recorder.record(
            'write_outputs',
            subphase=log_string,
            seconds=elapsed,
            t_start=start,
        )
    return time.perf_counter()


def print_namespace_structure(namespaces, output_file):
    """Write the structure of each ``(name, namespace)`` of *namespaces* (its frames, series and indexes: type, shape,
    index, a few columns or values, dtypes) to *output_file* (the ``debug`` dump of :func:`write_outputs`)."""
    import pandas as pd

    def format_list(items, max_n=3):
        items_list = list(items)
        if len(items_list) <= max_n:
            return items_list
        return items_list[:max_n] + [f'... ({len(items_list)} total)']

    with open(output_file, 'w', encoding='utf-8') as f:
        for name, namespace in namespaces:
            for attr_name in dir(namespace):
                if attr_name.startswith('_'):
                    continue
                obj = getattr(namespace, attr_name)
                print(f"\n{name}.{attr_name}", file=f)
                if isinstance(obj, pd.DataFrame):
                    print("Type: DataFrame", file=f)
                    print(f"Shape: {obj.shape}", file=f)
                    print(f"Index: {obj.index.names if hasattr(obj.index, 'names') else 'default'}", file=f)
                    print(f"Columns: {format_list(obj.columns)}", file=f)
                    print(f"Dtypes:\n{obj.dtypes}", file=f)
                elif isinstance(obj, pd.Series):
                    print("Type: Series", file=f)
                    print(f"Shape: {obj.shape}", file=f)
                    print(f"Index: {obj.index.name or 'default'}", file=f)
                    print(f"Dtype: {obj.dtype}", file=f)
                elif isinstance(obj, pd.Index):
                    print("Type: Index", file=f)
                    print(f"Name: {obj.name}", file=f)
                    print(f"Values: {format_list(obj)}", file=f)
                    print(f"Dtype: {obj.dtype}", file=f)


# List of all output functions
ALL_OUTPUTS = [
    input_sets,
    generic,
    cost_summaries,
    cost_breakdown_by_entity,
    reserves,
    unit_online_and_startup,
    connection_online_and_startup,
    unit_startup_energy,
    node_summary,
    node_additional_results,
    storage_state,
    storage_state_rp,
    storage_plan,
    storage_flow,
    storage_slack,
    investment_duals,
    inertia_results,
    slack_variables,
    capacity_margin,
    reserve_requirement,
    constraint_fees,
    flowgroup_fees,
    co2_fees,
    profile_fees,
    unit_capacity,
    connection_capacity,
    storage_capacity,
    storage_flow_capacity,
    cohort_capacity,
    nodeGroup_indicators,
    nodeGroup_VRE_share,
    flowGroup_indicators,
    CO2,
    co2_duals,
    co2_plan,
    market_results,
    nodeGroup_flows,
    unit_outputNode,
    unit_inputNode,
    connection,
    connection_wards,
    nodeGroup_total_inflow,
    connection_cf,
    unit_cf_outputNode,
    unit_cf_inputNode,
    unit_VRE_curtailment_and_potential,
    unit_ramps,
    node_ramp_envelope,
    nodeGroup_ramp_envelope,
    storage_usage,
    dc_power_flow,
]

#: The output functions of a run without any dispatch (its only solve is a Benders solve whose final solve is off
#: or failed): the investments, capacities, their costs and the input sets; every other table needs a dispatch.
INVESTMENT_ONLY_OUTPUTS = [
    input_sets,
    generic,
    cost_summaries,
    cost_breakdown_by_entity,
    unit_capacity,
    connection_capacity,
    storage_capacity,
    storage_flow_capacity,
    cohort_capacity,
]


def _is_run_record_file(filename: str) -> bool:
    """``_run_status.json``, ``_run.log`` or a status temp file: kept when a parquet folder is emptied."""
    return filename in run_record.RUN_RECORD_FILES or (
        filename.startswith(run_record.STATUS_TMP_PREFIX) and filename.endswith(run_record.STATUS_TMP_SUFFIX)
    )


def _note_parquet(parquet_dir: str, *, written: bool) -> None:
    """Tell the run record that the parquet files of *parquet_dir* are being replaced (*written* false: the
    folder was just emptied) or are complete (*written* true).

    During an engine run the active recorder takes it.  Without one (``flextool-write-outputs`` rewriting the
    outputs of an earlier run) an existing ``_run_status.json`` gets ``outputs.parquet_state = partial`` while
    the files are rewritten, then ``written`` with ``outputs.by = write_outputs``, this FlexTool's
    ``results_format`` and a new ``written_at`` (so a
    comparison built from the old files, or during the rewrite, is not taken as this folder's results).  A run
    whose recorder stopped (another run took the folder over) leaves the file alone: it is the other run's record.
    """
    rec = run_record.active()
    if rec.is_recording:
        if written:
            rec.outputs_written()
        else:
            rec.outputs_cleared()
        return
    if rec.stopped:
        return
    status = run_record.read_status_file(parquet_dir)
    if status is None:
        return
    outputs = dict(status.get("outputs") or {})
    if written:
        outputs.update(parquet_state="written", by="write_outputs", written_at=run_record.now_iso(),
                       previous=None, reason=None, results_format=run_record.RESULTS_FORMAT)
    else:
        outputs.update(parquet_state="partial", previous=None, reason=None)
    status["outputs"] = outputs
    try:
        run_record.write_status_atomic(parquet_dir, status)
    except OSError as exc:
        logging.warning("Could not update the run record in %s: %s", parquet_dir, exc)


def _note_parquet_written(parquet_dir: str) -> None:
    """:func:`_note_parquet` for complete parquet files."""
    _note_parquet(parquet_dir, written=True)


def write_outputs(scenario_name, output_config_path=None, active_configs=None, output_funcs=None, output_location=None, subdir=None, read_parquet_dir=False, write_methods=None, plot_rows=None, debug=False, single_result=None, settings_db_url=None, fallback_output_location=None, plot_file_format=None, raw_output_dir=None, only_first_file=False, write_plot_data=False, timing_recorder=None, flex_data=None, solution=None, solve_name=None, solve_steps=None, flex_data_provider=None, results_db_url=None, settings_warnings=True, last_solve_investment_only=False):
    """
    Write FlexTool outputs to various formats.

    Args:
        scenario_name: Name of the scenario
        output_config_path: Path to YAML configuration file defining outputs
        active_configs: output_config yaml can contain multiple plot configurations for same data, choose which ones to use. Defaults to 'default' only.
        output_funcs: list of functions to run, or None for ALL_OUTPUTS
        subdir: Subdirectory for outputs
        read_parquet_dir: Directory to read existing parquet files from
        write_methods: List of output methods ('plot', 'parquet', 'excel', 'csv')
        plot_rows: Tuple of first and last row to plot in a time series plots. Default is (0, 167).
        debug: Enable debug output
        single_result: Tuple of (key, csv_name, plot_name, plot_type, subplots_per_row, legend_position)
                       for processing a single result. Overrides config file.
        settings_db_url: URL of the settings database (optional, fills in unset params)
        fallback_output_location: Used as output_location if not set by caller or settings DB
        raw_output_dir: Path to the directory containing solver raw output CSV files
            (default: 'output_raw' relative to CWD)
        flex_data: FlexData (polars input bundle) — required for the
            in-memory parameter / set reading.  Pass-through from the
            orchestration step's last solve.
        solution: polar_high.Solution — required; used by the in-memory
            read_parameters for entity_all_capacity (and friends)
            derivation.
        solve_name: complete solve identifier (e.g. ``"y2020_2day_dispatch"``)
            used as the leading ``solve`` index level on the wide-format
            params / sets.  Defaults to ``scenario_name``.
        solve_steps: optional ordered list of ``(solve_name, FlexData)``
            pairs covering every sub-solve (roll) of the orchestration
            cascade.  Multi-solve / rolling scenarios MUST supply this
            so ``par`` and ``s`` are unioned across every sub-solve's
            dt axis — otherwise they would only carry the last roll's
            (d, t) rows while ``v`` carries the union from per-sub-
            solve parquet aggregation, and pandas joins/muls would
            mismatch.  Single-solve scenarios can ignore.
        flex_data_provider: optional per-sub-solve
            :class:`flextool.engine.preprocess._flex_data_provider.FlexDataProvider`
            from the orchestration step (typically ``last_step.flex_data_provider``).
            Used by :func:`_backfill_group_indicator_sets` to read the
            ``input/nodeGroup*`` + ``solve_data/nodeGroupDispatch__*``
            frames in-memory — the writer→emitter refactor no longer
            flushes these to disk on the default cascade path, so
            without a Provider here the ``group_flows__dt.csv`` /
            ``flowGroup__*.csv`` outputs would silently disappear.
        results_db_url: optional target SpineDB URL for the ``spinedb``
            write-method.  When omitted, defaults to a ``results.sqlite``
            file next to the other outputs (``output_location``).  Ignored
            unless ``'spinedb'`` is in ``write_methods``.  The ``spinedb``
            write-method runs on BOTH paths and ``output-spinedb`` from the
            settings DB is honored on both: on the native solve path it uses
            the live ``s`` / ``par`` namespaces, while on the
            ``read_parquet_dir`` REPLAY path it rebuilds the ``s`` shim from
            the processed parquet (``build_replay_s``, with ``par=None`` —
            the two discount/inflation params are dropped on the replay path).
        settings_warnings: False when the caller already resolved the settings
            (``resolve_output_settings``) and showed their warnings, so they
            are not shown twice.

    Returns the text of ``summary_solve.csv`` (:func:`summary_solve_text`; built whatever the write methods),
    or ``None`` on the ``read_parquet_dir`` replay path or when it could not be built.
    """
    # The scenario name and the subdir become folder and file names: refuse one that is not a plain folder name
    # (UnsafeNameError) before anything is written or cleaned up.
    check_output_name(scenario_name, "scenario name")
    if subdir:
        check_output_name(subdir, "output folder name")
    write_methods, output_config_path, active_configs, plot_rows, output_location, plot_file_format, results_db_url = _resolve_settings(
        write_methods, output_config_path, active_configs, plot_rows,
        output_location, plot_file_format, settings_db_url, fallback_output_location,
        results_db_url, logging.warning if settings_warnings else (lambda *_args: None),
    )

    logging.debug(
        f"Resolved output settings: write_methods={write_methods}, "
        f"output_config_path={output_config_path}, active_configs={active_configs}, "
        f"plot_rows={plot_rows}, output_location={output_location}"
    )

    warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)
    start = time.perf_counter()

    # Load output configuration from YAML or create from single_result
    if single_result:
        # Parse single_result tuple
        key, csv_name, plot_name, plot_type, subplots_per_row, legend_position = single_result

        # Convert string "null" to None
        def parse_value(val):
            if val == "null" or val == "None":
                return None
            # Try to convert to int if it's a numeric string
            try:
                return int(val)
            except (ValueError, TypeError):
                return val

        csv_name = parse_value(csv_name)
        plot_name = parse_value(plot_name)
        plot_type = parse_value(plot_type)
        subplots_per_row = parse_value(subplots_per_row)
        legend_position = parse_value(legend_position)

        # Create single-entry settings dict
        settings = {
            "plots": {
                key: [plot_name, plot_type, subplots_per_row, legend_position]
            },
            "rename": {
                key: csv_name
            }
        }
    else:
        # Load output configuration from YAML
        with open(output_config_path, 'r', encoding='utf-8') as f:
            settings = yaml.safe_load(f)
    # The display names become CSV file names and Excel sheet names: refuse one that cannot before anything is written.
    if 'csv' in write_methods or 'excel' in write_methods:
        check_rename_names(settings.get('rename'), None if single_result else output_config_path)

    parquet_root = str(project_paths.parquet_dir(output_location))
    csv_root = str(project_paths.csv_dir(output_location))
    if subdir:
        parquet_dir = os.path.join(parquet_root, subdir)
        csv_dir = os.path.join(csv_root, subdir)
        plot_dir = os.path.join(project_paths.plots_dir(output_location), subdir)
    else:
        parquet_dir = parquet_root
        csv_dir = csv_root
        plot_dir = str(project_paths.plots_dir(output_location))

    # Read and process data
    start = log_time("Read configuration files", start, timing_recorder)

    # The text of summary_solve.csv, built from the raw outputs (None on the parquet replay path); returned, so the
    # run can print it at its end whatever the write methods.
    summary_text = None
    # If results already exist as parquet files, read them
    if read_parquet_dir:
        # Results of an earlier FlexTool are not read (its tables differ): EarlierResultsError.  Those of a later
        # one are read as far as they can be, after a warning naming both versions.
        later = run_record.check_results_format(parquet_dir)
        if later is not None:
            logging.warning("%s", later)
        from flextool.plot_outputs.format_helpers import TIMELINE_BREAKS_FILE, load_timeline_breaks
        break_index = load_timeline_breaks(parquet_dir)
        results = {}
        # {period: solve} of the realized investments, from the investment tables' footers (#210).
        replay_invest_labels: dict[str, str] = {}
        for filename in os.listdir(parquet_dir):
            if filename.endswith('.parquet') and filename != TIMELINE_BREAKS_FILE:
                key = filename[:-8]  # Remove '.parquet' extension
                filepath = os.path.join(parquet_dir, filename)
                results[key] = _replay_table(filepath)
                if key in INVESTMENT_PERIOD_TABLES:
                    replay_invest_labels.update(read_lean_parquet_solve_labels(filepath))
        # The units the run that wrote the parquets resolved: each table's footer first, then the node units of
        # its _unit_context.json (none: every node is MWh) for what the footers do not hold.
        unit_ctx = replay_unit_context(parquet_dir)
        start = log_time("Read parquet files", start, timing_recorder)

    # Read original raw outputs from FlexTool
    else:
        par, s, v = _read_outputs(
            raw_output_dir or 'output_raw',
            flex_data=flex_data,
            solution=solution,
            solve_name=solve_name or scenario_name,
            solve_steps=solve_steps,
            flex_data_provider=flex_data_provider,
            dispatch_required=not last_solve_investment_only,
        )
        start = log_time("Read flextool outputs", start, timing_recorder)
        # The periods of Benders solves without their final solve result (their markers).  No solve of the run has
        # a dispatch and such a Benders solve gave the results: only the tables of INVESTMENT_ONLY_OUTPUTS.
        from flextool.process_outputs._no_dispatch_periods import read_benders_periods
        benders_periods = read_benders_periods(raw_output_dir or 'output_raw')
        no_dispatch = bool(benders_periods) and len(s.dt_realize_dispatch) == 0
        if no_dispatch:
            output_funcs = output_funcs or INVESTMENT_ONLY_OUTPUTS
        # The node units and the nodes each result column carries; empty when every node is MWh.  Every
        # renderer of this call gets it in memory; only replays read it from _unit_context.json.
        unit_ctx = unit_context_from(s, par, flex_data_provider)

        # The steps and periods of solves that left a feature out (reduce_*_detail_method), from the solve-keyed
        # sets before post-processing drops the solve level: their cells of that feature stay empty.
        from flextool.process_outputs.reduced_cells import read_reduced_markers, reduced_cells_of
        s.reduced_cells = reduced_cells_of(s, read_reduced_markers(raw_output_dir or 'output_raw'))

        # Pre-process results to be closer to what needed for output writing
        r = post_process_results(par, s, v)
        # W5: input burnt above the part-load curve of a multi-line piecewise_linear unit (realized steps).
        from flextool.process_outputs.calc_piecewise import warn_piecewise_excess
        warn_piecewise_excess(par, s, unit_ctx.node_units)
        start = log_time("Post-processed outputs", start, timing_recorder)
        try:
            summary_text = summary_solve_text(par, s, v, r, investment_only=no_dispatch)
        except Exception as exc:  # noqa: BLE001 - the console summary must not fail a run that writes no CSV
            logging.warning("The solve summary could not be built: %s", exc)

        # The realized steps at which a time-series plot starts a new line (gaps in the timeline,
        # representative-block starts, periods that do not continue the previous one).
        from flextool.process_outputs._timeline_breaks import timeline_breaks
        break_index = timeline_breaks(
            s.dt_realize_dispatch, s.ramp_link,
            block_first=_rp_block_first(flex_data, solve_steps), scenario=scenario_name)

        # Call the final processing functions for each category of outputs
        # and make a dict of dataframes to hold final results
        output_funcs = output_funcs or ALL_OUTPUTS

        all_results = {}
        investment_tables: set[str] = set()
        for func in output_funcs:
            func_results = func(par, s, v, r, debug)
            if not func_results:
                continue

            # Handle both single result (wrapped in list) and multiple results
            if not isinstance(func_results, list):
                func_results = [func_results]

            for result_df, table_name in func_results:
                # Use excel_sheet as the key to allow multiple outputs per function.  Period rows in the run's
                # order, not by name (``p5`` before ``p10``); a zero is written without a sign.
                all_results[table_name] = without_negative_zero(in_period_order(result_df, s))
                if func in INVESTMENT_ONLY_OUTPUTS:
                    investment_tables.add(table_name)

        # The periods of a Benders solve without its final solve result have no dispatch rows (and without any
        # dispatch no operation and penalty cost categories); a run without a dispatch period writes no dispatch
        # table that has no row.
        from flextool.process_outputs._no_dispatch_periods import apply_no_dispatch_periods
        operational = set(getattr(all_results.get("costs_dt_p"), "columns", ())) | {"capacity margin penalty"}
        all_results = apply_no_dispatch_periods(all_results, s, benders_periods,
                                                investment_tables=investment_tables, operational=operational)
        from flextool.process_outputs.reduced_cells import mask_reduced_cells
        mask_reduced_cells(all_results, s.reduced_cells)
        hide_internal_entities(all_results, s)
        results = all_results
        start = log_time("Formatted for output", start, timing_recorder)

    # Write to parquet
    if 'parquet' in write_methods and not read_parquet_dir:
        os.makedirs(parquet_dir, exist_ok=True)
        if not os.path.exists(parquet_dir):
            os.makedirs(parquet_dir)

        # Empty the scenario's parquet dir before writing so retired/renamed
        # outputs don't linger (a stale file would be re-read by the
        # scenario-comparison combine and trip the "not registered in
        # TimeSeriesResults" warning).  Done here — as late as possible, after
        # the solve and post-processing have produced ``results`` — so a
        # failed solve/post-process leaves the previous run's outputs intact.
        # Removes top-level files only; the ``plot_plans/`` subdir and the
        # regenerated ``_dispatch_metadata.json`` are rewritten later in this
        # same call.  Mirrors the csv-dir cleanup below, including the
        # single-result guard (partial runs must not wipe sibling outputs).
        # The run record (``_run_status.json``, ``_run.log``) stays.
        if not single_result:
            _note_parquet(parquet_dir, written=False)
            # Only ever the scenario's own folder under output_parquet/ (without a subdir, an API call, the
            # folder itself on purpose).
            (require_strictly_inside if subdir else require_inside)(
                parquet_dir, parquet_root)
            for filename in os.listdir(parquet_dir):
                if _is_run_record_file(filename):
                    continue
                file_path = os.path.join(parquet_dir, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)

        for name, df in results.items():
            col_meta = None
            table_row_units = None
            if isinstance(df, (pd.MultiIndex, pd.Index)):
                df = df.to_frame(index=False)
                df.insert(0, 'scenario', scenario_name)
            else:
                # Derive per-column unit/semantics from the leaf columns
                # (before the scenario level is prepended) so the keys match
                # the logical column names, not arrow's flattened tuples.
                # Series-valued outputs have no columns — skip them for now.
                if isinstance(df, pd.DataFrame):
                    derived = derive_column_meta(name, df.columns, ctx=unit_ctx, rows=df.index)
                    if derived:
                        col_meta = {k: v.as_dict() for k, v in derived.items()}
                    table_row_units = row_units(name, df.index, df.columns, unit_ctx)
                df = pd.concat({scenario_name: df}, axis=1, names=['scenario'])
            # An investment table's solve label is not in its frame: keep it in the footer for a replay (#210).
            invest_labels = (period_solve_labels(None, getattr(s, 'solve_invest_period', None), table=name)
                             if name in INVESTMENT_PERIOD_TABLES else None)
            write_lean_parquet(df, f'{parquet_dir}/{name}.parquet',
                               column_metadata=col_meta, solve_labels=invest_labels,
                               row_units=table_row_units)

        # The plot break steps, written also when empty so a parquet replay knows there are none.
        from flextool.plot_outputs.format_helpers import write_timeline_breaks
        write_timeline_breaks(parquet_dir, break_index)

        start = log_time("Wrote to parquet", start, timing_recorder)
        if not single_result:
            _note_parquet_written(parquet_dir)

    # The node units beside the parquets: written with the parquets when some node is not MWh, deleted
    # otherwise, on every non-replay call (also a single-result one).  A call that writes no parquets deletes
    # the file, so the units of this run never sit beside an earlier run's parquets (their footers hold theirs).
    if not read_parquet_dir and ('parquet' in write_methods or os.path.isdir(parquet_dir)):
        write_unit_context(parquet_dir, unit_ctx if 'parquet' in write_methods else None)

    # Raw horizon dump (``model.output_horizon``): stream the per-roll parts
    # from ``output_raw/horizon/`` into ``<parquet_dir>/horizon/``.  An
    # earlier run's ``horizon/`` is removed first whatever the flag (the
    # top-level cleanup above removes files only), under the same
    # single-result guard.  Not on the parquet-replay path (no raw parts).
    if not read_parquet_dir:
        from flextool.engine.output._horizon_dump import assemble_horizon_dump
        assemble_horizon_dump(raw_output_dir or 'output_raw', parquet_dir,
                              clear_stale=not single_result)

    # The debug dump: the structure of the result namespaces (not on the parquet replay path, which has none),
    # beside the scenario's parquets (after their cleanup).
    if debug and not read_parquet_dir:
        os.makedirs(parquet_dir, exist_ok=True)
        print_namespace_structure((('r', r), ('s', s), ('v', v), ('par', par)),
                                  os.path.join(parquet_dir, 'namespace_structure.txt'))
        start = log_time("Wrote debugging files", start, timing_recorder)

    # Compute plot plans for the viewer (always, when parquets exist)
    if 'parquet' in write_methods or read_parquet_dir:
        try:
            from flextool.plot_outputs.orchestrator import compute_all_plot_plans
            plan_results = {k: v.to_frame() if isinstance(v, pd.Series) else v for k, v in results.items()}
            single_plot_settings = settings.get('plots', {})
            compute_all_plot_plans(
                plan_results, single_plot_settings, parquet_dir,
                active_settings=active_configs, plot_rows=plot_rows,
                break_times=break_index,
                color_path=resolve_plot_settings_path(Path(output_location)),
                unit_ctx=unit_ctx,
            )
            start = log_time("Computed plot plans", start, timing_recorder)
        except Exception as exc:
            logging.warning("Plot plan computation failed (non-fatal): %s", exc)

        # Phase D: write per-scenario dispatch metadata so the viewer can
        # union ylims across scenarios on demand (without waiting for the
        # cross-scenario combine).  Loads the just-written parquets back
        # via the existing readers, restricted to this single scenario.
        try:
            import json as _json
            from flextool.scenario_comparison.db_reader import (
                build_scenario_folders_from_dir,
                collect_parquet_files,
                combine_parquet_files,
            )
            from flextool.scenario_comparison.dispatch_mappings import (
                combine_dispatch_mappings,
                resolve_data_scenario_tag,
            )
            from flextool.scenario_comparison.data_models import TimeSeriesResults
            from flextool.scenario_comparison.dispatch_plots import (
                compute_dispatch_metadata_for_scenario,
            )

            # parquet_dir == <output_location>/output_parquet/<scenario>/
            # The folder name (subdir) drives folder discovery, but the
            # dispatch data is tagged with the model scenario name, which
            # may differ (GUI run-index suffix: folder S2_Dry_1 → tag
            # S2_Dry).  Keep the two roles separate.
            scenario_pq_dir = os.path.dirname(parquet_dir) if subdir else parquet_dir
            scenario_folder_name = subdir or scenario_name

            sc_folders = build_scenario_folders_from_dir(
                scenario_pq_dir, [scenario_folder_name],
            )
            if sc_folders:
                files_by_name = collect_parquet_files(sc_folders, output_subdir="")
                combined = combine_parquet_files(files_by_name, num_scenarios=1)
                ts_results = TimeSeriesResults.from_dict(combined)
                dispatch_mappings = combine_dispatch_mappings(sc_folders, "")
                # Slice by the in-data scenario tag, not the folder name.
                data_scenario_tag = resolve_data_scenario_tag(
                    dispatch_mappings, scenario_name,
                )

                if plot_rows and len(plot_rows) >= 2:
                    meta_timeline = (int(plot_rows[0]), int(plot_rows[1]) + 1)
                else:
                    meta_timeline = (0, 168)

                disp_meta = compute_dispatch_metadata_for_scenario(
                    ts_results, dispatch_mappings,
                    data_scenario_tag, meta_timeline,
                )
            else:
                disp_meta = {"nodeGroups": {}}

            meta_path = os.path.join(parquet_dir, "_dispatch_metadata.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                _json.dump(disp_meta, f, indent=2)
            start = log_time("Wrote dispatch metadata", start, timing_recorder)
        except Exception as exc:
            logging.warning(
                "Per-scenario dispatch metadata computation failed (non-fatal): %s",
                exc,
            )

    # Plot results
    if 'plot' in write_methods:
        os.makedirs(plot_dir, exist_ok=True)
        if not os.path.exists(plot_dir):
            os.makedirs(plot_dir)
        # Don't delete existing plots when processing single result
        delete_plots = not bool(single_result)
        results = {k: v.to_frame() if isinstance(v, pd.Series) else v for k, v in results.items()}
        # Load timeline breaks for visual gaps in time-series plots
        plot_dict_of_dataframes(results, plot_dir, settings['plots'], active_settings=active_configs, plot_rows=plot_rows, delete_existing_plots=delete_plots, plot_file_format=plot_file_format, only_first_file=only_first_file, break_times=break_index, color_path=resolve_plot_settings_path(Path(output_location)), write_plot_data=write_plot_data, unit_ctx=unit_ctx)

        start = log_time('Plotted figures', start, timing_recorder)

    # Write to csv
    if 'csv' in write_methods:
        os.makedirs(csv_dir, exist_ok=True)
        if not os.path.exists(csv_dir):
            os.makedirs(csv_dir)

        # Only empty csv dir when not processing single result
        if not single_result:
            # Only ever the scenario's own folder under output_csv/ (without a subdir, the folder itself).
            (require_strictly_inside if subdir else require_inside)(csv_dir, csv_root)
            for filename in os.listdir(csv_dir):
                file_path = os.path.join(csv_dir, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)

        # Accumulate the sidecars: Frictionless resources for datapackage.json and
        # the units.csv rows (units + semantics per column; the CSVs themselves
        # stay byte-identical).
        dp_resources: list[dict] = []
        unit_rows: list[dict] = []

        def _describe_csv(table_name, csv_filename, frame, written):
            index_names, measure_cols = _frame_axes(frame)
            header = list(written.columns)
            rows = frame.index if isinstance(frame, pd.DataFrame) else None
            dp_resources.append(datapackage_resource(
                table_name, csv_filename, index_names, measure_cols, header=header, ctx=unit_ctx, rows=rows))
            unit_rows.extend(units_rows(
                table_name, csv_filename, header, len(index_names), measure_cols, ctx=unit_ctx, rows=rows))

        # Different CSV writing logic depending on data source
        if read_parquet_dir:
            # Simplified CSV writing from parquet (no par,s,v,r available)
            rename_raw = settings.get('rename', {})
            used_csv_names = reserved_csv_names(with_summary=True)
            for table_name, df in results.items():
                csv_filename = _csv_filename(table_name, rename_raw, used_csv_names)
                csv_path = os.path.join(csv_dir, csv_filename)
                if isinstance(df, pd.Index):
                    df = pd.DataFrame(index=df)     # a set: its members, as the run writes them
                df_copy = df.reset_index()
                df_copy.columns.names = [None] * df_copy.columns.nlevels
                _describe_csv(table_name, csv_filename, df, df_copy)
                df_copy.to_csv(csv_path, index=False, float_format='%.8g')
        else:
            # Full CSV writing from output_raw (par,s,v,r available)
            write_summary_csv(par, s, v, r, csv_dir, text=summary_text)
            unit_rows.append(summary_solve_row())

            rename_raw = settings.get('rename', {})
            used_csv_names = reserved_csv_names(with_summary=True)
            for table_name, df in results.items():
                is_set = isinstance(df, (pd.MultiIndex, pd.Index))
                if is_set:
                    df = pd.DataFrame(index=df)     # a set: its members as the columns, no row number
                if not is_set and 'solve' not in df.index.names and 'period' in df.index.names:
                    if 'time' in df.index.names:
                        # Use per-timestep mapping for dispatch data (correct per-roll solve names)
                        # Build a dict from (period, time) → solve to avoid sort-merge reordering
                        spt = s.solve_period_time
                        if spt.droplevel('solve').duplicated().any():
                            spt = spt[~spt.droplevel('solve').duplicated(keep='last')]
                        pt_to_solve = dict(zip(spt.droplevel('solve'), spt.get_level_values('solve')))
                        # Key off the named 'period'/'time' levels, not positional
                        # index slots — entity-first indexes (e.g. (unit, period, time))
                        # otherwise read the wrong levels and miss every lookup.
                        period_level = df.index.get_level_values('period')
                        time_level = df.index.get_level_values('time')
                        solve_vals = [pt_to_solve.get((p, t), '') for p, t in zip(period_level, time_level)]
                        df.index = pd.MultiIndex.from_arrays(
                            [solve_vals] + [df.index.get_level_values(n) for n in df.index.names],
                            names=['solve'] + list(df.index.names)
                        )
                    else:
                        # Period-only data: the last complete solve that realized the period (roll suffix removed);
                        # the investment tables name the solve that realized the period's investments (#210).
                        # Dict lookup preserves the index order (a join reorders alphabetically).
                        period_to_solve = period_solve_labels(
                            s.solve_period, getattr(s, 'solve_invest_period', None), table=table_name)
                        if df.index.nlevels == 1:
                            solve_vals = df.index.map(lambda p: period_to_solve.get(p, ''))
                            df.index = pd.MultiIndex.from_arrays(
                                [solve_vals, df.index],
                                names=['solve', df.index.name]
                            )
                        else:
                            period_level = df.index.get_level_values('period')
                            solve_vals = period_level.map(lambda p: period_to_solve.get(p, ''))
                            df.index = pd.MultiIndex.from_arrays(
                                [solve_vals] + [df.index.get_level_values(n) for n in df.index.names],
                                names=['solve'] + list(df.index.names)
                            )
                    names = list(df.index.names)
                    solve_pos = names.index('solve')
                    period_pos = names.index('period')
                    names.pop(solve_pos)
                    if solve_pos < period_pos:
                        period_pos -= 1
                    names.insert(period_pos, 'solve')
                    df.index = df.index.reorder_levels(order=names)

                csv_filename = _csv_filename(table_name, rename_raw, used_csv_names)
                csv_path = os.path.join(csv_dir, csv_filename)
                written = df.reset_index()
                written.columns.names = [None] * written.columns.nlevels
                _describe_csv(table_name, csv_filename, df, written)
                written.to_csv(csv_path, index=False, float_format='%.8g')

        # Sidecar metadata for the CSV bundle (units + semantics).  A single-result
        # write replaces only its own table's entries in the existing sidecars.
        if dp_resources:
            write_datapackage(csv_dir, dp_resources, merge=bool(single_result))
        if unit_rows:
            write_units_csv(csv_dir, unit_rows, merge=bool(single_result))

        start = log_time('Wrote to csv', start, timing_recorder)

    # Write to excel
    if 'excel' in write_methods:
        rename_raw = settings.get('rename', {})
        excel_dir = str(project_paths.excel_dir(output_location))
        os.makedirs(excel_dir, exist_ok=True)
        # Named after the result folder (the window's are <scenario>_<source number>), so that each folder has
        # its own workbook; the command line and Spine Toolbox write subdir == scenario_name.
        excel_path = os.path.join(excel_dir, result_workbook_name(subdir or scenario_name))
        # Build list of (sheet_name, raw_key, df) sorted alphabetically.  The
        # raw key is kept so unit/semantics metadata can be derived per sheet.
        sheets: list[tuple[str, str, pd.DataFrame]] = []
        used_names: set[str] = reserved_sheet_names()
        for name, df in results.items():
            display_name, export = _parse_rename_entry(
                rename_raw.get(name, name)
            )
            if not export:
                continue
            if isinstance(df, (pd.MultiIndex, pd.Index)):
                df = df.to_frame(index=False)
            if (not df.empty) & (len(df) > 0):
                # At most 31 characters, the __d / __dt suffix kept, distinct without regard to case.
                sheet_name = excel_sheet_name(display_name, used_names)
                sheets.append((sheet_name, name, df))
        sheets.sort(key=lambda x: x[0].lower())

        write_excel_with_metadata(excel_path, sheets, ctx=unit_ctx)

        start = log_time('Wrote to Excel', start, timing_recorder)

    # Write to SpineDB results database
    if 'spinedb' in write_methods:
        db_url = results_db_url or (
            sqlite_url_string(os.path.join(output_location or '.', project_paths.name(project_paths.RESULTS_DB)))
        )
        if read_parquet_dir:
            # Replay path: ``s`` / ``par`` are UNDEFINED here (assigned only
            # in the native ``else`` branch above).  Rebuild the minimal
            # ``s`` shim the writer needs purely from the processed
            # ``results`` (no output_raw, no input DB).  ``par`` is None, so
            # the two discount-factor params (#33/#34) are intentionally
            # dropped — the writer degrades gracefully and logs that.
            from flextool.process_outputs.spinedb_replay import build_replay_s
            s_shim = build_replay_s(results, invest_labels=replay_invest_labels)
            # Prefer the real solve label recovered from node_prices_dt_e so
            # the ``collapse_solve`` frame (cost_discounted_solve) gets the
            # same single ``solve`` Map key the native path used; fall back
            # to the caller's ``solve_name`` / scenario name when no solve
            # axis is recoverable.
            replay_solve_name = (
                s_shim.replay_solve_name or solve_name or scenario_name
            )
            write_spinedb(
                results, s_shim, db_url, scenario_name,
                replay_solve_name, par=None, unit_ctx=unit_ctx,
            )
        else:
            write_spinedb(results, s, db_url, scenario_name, solve_name or scenario_name, par=par,
                          unit_ctx=unit_ctx)
        start = log_time('Wrote to SpineDB', start, timing_recorder)

    # Phase F — write manifest.json describing the output bundle.
    # Idempotent (safe to call multiple times); rooted at the work
    # folder (parent of output_raw/).  Failure is non-fatal so it can't
    # block a successful cascade.
    #
    # Skip on the parquet-replay path: the manifest documents the raw
    # SOLVE bundle (output_raw/ LP-variable shards), which does not exist
    # when re-creating outputs from processed parquet — running it there
    # only emits a stray output_raw/ scaffold and warns about every
    # (legitimately absent) raw shard.
    if not read_parquet_dir:
        try:
            from flextool.engine.output._parquet_bundle import write_manifest
            raw_dir = raw_output_dir or 'output_raw'
            bundle_root = os.path.dirname(raw_dir) or '.'
            write_manifest(bundle_root)
            start = log_time('Wrote manifest.json', start, timing_recorder)
        except Exception as exc:  # noqa: BLE001
            logging.warning("Manifest write failed (non-fatal): %s", exc)
    return summary_text
