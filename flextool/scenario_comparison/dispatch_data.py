"""Prepare per-scenario dispatch DataFrames for plotting.

Public API:
- prepare_dispatch_data      — group-level dispatch (uses DispatchMappings)
- prepare_node_dispatch_data — single-node dispatch

Internal helpers:
- _get_time_index         — find time index from results (S5)
- _slice_scenario_df      — extract scenario columns and sum over time (S4)
- _order_dispatch_columns — validate signs, sort by std dev, reorder (S6)
"""

from __future__ import annotations

import pandas as pd

from flextool.scenario_comparison.constants import (
    LINE_COLUMNS,
    NEGATIVE_SPECIAL,
    POSITIVE_SPECIAL,
)
from flextool.scenario_comparison.data_models import (
    DispatchMappings,
    TimeSeriesResults,
)


# ---------------------------------------------------------------------------
# Shared dispatch-bundle loader
# ---------------------------------------------------------------------------

def load_dispatch_bundle(
    parquet_base: "object", scenario: str,
) -> tuple[DispatchMappings, TimeSeriesResults] | None:
    """Load one scenario's dispatch mappings + time-series bundle from disk.

    Factored out of ``ResultViewer._load_dispatch_data`` so callers that need
    the same ``(DispatchMappings, TimeSeriesResults)`` pair without the
    viewer's caching / tagging state (e.g. the colors picker) can reuse the
    exact load sequence:

    1. :func:`~flextool.scenario_comparison.dispatch_mappings.load_dispatch_mappings`
       on ``<parquet_base>/<scenario>/`` → raw mapping DataFrames;
    2. tag each non-empty mapping with the folder identity (``scenario``) in
       its row index and build a :class:`DispatchMappings`;
    3. ``build_scenario_folders_from_dir`` → ``collect_parquet_files`` →
       ``combine_parquet_files`` → :meth:`TimeSeriesResults.from_dict`.

    Returns ``(mappings, results)``, or ``None`` when the scenario folder does
    not exist.  The viewer keeps its own copy of this sequence (it also
    maintains cache keys / data tags), so this helper does not change viewer
    behavior; it exists to avoid duplicating the load in the picker.
    """
    from pathlib import Path

    from flextool.scenario_comparison.db_reader import (
        build_scenario_folders_from_dir,
        collect_parquet_files,
        combine_parquet_files,
    )
    from flextool.scenario_comparison.dispatch_mappings import (
        load_dispatch_mappings,
    )

    parquet_base = Path(parquet_base)
    scenario_dir = parquet_base / scenario
    if not scenario_dir.is_dir():
        return None

    raw_mappings = load_dispatch_mappings(scenario_dir)
    # Tag by the folder identity, overwriting any model-scenario tag baked in
    # at write time — mirrors ResultViewer._load_dispatch_data.
    mapping_fields: dict[str, pd.DataFrame | None] = {}
    for key, df in raw_mappings.items():
        if df is not None and not df.empty:
            df_copy = df.copy()
            df_copy["scenario"] = scenario
            df_copy = df_copy.set_index("scenario")
            mapping_fields[key] = df_copy
        else:
            mapping_fields[key] = df
    mappings = DispatchMappings(**mapping_fields)

    scenario_folders = build_scenario_folders_from_dir(parquet_base, [scenario])
    files_by_name = collect_parquet_files(scenario_folders, output_subdir="")
    combined = combine_parquet_files(files_by_name, num_scenarios=1)
    results = TimeSeriesResults.from_dict(combined)
    return mappings, results


# ---------------------------------------------------------------------------
# Shared helpers (S4, S5, S6)
# ---------------------------------------------------------------------------

def _scenario_rows(
    df: pd.DataFrame, scenario: str | None = None, own: pd.Index | None = None,
) -> pd.DataFrame:
    """The rows of one scenario: its column slice on its own ``(period, time)`` steps, in its own order.

    The combined comparison frames concatenate the scenarios side by side, so
    the row index is the union of all scenarios' steps in first-seen order: a
    step that only a later scenario has comes after all of the first
    scenario's steps.  *own* is the scenario's row index in its file
    (``TimeSeriesResults.own_rows``); the slice is reindexed to it, so it holds
    the scenario's steps in the scenario's order, also a step whose cells are
    all empty.  Without *own* (frames combined by hand), a frame of one
    scenario keeps all its rows, and a frame of several drops the all-empty
    rows (the other scenarios' steps).  ``scenario=None`` is for a frame
    without a scenario column level.
    """
    several = (
        scenario is not None
        and df.columns.get_level_values('scenario').nunique() > 1
    )
    if scenario is not None:
        df = df.xs(scenario, axis=1, level='scenario')
    if own is not None:
        return df.reindex(own[own.isin(df.index)])
    return df.dropna(how='all') if several else df


def _per_step(data: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Sum the rows of each step, keeping every row-index level and the order.

    The row index is ``(period, time)`` (or ``time`` alone in old outputs), so
    steps of the same name in different periods stay apart, and
    ``sort=False`` keeps the realized order of the file.
    """
    return data.groupby(level=list(data.index.names), sort=False).sum()


def _get_time_index(results: TimeSeriesResults, scenario: str) -> pd.Index | None:
    """Find the scenario's own ``(period, time)`` steps from the first available result DataFrame.

    Tries unit flows and connection flows first, then falls back to
    slack and inflow data so that nodeGroups with only demand / loss-of-load
    still get a valid time index.
    """
    candidates = [
        'unit_outputNode_dt_ee',
        'connection_leftward_dt_eee',
        'node_slack_up_dt_e',
        'node_inflow__dt',
    ]
    for name in candidates:
        df = getattr(results, name)
        if df is None:
            continue
        if isinstance(df.columns, pd.MultiIndex) and 'scenario' in df.columns.names:
            if scenario in df.columns.get_level_values('scenario'):
                return _per_step(_scenario_rows(df, scenario, results.own_rows(name, scenario))).index
        elif df.index.nlevels >= 2:
            # node_inflow__dt may not have a scenario column level
            return _per_step(_scenario_rows(df)).index
    return None


def _slice_scenario_df(
    results: TimeSeriesResults, name: str, scenario: str,
) -> pd.DataFrame | None:
    """Extract the scenario's columns and rows of frame *name*, one row per step.  Returns None if scenario absent."""
    df = getattr(results, name)
    if df is None:
        return None
    if scenario not in df.columns.get_level_values('scenario'):
        return None
    return _per_step(_scenario_rows(df, scenario, results.own_rows(name, scenario)))


def _connection_series_at_node(
    conn_left: pd.DataFrame | None,
    conn_right: pd.DataFrame | None,
    process: str,
    node: str,
    storage_flow: pd.DataFrame | None = None,
) -> pd.Series | None:
    """Signed net connection flow at *node*, from the correct ward frame.

    A built-in storage in a flow group is listed under its own name (the results name its internal connection by
    it): its net flow at *node* is the column ``(storage, node)`` of *storage_flow* (``storage_node_flow_dt_ee``),
    with the connection's signs (discharge into the node positive).

    ``connection_leftward`` / ``connection_rightward`` are keyed by the
    connection's left / right end node respectively (see
    ``calc_connections.py``), each carrying the full signed net flow at that
    end.  A node is the left XOR right end of a given connection, so pick
    whichever frame holds it.  The dispatch mapping tables are keyed by flow
    DIRECTION (connection→node / node→connection), which is independent of
    which physical end the node is, so the frame must be chosen by the node's
    end — not by the direction table the pair came from — or unidirectional
    connections whose end and direction don't coincide get silently dropped.

    A self-loop connection (same node on both ends) is not a valid topology;
    it would resolve to the left frame only.
    """
    col_key = (process, node)
    for frame in (conn_left, conn_right, storage_flow):
        if frame is not None and col_key in frame.columns:
            return frame[col_key]
    return None


def _add_split(columns: dict[str, pd.Series], series: pd.Series, positive: str, negative: str) -> None:
    """Add the positive part of *series* to column *positive* and its negative part to *negative* of *columns*
    (each only when it is not all zero; added to a column already there)."""
    for name, part in ((positive, series.clip(lower=0)), (negative, series.clip(upper=0))):
        if part.abs().sum() > 0:
            columns[name] = columns[name].add(part, fill_value=0) if name in columns else part


def _add_storages(columns: dict[str, pd.Series], storage_flow: pd.DataFrame | None, nodes,
                  skip=frozenset()) -> None:
    """The built-in storages at *nodes* (``storage_node_flow_dt_ee``: their net flow at their node, columns
    ``(storage, node)``) as ``<storage> discharge`` (into the node) and ``<storage> charge`` (the draw from it),
    except the ``(storage, node)`` pairs in *skip* (in a flow group's band)."""
    if storage_flow is None:
        return
    for col in storage_flow.columns:
        if isinstance(col, tuple) and len(col) == 2 and col[1] in nodes and col not in skip:
            _add_split(columns, storage_flow[col], f"{col[0]} discharge", f"{col[0]} charge")


def _storage_nodes(results: TimeSeriesResults, scenario: str, nodes) -> list[str]:
    """The nodes of *nodes* that are storages themselves (``node_is_the_storage``): their state is in
    ``storage_state_dt_e`` under the node's name.  A built-in storage (its flows at its node in
    ``storage_node_flow_dt_ee``) is not one: its state node is internal, and its charge and discharge are drawn by
    :func:`_add_storages`."""
    state = results.storage_state_dt_e
    if state is None or scenario not in state.columns.get_level_values('scenario'):
        return []
    storages = set(state.xs(scenario, axis=1, level='scenario').columns.get_level_values(0))
    flows = results.storage_node_flow_dt_ee
    if flows is not None and scenario in flows.columns.get_level_values('scenario'):
        storages -= set(flows.xs(scenario, axis=1, level='scenario').columns.get_level_values(0))
    return [n for n in nodes if n in storages]


def _net_flow_into(node: str, frames: dict[str, pd.DataFrame | None], time_index: pd.Index) -> pd.Series:
    """Everything that enters *node* per step from the rest of the model: the unit outputs into it, the unit inputs
    from it (stored negative), the connections and built-in storages at it (into the node positive), its inflow
    (demand negative), its upward slack and less its downward slack.  At a storage node this is what its storage
    takes in: the change of its state plus its self-discharge (the node's balance).  *frames* holds the scenario's
    slices of ``unit_outputNode_dt_ee``, ``unit_inputNode_dt_ee``, ``connection_leftward_dt_eee``,
    ``connection_rightward_dt_eee``, ``storage_node_flow_dt_ee`` (columns ``(entity, node)``) and
    ``node_inflow__dt``, ``node_slack_up_dt_e``, ``node_slack_down_dt_e`` (columns ``node``)."""
    total = pd.Series(0.0, index=time_index)
    for name in ('unit_outputNode_dt_ee', 'unit_inputNode_dt_ee', 'connection_leftward_dt_eee',
                 'connection_rightward_dt_eee', 'storage_node_flow_dt_ee'):
        frame = frames.get(name)
        if frame is None:
            continue
        for col in frame.columns:
            if isinstance(col, tuple) and len(col) == 2 and col[1] == node:
                total = total.add(frame[col], fill_value=0)
    for name, sign in (('node_inflow__dt', 1.0), ('node_slack_up_dt_e', 1.0), ('node_slack_down_dt_e', -1.0)):
        frame = frames.get(name)
        if frame is not None and node in frame.columns:
            total = total.add(sign * frame[node], fill_value=0)
    return total.reindex(time_index, fill_value=0.0)


def _node_frames(results: TimeSeriesResults, scenario: str) -> dict[str, pd.DataFrame | None]:
    """The scenario's slices of the frames :func:`_net_flow_into` reads, one row per step."""
    frames: dict[str, pd.DataFrame | None] = {
        name: _slice_scenario_df(results, name, scenario)
        for name in ('unit_outputNode_dt_ee', 'unit_inputNode_dt_ee', 'connection_leftward_dt_eee',
                     'connection_rightward_dt_eee', 'storage_node_flow_dt_ee', 'node_slack_up_dt_e',
                     'node_slack_down_dt_e')
    }
    inflow = results.node_inflow__dt
    if inflow is not None and not inflow.empty:
        if isinstance(inflow.columns, pd.MultiIndex):
            frames['node_inflow__dt'] = (
                _per_step(_scenario_rows(inflow, scenario, results.own_rows('node_inflow__dt', scenario)))
                if scenario in inflow.columns.get_level_values('scenario') else None)
        else:
            frames['node_inflow__dt'] = _per_step(_scenario_rows(inflow))
    return frames


def _add_storage_nodes(columns: dict[str, pd.Series], frames: dict[str, pd.DataFrame | None], storage_nodes,
                       time_index: pd.Index) -> None:
    """Each storage node of *storage_nodes* as ``<storage> discharge`` (what it gives to the rest of the model) and
    ``<storage> charge`` (what it takes in: its state change and self-discharge), so a stack that holds the node
    meets the demand line (:func:`_net_flow_into`)."""
    for node in storage_nodes:
        _add_split(columns, -_net_flow_into(node, frames, time_index), f"{node} discharge", f"{node} charge")


def _excess_load(frames: dict[str, pd.DataFrame | None], nodes) -> pd.Series | None:
    """The downward slack (excess load) of *nodes* per step, negative (energy the balance throws away), or None
    when there is none."""
    slack = frames.get('node_slack_down_dt_e')
    if slack is None:
        return None
    kept = slack.loc[:, slack.columns.isin(list(nodes))]
    if kept.empty:
        return None
    excess = -kept.sum(axis=1)
    return excess if excess.abs().sum() > 0 else None


def _resolve_special_slots(
    special_order: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Return ``(pos_special_list, neg_special_list)`` in stacking LIST order.

    *special_order* is the dispatch specials' file order — i.e. the picker
    dialog's top-to-bottom order of ``categories.dispatch`` keys, which is
    **visual top-to-bottom** in the rendered stack.  The two returned lists are
    in the order columns must be appended to ``ordered_cols`` (the pandas
    ``plot.area(stacked=True)`` LIST order), which is NOT the same as visual
    order for both signs:

    * Negatives stack DOWN from 0 in list order, so the FIRST list entry sits
      nearest the axis (visual TOP of the negative block).  List order therefore
      equals visual top-to-bottom → the negative slot is *special_order*'s
      negatives as-is.
    * Positives stack UP from 0 in list order, so the LAST list entry sits
      furthest from the axis (visual TOP of the positive block).  List order is
      therefore the REVERSE of visual top-to-bottom → the positive slot is
      *special_order*'s positives reversed.

    (Empirically confirmed by reading area-polygon y-extents; see
    ``tests/test_dispatch_order_specials.py``.)

    When *special_order* is ``None`` the historical hardcoded slots are
    returned verbatim, so callers that pass nothing are byte-for-byte
    unchanged.  Any positive/negative special absent from *special_order* is
    appended in its default visual order, so an incomplete file order still
    orders every special deterministically.
    """
    if not special_order:
        # Historical hardcoded list order (nearest-axis first for each sign).
        return (
            ['Import', 'Discharge', 'LossOfLoad'],
            ['internal_losses', 'Export', 'Charge', 'ExcessLoad'],
        )
    pos_set = set(POSITIVE_SPECIAL)
    neg_set = set(NEGATIVE_SPECIAL)
    # Visual top-to-bottom, taken from the file order, completed with any
    # special the file omitted (kept in its default visual order).
    pos_visual = [c for c in special_order if c in pos_set]
    pos_visual += [c for c in POSITIVE_SPECIAL if c not in pos_visual]
    neg_default_visual = list(reversed(NEGATIVE_SPECIAL))  # internal_losses,Export,Charge,ExcessLoad
    neg_visual = [c for c in special_order if c in neg_set]
    neg_visual += [c for c in neg_default_visual if c not in neg_visual]
    # Convert visual → list order per the stacking direction above.
    return list(reversed(pos_visual)), neg_visual


def _order_dispatch_columns(
    df: pd.DataFrame,
    plot_name: str = "",
    config_order: list[str] | None = None,
    special_order: list[str] | None = None,
) -> pd.DataFrame:
    """Validate signs, sort columns, return reordered DataFrame.

    Mixed-sign columns are split into ``<col>_pos`` / ``<col>_neg`` parts
    so they can be stacked correctly in area plots.

    When *config_order* is provided (from config.yaml positive/negative
    sections), columns are ordered to match the config.  Columns not in
    the config fall back to std-dev sorting.

    *special_order* is the dispatch specials' file order (the picker's
    top-to-bottom order of ``categories.dispatch`` keys).  When provided the
    positive-special and negative-special slots are ordered by it (within their
    sign group only — a positive special can never move below the axis); when
    ``None`` the historical hardcoded special order is kept exactly.  See
    :func:`_resolve_special_slots`.
    """
    from flextool.plot_outputs.color_template import (
        _extract_dispatch_entity_name,
    )

    pos_special_list, neg_special_list = _resolve_special_slots(special_order)

    def _entity_base(col: str) -> str:
        """Bare entity a column belongs to, for config-order matching.

        Reuses the color resolver's extractor so the flow columns
        (``<unit> consumption``, ``<connection> import`` / ``export``,
        ``<storage> discharge`` / ``charge``) and mixed-sign ``_pos``/``_neg``
        splits map to the same bare entity the ``entities`` file lists.
        Aggregate names (no such suffix) are returned unchanged.
        """
        return _extract_dispatch_entity_name(col) or col

    positive_cols: list[str] = []
    negative_cols: list[str] = []
    # Entities split into BOTH a ``_pos`` and a ``_neg`` half (bidirectional
    # flows) — their halves later hug the zero axis (see mixed-entity block
    # after the sign classification loop).
    mixed_bases: list[str] = []
    plot_label = f" in '{plot_name}'" if plot_name else ""

    for col in list(df.columns):
        if col in LINE_COLUMNS:
            continue
        series = df[col]
        has_pos = (series > 0).any()
        has_neg = (series < 0).any()

        if has_pos and has_neg:
            print(f"  Note: Column '{col}' has mixed positive/negative values{plot_label}"
                  f" - splitting into {col}_pos and {col}_neg")
            pos_part = series.clip(lower=0)
            neg_part = series.clip(upper=0)
            added_pos = pos_part.abs().sum() > 0
            added_neg = neg_part.abs().sum() > 0
            if added_pos:
                df[f"{col}_pos"] = pos_part
                positive_cols.append(f"{col}_pos")
            if added_neg:
                df[f"{col}_neg"] = neg_part
                negative_cols.append(f"{col}_neg")
            if added_pos and added_neg:
                mixed_bases.append(col)
            df = df.drop(columns=[col])
        elif has_neg:
            negative_cols.append(col)
        elif has_pos:
            positive_cols.append(col)

    # --- Validate special column signs ---
    for col in POSITIVE_SPECIAL:
        if col in negative_cols:
            print(f"  Warning: '{col}' is expected to be positive but has negative values")
    for col in NEGATIVE_SPECIAL:
        if col in positive_cols:
            print(f"  Warning: '{col}' is expected to be negative but has positive values")

    # --- Mixed-sign entities hug the zero axis ---
    # An entity split into BOTH ``<base>_pos`` and ``<base>_neg`` has its two
    # halves placed at the FRONT of their respective blocks (nearest the zero
    # axis in pandas' stacked area: the first column of each sign sits against
    # 0).  This overrides config/std ordering for the split halves so the
    # band straddles zero and both excursions read clearly.  Multiple mixed
    # entities are ordered among themselves deterministically — config-order
    # position if listed, else std-dev then name (same key style as the
    # regular buckets) — and placed so the SAME entity is nearest zero on both
    # sides.  Special tokens keep their fixed far-from-axis slots below.
    mixed_pos_set = {f"{b}_pos" for b in mixed_bases}
    mixed_neg_set = {f"{b}_neg" for b in mixed_bases}

    def _mixed_sort_key(base):
        entity = _entity_base(base)
        if config_order and entity in set(config_order):
            return (0, config_order.index(entity), 0.0, base)
        return (1, 0, float(df[f"{base}_pos"].std()), base)

    mixed_bases_sorted = sorted(mixed_bases, key=_mixed_sort_key)
    mixed_pos = [f"{b}_pos" for b in mixed_bases_sorted]
    mixed_neg = [f"{b}_neg" for b in mixed_bases_sorted]

    if config_order:
        # Use config order: columns present in config come first (in config order),
        # then any remaining columns sorted by std dev.
        # Also match _pos/_neg split columns to their base name in the config.
        #
        # Special tokens (POSITIVE_SPECIAL / NEGATIVE_SPECIAL) are never part
        # of *config_order* (the plot-settings resolver supplies only entity
        # columns); they keep their fixed pos/neg positions, matching the
        # config-less ``else`` branch below.  They are excluded from the
        # std-dev "remaining" buckets and re-inserted at fixed slots.
        config_set = set(config_order)
        ordered_from_config_neg: list[str] = []
        ordered_from_config_pos: list[str] = []
        remaining_neg: list[str] = []
        remaining_pos: list[str] = []
        neg_special_present: list[str] = []
        pos_special_present: list[str] = []
        for col in negative_cols:
            if col in mixed_neg_set:
                continue  # handled by the near-axis mixed block
            base = _entity_base(col)
            if base in config_set or col in config_set:
                ordered_from_config_neg.append(col)
            elif col in NEGATIVE_SPECIAL:
                neg_special_present.append(col)
            else:
                remaining_neg.append(col)
        for col in positive_cols:
            if col in mixed_pos_set:
                continue  # handled by the near-axis mixed block
            base = _entity_base(col)
            if base in config_set or col in config_set:
                ordered_from_config_pos.append(col)
            elif col in POSITIVE_SPECIAL:
                pos_special_present.append(col)
            else:
                remaining_pos.append(col)
        # Sort config-matched columns by their position in config_order
        def _config_key(col):
            base = _entity_base(col)
            try:
                return config_order.index(base)
            except ValueError:
                try:
                    return config_order.index(col)
                except ValueError:
                    return len(config_order)
        # Positives stack UP from the axis in list order (first list column
        # nearest 0 = bottom), negatives stack DOWN (first list column nearest
        # 0 = top).  ``config_order`` is a single top-to-bottom sequence, so to
        # make the picker's list order read the same way on BOTH sides, the
        # negative block must take config_order in REVERSE: an entity lower in
        # the list must sit lower in the plot on the negative side too (without
        # this, negatives came out upside-down relative to the list).
        ordered_from_config_pos.sort(key=_config_key)
        ordered_from_config_neg.sort(key=_config_key, reverse=True)
        # Sort remaining by std dev, with column name as a deterministic
        # secondary key so equal-std-dev ties resolve stably (otherwise an
        # unlisted column's stacking slot is arbitrary).  This only changes
        # ordering when std devs are exactly equal — distinct std devs keep
        # their std-dev order.
        if remaining_neg:
            col_std = {col: df[col].abs().std() for col in remaining_neg}
            remaining_neg.sort(key=lambda c: (col_std.get(c, 0), c))
        if remaining_pos:
            col_std = {col: df[col].std() for col in remaining_pos}
            remaining_pos.sort(key=lambda c: (col_std.get(c, 0), c))
        # Re-insert special tokens at their fixed slots: negatives at the
        # very bottom, positives at the very top, in the order resolved from
        # *special_order* (default preserves the historical hardcoded order),
        # mirroring the ``else`` branch ordering.
        neg_special_ordered = [
            c for c in neg_special_list
            if c in neg_special_present
        ]
        pos_special_ordered = [
            c for c in pos_special_list
            if c in pos_special_present
        ]
        ordered_cols = (
            mixed_neg + ordered_from_config_neg + remaining_neg + neg_special_ordered
            + mixed_pos + ordered_from_config_pos + remaining_pos + pos_special_ordered
        )
    else:
        # Fallback: sort by std dev with special columns in fixed positions.
        # Mixed halves are excluded here and re-inserted at the front of each
        # block (nearest the zero axis) below.
        pos_special = [c for c in positive_cols if c in POSITIVE_SPECIAL]
        pos_regular = [
            c for c in positive_cols
            if c not in POSITIVE_SPECIAL and c not in mixed_pos_set
        ]
        neg_special = [c for c in negative_cols if c in NEGATIVE_SPECIAL]
        neg_regular = [
            c for c in negative_cols
            if c not in NEGATIVE_SPECIAL and c not in mixed_neg_set
        ]

        # Column name is a deterministic secondary key so equal-std-dev ties
        # resolve stably (mirrors the config_order "remaining" buckets above);
        # only affects ordering when std devs are exactly equal.
        if pos_regular:
            col_std = {col: df[col].std() for col in pos_regular}
            pos_regular = sorted(pos_regular, key=lambda c: (col_std.get(c, 0), c))
        if neg_regular:
            col_std = {col: df[col].abs().std() for col in neg_regular}
            neg_regular = sorted(neg_regular, key=lambda c: (col_std.get(c, 0), c))

        ordered_cols: list[str] = []
        ordered_cols.extend(mixed_neg)
        ordered_cols.extend(neg_regular)
        for col in neg_special_list:
            if col in neg_special:
                ordered_cols.append(col)
        ordered_cols.extend(mixed_pos)
        ordered_cols.extend(pos_regular)
        for col in pos_special_list:
            if col in pos_special:
                ordered_cols.append(col)

    # Line overlay
    if 'Curtailed' in df.columns:
        ordered_cols.append('Curtailed')

    if ordered_cols:
        df = df[ordered_cols]

    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def prepare_dispatch_data(
    results: TimeSeriesResults,
    mappings: DispatchMappings,
    scenario: str,
    output_node_group: str,
    config_order: list[str] | None = None,
    special_order: list[str] | None = None,
) -> tuple[pd.DataFrame | None, pd.Series | None]:
    """Prepare dispatch data for a specific nodeGroupDispatch: ``(stacked columns, demand line)``.

    The stacked columns meet the demand line (the group's inflow, negated) at every step: the flows across the
    group's boundary, what is lost inside it (``internal_losses``: the losses of the connections and the units
    wholly inside the group), what the storage nodes in it take in and give (``<storage> charge`` /
    ``discharge``), the built-in storages at its nodes, the loss of load (``LossOfLoad``) and the excess load
    (``ExcessLoad``, the downward slack).  ``Curtailed`` is a line, not part of the stack.

    Columns are validated for sign consistency:
    - Positive special columns: LossOfLoad, Discharge, Import
    - Negative special columns: ExcessLoad, Charge, Export, internal_losses
    - A column with both signs is split into ``<col>_pos`` / ``<col>_neg``

    ``(None, None)`` when the group has no dispatch in the scenario; an error in the data raises.
    """
    # Validate that this group should have dispatch plots
    dispatch_groups_df = mappings.get_for_scenario('dispatch_groups', scenario)
    if dispatch_groups_df is None or dispatch_groups_df.empty:
        return None, None

    if output_node_group not in dispatch_groups_df['group'].values:
        return None, None

    # Get nodes in this group
    group_node_df = mappings.get_for_scenario('group_node', scenario)
    if group_node_df is None or group_node_df.empty:
        return None, None

    nodes_in_group = group_node_df[group_node_df['group'] == output_node_group]['node'].tolist()
    if not nodes_in_group:
        return None, None

    # Initialize dispatch dataframe with time index
    time_index = _get_time_index(results, scenario)
    if time_index is None:
        return None, None

    # Accumulate columns in a dict and build the DataFrame once at the end.
    # Inserting columns one-by-one into a DataFrame in these loops fragments
    # the block manager and triggers pandas PerformanceWarnings.
    df_dispatch: dict[str, pd.Series] = {}

    # --- Process Unit_to_group (unit outputs to nodes in group) ---
    unit_to_group_df = mappings.get_for_scenario('processGroup_Unit_to_group', scenario)
    unit_to_group_members = mappings.get_for_scenario('processGroup_unit_to_node_members', scenario)

    if unit_to_group_df is not None and not unit_to_group_df.empty:
        group_aggregates = unit_to_group_df[unit_to_group_df['group'] == output_node_group]['group_aggregate'].unique()

        unit_output = _slice_scenario_df(results, 'unit_outputNode_dt_ee', scenario)

        if unit_output is not None:
            for group_agg in group_aggregates:
                if unit_to_group_members is not None and not unit_to_group_members.empty:
                    members = unit_to_group_members[
                        (unit_to_group_members['group'] == output_node_group) &
                        (unit_to_group_members['group_aggregate'] == group_agg)
                    ]

                    flow_sum = pd.Series(0.0, index=time_index)
                    for _, row in members.iterrows():
                        unit = row['unit']
                        node = row['node']
                        col_key = (unit, node)
                        if col_key in unit_output.columns:
                            flow_sum = flow_sum.add(unit_output[col_key], fill_value=0)

                    if flow_sum.abs().sum() > 0:
                        df_dispatch[group_agg] = flow_sum

    # --- Process Group_to_unit (node inputs to units, negative values) ---
    group_to_unit_df = mappings.get_for_scenario('processGroup_Group_to_unit', scenario)
    group_to_unit_members = mappings.get_for_scenario('processGroup_node_to_unit_members', scenario)

    if group_to_unit_df is not None and not group_to_unit_df.empty:
        group_aggregates = group_to_unit_df[group_to_unit_df['group'] == output_node_group]['group_aggregate'].unique()

        unit_input = _slice_scenario_df(results, 'unit_inputNode_dt_ee', scenario)

        if unit_input is not None:
            for group_agg in group_aggregates:
                if group_to_unit_members is not None and not group_to_unit_members.empty:
                    members = group_to_unit_members[
                        (group_to_unit_members['group'] == output_node_group) &
                        (group_to_unit_members['group_aggregate'] == group_agg)
                    ]

                    flow_sum = pd.Series(0.0, index=time_index)
                    for _, row in members.iterrows():
                        unit = row['unit']
                        node = row['node']
                        col_key = (unit, node)
                        if col_key in unit_input.columns:
                            flow_sum = flow_sum.add(unit_input[col_key], fill_value=0)

                    if flow_sum.abs().sum() > 0:
                        # If this group already has a positive (Unit_to_group)
                        # column, keep charge as "Charge" so both discharge
                        # and charge are separately visible in the dispatch.
                        if group_agg in df_dispatch:
                            if 'Charge' in df_dispatch:
                                df_dispatch['Charge'] = df_dispatch['Charge'].add(flow_sum, fill_value=0)
                            else:
                                df_dispatch['Charge'] = flow_sum
                        else:
                            df_dispatch[group_agg] = flow_sum

    # --- Process Connection flows ---
    connection_df = mappings.get_for_scenario('processGroup_Connection', scenario)
    conn_to_node_members = mappings.get_for_scenario('processGroup_connection_to_node_members', scenario)
    conn_from_node_members = mappings.get_for_scenario('processGroup_node_to_connection_members', scenario)

    # Connection flow frames feed both the aggregate path below and the
    # not-in-aggregate paths further down, so load them unconditionally.
    # Previously they were loaded only inside the ``processGroup_Connection``
    # guard; when a model has no aggregated connections (empty
    # ``processGroup_Connection``) they stayed ``None`` and every
    # non-aggregated connection (batteries, transport links) was silently
    # dropped from the dispatch.
    conn_left = _slice_scenario_df(results, 'connection_leftward_dt_eee', scenario)
    conn_right = _slice_scenario_df(results, 'connection_rightward_dt_eee', scenario)
    storage_flow = _slice_scenario_df(results, 'storage_node_flow_dt_ee', scenario)
    # The (connection or storage, node) pairs in a flow group's band: a storage among them has no columns of
    # its own.
    in_aggregate: set[tuple] = set()
    if connection_df is not None and not connection_df.empty:
        group_aggregates = connection_df[connection_df['group'] == output_node_group]['group_aggregate'].unique()

        for group_agg in group_aggregates:
            flow_sum = pd.Series(0.0, index=time_index)

            # Collect the unique (connection, node) pairs for this aggregate
            # across BOTH direction member tables, then read each from the
            # ward frame that actually holds its node (see
            # _connection_series_at_node).  Dedup prevents a bidirectional
            # connection — listed in both tables — being summed twice.
            agg_pairs: dict[tuple, None] = {}
            for members_df in (conn_to_node_members, conn_from_node_members):
                if members_df is not None and not members_df.empty:
                    members = members_df[
                        (members_df['group'] == output_node_group) &
                        (members_df['group_aggregate'] == group_agg)
                    ]
                    for _, row in members.iterrows():
                        agg_pairs[(row['process'], row['node'])] = None
            in_aggregate.update(agg_pairs)
            for process, node in agg_pairs:
                series = _connection_series_at_node(
                    conn_left, conn_right, process, node, storage_flow,
                )
                if series is not None:
                    flow_sum = flow_sum.add(series, fill_value=0)
            # The band's net flow into the group, as its import and export (the PNG plot's wording).
            _add_split(df_dispatch, flow_sum, f"{group_agg} import", f"{group_agg} export")

    # --- Process Not_in_aggregate entries (individual columns) ---
    # A flow outside the bands whose name is a band's (a unit named as a flow group) gets its kind added, so
    # that the two stay apart.
    bands = {str(a) for frame in (unit_to_group_df, group_to_unit_df, connection_df)
             if frame is not None and not frame.empty
             for a in frame[frame['group'] == output_node_group]['group_aggregate'].unique()}

    def own(name, kind: str) -> str:
        return f"{name} ({kind})" if str(name) in bands else str(name)

    # Unit to node not in aggregate
    not_agg_unit_to_node = mappings.get_for_scenario('not_in_aggregate_unit_to_node', scenario)
    if not_agg_unit_to_node is not None and not not_agg_unit_to_node.empty:
        entries = not_agg_unit_to_node[not_agg_unit_to_node['group'] == output_node_group]
        unit_output = _slice_scenario_df(results, 'unit_outputNode_dt_ee', scenario)

        if unit_output is not None:
            for _, row in entries.iterrows():
                col_key = (row['unit'], row['node'])
                if col_key in unit_output.columns:
                    unit = own(row['process'], 'unit')
                    _add_split(df_dispatch, unit_output[col_key], unit, f"{unit} consumption")

    # Node to unit not in aggregate
    not_agg_node_to_unit = mappings.get_for_scenario('not_in_aggregate_node_to_unit', scenario)
    if not_agg_node_to_unit is not None and not not_agg_node_to_unit.empty:
        entries = not_agg_node_to_unit[not_agg_node_to_unit['group'] == output_node_group]
        unit_input = _slice_scenario_df(results, 'unit_inputNode_dt_ee', scenario)

        if unit_input is not None:
            for _, row in entries.iterrows():
                col_key = (row['unit'], row['node'])
                if col_key in unit_input.columns:
                    # ``unit_inputNode_dt_ee`` is already stored negated (consumption = negative; see
                    # out_flows.py): its negative part is the consumption.  A unit that also produces to the
                    # node keeps both columns (its output above, its consumption here).
                    unit = own(row['process'], 'unit')
                    _add_split(df_dispatch, unit_input[col_key], unit, f"{unit} consumption")

    # Connections not in an aggregate (individual columns).  As with the
    # aggregate path, the two mapping tables are keyed by flow direction
    # while the ward frames are keyed by physical end, so build the unique
    # (connection, node) set across both tables and read each from the frame
    # that holds its node (see _connection_series_at_node).  Dedup prevents
    # double-counting a bidirectional connection (listed in both tables);
    # reading by direction would drop a unidirectional connection whose end
    # and direction don't line up.
    conn_pairs: dict[tuple, None] = {}
    for _key in (
        'not_in_aggregate_connection_to_node',
        'not_in_aggregate_node_to_connection',
    ):
        tbl = mappings.get_for_scenario(_key, scenario)
        if tbl is not None and not tbl.empty:
            for _, row in tbl[tbl['group'] == output_node_group].iterrows():
                conn_pairs[(row['process'], row['node'])] = None
    for process, node in conn_pairs:
        series = _connection_series_at_node(
            conn_left, conn_right, process, node,
        )
        if series is None:
            continue
        connection = own(process, 'connection')
        _add_split(df_dispatch, series, f"{connection} import", f"{connection} export")

    # Built-in storages at the group's nodes (their internal connections are not in the result tables), each
    # by its charge and discharge, unless in a flow group's band.
    _add_storages(df_dispatch, storage_flow, set(nodes_in_group), skip=in_aggregate)

    # NOTE: the ``not_in_aggregate_connection`` ("connection total") table
    # is intentionally NOT rendered here.  It is, by construction, the
    # (group, connection) projection of the two directional sets
    # (connection→node ∪ node→connection; see
    # engine/preprocess/emit/_arc_unions/_node_group_dispatch.py), so every connection it lists is
    # already drawn by the directional paths above.  Rendering it too would
    # double-count each connection's flow.  The engine's authoritative
    # group-flow computation (process_outputs/calc_group_flows.py) likewise
    # consumes only the directional sets, never this total.

    # --- Wholly inside the group: the losses of its connections and units (internal_losses) ---
    frames = _node_frames(results, scenario)
    process_fully_inside = mappings.get_for_scenario('process_fully_inside', scenario)
    if process_fully_inside is not None and not process_fully_inside.empty:
        inside = set(process_fully_inside[process_fully_inside['group'] == output_node_group]['process'])
        loss_sum = pd.Series(0.0, index=time_index)
        conn_losses = _slice_scenario_df(results, 'connection_losses_dt_eee', scenario)
        if conn_losses is not None:
            for col in conn_losses.columns:
                if (col[0] if isinstance(col, tuple) else col) in inside:
                    loss_sum = loss_sum.add(conn_losses[col], fill_value=0)
        # A unit wholly inside: its outputs less its inputs (stored negative) at the group's nodes.
        for name in ('unit_outputNode_dt_ee', 'unit_inputNode_dt_ee'):
            frame = frames.get(name)
            if frame is None:
                continue
            for col in frame.columns:
                if isinstance(col, tuple) and col[0] in inside and col[1] in nodes_in_group:
                    loss_sum = loss_sum.add(frame[col], fill_value=0)
        if loss_sum.abs().sum() > 0:
            df_dispatch['internal_losses'] = loss_sum.reindex(time_index, fill_value=0.0)

    # --- The storage nodes in the group: what they take in and give ---
    _add_storage_nodes(df_dispatch, frames, _storage_nodes(results, scenario, nodes_in_group), time_index)

    # --- Loss of load (upward slack) and excess load (downward slack) ---
    slack_up = frames.get('node_slack_up_dt_e')
    if slack_up is not None:
        slack_filtered = slack_up.loc[:, slack_up.columns.isin(nodes_in_group)]
        if not slack_filtered.empty:
            lol = slack_filtered.sum(axis=1)
            if lol.abs().sum() > 0:
                df_dispatch['LossOfLoad'] = lol
    excess = _excess_load(frames, nodes_in_group)
    if excess is not None:
        df_dispatch['ExcessLoad'] = excess

    # --- Get curtailment ---
    if results.unit_curtailment_outputNode_dt_ee is not None:
        curtail = results.unit_curtailment_outputNode_dt_ee
        if scenario in curtail.columns.get_level_values('scenario'):
            curtail = _scenario_rows(curtail, scenario, results.own_rows('unit_curtailment_outputNode_dt_ee', scenario))
            node_level = 'sink' if 'sink' in curtail.columns.names else 'node'
            curtail_filtered = curtail.loc[:, curtail.columns.get_level_values(node_level).isin(nodes_in_group)]
            if not curtail_filtered.empty:
                curtailed = _per_step(curtail_filtered).sum(axis=1).clip(lower=0)
                if curtailed.abs().sum() > 0:
                    df_dispatch['Curtailed'] = curtailed

    # Build the DataFrame once from the accumulated columns.
    df_dispatch = pd.DataFrame(df_dispatch, index=time_index)

    # --- Order columns (S6) ---
    df_dispatch = _order_dispatch_columns(df_dispatch, plot_name=f"{output_node_group} ({scenario})", config_order=config_order, special_order=special_order)

    # --- Get demand from node_inflow__dt ---
    inflow_series = None
    node_inflow = results.node_inflow__dt

    if node_inflow is not None and not node_inflow.empty:
        if isinstance(node_inflow.columns, pd.MultiIndex):
            if scenario in node_inflow.columns.get_level_values('scenario'):
                inflow_data = _scenario_rows(node_inflow, scenario, results.own_rows('node_inflow__dt', scenario))
                inflow_filtered = inflow_data.loc[:, inflow_data.columns.isin(nodes_in_group)]
                if not inflow_filtered.empty:
                    inflow_series = -_per_step(inflow_filtered).sum(axis=1)
        else:
            inflow_rows = _scenario_rows(node_inflow)
            inflow_filtered = inflow_rows.loc[:, inflow_rows.columns.isin(nodes_in_group)]
            if not inflow_filtered.empty:
                inflow_series = -_per_step(inflow_filtered).sum(axis=1)
    if inflow_series is not None:
        # The demand line is drawn by row position: on the dispatch steps
        inflow_series = inflow_series.reindex(df_dispatch.index)

    return df_dispatch, inflow_series


def prepare_node_dispatch_data(
    results: TimeSeriesResults,
    scenario: str,
    node: str,
    config_order: list[str] | None = None,
    special_order: list[str] | None = None,
) -> tuple[pd.DataFrame | None, pd.Series | None]:
    """Prepare dispatch data for a single node (not a nodeGroup).

    Collects unit outputs/inputs, connection flows, slack (LossOfLoad),
    and demand for the given node.

    *config_order* is the entity stacking order from ``plot_settings.yaml``
    (via ``resolve_dispatch_colors_and_order``); it is threaded into
    ``_order_dispatch_columns`` so the per-node stack follows the picker's
    order, exactly as the nodeGroup path does.  ``None`` keeps the historical
    std-dev fallback ordering.

    *special_order* is the dispatch specials' file order (the picker's
    top-to-bottom order of ``categories.dispatch`` keys); it orders the
    positive- and negative-special slots within their sign group.  ``None``
    keeps the historical hardcoded special order.

    The stacked columns meet the demand line at every step, as in :func:`prepare_dispatch_data`.  ``(None, None)``
    when the scenario has no time steps; an error in the data raises.
    """
    # Get time index (S5)
    time_index = _get_time_index(results, scenario)
    if time_index is None:
        return None, None

    # Accumulate columns in a dict and build the DataFrame once at the end
    # (avoids pandas fragmentation PerformanceWarnings from per-column inserts).
    df_dispatch: dict[str, pd.Series] = {}

    # --- Unit outputs to this node (positive) and inputs from it (negative) ---
    unit_output = _slice_scenario_df(results, 'unit_outputNode_dt_ee', scenario)
    if unit_output is not None:
        for col in unit_output.columns:
            if isinstance(col, tuple) and col[1] == node:
                _add_split(df_dispatch, unit_output[col].clip(lower=0), str(col[0]), f"{col[0]} consumption")
    unit_input = _slice_scenario_df(results, 'unit_inputNode_dt_ee', scenario)
    if unit_input is not None:
        for col in unit_input.columns:
            if isinstance(col, tuple) and col[1] == node:
                # ``unit_inputNode_dt_ee`` is already negated (consumption = negative; see out_flows.py).
                _add_split(df_dispatch, unit_input[col].clip(upper=0), str(col[0]), f"{col[0]} consumption")

    # --- Connections at this node: the leftward frame holds the flow at a connection's left end, the rightward
    # frame at its right end, each signed (into the node positive) ---
    for frame_name in ('connection_leftward_dt_eee', 'connection_rightward_dt_eee'):
        frame = _slice_scenario_df(results, frame_name, scenario)
        if frame is None:
            continue
        for col in frame.columns:
            if isinstance(col, tuple) and col[1] == node:
                _add_split(df_dispatch, frame[col], f"{col[0]} import", f"{col[0]} export")

    frames = _node_frames(results, scenario)
    # --- Built-in storages on this node (charge and discharge) ---
    _add_storages(df_dispatch, frames['storage_node_flow_dt_ee'], {node})
    # --- The node's own storage (node_is_the_storage): what it takes in and gives ---
    _add_storage_nodes(df_dispatch, frames, _storage_nodes(results, scenario, [node]), time_index)

    # --- Loss of load (upward slack) and excess load (downward slack) ---
    slack_up = frames.get('node_slack_up_dt_e')
    if slack_up is not None and node in slack_up.columns:
        lol = slack_up[node]
        if lol.abs().sum() > 0:
            df_dispatch['LossOfLoad'] = lol
    excess = _excess_load(frames, [node])
    if excess is not None:
        df_dispatch['ExcessLoad'] = excess

    # Build the DataFrame once from the accumulated columns.
    df_dispatch = pd.DataFrame(df_dispatch, index=time_index)

    # --- Order columns (S6) ---
    df_dispatch = _order_dispatch_columns(
        df_dispatch, plot_name=f"{node} ({scenario})",
        config_order=config_order, special_order=special_order,
    )

    # --- Get demand from node_inflow__dt ---
    inflow_series = None
    node_inflow = results.node_inflow__dt
    if node_inflow is not None and not node_inflow.empty:
        if isinstance(node_inflow.columns, pd.MultiIndex):
            if scenario in node_inflow.columns.get_level_values('scenario'):
                inflow_data = _scenario_rows(node_inflow, scenario, results.own_rows('node_inflow__dt', scenario))
                if node in inflow_data.columns:
                    inflow_series = -_per_step(inflow_data[node])
        else:
            if node in node_inflow.columns:
                inflow_series = -_per_step(_scenario_rows(node_inflow)[node])
    if inflow_series is not None:
        # The demand line is drawn by row position: on the dispatch steps
        inflow_series = inflow_series.reindex(df_dispatch.index)

    return df_dispatch, inflow_series


# ---------------------------------------------------------------------------
# Node discovery + dispatch-tree structure (Stage 4.4)
# ---------------------------------------------------------------------------

def available_dispatch_nodes(results: TimeSeriesResults) -> list[str]:
    """Return the sorted set of nodes that have dispatch (node-balance) data.

    Mirrors the node universe ``config_builder`` used for ``available_nodes``:
    the ``node`` level of the ``node_d_ep`` (node energy/period balance)
    MultiIndex columns.  This is the same data ``prepare_node_dispatch_data``
    operates on, so every returned node can render an individual node
    dispatch plot.
    """
    node_d_ep = results.node_d_ep
    if node_d_ep is None:
        return []
    cols = node_d_ep.columns
    if isinstance(cols, pd.MultiIndex):
        if 'node' in (cols.names or []):
            return sorted(set(cols.get_level_values('node')))
        # Fall back to positional level 1 ((scenario, node, measure)).
        if cols.nlevels >= 2:
            return sorted(set(cols.get_level_values(1)))
    return []


def build_dispatch_tree(
    group_node_df: pd.DataFrame | None,
    node_groups: list[str],
    available_nodes: list[str],
    ungrouped_label: str = "Ungrouped nodes",
) -> list[tuple[str, list[str]]]:
    """Build the hierarchical dispatch tree structure.

    Parameters
    ----------
    group_node_df:
        nodeGroup→node membership (columns ``group`` and ``node``); may be
        ``None`` or empty.
    node_groups:
        Dispatchable nodeGroups (already filtered) to render as parents, in
        the desired display order.
    available_nodes:
        All nodes that have dispatch data (see
        :func:`available_dispatch_nodes`).
    ungrouped_label:
        Label of the catch-all parent that collects nodes belonging to no
        *displayed* nodeGroup.

    Returns
    -------
    list of ``(parent_label, [child_node, ...])``
        One entry per displayed nodeGroup (children = its member nodes that
        are in *available_nodes*, sorted), followed by a single
        ``(ungrouped_label, [...])`` entry when there are ungrouped nodes.
        A node in several displayed groups appears under each.  The
        "Ungrouped nodes" parent is omitted entirely when empty.
    """
    available_set = set(available_nodes)

    # Map each displayed nodeGroup to its member nodes (restricted to nodes
    # that actually have dispatch data).
    group_members: dict[str, set[str]] = {ng: set() for ng in node_groups}
    grouped_nodes: set[str] = set()
    if (
        group_node_df is not None
        and not group_node_df.empty
        and 'group' in group_node_df.columns
        and 'node' in group_node_df.columns
    ):
        for grp, nd in zip(group_node_df['group'], group_node_df['node']):
            if nd not in available_set:
                continue
            if grp in group_members:
                group_members[grp].add(nd)
                grouped_nodes.add(nd)

    tree: list[tuple[str, list[str]]] = []
    for ng in node_groups:
        tree.append((ng, sorted(group_members[ng])))

    ungrouped = sorted(available_set - grouped_nodes)
    if ungrouped:
        tree.append((ungrouped_label, ungrouped))

    return tree
