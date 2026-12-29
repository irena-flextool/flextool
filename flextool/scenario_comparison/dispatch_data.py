"""What a dispatch plot stacks, for one nodeGroup or node in one scenario.

Public API:
- prepare_dispatch_data      — group-level dispatch (uses DispatchMappings)
- prepare_node_dispatch_data — single-node dispatch

Both return ``(flows, demand)``: the table of the stacked columns (one column level, :data:`FLOW`: the name of what is drawn) and
the demand line, one number per step, on the same rows, the scenario's own steps.

Internal helpers:
- _ScenarioTables         — the result tables of the scenario as series on its steps
- _order_dispatch_columns — validate signs, sort by std dev, reorder (S6)
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable
from pathlib import Path

import polars as pl

from flextool.result_table import ResultTable
from flextool.scenario_comparison.constants import (
    LINE_COLUMNS,
    NEGATIVE_SPECIAL,
    POSITIVE_SPECIAL,
)
from flextool.scenario_comparison.data_models import (
    DISPATCH_TABLES,
    DispatchMappings,
    TimeSeriesResults,
)

#: The column level of a dispatch table: the names of the stacked columns.
FLOW = 'flow'


# ---------------------------------------------------------------------------
# Loading one scenario
# ---------------------------------------------------------------------------

def load_scenario_dispatch_mappings(parquet_base: str | Path, scenario: str) -> DispatchMappings | None:
    """One scenario's dispatch mappings, from the mapping files of ``<parquet_base>/<scenario>/`` only
    (:func:`~flextool.scenario_comparison.dispatch_mappings.combine_dispatch_mappings`: their scenario is the name of the
    folder).  ``None`` when the folder does not exist.
    """
    from flextool.scenario_comparison.dispatch_mappings import combine_dispatch_mappings

    if not (Path(parquet_base) / scenario).is_dir():
        return None
    return combine_dispatch_mappings({scenario: str(parquet_base)}, "")


def load_dispatch_bundle(parquet_base: str | Path, scenario: str) -> tuple[DispatchMappings, TimeSeriesResults] | None:
    """The dispatch mappings and the :data:`DISPATCH_TABLES` of the scenario in ``<parquet_base>/<scenario>/``; ``None`` when the folder
    does not exist."""
    from flextool.scenario_comparison.db_reader import collect_parquet_files, combine_parquet_files

    mappings = load_scenario_dispatch_mappings(parquet_base, scenario)
    if mappings is None:
        return None
    files_by_name = {name: files for name, files in collect_parquet_files({scenario: str(parquet_base)}, output_subdir="").items()
                     if name.removesuffix(".parquet") in DISPATCH_TABLES}
    rows: dict[str, dict[str, pl.DataFrame]] = {}
    tables = combine_parquet_files(files_by_name, num_scenarios=1, row_order=rows)
    return mappings, TimeSeriesResults.from_dict(tables, scenario_rows=rows)


# ---------------------------------------------------------------------------
# The tables of one scenario, step by step
# ---------------------------------------------------------------------------

#: The first of these that the scenario has gives its steps: unit and connection flows, then slack and inflow, so that a
#: nodeGroup with only demand or loss of load has steps too.
_STEPS_FROM = ('unit_outputNode_dt_ee', 'connection_leftward_dt_eee', 'node_slack_up_dt_e', 'node_inflow__dt')
#: The tables whose flows enter or leave a node, by ``(entity, node)``, signed (into the node positive).
_FLOWS_AT_NODES = ('unit_outputNode_dt_ee', 'unit_inputNode_dt_ee', 'connection_leftward_dt_eee', 'connection_rightward_dt_eee',
                   'storage_node_flow_dt_ee')


class _ScenarioTables:
    """The result tables of one scenario, each as ``{column label: its values at the steps}``, read when first asked for; a table
    that the scenario does not have is empty.  An empty cell counts as 0.  *steps*: the scenario's own steps in its order, ``None``
    without any."""

    def __init__(self, results: TimeSeriesResults, scenario: str) -> None:
        self._results, self._scenario = results, scenario
        self._read: dict[str, dict[tuple, pl.Series]] = {}
        found = (results.of_scenario(name, scenario) for name in _STEPS_FROM)
        self.steps: pl.DataFrame | None = next((table.rows for table in found if table is not None), None)

    def __getitem__(self, name: str) -> dict[tuple, pl.Series]:
        if name not in self._read:
            table = self._results.of_scenario(name, self._scenario)
            self._read[name] = {} if table is None else self._columns(table)
        return self._read[name]

    def _columns(self, table: ResultTable) -> dict[tuple, pl.Series]:
        values = table.on_rows(self.steps, missing="empty").values.select(pl.all().fill_null(0.0))
        return dict(zip(table.columns.rows(), values.iter_columns(), strict=True))

    def level(self, name: str, level: str) -> list[str]:
        """The labels of the column level *level* of the table *name*, one per column in the order of :meth:`__getitem__`."""
        table = self._results.of_scenario(name, self._scenario)
        return [] if table is None else table.columns[level].to_list()

    def total(self, series: Iterable[pl.Series]) -> pl.Series:
        """The sum of *series* at each step, 0 without any."""
        out = pl.repeat(0.0, self.steps.height, eager=True)
        for values in series:
            out = out + values
        return out

    def demand(self, nodes: Collection[str]) -> ResultTable | None:
        """The demand of *nodes* (their inflow, negated) at each step, ``None`` when none of them has an inflow table column."""
        inflows = [values for (node,), values in self['node_inflow__dt'].items() if node in nodes]
        return ResultTable.total(self.steps, -self.total(inflows)) if inflows else None


def _connection_series_at_node(tables: _ScenarioTables, process: str, node: str) -> pl.Series | None:
    """Signed net connection flow at *node*, from the correct ward table.

    ``connection_leftward`` / ``connection_rightward`` are keyed by the
    connection's left / right end node respectively (see
    ``calc_connections.py``), each carrying the full signed net flow at that
    end.  A node is the left XOR right end of a given connection, so pick
    whichever table holds it.  The dispatch mapping tables are keyed by flow
    DIRECTION (connection→node / node→connection), which is independent of
    which physical end the node is, so the table must be chosen by the node's
    end — not by the direction table the pair came from — or unidirectional
    connections whose end and direction don't coincide get silently dropped.

    A self-loop connection (same node on both ends) is not a valid topology;
    it would resolve to the left table only.
    """
    names = ('connection_leftward_dt_eee', 'connection_rightward_dt_eee')
    return next((tables[name][process, node] for name in names if (process, node) in tables[name]), None)


def _is_zero(series: pl.Series) -> bool:
    return not (series != 0).any()


def _add(columns: dict[str, pl.Series], name: str, series: pl.Series) -> None:
    """Add *series* to the column *name* of *columns* when it is not all zero."""
    if not _is_zero(series):
        columns[name] = columns[name] + series if name in columns else series


def _add_split(columns: dict[str, pl.Series], series: pl.Series, positive: str, negative: str) -> None:
    """Add the positive part of *series* to column *positive* and its negative part to *negative* of *columns*."""
    _add(columns, positive, series.clip(lower_bound=0.0))
    _add(columns, negative, series.clip(upper_bound=0.0))


def _add_storages(columns: dict[str, pl.Series], tables: _ScenarioTables, nodes: Collection[str],
                  skip: Collection[tuple] = frozenset()) -> None:
    """The built-in storages at *nodes* (``storage_node_flow_dt_ee``: their net flow at their node, columns
    ``(storage, node)``) as ``<storage> discharge`` (into the node) and ``<storage> charge`` (the draw from it),
    except the ``(storage, node)`` pairs in *skip* (in a flow group's band)."""
    for (storage, node), series in tables['storage_node_flow_dt_ee'].items():
        if node in nodes and (storage, node) not in skip:
            _add_split(columns, series, f"{storage} discharge", f"{storage} charge")


def _add_storage_nodes(columns: dict[str, pl.Series], tables: _ScenarioTables, nodes: Collection[str]) -> None:
    """Each of *nodes* that is a storage itself (``node_is_the_storage``) as ``<storage> discharge`` (what it gives to the rest of
    the model) and ``<storage> charge`` (what it takes in: its state change and self-discharge), so a stack that holds the
    node meets the demand line (:func:`_net_flow_into`).

    The state of such a node is in ``storage_state_dt_e`` under the node's name.  A built-in storage (its flows at its node in
    ``storage_node_flow_dt_ee``) is not one: its state node is internal, and :func:`_add_storages` draws its charge and discharge."""
    storages = {label[0] for label in tables['storage_state_dt_e']} - {label[0] for label in tables['storage_node_flow_dt_ee']}
    for node in nodes:
        if node in storages:
            _add_split(columns, -_net_flow_into(node, tables), f"{node} discharge", f"{node} charge")


def _net_flow_into(node: str, tables: _ScenarioTables) -> pl.Series:
    """Everything that enters *node* per step from the rest of the model: the unit outputs into it, the unit inputs
    from it (stored negative), the connections and built-in storages at it (into the node positive), its inflow
    (demand negative), its upward slack and less its downward slack.  At a storage node this is what its storage
    takes in: the change of its state plus its self-discharge (the node's balance)."""
    parts = [series for name in _FLOWS_AT_NODES for (_, at), series in tables[name].items() if at == node]
    for name, sign in (('node_inflow__dt', 1.0), ('node_slack_up_dt_e', 1.0), ('node_slack_down_dt_e', -1.0)):
        if (node,) in tables[name]:
            parts.append(sign * tables[name][node,])
    return tables.total(parts)


def _add_slacks(columns: dict[str, pl.Series], tables: _ScenarioTables, nodes: Collection[str]) -> None:
    """The loss of load of *nodes* (their upward slack) and their excess load (the downward slack, negative: energy that the
    balance throws away)."""
    for column, name, sign in (('LossOfLoad', 'node_slack_up_dt_e', 1.0), ('ExcessLoad', 'node_slack_down_dt_e', -1.0)):
        slacks = [series for (node,), series in tables[name].items() if node in nodes]
        if slacks:
            _add(columns, column, sign * tables.total(slacks))


def _dispatch_table(columns: dict[str, pl.Series], tables: _ScenarioTables) -> ResultTable:
    return _table_of(columns, tables.steps, FLOW)


def _table_of(columns: dict[str, pl.Series], rows: pl.DataFrame, level: str) -> ResultTable:
    """The table of the series *columns* on *rows*, their names in the column level *level*."""
    return ResultTable(rows, pl.DataFrame({level: list(columns)}, schema={level: pl.String}),
                       pl.DataFrame([series.alias(f"c{i}") for i, series in enumerate(columns.values())]))


def _resolve_special_slots(
    special_order: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Return ``(pos_special_list, neg_special_list)`` in stacking LIST order.

    *special_order* is the dispatch specials' file order — i.e. the picker
    dialog's top-to-bottom order of ``categories.dispatch`` keys, which is
    **visual top-to-bottom** in the rendered stack.  The two returned lists are
    in the order in which the columns are stacked (``ordered_cols``, the LIST
    order), which is NOT the same as visual order for both signs:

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


def spread_of(values: pl.Series) -> float | None:
    """The std dev of a column of a dispatch table, to order the columns by it; None with a single step.  Rounded to the ninth digit
    of the largest value: the std dev of a constant column is rounding noise (1e-15 of the value, not 0), which
    would order such columns by chance instead of by name."""
    std, size = values.std(), values.abs().max()
    if not std or not size:
        return std
    digit = 10.0 ** (math.floor(math.log10(size)) - 9)
    return round(std / digit) * digit


def _order_dispatch_columns(
    df: ResultTable,
    plot_name: str = "",
    config_order: list[str] | None = None,
    special_order: list[str] | None = None,
) -> ResultTable:
    """Validate signs, sort columns, return the reordered table.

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

    level = df.columns.columns[0]
    columns: dict[str, pl.Series] = dict(zip(df.columns[level], df.values.iter_columns(), strict=True))

    def _spread(col: str, name: str) -> tuple[float, str]:
        """The sort key of a column whose place no list gives: its std dev, then *name*, so that columns with the same std
        dev have one order.  A single step has no std dev: the columns stay as they are."""
        std = spread_of(columns[col])
        return (0.0, "") if std is None else (std, name)

    positive_cols: list[str] = []
    negative_cols: list[str] = []
    # Entities split into BOTH a ``_pos`` and a ``_neg`` half (bidirectional
    # flows) — their halves later hug the zero axis (see mixed-entity block
    # after the sign classification loop).
    mixed_bases: list[str] = []
    plot_label = f" in '{plot_name}'" if plot_name else ""

    for col, series in list(columns.items()):
        if col in LINE_COLUMNS:
            continue
        has_pos = (series > 0).any()
        has_neg = (series < 0).any()

        if has_pos and has_neg:
            print(f"  Note: Column '{col}' has mixed positive/negative values{plot_label}"
                  f" - splitting into {col}_pos and {col}_neg")
            columns[f"{col}_pos"] = series.clip(lower_bound=0.0)
            columns[f"{col}_neg"] = series.clip(upper_bound=0.0)
            positive_cols.append(f"{col}_pos")
            negative_cols.append(f"{col}_neg")
            mixed_bases.append(col)
            del columns[col]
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
    # axis: the first column of each sign sits against 0).  This overrides config/std ordering for the split halves so the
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
        return (1, 0, *_spread(f"{base}_pos", base))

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
        # secondary key (_spread).
        remaining_neg.sort(key=lambda c: _spread(c, c))
        remaining_pos.sort(key=lambda c: _spread(c, c))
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

        pos_regular.sort(key=lambda c: _spread(c, c))
        neg_regular.sort(key=lambda c: _spread(c, c))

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
    if 'Curtailed' in columns:
        ordered_cols.append('Curtailed')

    return _table_of({col: columns[col] for col in ordered_cols or columns}, df.rows, level)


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
) -> tuple[ResultTable | None, ResultTable | None]:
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
    def members(field: str, *levels: str) -> list[tuple[str, ...]]:
        """The members of the mapping *field* that the group has in the scenario, by their *levels*."""
        labels = mappings.get_for_scenario(field, scenario)
        if labels is None:
            return []
        absent = [level for level in ('group', *levels) if level not in labels.columns]
        if absent:
            raise KeyError(f"the dispatch mapping '{field}' of {scenario} has no level {absent[0]!r}, but {labels.columns}")
        return labels.filter(pl.col('group') == output_node_group).select(levels or 'group').rows()

    nodes_in_group = [node for node, in members('group_node', 'node')]
    if not members('dispatch_groups') or not nodes_in_group:
        return None, None
    tables = _ScenarioTables(results, scenario)
    if tables.steps is None:
        return None, None

    columns: dict[str, pl.Series] = {}
    bands_of = {field: list(dict.fromkeys(band for band, in members(field, 'group_aggregate'))) for field in (
        'processGroup_Unit_to_group', 'processGroup_Group_to_unit', 'processGroup_Connection')}

    # --- The bands of units: their outputs to the nodes in the group, then their inputs from them (stored negative) ---
    for bands, field, name in (('processGroup_Unit_to_group', 'processGroup_unit_to_node_members', 'unit_outputNode_dt_ee'),
                               ('processGroup_Group_to_unit', 'processGroup_node_to_unit_members', 'unit_inputNode_dt_ee')):
        flows = tables[name]
        of_bands = members(field, 'group_aggregate', 'unit', 'node') if bands_of[bands] and flows else []
        outputs = set(columns)
        for band in bands_of[bands]:
            flow = tables.total(flows[unit, node] for of, unit, node in of_bands if of == band and (unit, node) in flows)
            # A band that already has its outputs keeps them: what its units take is "Charge", so that both are visible.
            _add(columns, 'Charge' if band in outputs else band, flow)

    # --- The bands of connections: each (connection or storage, node) pair once, whichever of the two directions lists it (one
    # listed in both would count twice), from the table that holds its node (_connection_series_at_node) ---
    listed = [row for field in ('processGroup_connection_to_node_members', 'processGroup_node_to_connection_members')
              for row in (members(field, 'group_aggregate', 'process', 'node', 'connection') if bands_of['processGroup_Connection'] else [])]
    storages = {(process, node): connection for _, process, node, connection in listed}
    # A storage among the pairs of the bands has no columns of its own.
    in_aggregate: set[tuple] = set()
    for band in bands_of['processGroup_Connection']:
        pairs = dict.fromkeys((process, node) for of, process, node, _ in listed if of == band)
        flows = [_connection_series_at_node(tables, *pair) for pair in pairs]
        # A pair without a connection is a built-in storage, whose own name is in the level "connection": its net flow at the node has the signs of a
        # connection (discharge into the node positive).
        stored = [(storages[process, node], node) for (process, node), flow in zip(pairs, flows, strict=True) if flow is None]
        in_aggregate.update(stored)
        flows += [tables['storage_node_flow_dt_ee'].get(pair) for pair in stored]
        # The band's net flow into the group, as its import and export (the PNG plot's wording).
        _add_split(columns, tables.total(flow for flow in flows if flow is not None), f"{band} import", f"{band} export")

    # --- Flows outside the bands (individual columns) ---
    # A flow outside the bands whose name is a band's (a unit named as a flow group) gets its kind added, so
    # that the two stay apart.
    all_bands = {band for bands in bands_of.values() for band in bands}

    def own(name: str, kind: str) -> str:
        return f"{name} ({kind})" if name in all_bands else name

    # What a unit gives to a node, then what it takes (stored negative): a unit that does both at a node keeps both columns.
    for field, name in (('not_in_aggregate_unit_to_node', 'unit_outputNode_dt_ee'),
                        ('not_in_aggregate_node_to_unit', 'unit_inputNode_dt_ee')):
        for process, unit, node in members(field, 'process', 'unit', 'node'):
            if (unit, node) in tables[name]:
                column = own(process, 'unit')
                _add_split(columns, tables[name][unit, node], column, f"{column} consumption")

    # Connections, each (connection, node) pair once, as in the bands.
    pairs = dict.fromkeys(pair for field in ('not_in_aggregate_connection_to_node', 'not_in_aggregate_node_to_connection')
                          for pair in members(field, 'process', 'node'))
    for process, node in pairs:
        series = _connection_series_at_node(tables, process, node)
        if series is not None:
            column = own(process, 'connection')
            _add_split(columns, series, f"{column} import", f"{column} export")

    # Built-in storages at the group's nodes (their internal connections are not in the result tables), each
    # by its charge and discharge, unless in a flow group's band.
    _add_storages(columns, tables, nodes_in_group, skip=in_aggregate)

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
    inside = {process for process, in members('process_fully_inside', 'process')}
    if inside:
        losses = [series for label, series in tables['connection_losses_dt_eee'].items() if label[0] in inside]
        # A unit wholly inside: its outputs less its inputs (stored negative) at the group's nodes.
        losses += [series for name in ('unit_outputNode_dt_ee', 'unit_inputNode_dt_ee')
                   for (unit, node), series in tables[name].items() if unit in inside and node in nodes_in_group]
        _add(columns, 'internal_losses', tables.total(losses))

    # --- The storage nodes in the group: what they take in and give ---
    _add_storage_nodes(columns, tables, nodes_in_group)
    _add_slacks(columns, tables, nodes_in_group)

    # --- Curtailment ---
    curtailments = tables['unit_curtailment_outputNode_dt_ee'].values()
    curtailed = [series for node, series in zip(tables.level('unit_curtailment_outputNode_dt_ee', 'sink'), curtailments)
                 if node in nodes_in_group]
    _add(columns, 'Curtailed', tables.total(curtailed).clip(lower_bound=0.0))

    flows = _order_dispatch_columns(_dispatch_table(columns, tables), plot_name=f"{output_node_group} ({scenario})",
                                    config_order=config_order, special_order=special_order)
    return flows, tables.demand(nodes_in_group)


def prepare_node_dispatch_data(
    results: TimeSeriesResults,
    scenario: str,
    node: str,
    config_order: list[str] | None = None,
    special_order: list[str] | None = None,
) -> tuple[ResultTable | None, ResultTable | None]:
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
    tables = _ScenarioTables(results, scenario)
    if tables.steps is None:
        return None, None

    columns: dict[str, pl.Series] = {}
    # --- Unit outputs to this node (positive) and inputs from it (negative: ``unit_inputNode_dt_ee`` is stored negated, see
    # out_flows.py) ---
    for (unit, at), series in tables['unit_outputNode_dt_ee'].items():
        if at == node:
            _add(columns, unit, series.clip(lower_bound=0.0))
    for (unit, at), series in tables['unit_inputNode_dt_ee'].items():
        if at == node:
            _add(columns, f"{unit} consumption", series.clip(upper_bound=0.0))

    # --- Connections at this node: the leftward table holds the flow at a connection's left end, the rightward
    # table at its right end, each signed (into the node positive) ---
    for name in ('connection_leftward_dt_eee', 'connection_rightward_dt_eee'):
        for (connection, at), series in tables[name].items():
            if at == node:
                _add_split(columns, series, f"{connection} import", f"{connection} export")

    # --- Built-in storages on this node, and the node's own storage (node_is_the_storage) ---
    _add_storages(columns, tables, [node])
    _add_storage_nodes(columns, tables, [node])
    _add_slacks(columns, tables, [node])

    flows = _order_dispatch_columns(_dispatch_table(columns, tables), plot_name=f"{node} ({scenario})",
                                    config_order=config_order, special_order=special_order)
    return flows, tables.demand([node])


# ---------------------------------------------------------------------------
# Node discovery + dispatch-tree structure (Stage 4.4)
# ---------------------------------------------------------------------------

def available_dispatch_nodes(results: TimeSeriesResults) -> list[str]:
    """The nodes that have dispatch (node-balance) data, sorted: those of ``node_d_ep`` (the energy balance per period).  Every one
    can be drawn by :func:`prepare_node_dispatch_data`."""
    return [] if results.node_d_ep is None else sorted(set(results.node_d_ep.columns['node']))


def build_dispatch_tree(
    group_node_df: pl.DataFrame | None,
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
    if group_node_df is not None:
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
