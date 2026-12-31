"""The column → unit resolver: :class:`UnitContext` and its file, :class:`FooterUnits`, the unit sources of the
tables, ``resolve_columns``, ``row_units`` and ``derive_column_meta``.

Part of :mod:`flextool.process_outputs._output_meta` (see the package docstring).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from flextool import units_of_measure as uom
from flextool.units_of_measure import UnitSource, UnitSourceKind

from flextool.process_outputs._output_meta._dims import (
    OUTPUT_DIMS,
    is_dimension,
)
from flextool.process_outputs._output_meta._transforms import (
    ColumnMeta,
    DOCS_ANCHOR,
    FORMULA_OVERRIDE,
    OUTPUT_TRANSFORM,
    Semantics,
    Transform,
)


# ── Column → unit resolver ──────────────────────────────────────────────────
# One function gives the unit of every column of a result table; the parquet footer, the Excel sheets, the CSV
# sidecars (``units.csv``, ``datapackage.json``), the results-database descriptions and the plot labels all
# read it, so they cannot disagree.

#: The name of the column level that a scenario comparison puts above the table's own column levels.
SCENARIO_LEVEL = "scenario"
#: The display word of a measure that has no unit (a share, a capacity factor), as in the results database.
UNITLESS = "per unit"


#: The file of a scenario's parquet folder that holds its :class:`UnitContext` when some node is not MWh (absent
#: = every node is MWh).  Written or deleted by every non-replay ``write_outputs`` call; read only by replays.
UNIT_CONTEXT_FILE = "_unit_context.json"
#: The format version of :data:`UNIT_CONTEXT_FILE`.
UNIT_CONTEXT_VERSION = 1


@dataclass(frozen=True)
class UnitContext:
    """What the units of one scenario's result columns can depend on beyond the table itself.

    ``node_units`` maps a node to its amount unit (``node.unit_of_measure``; only the nodes that are not MWh, see
    :func:`flextool.units_of_measure.read_node_units`).  ``capacity_nodes`` maps a unit to its capacity-side nodes
    (its output nodes with a non-zero ``conversion_flow_coeff``, in arc order, else its input nodes),
    ``shared_capacity`` names the units whose outputs share the capacity
    (:func:`flextool.units_of_measure.shares_capacity`), ``connection_nodes`` maps a connection to its two ends,
    ``group_nodes`` a nodeGroup to its member nodes, ``flowgroup_nodes`` a flowGroup to the nodes of its arcs,
    ``storage_nodes`` a storage to its node (``storage__node``) and ``storage_units`` a storage to its own
    ``unit_of_measure`` (the explicit ones; a storage without one is in its node's unit).
    :data:`UNIT_SOURCE` says which of them a table's unit comes from.  A context without ``node_units`` gives
    the default units, except that ``entity_annuity_d_p`` tells its storage nodes (CUR per amount, ``CUR/MWh``)
    from its units and connections (CUR per rate, ``CUR/MW``) whenever the context knows the units and
    connections (:func:`_follows_nodes`).  ``footer`` holds the units a writer already resolved
    (:class:`FooterUnits`, set by :func:`replay_unit_context`); a replay reads them first.  Holds dicts, so it is
    not hashable: do not key a cache on it."""

    node_units: Mapping[str, str] = field(default_factory=dict)
    capacity_nodes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    shared_capacity: frozenset[str] = frozenset()
    group_nodes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    connection_nodes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    flowgroup_nodes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    storage_nodes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    storage_units: Mapping[str, str] = field(default_factory=dict)
    footer: "FooterUnits | None" = field(default=None, compare=False)

    @property
    def is_default(self) -> bool:
        """Whether every node and storage is MWh (the units are then exactly the transforms' default units)."""
        return not self.node_units and not any(not uom.is_default(u) for u in self.storage_units.values())

    def to_json(self) -> dict:
        """The context as the JSON object of :data:`UNIT_CONTEXT_FILE` (sorted, so the file is deterministic)."""
        def nodes(m: Mapping[str, tuple[str, ...]]) -> dict[str, list[str]]:
            return {k: list(m[k]) for k in sorted(m)}
        return {
            "version": UNIT_CONTEXT_VERSION,
            "node_units": {k: self.node_units[k] for k in sorted(self.node_units)},
            "capacity_nodes": nodes(self.capacity_nodes),
            "shared_capacity": sorted(self.shared_capacity),
            "connection_nodes": nodes(self.connection_nodes),
            "group_nodes": nodes(self.group_nodes),
            "flowgroup_nodes": nodes(self.flowgroup_nodes),
            "storage_nodes": nodes(self.storage_nodes),
            "storage_units": {k: self.storage_units[k] for k in sorted(self.storage_units)},
        }

    @classmethod
    def from_json(cls, data: Mapping) -> "UnitContext":
        """The context of a :meth:`to_json` object (missing maps read as empty)."""
        def nodes(key: str) -> dict[str, tuple[str, ...]]:
            return {str(k): tuple(str(n) for n in v) for k, v in (data.get(key) or {}).items()}
        return cls(
            node_units={str(k): str(v) for k, v in (data.get("node_units") or {}).items()},
            capacity_nodes=nodes("capacity_nodes"),
            shared_capacity=frozenset(str(u) for u in data.get("shared_capacity") or ()),
            group_nodes=nodes("group_nodes"),
            connection_nodes=nodes("connection_nodes"),
            flowgroup_nodes=nodes("flowgroup_nodes"),
            storage_nodes=nodes("storage_nodes"),
            storage_units={str(k): str(v) for k, v in (data.get("storage_units") or {}).items()},
        )


def write_unit_context(parquet_dir: str, ctx: "UnitContext | None") -> None:
    """Write :data:`UNIT_CONTEXT_FILE` into *parquet_dir* when *ctx* has a node that is not MWh, else delete the
    file (a run whose nodes are all MWh again must not leave a stale context behind).  The folder is created only
    when there is something to write."""
    import json
    import os

    path = os.path.join(parquet_dir, UNIT_CONTEXT_FILE)
    if ctx is None or ctx.is_default:
        if os.path.exists(path):
            os.remove(path)
        return
    os.makedirs(parquet_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(ctx.to_json(), fh, indent=1)


class FooterUnits:
    """The units the writer resolved into the parquet footers of one scenario folder (``units`` of each column
    and ``flextool_row_units``), read from a table's file on first use.  A replay takes a table's units from
    here before it resolves them again, so a replay shows what the run wrote (one source of the units)."""

    def __init__(self, parquet_dir) -> None:
        import os

        self._dir = str(parquet_dir)
        self._cache: dict[str, "tuple[dict[str, str], dict | None] | None"] = {}
        self._exists = os.path.isdir(self._dir)

    def table(self, output_key: str) -> "tuple[dict[str, str], dict | None] | None":
        """``({column: unit}, row units or None)`` of *output_key*'s footer, ``None`` without a file or units."""
        if output_key in self._cache:
            return self._cache[output_key]
        found = None
        if self._exists:
            import os

            path = os.path.join(self._dir, f"{output_key}.parquet")
            if os.path.isfile(path):
                from flextool.lean_parquet import read_lean_parquet_column_meta, read_lean_parquet_row_units
                try:
                    meta = read_lean_parquet_column_meta(path)
                    rows = read_lean_parquet_row_units(path)
                except Exception:  # noqa: BLE001 - an unreadable footer: resolve the units instead
                    meta, rows = None, None
                if meta:
                    found = ({str(k): str(v.get("unit", "")) for k, v in meta.items() if isinstance(v, dict)}, rows)
        self._cache[output_key] = found
        return found


def replay_unit_context(parquet_dir) -> UnitContext:
    """The :class:`UnitContext` of a replay of the scenario folder *parquet_dir*: its
    :data:`UNIT_CONTEXT_FILE` (an empty context without one) with the folder's footers
    (:class:`FooterUnits`), so the replayed units are those the run wrote."""
    from dataclasses import replace

    ctx = load_unit_context(parquet_dir) or UnitContext()
    return replace(ctx, footer=FooterUnits(parquet_dir))


def _footer_of(ctx, output_key: str) -> "tuple[dict[str, str], dict | None] | None":
    """The written units of *output_key* in the footer of *ctx* (one context), ``None`` without them."""
    footer = getattr(ctx, "footer", None) if ctx is not None else None
    return footer.table(output_key) if footer is not None else None


def _leaf_name(label: tuple, scen_pos: "int | None") -> str:
    """The footer key of a column: ``str`` of its label without the comparison ``scenario`` level (a one-level
    label as its value, as the writer keyed it)."""
    leaf = label if scen_pos is None else label[:scen_pos] + label[scen_pos + 1:]
    return str(leaf[0]) if len(leaf) == 1 else str(tuple(leaf))


def load_unit_context(parquet_dir) -> "UnitContext | None":
    """The :class:`UnitContext` of a scenario's parquet folder, ``None`` when it has no
    :data:`UNIT_CONTEXT_FILE` (every node is MWh) or the file cannot be read."""
    import json
    import logging
    import os

    path = os.path.join(str(parquet_dir), UNIT_CONTEXT_FILE)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return UnitContext.from_json(json.load(fh))
    except (OSError, ValueError, AttributeError) as exc:
        logging.warning("Could not read %s (%s): the units are shown for MWh nodes.", path, exc)
        return None


_U = UnitSourceKind

#: Where the unit of a result table that follows its nodes' ``unit_of_measure`` comes from: the level that
#: carries the node(s) and how (:class:`flextool.units_of_measure.UnitSource`).  A ``node`` level beats the
#: "connection -> both ends" rule (``connection_leftward_*`` take the unit of their node).  Every table with a
#: power or energy unit is here or in :data:`DEFAULT_UNITS_ONLY` (pinned by a registry test).  An
#: ``entity`` level (``entity_annuity_d_p``) is read by class: a connection, else a unit, else a node; a node and
#: a unit of the same name cannot be told apart there.
UNIT_SOURCE: dict[str, UnitSource] = {
    "entity_annuity_d_p": UnitSource("entity", _U.ENTITY_BY_CLASS),
    "unit_outputNode_dt_ee": UnitSource("node", _U.NODE),
    "unit_outputNode_d_ee": UnitSource("node", _U.NODE),
    "unit_inputNode_dt_ee": UnitSource("node", _U.NODE),
    "unit_inputNode_d_ee": UnitSource("node", _U.NODE),
    "connection_dt_eee": UnitSource("process", _U.CONNECTION_ENDS),
    "connection_d_eee": UnitSource("process", _U.CONNECTION_ENDS),
    "connection_leftward_dt_eee": UnitSource("node", _U.NODE),
    "connection_leftward_d_eee": UnitSource("node", _U.NODE),
    "connection_rightward_dt_eee": UnitSource("node", _U.NODE),
    "connection_rightward_d_eee": UnitSource("node", _U.NODE),
    "connection_losses_dt_eee": UnitSource("process", _U.CONNECTION_ENDS),
    "connection_losses_d_eee": UnitSource("process", _U.CONNECTION_ENDS),
    "node_dt_ep": UnitSource("node", _U.NODE),
    "node_ramp_envelope_dt_ep": UnitSource("node", _U.NODE),
    "nodeGroup_ramp_envelope_dt_gp": UnitSource("group", _U.GROUP_MEMBERS),
    "node_d_ep": UnitSource("node", _U.NODE),
    "storage_state_dt_e": UnitSource("storage", _U.STORAGE),
    "storage_state_rp_dt_e": UnitSource("storage", _U.STORAGE),
    "storage_plan_dt_ep": UnitSource("storage", _U.STORAGE, side="parameter"),
    "storage_usage_dt_e": UnitSource("storage", _U.STORAGE),
    "storage_flow_dt_ep": UnitSource("storage", _U.STORAGE, side="parameter"),
    "storage_flow_d_ep": UnitSource("storage", _U.STORAGE, side="parameter"),
    "storage_node_flow_dt_ee": UnitSource("node", _U.NODE),
    "storage_node_flow_d_eep": UnitSource("node", _U.NODE),
    "storage_slack_up_dt_e": UnitSource("storage", _U.STORAGE),
    "storage_slack_down_dt_e": UnitSource("storage", _U.STORAGE),
    "storage_slack_up_d_e": UnitSource("storage", _U.STORAGE),
    "storage_slack_down_d_e": UnitSource("storage", _U.STORAGE),
    "node_inflow__dt": UnitSource("node", _U.NODE),
    "node_prices_dt_e": UnitSource("node", _U.NODE),
    "market_prices_dt_e": UnitSource("node", _U.NODE),
    # The fixed arcs feed their sink node (a unit without an output: its sink is the unit, the default unit).
    "market_flow_dt_eee": UnitSource("sink", _U.NODE),
    "market_imbalance_flow_dt_eee": UnitSource("sink", _U.NODE),
    "node_prices_d_e": UnitSource("node", _U.NODE),
    "node_slack_up_dt_e": UnitSource("node", _U.NODE),
    "node_slack_down_dt_e": UnitSource("node", _U.NODE),
    "node_slack_up_d_e": UnitSource("node", _U.NODE),
    "node_slack_down_d_e": UnitSource("node", _U.NODE),
    "nodeGroup_flows_dt_g": UnitSource("group", _U.GROUP_MEMBERS),
    "nodeGroup_flows_d_g": UnitSource("group", _U.GROUP_MEMBERS),
    "nodeGroup_flows_dt_gpe": UnitSource("group", _U.GROUP_MEMBERS),
    "nodeGroup_flows_d_gpe": UnitSource("group", _U.GROUP_MEMBERS),
    "nodeGroup_gdt_p": UnitSource("group", _U.GROUP_MEMBERS, row=True),
    "nodeGroup_gd_p": UnitSource("group", _U.GROUP_MEMBERS, row=True),
    "nodeGroup_g_p": UnitSource("group", _U.GROUP_MEMBERS, row=True),
    "unit_VRE_potential_outputNode_dt_ee": UnitSource("sink", _U.NODE),
    "unit_VRE_potential_outputNode_d_ee": UnitSource("sink", _U.NODE),
    "unit_curtailment_outputNode_dt_ee": UnitSource("sink", _U.NODE),
    "unit_curtailment_outputNode_d_ee": UnitSource("sink", _U.NODE),
    "unit_ramp_inputs_dt_ee": UnitSource("source", _U.NODE),
    "unit_ramp_outputs_dt_ee": UnitSource("sink", _U.NODE),
    "unit_startup_energy_dt_ee": UnitSource("node", _U.NODE),
    "unit_startup_energy_d_ee": UnitSource("node", _U.NODE),
    "unit_capacity_ed_p": UnitSource("unit", _U.CAPACITY_SIDE, row=True),
    "connection_capacity_ed_p": UnitSource("connection", _U.CONNECTION_ENDS, row=True),
    "storage_capacity_ed_p": UnitSource("storage", _U.STORAGE, row=True),
    "storage_flow_capacity_ed_p": UnitSource("storage", _U.STORAGE, row=True),
    "unit_cohort_capacity_ed_p": UnitSource("unit", _U.CAPACITY_SIDE, row=True),
    "connection_cohort_capacity_ed_p": UnitSource("connection", _U.CONNECTION_ENDS, row=True),
    "storage_cohort_capacity_ed_p": UnitSource("storage", _U.STORAGE, row=True),
    "unit_retirement_ed_p": UnitSource("unit", _U.CAPACITY_SIDE, row=True),
    "connection_retirement_ed_p": UnitSource("connection", _U.CONNECTION_ENDS, row=True),
    "storage_retirement_ed_p": UnitSource("storage", _U.STORAGE, row=True),
    "dual_invest_effective_unit_d_e": UnitSource("entity", _U.CAPACITY_SIDE),
    "dual_invest_effective_connection_d_e": UnitSource("entity", _U.CONNECTION_ENDS),
    "dual_invest_effective_storage_d_e": UnitSource("storage", _U.STORAGE),
    "flowGroup_gd_p": UnitSource("group", _U.FLOWGROUP_ARCS, row=True),
    "flowGroup_gd_t": UnitSource("group", _U.FLOWGROUP_ARCS, row=True),
}

#: Tables with a power or energy unit that stay in MW / MWh whatever their nodes' ``unit_of_measure``: reserves,
#: inertia, non-synchronous share and the capacity margin are power features (the input validators warn about a
#: member node that is not MWh).  The resolver must consult this set before it fills a template from a node or
#: group level (several of them use templated transforms such as RATE).
DEFAULT_UNITS_ONLY: frozenset[str] = frozenset({
    # The flow groups' compliance fees: a flow group mixes the arcs of several nodes; its limits are in MW.
    "flowGroup_fee_dt_glstp",
    "flowGroup_fee_d_glstp",
    # The profiles' compliance fees: the part of a deviation that is reserve is in MW, as the reserves.
    "profile_fee_dt_eefstp",
    "profile_fee_d_eefstp",
    "reserve_prices_dt_ppg",
    "process_reserve_upDown_node_dt_eppe",
    "market_reserve_dt_eppe",
    "market_imbalance_reserve_dt_eppe",
    "process_reserve_average_d_eppe",
    "nodeGroup_inertia_dt_g",
    "nodeGroup_unit_node_inertia_dt_gee",
    "nodeGroup_inertia_largest_flow_dt_g",
    "nodeGroup_slack_capacity_margin_d_g",
    "nodeGroup_capacity_margin_d_g",
    "nodeGroup_capacity_margin_entity_d_g",
    "nodeGroup_slack_inertia_dt_g",
    "nodeGroup_slack_inertia_d_g",
    "nodeGroup_slack_nonsync_dt_g",
    "nodeGroup_slack_nonsync_d_g",
    "nodeGroup_slack_reserve_dt_eeg",
    "nodeGroup_slack_reserve_d_eeg",
    "nodeGroup_reserve_dt_eegp",
    "nodeGroup_reserve_d_eegp",
    "nodeGroup_reserve_provider_dt_eegee",
    # The lines of a DC power flow carry power.
    "n_1_loading_dt_e",
    "n_1_loading_d_e",
    "n_1_lost_dt_e",
    "n_1_lost_d_e",
})


def _column_labels(columns) -> tuple[list[tuple], list | None]:
    """``(labels, level_names)`` of *columns*: every label as a tuple (one element per column level) and the
    level names when *columns* names its levels."""
    names = getattr(columns, "names", None)
    labels = [c if isinstance(c, tuple) else (c,) for c in columns]
    if names is not None and all(n is None for n in names):
        names = None
    return labels, (list(names) if names is not None else None)


def _label_level(output_key: str, n_levels: int, level_names) -> int:
    """The position of the column level whose labels a mixed-unit table's map is keyed by.

    The map labels are on the table's innermost declared column level (``parameter`` / ``quantity`` in
    :data:`OUTPUT_DIMS`).  The level is found by its name when the columns name their levels, else by its
    position below an optional leading ``scenario`` level, so an entity or group that happens to be named like
    a map label is never read as one."""
    dims = OUTPUT_DIMS.get(output_key)
    declared = dims.columns if dims is not None else ()
    if level_names is not None and declared and declared[-1] in level_names:
        return list(level_names).index(declared[-1])
    return n_levels - 1


def _scenario_level(output_key: str, n_levels: int, level_names) -> int | None:
    """The position of the comparison's ``scenario`` column level, or ``None`` when there is none."""
    if level_names is not None:
        return list(level_names).index(SCENARIO_LEVEL) if SCENARIO_LEVEL in level_names else None
    dims = OUTPUT_DIMS.get(output_key)
    if dims is not None and dims.columns and n_levels == len(dims.columns) + 1:
        return 0
    return None


def _context_for(ctx, scenario) -> "UnitContext | None":
    """The :class:`UnitContext` of one column: *ctx* itself, or its entry for the column's scenario."""
    if ctx is None or isinstance(ctx, UnitContext):
        return ctx
    return ctx.get(scenario) if scenario is not None else None


def _any_node_units(ctx) -> bool:
    """Whether *ctx* (one context or one per scenario) has a node that is not MWh."""
    if ctx is None:
        return False
    if isinstance(ctx, UnitContext):
        return not ctx.is_default
    return any(c is not None and not c.is_default for c in ctx.values())


def _follows_nodes(output_key: str, tf: Transform, ctx: "UnitContext | None") -> bool:
    """Whether the unit of a column of *output_key* that underwent *tf* follows its nodes in *ctx*: the transform
    has a template, the table is in :data:`UNIT_SOURCE` and not in :data:`DEFAULT_UNITS_ONLY` (checked first:
    the power features stay MW whatever their nodes), and the context has a node that is not MWh.

    Also with every node MWh, a table of entities by class (``entity_annuity_d_p``: storage nodes, units and
    connections in one table) follows when the context knows the units and connections: a storage node's
    capacity is an amount, so its cost is per amount (``CUR/MWh``); a unit's or connection's capacity is a
    rate, so its cost is per rate (``CUR/MW``)."""
    if ctx is None or not tf.template or output_key in DEFAULT_UNITS_ONLY or output_key not in UNIT_SOURCE:
        return False
    if not ctx.is_default:
        return True
    return (bool(tf.node_template) and UNIT_SOURCE[output_key].kind is _U.ENTITY_BY_CLASS
            and bool(ctx.capacity_nodes or ctx.connection_nodes))


def entity_unit(tf: Transform, kind: UnitSourceKind, value, ctx: UnitContext) -> str:
    """The unit of a quantity that underwent *tf* for the level value *value* (a node, unit, connection or group,
    read as *kind* says), with the node units of *ctx*."""
    return entity_label(tf.template, kind, value, ctx, node_template=tf.node_template)


def entity_label(template: str, kind: UnitSourceKind, value, ctx: UnitContext, *, node_template: str = "") -> str:
    """*template* (a unit template, or a plot label with unit tokens) filled for the level value *value* (a node,
    unit, connection or group, read as *kind* says) with the node units of *ctx*.  *node_template* is the
    template of an ``entity`` level value that is a node (:attr:`Transform.node_template`; ``""`` =
    *template*).  The one rule of :func:`entity_unit` and the plot labels."""
    units = ctx.node_units
    name = str(value)
    if kind is _U.ENTITY_BY_CLASS:
        if name in ctx.connection_nodes:
            kind = _U.CONNECTION_ENDS
        elif name in ctx.capacity_nodes:
            kind = _U.CAPACITY_SIDE
        else:
            return uom.fill(node_template or template, uom.node_unit(name, units))
    if kind is _U.NODE:
        return uom.fill(template, uom.node_unit(name, units))
    if kind is _U.CAPACITY_SIDE:
        return uom.capacity_units(template, ctx.capacity_nodes.get(name, ()), units,
                                  shared=name in ctx.shared_capacity)
    if kind is _U.STORAGE:
        # A storage takes its own unit, else its node's (a storage the context does not know: its name is its
        # node's, the in-memory vocabulary); a quantity measured at the node takes the node's.
        storage, side = uom.split_side_key(name)
        node_unit = uom.node_unit(ctx.storage_nodes.get(storage, (storage,))[0], units)
        if side in uom.NODE_SIDE:
            return uom.fill(template, node_unit)
        return uom.fill(template, ctx.storage_units.get(storage) or node_unit)
    nodes = {_U.CONNECTION_ENDS: ctx.connection_nodes, _U.GROUP_MEMBERS: ctx.group_nodes,
             _U.FLOWGROUP_ARCS: ctx.flowgroup_nodes}[kind].get(name, ())
    return uom.fill(template, uom.units_of(nodes, units))


def _unit_of(tf: Transform, ctx: "UnitContext | None", output_key: str = "", value=None) -> str:
    """The unit of a column of *output_key* that underwent *tf*, whose node-bearing level (:data:`UNIT_SOURCE`)
    has the value *value*.  With no context, a context whose nodes are all MWh, a transform without a template
    or a table that does not follow its nodes this is the transform's unit, so the default is byte-identical by
    construction."""
    if value is None or not _follows_nodes(output_key, tf, ctx):
        return tf.unit
    return entity_unit(tf, UNIT_SOURCE[output_key].kind, value, ctx)


def _level_position(output_key: str, level: str, n_levels: int, level_names) -> int | None:
    """The position of the column level *level* of *output_key* in a column label of *n_levels* levels (found
    by name when the columns name their levels, else by its declared position below an optional leading
    ``scenario`` level); ``None`` when it cannot be placed."""
    if level_names is not None:
        names = list(level_names)
        return names.index(level) if level in names else None
    dims = OUTPUT_DIMS.get(output_key)
    if dims is None or level not in dims.columns:
        return None
    if n_levels == len(dims.columns):
        return dims.columns.index(level)
    if n_levels == len(dims.columns) + 1:
        return dims.columns.index(level) + 1
    return None


def _column_transforms(output_key: str, columns, level_names=None):
    """``(column, label, transform or None, scenario)`` for every column of *output_key*: the transform the
    column underwent (``None`` for a dimension column, a membership set and a column absent from a mixed-unit
    map) and the value of its comparison ``scenario`` level (``None`` without one).  Empty for an undeclared
    table."""
    spec = OUTPUT_TRANSFORM.get(output_key)
    if spec is None:
        return [], None
    labels, names = _column_labels(columns)
    if level_names is not None:
        names = list(level_names)
    out = []
    for col, label in zip(columns, labels):
        n = len(label)
        scen_pos = _scenario_level(output_key, n, names)
        if isinstance(spec, dict):
            pos = _label_level(output_key, n, names)
            key = label[pos] if pos != scen_pos else None
            tf = spec.get(str(key), spec.get('*')) if key is not None else spec.get('*')
        else:
            tf = spec
        if tf is None or tf.semantics is Semantics.DIMENSION or is_dimension(str(col)):
            tf = None
        out.append((col, label, tf, label[scen_pos] if scen_pos is not None else None))
    return out, names


def row_keys(output_key: str, index) -> list[str] | None:
    """The unit key of each row of *index* for the row-keyed table *output_key*: its :data:`UNIT_SOURCE` level's
    value, with the side level's value when the source has one (:func:`flextool.units_of_measure.side_key`);
    ``None`` when *index* lacks a level.  The keys of :func:`row_units`."""
    source = UNIT_SOURCE.get(output_key)
    names = list(getattr(index, "names", None) or [])
    if source is None or source.level not in names or (source.side is not None and source.side not in names):
        return None

    def values(level):
        return index.get_level_values(level) if hasattr(index, "get_level_values") else index
    if source.side is None:
        return [str(v) for v in values(source.level)]
    return [uom.side_key(v, side) for v, side in zip(values(source.level), values(source.side))]


def _row_entities(output_key: str, index) -> list | None:
    """The distinct :func:`row_keys` of *index*, in first-seen order (``None`` without them)."""
    keys = row_keys(output_key, index)
    return None if keys is None else list(dict.fromkeys(keys))


def row_units(output_key: str, index, columns, ctx=None, *, level_names=None) -> "dict[str, dict[str, str]] | None":
    """``{row entity: {column: unit}}`` of a row-keyed table whose unit varies by row (its node, unit,
    connection or group is a row level, :data:`UNIT_SOURCE` with ``row=True``), else ``None``.

    ``None`` also when no node in *ctx* (one context, or one per comparison scenario) is non-MWh and for the
    tables of :data:`DEFAULT_UNITS_ONLY`, so the default outputs do not change.  The keys are the row level's
    values (each entity once, never one entry per row) and ``str`` of each measure column; each column's own
    template is filled for the entity, so a mixed-column table (``nodeGroup_gdt_p``: m3, a ratio, m3/a) gets one
    unit per column.  A column that does not follow its nodes keeps its unit (``""`` for a unitless one)."""
    source = UNIT_SOURCE.get(output_key)
    if source is None or not source.row or output_key in DEFAULT_UNITS_ONLY:
        return None
    if not _any_node_units(ctx) and not _any_footer_rows(ctx, output_key):
        return None
    entities = _row_entities(output_key, index)
    if entities is None:
        return None
    cols, names = _column_transforms(output_key, columns, level_names)
    if not cols:
        return None
    measures = []
    for col, label, tf, scen in cols:
        if tf is None:
            continue
        c = _context_for(ctx, scen)
        footer = _footer_of(c, output_key)
        written = footer[1] if footer is not None else None
        leaf = _leaf_name(label, _scenario_level(output_key, len(label), names))
        measures.append((str(col), tf, c, written, leaf))
    out: dict[str, dict[str, str]] = {}
    for entity in entities:
        units: dict[str, str] = {}
        for name, tf, c, written, leaf in measures:
            if written is not None and leaf in written.get(entity, {}):
                units[name] = written[entity][leaf]
            elif _follows_nodes(output_key, tf, c):
                units[name] = entity_unit(tf, source.kind, entity, c)
            else:
                units[name] = tf.unit
        out[entity] = units
    return out


def _any_footer_rows(ctx, output_key: str) -> bool:
    """Whether a footer of *ctx* (one context, or one per scenario) holds row units of *output_key*."""
    if ctx is None:
        return False
    contexts = [ctx] if isinstance(ctx, UnitContext) else list(ctx.values())
    for c in contexts:
        footer = _footer_of(c, output_key)
        if footer is not None and footer[1]:
            return True
    return False


def resolve_columns(
    output_key: str, columns, *, level_names=None,
    ctx: "UnitContext | Mapping[str, UnitContext] | None" = None, rows=None,
) -> list[ColumnMeta] | None:
    """One :class:`ColumnMeta` per column of the result table *output_key*, in column order.

    *columns* is ``df.columns`` (single- or multi-level, with or without the comparison's top ``scenario``
    level) or a list of labels.  A mixed-unit table's per-column map is looked up on the label of its declared
    label level (see :func:`_label_level`), never on the text of the whole tuple.  *level_names* overrides the
    level names of *columns*.  *ctx* is one :class:`UnitContext` or one per scenario (keyed by the
    ``scenario`` level's value): a column whose node-bearing column level names a node of another unit gets
    that unit (:data:`UNIT_SOURCE`).  For a row-keyed table, *rows* (``df.index``) gives each column the units
    of its rows joined (:func:`row_units`, :func:`summarise_units`); without *rows* it keeps the default unit.
    ``ColumnMeta.name`` is ``str`` of the column label, the key of the parquet footer.  Returns ``None`` when the
    output is not declared in :data:`OUTPUT_TRANSFORM`."""
    if output_key not in OUTPUT_TRANSFORM:
        return None
    cols, names = _column_transforms(output_key, columns, level_names)
    docs = DOCS_ANCHOR.get(output_key, "")
    source = UNIT_SOURCE.get(output_key)
    by_row = (row_units(output_key, rows, columns, ctx, level_names=level_names)
              if rows is not None and source is not None and source.row else None)
    out: list[ColumnMeta] = []
    for col, label, tf, scenario in cols:
        name = str(col)
        if tf is None:
            out.append(ColumnMeta(name, "", Semantics.DIMENSION, "Index / key dimension."))
            continue
        c = _context_for(ctx, scenario)
        footer = _footer_of(c, output_key)
        written = (footer[0].get(_leaf_name(label, _scenario_level(output_key, len(label), names)))
                   if footer is not None else None)
        if by_row is not None:
            unit = summarise_units(units[name] for units in by_row.values()) or tf.unit
        elif written is not None:
            unit = written
        elif source is not None and not source.row and _follows_nodes(output_key, tf, c):
            pos = _level_position(output_key, source.level, len(label), names)
            side = (_level_position(output_key, source.side, len(label), names) if source.side is not None
                    else None)
            value = None if pos is None else uom.side_key(label[pos], None if side is None else label[side])
            unit = _unit_of(tf, c, output_key, value)
        else:
            unit = tf.unit
        out.append(ColumnMeta(
            name=name,
            unit=unit,
            semantics=tf.semantics,
            tooltip=tf.tooltip,
            long=tf.description,
            formula=FORMULA_OVERRIDE.get((output_key, name), ""),
            docs=docs,
        ))
    return out


def column_units(output_key: str, columns, *, level_names=None, ctx=None) -> list[str]:
    """The unit of every column of *output_key*, in column order (``""`` for a dimension column, a unitless
    measure and an undeclared table).  See :func:`resolve_columns`."""
    resolved = resolve_columns(output_key, columns, level_names=level_names, ctx=ctx)
    if resolved is None:
        return [""] * len(list(columns))
    return [m.unit for m in resolved]


def row_unit_label(units: Mapping[str, str]) -> str:
    """The text of one row's units (a value of :func:`row_units`): its measure columns' units joined
    (:func:`summarise_units`; unitless columns left out)."""
    return summarise_units(units.values())


def display_unit(meta: ColumnMeta) -> str:
    """The unit of a measure column as shown to people: its unit, or ``per unit`` for a unitless measure."""
    if meta.semantics is Semantics.DIMENSION:
        return ""
    return meta.unit or UNITLESS


def summarise_units(units) -> str:
    """One text for a set of units: the unit when all agree, else the distinct units sorted and joined with
    ``"; "``; ``""`` when there is none.  A unit that is itself a ``"; "`` list (a per-arc capacity label,
    ``MW; MW_th``) counts as its parts.  The single reducer of the ``Units`` sheet, the results-database
    descriptions, the GUI hover and the plot labels."""
    distinct = sorted({part for u in units if u for part in u.split("; ")})
    return "; ".join(distinct)


def derive_column_meta(
    output_key: str, columns, *, ctx: "UnitContext | None" = None, rows=None,
) -> dict[str, ColumnMeta] | None:
    """Derive ``{column_name: ColumnMeta}`` for one output.

    ``columns`` is ``df.columns`` before the scenario level is prepended (the keys are ``str`` of each
    column label, the parquet-footer keys).  Dimension columns get ``Semantics.DIMENSION``; measure columns
    get the output's declared transform, for a mixed-unit table the entry of the column's label on its
    declared label level (see :func:`resolve_columns`, which also says what *ctx* and *rows* do).  Returns
    ``None`` when the output is not (yet) declared in :data:`OUTPUT_TRANSFORM`, so callers can treat absence as
    "no metadata".
    """
    resolved = resolve_columns(output_key, columns, ctx=ctx, rows=rows)
    if resolved is None:
        return None
    return {m.name: m for m in resolved}
