"""The sets of a solve as the calculations of the results read them.

Translates the set frames of ``FlexData`` into a namespace of frames of labels: a text column per level, named as the level
(``process``, ``node``, ...).  Every attribute maps to a FlexData field, or for a small handful of derived sets to a
projection of one or more fields.  An empty set has its columns too.

The sets that vary by solve are defined in :mod:`._solve_sets`, for this module and for the per-roll results.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Sequence

import polars as pl

from flextool.process_outputs._solve_sets import members_of, solve_sets
from flextool.process_outputs.persist_realized_slice import with_static_attrs

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData


# ---------------------------------------------------------------------------
# Per-set helpers
# ---------------------------------------------------------------------------


def _none(*levels: str) -> pl.DataFrame:
    """A set without a member."""
    return pl.DataFrame(schema=dict.fromkeys(levels, pl.String))


def _in_name_order(members: pl.DataFrame) -> pl.DataFrame:
    """The distinct *members*, in the order of the names: the same in every run, so that tables have one
    order of columns and sums over them repeat to the last digit."""
    return members.unique().sort(members.columns)


def _commodity_node_from_flex(flex_data: "FlexData", *, attrs: Sequence[tuple[str, str]]) -> pl.DataFrame:
    """The set ``(commodity, node)`` of the FlexData flow_* frames *attrs*, ``(field, node column)`` each."""
    return _in_name_order(pl.concat([members_of(getattr(flex_data, field, None), commodity="c", node=node) for field, node in attrs]))


# Emitting-flow frames that contribute to the CO2 emissions set, as
# ``(field_name, node_column)`` pairs.  The union covers CO2-priced,
# annually and cumulatively capped flows.  A process that sits in
# several CO2 groups appears in several of these frames; the union is
# deduplicated on ``(process, commodity, node)`` so the per-process system
# total (``calc_costs.emissions_co2_d``) counts each emitting flow exactly
# once.  Omitting the ``*_cumulative`` pair made ``co2_method = cumulative`` models
# report 0 CO2.
_CO2_EMISSION_FLOW_ATTRS: tuple[tuple[str, str], ...] = (
    ("flow_from_co2_priced", "source"),
    ("flow_from_co2_priced_noEff", "source"),
    ("flow_from_co2_capped", "source"),
    ("flow_from_co2_capped_noEff", "source"),
    ("flow_from_co2_capped_cumulative", "source"),
    ("flow_from_co2_capped_cumulative_noEff", "source"),
)

# Sink-side removal-credit frames (#19, Q14; c18a): a flow INTO a priced/
# capped group's node (e.g. DAC/BECCS) credited against that group's price
# term / cap, unsplit (no slope, no eff/noEff split -- the delivered flow
# is the removed quantity, not a fuel input, mirroring ``flow_to_commodity``).
# No noEff sibling exists for these.  Built into their OWN
# (process, commodity, node) set -- keyed by the CREDITING process, not the
# emitting one -- so ``calc_costs.py`` can net emissions against removal at
# the GROUP level the way the LP does, instead of requiring the same
# process to both emit and remove at the same node (see the c18a "Untested"
# gap note).
_CO2_REMOVAL_FLOW_ATTRS: tuple[tuple[str, str], ...] = (
    ("flow_to_co2_priced", "sink"),
    ("flow_to_co2_capped", "sink"),
    ("flow_to_co2_capped_cumulative", "sink"),
)

# Flow frames that carry EVERY commodity-consuming arc (built once per
# process-topology load, unconditionally — unlike ``_CO2_EMISSION_FLOW_ATTRS``
# above, which is only populated when a ``group`` prices or caps CO2).  Used
# to recover the physical emissions of a commodity with a ``co2_content`` row
# but no active price/cap group — see ``_physical_co2_emission_pieces``.
_UNGATED_COMMODITY_FLOW_ATTRS: tuple[str, ...] = (
    "flow_from_commodity_eff",
    "flow_from_commodity_noEff",
)


def _co2_content_commodities(flex_data: "FlexData") -> list[str]:
    """Commodities with a nonzero ``co2_content`` row.

    Independent of whether any ``group`` prices or caps CO2 for them —
    a commodity's ``co2_content`` makes it a physical emitter on its own
    (docs/results.md "CO2 emissions": the ``model`` total is "across all
    groups and units", not conditioned on a priced/capped group).
    """
    p = getattr(flex_data, "p_co2_content", None)
    frame = getattr(p, "frame", None) if p is not None else None
    if frame is None or frame.height == 0:
        return []
    c_col = "c" if "c" in frame.columns else "commodity"
    if c_col not in frame.columns or "value" not in frame.columns:
        return []
    return (
        frame.filter(pl.col("value") != 0.0)
             .select(c_col).unique().to_series().cast(pl.Utf8).to_list()
    )


def _physical_co2_emission_pieces(
    flex_data: "FlexData",
) -> list[pl.DataFrame]:
    """``(process, commodity, node)`` rows for every flow that consumes a
    ``co2_content`` commodity, regardless of whether a price/cap group is
    active for it.

    ``flow_from_co2_priced`` / ``flow_from_co2_capped`` (and their noEff /
    cumulative siblings) are empty whenever no ``group`` prices or caps CO2 —
    which silently zeroed every emissions output (model/group/process)
    for a scenario that sets ``commodity.co2_content`` but has no priced
    or capped group on the commodity's node.  ``flow_from_commodity_eff``
    / ``flow_from_commodity_noEff`` carry every commodity-consuming arc
    unconditionally, so filtering those to the co2-content commodities
    recovers the physical emissions the price/cap-gated sets miss.
    """
    co2_c = _co2_content_commodities(flex_data)
    if not co2_c:
        return []
    pieces: list[pl.DataFrame] = []
    for field_name in _UNGATED_COMMODITY_FLOW_ATTRS:
        fr = getattr(flex_data, field_name, None)
        if fr is None or fr.height == 0:
            continue
        c_col = "c" if "c" in fr.columns else "commodity"
        if c_col not in fr.columns or "source" not in fr.columns or "p" not in fr.columns:
            continue
        sub = fr.filter(pl.col(c_col).cast(pl.Utf8).is_in(co2_c))
        if sub.height > 0:
            pieces.append(sub.select(
                pl.col("p").cast(pl.Utf8).alias("process"),
                pl.col(c_col).cast(pl.Utf8).alias("commodity"),
                pl.col("source").cast(pl.Utf8).alias("node"),
            ))
    return pieces


def _startup_co2_emission_pieces(flex_data: "FlexData") -> list[pl.DataFrame]:
    """``(process, commodity, node)`` rows of the start-up input draws (``startup_from_commodity``: a unit's
    start-up input node of a commodity, unit__inputNode.startup_input_method) of the commodities with a
    ``co2_content``: the draw emits as a flow from that node does (calc_costs adds the draws to the flows,
    ``calc_capacity_flows.flows_with_startup``)."""
    co2_c = _co2_content_commodities(flex_data)
    fr = getattr(flex_data, "startup_from_commodity", None)
    if not co2_c or fr is None or fr.height == 0:
        return []
    sub = fr.filter(pl.col("c").cast(pl.Utf8).is_in(co2_c))
    if sub.height == 0:
        return []
    return [sub.select(pl.col("p").cast(pl.Utf8).alias("process"), pl.col("c").cast(pl.Utf8).alias("commodity"),
                       pl.col("n").cast(pl.Utf8).alias("node"))]


def _reverse_flow_pieces(flex_data: "FlexData", attrs: Sequence[tuple[str, str]],
                         commodities: "list[str] | None" = None) -> list[pl.DataFrame]:
    """``(process, commodity, node)`` rows of the one-variable connections in the flow frames *attrs* (of *commodities*
    only, when given): their one arc carries both directions, so a connection that gives to a CO2 node also takes
    from it, and the other way round."""
    one_variable = getattr(flex_data, "process_source_sink_2way_1var", None)
    if one_variable is None or one_variable.height == 0:
        return []
    connections = one_variable["p"].cast(pl.Utf8).unique()
    out = []
    for field_name, node_col in attrs:
        fr = getattr(flex_data, field_name, None)
        if fr is None or fr.height == 0:
            continue
        rows = fr.select(process=pl.col("p").cast(pl.Utf8), commodity=pl.col("c").cast(pl.Utf8),
                         node=pl.col(node_col).cast(pl.Utf8)).filter(pl.col("process").is_in(connections.implode()))
        out.append(rows if commodities is None else rows.filter(pl.col("commodity").is_in(commodities)))
    return out


def _process_commodity_node_from_flex(
    flex_data: "FlexData",
    *,
    attrs: Sequence[tuple[str, str]],
    extra_pieces: Sequence[pl.DataFrame] = (),
) -> pl.DataFrame:
    """The set ``(process, commodity, node)`` of the FlexData flow_* frames *attrs*, ``(field, node column)`` each, and of
    *extra_pieces*, frames with these columns."""
    pieces = [members_of(getattr(flex_data, field, None), process="p", commodity="c", node=node) for field, node in attrs]
    return _in_name_order(pl.concat([*pieces, *extra_pieces]))


def _node_types(flex_data: "FlexData") -> dict[str, str]:
    r"""Return ``{node: p_node_type}`` of every node with a balance, from the FlexData node sets:

    * ``storage``               — node in nodeState
    * ``balance``               — node in nodeBalance \ nodeState
    * ``balance_within_period`` — node in nodeBalancePeriod

    nodeBalance nodes first, in their order, then the nodeBalancePeriod ones.  Commodity nodes have no balance and
    are not listed."""
    state_nodes = set(_nodes_of(flex_data.nodeState))
    period_nodes = set(_nodes_of(getattr(flex_data, "nodeBalancePeriod", None)))
    return {n: ("balance_within_period" if n in period_nodes else "storage" if n in state_nodes else "balance")
            for n in balance_nodes(flex_data)}


def _nodes_of(frame: "pl.DataFrame | None") -> list:
    return frame["n"].to_list() if frame is not None and frame.height > 0 else []


def balance_nodes(flex_data: "FlexData") -> list:
    """The nodes with a balance (and the balance slack variables): nodeBalance (balance, storage) in its order, then
    nodeBalancePeriod (balance_within_period); the two sets are disjoint."""
    return _nodes_of(flex_data.nodeBalance) + _nodes_of(getattr(flex_data, "nodeBalancePeriod", None))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _storage_sets(flex_data: "FlexData", node_state: pl.DataFrame,
                  processes: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """``(storage, node)`` of the node that holds each storage's state, cut to the state nodes of the solve, the
    internal entities of the built-in storages and ``(storage, process)`` of their internal connections (among
    *processes*) (``FlexData.storage_state_node`` / ``storage_internal_entity``, the storage view's
    classes).

    A state node that no storage claims reports under its own name: only a source below the storage view (the
    in-memory test reader, which writes the node vocabulary) has such nodes."""
    claimed = members_of(getattr(flex_data, "storage_state_node", None), storage="storage", node="n").join(node_state, on="node", how="semi")
    own = node_state.join(claimed, on="node", how="anti").select(pl.col("node").alias("storage"), "node")
    internal = members_of(getattr(flex_data, "storage_internal_entity", None), storage="storage", process="e")
    return (pl.concat([claimed, own]).sort("storage", "node"), _in_name_order(internal.select(pl.col("process").alias("entity"))),
            internal.join(processes, on="process", how="semi").sort("storage", "process"))


def read_sets(
    flex_data: "FlexData",
    solution: "Solution",
    *,
    solve_name: str = "solve",
) -> SimpleNamespace:
    """The sets of a solve (module docstring), from its input bundle *flex_data*; *solve_name* is the label of the first level
    ``solve`` of those that vary by solve.  *solution* is not used, it is there as in :func:`.read_parameters.read_parameters`."""
    s = SimpleNamespace()

    # ─── Periods, steps and their links (per solve) ───────────────────────
    for solve_set in solve_sets(flex_data):         # a missing label (a step without a step before it) is ""
        setattr(s, solve_set.name, solve_set.members.select(pl.lit(solve_name, dtype=pl.String).alias("solve"), pl.all().fill_null("")))

    # ─── Process / entity sets ────────────────────────────────────────────
    # The nodes with a balance: nodeBalance (balance, storage) and nodeBalancePeriod (balance_within_period).
    s.node = pl.DataFrame({"node": balance_nodes(flex_data)}, schema={"node": pl.String})
    arcs = members_of(flex_data.process_source_sink, process="p", source="source", sink="sink")
    s.process = _in_name_order(arcs.select("process"))
    # process_unit / process_connection — partition of processes.
    s.process_unit = _in_name_order(members_of(flex_data.process_unit, process="p"))
    s.process_connection = s.process.join(s.process_unit, on="process", how="anti", maintain_order="left")

    # process_online / process_online_integer / process_online_linear —
    # processes with unit commitment.
    s.process_online = members_of(flex_data.process_online, process="p")
    s.process_online_integer = members_of(flex_data.process_online_integer, process="p")
    s.process_online_linear = members_of(flex_data.process_online_linear, process="p")

    # process_VRE — processes whose source is via a profile_upper
    # method on the source side.  Flextool emits this set distinctly;
    # in FlexData it's encoded via process_profile_upper rows where
    # source ∉ sink (i.e., upstream profile drives the flow).  We
    # leave this as an approximation: union of profile-upper processes
    # constrained to (process, node) pairs.
    #
    # ``calc_storage_vre`` asks for the pairs that are in process_sink and picks
    # flow_dt / potentialVREgen_dt columns by (process, sink) — so
    # the node half must be the OUTPUT side (sink), matching the convention
    # used by ``process__node__profile__profile_method`` below.
    s.process_VRE = _in_name_order(members_of(flex_data.process_profile_upper, process="p", node="sink"))

    # process_source_sink: (process, source, sink) tuples.
    s.process_source_sink = arcs

    # process_source_sink_uncapped: the conversion_flow_coeff = 0 arcs (no per-arc capacity, ramp or min-load
    # row in the model); the ramp envelope leaves them out.
    s.process_source_sink_uncapped = members_of(getattr(flex_data, "process_source_sink_uncapped", None), process="p", source="source", sink="sink")

    # process_method_sources_sinks — derived (method/orig_source/orig_sink/
    # always_source/always_sink).  FlexData doesn't carry these explicit
    # fields, so we run a 3-way join.
    #
    # The ``always_*`` form keeps the process as one endpoint for every
    # arc (so each direct-method unit has one source-side row pointing
    # to ``(source → p)`` and one sink-side row pointing to ``(p → sink)``).
    # The downstream slope branch in calc_capacity_flows expects this
    # split — without it, the source-side fuel-flow column is missing and
    # commodity costs are computed against the output-side flow (the
    # e89bf53e regression).
    #
    # Method label: any value in ``s.method_1var_per_way`` (defined below)
    # triggers the slope multiplier in calc_capacity_flows.  Connections
    # are 1var-per-way by default in flextool; indirect units have already
    # been split into ``(p, source, p)`` / ``(p, p, sink)`` rows by
    # ``process_source_sink_canonical`` upstream, so always=orig is correct
    # for those rows.
    # A direct-method arc gets BOTH always-process variants so
    # downstream consumers get a source-side and a sink-side
    # column in r.flow_dt (with slope applied on the source
    # side).  See process_arc_unions write_process_arc_unions
    # at L248-263 for the legacy equivalent.
    direct = (pl.col("source") != pl.col("process")) & (pl.col("sink") != pl.col("process"))
    numbered = arcs.with_row_index("__arc")
    halves = pl.concat([numbered.with_columns(always_source="source", always_sink=pl.when(direct).then("process").otherwise("sink")),
                        numbered.filter(direct).with_columns(always_source="process", always_sink="sink")])
    s.process_method_sources_sinks = halves.sort("__arc", maintain_order=True).select(
        "process", pl.lit("method_1way_1var_LP").alias("method"), pl.col("source").alias("orig_source"), pl.col("sink").alias("orig_sink"),
        "always_source", "always_sink").unique(maintain_order=True)

    # process_method — variable-style classification (1var_LP, 2var_LP,
    # …).  Currently approximated as ``method_1way_1var_LP`` for every
    # process that appears in ``process_source_sink``; this is the
    # legacy seed the rest of the reader has always carried.
    #
    # Tag method_2way_1var_off processes correctly (the .mod's
    # single-signed-flow 2-way method).  ``calc_connections`` keys on
    # this label to KEEP the sign of the flow (positive = node_1→node_2,
    # negative = the reverse) instead of clipping it at 0 like a 2-var
    # connection.  Without this, a forced reverse flow would be clipped
    # away.  ``process_source_sink_2way_1var`` is the engine-side set of
    # those arcs (DC + non-DC).
    signed = members_of(getattr(flex_data, "process_source_sink_2way_1var", None), process="p")["process"].to_list()
    s.process_method = s.process.with_columns(
        method=pl.when(pl.col("process").is_in(signed)).then(pl.lit("method_2way_1var_off")).otherwise(pl.lit("method_1way_1var_LP")))

    # process__ct_method — conversion-time classification, orthogonal
    # to ``process_method``.  Values that the downstream calculators
    # check for include ``"min_load_efficiency"``,
    # ``"constant_efficiency"``, ``"min_load"`` etc.  The only field
    # FlexData carries on the conversion-time axis is
    # ``process_min_load_eff`` (the subset of processes with
    # ct_method=min_load_efficiency); we materialise those rows so the
    # membership check ``(p, 'min_load_efficiency') in
    # s.process__ct_method`` in calc_capacity_flows resolves to True
    # for the right processes.  Processes that fall outside that
    # subset simply don't appear in the index — which is correct: no
    # downstream consumer keys on any other ct_method value via this
    # set.
    s.process__ct_method = _in_name_order(members_of(getattr(flex_data, "process_min_load_eff", None), process="p")).with_columns(
        method=pl.lit("min_load_efficiency"))

    # method_1var_per_way — flextool's 1var-per-way method names.
    s.method_1var_per_way = pl.DataFrame({"method": [
        "method_1way_1var_off", "method_1way_1var_LP",
        "method_1way_1var_MIP", "method_2way_1var_off",
        "method_2way_1var_LP", "method_2way_1var_MIP"]})

    # process__node__profile__profile_method — from FlexData
    # process_profile_upper / lower / fixed; the node is the sink (output) by convention.
    s.process__node__profile__profile_method = pl.concat([
        members_of(profiles, process="p", node="sink", profile="f").with_columns(profile_method=pl.lit(method))
        for profiles, method in ((flex_data.process_profile_upper, "upper_limit"), (flex_data.process_profile_lower, "lower_limit"),
                                 (flex_data.process_profile_fixed, "equality"))])

    # ─── Node-related sets ────────────────────────────────────────────────
    node_types = _node_types(flex_data)

    def nodes_of(*types: str) -> pl.DataFrame:
        return pl.DataFrame({"node": [n for n, t in node_types.items() if t in types]}, schema={"node": pl.String})

    s.node_state = nodes_of("storage")
    s.storage_state_node, s.storage_internal, s.storage_flow = _storage_sets(
        flex_data, s.node_state, s.process_connection)
    # (process, node) of the flow processes invested together with a built-in storage's state node.
    s.storage_tie = members_of(getattr(flex_data, "storage_tie", None), process="p", node="n").sort("process", "node")
    conversion = getattr(flex_data, "storage_unit_conversion", None)
    # {storage: unit_conversion} of the storages that give one (node units per storage unit).
    s.storage_conversion = ({str(st): float(c) for st, c in conversion.select("storage", "value").iter_rows()}
                            if conversion is not None and conversion.height else {})
    s.node_balance = nodes_of("balance", "storage")
    s.node_balance_period = nodes_of("balance_within_period")
    # node_self_discharge — nodes with non-zero self-discharge.
    loss = flex_data.p_state_self_discharge
    s.node_self_discharge = _in_name_order(members_of(None if loss is None else loss.frame.filter(pl.col("value") != 0.0), node="n"))

    # node__storage_binding_method — (node, method).
    #
    # Walk every storage_bind_* projection exposed by FlexData.  The four
    # frames below mirror the storage_bind_* sets ``flex_data._load_storage._load_storage`` derives
    # and the FlexData declarations in ``flex_data/_container.py``.  Pre-fix this
    # block walked only ``storage_bind_within_solve`` and
    # ``storage_bind_forward_only`` (audit §5.2), which silently dropped the
    # ``bind_within_timeblock`` and ``bind_within_solve_blended_weights`` methods and
    # broke ``calc_storage_vre.py`` for nodes carrying them.
    #
    # ``bind_intraperiod_blocks`` nodes are balanced by nodeBalanceBlock_eq
    # and have their own outputs; they are not listed here.
    bind_projections: tuple[tuple[str, str], ...] = (
        ("storage_bind_within_solve", "bind_within_solve"),
        ("storage_bind_forward_only", "bind_forward_only"),
        ("storage_bind_within_timeblock", "bind_within_timeblock"),
        ("storage_bind_within_period", "bind_within_period"),
        ("storage_bind_within_solve_blended_weights", "bind_within_solve_blended_weights"),
        ("storage_bind_forward_only_blended_weights",
         "bind_forward_only_blended_weights"),
        # Per-period cyclic-closure variant.
        ("storage_bind_within_period_blended_weights",
         "bind_within_period_blended_weights"),
    )
    s.node__storage_binding_method = pl.concat([
        members_of(getattr(flex_data, field, None), node="n").with_columns(method=pl.lit(method)) for field, method in bind_projections])

    s.node__inflow_method = _none("node", "method")
    # The node parameter storage_nested_method (the same in every solve; the storage usage output).
    s.node__storage_nested_method = members_of(getattr(flex_data, "node__storage_nested_method", None), node="node", method="method").unique(maintain_order=True)

    # process_source / process_sink — (process, source) / (process, sink).
    #
    # Must contain exactly one canonical (process, node) per input/output arc:
    #   • units  : unit__inputNode nodes for source, unit__outputNode for sink
    #   • connections : node_1 of connection__node__node for source, node_2 for sink
    #
    # The collapsed process_source_sink includes reverse arcs for 2-way
    # connections AND intermediate (p, p) arcs for indirect units, so it
    # cannot be projected directly.  Use the pre-computed canonical fields
    # (populated in preprocess/flex_data/ from the raw entity tables) when available; fall
    # back to a pss-based derivation that filters out process-as-node arcs.
    for name, canonical, side in (("process_source", flex_data.process_source_canonical, "source"),
                                  ("process_sink", flex_data.process_sink_canonical, "sink")):
        given = canonical is not None and canonical.height > 0
        ends = members_of(canonical, process="p", **{side: side}) if given else arcs.filter(pl.col(side) != pl.col("process")).select("process", side)
        setattr(s, name, _in_name_order(ends))

    # ─── Commodity-related sets ───────────────────────────────────────────
    # Recover the sets that the legacy CSV path obtained from
    # ``solve_data/commodity_node.csv`` / ``process__commodity__node_co2.csv``
    # by deriving from the FlexData flow_* frames the model already builds.
    # Each flow_* frame is a join of (p, source, sink) arcs onto either
    # ``commodity__node.csv`` (commodity-priced) or a CO2-priced/capped
    # (g, c, n) projection, so the union of source/sink-side commodity
    # nodes across the frames covers exactly the (c, n) pairs the LP
    # objective and downstream cost calculation reference.
    s.commodity_node = _commodity_node_from_flex(
        flex_data,
        attrs=(
            ("flow_from_commodity_eff", "source"),
            ("flow_from_commodity_noEff", "source"),
            ("flow_to_commodity", "sink"),
            # The start-up input nodes of a commodity (unit__inputNode.startup_input_method).
            ("startup_from_commodity", "n"),
        ),
    )
    # Commodities priced on a ladder (price_ladder_annual / price_ladder_cumulative) — calc_costs excludes
    # them from the flat commodity_price term and prices them from v_trade instead (#57).
    s.commodity_with_ladder = members_of(getattr(flex_data, "commodity_with_ladder", None), commodity="c")
    # ``_physical_co2_emission_pieces`` recovers (process, commodity, node)
    # rows for every co2_content commodity consumed, even when no group
    # prices or caps it — ``_CO2_EMISSION_FLOW_ATTRS`` alone is empty in
    # that case and under-reports emissions as 0 (#see read_sets diagnosis).
    _co2_phys_pc_n = (_physical_co2_emission_pieces(flex_data) + _startup_co2_emission_pieces(flex_data)
                      + _reverse_flow_pieces(flex_data, (("flow_to_commodity", "sink"),), _co2_content_commodities(flex_data)))
    s.process__commodity__node_co2 = _process_commodity_node_from_flex(
        flex_data, attrs=_CO2_EMISSION_FLOW_ATTRS, extra_pieces=_co2_phys_pc_n,
    )
    # (#19, Q14; c18a) Removal-credit set, sibling of the emission-side set
    # above but keyed by the crediting process and its SINK node.
    s.process__commodity__node_co2_removal = _process_commodity_node_from_flex(
        flex_data, attrs=_CO2_REMOVAL_FLOW_ATTRS, extra_pieces=_reverse_flow_pieces(flex_data, _CO2_EMISSION_FLOW_ATTRS),
    )
    s.group_co2_price = _in_name_order(members_of(None if flex_data.p_co2_price is None else flex_data.p_co2_price.frame, group="g"))
    # Groups limited by either the annual cap (``co2_max_annual``) or the
    # cumulative cap (``co2_max_cumulative``).  Both feed the group-level
    # CO2 attribution; omitting the cumulative cap dropped ``co2_method = cumulative``
    # groups from the group CO2 reports.
    s.group_co2_limit = pl.concat([_in_name_order(members_of(capped, group="g")) for capped in (flex_data.group_co2_max_annual, flex_data.group_co2_max_cumulative)]
                                  ).unique(maintain_order=True)

    # d_leaf — (period, leaf) scenario-tree membership (Q16, #52/#58): a
    # pre-reveal trunk period belongs to every leaf that shares it; a
    # post-reveal period belongs to exactly one.  Empty / single-leaf
    # outside a genuinely multi-leaf stochastic solve.  Used by the CO2
    # outputs to report per scenario path instead of pooling every leaf's
    # periods into one number (the output-side analogue of c18c's
    # ``co2_max_cumulative_path`` cap fix).
    s.d_leaf = members_of(flex_data.d_leaf, period="d", leaf="leaf")

    # ─── Group-related sets ───────────────────────────────────────────────
    s.groupInertia = members_of(flex_data.groupInertia, group="g")
    s.groupCapacityMargin = members_of(flex_data.groupCapacityMargin, group="g")
    s.group_node = members_of(flex_data.group_node, group="g", node="n")

    # No FlexData field carries these; ``write_outputs._backfill_group_indicator_sets`` fills those that the model has.
    for name, levels in _GROUP_SETS.items():
        setattr(s, name, _none(*levels))

    # upDown — flextool's known up/down set.
    s.upDown = pl.DataFrame({"updown": ["up", "down"]})

    # ─── DC power flow sets ───────────────────────────────────────────────
    s.node_dc_power_flow = members_of(flex_data.node_dc_power_flow, node="n")
    s.connection_dc_power_flow = members_of(flex_data.connection_dc_power_flow, connection="p")

    return s


#: The levels of the sets of groups and of the arcs of the dispatch groups.
_GROUP_SETS: dict[str, tuple[str, ...]] = {
    "nodeGroupDispatch": ("group",),
    "flowAggregator": ("group",),
    "nodeGroupIndicators": ("group",),
    "flowGroupIndicators": ("group",),
    "group_process": ("group", "process"),
    "group_process_node": ("group", "process", "node"),
    "nodeGroupDispatch__connection_Not_in_aggregate": ("group", "connection"),
    "nodeGroupDispatch__process__unit__to_node_Not_in_aggregate": ("group", "process", "unit", "node"),
    "nodeGroupDispatch__process__node__to_unit_Not_in_aggregate": ("group", "process", "node", "unit"),
    "nodeGroupDispatch__process__connection__to_node_Not_in_aggregate": ("group", "process", "connection", "node"),
    "nodeGroupDispatch__process__node__to_connection_Not_in_aggregate": ("group", "process", "node", "connection"),
    "nodeGroupDispatch__processGroup_Unit_to_group": ("group", "group_aggregate"),
    "nodeGroupDispatch__processGroup__process__unit__to_node": ("group", "group_aggregate", "process", "unit", "node"),
    "nodeGroupDispatch__processGroup_Group_to_unit": ("group", "group_aggregate"),
    "nodeGroupDispatch__processGroup__process__node__to_unit": ("group", "group_aggregate", "process", "node", "unit"),
    "nodeGroupDispatch__processGroup_Connection": ("group", "group_aggregate"),
    "nodeGroupDispatch__processGroup__process__connection__to_node": ("group", "group_aggregate", "process", "connection", "node"),
    "nodeGroupDispatch__processGroup__process__node__to_connection": ("group", "group_aggregate", "process", "node", "connection"),
    "nodeGroupDispatch__process_fully_inside": ("group", "process"),
}


def read_sets_static(flex_data: "FlexData", solution, *, solve_name: str = "solve") -> SimpleNamespace:
    """:func:`read_sets` of ``flex_data``, with the static sets of its output static view when the cascade reduced
    its detail (:func:`.persist_realized_slice.with_static_attrs`); the plain :func:`read_sets` otherwise."""
    from flextool.engine.preprocess._reduce_detail import static_data

    ns = read_sets(flex_data, solution, solve_name=solve_name)
    view = static_data(flex_data)
    return ns if view is flex_data else with_static_attrs(ns, read_sets(view, solution, solve_name=solve_name))
