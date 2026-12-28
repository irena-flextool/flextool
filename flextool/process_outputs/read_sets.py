"""In-memory replacement for the CSV-based ``read_sets``.

Translates the polars ``FlexData`` set-frames into the pandas
:class:`pd.Index` / :class:`pd.MultiIndex` shapes the downstream
``out_*`` modules consume.  CSV reads are gone entirely — every
attribute on the returned :class:`SimpleNamespace` maps to a FlexData
field (or, for a small handful of derived sets, a simple in-memory
projection of one or more FlexData fields).

Failure mode: every helper raises loudly when a FlexData field is
absent or has an unexpected schema.  Empty sets are returned as
empty :class:`pd.Index` / :class:`pd.MultiIndex` with the correct
``names`` / ``dtype`` so downstream consumers can call
``.intersection`` / ``.get_level_values`` etc. without crashing.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Sequence

import pandas as pd
import polars as pl

from flextool.process_outputs._inmemory_helpers import (
    empty_index,
    empty_multi_index,
    long_dim,
    to_index,
    to_multi_index,
)
from flextool.process_outputs._solve_sets import solve_sets

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData


# ---------------------------------------------------------------------------
# Per-set helpers
# ---------------------------------------------------------------------------


def _index_or_empty(
    frame_pl: "pl.DataFrame | None",
    *,
    dim: str,
    name: str | None = None,
) -> pd.Index:
    """Return an :class:`pd.Index` for ``frame_pl[dim]`` or an empty Index."""
    name = name if name is not None else long_dim(dim)
    if frame_pl is None or frame_pl.height == 0 or dim not in frame_pl.columns:
        return empty_index(name=name)
    return to_index(frame_pl, dim=dim, name=name)


def _multi_index_or_empty(
    frame_pl: "pl.DataFrame | None",
    *,
    dims: Sequence[str],
    names: Sequence[str] | None = None,
) -> pd.MultiIndex:
    """Return a :class:`pd.MultiIndex` for ``frame_pl[*dims]`` or an
    empty MultiIndex with the given names."""
    if names is None:
        names = [long_dim(d) for d in dims]
    if frame_pl is None or frame_pl.height == 0:
        return empty_multi_index(list(names))
    if not all(d in frame_pl.columns for d in dims):
        return empty_multi_index(list(names))
    return to_multi_index(frame_pl, dims=dims, names=names)


def _commodity_node_from_flex(
    flex_data: "FlexData",
    *,
    attrs: Sequence[tuple[str, str]],
) -> pd.MultiIndex:
    """Derive a ``(commodity, node)`` MultiIndex from FlexData flow_* frames.

    Each entry of ``attrs`` is a ``(field_name, node_column)`` tuple where
    ``field_name`` is a ``flex_data`` attribute that — when present — is a
    polars frame with at least columns ``c`` and ``node_column``.  The
    union of ``(c, node_column)`` across all listed frames is returned
    as a deterministic, deduplicated ``pd.MultiIndex`` with names
    ``("commodity", "node")``.  Returns an empty MultiIndex when nothing
    is populated.

    All Enum columns are cast to Utf8 before crossing the pandas
    boundary to avoid Enum-vs-Utf8 join-key mismatches downstream
    (cf. ``specs/enum_dtype_refactor_handoff.md``).
    """
    pieces: list[pl.DataFrame] = []
    for field_name, node_col in attrs:
        fr = getattr(flex_data, field_name, None)
        if fr is None or fr.height == 0 or node_col not in fr.columns:
            continue
        c_col = "c" if "c" in fr.columns else "commodity"
        if c_col not in fr.columns:
            continue
        pieces.append(
            fr.select(
                pl.col(c_col).cast(pl.Utf8).alias("commodity"),
                pl.col(node_col).cast(pl.Utf8).alias("node"),
            )
        )
    if not pieces:
        return empty_multi_index(["commodity", "node"])
    df = (
        pl.concat(pieces, how="vertical_relaxed")
          .unique()
          .sort("commodity", "node")
          .to_pandas()
    )
    if df.empty:
        return empty_multi_index(["commodity", "node"])
    return pd.MultiIndex.from_frame(df, names=["commodity", "node"])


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
) -> pd.MultiIndex:
    """Derive a ``(process, commodity, node)`` MultiIndex from FlexData
    flow_* frames.

    Each entry of ``attrs`` is a ``(field_name, node_column)`` tuple.  The
    union of ``(p, c, node_column)`` rows across all listed frames is
    returned as a deterministic, deduplicated ``pd.MultiIndex`` with
    names ``("process", "commodity", "node")``.  ``extra_pieces`` are
    already-projected frames (columns ``process``, ``commodity``,
    ``node``) folded into the same union.
    """
    pieces: list[pl.DataFrame] = []
    for field_name, node_col in attrs:
        fr = getattr(flex_data, field_name, None)
        if fr is None or fr.height == 0 or node_col not in fr.columns:
            continue
        c_col = "c" if "c" in fr.columns else "commodity"
        p_col = "p" if "p" in fr.columns else "process"
        if c_col not in fr.columns or p_col not in fr.columns:
            continue
        pieces.append(
            fr.select(
                pl.col(p_col).cast(pl.Utf8).alias("process"),
                pl.col(c_col).cast(pl.Utf8).alias("commodity"),
                pl.col(node_col).cast(pl.Utf8).alias("node"),
            )
        )
    for fr in extra_pieces:
        if fr is not None and fr.height > 0:
            pieces.append(fr.select("process", "commodity", "node"))
    if not pieces:
        return empty_multi_index(["process", "commodity", "node"])
    df = (
        pl.concat(pieces, how="vertical_relaxed")
          .unique()
          .sort("process", "commodity", "node")
          .to_pandas()
    )
    if df.empty:
        return empty_multi_index(["process", "commodity", "node"])
    return pd.MultiIndex.from_frame(
        df, names=["process", "commodity", "node"],
    )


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


def _storage_sets(flex_data: "FlexData", node_state: pd.Index,
                  processes: pd.Index) -> tuple[pd.MultiIndex, pd.Index, pd.MultiIndex]:
    """``(storage, node)`` of the node that holds each storage's state, cut to the state nodes of the solve, the
    internal entities of the built-in storages and ``(storage, process)`` of their internal connections (among
    *processes*) (``FlexData.storage_state_node`` / ``storage_internal_entity``, the storage view's
    classes).

    A state node that no storage claims reports under its own name: only a source below the storage view (the
    in-memory test reader, which writes the node vocabulary) has such nodes."""
    pairs: list[tuple[str, str]] = []
    frame = getattr(flex_data, "storage_state_node", None)
    if frame is not None and frame.height > 0:
        pairs = [(str(st), str(n)) for st, n in frame.select("storage", "n").iter_rows()]
    in_solve = {str(n) for n in node_state}
    pairs = [(st, n) for st, n in pairs if n in in_solve]
    claimed = {n for _, n in pairs}
    pairs += [(str(n), str(n)) for n in node_state if str(n) not in claimed]
    state_node = pd.MultiIndex.from_tuples(sorted(pairs), names=["storage", "node"]) if pairs else (
        pd.MultiIndex.from_arrays([[], []], names=["storage", "node"]))
    internal = getattr(flex_data, "storage_internal_entity", None)
    rows = ([(str(st), str(e)) for st, e in internal.select("storage", "e").iter_rows()]
            if internal is not None and internal.height else [])
    names = sorted({e for _, e in rows})
    in_processes = {str(p) for p in processes}
    flows = sorted((st, e) for st, e in rows if e in in_processes)
    flow_index = (pd.MultiIndex.from_tuples(flows, names=["storage", "process"]) if flows
                  else pd.MultiIndex.from_arrays([[], []], names=["storage", "process"]))
    return state_node, pd.Index(names, name="entity", dtype="object"), flow_index


def read_sets(
    flex_data: "FlexData",
    solution: "Solution",
    *,
    solve_name: str = "solve",
) -> SimpleNamespace:
    """Translate ``FlexData`` set frames into the legacy ``s`` namespace.

    Parameters
    ----------
    flex_data : FlexData
        The polars input bundle the LP was built from.
    solution : polar_high.Solution
        Currently unused — kept for signature symmetry with
        :func:`read_parameters` and to allow future post-solve sets.
    solve_name : str, optional
        The active solve identifier; injected as the leading level on
        sets whose legacy layout was ``(solve, period, …)``.

    Returns
    -------
    SimpleNamespace
        Sets as :class:`pd.Index` / :class:`pd.MultiIndex` /
        :class:`pd.Series` matching the legacy CSV-path signature.
    """
    s = SimpleNamespace()

    # ─── Periods, steps and their links (per solve) ───────────────────────
    for solve_set in solve_sets(flex_data):
        members = solve_set.members
        setattr(s, solve_set.name, pd.MultiIndex.from_arrays(
            [[solve_name] * members.height, *(column.to_list() for column in members.iter_columns())],
            names=["solve", *members.columns]))

    # ─── Process / entity sets ────────────────────────────────────────────
    # entity = nodes ∪ processes
    # The nodes with a balance: nodeBalance (balance, storage) and nodeBalancePeriod (balance_within_period).
    nodes = balance_nodes(flex_data)

    processes = []
    if (flex_data.process_source_sink is not None
            and flex_data.process_source_sink.height > 0):
        processes = (flex_data.process_source_sink.select("p")
                     .unique().to_pandas()["p"].tolist())

    s.entity = pd.Index(nodes + processes, name="entity")
    s.node = pd.Index(nodes, name="node")
    s.process = pd.Index(processes, name="process")

    # process_unit / process_connection — partition of processes.
    unit_set = set()
    if (flex_data.process_unit is not None
            and flex_data.process_unit.height > 0):
        unit_set = set(flex_data.process_unit["p"].to_list())
    s.process_unit = pd.Index(sorted(unit_set), name="process")
    s.process_connection = pd.Index(
        [p for p in processes if p not in unit_set],
        name="process",
    )

    # process_online / process_online_integer / process_online_linear —
    # processes with unit commitment.
    s.process_online = _index_or_empty(
        flex_data.process_online, dim="p", name="process",
    )
    s.process_online_integer = _index_or_empty(
        flex_data.process_online_integer, dim="p", name="process",
    )
    s.process_online_linear = _index_or_empty(
        flex_data.process_online_linear, dim="p", name="process",
    )

    # process_VRE — processes whose source is via a profile_upper
    # method on the source side.  Flextool emits this set distinctly;
    # in FlexData it's encoded via process_profile_upper rows where
    # source ∉ sink (i.e., upstream profile drives the flow).  We
    # leave this as an approximation: union of profile-upper processes
    # constrained to (process, node) pairs.
    if (flex_data.process_profile_upper is not None
            and flex_data.process_profile_upper.height > 0):
        # process_VRE: (process, node) pairs where the process has a
        # profile_upper on its sink (output) arc.  ``calc_storage_vre``
        # filters via ``process_VRE.isin(process_sink)`` and indexes
        # flow_dt / potentialVREgen_dt columns by (process, sink) — so
        # the node
        # half must be the OUTPUT side (sink), matching the convention
        # used by ``process__node__profile__profile_method`` below.
        cols = flex_data.process_profile_upper.columns
        if "sink" in cols:
            ent_dim = "sink"
        elif "source" in cols:
            ent_dim = "source"
        else:
            ent_dim = cols[1] if len(cols) > 1 else cols[0]
        # In the order of the names: the sums over the set are the same to the last digit in every run.
        pdf = (flex_data.process_profile_upper.select(pl.col("p", ent_dim).cast(pl.Utf8))
               .unique().sort("p", ent_dim).to_pandas())
        s.process_VRE = pd.MultiIndex.from_frame(
            pdf, names=["process", "node"],
        )
    else:
        s.process_VRE = empty_multi_index(["process", "node"])

    # process_source_sink: (process, source, sink) tuples.
    s.process_source_sink = _multi_index_or_empty(
        flex_data.process_source_sink, dims=("p", "source", "sink"),
        names=["process", "source", "sink"],
    )

    # process_source_sink_uncapped: the conversion_flow_coeff = 0 arcs (no per-arc capacity, ramp or min-load
    # row in the model); the ramp envelope leaves them out.
    s.process_source_sink_uncapped = _multi_index_or_empty(
        getattr(flex_data, "process_source_sink_uncapped", None), dims=("p", "source", "sink"),
        names=["process", "source", "sink"],
    )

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
    if (flex_data.process_source_sink is not None
            and flex_data.process_source_sink.height > 0):
        pss_pdf = flex_data.process_source_sink.select(
            "p", "source", "sink",
        ).to_pandas()

        rows: list[tuple[str, str, str, str, str, str]] = []
        for p, src, snk in zip(
            pss_pdf["p"], pss_pdf["source"], pss_pdf["sink"],
        ):
            if src == p or snk == p:
                # Indirect / noConversion form — already split, always=orig.
                rows.append((p, "method_1way_1var_LP", src, snk, src, snk))
            else:
                # Direct-method arc — emit BOTH always-process variants so
                # downstream consumers get a source-side and a sink-side
                # column in r.flow_dt (with slope applied on the source
                # side).  See process_arc_unions write_process_arc_unions
                # at L248-263 for the legacy equivalent.
                rows.append((p, "method_1way_1var_LP", src, snk, src, p))
                rows.append((p, "method_1way_1var_LP", src, snk, p, snk))
        rows = list(dict.fromkeys(rows))
        cols = ["process", "method", "orig_source", "orig_sink",
                "always_source", "always_sink"]
        s.process_method_sources_sinks = pd.MultiIndex.from_frame(
            pd.DataFrame(rows, columns=cols),
            names=cols,
        )
    else:
        s.process_method_sources_sinks = empty_multi_index(
            ["process", "method", "orig_source", "orig_sink",
             "always_source", "always_sink"],
        )

    # process_method — variable-style classification (1var_LP, 2var_LP,
    # …).  Currently approximated as ``method_1way_1var_LP`` for every
    # process that appears in ``process_source_sink``; this is the
    # legacy seed the rest of the reader has always carried.
    if (flex_data.process_source_sink is not None
            and flex_data.process_source_sink.height > 0):
        pdf = flex_data.process_source_sink.select("p").unique().to_pandas()
        pdf["method"] = "method_1way_1var_LP"
        # Tag method_2way_1var_off processes correctly (the .mod's
        # single-signed-flow 2-way method).  ``calc_connections`` keys on
        # this label to KEEP the sign of the flow (positive = node_1→node_2,
        # negative = the reverse) instead of clipping it at 0 like a 2-var
        # connection.  Without this, a forced reverse flow would be clipped
        # away.  ``process_source_sink_2way_1var`` is the engine-side set of
        # those arcs (DC + non-DC).
        twoway1var = getattr(flex_data, "process_source_sink_2way_1var", None)
        if twoway1var is not None and twoway1var.height > 0:
            tw_procs = set(twoway1var.select("p").unique().to_pandas()["p"])
            pdf.loc[pdf["p"].isin(tw_procs), "method"] = \
                "method_2way_1var_off"
        s.process_method = pd.MultiIndex.from_frame(
            pdf, names=["process", "method"],
        )
    else:
        s.process_method = empty_multi_index(["process", "method"])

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
    pmle = getattr(flex_data, "process_min_load_eff", None)
    if pmle is not None and pmle.height > 0 and "p" in pmle.columns:
        pdf = pmle.select("p").unique().to_pandas()
        pdf["method"] = "min_load_efficiency"
        s.process__ct_method = pd.MultiIndex.from_frame(
            pdf, names=["process", "method"],
        )
    else:
        s.process__ct_method = empty_multi_index(["process", "method"])

    # method_1var_per_way — flextool's 1var-per-way method names.
    s.method_1var_per_way = pd.Index(
        ["method_1way_1var_off", "method_1way_1var_LP",
         "method_1way_1var_MIP", "method_2way_1var_off",
         "method_2way_1var_LP", "method_2way_1var_MIP"],
        name="method",
    )

    # process__node__profile__profile_method — DataFrame from FlexData
    # process_profile_upper / lower / fixed.
    pieces: list[pd.DataFrame] = []
    for fld, method in (
        (flex_data.process_profile_upper, "upper_limit"),
        (flex_data.process_profile_lower, "lower_limit"),
        (flex_data.process_profile_fixed, "equality"),
    ):
        if fld is not None and fld.height > 0:
            pdf = fld.to_pandas().copy()
            cols = pdf.columns.tolist()
            # canonical: (p, source, sink, f) → (process, node, profile, method)
            if "f" in cols:
                pdf = pdf.rename(columns={"p": "process", "f": "profile"})
                # node = sink (output) by convention
                if "sink" in pdf.columns:
                    pdf["node"] = pdf["sink"]
                elif "source" in pdf.columns:
                    pdf["node"] = pdf["source"]
                else:
                    pdf["node"] = ""
                pdf["profile_method"] = method
                pieces.append(pdf[["process", "node", "profile", "profile_method"]])
    if pieces:
        all_df = pd.concat(pieces, ignore_index=True)
        s.process__node__profile__profile_method = pd.MultiIndex.from_frame(
            all_df,
            names=["process", "node", "profile", "profile_method"],
        )
    else:
        s.process__node__profile__profile_method = empty_multi_index(
            ["process", "node", "profile", "profile_method"]
        )

    # ─── Node-related sets ────────────────────────────────────────────────
    node_types = _node_types(flex_data)
    s.node_state = pd.Index(
        [n for n, t in node_types.items() if t == "storage"], name="node",
    )
    s.storage_state_node, s.storage_internal, s.storage_flow = _storage_sets(
        flex_data, s.node_state, s.process_connection)
    tie = getattr(flex_data, "storage_tie", None)
    # (process, node) of the flow processes invested together with a built-in storage's state node.
    s.storage_tie = (pd.MultiIndex.from_tuples(sorted((str(p), str(n)) for p, n in tie.select("p", "n").iter_rows()),
                                               names=["process", "node"])
                     if tie is not None and tie.height else pd.MultiIndex.from_arrays([[], []], names=["process", "node"]))
    conversion = getattr(flex_data, "storage_unit_conversion", None)
    # {storage: unit_conversion} of the storages that give one (node units per storage unit).
    s.storage_conversion = ({str(st): float(c) for st, c in conversion.select("storage", "value").iter_rows()}
                            if conversion is not None and conversion.height else {})
    s.node_balance = pd.Index(
        [n for n, t in node_types.items() if t in ("balance", "storage")],
        name="node",
    )
    s.node_balance_period = pd.Index(
        [n for n, t in node_types.items() if t == "balance_within_period"],
        name="node",
    )
    # node_self_discharge — nodes with non-zero self-discharge.
    if (flex_data.p_state_self_discharge is not None
            and flex_data.p_state_self_discharge.frame.height > 0):
        s.node_self_discharge = pd.Index(
            (flex_data.p_state_self_discharge.frame
                .filter(pl.col("value") != 0.0)
                .select("n").unique().to_pandas()["n"].tolist()),
            name="node",
        )
    else:
        s.node_self_discharge = pd.Index([], name="node", dtype="object")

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
    binding_pieces: list[tuple[str, str]] = []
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
    for attr_name, method_string in bind_projections:
        frame = getattr(flex_data, attr_name, None)
        if frame is not None and frame.height > 0:
            for n in frame["n"].to_list():
                binding_pieces.append((n, method_string))
    if binding_pieces:
        s.node__storage_binding_method = pd.MultiIndex.from_tuples(
            binding_pieces, names=["node", "method"],
        )
    else:
        s.node__storage_binding_method = empty_multi_index(["node", "method"])

    s.node__inflow_method = empty_multi_index(["node", "method"])
    # The node parameter storage_nested_method (the same in every solve; the storage usage output).
    nsm = getattr(flex_data, "node__storage_nested_method", None)
    if nsm is not None and nsm.height > 0 and {"node", "method"}.issubset(nsm.columns):
        s.node__storage_nested_method = pd.MultiIndex.from_frame(
            nsm.select(pl.col("node").cast(pl.Utf8), pl.col("method").cast(pl.Utf8))
            .unique(maintain_order=True).to_pandas(),
            names=["node", "method"],
        )
    else:
        s.node__storage_nested_method = empty_multi_index(["node", "method"])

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
    if (flex_data.process_source_canonical is not None
            and flex_data.process_source_canonical.height > 0):
        s.process_source = pd.MultiIndex.from_frame(
            flex_data.process_source_canonical.to_pandas(),
            names=["process", "source"],
        )
    elif (flex_data.process_source_sink is not None
            and flex_data.process_source_sink.height > 0):
        from flextool.engine.input._axis_enums import keys_utf8
        pss_pl = keys_utf8(flex_data.process_source_sink, ["p", "source", "sink"])
        src_df = (pss_pl.filter(pl.col("source") != pl.col("p"))
                  .select("p", "source").unique().to_pandas())
        s.process_source = pd.MultiIndex.from_frame(src_df, names=["process", "source"])
    else:
        s.process_source = empty_multi_index(["process", "source"])

    if (flex_data.process_sink_canonical is not None
            and flex_data.process_sink_canonical.height > 0):
        s.process_sink = pd.MultiIndex.from_frame(
            flex_data.process_sink_canonical.to_pandas(),
            names=["process", "sink"],
        )
    elif (flex_data.process_source_sink is not None
            and flex_data.process_source_sink.height > 0):
        from flextool.engine.input._axis_enums import keys_utf8
        pss_pl = keys_utf8(flex_data.process_source_sink, ["p", "source", "sink"])
        snk_df = (pss_pl.filter(pl.col("sink") != pl.col("p"))
                  .select("p", "sink").unique().to_pandas())
        s.process_sink = pd.MultiIndex.from_frame(snk_df, names=["process", "sink"])
    else:
        s.process_sink = empty_multi_index(["process", "sink"])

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
    s.commodity_with_ladder = _index_or_empty(
        getattr(flex_data, "commodity_with_ladder", None), dim="c", name="commodity",
    )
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
    s.group_co2_price = pd.Index([], name="group", dtype="object")
    s.group_co2_limit = pd.Index([], name="group", dtype="object")
    if (flex_data.p_co2_price is not None
            and flex_data.p_co2_price.frame.height > 0):
        s.group_co2_price = pd.Index(
            flex_data.p_co2_price.frame.select("g").unique()
                .to_pandas()["g"].tolist(),
            name="group",
        )
    # Groups limited by either the annual cap (``co2_max_annual``) or the
    # cumulative cap (``co2_max_cumulative``).  Both feed the group-level
    # CO2 attribution; omitting the cumulative cap dropped ``co2_method = cumulative``
    # groups from the group CO2 reports.
    _limit_groups: list = []
    for _cap in (flex_data.group_co2_max_annual, flex_data.group_co2_max_cumulative):
        if _cap is not None and _cap.height > 0:
            _gcol = _cap.columns[0]
            _limit_groups += (_cap.select(_gcol).unique()
                              .to_pandas()[_gcol].tolist())
    if _limit_groups:
        s.group_co2_limit = pd.Index(
            list(dict.fromkeys(_limit_groups)), name="group")

    # d_leaf — (period, leaf) scenario-tree membership (Q16, #52/#58): a
    # pre-reveal trunk period belongs to every leaf that shares it; a
    # post-reveal period belongs to exactly one.  Empty / single-leaf
    # outside a genuinely multi-leaf stochastic solve.  Used by the CO2
    # outputs to report per scenario path instead of pooling every leaf's
    # periods into one number (the output-side analogue of c18c's
    # ``co2_max_cumulative_path`` cap fix).
    s.d_leaf = _multi_index_or_empty(
        flex_data.d_leaf, dims=("d", "leaf"), names=("period", "leaf"),
    )

    # ─── Group-related sets ───────────────────────────────────────────────
    s.groupInertia = _index_or_empty(flex_data.groupInertia, dim="g", name="group")
    s.groupCapacityMargin = _index_or_empty(
        flex_data.groupCapacityMargin, dim="g", name="group",
    )

    # Aggregator / dispatch group sets — empty by default; populated
    # when nodeGroupDispatch features are configured.  No FlexData
    # field carries these directly today.
    s.nodeGroupDispatch = pd.Index([], name="group", dtype="object")
    s.flowAggregator = pd.Index([], name="group", dtype="object")
    s.nodeGroupIndicators = pd.Index([], name="group", dtype="object")
    s.flowGroupIndicators = pd.Index([], name="group", dtype="object")
    s.nodeGroupDispatch__connection_Not_in_aggregate = empty_multi_index(
        ["group", "connection"]
    )
    s.nodeGroupDispatch__process__unit__to_node_Not_in_aggregate = empty_multi_index(
        ["group", "process", "unit", "node"]
    )
    s.nodeGroupDispatch__process__node__to_unit_Not_in_aggregate = empty_multi_index(
        ["group", "process", "node", "unit"]
    )
    s.nodeGroupDispatch__process__connection__to_node_Not_in_aggregate = empty_multi_index(
        ["group", "process", "connection", "node"]
    )
    s.nodeGroupDispatch__process__node__to_connection_Not_in_aggregate = empty_multi_index(
        ["group", "process", "node", "connection"]
    )
    s.nodeGroupDispatch__processGroup_Unit_to_group = empty_multi_index(
        ["group", "group_aggregate"]
    )
    s.nodeGroupDispatch__processGroup__process__unit__to_node = empty_multi_index(
        ["group", "group_aggregate", "process", "unit", "node"]
    )
    s.nodeGroupDispatch__processGroup_Group_to_unit = empty_multi_index(
        ["group", "group_aggregate"]
    )
    s.nodeGroupDispatch__processGroup__process__node__to_unit = empty_multi_index(
        ["group", "group_aggregate", "process", "node", "unit"]
    )
    s.nodeGroupDispatch__processGroup_Connection = empty_multi_index(
        ["group", "group_aggregate"]
    )
    s.nodeGroupDispatch__processGroup__process__connection__to_node = empty_multi_index(
        ["group", "group_aggregate", "process", "connection", "node"]
    )
    s.nodeGroupDispatch__processGroup__process__node__to_connection = empty_multi_index(
        ["group", "group_aggregate", "process", "node", "connection"]
    )
    s.nodeGroupDispatch__process_fully_inside = empty_multi_index(
        ["group", "process"]
    )

    # group_node — (group, node) from group_node FlexData field.
    if (flex_data.group_node is not None
            and flex_data.group_node.height > 0):
        cols = flex_data.group_node.columns
        s.group_node = pd.MultiIndex.from_frame(
            flex_data.group_node.to_pandas(),
            names=[long_dim(c) for c in cols],
        )
    else:
        s.group_node = empty_multi_index(["group", "node"])
    s.group_process = empty_multi_index(["group", "process"])
    s.group_process_node = empty_multi_index(["group", "process", "node"])

    # upDown — flextool's known up/down set.
    s.upDown = pd.Index(["up", "down"], name="updown")

    # ─── DC power flow sets ───────────────────────────────────────────────
    s.node_dc_power_flow = _index_or_empty(
        flex_data.node_dc_power_flow, dim="n", name="node",
    )
    s.connection_dc_power_flow = _index_or_empty(
        flex_data.connection_dc_power_flow, dim="p", name="connection",
    )

    return s


# ---------------------------------------------------------------------------
# Multi-solve wrapper
# ---------------------------------------------------------------------------


def _multi_index_has_solve(obj) -> bool:
    if isinstance(obj, pd.MultiIndex):
        return "solve" in (obj.names or ())
    return False


def with_static_attrs(ns: SimpleNamespace, static_ns: SimpleNamespace, solve_keyed) -> SimpleNamespace:
    """``ns`` with every attribute that is not solve-keyed (``solve_keyed(value)`` False) taken from ``static_ns``.

    The static sets / parameters of a sub-solve whose ``reduce_*_detail_method`` reduced its data come from its
    pre-transform data (``preprocess._reduce_detail.output_static_view``), the solve-keyed ones from the reduced
    data, so a reduced last solve does not erase the tables of earlier full solves."""
    out = SimpleNamespace()
    for attr, value in vars(ns).items():
        setattr(out, attr, value if solve_keyed(value) or not hasattr(static_ns, attr)
                else getattr(static_ns, attr))
    return out


def read_sets_static(flex_data: "FlexData", solution, *, solve_name: str = "solve") -> SimpleNamespace:
    """:func:`read_sets` of ``flex_data``, with the static sets of its output static view when the cascade reduced
    its detail (:func:`with_static_attrs`); the plain :func:`read_sets` otherwise."""
    from flextool.engine.preprocess._reduce_detail import static_data

    ns = read_sets(flex_data, solution, solve_name=solve_name)
    view = static_data(flex_data)
    if view is flex_data:
        return ns
    return with_static_attrs(ns, read_sets(view, solution, solve_name=solve_name), _multi_index_has_solve)


