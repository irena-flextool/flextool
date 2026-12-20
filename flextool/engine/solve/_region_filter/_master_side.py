"""The master / region boundary of constraints and groups: the side of each user constraint, the feature groups
and the investment-limit fields a side keeps, the groups whose limit binds, and the CO2 partition."""
from __future__ import annotations

import polars as pl

from polar_high import Param

from flextool.engine.preprocess.flex_data import FlexData


#: The side of the Benders master in :func:`_user_constraint_sides` (the others are region names).
MASTER_SIDE = "the Benders master"


def constraint_terms(data: FlexData) -> dict[str, tuple[set[str], set[str]]]:
    """``{constraint: (nodes, processes)}``: the entities of each user constraint's terms — the nodes of its node
    terms (``p_node_constraint_*``), the processes of its flow terms (``flow_constraint_idx``,
    ``p_flow_constraint_coef``) and process terms (``p_process_constraint_*``)."""
    from flextool.engine.solve._region_filter._field_rules import (
        CONSTRAINT_FLOW_TERMS, CONSTRAINT_NODE_TERMS, CONSTRAINT_PROCESS_TERMS)

    out: dict[str, tuple[set[str], set[str]]] = {}
    for names, col, slot in ((CONSTRAINT_NODE_TERMS, "n", 0), (CONSTRAINT_FLOW_TERMS, "p", 1),
                             (CONSTRAINT_PROCESS_TERMS, "p", 1)):
        for name in names:
            obj = getattr(data, name, None)
            frame = obj.frame if isinstance(obj, Param) else obj
            if frame is None or frame.height == 0 or "cn" not in frame.columns or col not in frame.columns:
                continue
            for cn, e in frame.select(pl.col("cn").cast(pl.Utf8), pl.col(col).cast(pl.Utf8)).unique().iter_rows():
                out.setdefault(cn, (set(), set()))[slot].add(e)
    return out


def process_sides(pss: pl.DataFrame | None, node_side: dict[str, str],
                  master_procs: "frozenset[str] | set[str]") -> dict[str, str]:
    """``{process: side}``: :data:`MASTER_SIDE` for a process the master holds (*master_procs*) or one whose arcs
    end on more than one side (a connection between regions, its flows are the master's), else the side of its
    nodes (*node_side*: ``{node: region or MASTER_SIDE}``).  A process with no node in *node_side* is left out."""
    sides: dict[str, set[str]] = {}
    if pss is not None and pss.height > 0:
        for p, source, sink in pss.select(pl.col("p", "source", "sink").cast(pl.Utf8)).iter_rows():
            for n in (source, sink):
                if n in node_side:
                    sides.setdefault(p, set()).add(node_side[n])
    out = {p: (next(iter(s)) if len(s) == 1 else MASTER_SIDE) for p, s in sides.items()}
    out.update({p: MASTER_SIDE for p in master_procs})
    return out


def _user_constraint_sides(
    data: FlexData,
    region_nodes: dict[str, set[str]],
    master_nodes: "frozenset[str] | set[str]",
    master_local_procs: "frozenset[str] | set[str]",
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Per user constraint, the decomposition sides of its terms: a region name or :data:`MASTER_SIDE`.

    The side of a node term is the node's region or the master (a master-hosted node, *master_nodes*); of a flow
    or process term, its process's side (:func:`process_sides`: the master for *master_local_procs* and the
    connections between regions).  Shared nodes and processes (in no region, not the master's) are on no side.

    Returns ``(sides_by_cn, refs_by_cn)``; ``refs_by_cn`` holds ``"entity (side)"`` strings for messages.
    """
    node_side = {n: r for r, ns in region_nodes.items() for n in ns}
    node_side.update({n: MASTER_SIDE for n in master_nodes})
    proc_side = process_sides(data.process_source_sink, node_side, master_local_procs)
    sides_by_cn: dict[str, set[str]] = {}
    refs_by_cn: dict[str, set[str]] = {}
    for cn, (nodes, procs) in constraint_terms(data).items():
        for e, side in [(n, node_side.get(n)) for n in nodes] + [(p, proc_side.get(p)) for p in procs]:
            if side is not None:
                sides_by_cn.setdefault(cn, set()).add(side)
                refs_by_cn.setdefault(cn, set()).add(f"{e} ({side})")
    return sides_by_cn, refs_by_cn


def _master_side_constraint_ids(
    data: FlexData,
    region_nodes: dict[str, set[str]],
    master_nodes: "frozenset[str] | set[str]",
    master_local_procs: "frozenset[str] | set[str]",
) -> set[str]:
    """The user constraints whose every term is the master's (:func:`_user_constraint_sides`).  They live whole in
    the Benders master: :func:`master_network_data` keeps exactly their rows and no region has a term of them.
    Assumes :func:`_validate_user_constraints` ran (no constraint on two sides)."""
    sides_by_cn, _ = _user_constraint_sides(data, region_nodes, master_nodes, master_local_procs)
    return {cn for cn, sides in sides_by_cn.items() if sides == {MASTER_SIDE}}


#: Group-feature SET fields (``g`` column): a group present in one of these
#: activates the corresponding group-level constraint family
#: (capacity margin / inertia / non-sync / reserve requirement).  Membership is ``group_node``.
_GROUP_FEATURE_SET_FIELDS: tuple[str, ...] = (
    "groupCapacityMargin", "groupInertia", "groupNonSync",
    "reserve_upDown_group", "reserve_upDown_group_method_timeseries",
    "reserve_upDown_group_method_dynamic", "reserve_upDown_group_method_n_1",
)

#: Group-feature PARAM fields (``g`` dimension) filtered alongside
#: the set fields when partitioning feature groups to the master.
_GROUP_FEATURE_PARAM_FIELDS: tuple[str, ...] = (
    "p_inv_group_cap", "p_group_capacity_for_scaling",
    "pdGroup_capacity_margin",
    "pdtReserve_upDown_group_reservation", "p_reserve_upDown_group_penalty_reserve",
    "p_reserve_upDown_group_reserve_duration", "p_reserve_upDown_group_increase_reserve_ratio",
)


def _master_side_feature_groups(
    data: FlexData,
    all_region_nodes: set[str],
    master_nodes: "frozenset[str] | set[str]",
) -> set[str]:
    """Feature-carrying groups whose member nodes are ALL master-hosted.

    A group in one of the :data:`_GROUP_FEATURE_SET_FIELDS` sets with
    at least one master-hosted member must have EVERY member
    master-hosted — the group constraint sums over its members and
    cannot be enforced whole on either side otherwise (hard error,
    never a silent degrade).  Groups with no master members are left to
    the regions (today's semantics); bare ``group_node`` membership
    rows of non-feature groups are filtered silently.
    """
    feature_gs: set[str] = set()
    for fld in _GROUP_FEATURE_SET_FIELDS:
        f = getattr(data, fld, None)
        if f is not None and f.height > 0:
            feature_gs |= set(f["g"].cast(pl.Utf8).to_list())
    if not feature_gs:
        return set()
    members_by_g: dict[str, set[str]] = {}
    gn = data.group_node
    if gn is not None:
        for r in gn.iter_rows(named=True):
            members_by_g.setdefault(r["g"], set()).add(r["n"])
    master = set(master_nodes)
    kept: set[str] = set()
    for g in sorted(feature_gs):
        members = members_by_g.get(g, set())
        master_hit = members & master
        if not master_hit:
            continue
        if members <= master:
            kept.add(g)
            continue
        raise RuntimeError(
            f"split: feature-carrying group {g!r} straddles the "
            f"region/master boundary — it has master-hosted member "
            f"node(s) {sorted(master_hit)} AND non-master member(s) "
            f"{sorted(members - master)}.  A group-level constraint "
            f"(capacity margin / inertia / non-sync / reserve requirement) sums over its "
            f"members and cannot be split between a region subproblem "
            f"and the Benders master — regroup the nodes so every "
            f"member is on one side."
        )
    return kept


#: Entity-keyed (``e``) investment / retirement limit sets and Params (the rows of ``_cumulative_invest`` and the
#: per-entity maxima of ``model/core/``).  A region keeps the rows of its own entities only (item 286).
_ENTITY_LIMIT_FIELDS: tuple[str, ...] = (
    "ed_invest_period_set", "ed_divest_period_set",
    "ed_invest_min_period", "ed_divest_min_period", "ed_invest_max_period", "ed_divest_max_period",
    "e_invest_total", "e_divest_total",
    "e_invest_min_total", "e_divest_min_total", "e_invest_max_total", "e_divest_max_total",
    "ed_invest_cumulative", "ed_cumulative_max_capacity", "ed_cumulative_min_capacity",
)

#: Group-keyed (``g``) investment / retirement / cumulative-capacity limit sets (membership ``group_entity``).
_GROUP_LIMIT_SET_FIELDS: tuple[str, ...] = (
    "g_invest_period", "g_divest_period", "g_invest_total", "g_divest_total", "g_invest_cumulative",
)

#: The group limit Params filtered alongside :data:`_GROUP_LIMIT_SET_FIELDS`.
_GROUP_LIMIT_PARAM_FIELDS: tuple[str, ...] = (
    "p_group_invest_max_period", "p_group_invest_min_period",
    "p_group_retire_max_period", "p_group_retire_min_period",
    "p_group_invest_max_total", "p_group_invest_min_total",
    "p_group_retire_max_total", "p_group_retire_min_total",
    "pd_group_cumulative_max_capacity", "pd_group_cumulative_min_capacity",
)


#: The group limit Params of :data:`_GROUP_LIMIT_PARAM_FIELDS` that are minima (the others are maxima).
_GROUP_LIMIT_MIN_FIELDS: frozenset[str] = frozenset(f for f in _GROUP_LIMIT_PARAM_FIELDS if "_min_" in f)


def _limit_groups(data: FlexData) -> dict[str, str]:
    """``{group: "min" | "max"}``: the groups whose investment, retirement or cumulative-capacity limit has a value
    that binds a sum over the group's members ("min" when one of them is a minimum).

    A group counts only with an ``invest_method`` that enables its limit (it is in a set of
    :data:`_GROUP_LIMIT_SET_FIELDS`) **and** a value of a limit parameter (:data:`_GROUP_LIMIT_PARAM_FIELDS`) in
    the solve: a method alone (or a value in an alternative outside the scenario) makes no row.  A minimum is a
    value > 0 (the readers drop 0 and ``-inf``); a maximum a finite value > 0: ``inf`` is no limit, and a maximum
    of 0 splits exactly between regions (each region's members then build or retire nothing, as the whole group).
    """
    enabled: set[str] = set()
    for fld in _GROUP_LIMIT_SET_FIELDS:
        f = getattr(data, fld, None)
        if f is not None and f.height > 0 and "g" in f.columns:
            enabled |= {str(g) for g in f.get_column("g").to_list()}
    out: dict[str, str] = {}
    if not enabled:
        return out
    for fld in _GROUP_LIMIT_PARAM_FIELDS:
        p = getattr(data, fld, None)
        frame = getattr(p, "frame", None)
        if frame is None or frame.height == 0 or "g" not in frame.columns or "value" not in frame.columns:
            continue
        value = pl.col("value").cast(pl.Float64)
        binding = (value > 0) if fld in _GROUP_LIMIT_MIN_FIELDS else (value.is_finite() & (value > 0))
        kind = "min" if fld in _GROUP_LIMIT_MIN_FIELDS else "max"
        for g in frame.filter(binding).get_column("g").cast(pl.Utf8).unique().to_list():
            if g in enabled and out.get(g) != "min":
                out[g] = kind
    return out


def _co2_master_partition(
    data: FlexData,
    master_local_triples: set[tuple[str, str, str]],
    master_local_procs: "set[str] | frozenset[str]" = frozenset(),
) -> set[str]:
    """Validate the CO2-capped groups against the master boundary and
    return those whose EVERY capped term is on the master side (those cap
    constraints live whole in the master).

    A capped emission (``flow_from_co2_capped*``) or removal credit
    (``flow_to_co2_capped`` / ``_capped_total``, item #19) is on the
    master side when its arc is master-local.  A start-up draw
    (``startup_from_co2_capped`` / ``_capped_total``,
    unit__inputNode.startup_input_method) is a term on the unit's
    ``v_startup``: it is on the master side when the unit is a
    master-local process (``master_local_procs``), else on the region
    side (the unit's own region subproblem).

    A CO2 row on a severed arc (a region↔master coupling or a connection
    between regions) is refused before this by
    :func:`~flextool.engine.solve._region_filter._checks._validate_co2_on_severed_arcs`.

    Hard error (never a silent degrade): a capped group mixing
    master-side and region-side terms — the shared cap cannot be
    enforced on either side alone.
    """
    master_flags_by_g: dict[str, list[bool]] = {}
    for fld in ("flow_from_co2_capped", "flow_from_co2_capped_noEff",
                "flow_from_co2_capped_total",
                "flow_from_co2_capped_total_noEff",
                "flow_to_co2_capped", "flow_to_co2_capped_total"):
        df = getattr(data, fld, None)
        if df is None or df.height == 0:
            continue
        for p, source, sink, g in df.select(pl.col("p", "source", "sink", "g").cast(pl.Utf8)).iter_rows():
            master_flags_by_g.setdefault(g, []).append((p, source, sink) in master_local_triples)
    for fld in ("startup_from_co2_capped", "startup_from_co2_capped_total"):
        df = getattr(data, fld, None)
        if df is None or df.height == 0:
            continue
        for p, g in df.select(pl.col("p").cast(pl.Utf8), pl.col("g").cast(pl.Utf8)).iter_rows():
            master_flags_by_g.setdefault(g, []).append(p in master_local_procs)
    kept: set[str] = set()
    for g in sorted(master_flags_by_g):
        flags = master_flags_by_g[g]
        if all(flags):
            kept.add(g)
        elif any(flags):
            raise RuntimeError(
                f"split: CO2-capped group {g!r} straddles the "
                f"region/master boundary — it caps both master-local "
                f"and region-side flows (a removal credit counts like "
                f"an emission; a start-up draw is on its unit's side).  A shared CO2 cap cannot be "
                f"split between a region subproblem and the Benders "
                f"master — regroup so every capped flow is on one side."
            )
    return kept
