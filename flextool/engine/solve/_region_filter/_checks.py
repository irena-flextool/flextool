"""The checks of a split: units listed in the wrong region, terms of master units, start-up nodes, user
constraints and feature groups across the boundary, severed connections that the half-flows cannot carry, and
the warning on integer columns in a region subproblem."""
from __future__ import annotations

import polars as pl

from flextool.engine.preprocess.flex_data import FlexData
from flextool.engine.model import _dc_power_flow, _whole_units
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._reserve_methods import EXACT_SUBUNIT

from flextool.engine.solve._region_filter._regions import _logger, process_regions
from flextool.engine.solve._region_filter._master_side import MASTER_SIDE, _limit_groups, _user_constraint_sides


# ---------------------------------------------------------------------------
# Master-hosted-node validation + region scrubbing
# ---------------------------------------------------------------------------


def _validate_listed_units(pss: pl.DataFrame | None, region_nodes: dict[str, set[str]],
                           region_procs: dict[str, set[str]], in_master: "frozenset[str] | set[str]",
                           units: set[str]) -> None:
    """Raise when a region group lists a unit none of whose nodes is in that region (all in other regions): the
    split would keep the unit in the listing region, where its nodes have no balance (its flows would be lost)."""
    regions_of = process_regions(pss, region_nodes)
    bad = [f"{p} (listed in {r}, its nodes in {', '.join(sorted(regions_of[p]))})"
           for r, ps in sorted(region_procs.items()) for p in sorted(ps)
           if p in units and p not in in_master and p in regions_of and r not in regions_of[p]]
    if bad:
        raise FlexToolConfigError(
            "Benders decomposition: unit(s) listed in a region group that has none of their nodes: "
            + "; ".join(bad) + ".  A unit belongs to the region of its nodes: list it in that region's group "
            "(group__unit), or remove it from the group (listing units is optional).")


def _validate_processes_have_a_side(data: FlexData, shared_procs: set[str]) -> None:
    """Raise on units and connections with no node in a region or in the master (*shared_procs*: their nodes are
    all commodity nodes or other nodes without a balance in no region): the split would copy them into every region
    subproblem, so their costs and forced flows would be counted once per region."""
    if not shared_procs:
        return
    from flextool.engine.solve._region_filter._arcs import _unit_names

    units = _unit_names(data)
    names = [f"{'unit' if p in units else 'connection'} {p}" for p in sorted(shared_procs)]
    raise FlexToolConfigError(
        "Benders decomposition: " + ", ".join(names) + " has no node in a region (its nodes are commodity nodes or "
        "other nodes of no region), so no region subproblem owns it and each would count its costs.  Connect it to "
        "a node of a region group, or leave it out of the solve.")


def _validate_master_units(data: FlexData, units: "frozenset[str] | set[str]", region_nodes: dict[str, set[str]],
                           ) -> None:
    """Raise when something that a region subproblem holds reads a term of a master unit other than its flows
    (which the region sees as half-flows): a reserve, a start-up draw from a region node, a capacity margin /
    inertia / non-synchronous group with one of the unit's region nodes, a flowGroup flow limit
    (``_cross_connection_flow_references``), or integer online variables (the master would become a mixed-integer
    problem).  A min-load section (min_load_efficiency) is no such term: it enters a node balance only on the
    efficiency arc of a direct unit (``flow_from_nodeBalance_eff``), and a master unit's arcs go through the unit
    (``noEff``; the section is in its conversion row, in the master)."""
    if not units:
        return
    from flextool.engine.model import _group_slack

    node_region = {n: r for r, ns in region_nodes.items() for n in ns}
    region_nodes_of: dict[str, set[str]] = {}
    pss = data.process_source_sink
    for p, source, sink in pss.select(pl.col("p", "source", "sink").cast(pl.Utf8)).iter_rows():
        if p in units:
            region_nodes_of.setdefault(p, set()).update(n for n in (source, sink) if n in node_region)
    problems: dict[str, list[str]] = {}

    def _names(frame, col: str = "p") -> set[str]:
        return (set() if frame is None or frame.height == 0
                else {str(x) for x in frame.get_column(col).cast(pl.Utf8).to_list()})

    for p in sorted(units & _names(getattr(data, "process_reserve_upDown_node_active", None))):
        problems.setdefault(p, []).append("a reserve: provide it from units of the reserve's region")
    startup_pn = getattr(data, "process_startup_node", None)
    if startup_pn is not None and startup_pn.height > 0:
        for p, n in startup_pn.select(pl.col("p").cast(pl.Utf8), pl.col("n").cast(pl.Utf8)).iter_rows():
            if p in units and n in node_region:
                problems.setdefault(p, []).append(
                    f"start-up energy from node {n!r} of {node_region[n]}: take it from a commodity node")
    if not getattr(data, "relax_integrality", False):
        for p in sorted(units & _names(getattr(data, "process_online_integer", None))):
            problems.setdefault(p, []).append(
                "integer online variables: use startup_method linear, or reduce_unit_detail_method integers")
    gn = data.group_node
    if gn is not None and gn.height > 0:
        members: dict[str, set[str]] = {}
        for g, n in gn.select(pl.col("g").cast(pl.Utf8), pl.col("n").cast(pl.Utf8)).iter_rows():
            members.setdefault(g, set()).add(n)
        for what, set_name, active in (("capacity margin", "groupCapacityMargin", _group_slack.has_capacity_margin),
                                       ("inertia", "groupInertia", _group_slack.has_inertia),
                                       ("non-synchronous", "groupNonSync", _group_slack.has_non_sync)):
            groups = getattr(data, set_name, None)
            if groups is None or groups.height == 0 or not active(data):
                continue
            for g in sorted(_names(groups, "g")):
                for p in sorted(units):
                    if region_nodes_of.get(p, set()) & members.get(g, set()):
                        problems.setdefault(p, []).append(
                            f"{what} group {g!r} at one of its nodes: take the unit's nodes out of the group")
    for ref in (r for r in _cross_connection_flow_references(data, set(units)) if r.startswith("flowGroup")):
        p = ref.rsplit("'", 2)[-2]
        problems.setdefault(p, []).append(ref.replace("connection", "unit") + ": leave the unit out of it")
    if problems:
        raise FlexToolConfigError(
            "Benders decomposition: units with nodes in more than one region (or in a region and the master), and "
            "the units and connections of a user constraint over more than one region, are solved in the Benders "
            "master, and the region subproblems see only their flows, so these cannot be split: "
            + "; ".join(f"{p} ({', '.join(why)})" for p, why in sorted(problems.items()))
            + ".  Or put all nodes of the unit in one region, or write one user constraint per region.")


def _validate_whole_units(data: FlexData) -> None:
    """Raise when the solve decides capacity in whole units (``capacity_integrality_method`` *integer*): the cuts need the duals
    of the regions, which a mixed-integer region has not, and the master's optimum as the lower bound comes from an LP that is
    solved again in each round."""
    names = sorted(_whole_units.deciding(data))
    if names and not data.relax_whole_units:
        raise FlexToolConfigError(
            f"Benders decomposition cannot decide capacity in whole units (capacity_integrality_method integer): "
            f"{', '.join(names)}.  Use linear, or reduce_network_detail_method whole_units in this solve (any capacity), or solve "
            "the model without Benders decomposition.")


def _validate_startup_nodes(data: FlexData, region_nodes: dict[str, set[str]],
                            region_procs: dict[str, set[str]],
                            master_hosted_nodes: "frozenset[str] | set[str]" = frozenset(),
                            in_master: "frozenset[str] | set[str]" = frozenset()) -> None:
    """Hard-error on a unit that takes start-up energy (``process_startup_node``, startup_input_method) from a node
    of a region the unit is not in, or from a master-hosted node: the draw is a term on the unit's units started,
    which live in the unit's own region subproblem, so it cannot enter another region's or the master's balance.
    A unit the master holds whole (*in_master*) has its start-ups in the master (:func:`_validate_master_units`
    refuses its draws from region nodes)."""
    pn = getattr(data, "process_startup_node", None)
    if pn is None or pn.height == 0:
        return
    bad: list[str] = []
    all_region_procs = {q for ps in region_procs.values() for q in ps}
    for p, n in pn.select(pl.col("p").cast(pl.Utf8), pl.col("n").cast(pl.Utf8)).iter_rows():
        if p in in_master:
            continue
        who = f"unit {p!r}" if p in all_region_procs else f"unit {p!r} of no region"
        if n in master_hosted_nodes:
            bad.append(f"{who} takes start-up energy from node {n!r} of the Benders master")
        for r, nodes in region_nodes.items():
            if n in nodes and p not in region_procs.get(r, set()):
                bad.append(f"{who} takes start-up energy from node {n!r} of region {r!r}")
    if bad:
        raise RuntimeError(
            "split: " + "; ".join(sorted(bad)) + ".  A start-up draw is a term on the unit's start-ups, which are "
            "in the unit's own region subproblem (a unit of no region is copied into every region).  Take the "
            "start-up input from a node of the unit's region or a node of no region (a commodity node), take it "
            "through a connection into a node of the unit's region, or bring the node into the unit's region.")


def _validate_user_constraints(
    data: FlexData,
    region_nodes: dict[str, set[str]],
    master_nodes: "frozenset[str] | set[str]",
    master_local_procs: "frozenset[str] | set[str]",
) -> None:
    """Raise on a user constraint with terms on more than one side: two regions, or a region and the Benders master.

    The master holds the units and connections of such a constraint (:func:`~._arcs.master_units`), so what is left
    on two sides is a node term (a storage state or a node capacity) in a region: the region subproblems would each
    hold their own part of the sum against the whole constant (:func:`~._master_side._user_constraint_sides`)."""
    sides_by_cn, refs_by_cn = _user_constraint_sides(data, region_nodes, master_nodes, master_local_procs)
    bad = [f"{cn!r} ({', '.join(sorted(refs_by_cn[cn]))})" for cn in sorted(sides_by_cn) if len(sides_by_cn[cn]) > 1]
    if bad:
        raise FlexToolConfigError(
            "Benders decomposition: user constraint(s) with terms in more than one region (or in a region and the "
            "Benders master): " + "; ".join(bad) + ".  The master holds the units and connections of such a "
            "constraint, but a node term (storage state or node capacity) stays in its region subproblem, which "
            "would hold its part of the sum against the whole constant.  Write one constraint per region, or solve "
            "the model without Benders decomposition.")


def _validate_feature_groups_in_one_region(
    data: FlexData,
    region_nodes: dict[str, set[str]],
    region_procs: "dict[str, set[str]] | None" = None,
    master_hosted_nodes: "frozenset[str] | set[str]" = frozenset(),
    master_procs: "frozenset[str] | set[str]" = frozenset(),
    cut_procs: "frozenset[str] | set[str]" = frozenset(),
) -> None:
    """Raise on a group feature whose members are on more than one side (two regions, or a region and the Benders
    master): each region subproblem would hold the whole requirement or limit over its own members only.

    * A capacity-margin, inertia, non-synchronous or reserve-requirement group with nodes in two regions (the
      requirement would apply once per region); only the families active in the solve (``_group_slack.has_*``: a
      capacity margin needs investment periods; ``reduce_system_detail_method`` may leave inertia, non-synchronous
      and reserves out).  A storage window / holding time group with storages in two regions.
    * A CO2 cap (``co2_method`` annual / cumulative) whose capped flows and start-up draws are of processes on two
      sides (each region would emit up to the whole cap).
    * A flowGroup flow limit (cumulative, instant, window) whose member flows are on two sides.
    * A commodity with a limited tier in its price ladder that processes on two sides buy, at one node or at several (each
      region would buy the whole tier).  A ladder without a limited tier splits exactly.
    * An investment, retirement or cumulative-capacity limit group (:func:`_limit_groups`: a limit value set, not
      only the method) whose entities (``group_entity``) are on two sides.

    Nodes and processes on no side (shared) do not count.  A node's side is its region or the master
    (*master_hosted_nodes*); a process's side is the master for *master_procs* (connections between regions or at
    master-hosted nodes, the units and connections the master holds whole, the master-local processes: their flows
    and investments are the master's), else its region (*region_procs*: the units and connections a region lists
    and those of its nodes only, :func:`~._regions.load_region_membership`).  The cut processes (*cut_procs*: half-flows
    on both sides) do not count for a CO2 cap or a flow limit: their CO2 rows and flow-limit memberships are checked
    by :func:`_validate_co2_on_severed_arcs` and :func:`_cross_connection_flow_references` (a connection with both
    nodes in the group cancels there).
    """
    from flextool.engine.model import _group_slack

    side: dict[str, str] = {n: r for r, ns in region_nodes.items() for n in ns}
    for r, ps in (region_procs or {}).items():
        for p in ps:
            side[p] = r
    for e in set(master_hosted_nodes) | set(master_procs):
        side[e] = MASTER_SIDE
    members: dict[str, set[str]] = {}
    gn = data.group_node
    if gn is not None and gn.height > 0:
        for g, n in gn.select(pl.col("g").cast(pl.Utf8), pl.col("n").cast(pl.Utf8)).iter_rows():
            members.setdefault(g, set()).add(n)

    def _sides(entities) -> dict[str, list[str]]:
        by_side: dict[str, list[str]] = {}
        for e in sorted(set(entities)):
            if e in side:
                by_side.setdefault(side[e], []).append(e)
        return by_side

    def _where(by_side: dict[str, list[str]]) -> str:
        order = sorted(by_side, key=lambda x: (x == MASTER_SIDE, x))
        return (f"in regions {', '.join(x for x in order if x != MASTER_SIDE)}"
                + (f" and {MASTER_SIDE}" if MASTER_SIDE in by_side else "")
                + " (" + "; ".join(f"{x}: {', '.join(by_side[x])}" for x in order) + ")")

    errors: list[str] = []
    for what, set_name, active in (("capacity margin", "groupCapacityMargin", _group_slack.has_capacity_margin),
                                   ("inertia", "groupInertia", _group_slack.has_inertia),
                                   ("non-synchronous", "groupNonSync", _group_slack.has_non_sync),
                                   ("reserve requirement", "reserve_upDown_group", lambda _d: True)):
        groups = getattr(data, set_name, None)
        if not members or groups is None or groups.height == 0 or not active(data):
            continue
        for g in sorted({str(x) for x in groups.get_column("g").cast(pl.Utf8).to_list()}):
            by_side = _sides(members.get(g, ()))
            if len(by_side) > 1:
                errors.append(f"{what} group {g!r} has nodes {_where(by_side)}")
    # A storage_balance_window or max holding time group sums the states of its storages.
    window_members = getattr(data, "group_storage_member", None)
    if window_members is not None and any(
            getattr(data, f, None) is not None for f in ("pg_storage_balance_window", "pg_storage_max_advance_time",
                                                          "pg_storage_max_delay_time")):
        stores: dict[str, set[str]] = {}
        for g, n in window_members.select(pl.col("g").cast(pl.Utf8), pl.col("n").cast(pl.Utf8)).iter_rows():
            stores.setdefault(g, set()).add(n)
        for g in sorted(stores):
            by_side = _sides(stores[g])
            if len(by_side) > 1:
                errors.append(f"storage window group {g!r} has storages {_where(by_side)}")
    # CO2 caps: the processes of the capped flows and start-up draws.
    capped: dict[str, set[str]] = {}
    for fld in _CO2_CAP_TERM_FIELDS:
        frame = getattr(data, fld, None)
        if frame is not None and frame.height > 0:
            for g, p in frame.select(pl.col("g").cast(pl.Utf8), pl.col("p").cast(pl.Utf8)).iter_rows():
                capped.setdefault(g, set()).add(p)
    for g in sorted(capped):
        by_side = _sides(capped[g] - set(cut_procs))
        if len(by_side) > 1:
            errors.append(f"CO2 cap group {g!r} caps flows of processes {_where(by_side)}")
    # flowGroup flow limits: the processes of the member flows.
    for g, procs in sorted(_flow_limit_members(data).items()):
        by_side = _sides(procs - set(cut_procs))
        if len(by_side) > 1:
            errors.append(f"flow limit group {g!r} has flows of processes {_where(by_side)}")
    # Commodity price ladders with a limited tier: the processes buying at (or selling into) the commodity's nodes.
    pss = data.process_source_sink
    ladder_nodes = _limited_ladder_nodes(data)
    ladder_errors: list[str] = []
    if ladder_nodes and pss is not None:
        traders: dict[str, set[str]] = {}
        for p, source, sink in pss.select(pl.col("p", "source", "sink").cast(pl.Utf8)).iter_rows():
            for n in (source, sink):
                traders.setdefault(n, set()).add(p)
        for c, nodes in sorted(ladder_nodes.items()):
            by_side = _sides(set().union(*(traders.get(n, set()) for n in nodes)) - nodes)
            if len(by_side) > 1:
                ladder_errors.append(f"commodity {c!r}, which has a limited tier in its price ladder (node "
                                     f"{', '.join(map(repr, sorted(nodes)))}), is bought by processes {_where(by_side)}")
    limit_groups = _limit_groups(data)
    max_errors: list[str] = []
    ge = data.group_entity
    if limit_groups and ge is not None and ge.height > 0:
        entity_members: dict[str, set[str]] = {}
        for g, e in ge.select(pl.col("g").cast(pl.Utf8), pl.col("e").cast(pl.Utf8)).iter_rows():
            entity_members.setdefault(g, set()).add(e)
        for g in sorted(limit_groups):
            by_side = _sides(entity_members.get(g, ()))
            if len(by_side) > 1:
                text = f"has entities {_where(by_side)}"
                if limit_groups[g] == "min":
                    errors.append(f"investment limit group {g!r} {text}")
                else:
                    max_errors.append(f"investment maximum group {g!r} {text}")
    if ladder_errors:
        raise FlexToolConfigError(
            "Benders decomposition: " + "; ".join(ladder_errors) + ".  Each region would buy the whole quantity of the tier.  "
            "Buy the commodity in one region only, give each region a commodity with a ladder of its own, or solve the model "
            "without Benders decomposition.")
    if errors or max_errors:
        why = []
        if errors:
            why.append("each region would hold all of a group's requirement or cap")
        if max_errors:
            why.append("each region could use all of a group's maximum")
        raise FlexToolConfigError(
            "Benders decomposition: " + "; ".join(errors + max_errors) + ".  A group's requirement or limit cannot "
            f"be split between region subproblems and the Benders master ({'; '.join(why)}).  Use one group per "
            "region (and one for the master's connections between regions and the units it holds), or solve the "
            "model without Benders decomposition.")


#: The CO2-cap frames with a process ``p`` and a CO2 group ``g``: the capped emissions and removal credits of flows,
#: and the start-up draws (:func:`_validate_feature_groups_in_one_region`).
_CO2_CAP_TERM_FIELDS: tuple[str, ...] = (
    "flow_from_co2_capped", "flow_from_co2_capped_noEff", "flow_to_co2_capped", "flow_from_co2_capped_cumulative",
    "flow_from_co2_capped_cumulative_noEff", "flow_to_co2_capped_cumulative", "startup_from_co2_capped",
    "startup_from_co2_capped_cumulative",
)


def _limited_ladder_nodes(data: FlexData) -> dict[str, set[str]]:
    """``{commodity: its nodes}`` of the commodities on a price ladder (annual or cumulative) with a limited tier."""
    from flextool.engine.model._commodity_ladder import _INF_SENTINEL

    ladder = getattr(data, "cnd_ladder", None)
    if ladder is None or ladder.height == 0:
        return {}
    limited: set[str] = set()
    for tiers, quantity in (("cndi_ladder_ann", "p_ladder_ann_quantity"), ("cndi_ladder_cum", "p_ladder_cum_quantity")):
        sold, given = getattr(data, tiers, None), getattr(data, quantity, None)
        if sold is not None and given is not None:
            commodities = set(sold["c"].cast(pl.Utf8))
            limited |= commodities & set(given.frame.filter(pl.col("value") < _INF_SENTINEL)["c"].cast(pl.Utf8))
    out: dict[str, set[str]] = {}
    for c, n in ladder.select(pl.col("c", "n").cast(pl.Utf8)).unique().iter_rows():
        if c in limited:
            out.setdefault(c, set()).add(n)
    return out


def _flow_limit_members(data: FlexData) -> dict[str, set[str]]:
    """``{flowGroup: processes}``: the groups with a flow limit (:data:`_FLOW_LIMIT_PARAM_FIELDS`) and the processes
    of their member flows (``group_process_node``)."""
    limited = _flow_limited_groups(data)
    gpn = getattr(data, "group_process_node", None)
    out: dict[str, set[str]] = {}
    if limited and gpn is not None and gpn.height > 0:
        for g, p in gpn.select(pl.col("g").cast(pl.Utf8), pl.col("p").cast(pl.Utf8)).iter_rows():
            if g in limited:
                out.setdefault(g, set()).add(p)
    return out


def _validate_cross_region_connections(data: FlexData, cross: pl.DataFrame,
                                       region_master: pl.DataFrame,
                                       in_master: "frozenset[str] | set[str]" = frozenset()) -> None:
    """Raise when a connection severed by the split has online variables, the exclusive_mip transfer method or reserve.

    A severed connection is replaced by half-flows (other processes) in the regions, so its own rows are gone:
    its online status and direction switch would be free columns without flow rows, and its reserve (limited by
    its flows, connection_reserve_*) would have no channel left.  None of them can be split between two region
    subproblems.  Nor can a DC power-flow line: its dc_flow_eq joins the voltage angles of both end nodes.
    The units with an arc through the unit itself that the master holds whole (*in_master*, :func:`master_units`)
    keep their online variables there (their min-load section is in their conversion row) and are checked by
    :func:`_validate_master_units`.  A unit with one direct flow or a connection that the master holds for a user
    constraint is checked here like a cut one (its min-load section, direction switch and voltage angles enter the
    region's balance or rows through its own arc, which the region no longer has); its flow may be in the user
    constraint the master keeps.
    """
    arcs = [frame for frame in (cross, region_master) if frame is not None and frame.height > 0]
    through = {str(p) for frame in arcs
               for p, s, k in frame.select(pl.col("p", "source", "sink").cast(pl.Utf8)).iter_rows() if p in (s, k)}
    procs = {str(p) for frame in arcs for p in frame.get_column("p").to_list()} - (set(in_master) & through)
    if not procs:
        return
    # DC power-flow lines: dc_flow_eq joins the voltage angles of both end nodes, which half-flows cannot carry.
    dc_arcs = _dc_power_flow.dc_arcs_frame(data) if _dc_power_flow.has_feature(data) else None
    dc_hit = sorted(procs & ({str(p) for p in dc_arcs.get_column("p").to_list()} if dc_arcs is not None else set()))
    if dc_hit:
        raise FlexToolConfigError(
            "Benders decomposition: AC line(s), modelled with the DC power flow, between regions (or between a region and the master, or held "
            "by the master for a user constraint over regions): "
            + ", ".join(dc_hit) + ".  The split cannot carry the voltage angles across the cut.  Put both nodes "
            "of the line in one region, or take the nodes out of the DC power-flow group.")
    outages = [getattr(data, name, None) for name in ("n_1_outage_arc", "n_1_injection")]
    failing = sorted(procs & {str(p) for frame in outages if frame is not None for p in frame["p"].to_list()})
    if failing:
        raise FlexToolConfigError(
            "Benders decomposition: is_DC connection(s) between regions in the outage list of a dc_power_flow_n_1 group: "
            + ", ".join(failing) + ".  The flows after the outage need the flow of the whole connection, which the split "
            "replaces with half-flows.  Put both nodes in one region, or take the connection off the outage list.")
    checks = (("a startup_method (online variables)",
               [getattr(data, "process_online_linear", None), getattr(data, "process_online_integer", None)]),
              ("the exclusive_mip transfer method", [getattr(data, "process_exact", None)]),
              ("reserve", [getattr(data, "process_reserve_upDown_node_active", None)]))
    problems = []
    for what, frames in checks:
        hit = sorted(procs & {str(p) for f in frames if f is not None and f.height > 0
                              for p in f.get_column("p").to_list()})
        if hit:
            problems.append(f"{', '.join(hit)} ({what})")
    if problems:
        raise FlexToolConfigError(
            "Benders decomposition: connection(s), or unit(s) with one input and one output, between regions (or "
            "between a region and the master, or held by the master for a user constraint over regions) cannot have "
            "online variables, the exclusive_mip transfer method or reserve, "
            "because the split replaces them with half-flows in each region: " + "; ".join(problems) + ".  Remove "
            "these from the connections or units, put both of their nodes in one region, or leave them out of the "
            "solve (reduce_system_detail_method "
            "reserves, reduce_unit_detail_method integers for exact, online for online variables).")
    flow_refs = _cross_connection_flow_references(data, procs - set(in_master))
    if flow_refs:
        raise FlexToolConfigError(
            "Benders decomposition: the flow of a connection between regions (or between a region and the "
            "master) cannot be in a flow limit or a user constraint, because the split replaces the connection "
            "with half-flows in each region, which neither sees: " + "; ".join(flow_refs) + ".  Put both nodes "
            "of the connection in one region, or leave the connection out of the flowGroup limit or the user "
            "constraint.")


#: The CO2 frames keyed by an arc ``(p, source, sink)`` and a CO2 group ``g``: ``(field, CO2 term, emission?)``.  An
#: emission and a removal credit of the same term pair up on one arc (a fuel connection inside a CO2 group).
_CO2_ARC_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("flow_from_co2_priced", "CO2-priced", True), ("flow_from_co2_priced_noEff", "CO2-priced", True),
    ("flow_to_co2_priced", "CO2-priced", False),
    ("flow_from_co2_capped", "CO2-capped (annual)", True), ("flow_from_co2_capped_noEff", "CO2-capped (annual)", True),
    ("flow_to_co2_capped", "CO2-capped (annual)", False),
    ("flow_from_co2_capped_cumulative", "CO2-capped (cumulative)", True),
    ("flow_from_co2_capped_cumulative_noEff", "CO2-capped (cumulative)", True),
    ("flow_to_co2_capped_cumulative", "CO2-capped (cumulative)", False),
)


def _validate_co2_on_severed_arcs(data: FlexData, severed: pl.DataFrame | None, where: str) -> None:
    """Raise when a CO2 term (priced or capped, emission or removal credit) on an arc the split severs (an arc between
    two regions or between a region and the Benders master: *severed*, ``(p, source, sink)`` rows; *where* names the
    kind for the message) would be lost.  Each region holds only a half-flow of such an arc, and neither the regions
    nor the master keep a CO2 row for it.

    An arc with both an emission and a removal credit of the same term, group and commodity (a connection whose two
    nodes are in the CO2 group: what it draws from one node it delivers to the other) is accepted: the two cancel
    in the whole model up to the CO2 of the connection's losses, which is the part the decomposition leaves out.
    Every other CO2 row on a severed arc is refused, naming the unit or connection and the CO2 group."""
    if severed is None or severed.height == 0:
        return
    arcs = {(str(p), str(s), str(k)) for p, s, k in severed.select("p", "source", "sink").iter_rows()}
    sides: dict[tuple[str, str, str, str, str, str], set[bool]] = {}
    for fld, term, emission in _CO2_ARC_FIELDS:
        frame = getattr(data, fld, None)
        if frame is None or frame.height == 0:
            continue
        for p, s, k, c, g in frame.select(pl.col("p", "source", "sink", "c", "g").cast(pl.Utf8)).iter_rows():
            if (p, s, k) in arcs:
                sides.setdefault((p, s, k, g, c, term), set()).add(emission)
    hits = sorted({(p, s, k, g, f"{term} {'emission' if kinds == {True} else 'removal credit'}")
                   for (p, s, k, g, _c, term), kinds in sides.items() if len(kinds) == 1})
    if hits:
        from flextool.engine.solve._region_filter._arcs import _unit_names

        units = _unit_names(data)
        raise FlexToolConfigError(
            f"Benders decomposition: CO2 term(s) on a flow the split cuts ({where}): "
            + "; ".join(f"{'unit' if p in units else 'connection'} {p} {s}→{k} ({what} of CO2 group {g!r})"
                        for p, s, k, g, what in hits)
            + ".  Each side holds only half of such a flow, so its CO2 cost, cap term or removal credit would be "
            "lost.  Put both nodes of the unit or connection in one region, put both in the CO2 group (its emission "
            "and credit then cancel), or solve the model without Benders decomposition.")


#: The flowGroup flow limits (``_cumulative_invest``: maxCumulative_flow_*, maxInstant_flow, ...; ``_window_rows``:
#: maxWindow_flow, ...): Params ``(g, ...)``.
_FLOW_LIMIT_PARAM_FIELDS: tuple[str, ...] = (
    "p_group_max_cumulative_flow", "p_group_min_cumulative_flow",
    "pd_max_cumulative_flow", "pd_min_cumulative_flow",
    "pdt_max_instant_flow", "pdt_min_instant_flow", "pdt_max_window_flow", "pdt_min_window_flow",
)


def _flow_limited_groups(data: FlexData) -> set[str]:
    """The flowGroups with a flow limit value (:data:`_FLOW_LIMIT_PARAM_FIELDS`)."""
    limited: set[str] = set()
    for fld in _FLOW_LIMIT_PARAM_FIELDS:
        frame = getattr(getattr(data, fld, None), "frame", None)
        if frame is not None and frame.height > 0 and "g" in frame.columns:
            limited |= {str(g) for g in frame.get_column("g").cast(pl.Utf8).to_list()}
    return limited


def _cross_connection_flow_references(data: FlexData, procs: set[str]) -> list[str]:
    """What sees the flow of the severed connections *procs*: ``"flowGroup g (connection p)"`` for a flow-limited
    group with the connection at only one of its member nodes (``group_process_node``; with both ends in the
    group the connection's flow cancels and the limit does not depend on it), ``"user constraint cn (connection
    p)"`` for a ``constraint_flow_coeff`` on it (``flow_constraint_idx``)."""
    out: list[str] = []
    gpn = getattr(data, "group_process_node", None)
    limited = _flow_limited_groups(data)
    if limited and gpn is not None and gpn.height > 0:
        ends: dict[str, set[str]] = {}
        pss = data.process_source_sink
        if pss is not None:
            for p, src, snk in pss.select(pl.col("p").cast(pl.Utf8), pl.col("source").cast(pl.Utf8),
                                          pl.col("sink").cast(pl.Utf8)).iter_rows():
                if p in procs:
                    ends.setdefault(p, set()).update((src, snk))
        members: dict[tuple[str, str], set[str]] = {}
        for g, p, n in gpn.select(pl.col("g").cast(pl.Utf8), pl.col("p").cast(pl.Utf8),
                                  pl.col("n").cast(pl.Utf8)).iter_rows():
            if g in limited and p in procs:
                members.setdefault((g, p), set()).add(n)
        for (g, p), nodes in sorted(members.items()):
            if not ends.get(p, set()) <= nodes:
                out.append(f"flowGroup {g!r} (connection {p!r})")
    fci = getattr(data, "flow_constraint_idx", None)
    if fci is not None and fci.height > 0 and "cn" in fci.columns:
        hits = {(str(cn), str(p)) for p, cn in fci.select(pl.col("p").cast(pl.Utf8),
                                                            pl.col("cn").cast(pl.Utf8)).iter_rows() if p in procs}
        out += [f"user constraint {cn!r} (connection {p!r})" for cn, p in sorted(hits)]
    return out


def _warn_integer_region(region: str, rdata: FlexData) -> None:
    """Warn when a region subproblem has integer columns (whole-unit online status, exact direction switch): the
    Benders cuts use the subproblem's duals, which are not valid for a mixed-integer subproblem.  Quiet when the
    solve's ``reduce_unit_detail_method`` relaxes integers (``relax_integrality``: the integer online columns are
    continuous, and ``process_exact`` is already cleared)."""
    pss = getattr(rdata, "process_source_sink", None)
    in_region = ({str(p) for p in pss.get_column("p").to_list()} if pss is not None and pss.height > 0 else set())
    integer_sets = [getattr(rdata, "process_exact", None)]
    if not getattr(rdata, "relax_integrality", False):
        integer_sets.append(getattr(rdata, "process_online_integer", None))
        methods = getattr(rdata, "process_reserve_failure_method", None)
        integer_sets.append(None if methods is None else methods.filter(pl.col("method") == EXACT_SUBUNIT))
    names = sorted(in_region & {str(p) for f in integer_sets
                                if f is not None and f.height > 0 for p in f.get_column("p").to_list()})
    if names:
        msg = (f"Benders: region {region} has integer variables (startup_method integer, "
               f"large_failure_method exact_subunit or exclusive_mip transfer method: {', '.join(names)}). Benders cuts come from the duals of the region "
               "subproblem, which are not valid for a mixed-integer subproblem; the decomposition may stop at a "
               "wrong solution. Set reduce_unit_detail_method = integers (or a level that contains it) on the solve "
               "to solve the regions as LPs, or use startup_method linear, large_failure_method "
               "full_subunit_always and a non-exact transfer method in decomposed regions.")
        _logger.warning(f"Warning: {msg}")   # the console handler prints it (once; no extra print)
