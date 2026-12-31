"""N-1 security of the DC power flow: which lines are protected against which outages, from the run's input.

A group with ``transfer_method`` *dc_power_flow_n_1* has an outage list and monitored lines.  Without members of its own its outages are its lines
and what reserve has to replace; ``n_1_outage_method`` *lines* leaves the units, the storages and the links that leave the network out.  How much of
a line or link with ``virtual_unitsize`` fails says its ``large_failure_method``, as for the reserve requirement.  Placed on the Provider:

* ``input/n_1_monitored``  ``group, process``          the lines whose flow after an outage is limited
* ``input/n_1_outage``     ``group, process, kind, name_of_all``    the outages of lines and of ``is_DC`` connections inside the network (:data:`KINDS`).  An
  outage has the name of its process, and that of all its circuits or units together ``name_of_all`` (:func:`_names_of_all`)
* ``input/n_1_injection``  ``group, process, outage, kind, node, reserve, updown, reserve_group, splits``    the outages that take power from
  the network at a node or stop taking it: units, storages and ``is_DC`` connections that leave the network; and (*splits*) the lines and
  links of ``input/n_1_outage`` with a ``large_failure_ratio`` at the node, for the time steps in which their outage splits the network.
  One per large-failure reserve requirement that has to replace the power; ``outage`` is its name (:func:`_outage_names`)
* ``input/n_1_split_node``   ``process, side, split_node, node, share``    the units whose ``fixed_flow_share`` splits a flow over several nodes of one network.
  What they lose or replace, they lose or replace in these shares, so they count as units at one node, the *split node* (:func:`_split_nodes`), which is the ``node``
  of their outage in ``input/n_1_injection``.  The shares of a split node add up to 1
* ``input/n_1_unlisted``   ``group, process, by_circuit``    the lines with a ``large_failure_ratio`` that the group's explicit outage list
  leaves out: N-1 security does not check them (*by_circuit*: one circuit fails, else the whole line)

The factors that connect the two depend on the lines in service, so they are made per solve
(``engine/preprocess/flex_data/_n_1_security.py``).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import polars as pl

from flextool import run_warnings
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._storage_view import _leaves, flow_connection_name
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess._reserve_methods import EQUAL_SHARE_METHODS, RESERVE_N_1_METHODS
from flextool.input_derivation._fixed_flow_share import PARAMETER, SIDES, shares_in_use
from flextool.input_derivation._validators._common import by_name, linked
from flextool.input_derivation._validators._time_facts import rows
from flextool.run_record import write_log_only
from flextool.safe_names import names_among_processes
from flextool.update_flextool.extensions import shipped_definition_default

if TYPE_CHECKING:
    from flextool.input_data import InputData

#: What fails: a line without circuits of its own; one of the circuits of a line with ``virtual_unitsize``; all of them; and the same three of an
#: ``is_DC`` connection and its units.  ``large_failure_method`` *equal_circuit_share* is the outage of one, *whole_flow* that of all.  A line with
#: *whole_flow* has CIRCUIT too: in a time step with one circuit in service that is the outage of the line, and with several the circuits that are
#: left of it when one fails are checked (``preprocess/flex_data/_n_1_security``).
LINE, CIRCUIT, ALL_CIRCUITS = "line", "circuit", "all_circuits"
LINK, LINK_UNIT, LINK_ALL_UNITS = "link", "link_unit", "link_all_units"
#: A unit or a storage; how much of it fails says its ``large_failure_method``.
UNIT, STORAGE = "unit", "storage"
KINDS: tuple[str, ...] = (LINE, CIRCUIT, ALL_CIRCUITS, LINK, LINK_UNIT, LINK_ALL_UNITS, UNIT, STORAGE)
#: ``group.n_1_outage_method``: units, storages and links that leave the network are no outages.
LINES_ONLY = "lines"


@dataclass(frozen=True)
class DcNetworkInput:
    """What :func:`~flextool.input_derivation._dc_power_flow.derive_dc_power_flow` read."""

    n_1_groups: list[str]
    group_nodes: dict[str, set[str]]
    endpoints: dict[str, list[tuple[str, str]]]
    lines: set[str]                 # every DC power-flow line
    dc_links: set[str]              # every is_DC connection
    with_capacity: set[str]         # the lines and links that have capacity, or that a solve can build


def _comparable(value):
    """A constant as a float, a map as the pairs of its keys and values: equal for equal values."""
    indexes = getattr(value, "indexes", None)
    if indexes is None:
        return float(value) if isinstance(value, (int, float)) else value
    return tuple(sorted((str(k), _comparable(v)) for k, v in zip(indexes, value.values)))


def _members(data: InputData, cls: str) -> dict[str, set[str]]:
    return {group: set(members) for group, members in linked(data, cls).items()}


class _Failure(NamedTuple):
    """What has to be replaced when *process* fails: its flow at *node*, by the reserve of (reserve, updown, group).  *name*: what
    the results call it (a storage fails with its internal connection as the process)."""

    process: str
    node: str
    reserve: str
    updown: str
    group: str
    name: str


def _large_failure_groups(data: InputData) -> dict[tuple[str, str], list[str]]:
    """``{(reserve, upDown): the reserve groups with a large-failure reserve_method}``."""
    covering: dict[tuple[str, str], list[str]] = {}
    for (reserve, updown, group), _, method in rows(data.values("reserve__upDown__group", "reserve_method")):
        if str(method) in RESERVE_N_1_METHODS:
            covering.setdefault((reserve, updown), []).append(group)
    return covering


def _large_failures(data: InputData, cls: str, group_nodes: dict[str, set[str]], names: dict[str, str]) -> list[_Failure]:
    """The failures of the ``reserve__upDown__<cls>__node`` relationships ``(reserve, upDown, entity, node)``: a ``large_failure_ratio``
    above 0 and a reserve group with the node and a large-failure ``reserve_method``.  *names*: ``{internal connection: storage}``, as the results call it."""
    covering = _large_failure_groups(data)
    out = []
    for (reserve, updown, process, node), _, ratio in rows(data.values(f"reserve__upDown__{cls}__node", "large_failure_ratio")):
        if not any(v > 0.0 for v in _leaves(ratio)):
            continue
        out += [_Failure(process, node, reserve, updown, g, names.get(process, process)) for g in covering.get((reserve, updown), ()) if node in group_nodes.get(g, ())]
    return sorted(set(out))


def _outage_names(failures: "list[_Failure]") -> "dict[_Failure, str]":
    """The name of the outage of each failure, its key in the model: ``coal (primary up)``, with the node and the reserve group where the
    process has several.  A storage with the name of a unit or connection is ``coal (storage)``, as in the reserve tables."""
    def several(key, value) -> set:
        seen: dict = {}
        for f in failures:
            seen.setdefault(key(f), set()).add(value(f))
        return {k for k, values in seen.items() if len(values) > 1}

    nodes = several(lambda f: f.process, lambda f: f.node)
    groups = several(lambda f: f[:4], lambda f: f.group)
    return {f: f.name + (f" at {f.node}" if f.process in nodes else "")
            + f" ({f.reserve} {f.updown}" + (f", {f.group}" if f[:4] in groups else "") + ")" for f in failures}


def _names_of_all(processes: set[str], taken: set[str]) -> dict[str, str]:
    """The name of the outage of all circuits or units of each of the *processes*: ``K__all_circuits``, and with `` (of K)`` behind it where another
    connection or outage has that name (*taken*)."""
    names: dict[str, str] = {}
    for process in sorted(processes):
        name = f"{process}__all_circuits"
        while name in taken or name in names.values():
            name += f" (of {process})"
        names[process] = name
    return names


def _same_name(names: list[str]) -> list[str]:
    """The error of outages whose *names* are equal: the model would take them for one."""
    twice = sorted(name for name, n in Counter(names).items() if n > 1)
    if not twice:
        return []
    return [f"Several outages of the dc_power_flow_n_1 groups would have the name {', '.join(repr(n) for n in twice)}, which is made of the name "
            "of what fails, its node where it has several, and its reserve.  Rename one of the units, storages, connections, reserves or reserve groups."]


def _fixes_groups(data: InputData) -> set[str]:
    """The groups that a ``solve.fixes`` names."""
    out: set[str] = set()
    for value in by_name(data, "solve", "fixes").values():
        out |= {str(v) for v in getattr(value, "values", ())}
    return out


def _member_use(data: InputData, groups: list[str]) -> dict[str, list[str]]:
    """``{group: what else acts on its members}`` of the N-1 groups *groups*."""
    uses = {g: [] for g in groups}
    for name, idle in (("invest_method", "not_active"), ("include_stochastics", "no"), ("decomposition_method", "none"),
                       ("n_1_monitored_lines", "no")):
        for g, v in by_name(data, "group", name).items():
            if g in uses and str(v) != idle:
                uses[g].append(f"{name} {v}")
    for g in sorted(_fixes_groups(data) & set(groups)):
        uses[g].append("the fixes of a solve")
    return {g: found for g, found in uses.items() if found}


def _check_values(data: InputData, monitored: dict[str, set[str]]) -> list[str]:
    errors = []
    low = {c: v for c, v in ((c, min(_leaves(v), default=1.0)) for c, v in
                             by_name(data, "connection", "post_outage_rating_ratio").items()) if v < 1.0}
    if low:
        errors.append(
            "post_outage_rating_ratio below 1: " + ", ".join(f"'{c}' ({v:g})" for c, v in sorted(low.items()))
            + ".  It is the rating of a line after an outage divided by its capacity, and a line cannot be allowed to "
            "carry less after an outage than before it.  Give 1 or more.")
    penalties = {g: _comparable(v) for g, v in by_name(data, "group", "penalty_n_1_overload").items()}
    default = _comparable(shipped_definition_default("group", "penalty_n_1_overload"))
    shared: dict[str, set[str]] = {}
    for g, lines in monitored.items():
        for line in lines:
            shared.setdefault(line, set()).add(g)
    mixed = {line: gs for line, gs in shared.items() if len({penalties.get(g, default) for g in gs}) > 1}
    if mixed:
        errors.append(
            "Lines in several dc_power_flow_n_1 groups with different penalty_n_1_overload: "
            + "; ".join(f"'{line}' ({', '.join(sorted(gs))})" for line, gs in sorted(mixed.items()))
            + ".  Give these groups the same penalty_n_1_overload.")
    return errors


def _not_covered(group: str, kind: str, missing: dict[str, str], nodes: set[str], unit_nodes: dict[str, set[str]],
                 storages: dict[str, tuple[str, ...]]) -> list[str]:
    """The errors of the members *missing* ``{process: name}`` of an outage list that no large-failure reserve covers at the *nodes*."""
    away = {name for process, name in missing.items()
            if (kind == UNIT and not unit_nodes.get(process, set()) & nodes)
            or (kind == STORAGE and (process not in storages or storages[process][1] not in nodes))}
    start = f"Outage list of the dc_power_flow_n_1 group '{group}': "
    errors = []
    if away:
        errors.append(f"{start}{', '.join(sorted(away))} {'has' if len(away) == 1 else 'have'} no flow at a node of the group.  Take "
                      "them out of the group.")
    if uncovered := sorted(set(missing.values()) - away):
        cls = {UNIT: "unit__node", STORAGE: "storage", LINK: "connection__node"}[kind]
        errors.append(
            f"{start}nothing replaces the power of {', '.join(uncovered)} after an outage.  Give them a large_failure_ratio "
            f"(reserve__upDown__{cls}{', upward' if kind == STORAGE else ''}) at a node of the network, in a reserve group with that node "
            "whose reserve_method has large_failure, or take them out of the group."
            + ("  Of a storage whose storage_method is node_is_the_storage list the units and is_DC connections of its node instead."
               if kind == STORAGE else ""))
    return errors


class _Split(NamedTuple):
    """The nodes ``{node: share}`` of one connected network over which a ``fixed_flow_share`` splits the outputs or the inputs (*side*) of *unit*; *name*: the split node."""

    unit: str
    side: str
    name: str
    shares: dict[str, float]


def _split_nodes(data: InputData, network: dict[str, str]) -> tuple[list[_Split], set[tuple[str, str, str]]]:
    """The splits of the units over the nodes *network* ``{node: its network}``, and the flows ``(unit, side, node)`` of all units: none at a node with the share 0.

    Units with the same nodes and shares have one split node.  Its name is no node of a network.  Where the outputs and the inputs of a unit share a node, only the outputs are
    split: such a unit has flows at several places of the network anyway."""
    names: dict[tuple, str] = {}
    found: list[_Split] = []
    flows: set[tuple[str, str, str]] = set()
    for side, cls in SIDES.items():
        used = shares_in_use({arc: share for arc, _, share in rows(data.values(cls, PARAMETER))})
        flows |= {(unit, side, node) for unit, node in data.entities(cls) if used.get(unit, {}).get(node, 1.0) > 0.0}
        for unit, shares in sorted(used.items()):
            for name in sorted({network[n] for n in shares if n in network}):
                here = {n: share for n, share in shares.items() if network.get(n) == name and share > 0.0}
                if len(here) < 2 or any(x.unit == unit and x.shares.keys() & here.keys() for x in found):
                    continue
                total = sum(here.values())
                here = {n: share / total for n, share in here.items()}
                key = tuple((n, round(share, 12)) for n, share in here.items())
                if key not in names:
                    text = f"{next(iter(here))} and {len(here) - 1} more"
                    number = 2
                    label = text
                    while label in network or label in names.values():
                        label, number = f"{text} ({number})", number + 1
                    names[key] = label
                found.append(_Split(unit, side, names[key], here))
    return found, flows


def _several_nodes(group: str, units: set[str], flows: set[tuple[str, str, str]], network: dict[str, str], splits: list[_Split]) -> list[str]:
    """The error of the outages *units* that have flows at several nodes of one connected network which no ``fixed_flow_share`` ties together."""
    found = {}
    for unit in sorted(units):
        by_network: dict[str, set[tuple[str, str]]] = {}
        for _unit, side, n in (x for x in flows if x[0] == unit and x[2] in network):
            by_network.setdefault(network[n], set()).add((side, n))
        tied = [{(x.side, n) for n in x.shares} for x in splits if x.unit == unit]
        for _name, at in sorted(by_network.items()):
            if len({n for _side, n in at}) > 1 and at not in tied:
                found[unit] = ", ".join(sorted({n for _side, n in at})) + (f", not only those of its {PARAMETER}" if any(one <= at for one in tied) else "")
                break
    if not found:
        return []
    return [f"Outages of the dc_power_flow_n_1 group '{group}': " + "; ".join(f"unit '{u}' has flows at the nodes {ns}" for u, ns in found.items())
            + ".  The flows after the outage of a unit can be checked only when it is at one node of a network, or at several in fixed shares.  Give all of its "
            f"outputs in the network (or all of its inputs) a {PARAMETER} if they always keep the same shares, model a converter as an is_DC "
            "connection, split a plant into one unit per node, give the group the outages to check as members (group__unit, "
            "group__storage, group__connection) without this unit, or have no plants among the outages (n_1_outage_method lines); its reserve requirement in MW stays."]


def _unlike_nodes(data: InputData, group: str, splits: list[_Split], failing: set[tuple[str, str, str, str]], asked: set[tuple[str, str]], group_nodes: dict[str, set[str]]) -> list[str]:
    """The error of the *splits* whose reserve data differ between their nodes: of the units that fail, *failing* ``(unit, split node, reserve, upDown)``, or hold a reserve of
    *asked* ``(reserve, upDown)``, which replaces what an outage takes away.  Only with the same data does the unit lose and bring power in its shares."""
    cls = "reserve__upDown__unit__node"
    if not splits or not asked:
        return []
    links = set(data.entities(cls))
    given = {name: {link: _comparable(value) for link, _, value in rows(data.values(cls, name))} for name in ("large_failure_ratio", "reliability", "max_share")}
    default = {name: _comparable(shipped_definition_default(cls, name)) for name in ("reliability", "max_share")}
    covering = _large_failure_groups(data)
    found = []
    for unit, _side, name, shares in splits:
        for r, ud in sorted(asked):
            fails = (unit, name, r, ud) in failing
            there = [n for n in shares if (r, ud, unit, n) in links]
            holds = any(given["max_share"].get((r, ud, unit, n), default["max_share"]) != 0.0 for n in there)
            if not (fails or holds):
                continue
            differ = []
            if fails:
                differ.append(("large_failure_ratio", {n: given["large_failure_ratio"].get((r, ud, unit, n), 0.0) for n in shares}))
            if holds and len(there) == len(shares):
                differ.append(("reliability", {n: given["reliability"].get((r, ud, unit, n), default["reliability"]) for n in shares}))
            differ.append(("reserve groups", {n: tuple(sorted(g for g in covering.get((r, ud), ()) if n in group_nodes.get(g, ()))) for n in shares}))
            texts = [f"{what} " + ", ".join(f"{n} {_shown(v)}" for n, v in values.items()) for what, values in differ if len(set(values.values())) > 1]
            if holds and len(there) < len(shares):
                texts.append(f"no {cls} at {', '.join(n for n in shares if n not in there)}")
            if texts:
                found.append(f"unit '{unit}' ({r} {ud}): {'; '.join(texts)}")
    if not found:
        return []
    return [f"The dc_power_flow_n_1 group '{group}' has units with a {PARAMETER} whose reserve data differ between the nodes of the split: {'.  '.join(found)}.  Such a unit fails, "
            "and replaces what others lose, in its shares.  Give all nodes of the split the same large_failure_ratio and reliability "
            f"({cls}), and put them in the same reserve groups."]


def _shown(value) -> str:
    """A value of :func:`_unlike_nodes` in its message."""
    if isinstance(value, float):
        return "none" if value == 0.0 else f"{value:g}"
    if not value:
        return "none"
    return " + ".join(value) if all(isinstance(x, str) for x in value) else "another map"


def _which_outages(group: str, by_members, lines_only: bool, **numbers: int) -> str:
    """The run-log line of the outages of *group*: who says which they are, and the *numbers* of them ``{plural: number}``."""
    source = ("the members of the group (group__connection, group__unit, group__storage)" if by_members
              else "no members in the group, so its lines, by n_1_outage_method lines" if lines_only
              else "no members in the group, so its lines and what a large_failure reserve covers, by n_1_outage_method lines_and_plants")
    return f"N-1 outages of group '{group}': " + ", ".join(f"{n} {what if n != 1 else what[:-1]}" for what, n in numbers.items()) + f" ({source})"


def derive_n_1_security(data: InputData, provider, net: DcNetworkInput) -> None:
    """The monitored lines and the outages of the *dc_power_flow_n_1* groups of *data*, the input with its storages and without the hidden
    start-up arcs; every input error of them in one
    :class:`FlexToolConfigError`."""
    if not net.n_1_groups:
        return
    errors: list[str] = []
    lines_of = {g: {c for c in net.lines if any(a in nodes and b in nodes for a, b in net.endpoints[c])}
                for g, nodes in ((g, net.group_nodes.get(g, set())) for g in net.n_1_groups)}

    connections = _members(data, "group__connection")
    flagged = {g: connections.get(g, set()) for g, v in by_name(data, "group", "n_1_monitored_lines").items()
               if str(v) == "yes" and g not in net.n_1_groups}
    for g, members in sorted(flagged.items()):
        if other := sorted(members - net.lines):
            errors.append(f"Group '{g}' has n_1_monitored_lines yes, but {', '.join(other)} "
                          f"{'is no AC line' if len(other) == 1 else 'are no AC lines'} (modelled with the DC power flow).  Take "
                          "them out of the group.")
    chosen = set().union(*flagged.values()) if flagged else set()
    monitored = {g: (lines & chosen) or lines for g, lines in lines_of.items()}

    with_units = {c for c, v in by_name(data, "connection", "virtual_unitsize").items()
                  if any(x > 0.0 for x in _leaves(v))}
    by_circuit = {c for c, method in by_name(data, "connection", "large_failure_method").items() if str(method) in EQUAL_SHARE_METHODS}
    outage_method = {g: str(v) for g, v in by_name(data, "group", "n_1_outage_method").items()}

    def kind_of(c: str) -> str:
        """The outage of the line or link *c* by its ``large_failure_method``."""
        one, circuit, all_of_them = (LINK, LINK_UNIT, LINK_ALL_UNITS) if c in net.dc_links else (LINE, CIRCUIT, ALL_CIRCUITS)
        return one if c not in with_units else circuit if c in by_circuit else all_of_them

    member_use = _member_use(data, net.n_1_groups)
    dc_nodes = {n for c in net.lines for ends in net.endpoints[c] for n in ends} | set().union(*(net.group_nodes.get(g, set()) for g in net.n_1_groups))
    network = network_of(dc_nodes, [ends for c in net.lines & net.with_capacity for ends in net.endpoints[c]])
    splits, flows = _split_nodes(data, network)
    unit_nodes: dict[str, set[str]] = {}
    for unit, _side, n in flows:
        unit_nodes.setdefault(unit, set()).add(n)
    storages = {flow_connection_name(link[0]): link for link in data.entities("storage__node")}
    processes = {name for cls in ("unit", "connection") for (name,) in data.entities(cls)}
    storage_names = names_among_processes((storage for storage, _node in storages.values()), processes)
    names = {process: storage_names[storage] for process, (storage, _node) in storages.items()}
    at_split = {(x.unit, n): x.name for x in splits for n in x.shares}
    of_units = sorted({f._replace(node=at_split.get((f.process, f.node), f.node)) for f in _large_failures(data, "unit", net.group_nodes, names)
                       if f.node in unit_nodes.get(f.process, ())})
    of_connections = _large_failures(data, "connection", net.group_nodes, names)
    of_storages = [f for f in of_connections if f.process in storages and f.updown == "up"]     # the discharge, never the charging
    outages: list[tuple[str, str, str]] = []
    injections: list[tuple[str, str, _Failure, bool]] = []
    unlisted: list[tuple[str, str, bool]] = []
    listed_anyway: list[str] = []
    never_fails: set[str] = set()
    said: list[str] = []
    for g in net.n_1_groups:
        nodes = net.group_nodes.get(g, set())
        ends_of = {c: {n for ends in net.endpoints.get(c, ()) for n in ends} for c in net.dc_links}
        at_group = {c for c, ends in ends_of.items() if ends & nodes}
        inside = {c for c in at_group if any(a in network and b in network and network[a] == network[b] for a, b in net.endpoints[c])}
        # Two parts of the group's network that only the link joins: without reserve its power is lost, and reported.
        between = {c for c in at_group - inside if any(a in nodes and b in nodes for a, b in net.endpoints[c])}
        listed = connections.get(g, set())
        units, held = (_members(data, f"group__{cls}").get(g, set()) for cls in ("unit", "storage"))
        splits_here = [x for x in splits if x.shares.keys() & nodes]
        failures = {UNIT: [f for f in of_units if f.node in nodes or any((f.process, f.node) == (x.unit, x.name) for x in splits_here)], STORAGE: [f for f in of_storages if f.node in nodes],
                    LINK: [f for f in of_connections if f.process in at_group - inside and f.node in nodes]}
        if listed or units or held:
            if g in outage_method:
                listed_anyway.append(g)
            if g in member_use:
                errors.append(f"The units, connections and storages of the dc_power_flow_n_1 group '{g}' are its outage "
                              f"list, but the group also has {', '.join(member_use[g])}, which acts on them.  Use a group "
                              "of its own for that.")
            if wrong := sorted(listed - lines_of[g] - at_group):
                errors.append(f"Outage list of the dc_power_flow_n_1 group '{g}': {', '.join(wrong)} "
                              f"{'is' if len(wrong) == 1 else 'are'} neither a line between two nodes of the group nor an "
                              "is_DC connection of one of them.  Take them out of the group.")
            failing = listed & (lines_of[g] | inside | (between - {f.process for f in failures[LINK]}))
            own_names = {flow_connection_name(s): s for s in held}
            for kind, members in ((UNIT, {u: u for u in units}), (STORAGE, own_names), (LINK, {c: c for c in listed & (at_group - inside) - failing})):
                failures[kind] = [f for f in failures[kind] if f.process in members]
                errors += _not_covered(g, kind, {m: name for m, name in members.items()
                                                 if m not in {f.process for f in failures[kind]}}, nodes, unit_nodes, storages)
        else:
            failing = lines_of[g] | ({f.process for f in of_connections} & inside)
            never_fails |= (inside & net.with_capacity) - failing
            if outage_method.get(g) == LINES_ONLY:
                failures = {kind: [] for kind in failures}
        unlisted += [(g, c, kind_of(c) == CIRCUIT)
                     for c in sorted({f.process for f in of_connections if f.node in nodes} & lines_of[g] - failing)]
        failing_units = {f.process for f in failures[UNIT]}
        errors += _several_nodes(g, failing_units, flows, network, splits)
        injections += [(g, kind_of(f.process) if kind == LINK else kind, f, False) for kind, found in failures.items() for f in found]
        injections += [(g, kind_of(f.process), f, True) for f in of_connections if f.process in failing and f.node in nodes]
        errors += _unlike_nodes(data, g, splits_here, {(f.process, f.node, f.reserve, f.updown) for f in failures[UNIT]},
                                {(f.reserve, f.updown) for group, _kind, f, _splits in injections if group == g}, net.group_nodes)
        if without_size := sorted((failing & by_circuit) - with_units):
            errors.append(f"Outages of the dc_power_flow_n_1 group '{g}': {', '.join(without_size)} {'has' if len(without_size) == 1 else 'have'} "
                          "large_failure_method equal_circuit_share, which needs the size of one circuit.  Give a virtual_unitsize above 0 (existing is then a "
                          "number of circuits), or use whole_flow.")
        said.append(_which_outages(g, listed or units or held, outage_method.get(g) == LINES_ONLY, lines=len(failing & lines_of[g]),
                                   plants=len(failing_units), storages=len({f.process for f in failures[STORAGE]}),
                                   links=len(failing - lines_of[g] | {f.process for f in failures[LINK]})))
        for c in sorted(failing):
            outages += [(g, c, kind) for kind in ((CIRCUIT, ALL_CIRCUITS) if kind_of(c) == ALL_CIRCUITS else (kind_of(c),))]

    errors += _check_values(data, monitored)
    outage_names = _outage_names(sorted({f for _g, _kind, f, _splits in injections}))
    errors += _same_name([*outage_names.values(), *{c for _g, c, _kind in outages}])
    if errors:
        raise FlexToolConfigError("\n\n".join(errors))
    write_log_only("\n".join(said))
    if listed_anyway:
        run_warnings.note("W-0416", sorted(listed_anyway), per_run=True)
    if never_fails:
        run_warnings.note("W-0417", sorted(never_fails), per_run=True)
    provider.put("input/n_1_monitored", pl.DataFrame(
        [(g, c) for g, lines in sorted(monitored.items()) for c in sorted(lines)],
        schema={"group": pl.Utf8, "process": pl.Utf8}, orient="row"))
    name_of_all = _names_of_all({c for _g, c, _kind in outages}, {*net.endpoints, *outage_names.values()})
    provider.put("input/n_1_outage", pl.DataFrame(
        [(*row, name_of_all[row[1]]) for row in outages], schema=dict.fromkeys(("group", "process", "kind", "name_of_all"), pl.Utf8), orient="row"))
    provider.put("input/n_1_unlisted", pl.DataFrame(
        unlisted, schema={"group": pl.Utf8, "process": pl.Utf8, "by_circuit": pl.Boolean}, orient="row"))
    provider.put("input/n_1_injection", pl.DataFrame(
        [(g, f.process, outage_names[f], kind, f.node, f.reserve, f.updown, f.group, splits) for g, kind, f, splits in injections],
        schema={**dict.fromkeys(("group", "process", "outage", "kind", "node", "reserve", "updown", "reserve_group"), pl.Utf8), "splits": pl.Boolean},
        orient="row"))
    if splits:
        provider.put("input/n_1_split_node", pl.DataFrame(
            [(x.unit, x.side, x.name, n, share) for x in splits for n, share in x.shares.items()],
            schema={**dict.fromkeys(("process", "side", "split_node", "node"), pl.Utf8), "share": pl.Float64}, orient="row"))


__all__ = ["ALL_CIRCUITS", "CIRCUIT", "DcNetworkInput", "KINDS", "LINE", "LINK", "LINK_ALL_UNITS", "LINK_UNIT", "STORAGE", "UNIT",
           "derive_n_1_security"]
