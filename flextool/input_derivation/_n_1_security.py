"""N-1 security of the DC power flow: which lines are protected against which outages, from the database.

A group with ``transfer_method`` *dc_power_flow_n_1* has an outage list and monitored lines.  Placed on the Provider:

* ``input/n_1_monitored``  ``group, process``          the lines whose flow after an outage is limited
* ``input/n_1_outage``     ``group, process, kind``    the outages (:data:`KINDS`)

The factors that connect the two depend on the lines in service, so they are made per solve
(``engine/preprocess/flex_data/_n_1_security.py``).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._storage_view import _leaves
from flextool.engine.preprocess._reserve_methods import RESERVE_N_1_METHODS
from flextool.update_flextool.extensions import shipped_definition_default

_logger = logging.getLogger(__name__)

#: What fails: a line without circuits of its own; one of the circuits of a line with ``virtual_unitsize``; all of them
#: (``circuits_fail_together``); and the same three of an ``is_DC`` connection and its units.
LINE, CIRCUIT, ALL_CIRCUITS = "line", "circuit", "all_circuits"
LINK, LINK_UNIT, LINK_ALL_UNITS = "link", "link_unit", "link_all_units"
KINDS: tuple[str, ...] = (LINE, CIRCUIT, ALL_CIRCUITS, LINK, LINK_UNIT, LINK_ALL_UNITS)


@dataclass(frozen=True)
class DcNetworkInput:
    """What :func:`~flextool.input_derivation._dc_power_flow.derive_dc_power_flow` read."""

    n_1_groups: list[str]
    group_nodes: dict[str, set[str]]
    endpoints: dict[str, list[tuple[str, str]]]
    lines: set[str]                 # every DC power-flow line
    dc_links: set[str]              # every is_DC connection


def _values(backend, cls: str, name: str) -> dict[str, object]:
    return {pv["entity_byname"][0]: pv["parsed_value"]
            for pv in backend.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)
            if pv["type"] is not None}


def _comparable(value):
    """A constant as a float, a map as the pairs of its keys and values: equal for equal values."""
    indexes = getattr(value, "indexes", None)
    if indexes is None:
        return float(value) if isinstance(value, (int, float)) else value
    return tuple(sorted((str(k), _comparable(v)) for k, v in zip(indexes, value.values)))


def _yes(backend, cls: str, name: str) -> set[str]:
    return {e for e, v in _values(backend, cls, name).items() if str(v) == "yes"}


def _members(backend, cls: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for entity in backend.find_entities(entity_class_name=cls):
        group, member = entity["entity_byname"]
        out.setdefault(group, set()).add(member)
    return out


def _large_failures(backend, cls: str, nodes: set[str], group_nodes: dict[str, set[str]]) -> set[str]:
    """The entities of the reserve relationship class *cls* ``(reserve, upDown, entity, node)`` with a
    ``large_failure_ratio`` above 0 at one of *nodes*, for a reserve group with that node and a large-failure
    ``reserve_method``."""
    methods = {pv["entity_byname"]: str(pv["parsed_value"]) for pv in backend.find_parameter_values(
        entity_class_name="reserve__upDown__group", parameter_definition_name="reserve_method")}
    covered = {(r, ud, n) for (r, ud, g), method in methods.items() if method in RESERVE_N_1_METHODS
               for n in group_nodes.get(g, ())}
    return {pv["entity_byname"][2] for pv in backend.find_parameter_values(
        entity_class_name=cls, parameter_definition_name="large_failure_ratio")
        if pv["type"] is not None and pv["entity_byname"][3] in nodes
        and (*pv["entity_byname"][:2], pv["entity_byname"][3]) in covered
        and any(v > 0.0 for v in _leaves(pv["parsed_value"]))}


def _fixes_groups(backend) -> set[str]:
    """The groups that a ``solve.fixes`` names."""
    out: set[str] = set()
    for value in _values(backend, "solve", "fixes").values():
        out |= {str(v) for v in getattr(value, "values", ())}
    return out


def _member_use(backend, groups: list[str]) -> dict[str, list[str]]:
    """``{group: what else acts on its members}`` of the N-1 groups *groups*."""
    uses = {g: [] for g in groups}
    for name, idle in (("invest_method", "not_active"), ("include_stochastics", "no"), ("decomposition_method", "none"),
                       ("n_1_monitored_lines", "no")):
        for g, v in _values(backend, "group", name).items():
            if g in uses and str(v) != idle:
                uses[g].append(f"{name} {v}")
    for g in sorted(_fixes_groups(backend) & set(groups)):
        uses[g].append("the fixes of a solve")
    return {g: found for g, found in uses.items() if found}


def _check_values(backend, monitored: dict[str, set[str]]) -> list[str]:
    errors = []
    low = {c: v for c, v in ((c, min(_leaves(v), default=1.0)) for c, v in
                             _values(backend, "connection", "post_outage_rating_ratio").items()) if v < 1.0}
    if low:
        errors.append(
            "post_outage_rating_ratio below 1: " + ", ".join(f"'{c}' ({v:g})" for c, v in sorted(low.items()))
            + ".  It is the rating of a line after an outage divided by its capacity, and a line cannot be allowed to "
            "carry less after an outage than before it.  Give 1 or more.")
    penalties = {g: _comparable(v) for g, v in _values(backend, "group", "penalty_n_1_overload").items()}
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


def derive_n_1_security(backend, provider, net: DcNetworkInput) -> None:
    """The monitored lines and the outages of the *dc_power_flow_n_1* groups; every input error of them in one
    :class:`FlexToolConfigError`."""
    if not net.n_1_groups:
        return
    errors: list[str] = []
    lines_of = {g: {c for c in net.lines if any(a in nodes and b in nodes for a, b in net.endpoints[c])}
                for g, nodes in ((g, net.group_nodes.get(g, set())) for g in net.n_1_groups)}

    connections = _members(backend, "group__connection")
    flagged = {g: connections.get(g, set()) for g in _yes(backend, "group", "n_1_monitored_lines")
               if g not in net.n_1_groups}
    for g, members in sorted(flagged.items()):
        if other := sorted(members - net.lines):
            errors.append(f"Group '{g}' has n_1_monitored_lines yes, but {', '.join(other)} "
                          f"{'is no DC power-flow line' if len(other) == 1 else 'are no DC power-flow lines'}.  Take "
                          "them out of the group.")
    chosen = set().union(*flagged.values()) if flagged else set()
    monitored = {g: (lines & chosen) or lines for g, lines in lines_of.items()}

    with_units = {c for c, v in _values(backend, "connection", "virtual_unitsize").items()
                  if any(x > 0.0 for x in _leaves(v))}
    together = _yes(backend, "connection", "circuits_fail_together")
    member_use = _member_use(backend, net.n_1_groups)
    outages: list[tuple[str, str, str]] = []
    not_checked: set[str] = set()
    for g in net.n_1_groups:
        nodes = net.group_nodes.get(g, set())
        inside = {c for c in net.dc_links if any(a in nodes and b in nodes for a, b in net.endpoints.get(c, ()))}
        listed = connections.get(g, set())
        others = {cls: _members(backend, f"group__{cls}").get(g, set()) for cls in ("unit", "storage")}
        if listed or any(others.values()):
            if g in member_use:
                errors.append(f"The units, connections and storages of the dc_power_flow_n_1 group '{g}' are its outage "
                              f"list, but the group also has {', '.join(member_use[g])}, which acts on them.  Use a group "
                              "of its own for that.")
            if wrong := sorted(listed - lines_of[g] - inside):
                errors.append(f"Outage list of the dc_power_flow_n_1 group '{g}': {', '.join(wrong)} "
                              f"{'is' if len(wrong) == 1 else 'are'} neither a line between two nodes of the group nor an "
                              "is_DC connection between them.  Take them out of the group.")
            if units := sorted(set().union(*others.values())):
                errors.append(f"Outage list of the dc_power_flow_n_1 group '{g}': outages of units and storages are not "
                              f"supported yet ({', '.join(units)}).  Take them out of the group.")
            failing = listed & (lines_of[g] | inside)
        else:
            large = _large_failures(backend, "reserve__upDown__connection__node", nodes, net.group_nodes)
            failing = lines_of[g] | (large & inside)
            not_checked |= _large_failures(backend, "reserve__upDown__unit__node", nodes, net.group_nodes)
            not_checked |= {c for c in large if c in net.dc_links and c not in inside}
        for c in sorted(failing):
            whole, unit, all_units = ((LINK, LINK_UNIT, LINK_ALL_UNITS) if c in net.dc_links
                                      else (LINE, CIRCUIT, ALL_CIRCUITS))
            outages.append((g, c, unit if c in with_units else whole))
            if c in with_units and c in together:
                outages.append((g, c, all_units))

    errors += _check_values(backend, monitored)
    if errors:
        raise FlexToolConfigError("\n\n".join(errors))
    if not_checked:
        _logger.info("N-1 security: the outages of %s (large_failure_ratio) are not checked on the lines yet.",
                     ", ".join(sorted(not_checked)))
    provider.put("input/n_1_monitored", pl.DataFrame(
        [(g, c) for g, lines in sorted(monitored.items()) for c in sorted(lines)],
        schema={"group": pl.Utf8, "process": pl.Utf8}, orient="row"))
    provider.put("input/n_1_outage", pl.DataFrame(
        outages, schema={"group": pl.Utf8, "process": pl.Utf8, "kind": pl.Utf8}, orient="row"))


__all__ = ["ALL_CIRCUITS", "CIRCUIT", "DcNetworkInput", "KINDS", "LINE", "LINK", "LINK_ALL_UNITS", "LINK_UNIT", "derive_n_1_security"]
