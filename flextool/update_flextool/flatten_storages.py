"""Convert old storages into built-in storages (``flextool-flatten-storages``, data version 85).

The v85 migration turns every old storage node X into a ``node_is_the_storage`` storage S and never converts further
(decision D3).  Many of those storages are exactly what the built-in methods build internally: X plus one connection
C to a node Y is a built-in storage on Y, and so is X plus a charging unit (Y -> X) and / or a discharging unit
(X -> Y) when the two units are one flow capacity: the same size, investment and availability, and the same
efficiency each way (the round trip's square root; a single unit's efficiency in full).  This module finds them and
writes the built-in storage in their place.  Node X and C or the units go, and the storage view rebuilds them
internally as ``S|state`` and ``S|flow``.  The model stays the same.

The conversion is exact or it is not done:

* every explicit value of X, of the parts and of their links is one :data:`ALLOWED` carries, or equals its class
  default; a limit of a part (:data:`PART_LIMITS`) only where the old model did not use it, or, for a part whose
  investment a tie constraint ties to the energy's, an investment limit (:data:`TIED_LIMITS`), carried as the
  energy limit it implies;
* the values are written per alternative, each from the old value in the same alternative, so the ranking of the
  scenarios is kept;
* every scenario is then resolved on both sides: the built-in storage's resolved values must equal what the old
  pattern gives in that scenario.

One failing scenario keeps the storage as it is, and the report names it.  The rules and the reasons are in
``docs/reference/storages.md`` ("Converting existing storages").  One exception is reported, not refused: a balance
slack of X that the built-in storage lacks (the slack it has follows the sign of its inflow).

:func:`flatten_database` works on a copy: the database it is given is never changed.  :func:`flatten_in_place`
(the FlexTool window) converts the database itself in one write transaction.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from spinedb_api import Map, to_database

from flextool.engine.input._storage_view import (
    CHARGE_ONLY,
    CONNECTION_LIFECYCLE,
    DISCHARGE_ONLY,
    FLOW_CAPACITY_COEFFS,
    NODE_IS_THE_STORAGE,
    ROUND_TRIP_EXCLUSIVE_MIP,
    ROUND_TRIP_SIMULTANEOUS_ALLOWED,
    SEPARATOR,
    TIE_BY_UNIT_SIZE,
    TIE_METHOD,
    _apply,
    _flow_invest_method,
    _leaves,
    flow_connection_name,
    investment_tie,
    map_depth,
    state_node_name,
)
from flextool.engine.preprocess.params._existing import REQUIRED_MAXIMA
from flextool.update_flextool._flatten_limits import (
    PART_LIMITS,
    TIED_LIMITS,
    _limit_acts,
    carry_limits,
    check_limits,
)
from flextool.update_flextool.db_migration.common import _same, _values
from flextool.update_flextool.db_migration.v77 import _scenario_alternatives, _v77_winner
from flextool.update_flextool.db_migration.v85 import _fmt, _is_active, _old_size, _scenarios_text

#: The capacity coefficients of a part (in service, invested, retired): the built-in storage's
#: ``constraint_flow_capacity_coeff`` / ``_invested_`` / ``_retired_`` (:data:`FLOW_CAPACITY_COEFFS`), which the
#: storage view writes back to its connection's parameter of the same kind.
PART_COEFFS: tuple[str, ...] = tuple(FLOW_CAPACITY_COEFFS.values())
#: The parameters each class of the old pattern may carry (anything else must equal its class default).  ``None``:
#: every parameter (the reserve links copy all of theirs).
_PROCESS = ("virtual_unitsize", "existing", "invest_cost", "fixed_cost", "invest_method", *CONNECTION_LIFECYCLE,
            *PART_COEFFS, *PART_LIMITS)
ALLOWED: dict[str, frozenset[str] | None] = {
    "node": frozenset({"node_type", "penalty_method", "penalty_up", "penalty_down", "inflow", "inflow_method",
                       "unit_of_measure"}),
    "connection": frozenset({*_PROCESS, "efficiency", "transfer_method", "availability", "other_operational_cost",
                             "is_DC"}),
    "unit": frozenset({*_PROCESS, "efficiency", "conversion_method", "availability"}),
    "connection__node": frozenset({"constraint_flow_coeff"}),
    "connection__node__node": frozenset(),
    "connection__profile": frozenset({"profile_method"}),
    "unit__inputNode": frozenset(),
    "unit__outputNode": frozenset({"other_operational_cost", "constraint_flow_coeff", "is_non_synchronous"}),
    "unit__node__profile": frozenset({"profile_method"}),
    "reserve__upDown__connection__node": None,
    "reserve__upDown__unit__node": None,
    "group__node": frozenset(),
    "group__connection": frozenset(),
    "group__unit": frozenset(),
    "flowGroup__connection__node": frozenset(),
    "flowGroup__unit__node": frozenset(),
}
#: Group roles: the ones a built-in storage's state node follows from its node (X must share them with Y), the
#: investment limits (``group__storage``) and the output-only ones.  A group with any other role on X or a part stops
#: the conversion.
STRUCTURAL_ROLES = frozenset({"include_stochastics", "new_stepduration", "decomposition_method"})
LIMIT_ROLES = frozenset({"invest_method", "invest_max_period", "invest_max_total", "invest_min_period",
                         "invest_min_total", "retire_max_period", "retire_max_total", "retire_min_period",
                         "retire_min_total", "cumulative_max_capacity", "cumulative_min_capacity"})
OUTPUT_ROLES = frozenset({"print_dispatch", "print_indicators"})
#: Connection ``transfer_method`` → ``storage_method`` (``unidirectional``: by the direction, see
#: :meth:`_Plan.method_of`).  ``variable_cost_only`` is the regular connection under another internal name
#: (``method_2way_2var_off`` and ``_exclude`` are in the same method sets everywhere); ``no_losses_no_variable_cost``
#: ignores the efficiency and the cost, so it is efficiency 1 without cost (the storage view then makes the same
#: signed flow).
TRANSFER_TO_METHOD = {"regular": ROUND_TRIP_SIMULTANEOUS_ALLOWED, "variable_cost_only": ROUND_TRIP_SIMULTANEOUS_ALLOWED,
                      "no_losses_no_variable_cost": ROUND_TRIP_SIMULTANEOUS_ALLOWED,
                      "exclusive_mip": ROUND_TRIP_EXCLUSIVE_MIP}
SIGNED = "no_losses_no_variable_cost"
#: The storage efficiency (a missing one is 1 in the storage view; it must be in (0, 1]).
EFFICIENCY = "efficiency"
#: The classes that put an entity in a group (their rows are the memberships, not roles of the group).
MEMBERSHIP_CLASSES = frozenset({"group__node", "group__unit", "group__connection", "group__storage"})
#: The coefficient of a tie constraint (invested power = h x invested energy, as the FlexTool 2 importer and 4.7 users
#: write it): on each part, and the storage's energy one (data version 85) on the storage.
TIE_COEFF = "constraint_invested_capacity_coeff"
STORAGE_TIE_COEFF = "constraint_energy_invested_capacity_coeff"


class _Refused(Exception):
    pass


class _Mismatch(Exception):
    pass


@dataclass
class Converted:
    """One converted storage: what goes, what comes, and the notes of the report."""
    storage: str
    method: str
    node: str
    old_node: str
    parts: dict[str, str]
    renames: dict[str, str]
    writes: dict[tuple, object] = field(default_factory=dict)
    add_entities: list[tuple] = field(default_factory=list)
    remove_entities: list[tuple] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    dropped_slack: set[str] = field(default_factory=set)
    origins: dict[tuple, str] = field(default_factory=dict)
    #: ``(class, byname, parameter, alternative)`` of the values to remove (a tie constraint's entry of the storage's
    #: only coefficient map).
    removes: list[tuple] = field(default_factory=list)
    #: The storage's name in the copy (``--rename``; its own name otherwise).
    new_name: str = ""
    #: ``{(class, byname): {alternative: active}}`` of the added entities that take the activity of the entity they
    #: replace (a reserve link switched off in an alternative stays off).
    activity: dict[tuple, dict[str, bool]] = field(default_factory=dict)


@dataclass
class FlattenResult:
    """The outcome of :func:`plan_flattening` / :func:`flatten_database`."""
    converted: dict[str, Converted] = field(default_factory=dict)
    refused: dict[str, list[str]] = field(default_factory=dict)
    scenarios: list[str] = field(default_factory=list)
    source: str = ""
    output: str = ""
    version: int | None = None
    written: bool = False

    def report_text(self) -> str:
        lines = ["flextool-flatten-storages", f"  input:  {self.source} (data version {self.version})",
                 f"  output: {self.output}" + ("" if self.written else " (not written)"),
                 f"  scenarios checked: {', '.join(self.scenarios) or 'none'}", ""]
        if self.converted:
            lines.append("converted storages (old storage node -> storage, on its new node):")
            lines += [f"  {c.old_node} -> storage {c.new_name or name} ({c.method}) on node {c.node}"
                      for name, c in self.converted.items()]
            lines.append("")
        for name, c in self.converted.items():
            parts = ", ".join(f"{role} {old}" for role, old in c.parts.items())
            shown = name if not c.new_name or c.new_name == name else f"{name} (renamed {c.new_name})"
            lines.append(f"converted: storage {shown}: {c.method} on node {c.node} (from node {c.old_node} and "
                         f"{parts})")
            lines.append("  internal names in logs: " + ", ".join(f"{old} -> {new}" for old, new in c.renames.items()))
            for key, value in c.writes.items():
                cls, byname, param, alt = key
                origin = f" <- {c.origins[key]}" if key in c.origins else ""
                lines.append(f"  {cls} {'__'.join(byname)}: {param} = {_fmt(value)} ({alt}){origin}")
            lines += [f"  note: {n}" for n in c.notes]
        for name, reasons in self.refused.items():
            lines.append(f"not converted: storage {name}")
            lines += [f"  {r}" for r in reasons]
        if not self.converted and not self.refused:
            lines.append("no node_is_the_storage storage in the database")
        return "\n".join(lines) + "\n"

    def report_json(self) -> dict:
        return {"source": self.source, "output": self.output, "version": self.version, "written": self.written,
                "scenarios": self.scenarios,
                "converted": {name: {"method": c.method, "node": c.node, "old_node": c.old_node, "parts": c.parts,
                                     "new_name": c.new_name or name, "renames": c.renames,
                                     "dropped_slack": sorted(c.dropped_slack), "notes": c.notes}
                              for name, c in self.converted.items()},
                "refused": self.refused}


def _sum_tables(tables: list[dict]) -> dict | None:
    """``{alternative: sum}`` of the per-alternative tables (constants or maps with the same keys) of parts that hold
    one capacity, or ``None`` when the non-empty tables are in different alternatives or their maps differ in keys."""
    tables = [t for t in tables if t]
    if len({frozenset(t) for t in tables}) > 1:
        return None
    out: dict = {}
    for alt in (tables[0] if tables else {}):
        values = [t[alt] for t in tables]
        maps = [v for v in values if isinstance(v, Map)]
        if not maps:
            out[alt] = float(sum(float(v) for v in values))
        elif len(maps) == len(values) and len({tuple(map(str, m.indexes)) for m in maps}) == 1:
            out[alt] = Map(list(maps[0].indexes), [float(sum(float(m.values[i]) for m in maps))
                                                   for i in range(len(maps[0].indexes))],
                           index_name=maps[0].index_name)
        else:
            return None
    return out


def _sum_coeffs(values: list):
    """The coefficient maps *values* (``None`` entries skipped) added by constraint name; ``None`` when none is left."""
    values = [v for v in values if v is not None]
    if len(values) <= 1:
        return values[0] if values else None
    keys: dict[str, object] = {}
    total: dict[str, float] = {}
    for value in values:
        for k, v in zip(value.indexes, value.values):
            keys.setdefault(str(k), k)
            total[str(k)] = total.get(str(k), 0.0) + float(v)
    return Map(list(keys.values()), [total[k] for k in keys], index_name=values[0].index_name)


def _without(value, names: set[str]):
    """The coefficient map *value* without the entries of the constraints *names*; ``None`` when none is left."""
    if not isinstance(value, Map):
        return value
    keep = [(k, v) for k, v in zip(value.indexes, value.values) if str(k) not in names]
    return Map([k for k, _v in keep], [v for _k, v in keep], index_name=value.index_name) if keep else None




# --- the data ------------------------------------------------------------------------------------------------------

class _Data:
    """Everything the plan reads, from one pass over the database."""

    def __init__(self, db) -> None:
        self.scenarios = _scenario_alternatives(db)
        classes = db.get_items("entity_class")
        self.dims = {c["name"]: tuple(c["dimension_name_list"] or ()) for c in classes}
        self.active_default = {c["name"]: bool(c["active_by_default"]) for c in classes}
        self.entities: dict[str, set[tuple]] = {}
        for e in db.get_items("entity"):
            self.entities.setdefault(e["entity_class_name"], set()).add(tuple(e["entity_byname"]))
        self.activity: dict[tuple, dict[str, bool]] = {}
        for ea in db.get_items("entity_alternative"):
            self.activity.setdefault((ea["entity_class_name"], tuple(ea["entity_byname"])), {})[
                ea["alternative_name"]] = bool(ea["active"])
        self.values: dict[tuple, dict[str, object]] = {}
        for pv in db.get_items("parameter_value"):
            self.values.setdefault((pv["entity_class_name"], tuple(pv["entity_byname"]), pv["parameter_definition_name"]),
                                   {})[pv["alternative_name"]] = pv["parsed_value"]
        self.defaults = {(d["entity_class_name"], d["name"]): d["parsed_value"] if d["default_value"] is not None
                         else None for d in db.get_items("parameter_definition")}

    def ents(self, cls: str) -> set[tuple]:
        return self.entities.get(cls, set())

    def by_alt(self, cls: str, byname: tuple, param: str) -> dict[str, object]:
        return self.values.get((cls, byname, param), {})

    def params_of(self, cls: str, byname: tuple) -> list[str]:
        return [p for (c, b, p) in self.values if c == cls and b == byname]

    def explicit(self, cls: str, byname: tuple, param: str, alternatives: list[str], writes: dict | None = None):
        table = dict(self.by_alt(cls, byname, param))
        if writes:
            table.update({alt: v for (c, b, p, alt), v in writes.items() if (c, b, p) == (cls, byname, param)})
        w = _v77_winner(alternatives, {(None, alt): v for alt, v in table.items()}, None)
        return None if w is None else table[w]

    def resolve(self, cls: str, byname: tuple, param: str, alternatives: list[str], writes: dict | None = None):
        value = self.explicit(cls, byname, param, alternatives, writes)
        return self.defaults.get((cls, param)) if value is None else value

    def active(self, cls: str, byname: tuple, alternatives: list[str]) -> bool:
        rows = {(byname, alt): v for alt, v in self.activity.get((cls, byname), {}).items()}
        return _is_active(alternatives, self.active_default.get(cls, True), rows, byname)

    def non_default(self, cls: str, byname: tuple, param: str) -> bool:
        default = self.defaults.get((cls, param))
        return any(not _same(v, default) for v in self.by_alt(cls, byname, param).values())


# --- the plan of one storage ---------------------------------------------------------------------------------------

def _flow_size(cap, count, unit: float):
    """The built-in flow size F with ``count × F`` = the part's existing capacity *cap*, or a reason."""
    counts = _values(count) if count is not None else [0.0]
    caps = _values(cap) if cap is not None else [0.0]
    if all(n == 0.0 for n in counts) and all(c == 0.0 for c in caps):
        return unit, None
    if isinstance(cap, Map) and isinstance(count, Map) and list(map(str, cap.indexes)) != list(map(str, count.indexes)):
        return None, "its existing capacity and the storage's number_of_existing_storages have different periods"
    if len(counts) == 1:
        counts = counts * len(caps)
    if len(caps) == 1:
        caps = caps * len(counts)
    sizes = set()
    for n, c in zip(counts, caps):
        if (n == 0.0) != (c == 0.0):
            return None, ("it has existing capacity where the storage has no number_of_existing_storages, or the "
                          "reverse (a built-in storage's flow capacity is its count times unit_size_flow)")
        if n != 0.0:
            sizes.add(c / n)
    first = next(iter(sizes))
    if any(not math.isclose(s, first, rel_tol=1e-12) for s in sizes):
        return None, "its existing capacity is not the same multiple of number_of_existing_storages in each period"
    return first, None


class _Plan:
    """The conversion of storage *storage*: :meth:`run` returns a :class:`Converted` or raises :class:`_Refused`."""

    def __init__(self, d: _Data, storage: str) -> None:
        self.d, self.s = d, storage
        self.reasons: list[str] = []

    def refuse(self, reason: str) -> None:
        self.reasons.append(reason)

    def stop(self) -> None:
        if self.reasons:
            raise _Refused()

    # -- topology ---------------------------------------------------------------------------------------------------

    def topology(self) -> None:
        d, s = self.d, self.s
        links = sorted(b for b in d.ents("storage__node") if b[0] == s)
        if len(links) != 1:
            self.refuse(f"it is linked to {len(links)} nodes (storage__node)")
            self.stop()
        x = self.x = links[0][1]
        methods = d.by_alt("storage", (s,), "storage_method")
        bad = sorted(alt for alt, m in methods.items() if m != NODE_IS_THE_STORAGE)
        if not methods or bad:
            self.refuse("it is not a node_is_the_storage storage"
                        + (f" in alternative {', '.join(bad)}" if bad else " (no storage_method of its own)"))
            self.stop()
        self.storage_alts = sorted(methods)
        conns = sorted(b for b in d.ents("connection__node__node") if x in b[1:])
        uin = sorted(b[0] for b in d.ents("unit__inputNode") if b[1] == x)
        uout = sorted(b[0] for b in d.ents("unit__outputNode") if b[1] == x)
        self.c = self.u_c = self.u_d = None
        self.one_way = False
        if conns and (uin or uout):
            self.refuse(f"node {x} has both connections and units ({', '.join([b[0] for b in conns] + uin + uout)})")
        elif conns:
            if len(conns) != 1:
                self.refuse(f"node {x} has more than one connection ({', '.join('connection ' + b[0] for b in conns)})")
                self.stop()
            c, a, b = conns[0]
            if a == b or sum(1 for r in d.ents("connection__node__node") if r[0] == c) != 1:
                self.refuse(f"connection {c} does not link node {x} to exactly one other node")
                self.stop()
            self.c, self.forward_from_x, self.y = c, a == x, (b if a == x else a)
        elif uin or uout:
            if len(uin) > 1 or len(uout) > 1 or set(uin) & set(uout):
                self.refuse(f"node {x} has more than one charging or discharging unit ({', '.join(uin + uout)})")
                self.stop()
            ys = set()
            for unit, own in ((uin[0] if uin else None, "input"), (uout[0] if uout else None, "output")):
                if unit is None:
                    continue
                ins = [b[1] for b in d.ents("unit__inputNode") if b[0] == unit]
                outs = [b[1] for b in d.ents("unit__outputNode") if b[0] == unit]
                if len(ins) != 1 or len(outs) != 1:
                    self.refuse(f"unit {unit} does not have exactly one input and one output")
                    self.stop()
                ys.add(outs[0] if own == "input" else ins[0])
            if len(ys) != 1:
                self.refuse(f"the units of node {x} connect it to different nodes ({', '.join(sorted(ys))})")
                self.stop()
            self.u_d, self.u_c, self.y = (uin[0] if uin else None), (uout[0] if uout else None), ys.pop()
            self.one_way = not (self.u_c and self.u_d)
        else:
            self.refuse(f"no connection or unit charges or discharges node {x}")
        self.stop()
        y = self.y
        if y == x:
            self.refuse(f"its connection or unit links node {x} to itself")
        # The other storages on Y or X block the conversion only in the scenarios where they are active with S
        # (checked per scenario in :meth:`per_scenario`).
        self.neighbours = {node: sorted(b[0] for b in d.ents("storage__node") if b[1] == node and b[0] != s)
                           for node in (y, x)}
        self.parts = ({"connection": self.c} if self.c else
                      {role: u for role, u in (("charging unit", self.u_c), ("discharging unit", self.u_d)) if u})
        self.part_entities = ([("connection", (self.c,))] if self.c
                              else [("unit", (u,)) for u in (self.u_c, self.u_d) if u])
        # The connection or the units become the storage's one connection.
        self.renames = {x: state_node_name(s), **dict.fromkeys(self.parts.values(), flow_connection_name(s))}
        taken = sorted(n for n in self.renames.values()
                       if any((n,) in d.ents(cls) for cls in ("node", "unit", "connection")))
        if taken:
            self.refuse(f"a user entity already has the internal name {', '.join(taken)}")
        self.scan_references()
        self.stop()

    @staticmethod
    def tie_coeff(cls: str) -> str:
        """The invested-capacity coefficient of a tie constraint's term on an entity of class *cls*."""
        return STORAGE_TIE_COEFF if cls == "storage" else TIE_COEFF

    def find_ties(self) -> None:
        """:attr:`tie_names`: the user constraints that tie the investment of the parts to the energy's: each has
        exactly two terms, the invested-capacity coefficients of the storage (``constraint_energy_invested_capacity_
        coeff``) and a part or of two parts (``constraint_invested_capacity_coeff``; the FlexTool 2 importer ties the
        charger to the discharger), and nothing else names it.  Their values are checked per scenario by
        :meth:`tie_sizes`."""
        d = self.d
        holders = {("storage", (self.s,)), *((cls, b) for cls, b in self.invest_parts().values())}
        terms: dict[str, set[tuple]] = {}
        for (cls, b, param), table in d.values.items():
            if not (param.startswith("constraint_") and param.endswith("_coeff")):
                continue
            for value in table.values():
                if isinstance(value, Map):
                    for key in value.indexes:
                        terms.setdefault(str(key), set()).add((cls, b, param))
        self.tie_names = {name for name, found in terms.items()
                          if len(found) == 2 and all(param == self.tie_coeff(cls) and (cls, b) in holders
                                                     for cls, b, param in found)
                          and any(cls != "storage" for cls, _b, _p in found)}

    def tie_sizes(self, conv: Converted) -> None:
        """With tie constraints: every part tied to the energy, the same ratio r_p = invested part / invested
        energy in every scenario, and the unit sizes in that ratio (``unit_size_p`` = r_p x ``unit_size_energy``:
        written so without existing capacity, else the size from the counts must equal it), so that
        ``tie_energy_power_ratio_method`` *tie_by_unit_size* is the same model.  The old rows tie only the
        investment, so a storage that may retire is refused."""
        if not self.tie_names:
            return
        d, s = self.d, self.s
        roles = {(cls, b): p for p, (cls, b) in self.invest_parts().items()}
        roles[("storage", (s,))] = "energy"
        ratios: dict[str, set[float]] = {}
        energy_sizes: set[float] = set()
        problems: dict[str, list[str]] = {}
        for scen in self.active_in:
            alts = d.scenarios[scen]
            method = d.resolve("storage", (s,), "invest_method", alts)
            if method is not None and ("retire" in str(method) or method == "cumulative_limits"):
                problems.setdefault(f"its invest_method {method} allows retirement, but constraint "
                                    f"{', '.join(sorted(self.tie_names))} ties only the investment (a tied built-in "
                                    "storage also retires together)", []).append(scen)
                continue
            edges: list[tuple[str, str, float]] = []
            for name in sorted(self.tie_names):
                c = ("constraint", (name,))
                if not d.active(*c, alts):
                    problems.setdefault(f"constraint {name} is inactive where the storage is active", []).append(scen)
                    continue
                sense, constant = d.resolve(*c, "sense", alts), d.resolve(*c, "constant", alts)
                if sense != "equal" or not isinstance(constant, (int, float)) or constant != 0.0:
                    problems.setdefault(f"constraint {name} is not an equality with constant 0", []).append(scen)
                    continue
                found = []
                for (cls, b), role in roles.items():
                    value = d.resolve(cls, b, self.tie_coeff(cls), alts)
                    if isinstance(value, Map) and name in map(str, value.indexes):
                        coeff = value.values[list(map(str, value.indexes)).index(name)]
                        found.append((role, float(coeff)))
                if len(found) != 2 or any(coeff == 0.0 for _r, coeff in found):
                    problems.setdefault(f"constraint {name} does not have its two terms", []).append(scen)
                    continue
                (a, ca), (b_, cb) = found
                edges.append((a, b_, -cb / ca))          # ca·inv_a + cb·inv_b = 0: inv_a = (-cb / ca)·inv_b
            ratio = {"energy": 1.0}
            for _ in edges:
                for a, b_, r in edges:
                    if b_ in ratio and a not in ratio:
                        ratio[a] = r * ratio[b_]
                    elif a in ratio and b_ not in ratio:
                        ratio[b_] = ratio[a] / r
            loose = [p for p in self.invest_parts() if p not in ratio]
            if loose:
                problems.setdefault(f"constraint {', '.join(sorted(self.tie_names))} does not tie the "
                                    f"{', '.join(loose)} part to the energy (a built-in storage ties all parts or "
                                    "none)", []).append(scen)
                continue
            if any(not math.isclose(ratio[a], r * ratio[b_], rel_tol=1e-12) for a, b_, r in edges) \
                    or any(ratio[p] <= 0.0 for p in self.invest_parts()):
                problems.setdefault(f"constraint {', '.join(sorted(self.tie_names))} gives no single positive "
                                    "ratio of each part to the energy", []).append(scen)
                continue
            energy = d.resolve("storage", (s,), "unit_size_energy", alts)
            if not isinstance(energy, (int, float)) or not energy > 0.0:
                problems.setdefault("it has no unit_size_energy above 0 (the tie sets the flow sizes from it)",
                                    []).append(scen)
                continue
            for p in self.invest_parts():
                ratios.setdefault(p, set()).add(ratio[p])
            energy_sizes.add(float(energy))
        for reason, scens in problems.items():
            self.refuse(f"{reason} ({_scenarios_text(scens)})")
        self.stop()
        if len(energy_sizes) > 1 or any(len(found) > 1 for found in ratios.values()):
            self.refuse("the tie ratio or unit_size_energy differs between scenarios (one unit size per part)")
            self.stop()
        energy = energy_sizes.pop()
        self.ratios: dict[str, float] = {}
        for p, found in ratios.items():
            r = self.ratios[p] = found.pop()
            target = r * energy
            if self.size_free[p]:
                self.sizes[p] = target
                conv.notes.append(f"the {p} part's flow size {target:g} = {r:g} x unit_size_energy {energy:g} (the "
                                  f"ratio of constraint {', '.join(sorted(self.tie_names))}; no existing capacity, so "
                                  "the same model)")
            elif not math.isclose(self.sizes[p], target, rel_tol=1e-12):
                self.refuse(f"constraint {', '.join(sorted(self.tie_names))} ties the {p} part at {r:g} x the "
                            f"energy, so its flow size would be {target:g}, but its existing capacity per storage "
                            f"count is {self.sizes[p]:g} (the unit sizes cannot match exactly)")
        self.stop()
        st = ("storage", (s,))
        for alt in self.storage_alts:
            conv.writes[(*st, TIE_METHOD, alt)] = TIE_BY_UNIT_SIZE
            conv.origins[(*st, TIE_METHOD, alt)] = f"constraint {', '.join(sorted(self.tie_names))}"
        for alt, value in d.by_alt(*st, STORAGE_TIE_COEFF).items():
            if not isinstance(value, Map):
                continue
            keep = [(k, v) for k, v in zip(value.indexes, value.values) if str(k) not in self.tie_names]
            if len(keep) == len(value.indexes):
                continue
            if keep:
                conv.writes[(*st, STORAGE_TIE_COEFF, alt)] = Map([k for k, _v in keep], [v for _k, v in keep],
                                                                 index_name=value.index_name)
                conv.origins[(*st, STORAGE_TIE_COEFF, alt)] = "the tie constraint's entry removed"
            else:
                conv.removes.append((*st, STORAGE_TIE_COEFF, alt))
        conv.remove_entities += [("constraint", (name,)) for name in sorted(self.tie_names)]
        conv.notes.append(f"constraint {', '.join(sorted(self.tie_names))} (invested power = ratio x invested energy) "
                          f"is now {TIE_METHOD} {TIE_BY_UNIT_SIZE}; the constraint is removed")

    def arcs(self) -> set[tuple]:
        """The unit arcs of the pattern ``(class, (unit, node))``."""
        out = set()
        if self.u_c:
            out |= {("unit__inputNode", (self.u_c, self.y)), ("unit__outputNode", (self.u_c, self.x))}
        if self.u_d:
            out |= {("unit__inputNode", (self.u_d, self.x)), ("unit__outputNode", (self.u_d, self.y))}
        return out

    def scan_references(self) -> None:
        """Every row of a multi-dimensional class that names X or a part is one the conversion knows."""
        d, x, s = self.d, self.x, self.s
        names = {x, *self.parts.values()}
        units = {u for u in (self.u_c, self.u_d) if u}
        arcs = self.arcs()
        self.links: list[tuple] = []
        for cls, rows in sorted(d.entities.items()):
            dims = d.dims.get(cls, ())
            if len(dims) < 2:
                continue
            for b in sorted(rows):
                if not any(dim in ("node", "unit", "connection") and b[i] in names for i, dim in enumerate(dims)):
                    continue
                ok = {"storage__node": b == (s, x),
                      "connection__node__node": b[0] == self.c,
                      "connection__node": b[0] == self.c and b[1] in (x, self.y),
                      "connection__profile": b[0] == self.c,
                      "unit__inputNode": (cls, b) in arcs, "unit__outputNode": (cls, b) in arcs,
                      "unit__node__profile": b[0] in units,
                      "reserve__upDown__connection__node": b[2] == self.c if len(b) > 2 else False,
                      "reserve__upDown__unit__node": b[2] in units if len(b) > 2 else False,
                      "group__node": b[1] == x, "group__connection": b[1] == self.c,
                      "group__unit": b[1] in units,
                      "flowGroup__connection__node": b[1] == self.c and b[2] == self.y,
                      "flowGroup__unit__node": b[1] in units and b[2] == self.y}.get(cls, False)
                if not ok:
                    self.refuse(f"{cls} {'__'.join(b)} names {', '.join(n for n in b if n in names)}")
                elif cls != "storage__node":
                    self.links.append((cls, b))

    # -- values that are never carried ------------------------------------------------------------------------------

    def static_values(self) -> None:
        d = self.d
        for cls, b in [("node", (self.x,)), *self.part_entities, *self.links]:
            allowed = ALLOWED.get(cls, frozenset())
            for param in d.params_of(cls, b):
                if allowed is not None and param not in allowed and d.non_default(cls, b, param):
                    self.refuse(f"{cls} {'__'.join(b)} has {param} (not carried by a built-in storage)")
        checks = [("node", (self.x,), "node_type", {"balance"}),
                  ("node", (self.x,), "inflow_method", {"use_original", "no_inflow"})]
        for cls, b in self.part_entities:
            if cls == "unit":
                checks.append((cls, b, "conversion_method", {"constant_efficiency"}))
            else:
                checks.append((cls, b, "transfer_method", {*TRANSFER_TO_METHOD, "unidirectional"}))
        for cls, b, param, ok in checks:
            bad = sorted({str(v) for v in d.by_alt(cls, b, param).values()} - ok)
            if bad:
                self.refuse(f"{cls} {b[0]} has {param} {', '.join(bad)}")
        for cls, b in self.part_entities:
            if any(map_depth(v) > 2 for v in d.by_alt(cls, b, "efficiency").values()):
                self.refuse(f"{cls} {b[0]} has a stochastic efficiency (a built-in storage takes constant, period, "
                            "time or period+time)")
            if d.by_alt(cls, b, "life_extension_years"):
                self.refuse(f"{cls} {b[0]} has life_extension_years (an extension of a built-in storage extends all of "
                            "it together)")
        if d.by_alt("storage", (self.s,), "life_extension_years"):
            self.refuse("it has life_extension_years (a built-in storage extends all of its parts together; the old "
                        "connection or units were not extended)")
        if self.u_c and d.non_default("unit__outputNode", (self.u_c, self.x), "is_non_synchronous"):
            self.refuse(f"unit {self.u_c} has is_non_synchronous on its output into node {self.x}")
        if self.c is not None:
            kinds = {v == "unidirectional" for v in d.by_alt("connection", (self.c,), "transfer_method").values()}
            self.one_way = kinds == {True}
            if kinds == {True, False}:
                self.refuse(f"connection {self.c} is unidirectional in some alternatives only")
        self.stop()

    def directions(self) -> tuple[str, ...]:
        if not self.c:
            return tuple(p for p, u in (("charge", self.u_c), ("discharge", self.u_d)) if u)
        if self.one_way:
            return ("discharge",) if self.forward_from_x else ("charge",)
        return ("charge", "discharge")

    # -- groups, profiles, reserves, coefficients -------------------------------------------------------------------

    def roles(self, group: str) -> set[str]:
        """The roles of *group*: its parameters off their default, and each other class that names it (a reserve
        requirement ``reserve__upDown__group`` ...)."""
        d = self.d
        roles = {p for p in d.params_of("group", (group,)) if d.non_default("group", (group,), p)}
        for cls, rows in d.entities.items():
            dims = d.dims.get(cls, ())
            if cls in MEMBERSHIP_CLASSES or "group" not in dims or len(dims) < 2:
                continue
            at = [i for i, dim in enumerate(dims) if dim == "group"]
            if any(b[i] == group for b in rows for i in at):
                roles.add(cls)
        return roles

    def groups(self, conv: Converted) -> None:
        d, x, y, s = self.d, self.x, self.y, self.s
        for cls, b in self.links:
            if cls == "group__node":
                g, roles = b[0], self.roles(b[0])
                other = sorted(roles - STRUCTURAL_ROLES - LIMIT_ROLES - OUTPUT_ROLES)
                if other:
                    self.refuse(f"node {x} is in group {g}, which has {', '.join(other)}")
                if roles & STRUCTURAL_ROLES and (g, y) not in d.ents("group__node"):
                    self.refuse(f"node {x} is in group {g} ({', '.join(sorted(roles & STRUCTURAL_ROLES))}) and node "
                                f"{y} is not (the built-in storage follows its node)")
                if roles & LIMIT_ROLES and (g, s) not in d.ents("group__storage"):
                    conv.add_entities.append(("group__storage", (g, s)))
                    conv.notes.append(f"group {g} counts the storage by group__storage (was group__node {g}__{x})")
                if roles & OUTPUT_ROLES:
                    conv.notes.append(f"group {g} no longer shows node {x} in its outputs")
            elif cls in ("group__connection", "group__unit"):
                g = b[0]
                other = sorted(self.roles(g) - OUTPUT_ROLES)
                if other:
                    self.refuse(f"{cls.split('__')[1]} {b[1]} is in group {g}, which has {', '.join(other)}")
                else:
                    conv.notes.append(f"group {g} no longer shows {b[1]} in its outputs")
        for g, n in sorted(d.ents("group__node")):
            if n == y and self.roles(g) & STRUCTURAL_ROLES and (g, x) not in d.ents("group__node"):
                self.refuse(f"node {y} is in group {g} ({', '.join(sorted(self.roles(g) & STRUCTURAL_ROLES))}) and "
                            f"node {x} is not (the built-in storage would follow node {y} into it)")

    def profiles(self, conv: Converted) -> None:
        d, s = self.d, self.s
        seen: set[str] = set()
        for cls, b in self.links:
            if cls == "connection__profile":
                if not self.one_way:
                    self.refuse(f"connection {b[0]} has profile {b[1]} on both directions (a storage profile limits one "
                                "direction)")
                    continue
                profile, target, method_default = b[1], self.directions()[0], None
            elif cls == "unit__node__profile":
                unit, node, profile = b
                expected = self.x if unit == self.u_c else self.y
                if node != expected:
                    self.refuse(f"unit {unit} has profile {profile} on its input from node {node}")
                    continue
                target, method_default = ("charge" if unit == self.u_c else "discharge"), "upper_limit"
            else:
                continue
            if profile in seen or (s, profile) in d.ents("storage__profile"):
                self.refuse(f"profile {profile} would limit the storage twice")
                continue
            seen.add(profile)
            conv.add_entities.append(("storage__profile", (s, profile)))
            for alt in self.storage_alts:
                conv.writes[("storage__profile", (s, profile), "profile_target", alt)] = target
            src = d.by_alt(cls, b, "profile_method")
            for alt, v in src.items():
                conv.writes[("storage__profile", (s, profile), "profile_method", alt)] = v
                conv.origins[("storage__profile", (s, profile), "profile_method", alt)] = f"{cls} {'__'.join(b)}"
            if method_default is not None:
                self.fill(conv, ("storage__profile", (s, profile), "profile_method"), method_default, src)
            self.checked.append((("storage__profile", (s, profile), "profile_method"), (cls, b, "profile_method"), None))

    def reserves(self, conv: Converted) -> None:
        """A reserve of the connection becomes the storage's (its connection holds it by its net position); a reserve
        of the units is refused (each unit holds its own, another model)."""
        d, s, y = self.d, self.s, self.y
        for cls, b in self.links:
            if not cls.startswith("reserve__"):
                continue
            r, ud, part, node = b
            if cls.endswith("unit__node"):
                self.refuse(f"{cls} {'__'.join(b)}: unit {part} holds reserve of its own (a built-in storage holds it "
                            "on its one connection, by its net position)")
                continue
            if node != y:
                self.refuse(f"{cls} {'__'.join(b)} is a reserve at node {node} (a storage reserve is at its node {y})")
                continue
            target = ("reserve__upDown__storage", (r, ud, s))
            if d.active_default.get(target[0], True) != d.active_default.get(cls, True):
                self.refuse(f"{cls} {'__'.join(b)}: its class and {target[0]} differ in whether an entity is active by "
                            "default")
                continue
            conv.add_entities.append(target)
            if d.activity.get((cls, b)):
                conv.activity[target] = dict(d.activity[(cls, b)])
            for p in d.params_of(cls, b):
                for alt, v in d.by_alt(cls, b, p).items():
                    conv.writes[(*target, p, alt)] = v
                    conv.origins[(*target, p, alt)] = f"{cls} {'__'.join(b)}"
                self.checked.append(((*target, p), (cls, b, p), None))

    def flow_groups(self, conv: Converted) -> None:
        """A flow group of the pattern's flows at Y counts the storage's net flow at Y (``flowGroup__storage``):
        every flow of the pattern at Y (the connection's, or each unit's) must be in it, active in the same
        alternatives; a flow at X is refused by :meth:`scan_references`."""
        d, s = self.d, self.s
        parts = {self.c} if self.c else {u for u in (self.u_c, self.u_d) if u}
        members: dict[str, dict[str, tuple]] = {}
        for cls, b in self.links:
            if cls.startswith("flowGroup__"):
                members.setdefault(b[0], {})[b[1]] = (cls, b)
        target_class = "flowGroup__storage"
        for g, by_part in sorted(members.items()):
            missing = sorted(parts - set(by_part))
            if missing:
                self.refuse(f"flowGroup {g} has the flows at {self.y} of {', '.join(sorted(by_part))} but not of "
                            f"{', '.join(missing)} (the storage's net flow at {self.y} is one member)")
                continue
            links = list(by_part.values())
            activities = [d.activity.get(link, {}) for link in links]
            if any(a != activities[0] for a in activities[1:]):
                self.refuse(f"flowGroup {g}: the flows of the storage at {self.y} are active in different alternatives")
                continue
            if any(d.active_default.get(target_class, True) != d.active_default.get(cls, True) for cls, _b in links):
                self.refuse(f"flowGroup {g}: {target_class} and {links[0][0]} differ in whether an entity is active "
                            "by default")
                continue
            target = (target_class, (g, s))
            conv.add_entities.append(target)
            if activities[0]:
                conv.activity[target] = dict(activities[0])

    def coefficients(self, conv: Converted) -> None:
        d, s = self.d, self.s
        if self.c:
            rows = [b for cls, b in self.links if cls == "connection__node"
                    and d.by_alt(cls, b, "constraint_flow_coeff")]
            if len(rows) > 1:
                self.refuse(f"connection {self.c} has constraint_flow_coeff at both of its nodes")
                return
            if rows and SIGNED in d.by_alt("connection", (self.c,), "transfer_method").values():
                self.refuse(f"connection {self.c} is no_losses_no_variable_cost and has constraint_flow_coeff (one "
                            "signed flow has no arc of its own for each direction)")
                return
            sources = {p: ("connection__node", rows[0]) for p in self.directions()} if rows else {}
        else:
            sources = {p: ("unit__outputNode", (u, self.x if p == "charge" else self.y))
                       for p, u in (("charge", self.u_c), ("discharge", self.u_d)) if u}
        for p, (cls, b) in sources.items():
            key = ("storage", (s,), f"constraint_{p}_coeff")
            for alt, v in d.by_alt(cls, b, "constraint_flow_coeff").items():
                conv.writes[(*key, alt)] = v
                conv.origins[(*key, alt)] = f"{cls} {'__'.join(b)} constraint_flow_coeff"
            self.checked.append((key, (cls, b, "constraint_flow_coeff"), None))
        # the parts' capacity coefficients (a tie constraint's entries go with the tie, :meth:`tie_sizes`): of two
        # units of one size, their sum (each counts the same capacity)
        for name, engine in FLOW_CAPACITY_COEFFS.items():
            fn = (lambda v: _without(v, self.tie_names)) if engine == TIE_COEFF else (lambda v: v)
            given = {cls_b: d.by_alt(*cls_b, engine) for cls_b in self.invest_parts().values()}
            given = {cls_b: table for cls_b, table in given.items() if table}
            if not given:
                continue
            key = ("storage", (s,), name)
            if len(given) > 1 and len({frozenset(table) for table in given.values()}) > 1:
                self.refuse(f"the units have {engine} in different alternatives (one flow capacity takes their sum)")
                continue
            for alt in sorted({alt for table in given.values() for alt in table}):
                value = _sum_coeffs([fn(table[alt]) for table in given.values()])
                if value is not None:
                    conv.writes[(*key, alt)] = value
                    conv.origins[(*key, alt)] = " + ".join(f"{cls} {b[0]} {engine}" for cls, b in given)

            def want(alts, parts=tuple(given), engine=engine, fn=fn):
                return _sum_coeffs([fn(v) for cls, b in parts if (v := d.resolve(cls, b, engine, alts)) is not None])
            self.checked.append((key, None, want))

    # -- the values -------------------------------------------------------------------------------------------------

    def fill(self, conv: Converted, key: tuple, value, source: dict) -> None:
        """*value* in each storage alternative that no source value below it can reach (the old default)."""
        for alt in self.storage_alts:
            if alt in source:
                continue
            reached = any(src in alts and alts.index(src) < alts.index(alt)
                          for alts in self.d.scenarios.values() if alt in alts for src in source)
            if not reached and (*key, alt) not in conv.writes:
                conv.writes[(*key, alt)] = value
                conv.origins[(*key, alt)] = "the old default"

    def pointwise(self, conv: Converted, src: tuple, dst: str, fn=lambda v: v) -> dict:
        table = self.d.by_alt(*src)
        cls, byname, param = src
        for alt, v in table.items():
            conv.writes[("storage", (self.s,), dst, alt)] = fn(v)
            conv.origins[("storage", (self.s,), dst, alt)] = f"{cls} {'__'.join(byname)} {param} {_fmt(v)}"
        return table

    def write_values(self, conv: Converted) -> None:
        d, s, x = self.d, self.s, self.x
        st = ("storage", (s,))
        if self.c:
            c = ("connection", (self.c,))
            # A round trip loses the square root of its efficiency each way, a one-way storage all of it on its way.
            self.pointwise(conv, (*c, "efficiency"), EFFICIENCY,
                           (lambda v: v) if self.one_way else (lambda v: _apply(v, lambda e: e * e)))
            transfers = d.by_alt(*c, "transfer_method")
            # A storage alternative without a transfer method of its own takes the one the connection has everywhere
            # (else the default; :meth:`verify` refuses where that is not what a scenario resolves).
            kinds = set(transfers.values())
            fallback = kinds.pop() if len(kinds) == 1 else (d.defaults.get(("connection", "transfer_method"))
                                                             or "regular")
            for alt in sorted({*self.storage_alts, *transfers}):
                t = transfers.get(alt, fallback)
                origin = f"connection {self.c} transfer_method {t}"
                if t == SIGNED and alt in transfers:
                    conv.writes[(*st, EFFICIENCY, alt)] = 1.0
                    conv.origins[(*st, EFFICIENCY, alt)] = origin
                conv.writes[(*st, "storage_method", alt)] = self.method_of(t)
                conv.origins[(*st, "storage_method", alt)] = origin if alt in transfers else NODE_IS_THE_STORAGE
            for src, dst in (("is_DC", "is_non_synchronous"), ("invest_cost", "invest_cost_flow"),
                             ("fixed_cost", "fixed_cost_flow")):
                self.pointwise(conv, (*c, src), dst)
            # no_losses_no_variable_cost ignores the cost (W-0590): none is written when every alternative says so
            signed_only = bool(transfers) and set(transfers.values()) == {SIGNED}
            costs = {} if signed_only else self.pointwise(conv, (*c, "other_operational_cost"), "other_operational_cost")
            cost_method = "both_directions" if costs else None
        else:
            units = [u for u in (self.u_c, self.u_d) if u]
            for alt in self.storage_alts:
                conv.writes[(*st, "storage_method", alt)] = self.unit_method()
                conv.origins[(*st, "storage_method", alt)] = NODE_IS_THE_STORAGE
            # One unit: its efficiency on its one way.  Two units of one efficiency e: a round trip of e x e (the
            # efficiency of the charging unit where only it is given; :meth:`verify` refuses two that differ).
            tables = [d.by_alt("unit", (u,), "efficiency") for u in units]
            square = (lambda v: v) if len(units) == 1 else (lambda v: _apply(v, lambda e: e * e))
            for alt in sorted({alt for table in tables for alt in table}):
                value = next(table[alt] for table in tables if alt in table)
                conv.writes[(*st, EFFICIENCY, alt)] = square(value)
                conv.origins[(*st, EFFICIENCY, alt)] = " and ".join(f"unit {u} efficiency" for u, table in
                                                                    zip(units, tables) if alt in table)
            for name in ("invest_cost", "fixed_cost"):
                summed = _sum_tables([d.by_alt("unit", (u,), name) for u in units])
                if summed is None:
                    self.refuse(f"the units have {name} in different alternatives (one flow capacity takes their sum)")
                    continue
                for alt, value in summed.items():
                    conv.writes[(*st, f"{name}_flow", alt)] = value
                    conv.origins[(*st, f"{name}_flow", alt)] = " + ".join(f"unit {u} {name}" for u in units)
            paying = []
            if self.u_c and d.by_alt("unit__outputNode", (self.u_c, x), "other_operational_cost"):
                self.pointwise(conv, ("unit__outputNode", (self.u_c, x), "other_operational_cost"),
                               "other_operational_cost")
                paying.append("charge")
            if self.u_d and d.by_alt("unit__outputNode", (self.u_d, self.y), "other_operational_cost"):
                self.pointwise(conv, ("unit__outputNode", (self.u_d, self.y), "other_operational_cost"),
                               "other_operational_cost")
                paying.append("discharge")
            cost_method = (None if not paying else "both_directions" if len(paying) == 2 else f"{paying[0]}_only")
            if self.u_d:
                self.pointwise(conv, ("unit__outputNode", (self.u_d, self.y), "is_non_synchronous"),
                               "is_non_synchronous")
        if cost_method is not None:
            for alt in self.storage_alts:
                conv.writes[(*st, "other_operational_cost_method", alt)] = cost_method
        # the old connection is invested on its own: give both parts an explicit invest cost (D48); a tie constraint
        # ties them instead (tie_sizes; units invested on their own are refused, :meth:`merge_units`)
        if self.invest_any and not self.tie_names:
            self.fill(conv, (*st, "invest_cost_energy"), 0.0, d.by_alt(*st, "invest_cost_energy"))
            self.fill(conv, (*st, "invest_cost_flow"), 0.0, d.by_alt("connection", (self.c,), "invest_cost"))
        for alt in self.storage_alts:
            conv.writes[(*st, "unit_size_flow", alt)] = self.flow_size
            conv.origins[(*st, "unit_size_flow", alt)] = (
                "the tie ratio x unit_size_energy" if self.tie_names and all(self.size_free.values())
                else "existing capacity / number_of_existing_storages")
        nx = ("node", (x,))
        no_inflow = set(map(str, d.by_alt(*nx, "inflow_method").values())) == {"no_inflow"}
        if d.by_alt(*nx, "inflow") and not no_inflow:
            self.pointwise(conv, (*nx, "inflow"), "inflow")
            for side in ("penalty_up", "penalty_down"):
                src = self.pointwise(conv, (*nx, side), side)
                if not _same(d.defaults.get(("node", side)), d.defaults.get(("storage", side))):
                    self.fill(conv, (*st, side), d.defaults.get(("node", side)), src)
                carried = sorted({_fmt(v) for (c, b, param, _alt), v in conv.writes.items()
                                  if (c, b, param) == (*st, side) and not _same(v, d.defaults.get(("storage", side)))})
                if carried:
                    conv.notes.append(f"{side} {', '.join(carried)} carried over from node {x} (a built-in storage's "
                                      f"default is {_fmt(d.defaults.get(('storage', side)))}): check that the "
                                      "storage's slack should cost that")

    def inflow(self, alts: list[str]):
        """Node X's inflow in a scenario (none under ``inflow_method`` no_inflow)."""
        if self.d.resolve("node", (self.x,), "inflow_method", alts) == "no_inflow":
            return None
        return self.d.resolve("node", (self.x,), "inflow", alts)

    def invest_parts(self) -> dict[str, tuple]:
        if self.c:
            return {"flow": ("connection", (self.c,))}
        return {p: ("unit", (u,)) for p, u in (("charge", self.u_c), ("discharge", self.u_d)) if u}

    def method_of(self, transfer: str) -> str:
        """The ``storage_method`` of the connection's *transfer* method."""
        if transfer == "unidirectional":
            return DISCHARGE_ONLY if self.forward_from_x else CHARGE_ONLY
        return TRANSFER_TO_METHOD[transfer]

    def unit_method(self) -> str:
        """The ``storage_method`` of the units: both directions at once (two units), or one way."""
        return ROUND_TRIP_SIMULTANEOUS_ALLOWED if self.u_c and self.u_d else CHARGE_ONLY if self.u_c else DISCHARGE_ONLY

    def merge_units(self) -> None:
        """:attr:`flow_size`: the one flow size of the built-in storage.  Two units are one flow capacity only with
        the same size (existing capacity per storage count, or the tie ratio x unit_size_energy) and, where the
        storage invests or retires, tied to the energy in one ratio by tie constraints (else each unit is invested
        on its own)."""
        if len(self.sizes) == 1:
            self.flow_size = next(iter(self.sizes.values()))
            return
        if self.invest_any and not self.tie_names:
            self.refuse(f"units {self.u_c} and {self.u_d} are invested on their own (a built-in storage has one flow "
                        "capacity; a tie constraint of each to the energy in one ratio would convert)")
        charge, discharge = self.sizes["charge"], self.sizes["discharge"]
        if not math.isclose(charge, discharge, rel_tol=1e-12):
            self.refuse(f"unit {self.u_c} charges up to {charge:g} per storage count and unit {self.u_d} discharges "
                        f"up to {discharge:g} (a built-in storage has one flow capacity for both)")
        self.stop()
        self.flow_size = charge

    # -- per scenario -----------------------------------------------------------------------------------------------

    def per_scenario(self, conv: Converted) -> None:
        """Activity, lifecycle, investment, sizes, units and slack in every scenario; :attr:`sizes` and
        :attr:`invest_any` for the writer."""
        d, s, x, y = self.d, self.s, self.x, self.y
        problems: dict[str, list[str]] = {}
        sizes: dict[str, set] = {}
        #: per part: no existing capacity in any scenario (its unit size only scales its investment variable)
        self.size_free: dict[str, bool] = {p: True for p in self.invest_parts()}
        self.invest_any = False
        units, self.active_in = set(), []
        slack: dict[tuple[str, str], list[str]] = {}
        seen: set[tuple[str, str, str]] = set()
        #: ``{(part, limit)}`` of the tied parts' limits that act in a scenario: carried as energy limits
        self.carried: set[tuple[str, str]] = set()

        def note(reason: str, scen: str) -> None:
            problems.setdefault(reason, []).append(scen)

        for scen, alts in d.scenarios.items():
            a_s, a_x, a_y = d.active("storage", (s,), alts), d.active("node", (x,), alts), d.active("node", (y,), alts)
            for cls, b in self.part_entities:
                if d.active(cls, b, alts) != a_s:
                    note(f"{cls} {b[0]} is {'in' if a_s else ''}active where the storage is "
                         f"{'' if a_s else 'in'}active", scen)
            if a_x != a_s:
                note(f"node {x} is {'in' if a_s else ''}active where the storage is {'' if a_s else 'in'}active", scen)
            if not a_s:
                continue
            self.active_in.append(scen)
            if not a_y:
                note(f"node {y} is inactive where the storage is active", scen)
            for node, others in self.neighbours.items():
                for other in others:
                    if d.active("storage", (other,), alts):
                        note(f"node {node} is also the node of storage {other}"
                             + (" (a chain of storages is not converted)" if node == y else ""), scen)
            if d.resolve("node", (y,), "node_type", alts) != "balance":
                note(f"node {y} is not a balance node (a storage needs one)", scen)
            st_method = _flow_invest_method(d.resolve("storage", (s,), "invest_method", alts))
            if st_method not in (None, "not_allowed"):
                self.invest_any = True
            # a maximum the invest_method reads and the scenario does not give is an input error of the old model
            # (input_derivation._validators._missing_maxima): such a storage is not converted into a valid one
            own_method = d.resolve("storage", (s,), "invest_method", alts)
            for cls, b, method in [("storage", (s,), own_method),
                                   *((c, n, d.resolve(c, n, "invest_method", alts))
                                     for c, n in self.invest_parts().values())]:
                for name in REQUIRED_MAXIMA:
                    if method in PART_LIMITS[name] and d.resolve(cls, b, name, alts) is None:
                        note(f"{cls} {b[0]} has invest_method {method} but no {name} (an input error: give it a "
                             "value, 0 or inf)", scen)
            # one availability: the storage's is that of its flow capacity and also scales its state profiles
            avail = d.resolve("storage", (s,), "availability", alts)
            for cls, b in self.part_entities:
                if not _same(d.resolve(cls, b, "availability", alts), avail):
                    note(f"{cls} {b[0]} has another availability than the storage (a built-in storage has one "
                         "availability: that of its flow capacity, which also scales its state profiles)", scen)
            if self.u_c and self.u_d and not _same(d.resolve("unit", (self.u_c,), "efficiency", alts),
                                                   d.resolve("unit", (self.u_d,), "efficiency", alts)):
                note(f"units {self.u_c} and {self.u_d} have different efficiencies (a round trip has the square root "
                     "of one efficiency each way)", scen)
            for p, (cls, b) in self.invest_parts().items():
                part_method = d.resolve(cls, b, "invest_method", alts)
                if _flow_invest_method(part_method) != st_method:
                    note(f"{cls} {b[0]} has an invest_method that allows other investment or retirement than the "
                         "storage's", scen)
                for limit, methods in PART_LIMITS.items():
                    value = d.resolve(cls, b, limit, alts)
                    if value is None:
                        continue
                    seen.add((cls, b[0], limit))
                    if not (part_method in methods and _limit_acts(limit, value)):
                        continue
                    if self.tie_names and limit in TIED_LIMITS:
                        self.carried.add((p, limit))
                        continue
                    note(f"{cls} {b[0]} limits its flow capacity with {limit} (invest_method {part_method}): a "
                         f"built-in storage's {limit} limits its energy capacity, and its flow capacity has no "
                         "limits of its own" + (" (a tie constraint of its investment to the energy's would carry "
                                                "it)" if limit in TIED_LIMITS else ""), scen)
                for name in CONNECTION_LIFECYCLE:
                    if not _same(d.resolve(cls, b, name, alts), d.resolve("storage", (s,), name, alts)):
                        note(f"{cls} {b[0]} has another {name} than the storage (a built-in storage has one lifecycle)",
                             scen)
                vu = {(None, a): v for a, v in d.by_alt(cls, b, "virtual_unitsize").items()
                      if isinstance(v, (int, float)) and v > 0}
                ex = {(None, a): v for a, v in d.by_alt(cls, b, "existing").items() if v is not None}
                unit, cap = _old_size(alts, vu, ex)
                count = d.explicit("storage", (s,), "number_of_existing_storages", alts)
                if any(x != 0.0 for v in (cap, count) if v is not None for x in _values(v)):
                    self.size_free[p] = False
                size, why = _flow_size(cap, count, unit)
                if why:
                    note(f"{cls} {b[0]}: {why}", scen)
                else:
                    sizes.setdefault(p, set()).add(size)
                    if size != unit:
                        conv.notes.append(f"flow size {size:g} is {cls} {b[0]}'s unit size {unit:g} times its count "
                                          "per storage count (investment counted in that size; the same model)")
            ux, uy = d.resolve("node", (x,), "unit_of_measure", alts), d.resolve("node", (y,), "unit_of_measure", alts)
            if ux != uy:
                units.add(str(ux))
            pm = d.resolve("node", (x,), "penalty_method", alts)
            inflow = self.inflow(alts)
            signs = _leaves(inflow) if inflow is not None else []
            old = {"up", "down"} if pm != "off" else set()
            new = {side for side, has in (("up", any(v < 0 for v in signs)), ("down", any(v > 0 for v in signs))) if has}
            for side in old - new:
                slack.setdefault(("dropped", side), []).append(scen)
            for side in new - old:
                slack.setdefault(("added", side), []).append(scen)
        for reason, scens in problems.items():
            self.refuse(f"{reason} ({_scenarios_text(scens)})")
        carried = {(self.invest_parts()[p][1][0], limit) for p, limit in self.carried}
        for cls, name, limit in sorted(seen):
            if (name, limit) in carried:
                continue
            conv.notes.append(f"{cls} {name}: {limit} is not carried (the old model did not use it: its invest_method "
                              "does not read it, or it sets no limit)")
        if not self.active_in:
            self.refuse("it is active in no scenario")
        for p, found in sizes.items():
            if len(found) > 1:
                self.refuse(f"the {p} part's flow size would differ between scenarios "
                            f"({', '.join(f'{v:g}' for v in found)})")
        self.stop()
        self.sizes = {p: next(iter(found)) for p, found in sizes.items()}
        self.units(units)
        for (kind, side), scens in sorted(slack.items()):
            what = "adds energy" if side == "up" else "dumps energy"
            if kind == "dropped":
                conv.dropped_slack.add(side)
                conv.notes.append(f"the slack of node {x} that {what} is dropped ({_scenarios_text(scens)}): the results "
                                  "change only if it was used")
            else:
                self.refuse(f"node {x} has penalty_method off and an inflow: the built-in storage would get a slack "
                            f"that {what} ({_scenarios_text(scens)})")
        self.stop()
        conv.notes = list(dict.fromkeys(conv.notes))

    def units(self, units: set[str]) -> None:
        """Node X in another unit than node Y is refused: the efficiencies of the old parts then carry a unit
        conversion, which the built-in storage's one efficiency cannot (``unit_conversion`` is lossless)."""
        if units:
            self.refuse(f"node {self.x} is in another unit than node {self.y} (its efficiencies carry a unit "
                        "conversion; give the storage unit_of_measure and unit_conversion by hand)")
        self.stop()

    # -- the check of the written values ----------------------------------------------------------------------------

    def expected(self, alts: list[str]) -> dict[str, object]:
        """The built-in storage's values that the old pattern gives in a scenario (*alts*)."""
        d, x, y = self.d, self.x, self.y
        out: dict[str, object] = {"unit_size_flow": self.flow_size}
        if self.c:
            c = ("connection", (self.c,))
            t = d.resolve(*c, "transfer_method", alts)
            e = d.resolve(*c, "efficiency", alts)
            out[EFFICIENCY] = 1.0 if t == SIGNED else e if self.one_way else _apply(e, lambda v: v * v)
            out["storage_method"] = self.method_of(t)
            out["is_non_synchronous"] = d.resolve(*c, "is_DC", alts)
            out["fixed_cost_flow"] = d.resolve(*c, "fixed_cost", alts)
            cost = None if t == SIGNED else d.resolve(*c, "other_operational_cost", alts)
            out["other_operational_cost"] = cost
            if cost is not None:
                out["other_operational_cost_method"] = "both_directions"
            out["invest_cost_flow"] = d.resolve(*c, "invest_cost", alts)
        else:
            units = [u for u in (self.u_c, self.u_d) if u]
            e = d.resolve("unit", (units[0],), "efficiency", alts)
            out[EFFICIENCY] = e if len(units) == 1 else _apply(e, lambda v: v * v)
            out["storage_method"] = self.unit_method()
            for name in ("fixed_cost", "invest_cost"):
                given = [v for u in units if (v := d.resolve("unit", (u,), name, alts)) is not None]
                summed = _sum_tables([{"": v} for v in given])
                if summed is None:
                    raise _Mismatch(f"the units' {name} cannot be added (one is a period map, the other not)")
                out[f"{name}_flow"] = summed.get("")
            a = d.resolve("unit__outputNode", (self.u_c, x), "other_operational_cost", alts) if self.u_c else None
            b = d.resolve("unit__outputNode", (self.u_d, y), "other_operational_cost", alts) if self.u_d else None
            if a is not None and b is not None and not _same(a, b):
                raise _Mismatch("the charging and discharging units have different other_operational_cost")
            cost = a if a is not None else b
            out["other_operational_cost"] = cost
            if cost is not None:
                out["other_operational_cost_method"] = ("both_directions" if a is not None and b is not None
                                                        else "charge_only" if a is not None else "discharge_only")
            if self.u_d:
                out["is_non_synchronous"] = d.resolve("unit__outputNode", (self.u_d, y), "is_non_synchronous", alts)
        if self.tie_names:
            out[TIE_METHOD] = TIE_BY_UNIT_SIZE
        elif self.invest_any and out.get("invest_cost_flow") is None:
            out["invest_cost_flow"] = 0.0
        inflow = self.inflow(alts)
        out["inflow"] = inflow
        if inflow is not None:
            out["penalty_up"] = d.resolve("node", (x,), "penalty_up", alts)
            out["penalty_down"] = d.resolve("node", (x,), "penalty_down", alts)
        return out

    def verify(self, conv: Converted) -> None:
        d, s = self.d, self.s
        problems: dict[str, list[str]] = {}
        for scen in self.active_in:
            alts = d.scenarios[scen]
            try:
                exp = self.expected(alts)
            except _Mismatch as e:
                problems.setdefault(str(e), []).append(scen)
                continue
            if any(not 0.0 < v <= 1.0 for v in _leaves(exp[EFFICIENCY])):
                problems.setdefault(f"its {EFFICIENCY} would be {_fmt(exp[EFFICIENCY])}, outside (0, 1] (an "
                                    f"efficiency above 1 is a unit conversion: give node {self.x} its "
                                    "unit_of_measure)", []).append(scen)
            for param, value in exp.items():
                got = d.resolve("storage", (s,), param, alts, conv.writes)
                if got is None and param == EFFICIENCY:
                    got = 1.0               # the storage view reads a missing efficiency as 1
                if not _same(got, value):
                    problems.setdefault(f"its {param} would be {_fmt(got)} where the old model has {_fmt(value)}",
                                        []).append(scen)
            for key, src, fn in self.checked:
                got = d.resolve(*key, alts, conv.writes)
                if src is None:
                    want = fn(alts)
                else:
                    want = d.resolve(*src, alts)
                    if fn is not None and want is not None:
                        want = fn(want)
                if not _same(got, want):
                    problems.setdefault(f"{key[0]} {'__'.join(key[1])}: {key[2]} would be {_fmt(got)} where the old "
                                        f"model has {_fmt(want)}", []).append(scen)
            for reason in check_limits(self, alts, conv):
                problems.setdefault(reason, []).append(scen)
            if self.invest_any and _flow_invest_method(d.resolve("storage", (s,), "invest_method", alts)) not in (
                    None, "not_allowed"):
                given = {name: d.explicit("storage", (s,), name, alts, conv.writes)
                         for name in ("invest_cost_energy", TIE_METHOD, "invest_cost_flow")}
                tied, _why = investment_tie(given)
                if tied != bool(self.tie_names):
                    problems.setdefault(f"its flow would be invested {'together with' if tied else 'apart from'} the "
                                        "energy", []).append(scen)
        for reason, scens in problems.items():
            self.refuse(f"{reason} ({_scenarios_text(scens)}): the values cannot be written per alternative")
        self.stop()

    def run(self) -> Converted:
        self.topology()
        self.find_ties()
        self.static_values()
        conv = Converted(storage=self.s, method="", node=self.y, old_node=self.x, parts=dict(self.parts),
                         renames=dict(self.renames))
        self.checked: list[tuple] = []
        self.groups(conv)
        self.stop()
        self.per_scenario(conv)
        self.tie_sizes(conv)
        self.merge_units()
        carry_limits(self, conv)
        self.write_values(conv)
        conv.method = ", ".join(sorted({v for (_c, _b, param, _a), v in conv.writes.items()
                                        if param == "storage_method"}))
        self.profiles(conv)
        self.reserves(conv)
        self.flow_groups(conv)
        self.coefficients(conv)
        self.stop()
        self.verify(conv)
        conv.remove_entities = [("node", (self.x,)), *self.part_entities, *conv.remove_entities]
        conv.add_entities.insert(0, ("storage__node", (self.s, self.y)))
        conv.notes.append(f"results: the storage's charge and discharge are in the storage tables; "
                          f"{', '.join(self.parts.values())} and node {self.x} leave the connection, unit and node "
                          "tables (plot or colour settings naming them need editing)")
        return conv


# --- the database --------------------------------------------------------------------------------------------------

def plan_flattening(db, *, storages: list[str] | None = None,
                    renames: dict[str, str] | None = None) -> FlattenResult:
    """The conversions of the open *db* (read only): each ``node_is_the_storage`` storage, or those in *storages*;
    *renames* ``{storage: new name}`` of converted storages (:func:`_apply_renames`)."""
    d = _Data(db)
    result = FlattenResult(scenarios=sorted(d.scenarios))
    names = sorted(b[0] for b in d.ents("storage"))
    if storages is None:
        candidates = [n for n in names
                      if NODE_IS_THE_STORAGE in d.by_alt("storage", (n,), "storage_method").values()]
    else:
        candidates = list(storages)
    for name in candidates:
        if name not in names:
            result.refused[name] = ["no storage of this name"]
            continue
        plan = _Plan(d, name)
        try:
            result.converted[name] = plan.run()
        except _Refused:
            result.refused[name] = plan.reasons
    for name, conv in result.converted.items():
        conv.new_name = name
    _apply_renames(d, result, renames or {})
    return result


def _apply_renames(d: _Data, result: FlattenResult, renames: dict[str, str]) -> None:
    """Give each converted storage of *renames* its new name (``--rename OLD=NEW``) and the internal names that go
    with it.  Raises :class:`ValueError` (all problems in one message) for a name that is not a storage, an empty
    name, one with surrounding spaces or with ``|`` (the separator of the internal names), a name another storage
    has or another rename gives, a name whose internal names a node, unit or connection of the copy has, and a
    storage that is not converted in this run."""
    if not renames:
        return
    storages = {b[0] for b in d.ents("storage")}
    removed = {b[0] for conv in result.converted.values() for cls, b in conv.remove_entities
               if cls in ("node", "unit", "connection")}
    taken = {b[0] for cls in ("node", "unit", "connection") for b in d.ents(cls)} - removed
    errors: list[str] = []
    targets: dict[str, str] = {}
    for old, new in renames.items():
        if old not in storages:
            errors.append(f"{old}: no storage of this name")
            continue
        if not new or new != new.strip() or SEPARATOR in new:
            errors.append(f"{old}={new}: a storage name is not empty, has no surrounding spaces and no "
                          f"{SEPARATOR!r} (the separator of its internal names)")
            continue
        if new in storages:
            errors.append(f"{old}={new}: storage {new} exists")
            continue
        if new in targets:
            errors.append(f"{old}={new}: {targets[new]} is renamed {new} too")
            continue
        targets[new] = old
        if old not in result.converted:
            errors.append(f"{old}={new}: storage {old} is not converted (see the report's reasons)")
            continue
        conv = result.converted[old]
        internal = sorted(name for name in (state_node_name(new), flow_connection_name(new)) if name in taken)
        if internal:
            errors.append(f"{old}={new}: the internal name {', '.join(internal)} is taken by a node, unit or "
                          "connection")
    if errors:
        raise ValueError("--rename: " + "; ".join(errors))
    for old, new in renames.items():
        conv = result.converted.get(old)
        if conv is None:
            continue
        conv.new_name = new
        conv.renames = {source: new + target[len(old):] for source, target in conv.renames.items()}


def apply_flattening(db, result: FlattenResult) -> None:
    """Write the conversions of *result* into the open *db* (no commit); a renamed storage is renamed last (the
    writes name it by its old name)."""
    for conv in result.converted.values():
        for cls, byname in conv.remove_entities:
            item = db.get_entity_item(entity_class_name=cls, entity_byname=byname)
            db.remove_item("entity", item["id"])
        for cls, byname in conv.add_entities:
            db.add_entity(entity_class_name=cls, entity_byname=byname)
        for (cls, byname), rows in conv.activity.items():
            for alt, active in rows.items():
                db.add_entity_alternative(entity_class_name=cls, entity_byname=byname, alternative_name=alt,
                                          active=active)
        for (cls, byname, param, alt), value in conv.writes.items():
            val, typ = to_database(value)
            item = db.get_parameter_value_item(entity_class_name=cls, entity_byname=byname,
                                               parameter_definition_name=param, alternative_name=alt)
            if item:
                db.update_item("parameter_value", id=item["id"], value=val, type=typ)
            else:
                db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=param,
                                       alternative_name=alt, value=val, type=typ)
        for cls, byname, param, alt in conv.removes:
            item = db.get_parameter_value_item(entity_class_name=cls, entity_byname=byname,
                                               parameter_definition_name=param, alternative_name=alt)
            if item:
                db.remove_item("parameter_value", item["id"])
    for name, conv in result.converted.items():
        if conv.new_name and conv.new_name != name:
            item = db.get_entity_item(entity_class_name="storage", entity_byname=(name,))
            db.update_item("entity", id=item["id"], name=conv.new_name)
            # The links keep their elements by id, but their own names (storage__node "bat__elec") are text.
            for link in db.get_items("entity"):
                byname = tuple(link["entity_byname"])
                if len(byname) > 1 and conv.new_name in byname and link["name"] != "__".join(byname):
                    db.update_item("entity", id=link["id"], name="__".join(byname))


def report_paths(output: Path) -> tuple[Path, Path]:
    """The text and JSON reports beside *output*."""
    return (output.with_name(output.stem + ".flatten_storages.txt"),
            output.with_name(output.stem + ".flatten_storages.json"))


class NewerDatabaseError(RuntimeError):
    pass


def _check_version(source: Path) -> int:
    """The data version of *source*; raises for a file that is not a FlexTool database or is newer than this one."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.frozen import read_db_version_ro

    version = read_db_version_ro(source)
    if version is None:
        raise ValueError(f"{source} is not a FlexTool database")
    if version > FLEXTOOL_DB_VERSION:
        raise NewerDatabaseError(f"{source} has data version {version}, made by a newer FlexTool (this one reads up "
                                 f"to {FLEXTOOL_DB_VERSION})")
    return version


def _write_reports(result: FlattenResult, output: Path) -> None:
    text, js = report_paths(output)
    text.write_text(result.report_text(), encoding="utf-8")
    js.write_text(json.dumps(result.report_json(), indent=1), encoding="utf-8")


def flatten_database(source: str | os.PathLike, output: str | os.PathLike, *, storages: list[str] | None = None,
                     renames: dict[str, str] | None = None, dry_run: bool = False) -> FlattenResult:
    """Convert the storages of the database file *source* into a copy at *output* (written only when a storage
    converts and not *dry_run*); *renames* ``{storage: new name}`` (``--rename``; an invalid one raises
    :class:`ValueError` before anything is written, with no report).  An older database is migrated in the copy; a newer one raises
    :class:`NewerDatabaseError`; an existing *output* raises :class:`FileExistsError`.  The reports are written
    beside *output* in every case."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.db_migration import migrate_database

    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source:
        raise ValueError("the output must be another file than the input")
    if output.exists():
        raise FileExistsError(f"{output} exists; the tool never overwrites a file")
    version = _check_version(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".sqlite", dir=output.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copyfile(source, tmp)
        if version < FLEXTOOL_DB_VERSION:
            migrate_database(f"sqlite:///{tmp.as_posix()}", backup=False, keep_copy=False)
        with open_database_mapping(f"sqlite:///{tmp.as_posix()}") as db:
            result = plan_flattening(db, storages=storages, renames=renames)
            result.source, result.output, result.version = str(source), str(output), version
            if result.converted and not dry_run:
                apply_flattening(db, result)
                db.commit_session("flextool-flatten-storages: " + ", ".join(result.converted))
                result.written = True
        if result.written:
            os.replace(tmp, output)
    finally:
        if tmp.exists():
            tmp.unlink()
    _write_reports(result, output)
    return result


#: The metadata row a conversion in place writes in the same commit (``<ISO date>|<converted storages>``): the
#: FlexTool window of a test build converts each test copy until it carries it.
CONVERTED_MARKER = "flextool_storages_converted"


class DatabaseChangedError(RuntimeError):
    """Another program committed to the database while its storages were being converted; nothing was written."""


def _last_commit_ro(path: Path) -> int | None:
    """The id of the newest commit of the database at *path*, read read-only."""
    import sqlite3

    from flextool.update_flextool.frozen import ro_uri

    con = sqlite3.connect(ro_uri(path), uri=True)
    try:
        row = con.execute('SELECT max(id) FROM "commit"').fetchone()
    finally:
        con.close()
    return None if row is None else row[0]


def converted_marker(path: str | os.PathLike) -> str | None:
    """The :data:`CONVERTED_MARKER` of the database at *path* (read read-only), or ``None``; a file that cannot be
    read raises :class:`~flextool.update_flextool.frozen.FrozenCheckError`."""
    from flextool.update_flextool.frozen import _newest

    return _newest(Path(path), CONVERTED_MARKER)


#: How long :func:`flatten_in_place` waits for another program's write lock on the database (seconds).
BUSY_TIMEOUT_S = 10.0


def flatten_in_place(path: str | os.PathLike, *, dry_run: bool = False,
                     busy_timeout: float | None = None) -> FlattenResult:
    """Convert the storages of the current database *path* in the database itself (the FlexTool window: a test copy,
    or a database the user agreed to convert), by the rules of :func:`flatten_database`.

    The conversion and :data:`CONVERTED_MARKER` (written also when no storage converts) are one commit, one SQLite
    write transaction through the same commit path as the migrations, under the database's migration lock: SQLite's
    own locking orders it with any other writer (a database editor, a run), and a failure or a crash rolls it back,
    so the database is either as it was or fully converted.  When another program committed since the plan was
    read, :class:`DatabaseChangedError` is raised and nothing is written; a database another program keeps locked
    for longer than *busy_timeout* seconds (default :data:`BUSY_TIMEOUT_S`) raises SQLite's "database is locked" error
    the same way.  The reports are written beside *path* (not for *dry_run*, which only
    plans).  A database older or newer than this FlexTool raises :class:`ValueError` / :class:`NewerDatabaseError`
    (the window upgrades it first)."""
    from datetime import date

    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.frozen import _replace_rows
    from flextool.update_flextool.migrate_before_run import migration_lock

    path = Path(path).resolve()
    with migration_lock(path):
        version = _check_version(path)
        if version < FLEXTOOL_DB_VERSION:
            raise ValueError(f"{path} has data version {version}: upgrade it before converting its storages")
        planned_at = _last_commit_ro(path)
        with open_database_mapping(f"sqlite:///{path.as_posix()}", sqlite_timeout=BUSY_TIMEOUT_S if busy_timeout is None else busy_timeout) as db:
            result = plan_flattening(db)
            result.source, result.output, result.version = str(path), str(path), version
            if not dry_run:
                if result.converted:
                    apply_flattening(db, result)
                converted = ", ".join(result.converted) or "none"
                _replace_rows(db, CONVERTED_MARKER, f"{date.today().isoformat()}|{converted}"[:255])
                if _last_commit_ro(path) != planned_at:
                    raise DatabaseChangedError(f"{path.name} changed while its storages were being converted (another "
                                               "program saved to it); nothing was converted")
                db.commit_session("flextool-flatten-storages: " + converted)
                result.written = bool(result.converted)
    if not dry_run:
        _write_reports(result, path)
    return result


def summary_lines(result: FlattenResult) -> list[str]:
    """The report in short, for a log: the converted storages with their method and node, and each storage not
    converted with its reasons."""
    lines = [f"converted: storage {c.new_name or name} ({c.method}) on node {c.node}, from node {c.old_node}"
             for name, c in result.converted.items()]
    for name, reasons in result.refused.items():
        lines.append(f"not converted: storage {name}: " + "; ".join(reasons))
    return lines or ["no node_is_the_storage storage in the database"]
