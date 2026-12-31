"""N-1 security with lines in whole units that the solve can bring into the network or out of it (``dc_line_switched``): what the flows after an
outage depend on beside the flows before it.

The factors of an outage (:mod:`._n_1_security`) are those of the *base network*: every line in service but the *new* ones, with the switched lines
that exist (*old*: they can be retired, extended or built again).  A switched line acts on it as a transfer u between its two nodes that makes up for what the
base network has wrong::

    new line q:   u = −f_q                   (the base network does not have it)
    old line q:   u = b_q · Δθ_q − f_q       (the base network has it: 0 while it is in service, and what it would carry when it is not)

After outage o the transfer changes by Δu[q,o] (``v_n_1_switched_flow``), one unknown for each switched line in the network of o, and with φ°[l,q], the
share of a transfer between the nodes of q that flows on l in the base network without what fails::

    flow of l after o  =  own · f_l + factor · f_o + Σ_q φ°[l,q] · Δu[q,o]  (− Δu[l,o] where l is old itself)
    flow of a new line q after o  =  f_q − Δu[q,o]

A new line can join two *areas*, parts that the base network does not connect: after an outage the angles of an area shift by one more unknown
(``v_n_1_area_angle``), but for one area of each network, and the transfers that leave an area add up to 0.

An outage that splits the base network counts as one that splits it whatever is built (``n_1_split``), and so does that of a new line between two areas.

**What reserve replaces.**  After an outage that takes power from the node u (``n_1_injection``) the providers deploy y[n] at the nodes n, and the base network
carries it to u.  With s = 1, −1 for downward reserve, and Φ the base network's::

    flow of l after o  =  f_l + s · Σ_n (Φ[l,n] − Φ[l,u]) · y[n] + Σ_q φ[l,q] · Δu[q,o]  (− Δu[l,o] where l is old)
    flow of a new line q after o  =  f_q − Δu[q,o],     and b_q · Δθ_q changes by  s · Σ_n (Φ[q,n] − Φ[q,u]) · y[n] + Σ_q' φ[q,q'] · Δu[q',o] + b_q · the shift of its areas
    0  =  what the transfers take out of an area + s · (Σ_n y[n] in it − Σ_n y[n] where u is in it)

A line that splits the network and has a ratio at u is one of these outages, of the nodes on the side of u (``n_1_side``), with the switched lines between two of them.
A new line that leads out of the side keeps its flow, or counts with what it has free (:mod:`._free_capacity`).

FlexData fields (None without a switched line in the network of an outage), c the case of the period:

* ``n_1_switched`` ``(p, o, d, c, own, factor, angle_own, angle_factor, most_flow, big_m, unit)``: the switched lines p in the network of outage o.  ``own`` and
  ``factor`` as in ``n_1_pair``, also of the lines that are not protected.  The susceptance times the angle difference of p after o, less its flow, is
  ``angle_own · (b_p · Δθ_p − f_p) + angle_factor · f_o + Σ_q angle[p,q] · Δu[q,o]`` + b_p · the shift of its areas.  ``most_flow`` MW: no flow of p
  after o is larger; ``big_m`` MW: that difference is never larger while p is out (:meth:`_Case._bounds`).  ``unit`` MW: what Δu[p,o] is
  counted in, a power of two that Δu does not go beyond: a factor of Δu that the build leaves out as too small then stands for a flow that is as small, however
  different the reactances are (:func:`counted_in`).
* ``n_1_switched_factor`` ``(p, o, p_switched, d, c, flow, angle)``: the factors of Δu[p_switched,o] in the flow of the protected or switched line p after o, and in the
  difference above (0 for a p that is not switched).
* ``n_1_switched_pair`` ``(p, o, d, c, most)``: the pairs of ``n_1_pair`` whose flow depends on what is built: their rows need the unknowns of the outage.  ``most`` MW: the flow of p changes by no more; infinite
  for a switched p.
* ``n_1_switched_block`` ``(o, d, c)``: the outages that split the network when the solve takes the switched lines beside what fails out of it.  Their unknowns and
  rows are written for their own sake, whichever lines are protected: they keep such lines from going while what is left alone carries power.
* ``n_1_switched_area`` ``(p, n, d, c, value)``: the areas (their first node by name n) with a shift that a new line p leaves (1) or enters (−1).
* ``n_1_switched_injection`` ``(p, o, d, c, new, most, big_m, per_lost, apart)``: the switched lines p in the network of an outage o that reserve replaces.  Its largest
  loss L is known when the model is built (``model/_n_1_injection.py``); then ``most_flow`` = ``most`` + L, ``big_m`` = ``big_m`` + ``per_lost`` · L, and Δu is at most L of a
  new line and ``per_lost`` · L of an old one, as above.  ``apart``: a provider that only lines join to u that the solve may not have.  The factors of Δu are in ``n_1_switched_factor``.
* ``n_1_switched_deployed`` ``(p, o, n, d, c, flow, angle)``: s · (Φ[p,n] − Φ[p,u]) of these lines, in the flow of an old line p or in the susceptance · angle difference of a new one.
* ``n_1_in_service`` ``(p, d, c, units, whole, covered)``, ``n_1_listed_line`` ``(g, p)``, ``n_1_listed_outage`` ``(g, p, kind, name_of_all)``: the lines and links of each case with their number of
  circuits, and what N-1 security checks: for the factors of the network that the solve built (:func:`._n_1_security.apply_built_network`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from flextool.engine.model._dc_power_flow import ANGLE_BOUND
from flextool.engine.preprocess._line_graph import bridges, network_of
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.flex_data._dc_network import angle_differences
from flextool.engine.preprocess.flex_data._n_1_factors import ZERO, transfer_factors
from flextool.engine.preprocess.flex_data._node_power import most_power

#: MW: a change of a flow below this is the rounding of 0.
_NOTHING = 1e-7
#: MW: about 1e9, for what has no limit.
_LARGEST_UNIT = 2.0 ** 30
_KEYS = {"p": pl.Utf8, "o": pl.Utf8, "d": pl.Utf8, "c": pl.Int64}
_LINE = {**_KEYS, **dict.fromkeys(("own", "factor", "angle_own", "angle_factor", "most_flow", "big_m", "unit"), pl.Float64)}
_FACTOR = {"p": pl.Utf8, "o": pl.Utf8, "p_switched": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "flow": pl.Float64, "angle": pl.Float64}
_PAIR = {**_KEYS, "own": pl.Float64, "factor": pl.Float64, "share": pl.Float64}
_CHANGE = {**_KEYS, "most": pl.Float64}
_BLOCK = {"o": pl.Utf8, "d": pl.Utf8, "c": pl.Int64}
_INJECTION = {**_KEYS, "new": pl.Boolean, **dict.fromkeys(("most", "big_m", "per_lost"), pl.Float64), "apart": pl.Boolean}
_DEPLOYED = {"p": pl.Utf8, "o": pl.Utf8, "n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "flow": pl.Float64, "angle": pl.Float64}
_AREA = {"p": pl.Utf8, "n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "value": pl.Float64}

Line = tuple[str, str, str, float]


def counted_in(most: float) -> float:
    """The unit [MW] of a variable that is at most *most* MW: the power of two from *most* on, from 1 to :data:`_LARGEST_UNIT`."""
    return 2.0 ** math.ceil(math.log2(min(max(most, 1.0), _LARGEST_UNIT)))


@dataclass
class SwitchedLines:
    """Gathers the fields of the module text, one case after the other (:meth:`case`)."""

    flex_data: FlexData
    nodes: tuple[str, ...]
    #: The protected lines of every group.
    protected: frozenset[str]
    #: ``{DC link that can fail: (node, node)}``.
    links: dict[str, tuple[str, str]]
    #: ``{split node: {node: share}}`` (``n_1_split_node``).
    split_nodes: dict[str, dict[str, float]] = field(default_factory=dict)
    lines: list[tuple] = field(default_factory=list)
    factors: list[tuple] = field(default_factory=list)
    changes: list[tuple] = field(default_factory=list)
    blocks: list[tuple] = field(default_factory=list)
    areas: list[tuple] = field(default_factory=list)
    injections: list[tuple] = field(default_factory=list)
    deployed: list[tuple] = field(default_factory=list)

    def __post_init__(self) -> None:
        d = self.flex_data
        self.new: dict[str, set[str]] = {}
        self.old: dict[str, set[str]] = {}
        for p, period, new in d.dc_line_switched.select(pl.col("p", "d").cast(pl.Utf8), "new").iter_rows():
            (self.new if new else self.old).setdefault(period, set()).add(p)
        members = pl.DataFrame({"p": sorted({*d.dc_line_period["p"].cast(pl.Utf8).to_list(), *self.links})}, schema={"p": pl.Utf8})
        self.most = {(p, period): mw for p, period, mw in most_power(d, members).iter_rows()}
        self.big_m = {(p, period, t): mw for p, period, t, mw in d.p_dc_line_big_m.frame.select(pl.col("p", "d", "t").cast(pl.Utf8), "value").iter_rows()}

    @property
    def outages(self) -> set[str]:
        """The outages of lines and links with a switched line in their network."""
        return {o for _p, o, *_rest in self.lines}

    def new_lines(self, period: str, in_service: frozenset[str]) -> frozenset[str]:
        return in_service & self.new.get(period, set())

    def case(self, d: str, c: int, step: str, base: tuple[Line, ...], new: tuple[Line, ...], phi: np.ndarray) -> "_Case | None":
        """The switched lines of the case *c* of period *d* (*step*: one of its steps), with the lines of its *base* network, their transfer factors
        *phi*, and the *new* lines in service."""
        old = self.old.get(d, set()) & {name for name, *_rest in base}
        return _Case(self, d, c, step, base, new, old, phi) if new or old else None

    def set_fields(self) -> None:
        d = self.flex_data
        for name, rows, schema in (("n_1_switched", self.lines, _LINE), ("n_1_switched_factor", self.factors, _FACTOR),
                                   ("n_1_switched_pair", self.changes, _CHANGE), ("n_1_switched_block", self.blocks, _BLOCK), ("n_1_switched_area", self.areas, _AREA),
                                   ("n_1_switched_injection", self.injections, _INJECTION), ("n_1_switched_deployed", self.deployed, _DEPLOYED)):
            keys = [column for column, dtype in schema.items() if dtype not in (pl.Float64, pl.Boolean)]
            setattr(d, name, pl.DataFrame(rows, schema=schema, orient="row").sort(keys) if rows else None)


class _Case:
    """One network: its switched lines, and what each outage adds to the fields of *into*."""

    def __init__(self, into: SwitchedLines, d: str, c: int, step: str, base: tuple[Line, ...], new: tuple[Line, ...], old: set[str], phi: np.ndarray) -> None:
        self.into, self.d, self.c = into, d, c
        self.lines = (*base, *new)
        self.names = [name for name, *_rest in self.lines]
        self.row = {name: r for r, name in enumerate(self.names)}
        self.at = {n: i for i, n in enumerate(into.nodes)}
        self.susceptance = np.array([b for *_ends, b in self.lines])
        self.first, self.second = (np.array([self.at[line[side]] for line in self.lines], dtype=int) for side in (1, 2))
        self.is_new = np.arange(len(self.lines)) >= len(base)
        self.switched = np.array([r for r, name in enumerate(self.names) if name in old or r >= len(base)], dtype=int)
        self.phi = np.vstack([phi, transfer_factors(into.nodes, base, new)[len(base):]]) if new else phi
        self.between = self.phi[:, self.first] - self.phi[:, self.second]
        self.wanted = np.array([name in into.protected for name in self.names]) | np.isin(np.arange(len(self.lines)), self.switched)
        self.most = np.array([min(into.most[name, d], 2.0 * ANGLE_BOUND * b) for name, _s, _k, b in self.lines])
        self.big_m = np.array([into.big_m[self.names[r], d, step] for r in self.switched])
        # The parts that the lines join: with the new ones (network), and without them (area).
        self.network = network_of(into.nodes, [(s, k) for _p, s, k, _b in self.lines])
        self.area = network_of(into.nodes, [(s, k) for _p, s, k, _b in base])
        self._read_sure_lines(old, base)
        self.used: set[str] = set()         # the switched lines in the network of an outage
        self.done: dict[str, "np.ndarray | None"] = {}
        self.failing: dict[str, tuple["str | None", float]] = {}       # what each outage takes away: a line or None, and its share

    def _read_sure_lines(self, old: set[str], base: tuple[Line, ...]) -> None:
        """The lines that are always there (*sure*), and the reactance over them between the nodes of each line and link that they join."""
        self.sure = tuple(line for line in base if line[0] not in old)
        self.sure_part = network_of(self.into.nodes, [(s, k) for _p, s, k, _b in self.sure])
        self.sure_bridges = bridges([(p, s, k) for p, s, k, _b in self.sure])
        self.is_sure = np.array([name not in old and not new for name, new in zip(self.names, self.is_new)])
        pairs = sorted({(s, k) for _p, s, k, _b in self.lines} | set(self.into.links.values()))
        phi = transfer_factors(self.into.nodes, self.sure, tuple(("", a, b, 1.0) for a, b in pairs))[len(self.sure):]
        self.reactance = {(a, b): float(phi[r, self.at[a]] - phi[r, self.at[b]]) for r, (a, b) in enumerate(pairs)}

    def _reactance(self, ends: tuple[str, str], line: "int | None", share: float) -> float:
        """The most that the reactance between the nodes *ends* of an outage (the *share* of a *line*; None: a DC link) can be without what fails, whatever is
        built: 1 / (MW per radian).  More lines only lower it, so that over the sure lines and the circuits left of the line; where they do not
        join the nodes, the longest path (``_dc_network.angle_differences``, the length of a line = its reactance)."""
        a, b = ends
        left = 0.0 if line is None else (1.0 - share) * self.susceptance[line]
        if left > 0.0 or self._joined_by_sure_lines(ends, line):
            over = 1.0 / self.reactance[ends] if self.sure_part[a] == self.sure_part[b] else 0.0
            return 1.0 / (over - share * self.susceptance[line] if line is not None and self.is_sure[line] else over + left)
        others = {self.names[r]: (*self.lines[r][1:3], 1.0 / self.susceptance[r]) for r in self.switched if r != line}
        return angle_differences(list(self.into.nodes), {p: (s, k, 1.0 / b) for p, s, k, b in self.sure if line is None or p != self.names[line]},
                                 {**others, "": (a, b, 0.0)})[""]

    def _bounds(self, ends: tuple[str, str], line: "int | None", share: float, lost: float) -> tuple[np.ndarray, np.ndarray]:
        """``(most_flow, big_m)`` MW of the switched lines after an outage that moves at most *lost* MW between the nodes *ends*.

        They follow from the network, not from the ratings, since a flow above its rating is allowed at a price::

            most_flow[q] = the most that q can carry before + lost            a transfer changes the flow of no line by more than itself
            big_m[q]     = M[q] (p_dc_line_big_m) + b_q · lost · R            and no angle difference by more than its own reactance R times itself,
                                                                              whatever is built (:meth:`_reactance`)
        """
        return self.most[self.switched] + lost, self.big_m + self.susceptance[self.switched] * lost * self._reactance(ends, line, share)

    def outage(self, name: str, share: float, *, line: "str | None" = None, link: "str | None" = None) -> "np.ndarray | None":
        """Add the outage *name* of the *share* of a *line* or a DC *link*.  The result says of each line whether its row needs the unknowns of
        the outage (``n_1_switched_pair``); None when no switched line is in the network of the outage."""
        if name in self.done:
            return self.done[name]
        self.failing[name] = line, share
        k = None if line is None else self.row[line]
        ends, mw = (self.into.links[link], self.into.most[link, self.d]) if k is None else (self.lines[k][1:3], self.most[k])
        there = np.array([self.network[self.lines[r][1]] == self.network[ends[0]] and not (r == k and share == 1.0) for r in self.switched], dtype=bool)
        if not there.any():
            self.done[name] = None
            return None
        lost = share * mw
        q = self.switched[there]
        most_flow, big_m = (bound[there] for bound in self._bounds(ends, k, share, lost))

        # The share of the flow of what fails that moves to each line (a new line: that its angles would give it), and what is left on the line itself.
        rows = np.arange(len(self.lines))
        own, transfer = np.ones(len(rows)), self.between[:, q]
        if k is None:
            factor = share * (self.phi[:, self.at[ends[0]]] - self.phi[:, self.at[ends[1]]])
        elif self.is_new[k] and share < 1.0:
            # Its circuits left are one of the unknowns, Δu[k,o], which has all that moves; its angles move the share that is left of its flow.
            factor = np.where(rows == k, -share, 0.0)
        elif self.is_new[k]:
            factor = self.between[:, k]
        else:
            rest = 1.0 - share * self.between[k, k]
            factor = np.where(rows == k, 0.0, share * self.between[:, k] / rest)
            own[k] = (1.0 - share) / rest
            transfer = own[:, None] * transfer + factor[:, None] * self.between[k, q]
        itself = rows[:, None] == q
        flow = np.where(self.is_new[:, None], 0.0, transfer) - itself
        angle_own = np.where(rows == k, 1.0 - share, 1.0)
        angle = np.where(self.is_new[:, None], angle_own[:, None] * transfer, 0.0) + itself
        # Δu of a line that is there is at most what moves; of one that is not: 0 of a new line, b · the change of the angle difference of an old one.
        moved = np.where(self.is_new[q], lost, big_m - self.big_m[there])
        for of_change in (flow, angle):
            of_change[np.abs(of_change) * np.maximum(moved, 1.0) < _NOTHING] = 0.0
        factor = np.where(np.abs(factor) < ZERO, 0.0, factor)
        angle_factor, factor = np.where(self.is_new, factor, 0.0), np.where(self.is_new, 0.0, factor)

        into, d, c, names = self.into, self.d, self.c, self.names
        into.lines += [(names[r], name, d, c, own[r], factor[r], angle_own[r], angle_factor[r], most_flow[i], big_m[i], counted_in(moved[i]))
                       for i, r in enumerate(q)]
        self._add_factors(name, q, self.wanted, flow, angle)

        most = np.minimum(np.abs(factor) * mw + np.abs(flow) @ moved, lost)
        most[np.isin(rows, [*self.switched, *([] if k is None else [k])])] = np.inf
        depends = (flow != 0.0).any(axis=1)
        if (share == 1.0 or k is None) and not self._joined_by_sure_lines(ends, k):
            into.blocks.append((name, d, c))
        into.changes += [(names[r], name, d, c, float(most[r])) for r in np.flatnonzero(depends) if names[r] in into.protected]
        self.done[name] = depends
        return depends

    def _add_factors(self, name: str, q: np.ndarray, wanted: np.ndarray, flow: np.ndarray, angle: np.ndarray) -> None:
        """The rows of ``n_1_switched_factor`` of the *wanted* ``[line]`` after the outage *name*, from the factors ``[line, switched line]`` of the switched lines *q*."""
        self.used.update(self.names[r] for r in q)
        at, by = np.nonzero(wanted[:, None] & ((flow != 0.0) | (np.isin(np.arange(len(self.lines)), q)[:, None] & (angle != 0.0))))
        self.into.factors += [(self.names[r], name, self.names[q[i]], self.d, self.c, flow[r, i], angle[r, i]) for r, i in zip(at, by)]

    def _nodes_of(self, n: str) -> dict[str, float]:
        """The nodes of *n* with their shares: a split node has several."""
        return self.into.split_nodes.get(n) or {n: 1.0}

    def _injected_at(self, n: str) -> np.ndarray:
        """``[line]``: Φ of the node or split node *n*."""
        return sum(share * self.phi[:, self.at[k]] for k, share in self._nodes_of(n).items())

    def injection(self, name: str, u: str, sign: float, providers: "set[str]", side: "frozenset[str] | None" = None, line: "str | None" = None) -> None:
        """Add the outage *name* that takes power from the node *u*; reserve (*sign* −1: downward) or free capacity at the nodes *providers* replaces it (all of them can be split nodes).  *side*: the
        nodes that are joined to u after the outage of the *line* that splits the network; without one all that lines can join to u."""
        reach = side if side is not None else {n for n in self.into.nodes if self.network[n] == self.network[next(iter(self._nodes_of(u)))]}
        deploying = sorted(n for n in providers if self._nodes_of(n).keys() <= reach and n != u)
        inside = np.array([a in reach and b in reach and p != line for p, a, b, _b in self.lines], dtype=bool)
        q = self.switched[inside[self.switched]]
        if len(q) == 0 or not deploying:
            return
        itself = np.arange(len(self.lines))[:, None] == q
        transfer = self.between[:, q]
        flow = np.where(self.is_new[:, None], 0.0, transfer) - itself
        angle = np.where(self.is_new[:, None], transfer, 0.0) + itself
        for factor in (flow, angle):
            factor[np.abs(factor) < ZERO] = 0.0
        self._add_factors(name, q, self.wanted & inside, flow, angle)
        reactance, apart = self._largest_reactance(u, deploying, q, line)
        into, d, c = self.into, self.d, self.c
        into.injections += [(self.names[r], name, d, c, bool(self.is_new[r]), self.most[r], self.big_m[i], self.susceptance[r] * reactance, apart)
                            for i, r in enumerate(self.switched) if r in set(q.tolist())]
        shift = sign * (np.column_stack([self._injected_at(n) for n in deploying]) - self._injected_at(u)[:, None])
        for r in q:
            for i in np.flatnonzero(np.abs(shift[r]) >= ZERO):
                value = float(shift[r, i])
                into.deployed.append((self.names[r], name, deploying[i], d, c, 0.0 if self.is_new[r] else value, value if self.is_new[r] else 0.0))

    def _largest_reactance(self, u: str, nodes: list[str], q: np.ndarray, line: "str | None") -> tuple[float, bool]:
        """The most that the reactance between u and one of the *nodes* can be with any of the switched lines *q* (:meth:`_reactance`), and whether only these join one of the
        nodes to u.  Power from several nodes to u changes no angle difference by more than its sum times this, and so does power to or from a split node: it is a sum of
        transfers between its nodes and the others."""
        pairs = sorted({(a, b) for n in nodes for a in self._nodes_of(n) for b in self._nodes_of(u) if a != b})
        joined = [(a, b) for a, b in pairs if self.sure_part[a] == self.sure_part[b]]
        apart = [pair for pair in pairs if pair not in joined]
        most = 0.0
        if joined:
            phi = transfer_factors(self.into.nodes, self.sure, tuple(("", a, b, 1.0) for a, b in joined))[len(self.sure):]
            most = max(float(phi[r, self.at[a]] - phi[r, self.at[b]]) for r, (a, b) in enumerate(joined))
        if apart:
            lines = {self.names[r]: (*self.lines[r][1:3], 1.0 / self.susceptance[r]) for r in q}
            paths = angle_differences(list(self.into.nodes), {p: (s, k, 1.0 / b) for p, s, k, b in self.sure if p != line},
                                      {**lines, **{f"\0{a}\0{b}": (a, b, 0.0) for a, b in apart}})
            most = max(most, *(paths[f"\0{a}\0{b}"] for a, b in apart))
        return most, bool(apart)

    def _joined_by_sure_lines(self, ends: tuple[str, str], line: "int | None") -> bool:
        """Whether the nodes of what fails stay connected when the solve has none of the switched lines."""
        return self.sure_part[ends[0]] == self.sure_part[ends[1]] and (line is None or self.names[line] not in self.sure_bridges)

    def pairs_of_new_lines(self, lines: list[str], outages: list[str], alone: dict[str, str]) -> pl.DataFrame:
        """The rows of ``n_1_pair`` of the protected new *lines* after the *outages*: what they carry before, less Δu.  *alone*: ``{outage: the one line
        that it has a row of}``."""
        def left(p: str, o: str) -> float:
            line, share = self.failing[o]
            return 1.0 - share if line == p else 1.0

        rows = [(p, o, self.d, self.c, 1.0, 0.0, left(p, o)) for o in outages if self.done[o] is not None for p in lines
                if self.done[o][self.row[p]] and alone.get(o, p) == p]
        return pl.DataFrame(rows, schema=_PAIR, orient="row")

    def close(self) -> None:
        """After the last outage: the areas that the switched lines of the outages join."""
        crossing = [(p, s, k) for p, s, k, _b in self.lines if p in self.used and self.area[s] != self.area[k]]
        first = {}
        for area in sorted({self.area[n] for _p, s, k in crossing for n in (s, k)}):
            first.setdefault(self.network[area], area)      # its angles do not shift
        for p, s, k in crossing:
            self.into.areas += [(p, self.area[n], self.d, self.c, sign) for n, sign in ((s, 1.0), (k, -1.0)) if self.area[n] not in first.values()]


__all__ = ["SwitchedLines"]
