"""The N-1 security data of a solve: how the flow of each monitored line changes with each outage.

The lists of lines and outages come from the input derivation (``input/n_1_monitored``, ``input/n_1_outage``, ``input/n_1_injection``); the factors
(:mod:`._n_1_factors`) are those of the lines in service: a *case* c of a period is one set of lines and ``is_DC`` links in
service in some of its steps (lines: ``dc_line_period`` without ``dc_line_out``; links by the same rule), with one number n of circuits or
units of each that fails by one of them (``_line_capacity.units_in_service``, the number that the reserve requirement has too).  1 / n of the
line fails, and at n = 1 all of it, which can split the network; its susceptance is that of the whole line, whatever n is.  With
``large_failure_method`` *whole_flow* all n of them fail, and beside that the circuits left after the outage of one are checked.  What is not in
service is no outage.  A *new* line in whole units, which the solve may not build, is not in the network of the factors; what it and the lines that the solve can
take out of service change is in :mod:`._n_1_switched`.

**The outage of all circuits covers that of one** for every other line, so where a line has both, only the row of the line itself is made for the outage of one circuit.
With the share a of the line gone the flow of another line is f + λ(a) · f[o], and λ(a) = a · φ / (1 − a · φ[o,o]) goes from 0 to λ(1) without turning: the flow lies
between that before the outage, within the capacity, and that without the line, within the rating after an outage (at least the capacity) and the overload that is
paid for in that direction.  Of the line itself nothing is left when all of it fails, so what its other circuits then carry has a row.  The outage of one
circuit has all rows (it is not *covered*) where that of all has none, because it splits the network of the factors and a new line can join it again; and where a coarse step
of the line has other lines in service in a part of it, because the mean of the flows over the step does not lie between the two means then.

FlexData fields:

* ``n_1_case`` ``(d, t, c)``: the case of each step, numbered from 0 in each period.
* ``n_1_pair`` ``(p, o, d, c, own, factor, share)``: the flow of line p after outage o is ``own · f[p] + factor · f[o]`` with the
  flows f before it, and its limit ``share`` of the line's rating after an outage: ``own`` and ``share`` are 1 for another line,
  and for the circuits left of a line that lost one of them its μ and the share of circuits left.  Pairs without an effect
  (``own`` 1, ``factor`` 0) are left out: the rating after an outage is at least the capacity.
* ``n_1_outage_arc`` ``(o, p, source, sink, sign)``: the flow arcs of what fails; f[o] = Σ sign · flow, from the first node to the
  second (as a DC power-flow line), of an ``is_DC`` connection the power it delivers.
* ``n_1_injection`` ``(o, p, n, r, ud, g)``: the outages that take the flow of p at the node n away: units, storages and links that leave the
  network, and lines with a ``large_failure_ratio`` at n whose outage splits it.  Its loss is replaced by the reserve of (r, ud, g), so the flows
  after it depend on who deploys (``model/_n_1_injection.py``).
* ``n_1_split_node`` ``(p, side, u, n, share)``: the nodes n and shares of a unit p whose ``fixed_flow_share`` splits its outputs, or its inputs (*side*), over several nodes of
  one network.  It fails and replaces others in these shares: as a unit at one node, the *split node* u, whose Φ is Σ_n share · Φ[n].  u is a node of ``n_1_injection``,
  ``n_1_side`` (where all of its nodes are), ``n_1_area`` (where its nodes are one part of the network, in every step where it matters: :func:`_refuse_parted_nodes`) and ``n_1_transfer``.
* ``n_1_side`` ``(o, n, d, c)``: of each line (or link inside the network) p of ``n_1_injection`` the cases in which its outage splits the
  network, with the nodes n of the part that the node of the outage is then in.  In the other cases o is no outage.
* ``n_1_side_open`` ``(o, n, d, c)``: the nodes n beyond that part that new lines may join to it, but to the other side as well: it is not known on which side
  they are.  None without any.
* ``n_1_injection_line`` ``(o, p)``: the monitored lines p of these outages.
* ``n_1_area`` ``(n, d, c, area, base)``: the connected part of the network that each node is in before an outage, with every line that the solve may
  have (*area*, a number) and without the new ones (*base*, its first node); without a line in service each is one of its own.
* ``n_1_transfer`` ``(p, n, d, c, value)``: Φ, the share of a power injected at node n that flows on the monitored line p (0 where it has no row), of the
  network without the new lines; only a difference of two nodes of one *base* means something.
* ``n_1_line_group`` ``(p, g)``: the group of each monitored line, whose penalty it has.
* ``n_1_unchecked`` ``(p, d, c)``: only in the data of the network that a solution built (:func:`apply_built_network`): the lines, and the links inside,
  of a network with a line built in part, for which nothing is known.  A reader never takes a missing pair for one without an effect before it has looked here.
* ``n_1_unaffected`` ``(p, d, c, o)``: the first outage by name that leaves the flow of the monitored line p as it was, of a line
  that has one.  No row needs it; the largest loading after an outage does (``engine/output/_n_1_report.py``).
* ``n_1_split`` ``(o, p, source, sink, sign, share, d, c)``: the outages that split the network, with the flow arcs of what fails (as
  ``n_1_outage_arc``) and the share of their flow that the outage takes.  They have no pair: no factor gives the flows after them.
  With a ratio they are in ``n_1_injection`` too, under the name of the requirement, once for each side that has one.
* ``n_1_outage`` ``(o, p, kind)``: what fails in each outage of the fields above, and how (``input_derivation._n_1_security.KINDS``).  Nothing reads
  them from the name o.
* ``p_post_outage_rating_ratio`` and ``pdGroup_penalty_n_1_overload``, read from the database *source*.

The name of an outage o is the name of what fails, or ``name_of_all`` of ``input/n_1_outage`` when all of several circuits in service of a line (all units of an
``is_DC`` connection) fail together; those of ``n_1_injection`` have the names of ``input/n_1_injection``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import polars as pl

from flextool import run_warnings
from flextool.engine.input._axis_enums import keys_utf8, utf8_select
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _reserve
from flextool.engine.preprocess._line_graph import bridges, network_of
from flextool.engine.preprocess._provider_io import _provider_get
from flextool.engine.preprocess.flex_data._coarse import _dc_arcs_utf8, _frame_values
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.flex_data._dc_network import lines_in_service, steps_out
from flextool.engine.preprocess.flex_data._line_capacity import ONE_UNIT, can_be_gone, fewest_units, former_count, in_network, line_capacity, units_in_service
from flextool.engine.preprocess.flex_data._n_1_factors import ZERO, outage_factors, transfer_factors
from flextool.engine.preprocess.flex_data._n_1_switched import SwitchedLines
from flextool.engine.preprocess.flex_data._node_power import susceptances
from flextool.engine.preprocess.params._direct._common import _filter_param_by_periods
from flextool.engine.preprocess.params._direct._groups import pdGroup_penalty_n_1_overload_from_source
from flextool.engine.preprocess.params._direct._process import p_post_outage_rating_ratio_from_source
from flextool.input_derivation._n_1_security import ALL_CIRCUITS, CIRCUIT, LINE, LINK, LINK_ALL_UNITS, LINK_UNIT

_PDT = ["p", "d", "t"]
_UNAFFECTED = {"p": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "o": pl.Utf8}
_SPLIT = {"o": pl.Utf8, "p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8, "sign": pl.Float64, "share": pl.Float64, "d": pl.Utf8, "c": pl.Int64}
_SIDE = {"o": pl.Utf8, "n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64}
_AREA = {"n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "area": pl.Int64, "base": pl.Utf8}
_TRANSFER = {"p": pl.Utf8, "n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "value": pl.Float64}
_IN_SERVICE = {"p": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "units": pl.Float64, "whole": pl.Boolean, "covered": pl.Boolean}
_OUTAGE = {"o": pl.Utf8, "p": pl.Utf8, "kind": pl.Utf8}
_SPLIT_NODE = {**dict.fromkeys(("p", "side", "u", "n"), pl.Utf8), "share": pl.Float64}
_UNCHECKED = {"p": pl.Utf8, "d": pl.Utf8, "c": pl.Int64}
_PAIR = {"p": pl.Utf8, "o": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "own": pl.Float64, "factor": pl.Float64, "share": pl.Float64}


@dataclass(frozen=True)
class _Topology:
    """The network of one set of lines in service."""

    lines: tuple[tuple[str, str, str, float], ...]      # (name, first node, second node, susceptance), by name
    phi: np.ndarray                                     # Φ[line, node]
    between: np.ndarray                                 # φ[line, line]
    whole: tuple[np.ndarray, np.ndarray, np.ndarray]    # of the outage of each line as a whole: the share that fails, λ and μ
    splitting: set[str]                                 # the lines whose outage splits it
    network: dict[str, str]                             # {node: the first node of its connected part}


def apply_former_count(flex_data: FlexData, provider, source) -> None:
    """Set ``p_connection_former_count`` of the lines and links that fail by one circuit, in the N-1 outages or for a large-failure reserve."""
    outages = _provider_get(provider, "input/n_1_outage")
    members = [] if outages is None else outages.filter(pl.col("kind").is_in([CIRCUIT, LINK_UNIT]))["process"].to_list()
    failing = flex_data.process_reserve_failure_method
    if failing is not None:
        others = _frame_values(flex_data.process_unit, "p") | _frame_values(flex_data.storage_internal_entity, "e")
        members += [p for p in failing["p"].cast(pl.Utf8).to_list() if p not in others]
    if members:
        flex_data.p_connection_former_count = former_count(flex_data, provider, source, set(members))


def _units(flex_data: FlexData, by_unit: pl.DataFrame, links: set[str]) -> tuple[dict[tuple[str, str], dict[str, float]], dict[tuple[str, str], set[str]]]:
    """Of *by_unit* ``(process)``, those that fail by one unit: ``{(period, time): {line or link: number of units in service}}`` where more than one is
    (``_line_capacity.units_in_service``), and ``{(period, time): the lines whose outage as a whole counts beside that of one circuit}``.

    What this solve decides on in whole units has the fewest units that it can leave (``fewest_units``), because the flow after an outage would not be linear in a number
    that the solve decides.  Of one of the *links* that is 1 at least (without any there is no outage).  Of a line it is the fewest, more than one, of which more than one is in
    service (:func:`_fewest_in_service`), for the circuits that are left of it when the solve keeps so many; for every smaller number the outage is that of the whole line.

    The fewest covers every larger number k: with the share s = 1 / (k · availability) lost, the circuits left carry (1 − s) / (1 − s · φ) of the flow f before, on the
    part 1 − s of the rating, so the row is f / (1 − s · φ) ≤ the rating of the whole line, and with 0 ≤ φ < 1 the left side grows with s."""
    units = units_in_service(flex_data, by_unit.select(p="process").unique())
    if units is None:
        return {}, {}
    cells = units.select(*_PDT, "built", "available", "value").collect().sort("d", "t", "p")
    whole: dict[tuple[str, str], set[str]] = {}
    fewest = fewest_units(flex_data, set(by_unit["process"].to_list()))
    if fewest is not None:
        cells = cells.join(fewest, on=["p", "d"], how="left", maintain_order="left").with_columns(link=pl.col("p").is_in(sorted(links)))
        decided = cells.filter(pl.col("left").is_not_null()).select("built", "left", "available", "link").unique()
        counted = pl.DataFrame([(*row, *_fewest_in_service(*row)) for row in decided.iter_rows()], orient="row",
                               schema={**decided.schema, "__value": pl.Float64, "__whole": pl.Boolean})
        cells = (cells.join(counted, on=["built", "left", "available", "link"], how="left", maintain_order="left")
                 .with_columns(value=pl.coalesce("__value", "value")))
        for p, d, t in cells.filter("__whole").select(_PDT).iter_rows():
            whole.setdefault((d, t), set()).add(p)
    out: dict[tuple[str, str], dict[str, float]] = {}
    for p, d, t, n in cells.filter(pl.col("value") > ONE_UNIT).select(*_PDT, "value").iter_rows():
        out.setdefault((d, t), {})[p] = n
    return out, whole


def _fewest_in_service(built: float, left: float, available: float, link: bool) -> tuple[float, bool]:
    """Of the *built* units of which the solve can leave *left*: the fewest in service that count for the outage of one of them (:func:`_units`; one or less: that
    is the outage of the whole), and whether the outage of a line as a whole counts beside it.  What the solve can keep is *built* less whole units, or whole units."""
    if link:
        return min(max(left, 1.0), built) * min(available, 1.0), False
    if available <= 0.0:
        return 0.0, False
    available = min(available, 1.0)         # each circuit can carry more, there are no more of them

    def fewest(least: float) -> float:
        """The fewest units, *least* or more, that the solve can keep; all of them where that is more."""
        return min(built, *(part + math.ceil(least - part - 1e-9) for part in (0.0, built % 1.0)))

    one = left if left >= 1e-9 else fewest(1e-6)
    return fewest(max(left, 1.0 / available + 1e-6)) * available, one * available <= ONE_UNIT


def _cases(flex_data: FlexData, links: set[str], units: dict[tuple[str, str], dict[str, float]], whole: dict[tuple[str, str], set[str]]
           ) -> tuple[pl.DataFrame, list[tuple[str, int, frozenset[str], tuple[tuple[str, float], ...]]], frozenset[tuple[str, str, int]]]:
    """``n_1_case``, ``(period, case, lines and links in service, those of more than one unit with their number)`` of every case, and the lines ``(p, period, case)``
    whose outage as a whole counts beside that of one circuit; *units* and *whole*: :func:`_units`."""
    link_period = line_capacity(flex_data, pl.DataFrame({"p": sorted(links)}, schema={"p": pl.Utf8})).filter(in_network())
    there = pl.concat([frame.select(pl.col("p", "d").cast(pl.Utf8)) for frame in (flex_data.dc_line_period, link_period)])
    number: dict[tuple[str, frozenset[str], tuple[tuple[str, float], ...], frozenset[str]], int] = {}
    count: dict[str, int] = {}
    rows = []
    for (d, t), in_service in lines_in_service(flex_data, there, [flex_data.dc_line_out, steps_out(flex_data, link_period)]).items():
        key = (d, in_service, tuple((p, n) for p, n in units.get((d, t), {}).items() if p in in_service),
               in_service & whole.get((d, t), set()))
        if key not in number:
            number[key] = count.setdefault(d, 0)
            count[d] += 1
        rows.append((d, t, number[key]))
    return (pl.DataFrame(rows, schema={"d": pl.Utf8, "t": pl.Utf8, "c": pl.Int64}, orient="row"),
            [(d, c, in_service, several) for (d, in_service, several, _whole), c in sorted(number.items(), key=lambda x: (x[0][0], x[1]))],
            frozenset((p, d, c) for (d, _in_service, _several, of_case), c in number.items() for p in of_case))


def _note_unlisted(flex_data: FlexData, unlisted: pl.DataFrame, splits: dict[str, set[tuple[str, int]]], steps: pl.DataFrame) -> None:
    """Name the lines *unlisted* (``input/n_1_unlisted``) whose outage splits the network in some step: *splits*, the cases ``(d, c)`` in which
    no other line joins their ends.  A line that fails by one circuit splits it only with one in service."""
    units, whole = _units(flex_data, unlisted.filter("by_circuit"), set())
    names = [p for p, cases in sorted(splits.items()) if any((d, c) in cases and (p not in units.get((d, t), {}) or p in whole.get((d, t), ())) for d, t, c in steps.iter_rows())]
    if names:
        run_warnings.note("W-0412", names, per_run=True)


def _link_arcs(flex_data: FlexData, links: set[str], nodes: set[str]) -> pl.DataFrame:
    """``(p, source, sink, sign)`` of the *links* between *nodes*: + from the first node by name to the second."""
    arcs = utf8_select(flex_data.process_source_sink, ("p", "source", "sink"))
    return (arcs.filter(pl.col("p").is_in(sorted(links)) & pl.col("source").is_in(sorted(nodes))
                        & pl.col("sink").is_in(sorted(nodes)))
            .with_columns(sign=pl.when(pl.col("source") < pl.col("sink")).then(1.0).otherwise(-1.0))
            .unique().sort("p", "source", "sink"))


class _Network:
    """The lines and links of a solve, with the factors of each set of lines in service."""

    def __init__(self, flex_data: FlexData, outages: pl.DataFrame) -> None:
        arcs = _dc_arcs_utf8(flex_data)
        if arcs is None:            # no line at all: each node is a network of its own
            arcs = pl.DataFrame(schema=dict.fromkeys(("p", "source", "sink"), pl.Utf8))
        self.nodes = tuple(sorted(_frame_values(flex_data.node_dc_power_flow, "n")))
        self.at = {n: i for i, n in enumerate(self.nodes)}
        #: ``{split node: {node: share}}`` (``n_1_split_node``).
        self.split_nodes: dict[str, dict[str, float]] = {}
        if flex_data.n_1_split_node is not None:
            for u, n, share in flex_data.n_1_split_node.select("u", "n", "share").unique(["u", "n"], keep="first", maintain_order=True).iter_rows():
                self.split_nodes.setdefault(u, {})[n] = share
        self.links = set(outages.filter(pl.col("kind").is_in([LINK, LINK_UNIT, LINK_ALL_UNITS]))["process"].to_list())
        link_arcs = _link_arcs(flex_data, self.links, set(self.nodes))
        self.link_ends = {p: (min(s, k), max(s, k)) for p, s, k in link_arcs.select("p", "source", "sink").iter_rows()}
        susceptance = susceptances(flex_data) if arcs.height > 0 else {}
        self.lines = {p: (p, s, k, susceptance[p]) for p, s, k in arcs.sort("p").select("p", "source", "sink").iter_rows()}
        #: ``(p, source, sink, sign)`` of every line and link.
        self.arcs = pl.concat([arcs.select("p", "source", "sink", sign=pl.lit(1.0)), link_arcs])
        self.failing_arcs: dict[str, list[tuple]] = {}
        for p, *arc in self.arcs.iter_rows():
            self.failing_arcs.setdefault(p, []).append(tuple(arc))
        self.topology = lru_cache(maxsize=64)(self._topology)
        self.of_one_circuit = lru_cache(maxsize=64)(self._of_one_circuit)

    def weights(self, split_node: str) -> np.ndarray:
        """``[node]``: the shares of the *split_node*."""
        out = np.zeros(len(self.nodes))
        for n, share in self.split_nodes[split_node].items():
            out[self.at[n]] = share
        return out

    def in_order(self, names) -> tuple[tuple[str, str, str, float], ...]:
        return tuple(self.lines[p] for p in sorted(names) if p in self.lines)

    def _topology(self, in_service: frozenset[str]) -> _Topology:
        """The network of the lines *in_service*, whatever number of circuits they have."""
        lines = self.in_order(in_service)
        phi = transfer_factors(self.nodes, lines)
        between = phi[:, [self.at[s] for _p, s, _k, _b in lines]] - phi[:, [self.at[k] for _p, _s, k, _b in lines]]
        whole = np.ones(len(lines))
        return _Topology(lines, phi, between, (whole, *outage_factors(between, whole)), bridges([(p, s, k) for p, s, k, _b in lines]),
                         network_of(self.nodes, [(s, k) for _p, s, k, _b in lines]))

    def _of_one_circuit(self, in_service: frozenset[str], several: tuple[tuple[str, float], ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The share that fails of each line with one circuit, and the factors of it."""
        net, units = self.topology(in_service), dict(several)
        share = np.array([1.0 / units.get(name, 1.0) for name, *_rest in net.lines])
        return (share, *outage_factors(net.between, share))


@dataclass
class _Outages:
    """What the outages of lines and links do in every case (:func:`_outages_of`)."""

    pairs: pl.DataFrame
    unaffected: pl.DataFrame
    #: The outages that split the network, for ``n_1_split``, and as ``(group, line or link, outage, period, case)``.
    split_rows: list[tuple]
    splits: list[tuple[str, str, str, str, int]]
    #: ``{outage: (line or link, kind)}``.
    what: dict[str, tuple[str, str]]
    #: ``(line, period, case)``: of the outage of one of its circuits only its own row is there (*covered*, module docstring).
    covered: set[tuple[str, str, int]]
    #: ``{(period, case): the switched lines}`` of the cases that have any.
    blocks: dict[tuple[str, int], object]


def _mixed_steps(flex_data: FlexData, cases: list, steps: pl.DataFrame, links: set[str]) -> set[tuple[str, str, int]]:
    """``(p, d, c)``: the coarse lines p with a coarse step that has the case c and another one with other lines in service (*steps*: ``n_1_case``)."""
    coarse = getattr(flex_data, "process_coarse_step", None)
    if coarse is None or coarse.height == 0:
        return set()
    number: dict[frozenset[str], int] = {}
    networks = pl.DataFrame([(d, c, number.setdefault(there - links, len(number))) for d, c, there, _several in cases],
                            schema={"d": pl.Utf8, "c": pl.Int64, "network": pl.Int64}, orient="row")
    of_step = utf8_select(coarse, ("p", "d", "b_first", "t")).join(steps, on=["d", "t"]).join(networks, on=["d", "c"])
    mixed = of_step.filter(pl.col("network").n_unique().over("p", "d", "b_first") > 1)
    return set(mixed.select("p", "d", "c").unique().iter_rows())


def _listed(listed: pl.DataFrame, d: str, c: int, whole: frozenset[tuple[str, str, int]]) -> list[tuple[str, str]]:
    """``(process, kind)`` of the outages *listed*, and that of all circuits of the lines *whole* (:func:`_cases`) in the case *c* of period *d*."""
    rows = listed.select("process", "kind").rows()
    there = set(rows)
    return [row for p, kind in rows for row in ((p, kind), (p, ALL_CIRCUITS))
            if row == (p, kind) or (kind == CIRCUIT and (p, d, c) in whole and row not in there)]


def _outages_of(net: _Network, monitored: pl.DataFrame, outages: pl.DataFrame, cases: list, whole: frozenset[tuple[str, str, int]],
                switched: "SwitchedLines | None" = None, steps: "dict[tuple[str, int], str] | None" = None, *,
                mixed: "set[tuple[str, str, int]]" = frozenset(), covered: "set[tuple[str, str, int]] | None" = None, every: bool = False) -> _Outages:
    """The outages *outages* (``input/n_1_outage``), and those of the lines *whole*, in the *cases* of :func:`_cases`, for the lines
    *monitored* ``(group, process)``.  *switched* gets what depends on the lines that the solve decides in whole units (*steps*: a step of each case).  *mixed*:
    :func:`_mixed_steps`; *covered*: ``_Outages.covered`` of the model, for the network that a solution built, so that it has the same outages.  *every*: the
    pairs without an effect are in ``pairs`` too, so that one that is missing there is one that nothing was found out about."""
    pairs, split_rows, splits, what_fails, own_row = [], [], [], {}, set()
    name_of_all = dict(outages.select("process", "name_of_all").iter_rows())
    blocks = {}
    unaffected: dict[tuple[str, str, int], str] = {}
    for d, c, in_service, several in cases:
        new = frozenset() if switched is None else switched.new_lines(d, in_service)
        base = in_service - new
        of_base, units = net.topology(base), dict(several)
        lines, phi, splitting, network = of_base.lines, of_base.phi, of_base.splitting, of_base.network
        row = {name: r for r, (name, *_rest) in enumerate(lines)}
        failing_share = {CIRCUIT: net.of_one_circuit(base, several), LINE: of_base.whole}
        one_circuit = failing_share[CIRCUIT][0]
        block = None if switched is None else switched.case(d, c, steps[d, c], lines, net.in_order(new), phi)

        def only_itself(p: str) -> bool:
            """The outage of all circuits of p covers that of one (module docstring)."""
            if covered is not None:
                return (p, d, c) in covered
            splits_it = network[net.lines[p][1]] != network[net.lines[p][2]] if p in new else p in splitting
            return not splits_it and (p, d, c) not in mixed

        def split_by(group: str, p: str, outage: str, share: float) -> None:
            """The *outage* of the *share* of p splits the network in this case."""
            if p not in net.failing_arcs:
                raise ValueError(f"N-1 security: no flow of {p}, whose outage splits the network")
            split_rows.extend((outage, p, *arc, share, d, c) for arc in net.failing_arcs[p])
            splits.append((group, p, outage, d, c))

        for (group,), listed in outages.group_by("group", maintain_order=True):
            of_group = monitored.filter(pl.col("group") == group)["process"].to_list()
            protected = [row[p] for p in of_group if p in row]
            names, columns, depends = [], [], []    # one (own, factor, share) of the protected lines per outage, and whether a switched line changes it
            ones = np.ones(len(protected))

            def add(outage: str, column: tuple, share: float, **what) -> None:
                names.append(outage)
                columns.append(column)
                depends.append(None if block is None else block.outage(outage, share, **what))

            of_outages = _listed(listed, d, c, whole)
            fail_whole = {p for p, kind in of_outages if kind == ALL_CIRCUITS}
            alone: dict[str, str] = {}      # the outages of one circuit that are covered for every line but the one that fails: {outage: line}
            for p, kind in of_outages:
                outage = name_of_all[p] if kind in (ALL_CIRCUITS, LINK_ALL_UNITS) else p
                if p not in in_service:                         # nothing fails
                    continue
                if kind == CIRCUIT and p in units and p in fail_whole and only_itself(p):
                    own_row.add((p, d, c))
                    if p not in of_group:
                        continue                                # not protected: nothing to check
                    alone[outage] = p
                if kind in (LINK, LINK_UNIT, LINK_ALL_UNITS):
                    n = units.get(p, 1.0) if kind == LINK_UNIT else 1.0
                    what_fails[outage] = p, kind
                    ends = net.link_ends.get(p)
                    if ends is None or network[ends[0]] != network[ends[1]]:
                        split_by(group, p, outage, 1.0 / n)
                        continue
                    # The power is no longer taken at the first node and no longer delivered at the second.
                    add(outage, (ones, (phi[protected, net.at[ends[0]]] - phi[protected, net.at[ends[1]]]) / n, ones), 1.0 / n, link=p)
                    continue
                if p in new:                                    # beside the network of the factors
                    if kind == ALL_CIRCUITS and p not in units:
                        continue
                    what_fails[outage] = p, kind
                    _p, first, second, _b = net.lines[p]
                    if kind == CIRCUIT and p in units:          # the circuits left are an unknown of the outage, and all that changes the other flows
                        add(outage, (ones, 0.0 * ones, ones), 1.0 / units[p], line=p)
                    elif network[first] != network[second]:
                        split_by(group, p, outage, 1.0)
                    else:
                        add(outage, (ones, phi[protected, net.at[first]] - phi[protected, net.at[second]], ones), 1.0, line=p)
                    continue
                k = row[p]
                share, factor, left = failing_share[CIRCUIT if kind == CIRCUIT else LINE]
                if kind == ALL_CIRCUITS and one_circuit[k] == 1.0:
                    continue                                    # one circuit: the outage of the line is there already
                what_fails[outage] = p, kind
                if share[k] == 1.0 and p in splitting:
                    split_by(group, p, outage, 1.0)
                    continue
                itself = np.array(protected) == k
                add(outage, (np.where(itself, left[k], 1.0), factor[protected, k], np.where(itself, 1.0 - share[k], 1.0)), float(share[k]), line=p)
            for i, outage in enumerate(names):
                if outage in alone:                             # a line with the share 0 has neither a pair nor an outage without an effect
                    own, factor, left = columns[i]
                    columns[i] = own, factor, np.where([lines[r][0] == alone[outage] for r in protected], left, 0.0)
            if names:
                also = None if block is None else np.column_stack([np.zeros(len(protected), dtype=bool) if x is None else x[protected] for x in depends])
                with_effect, without = _pairs([lines[r][0] for r in protected], names, d, c, columns, also, every)
                pairs.append(with_effect)
                for p, o in without:
                    unaffected[p, d, c] = min(o, unaffected.get((p, d, c), o))
            if block is not None:
                pairs.append(block.pairs_of_new_lines([p for p in of_group if p in new], names, alone))
        if block is not None:
            blocks[d, c] = block
    return _Outages(pl.concat(pairs or [pl.DataFrame(schema=_PAIR)]).unique(subset=["p", "o", "d", "c"], maintain_order=True),
                    pl.DataFrame([(*at, o) for at, o in sorted(unaffected.items())], schema=_UNAFFECTED, orient="row"), split_rows, splits, what_fails, own_row, blocks)


def _outage_frame(what: dict[str, tuple[str, str]]) -> pl.DataFrame:
    """``n_1_outage`` of ``{outage: (what fails, kind)}``."""
    return pl.DataFrame([(o, p, kind) for o, (p, kind) in sorted(what.items())], schema=_OUTAGE, orient="row")


def _set_factors(flex_data: FlexData, net: _Network, found: _Outages, others: "set[str]" = frozenset()) -> None:
    """The fields that the outages of lines and links have in a network: n_1_pair, n_1_outage_arc (of the outages *others* too), n_1_unaffected and
    n_1_split; None without rows."""
    flex_data.n_1_unaffected = found.unaffected if found.unaffected.height > 0 else None
    flex_data.n_1_split = pl.DataFrame(sorted(set(found.split_rows)), schema=_SPLIT, orient="row") if found.split_rows else None
    flex_data.n_1_pair = flex_data.n_1_outage_arc = None
    if found.pairs.height > 0:
        flex_data.n_1_pair = found.pairs.sort("p", "o", "d", "c")
    outages = others | set(found.pairs["o"].to_list())
    if not outages:
        return
    failing = pl.DataFrame([(o, found.what[o][0]) for o in sorted(outages)], schema={"o": pl.Utf8, "p": pl.Utf8}, orient="row")
    flex_data.n_1_outage_arc = (failing.join(net.arcs, on="p", how="inner")
                                .select("o", "p", "source", "sink", "sign").sort("o", "source", "sink"))


def apply_n_1_security(flex_data: FlexData, provider, source) -> None:
    """Set the N-1 fields (module docstring) after :func:`._dc_network.apply_switched_lines`, :func:`apply_former_count` and
    :func:`._free_capacity.apply_free_capacity`; nothing without a group with ``transfer_method`` *dc_power_flow_n_1*."""
    monitored = _provider_get(provider, "input/n_1_monitored")
    outages = _provider_get(provider, "input/n_1_outage")
    if monitored is None or outages is None or flex_data.dc_line_period is None:
        return
    flex_data.n_1_split_node = _split_nodes(flex_data, provider)
    net = _Network(flex_data, outages)
    injections = _injections(flex_data, provider)
    unlisted = _provider_get(provider, "input/n_1_unlisted")
    units, whole = _units(flex_data, outages.filter(pl.col("kind").is_in([CIRCUIT, LINK_UNIT])), net.links)
    steps, cases, whole = _cases(flex_data, net.links, units, whole)
    switched = None
    if flex_data.dc_line_switched is not None:
        switched = SwitchedLines(flex_data, net.nodes, frozenset(monitored["process"].to_list()), net.link_ends, net.split_nodes)
    found = _outages_of(net, monitored, outages, cases, whole, switched, {(d, c): t for d, t, c in steps.reverse().iter_rows()},
                        mixed=_mixed_steps(flex_data, cases, steps, net.links))
    what_fails = {o: (p, kind) for o, p, kind in injections.filter(~pl.col("splits")).select("outage", "process", "kind").iter_rows()} | found.what

    # A splitting line or link with a ratio is an outage for each side that has one.
    after_split = {o: (p, kind) for o, p, kind in injections.filter("splits").select("outage", "process", "kind").iter_rows()}
    replaced: dict[tuple[str, str], list[tuple[str, str]]] = {}         # {(group, line): [(outage, its node)]}
    for group, p, outage, n in injections.filter("splits").select("group", "process", "outage", "node").iter_rows():
        replaced.setdefault((group, p), []).append((outage, n))
    in_case = {(d, c): in_service for d, c, in_service, _several in cases}
    base = {(d, c): in_service - (frozenset() if switched is None else switched.new_lines(d, in_service)) for (d, c), in_service in in_case.items()}
    if split := {p for group, p, *_rest in found.splits if (group, p) not in replaced}:
        run_warnings.note("W-0410", sorted(split), per_run=True)
    sides = _sides(net, [(p, d, c, replaced[group, p]) for group, p, _outage, d, c in found.splits if (group, p) in replaced], base, in_case)
    what_fails |= {o: after_split[o] for o, _d, _c in sides}
    if unlisted is not None:
        splits_unlisted: dict[str, set[tuple[str, int]]] = {}
        for at in base:
            for p in set(unlisted["process"].to_list()) & net.topology(base[at]).splitting:
                splits_unlisted.setdefault(p, set()).add(at)
        if splits_unlisted:
            _note_unlisted(flex_data, unlisted, splits_unlisted, steps)
    if not what_fails:
        return
    flex_data.n_1_case = steps
    flex_data.n_1_outage = _outage_frame(what_fails)
    flex_data.p_post_outage_rating_ratio = _filter_param_by_periods(
        p_post_outage_rating_ratio_from_source(source, period_filter=flex_data.dt), flex_data.dt)
    _set_factors(flex_data, net, found, set() if switched is None else switched.outages)
    injections = injections.filter(~pl.col("splits") | pl.col("outage").is_in(sorted({o for o, _d, _c in sides})))
    if net.split_nodes and injections.height > 0:
        _refuse_parted_nodes(flex_data, net, injections, base, in_case, steps)
    if switched is not None:
        _add_injections(flex_data, found.blocks, injections, sides)
        switched.set_fields()
        flex_data.n_1_in_service = pl.DataFrame([(p, d, c, dict(several).get(p, 1.0), (p, d, c) in whole, (p, d, c) in found.covered) for d, c, there, several in cases for p in sorted(there)],
                                                schema=_IN_SERVICE, orient="row")
        flex_data.n_1_listed_line = monitored.select(g="group", p="process")
        flex_data.n_1_listed_outage = outages.select(pl.col("group").alias("g"), pl.col("process").alias("p"), "kind", "name_of_all")
    if injections.height > 0:
        flex_data.n_1_injection = injections.select("outage", "process", "node", "reserve", "updown", "reserve_group").unique().sort("outage").rename(
            {"outage": "o", "process": "p", "node": "n", "reserve": "r", "updown": "ud", "reserve_group": "g"})
        flex_data.n_1_injection_line = (injections.select("group", pl.col("outage").alias("o")).join(monitored, on="group")
                                        .select("o", pl.col("process").alias("p")).unique().sort("o", "p"))
        _set_transfers(flex_data, net, base, in_case)
    _set_sides(flex_data, net, sides)
    # With lines that the solve decides, all of them: the network that it builds can have an outage that this one does not.
    protected = pl.concat([found.pairs.select("p") if switched is None else monitored.select(p="process"), *([flex_data.n_1_injection_line.select("p")] if injections.height > 0 else [])]).unique()
    if protected.height == 0 and injections.height == 0:
        return
    flex_data.n_1_line_group = (monitored.select(pl.col("process").alias("p"), pl.col("group").alias("g"))
                                .join(protected, on="p", how="semi")
                                .unique(subset=["p"], keep="first", maintain_order=True).sort("p"))
    flex_data.pdGroup_penalty_n_1_overload = _filter_param_by_periods(
        pdGroup_penalty_n_1_overload_from_source(source, period_filter=flex_data.dt), flex_data.dt)


def apply_built_network(flex_data: FlexData, unbuilt: pl.DataFrame, in_part: pl.DataFrame) -> None:
    """Give a copy of the data the factors of the network without the lines *unbuilt* ``(p, d)``: that of a solution, in which no line is switched any
    more.  Its cases keep their numbers, what an outage of circuits or poles takes away is what the solve counted, and ``n_1_pair`` has every pair that was looked at.

    The outages that reserve replaces have the sides, the areas and the factors of that network too; a line that no longer splits it, because a new one is there, is none of
    them, and those in a network with a line built in part have a node without an area.

    A network with a line built *in part* ``(p, d)`` has no flows after an outage.  Its lines and the links inside it are left out, and ``n_1_unchecked`` has them:
    a reader that finds no pair of them knows that nothing was checked."""
    listed, lines = (keys_utf8(frame.select("g", "p", *others)).rename({"g": "group", "p": "process"}) for frame, others in (
        (flex_data.n_1_listed_outage, ("kind", "name_of_all")), (flex_data.n_1_listed_line, ())))
    there = flex_data.n_1_in_service.with_columns(pl.col("p", "d").cast(pl.Utf8)).join(unbuilt, on=["p", "d"], how="anti", maintain_order="left")
    net = _Network(flex_data, listed)
    broken = set(in_part.select("p", "d").iter_rows())
    cases, unchecked, unknown = [], [], {}
    # Every case, also one of which no line and no link is left: each node is then a part of its own.
    of_case = there.partition_by("d", "c", as_dict=True)
    for d, c in keys_utf8(flex_data.n_1_case.select("d", "c"), ["d"]).unique(maintain_order=True).iter_rows():
        rows = of_case.get((d, c), there.clear())
        in_service = set(rows["p"].to_list())
        network = network_of(net.nodes, [(s, k) for _p, s, k, _b in net.in_order(in_service)])
        without_flows = {network[net.lines[p][1]] for p in in_service if (p, d) in broken}
        ends = {p: net.lines[p][1:3] if p in net.lines else net.link_ends.get(p) for p in in_service}
        left_out = {p for p, at in ends.items() if at is not None and network[at[0]] == network[at[1]] and network[at[0]] in without_flows}
        unchecked += [(p, d, c) for p in sorted(left_out)]
        unknown[d, c] = {n for n in net.nodes if network[n] in without_flows}
        cases.append((d, c, frozenset(in_service - left_out), tuple((p, n) for p, n in rows.select("p", "units").iter_rows() if n > ONE_UNIT)))
    whole = frozenset(there.filter("whole").select("p", "d", "c").iter_rows())
    found = _outages_of(net, lines, listed, cases, whole, covered=set(there.filter("covered").select("p", "d", "c").iter_rows()), every=True)
    _set_factors(flex_data, net, found)
    if flex_data.n_1_injection is not None:
        in_case = {(d, c): in_service for d, c, in_service, _several in cases}
        if flex_data.n_1_side is not None:
            of_lines = flex_data.n_1_injection.filter(pl.col("o").is_in(flex_data.n_1_side["o"].unique().to_list()))
            named: dict[str, list[tuple[str, str]]] = {}
            for o, p, u in of_lines.select("o", "p", "n").iter_rows():
                named.setdefault(p, []).append((o, u))
            sides = _sides(net, [(p, d, c, named[p]) for p, d, c in sorted({(p, d, c) for _g, p, _o, d, c in found.splits}) if p in named], in_case, in_case)
            _set_sides(flex_data, net, sides)
            nowhere = set(of_lines["o"].to_list()) - {o for o, _d, _c in sides}
            flex_data.n_1_injection = flex_data.n_1_injection.filter(~pl.col("o").is_in(sorted(nowhere)))
        _set_transfers(flex_data, net, in_case, in_case, unknown)
    flex_data.n_1_outage = _outage_frame({o: (p, kind) for o, p, kind in utf8_select(flex_data.n_1_outage, ("o", "p", "kind")).iter_rows()} | found.what)
    flex_data.n_1_in_service = there
    flex_data.n_1_unchecked = pl.DataFrame(unchecked, schema=_UNCHECKED, orient="row") if unchecked else None
    for name in ("dc_line_switched", "n_1_switched", "n_1_switched_factor", "n_1_switched_pair", "n_1_switched_area", "n_1_switched_block", "n_1_switched_injection",
                 "n_1_switched_deployed"):
        setattr(flex_data, name, None)


def _injections(flex_data: FlexData, provider) -> pl.DataFrame:
    """``input/n_1_injection`` of the processes and nodes (also split nodes) of the solve."""
    listed = _provider_get(provider, "input/n_1_injection")
    ends = _flows_at(flex_data)
    if flex_data.n_1_split_node is not None:
        ends = pl.concat([ends, flex_data.n_1_split_node.select("p", n="u")])
    ends = ends.unique()
    return listed.join(ends, left_on=["process", "node"], right_on=["p", "n"], how="semi", maintain_order="left")


def _flows_at(flex_data: FlexData) -> pl.DataFrame:
    """``(p, n)`` (Utf8): the nodes of the flows of each process of the solve."""
    there = utf8_select(flex_data.process_source_sink, ("p", "source", "sink"))
    return pl.concat([there.select("p", n=side) for side in ("source", "sink")])


def _split_nodes(flex_data: FlexData, provider) -> "pl.DataFrame | None":
    """``n_1_split_node`` of the units of the solve; None without any."""
    listed = _provider_get(provider, "input/n_1_split_node")
    if listed is None:
        return None
    rows = (listed.select(p="process", side="side", u="split_node", n="node", share="share")
            .join(_flows_at(flex_data), on=["p", "n"], how="semi", maintain_order="left").sort("p", "side", "u", "n"))
    return rows.cast(_SPLIT_NODE) if rows.height > 0 else None


def _refuse_parted_nodes(flex_data: FlexData, net: _Network, injections: pl.DataFrame, base: dict[tuple[str, int], frozenset[str]],
                         in_case: dict[tuple[str, int], frozenset[str]], steps: pl.DataFrame) -> None:
    """Raise for a split unit that fails in one of the *injections*, or can hold reserve for one in its network, in a step in which the nodes of the split are not all joined by lines that
    are in service and that the solve cannot take away: before the outage it would then stand in two networks, and the flows after it would be those of no network."""
    units = {(p, u): sorted(rows["n"].to_list()) for (p, u), rows in flex_data.n_1_split_node.group_by("p", "u", maintain_order=True)}
    fails = {(p, n) for p, n in injections.select("process", "node").iter_rows() if (p, n) in units}
    wanted = {}
    for r, ud, g, u in injections.select("reserve", "updown", "reserve_group", "node").unique().iter_rows():
        wanted.setdefault((r, ud, g), set()).add(next(iter(net.split_nodes[u])) if u in net.split_nodes else u)
    failures_at: dict[tuple[str, str], set[str]] = {}       # the nodes of the failures that each split unit can hold reserve for
    of_node = {(p, n): (p, u) for (p, u), nodes in units.items() for n in nodes}
    for p, r, ud, n, g in keys_utf8(_reserve.providers_of_failures(flex_data), ["p", "r", "ud", "n", "g"]).iter_rows():
        if (p, n) in of_node and (r, ud, g) in wanted:
            failures_at.setdefault(of_node[p, n], set()).update(wanted[r, ud, g])
    first = {(d, c): t for d, t, c in steps.reverse().iter_rows()}
    gone = can_be_gone(flex_data, set(net.lines))
    errors: dict[tuple[str, str], str] = {}
    for (d, c), in_service in base.items():
        sure = net.in_order(in_service - gone.get(d, set()))
        joined = network_of(net.nodes, [(s, k) for _p, s, k, _b in sure])
        may_join = network_of(net.nodes, [(s, k) for _p, s, k, _b in net.in_order(in_case[d, c])])
        for key, nodes in units.items():
            if key in errors or len({joined[n] for n in nodes}) == 1:
                continue
            if key in fails or {may_join[n] for n in nodes} & {may_join[n] for n in failures_at.get(key, ())}:
                parts, there = {joined[n] for n in nodes}, {name for name, *_rest in sure}
                between = [name for name, s, k, _b in net.in_order(net.lines) if name not in there and joined[s] != joined[k] and parts & {joined[s], joined[k]}]
                errors[key] = f"unit '{key[0]}' at {', '.join(nodes)}, period {d}, step {first[d, c]} (lines that do not count: {', '.join(between) or 'none'})"
    if errors:
        raise FlexToolConfigError(
            "N-1 security (transfer_method dc_power_flow_n_1): a unit with a fixed_flow_share fails, or replaces what another failure takes away, as if it stood at one node, so the nodes "
            "with its shares must be joined in every step by AC lines in service.  A line that this solve can build or retire does not count.  They are not joined: "
            + "; ".join(text for _key, text in sorted(errors.items())) + ".  Keep the lines between the nodes in service, or give the group an outage list (group__unit, group__storage, "
            "group__connection) without the unit and the unit no reserve for these outages.")


def _sides(net: _Network, splits: list[tuple[str, str, int, list[tuple[str, str]]]], base: dict[tuple[str, int], frozenset[str]],
           in_case: dict[tuple[str, int], frozenset[str]]) -> dict[tuple[str, str, int], tuple[frozenset[str], frozenset[str]]]:
    """``{(outage, period, case): (the nodes on its side, those that may be on it)}`` of the lines and links whose outage splits the network of the lines *base*, *splits* ``(line, period, case,
    [(outage, its node u)])``.

    The side is what the lines of the base network still join to u, and the parts that new lines (the others *in_case*) can join to it and to nothing that they can join
    to the other end.  A part that they can join to both ends may be on it: what it brings is not known."""
    out = {}
    for p, d, c, outages in splits:
        left = network_of(net.nodes, [(s, k) for name, s, k, _b in net.topology(base[d, c]).lines if name != p])
        new = [(left[s], left[k]) for name, s, k, _b in net.in_order(in_case[d, c] - base[d, c]) if name != p]
        ends = net.lines[p][1:3] if p in net.lines else net.link_ends[p]
        for o, u in outages:
            other = ends[1] if u == ends[0] else ends[0]
            beyond = network_of(tuple(sorted(set(left.values()))), [(a, b) for a, b in new if left[u] not in (a, b)])
            mine = {left[u], *(x for pair in new for x in pair if left[u] in pair)}
            joined = {beyond[a] for a in mine - {left[u]}} - {beyond[left[other]]}
            side = frozenset(n for n in net.nodes if left[n] == left[u] or beyond[left[n]] in joined)
            of_any = network_of(tuple(sorted(set(left.values()))), new)
            out[o, d, c] = side, frozenset(n for n in net.nodes if of_any[left[n]] == of_any[left[u]]) - side
    return out


def _set_sides(flex_data: FlexData, net: _Network, sides: dict[tuple[str, str, int], tuple[frozenset[str], frozenset[str]]]) -> None:
    """``n_1_side`` and ``n_1_side_open``.  A split node is on a side with all of its nodes: a unit with some of them on the other side would bring power there too."""
    if net.split_nodes:
        sides = {key: (side | {u for u, shares in net.split_nodes.items() if shares.keys() <= side}, may_be) for key, (side, may_be) in sides.items()}
    for i, name in enumerate(("n_1_side", "n_1_side_open")):
        rows = [(o, n, d, c) for (o, d, c), of_outage in sorted(sides.items(), key=lambda x: x[0]) for n in sorted(of_outage[i])]
        setattr(flex_data, name, pl.DataFrame(rows, schema=_SIDE, orient="row") if rows else None)


def _add_injections(flex_data: FlexData, blocks: dict, injections: pl.DataFrame,
                    sides: dict[tuple[str, str, int], tuple[frozenset[str], frozenset[str]]]) -> None:
    """The switched lines in the network of each of the *injections*, in the *blocks* of the cases, with the nodes that hold reserve for it or have free capacity."""
    providers: dict[tuple[str, str, str], list[tuple[str, str]]] = {}
    if flex_data.reserve_upDown_group is not None and flex_data.process_reserve_upDown_node_active is not None and flex_data.group_node is not None:
        at_split = {} if flex_data.n_1_split_node is None else {(p, n): u for p, u, n in flex_data.n_1_split_node.select("p", "u", "n").iter_rows()}
        for p, r, ud, n, g in keys_utf8(_reserve.providers_of_failures(flex_data), ["p", "r", "ud", "n", "g"]).iter_rows():
            providers.setdefault((r, ud, g), []).append((p, at_split.get((p, n), n)))
    free: dict[tuple[str, str], set[str]] = {}
    if flex_data.reserve_free_line is not None:
        for k, u, node in flex_data.reserve_free_line.select("p_fail", "n", "node").unique().iter_rows():
            free.setdefault((k, u), set()).add(node)
    rows = injections.select("outage", "process", "node", "reserve", "updown", "reserve_group", "splits").unique().sort("outage").rows()
    for (d, c), block in blocks.items():
        for o, p, u, r, ud, g, splits in rows:
            side = sides.get((o, d, c), (None, None))[0]
            if splits and side is None:
                continue
            nodes = {n for q, n in providers.get((r, ud, g), ()) if q != p} | (free.get((p, u), set()) if splits else set())
            block.injection(o, u, -1.0 if ud == "down" else 1.0, nodes, side, p if splits else None)
        block.close()


def _set_transfers(flex_data: FlexData, net: _Network, base: dict[tuple[str, int], frozenset[str]], in_case: dict[tuple[str, int], frozenset[str]],
                   unknown: "dict[tuple[str, int], set[str]] | None" = None) -> None:
    """``n_1_area`` of the lines *in_case*, without the nodes *unknown* ``{(period, case): nodes}``, and ``n_1_transfer`` of the monitored lines of ``n_1_injection_line``: Φ
    where it is not 0, of the networks *base* of the cases.  Both have the split nodes whose nodes are one part of the network."""
    areas, transfers = [], []
    at_risk = sorted(set(flex_data.n_1_injection_line["p"].to_list()))
    for (d, c), in_service in base.items():
        of_base = net.topology(in_service)
        network = of_base.network if in_case[d, c] == in_service else network_of(net.nodes, [(s, k) for _p, s, k, _b in net.in_order(in_case[d, c])])
        number = {first: a for a, first in enumerate(sorted(set(network.values())))}
        out = set() if unknown is None else unknown.get((d, c), set())
        areas += [(n, d, c, number[network[n]], of_base.network[n]) for n in net.nodes if n not in out]
        split = {u: shares for u, shares in net.split_nodes.items() if len({of_base.network[n] for n in shares}) == 1 and not shares.keys() & out}
        areas += [(u, d, c, number[network[n]], of_base.network[n]) for u, shares in split.items() for n in (next(iter(shares)),)]
        names = np.array([name for name, *_rest in of_base.lines], dtype=object)
        rows = np.flatnonzero(np.isin(names, at_risk))
        phi = np.column_stack([of_base.phi[rows], *(of_base.phi[rows] @ net.weights(u) for u in split)])
        line, node = np.nonzero(np.abs(phi) >= ZERO)
        transfers.append(pl.DataFrame({"p": names[rows[line]].tolist(), "n": np.array([*net.nodes, *split], dtype=object)[node].tolist(), "d": [d] * len(line),
                                       "c": [c] * len(line), "value": phi[line, node]}, schema=_TRANSFER))
    flex_data.n_1_area = pl.DataFrame(areas, schema=_AREA, orient="row")
    flex_data.n_1_transfer = pl.concat(transfers)


def _pairs(lines: list[str], outages: list[str], d: str, c: int, columns: list[tuple], also: "np.ndarray | None" = None, every: bool = False
           ) -> tuple[pl.DataFrame, list[tuple[str, str]]]:
    """The pairs of the case *c* of period *d* with an effect (*also* ``[line, outage]``: these too; *every*: all), and ``(line, outage)`` with the first outage by
    name that is no pair of the line.  A line without a circuit left is in neither."""
    own, factor, share = (np.column_stack(parts) for parts in zip(*columns))
    factor = np.where(np.abs(factor) < ZERO, 0.0, factor)
    effect = (own != 1.0) | (factor != 0.0) | (share != 1.0)
    if also is not None:
        effect |= also
    at, by = np.nonzero((share > 0.0) & (effect | every))
    by_name = np.argsort(np.array(outages, dtype=object), kind="stable")
    idle = ((share > 0.0) & ~effect & (not every))[:, by_name]
    without = [(line, outages[by_name[first]]) for line, first, any_idle in zip(lines, idle.argmax(axis=1), idle.any(axis=1)) if any_idle]
    return pl.DataFrame({"p": np.array(lines, dtype=object)[at].tolist(), "o": np.array(outages, dtype=object)[by].tolist(),
                         "d": [d] * len(at), "c": [c] * len(at), "own": own[at, by], "factor": factor[at, by], "share": share[at, by]},
                        schema=_PAIR), without


__all__ = ["apply_built_network", "apply_former_count", "apply_n_1_security"]
