"""The N-1 security data of a solve: how the flow of each monitored line changes with each outage.

The lists of lines and outages come from the input derivation (``input/n_1_monitored``, ``input/n_1_outage``, ``input/n_1_injection``); the factors
(:mod:`._n_1_factors`) are those of the lines in service: a *case* c of a period is one set of lines and ``is_DC`` links in
service in some of its steps (lines: ``dc_line_period`` without ``dc_line_out``; links by the same rule), with one number n of circuits or
units of each that fails by one of them (``_line_capacity.units_in_service``, the number that the reserve requirement has too).  1 / n of the
line fails, and at n = 1 all of it, which can split the network; its susceptance is that of the whole line, whatever n is.  What is not in
service is no outage.  FlexData fields:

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
* ``n_1_side`` ``(o, n, d, c)``: of each line (or link inside the network) p of ``n_1_injection`` the cases in which its outage splits the
  network, with the nodes n of the part that the node of the outage is then in.  In the other cases o is no outage.
* ``n_1_injection_line`` ``(o, p)``: the monitored lines p of these outages.
* ``n_1_area`` ``(n, d, c, area)``: the connected part of the network that each node is in before an outage; without a line in service each is
  one of its own.
* ``n_1_transfer`` ``(p, n, d, c, value)``: Φ, the share of a power injected at node n that flows on the monitored line p (0 where it has no row);
  only a difference of two nodes of one area means something.
* ``n_1_line_group`` ``(p, g)``: the group of each monitored line, whose penalty it has.
* ``n_1_unaffected`` ``(p, d, c, o)``: the first outage by name that leaves the flow of the monitored line p as it was, of a line
  that has one.  No row needs it; the largest loading after an outage does (``engine/output/_n_1_report.py``).
* ``n_1_split`` ``(o, p, source, sink, sign, share, d, c)``: the outages that split the network, with the flow arcs of what fails (as
  ``n_1_outage_arc``) and the share of their flow that the outage takes.  They have no pair: no factor gives the flows after them.
  With a ratio they are in ``n_1_injection`` too, under the name of the requirement, once for each side that has one.
* ``n_1_outage`` ``(o, kind)``: what each outage of the fields above is (``input_derivation._n_1_security.KINDS``).
* ``p_post_outage_rating_ratio`` and ``pdGroup_penalty_n_1_overload``, read from the database *source*.

The name of an outage o is the name of what fails, with ``__all_circuits`` when all circuits of a line (all units of an
``is_DC`` connection) fail together; those of ``n_1_injection`` have the names of ``input/n_1_injection``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import polars as pl

from flextool import run_warnings
from flextool.engine.input._axis_enums import utf8_select
from flextool.engine.preprocess._line_graph import bridges, network_of
from flextool.engine.preprocess._provider_io import _provider_get
from flextool.engine.preprocess.flex_data._coarse import _dc_arcs_utf8, _frame_values
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.flex_data._dc_network import steps_out
from flextool.engine.preprocess.flex_data._line_capacity import ONE_UNIT, former_count, in_network, line_capacity, units_in_service
from flextool.engine.preprocess.flex_data._n_1_factors import ZERO, outage_factors, transfer_factors
from flextool.engine.preprocess.params._direct._common import _filter_param_by_periods
from flextool.engine.preprocess.params._direct._groups import pdGroup_penalty_n_1_overload_from_source
from flextool.engine.preprocess.params._direct._process import p_post_outage_rating_ratio_from_source
from flextool.input_derivation._n_1_security import ALL_CIRCUITS, CIRCUIT, LINE, LINK, LINK_ALL_UNITS, LINK_UNIT

ALL_CIRCUITS_SUFFIX = "__all_circuits"
_UNAFFECTED = {"p": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "o": pl.Utf8}
_SPLIT = {"o": pl.Utf8, "p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8, "sign": pl.Float64, "share": pl.Float64, "d": pl.Utf8, "c": pl.Int64}
_SIDE = {"o": pl.Utf8, "n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64}
_AREA = {"n": pl.Utf8, "d": pl.Utf8, "c": pl.Int64, "area": pl.Int64}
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
    transfers: "pl.DataFrame | None"                    # n_1_transfer (p, n, value); None without injection outages


def _with_former_count(flex_data: FlexData, provider, source) -> None:
    """Set ``p_connection_former_count`` of the lines and links that fail by one unit, in the N-1 outages or for a large-failure reserve."""
    outages = _provider_get(provider, "input/n_1_outage")
    members = [] if outages is None else outages.filter(pl.col("kind").is_in([CIRCUIT, LINK_UNIT]))["process"].to_list()
    failing = flex_data.process_reserve_failing_unit
    if failing is not None:
        others = _frame_values(flex_data.process_unit, "p") | _frame_values(flex_data.storage_internal_entity, "e")
        members += [p for p in failing["p"].cast(pl.Utf8).to_list() if p not in others]
    if members:
        flex_data.p_connection_former_count = former_count(flex_data, provider, source, set(members))


def _units(flex_data: FlexData, by_unit: pl.DataFrame) -> dict[tuple[str, str], dict[str, float]]:
    """``{(period, time): {line or link: number of units in service}}`` of *by_unit* ``(process)``, those that fail by one unit, where more than one
    is (``_line_capacity.units_in_service``)."""
    units = units_in_service(flex_data, by_unit.select(p="process").unique())
    out: dict[tuple[str, str], dict[str, float]] = {}
    if units is not None:
        for p, d, t, n in units.filter(pl.col("value") > ONE_UNIT).select(*"pdt", "value").collect().sort("d", "t", "p").iter_rows():
            out.setdefault((d, t), {})[p] = n
    return out


def _cases(flex_data: FlexData, links: set[str], units: dict[tuple[str, str], dict[str, float]]
           ) -> tuple[pl.DataFrame, list[tuple[str, int, frozenset[str], tuple[tuple[str, float], ...]]]]:
    """``n_1_case`` and ``(period, case, lines and links in service, those of more than one unit with their number)`` of every case; *units*:
    :func:`_units`."""
    link_period = line_capacity(flex_data, pl.DataFrame({"p": sorted(links)}, schema={"p": pl.Utf8})).filter(in_network())
    there: dict[str, set[str]] = {}
    for p, d in (*flex_data.dc_line_period.select(pl.col("p", "d").cast(pl.Utf8)).iter_rows(), *link_period.select("p", "d").iter_rows()):
        there.setdefault(d, set()).add(p)
    out: dict[tuple[str, str], set[str]] = {}
    for frame in (flex_data.dc_line_out, steps_out(flex_data, link_period)):
        for p, d, t in () if frame is None else frame.select(pl.col("p", "d", "t").cast(pl.Utf8)).iter_rows():
            out.setdefault((d, t), set()).add(p)
    number: dict[tuple[str, frozenset[str], tuple[tuple[str, float], ...]], int] = {}
    count: dict[str, int] = {}
    rows = []
    for d, t in flex_data.dt.select(pl.col("d", "t").cast(pl.Utf8)).iter_rows():
        in_service = frozenset(there.get(d, set()) - out.get((d, t), set()))
        key = (d, in_service, tuple((p, n) for p, n in units.get((d, t), {}).items() if p in in_service))
        if key not in number:
            number[key] = count.setdefault(d, 0)
            count[d] += 1
        rows.append((d, t, number[key]))
    return (pl.DataFrame(rows, schema={"d": pl.Utf8, "t": pl.Utf8, "c": pl.Int64}, orient="row"),
            [(d, c, in_service, several) for (d, in_service, several), c in sorted(number.items(), key=lambda x: (x[0][0], x[1]))])


def _note_unlisted(flex_data: FlexData, unlisted: pl.DataFrame, splits: dict[str, set[tuple[str, int]]], steps: pl.DataFrame) -> None:
    """Name the lines *unlisted* (``input/n_1_unlisted``) whose outage splits the network in some step: *splits*, the cases ``(d, c)`` in which
    no other line joins their ends, there with one circuit in service or with all of them failing together."""
    units = _units(flex_data, unlisted.filter("by_unit"))
    together = set(unlisted.filter("together")["process"].to_list())
    names = [p for p, cases in sorted(splits.items())
             if p in together or any((d, c) in cases and p not in units.get((d, t), {}) for d, t, c in steps.iter_rows())]
    if names:
        run_warnings.note("W-0412", names, per_run=True)


def _susceptances(flex_data: FlexData) -> dict[str, float]:
    return dict(flex_data.p_connection_susceptance.frame.select(pl.col("p").cast(pl.Utf8), "value").iter_rows())


def _link_arcs(flex_data: FlexData, links: set[str], nodes: set[str]) -> pl.DataFrame:
    """``(p, source, sink, sign)`` of the *links* between *nodes*: + from the first node by name to the second."""
    arcs = utf8_select(flex_data.process_source_sink, ("p", "source", "sink"))
    return (arcs.filter(pl.col("p").is_in(sorted(links)) & pl.col("source").is_in(sorted(nodes))
                        & pl.col("sink").is_in(sorted(nodes)))
            .with_columns(sign=pl.when(pl.col("source") < pl.col("sink")).then(1.0).otherwise(-1.0))
            .unique().sort("p", "source", "sink"))


def apply_n_1_security(flex_data: FlexData, provider, source) -> None:
    """Set the N-1 fields (module docstring) after :func:`._dc_network.apply_dc_network`, without a group with ``transfer_method``
    *dc_power_flow_n_1* only ``p_connection_former_count``, which the reserve reads too."""
    _with_former_count(flex_data, provider, source)
    monitored = _provider_get(provider, "input/n_1_monitored")
    outages = _provider_get(provider, "input/n_1_outage")
    arcs = _dc_arcs_utf8(flex_data)
    if monitored is None or outages is None or flex_data.dc_line_period is None:
        return
    if arcs is None:            # no line at all: each node is a network of its own
        arcs = pl.DataFrame(schema=dict.fromkeys(("p", "source", "sink"), pl.Utf8))
    nodes = tuple(sorted(_frame_values(flex_data.node_dc_power_flow, "n")))
    at = {n: i for i, n in enumerate(nodes)}
    links = set(outages.filter(pl.col("kind").is_in([LINK, LINK_UNIT, LINK_ALL_UNITS]))["process"].to_list())
    link_arcs = _link_arcs(flex_data, links, set(nodes))
    link_ends = {p: (min(s, k), max(s, k)) for p, s, k in link_arcs.select("p", "source", "sink").iter_rows()}
    susceptance = _susceptances(flex_data) if arcs.height > 0 else {}
    line_arcs = arcs.select("p", "source", "sink", sign=pl.lit(1.0))
    failing_arcs: dict[str, list[tuple]] = {}
    for p, *arc in pl.concat([line_arcs, link_arcs]).iter_rows():
        failing_arcs.setdefault(p, []).append(tuple(arc))
    pairs: list[pl.DataFrame] = []
    unaffected: dict[tuple[str, str, int], str] = {}
    split: dict[str, None] = {}
    splits_unlisted: dict[str, set[tuple[str, int]]] = {}
    unlisted = _provider_get(provider, "input/n_1_unlisted")
    split_rows: list[tuple] = []
    injections = _injections(flex_data, provider)
    kinds: dict[str, str] = dict(injections.filter(~pl.col("splits")).select("outage", "kind").iter_rows())
    kind_after_split = dict(injections.filter("splits").select("outage", "kind").iter_rows())
    replaced: dict[tuple[str, str], list[tuple[str, str]]] = {}         # {(group, line): [(outage, its node)]}
    for group, p, outage, n in injections.filter("splits").select("group", "process", "outage", "node").iter_rows():
        replaced.setdefault((group, p), []).append((outage, n))
    sides: dict[tuple[str, str, int], list[str]] = {}
    at_risk = monitored.join(injections.select("group").unique(), on="group", how="semi")["process"].unique().to_list()
    areas: list[tuple] = []
    transfers: list[pl.DataFrame] = []
    steps, cases = _cases(flex_data, links, _units(flex_data, outages.filter(pl.col("kind").is_in([CIRCUIT, LINK_UNIT]))))

    @lru_cache(maxsize=64)
    def topology(in_service: frozenset[str]) -> _Topology:
        """The network of the lines *in_service*, whatever number of circuits they have."""
        there = arcs.filter(pl.col("p").is_in(sorted(in_service))).sort("p")
        lines = tuple((p, s, k, susceptance[p]) for p, s, k in there.select("p", "source", "sink").iter_rows())
        phi = transfer_factors(nodes, lines)
        between = phi[:, [at[s] for _p, s, _k, _b in lines]] - phi[:, [at[k] for _p, _s, k, _b in lines]]
        whole = np.ones(len(lines))
        return _Topology(lines, phi, between, (whole, *outage_factors(between, whole)), bridges([(p, s, k) for p, s, k, _b in lines]),
                         network_of(nodes, [(s, k) for _p, s, k, _b in lines]),
                         _transfers([name for name, *_rest in lines], nodes, phi, at_risk) if injections.height > 0 else None)

    @lru_cache(maxsize=64)
    def of_one_circuit(in_service: frozenset[str], several: tuple[tuple[str, float], ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The share that fails of each line with one circuit, and the factors of it."""
        net, units = topology(in_service), dict(several)
        share = np.array([1.0 / units.get(name, 1.0) for name, *_rest in net.lines])
        return (share, *outage_factors(net.between, share))

    for d, c, in_service, several in cases:
        net, units = topology(in_service), dict(several)
        lines, phi, splitting, network = net.lines, net.phi, net.splitting, net.network
        row = {name: r for r, (name, *_rest) in enumerate(lines)}
        failing_share = {CIRCUIT: of_one_circuit(in_service, several), LINE: net.whole}
        one_circuit = failing_share[CIRCUIT][0]
        if injections.height > 0:
            number = {first: a for a, first in enumerate(sorted(set(network.values())))}
            areas += [(n, d, c, number[network[n]]) for n in nodes]
            transfers.append(net.transfers.with_columns(d=pl.lit(d), c=pl.lit(c, dtype=pl.Int64)))
        for p in () if unlisted is None else set(unlisted["process"].to_list()) & splitting:
            splits_unlisted.setdefault(p, set()).add((d, c))

        def split_by(group: str, p: str, outage: str, share: float) -> None:
            """The *outage* of the *share* of p splits the network in this case."""
            split_rows.extend((outage, p, *arc, share, d, c) for arc in failing_arcs.get(p, ()))
            if (group, p) not in replaced:
                split[p] = None
                return
            left = network_of(nodes, [(s, k) for name, s, k, _b in lines if name != p])
            for o, u in replaced[group, p]:
                kinds[o] = kind_after_split[o]
                sides[o, d, c] = [n for n in nodes if left[n] == left[u]]

        for (group,), listed in outages.group_by("group", maintain_order=True):
            protected = [row[p] for p in monitored.filter(pl.col("group") == group)["process"].to_list() if p in row]
            names, columns = [], []     # one (own, factor, share) of the protected lines per outage
            for p, kind in listed.select("process", "kind").iter_rows():
                outage = p + ALL_CIRCUITS_SUFFIX if kind in (ALL_CIRCUITS, LINK_ALL_UNITS) else p
                if p not in in_service:                         # nothing fails
                    continue
                if kind in (LINK, LINK_UNIT, LINK_ALL_UNITS):
                    if kind == LINK_ALL_UNITS and p not in units:
                        continue                                # one unit: its outage is there already
                    n = units.get(p, 1.0) if kind == LINK_UNIT else 1.0
                    kinds[outage] = kind
                    ends = link_ends.get(p)
                    if ends is None or network[ends[0]] != network[ends[1]]:
                        split_by(group, p, outage, 1.0 / n)
                        continue
                    # The power is no longer taken at the first node and no longer delivered at the second.
                    ones = np.ones(len(protected))
                    names.append(outage)
                    columns.append((ones, (phi[protected, at[ends[0]]] - phi[protected, at[ends[1]]]) / n, ones))
                    continue
                k = row[p]
                share, factor, left = failing_share[CIRCUIT if kind == CIRCUIT else LINE]
                if kind == ALL_CIRCUITS and one_circuit[k] == 1.0:
                    continue                                    # one circuit: the outage of the line is there already
                kinds[outage] = kind
                if share[k] == 1.0 and p in splitting:
                    split_by(group, p, outage, 1.0)
                    continue
                itself = np.array(protected) == k
                names.append(outage)
                columns.append((np.where(itself, left[k], 1.0), factor[protected, k], np.where(itself, 1.0 - share[k], 1.0)))
            if names:
                with_effect, without = _pairs([lines[r][0] for r in protected], names, d, c, columns)
                pairs.append(with_effect)
                for p, o in without:
                    unaffected[p, d, c] = min(o, unaffected.get((p, d, c), o))
    if split:
        run_warnings.note("W-0410", sorted(split), per_run=True)
    if splits_unlisted:
        _note_unlisted(flex_data, unlisted, splits_unlisted, steps)
    if not kinds:
        return
    flex_data.n_1_case = steps
    flex_data.n_1_outage = pl.DataFrame(sorted(kinds.items()), schema={"o": pl.Utf8, "kind": pl.Utf8}, orient="row")
    flex_data.p_post_outage_rating_ratio = _filter_param_by_periods(
        p_post_outage_rating_ratio_from_source(source, period_filter=flex_data.dt), flex_data.dt)
    if unaffected:
        flex_data.n_1_unaffected = pl.DataFrame([(*at, o) for at, o in sorted(unaffected.items())], schema=_UNAFFECTED, orient="row")
    if split_rows:
        flex_data.n_1_split = pl.DataFrame(sorted(set(split_rows)), schema=_SPLIT, orient="row")
    injections = injections.filter(~pl.col("splits") | pl.col("outage").is_in(sorted({o for o, _d, _c in sides})))
    if injections.height > 0:
        flex_data.n_1_injection = injections.select("outage", "process", "node", "reserve", "updown", "reserve_group").unique().sort("outage").rename(
            {"outage": "o", "process": "p", "node": "n", "reserve": "r", "updown": "ud", "reserve_group": "g"})
        flex_data.n_1_injection_line = (injections.select("group", pl.col("outage").alias("o")).join(monitored, on="group")
                                        .select("o", pl.col("process").alias("p")).unique().sort("o", "p"))
        flex_data.n_1_area = pl.DataFrame(areas, schema=_AREA, orient="row")
        flex_data.n_1_transfer = pl.concat(transfers).select("p", "n", "d", "c", "value")
    if sides:
        flex_data.n_1_side = pl.DataFrame([(o, n, d, c) for (o, d, c), side in sorted(sides.items()) for n in side], schema=_SIDE, orient="row")
    frame = pl.concat(pairs or [pl.DataFrame(schema=_PAIR)]).unique(subset=["p", "o", "d", "c"], maintain_order=True)
    protected = pl.concat([frame.select("p"), *([flex_data.n_1_injection_line.select("p")] if injections.height > 0 else [])]).unique()
    if protected.height == 0 and injections.height == 0:
        return
    flex_data.n_1_line_group = (monitored.select(pl.col("process").alias("p"), pl.col("group").alias("g"))
                                .join(protected, on="p", how="semi")
                                .unique(subset=["p"], keep="first", maintain_order=True).sort("p"))
    flex_data.pdGroup_penalty_n_1_overload = _filter_param_by_periods(
        pdGroup_penalty_n_1_overload_from_source(source, period_filter=flex_data.dt), flex_data.dt)
    if frame.height == 0:
        return
    flex_data.n_1_pair = frame.sort("p", "o", "d", "c")
    failing = frame.select("o").unique().sort("o").with_columns(p=pl.col("o").str.strip_suffix(ALL_CIRCUITS_SUFFIX))
    flex_data.n_1_outage_arc = (failing.join(pl.concat([line_arcs, link_arcs]), on="p", how="inner")
                                .select("o", "p", "source", "sink", "sign").sort("o", "source", "sink"))


def _injections(flex_data: FlexData, provider) -> pl.DataFrame:
    """``input/n_1_injection`` of the processes and nodes of the solve."""
    listed = _provider_get(provider, "input/n_1_injection")
    there = utf8_select(flex_data.process_source_sink, ("p", "source", "sink"))
    ends = pl.concat([there.select("p", n=side) for side in ("source", "sink")]).unique()
    return listed.join(ends, left_on=["process", "node"], right_on=["p", "n"], how="semi", maintain_order="left")


def _transfers(lines: list[str], nodes: tuple[str, ...], phi: np.ndarray, protected: list[str]) -> pl.DataFrame:
    """``(p, n, value)`` of the factors Φ ``phi[line, node]`` that are not 0, of the *protected* lines."""
    rows = np.flatnonzero(np.isin(np.array(lines, dtype=object), protected))
    line, node = np.nonzero(np.abs(phi[rows]) >= ZERO)
    return pl.DataFrame({"p": np.array(lines, dtype=object)[rows[line]].tolist(), "n": np.array(nodes, dtype=object)[node].tolist(),
                         "value": phi[rows[line], node]}, schema={"p": pl.Utf8, "n": pl.Utf8, "value": pl.Float64})


def _pairs(lines: list[str], outages: list[str], d: str, c: int, columns: list[tuple]) -> tuple[pl.DataFrame, list[tuple[str, str]]]:
    """The pairs of the case *c* of period *d* with an effect, and ``(line, outage)`` with the first outage by name that has none on
    the line.  A line without a circuit left is in neither."""
    own, factor, share = (np.column_stack(parts) for parts in zip(*columns))
    factor = np.where(np.abs(factor) < ZERO, 0.0, factor)
    effect = (own != 1.0) | (factor != 0.0) | (share != 1.0)
    at, by = np.nonzero((share > 0.0) & effect)
    by_name = np.argsort(np.array(outages, dtype=object), kind="stable")
    idle = ((share > 0.0) & ~effect)[:, by_name]
    without = [(line, outages[by_name[first]]) for line, first, any_idle in zip(lines, idle.argmax(axis=1), idle.any(axis=1)) if any_idle]
    return pl.DataFrame({"p": np.array(lines, dtype=object)[at].tolist(), "o": np.array(outages, dtype=object)[by].tolist(),
                         "d": [d] * len(at), "c": [c] * len(at), "own": own[at, by], "factor": factor[at, by], "share": share[at, by]},
                        schema=_PAIR), without


__all__ = ["ALL_CIRCUITS_SUFFIX", "apply_n_1_security"]
