"""The N-1 security data of a solve: how the flow of each monitored line changes with each outage.

The lists of lines and outages come from the input derivation (``input/n_1_monitored``, ``input/n_1_outage``, ``input/n_1_injection``); the factors
(:mod:`._n_1_factors`) are those of the lines in service: a *case* c of a period is one set of lines and ``is_DC`` links in
service in some of its steps (lines: ``dc_line_period`` without ``dc_line_out``; links by the same rule).  What is not in service
is no outage.  FlexData fields:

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

import numpy as np
import polars as pl

from flextool import run_warnings
from flextool.engine.input._axis_enums import frame_of, utf8_select
from flextool.engine.preprocess._line_graph import bridges, network_of
from flextool.engine.preprocess._provider_io import _provider_get
from flextool.engine.preprocess.flex_data._coarse import _dc_arcs_utf8, _frame_values
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.flex_data._dc_network import steps_out
from flextool.engine.preprocess.flex_data._line_capacity import in_network, line_capacity
from flextool.engine.preprocess.flex_data._n_1_factors import ZERO, outage_factors, transfer_factors
from flextool.engine.preprocess.params._lifetime_inputs import _per_entity_param_lf
from flextool.engine.preprocess.params._run_calendar import read_run_calendar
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


def _circuits(flex_data: FlexData, provider, source, lines: set[str]) -> dict[tuple[str, str], float]:
    """``{(line, period): number of circuits}`` of the *lines* (at least 1): the user's ``existing`` of the period, which
    is what ``reactance`` describes, whatever the solves build or retire and also after the end of its lifetime.  Where
    it is 0 or missing (the line has capacity by another route) that of the last period before with a count; no entry
    without one.  A forecast branch period has the count of its period."""
    given = (_per_entity_param_lf(source, "existing").filter(pl.col("value") > 0.0)
             .select(pl.col("e").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), "value", "is_scalar")
             .filter(pl.col("e").is_in(sorted(lines))).collect())
    constant = {e: v for e, _d, v, scalar in given.iter_rows() if scalar}
    by_period: dict[str, dict[str, float]] = {}
    for e, d, v, scalar in given.iter_rows():
        if not scalar:
            by_period.setdefault(e, {})[d] = v
    periods = flex_data.dt["d"].cast(pl.Utf8).unique(maintain_order=True).to_list()
    calendar = read_run_calendar(provider)
    order = sorted(calendar.years, key=calendar.years.get) if calendar is not None else periods
    branches = utf8_select(flex_data.period_branch_full, ("d", "b"))
    anchor = dict(branches.select("b", "d").iter_rows()) if branches is not None else {}
    out: dict[tuple[str, str], float] = {}
    for d in periods:
        own = d if d in order else anchor.get(d, d)
        until = order[:order.index(own) + 1] if own in order else [own]
        for e in lines:
            counts = by_period.get(e, {})
            count = constant.get(e) or next((counts[x] for x in reversed(until) if x in counts), None)
            if count is not None:
                out[e, d] = max(1.0, float(count))
    return out


def _link_units(flex_data: FlexData) -> dict[tuple[str, str], float]:
    """``{(process, period): number of units}`` of ``p_process_existing_count`` (what earlier solves built included), at
    least 1."""
    frame = frame_of(flex_data.p_process_existing_count)
    if frame is None:
        return {}
    return {(p, d): max(1.0, float(n))
            for p, d, n in frame.select(pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), "value").iter_rows()}


def _cases(flex_data: FlexData, links: set[str]) -> tuple[pl.DataFrame, list[tuple[str, int, frozenset[str]]]]:
    """``n_1_case`` and ``(period, case, lines and links in service)`` of every case."""
    link_period = line_capacity(flex_data, pl.DataFrame({"p": sorted(links)}, schema={"p": pl.Utf8})).filter(in_network())
    there: dict[str, set[str]] = {}
    for p, d in (*flex_data.dc_line_period.select(pl.col("p", "d").cast(pl.Utf8)).iter_rows(), *link_period.select("p", "d").iter_rows()):
        there.setdefault(d, set()).add(p)
    out: dict[tuple[str, str], set[str]] = {}
    for frame in (flex_data.dc_line_out, steps_out(flex_data, link_period)):
        for p, d, t in () if frame is None else frame.select(pl.col("p", "d", "t").cast(pl.Utf8)).iter_rows():
            out.setdefault((d, t), set()).add(p)
    number: dict[tuple[str, frozenset[str]], int] = {}
    count: dict[str, int] = {}
    rows = []
    for d, t in flex_data.dt.select(pl.col("d", "t").cast(pl.Utf8)).iter_rows():
        key = (d, frozenset(there.get(d, set()) - out.get((d, t), set())))
        if key not in number:
            number[key] = count.setdefault(d, 0)
            count[d] += 1
        rows.append((d, t, number[key]))
    return (pl.DataFrame(rows, schema={"d": pl.Utf8, "t": pl.Utf8, "c": pl.Int64}, orient="row"),
            [(d, c, in_service) for (d, in_service), c in sorted(number.items(), key=lambda x: (x[0][0], x[1]))])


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
    """Set the N-1 fields (module docstring) after :func:`._dc_network.apply_dc_network`.  Nothing without a group with
    ``transfer_method`` *dc_power_flow_n_1*."""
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
    link_units = _link_units(flex_data)
    circuits = _circuits(flex_data, provider, source, set(arcs["p"].to_list()))
    line_arcs = arcs.select("p", "source", "sink", sign=pl.lit(1.0))
    failing_arcs: dict[str, list[tuple]] = {}
    for p, *arc in pl.concat([line_arcs, link_arcs]).iter_rows():
        failing_arcs.setdefault(p, []).append(tuple(arc))
    pairs: list[pl.DataFrame] = []
    unaffected: dict[tuple[str, str, int], str] = {}
    split: dict[str, None] = {}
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
    steps, cases = _cases(flex_data, links)
    for d, c, in_service in cases:
        there = arcs.filter(pl.col("p").is_in(sorted(in_service))).sort("p")
        lines = tuple((p, s, k, susceptance[p]) for p, s, k in there.select("p", "source", "sink").iter_rows())
        row = {name: r for r, (name, *_rest) in enumerate(lines)}
        phi = transfer_factors(nodes, lines)
        between = phi[:, [at[s] for _p, s, _k, _b in lines]] - phi[:, [at[k] for _p, _s, k, _b in lines]]
        whole = np.ones(len(lines))
        one_circuit = np.array([1.0 / circuits.get((name, d), 1.0) for name, *_rest in lines])
        # The share that fails, and the factors of it, of one circuit of each line and of each line as a whole.
        failing_share = {CIRCUIT: (one_circuit, *outage_factors(between, one_circuit)),
                         LINE: (whole, *outage_factors(between, whole))}
        splitting = bridges([(p, s, k) for p, s, k, _b in lines])
        network = network_of(nodes, [(s, k) for _p, s, k, _b in lines])
        if injections.height > 0:
            number = {first: a for a, first in enumerate(sorted(set(network.values())))}
            areas += [(n, d, c, number[network[n]]) for n in nodes]
            transfers.append(_transfers([name for name, *_rest in lines], nodes, phi, at_risk).with_columns(d=pl.lit(d), c=pl.lit(c, dtype=pl.Int64)))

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
                    units = link_units.get((p, d), 1.0)
                    if kind == LINK_ALL_UNITS and units == 1.0:
                        continue                                # one unit: its outage is there already
                    n = units if kind == LINK_UNIT else 1.0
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
