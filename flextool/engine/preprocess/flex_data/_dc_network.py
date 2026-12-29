"""The DC power-flow network of a solve: the lines in it, per period and step, and the reference node of each connected
network of a period.

A line that cannot carry anything is not in the network: a power-flow row would hold the angles of its two nodes equal,
as if they were one node.  That is a line without capacity in the period (``dc_line_period`` has the others), and in the steps
where its ``availability`` is 0 a line with capacity (``dc_line_out``).

A line whose capacity the solve decides (a new line, an extension, a complete retirement) is in the network.  With
``capacity_integrality_method`` *integer* the solve decides that too: such a line and period is *switched*
(``dc_line_switched``, :func:`apply_switched_lines`), and while the line has no capacity its flow is 0 and its two angles are free within a
bound M that no network of the others reaches.  Every other line is *sure*: its row always holds, and a *linear* one without
capacity holds the angles of its nodes equal.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

import polars as pl
from polar_high import Param

from flextool import run_warnings
from flextool.engine.input._axis_enums import frame_of, keys_utf8, utf8_select
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model._dc_power_flow import ANGLE_BOUND
from flextool.engine.preprocess._line_graph import network_of, shortest_from
from flextool.engine.preprocess._provider_io import _provider_get
from flextool.engine.preprocess.flex_data._coarse import _dc_arcs_utf8, _frame_values
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.flex_data._line_capacity import (
    NO_CAPACITY, TOO_MANY_UNITS, fewest_units, in_network, line_capacity, most_capacity)
from flextool.engine.preprocess.params._lifetime_inputs import _per_entity_param_lf

#: A number of units this close to a whole number is that number (the rounding of a capacity divided by the size of a unit).
_WHOLE = 1e-6
#: Less than this share of a unit is a leftover of an earlier solve that a user should know of.
_LEFTOVER = 0.01
_PDT = {"p": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8}


def apply_dc_network(flex_data: FlexData, provider) -> None:
    """Set ``dc_line_period`` (p, d) and ``node_reference_angle`` (n, d) from the lines of each period.

    The reference node of a connected network is the one the input derivation chose for the network of all lines
    (``input/node_reference_angle``), and in a part without it the first node of ``input/node_reference_order`` (the
    largest existing capacity, then by name).  Nothing without DC power flow."""
    lines = _frame_values(flex_data.connection_dc_power_flow, "p")
    nodes = _frame_values(flex_data.node_dc_power_flow, "n")
    if not nodes or flex_data.dt is None:
        return
    capacity = line_capacity(flex_data, pl.DataFrame({"p": sorted(lines)}, schema={"p": pl.Utf8}))
    _note_leftovers(flex_data, capacity)
    there = capacity.filter(in_network()).select("p", "d")
    arcs = _dc_arcs_utf8(flex_data)
    order = _provider_get(provider, "input/node_reference_order", nonempty=True)
    rank = dict(order.select("node", "order").iter_rows()) if order is not None else {}
    chosen = _provider_get(provider, "input/node_reference_angle", nonempty=True)
    rank |= dict.fromkeys(chosen["node"].to_list() if chosen is not None else (), -1)
    references: list[tuple[str, str]] = []
    for d in flex_data.dt.select(pl.col("d").cast(pl.Utf8)).unique(maintain_order=True)["d"].to_list():
        ends = [] if arcs is None else arcs.join(
            there.filter(pl.col("d") == d), on="p", how="semi").select("source", "sink").rows()
        network = network_of(nodes, ends)
        first: dict[str, str] = {}
        for n in sorted(nodes, key=lambda n: (rank.get(n, len(nodes)), n)):
            first.setdefault(network[n], n)
        references += [(n, d) for n in sorted(first.values())]
    flex_data.dc_line_period = there
    flex_data.node_reference_angle = pl.DataFrame(references, schema={"n": pl.Utf8, "d": pl.Utf8}, orient="row")


def _note_leftovers(flex_data: FlexData, capacity: pl.DataFrame) -> None:
    """Name the lines of which earlier solves left less than :data:`_LEFTOVER` of a unit in service (*capacity*:
    :func:`._line_capacity.line_capacity`): such a line holds the angles of its nodes as one with all of its capacity does."""
    size = dict(keys_utf8(frame_of(flex_data.p_unitsize), ["p"]).select("p", "value").iter_rows())
    small = [(p, d, mw) for p, d, mw in capacity.filter(pl.col("mw") > 0.0).select("p", "d", "mw").iter_rows() if mw < _LEFTOVER * size[p]]
    if not small or flex_data.p_entity_pre_existing is None:
        return
    given = {(e, d): mw for e, d, mw in keys_utf8(flex_data.p_entity_pre_existing.frame, ["e", "d"]).select("e", "d", "value").iter_rows()}
    left = {p: f"{mw:g} MW in {d}, one unit is {size[p]:g} MW" for p, d, mw in reversed(small)
            if abs(mw - given.get((p, d), 0.0)) > NO_CAPACITY}
    if left:
        run_warnings.note("W-0413", sorted(left), per_run=True, details=left)


def steps_out(flex_data: FlexData, there: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, t)`` (Utf8): the steps in which a process of *there* ``(p, d)`` has an ``availability`` of 0.  A coarse process,
    whose capacity holds on average over a coarse step, is out only in the coarse steps with 0 throughout."""
    availability = flex_data.p_process_availability
    if availability is None:
        return pl.DataFrame(schema={"p": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8})
    out = (promote_param_to_dt(availability, flex_data.dt).filter(pl.col("value") <= 0.0)
           .select(pl.col(c).cast(pl.Utf8) for c in ("p", "d", "t")).collect()
           .join(there.select(pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8)), on=["p", "d"], how="semi"))
    steps = utf8_select(flex_data.process_coarse_step, ("p", "d", "b_first", "t"))
    if out.height and steps is not None:
        partly = (steps.join(out.with_columns(__out=pl.lit(True)), on=["p", "d", "t"], how="left")
                  .filter(~pl.col("__out").fill_null(False).all().over("p", "d", "b_first")))
        out = out.join(partly, on=["p", "d", "t"], how="anti")
    return out.sort("p", "d", "t")


def apply_dc_line_outages(flex_data: FlexData) -> None:
    """Set ``dc_line_out`` (p, d, t): the steps in which a line of the network is out (:func:`steps_out`); None without any.
    After the coarse processes are known.  The reference nodes stay: a part of the network that a step cuts off from them
    keeps free angles."""
    if flex_data.dc_line_period is None:
        return
    out = steps_out(flex_data, flex_data.dc_line_period)
    flex_data.dc_line_out = out if out.height else None


def lines_in_service(flex_data: FlexData, there: pl.DataFrame, outs: "Iterable[pl.DataFrame | None]") -> dict[tuple[str, str], frozenset[str]]:
    """``{(period, time): the lines in service}`` of every step of the solve: those of *there* ``(p, d)`` without those that one of the frames
    *outs* ``(p, d, t)`` takes out.  Steps with the same lines share one set."""
    of_period: dict[str, set[str]] = {}
    for p, d in there.select(pl.col("p", "d").cast(pl.Utf8)).iter_rows():
        of_period.setdefault(d, set()).add(p)
    out: dict[tuple[str, str], set[str]] = {}
    for frame in outs:
        for p, d, t in () if frame is None else frame.select(pl.col("p", "d", "t").cast(pl.Utf8)).iter_rows():
            out.setdefault((d, t), set()).add(p)
    sets: dict[frozenset[str], frozenset[str]] = {}
    whole = {d: sets.setdefault(frozenset(lines), frozenset(lines)) for d, lines in of_period.items()}
    found = {}
    for d, t in flex_data.dt.select(pl.col("d", "t").cast(pl.Utf8)).iter_rows():
        lines = whole.get(d, frozenset()) - out.get((d, t), set())
        found[d, t] = sets.setdefault(lines, lines)
    return found


def susceptances(flex_data: FlexData) -> dict[str, float]:
    """``{line: MW per radian}``."""
    return dict(flex_data.p_connection_susceptance.frame.select(pl.col("p").cast(pl.Utf8), "value").iter_rows())


def apply_switched_lines(flex_data: FlexData, source, provider=None) -> None:
    """Set the fields of the lines whose capacity comes in whole units (``process_whole_units``), after :func:`apply_dc_line_outages`::

        dc_line_switched (p, d, new)         the solve can bring the capacity up from 0 (investment, life extension) or down to 0 (retirement,
                                             where no part of a unit stays and the line's own limits let all units go); *new*: nothing of it is there
                                             before the solve decides, and no extension can keep it (a line that the solve does not extend counts
                                             as retired; one whose life has ended, and that can only be built again, is new)
        p_new_line_one_unit (p, d)            the most units in service of a new line that the solve can build: max(1, what it has), since its
                                             ``reactance`` is that of one unit.  Also for a solve without the power flow
        p_dc_line_most_units (p, d)          the most units in service of a switched line: that of a new line, else what its own limits allow and
                                             the line can use (:func:`_most_units`)
        p_dc_line_big_m (p, d, t)            M of a switched line in the steps in which it is not out (:func:`_switched_bounds`), MW

    A new line is one to which the user gives no ``existing`` in any period."""
    d = flex_data
    lines = d.dc_line_period
    whole = sorted(_frame_values(d.process_whole_units, "p") & _frame_values(lines, "p")) if lines is not None else []
    if not whole:
        return
    left = fewest_units(d, set(whole))
    left = pl.DataFrame(schema={"p": pl.Utf8, "d": pl.Utf8, "left": pl.Float64}) if left is None else left
    least = _positive(d.ed_cumulative_min_capacity, d.ed_invest_cumulative)
    new = without_existing(source, set(whole))
    size = keys_utf8(frame_of(d.p_unitsize), ["p"]).select("p", size="value")
    units = pl.col("mw") / pl.col("size")
    all_can_go = (pl.col("shrinks") & ((units - units.round()).abs() <= _WHOLE) & (pl.col("left").fill_null(0.0) < 1.0 - _WHOLE)
                  & pl.col("least").is_null())
    more = pl.col("built") | pl.col("extended")
    capacity = (line_capacity(d, pl.DataFrame({"p": whole}, schema={"p": pl.Utf8})).join(size, on="p", how="left")
                .join(left, on=["p", "d"], how="left").join(least, on=["p", "d"], how="left")
                .with_columns(new=pl.col("p").is_in(sorted(new)), switched=pl.when(pl.col("mw") > 0.0).then(all_can_go).otherwise(more),
                              one=pl.max_horizontal(pl.lit(1.0), units)))
    one_unit = capacity.filter(pl.col("new") & more)
    if one_unit.height:
        d.p_new_line_one_unit = Param(("p", "d"), one_unit.select("p", "d", value="one"))
    switched = capacity.filter("switched")
    if switched.height == 0:
        return
    most = switched.join(_most_units(d, switched.filter(~pl.col("new")), provider), on=["p", "d"], how="left")
    d.p_dc_line_most_units = Param(("p", "d"), most.select("p", "d", value=pl.when("new").then(pl.col("one")).otherwise(pl.col("most"))))
    d.dc_line_switched = switched.select("p", "d", new=(pl.col("mw") <= 0.0) & ~pl.col("extended"))
    d.p_dc_line_big_m = _switched_bounds(d, switched.select("p", "d"), most_power(d, lines.select("p").unique()))


def without_existing(source, lines: set[str]) -> set[str]:
    """Those of the *lines* to which the user gives no ``existing`` in any period: new lines, also when an earlier solve built them."""
    given = _per_entity_param_lf(source, "existing").filter(pl.col("value") > 0.0).select(pl.col("e").cast(pl.Utf8)).collect()["e"]
    return lines - set(given.to_list())


def _positive(param: "Param | None", rows: "pl.DataFrame | None") -> pl.DataFrame:
    """``(p, d, least)`` (Utf8 keys): the values above 0 of *param* ``(e, d)`` on the *rows* ``(e, d)``."""
    if param is None or rows is None:
        return pl.DataFrame(schema={"p": pl.Utf8, "d": pl.Utf8, "least": pl.Float64})
    keys = ["e", "d"]
    return (keys_utf8(param.frame, keys).filter(pl.col("value") > 0.0).join(keys_utf8(rows.select(keys).unique(), keys), on=keys, how="semi")
            .select(p="e", d="d", least="value"))


def _most_units(flex_data: FlexData, lines: pl.DataFrame, provider) -> pl.DataFrame:
    """``(p, d, most)`` of the switched *lines* ``(p, d, mw, size)`` that are not new, units::

        max(what is there, min(the most capacity of any plan (:func:`._line_capacity.most_capacity`),
                               (susceptance · 2 · ANGLE_BOUND + moved) / the least availability above 0) / size)

    No flow is larger than the second one: before an outage the angles allow susceptance · 2 · ANGLE_BOUND, and an outage changes it by no
    more than it moves (*moved*, 0 without N-1 security).  So more capacity has no use, and with it a line without a limit of its own would
    pass as out of service: the solver takes a 1e-6 for 0, which leaves ``most`` · 1e-6 units of capacity.  A line whose capacity counts
    beyond its flow (:func:`_counted_capacity`) keeps its limits.  W-0414 where the most is still above :data:`TOO_MANY_UNITS`."""
    d = flex_data
    most = most_capacity(d, lines.select("p").unique())
    use = pl.DataFrame({"p": list(of := susceptances(d)), "use": [2.0 * ANGLE_BOUND * b for b in of.values()]}, schema={"p": pl.Utf8, "use": pl.Float64})
    outages = _provider_get(provider, "input/n_1_outage")
    if outages is not None and outages.height:
        failing = outages.select(p=pl.col("process").cast(pl.Utf8)).unique()
        moved = (most_power(d, failing).join(use, on="p", how="left").group_by("d").agg(moved=pl.min_horizontal("most", "use").max()))
    else:
        moved = pl.DataFrame(schema={"d": pl.Utf8, "moved": pl.Float64})
    if d.p_process_availability is None:
        least = pl.DataFrame(schema={"p": pl.Utf8, "d": pl.Utf8, "available": pl.Float64})
    else:
        least = (keys_utf8(promote_param_to_dt(d.p_process_availability, d.dt).select("p", "d", "value"), ["p", "d"]).filter(pl.col("value") > 0.0)
                 .group_by("p", "d").agg(available=pl.col("value").min()).collect())
    useful = (pl.col("use") + pl.col("moved").fill_null(0.0)) / pl.col("available").fill_null(1.0)
    of_limits = pl.col("most") / pl.col("size")
    found = (lines.select("p", "d", "mw", "size").join(most, on=["p", "d"], how="left").join(use, on="p", how="left").join(moved, on="d", how="left")
             .join(least, on=["p", "d"], how="left")
             .select("p", "d", "size", most=pl.when(pl.col("p").is_in(sorted(_counted_capacity(d)))).then(of_limits).otherwise(
                 pl.max_horizontal(pl.col("mw") / pl.col("size"), pl.min_horizontal(of_limits, (useful / pl.col("size")).ceil())))))
    many = found.filter(pl.col("most") > TOO_MANY_UNITS).unique("p", keep="first", maintain_order=True)
    if many.height:
        run_warnings.warn("W-0414", sorted(many["p"].to_list()), per_run=True, details={
            p: f"up to {most:.3g} units of {size:g} MW" for p, size, most in many.select("p", "size", "most").iter_rows()})
    return found.select("p", "d", "most")


def _counted_capacity(d: FlexData) -> set[str]:
    """The connections whose capacity counts beyond the flow that it allows: with a minimum of their own or of a group, in a user constraint
    on capacity, or with a reserve."""
    out = _frame_values(d.process_reserve_upDown_node_active, "p")
    for param in (d.p_process_constraint_invested_capacity_coeff, d.p_process_constraint_prebuilt_capacity_coeff, d.p_process_constraint_capacity_coeff,
                  d.p_process_constraint_retired_capacity_coeff, d.p_process_constraint_in_construction_capacity_coeff):
        out |= set() if param is None else _frame_values(param.frame, "p")

    def with_minimum(params: "tuple[Param | None, ...]", key: str) -> set[str]:
        return set().union(*(_frame_values(param.frame.filter(pl.col("value") > 0.0), key) for param in params if param is not None))

    groups = with_minimum((d.p_group_invest_min_period, d.p_group_invest_min_total, d.pd_group_cumulative_min_capacity), "g")
    if groups and d.group_entity is not None:
        out |= set(utf8_select(d.group_entity, ("g", "e")).filter(pl.col("g").is_in(sorted(groups)))["e"].to_list())
    return out | with_minimum((d.ed_invest_min_period, d.e_invest_min_total, d.ed_cumulative_min_capacity), "e")


def most_power(flex_data: FlexData, procs: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, most)`` (Utf8 keys), MW: the most power that each line or link of *procs* ``(p)`` can carry in a step of the period: the most
    capacity that it can have (of a line in whole units p_dc_line_most_units and p_new_line_one_unit), times its ``availability``, which can be
    above 1."""
    d = flex_data
    most = most_capacity(d, procs)
    size = keys_utf8(frame_of(d.p_unitsize), ["p"]).select("p", size="value")
    for units in (d.p_dc_line_most_units, d.p_new_line_one_unit):
        if units is not None:
            own = keys_utf8(units.frame, ["p", "d"]).join(size, on="p").select("p", "d", __most=pl.col("value") * pl.col("size"))
            most = most.join(own, on=["p", "d"], how="left").select("p", "d", most=pl.coalesce("__most", "most"))
    if d.p_process_availability is None:
        return most
    above = (keys_utf8(promote_param_to_dt(d.p_process_availability, d.dt).select("p", "d", "value"), ["p", "d"])
             .group_by("p", "d").agg(pl.col("value").max().clip(lower_bound=1.0)).collect())
    return most.join(above, on=["p", "d"], how="left").select("p", "d", most=pl.col("most") * pl.col("value").fill_null(1.0))


def _switched_bounds(flex_data: FlexData, switched: pl.DataFrame, most: pl.DataFrame) -> Param:
    """``M[p,d,t]`` of the *switched* lines ``(p, d)`` in the steps in which they are not out, with the *most* ``(p, d, most)`` MW on each line::

        M[q,d,t] = susceptance[q] · min(D, 2 · ANGLE_BOUND)          D ≥ |angle difference of the ends of q| while q has no capacity

    A line l in service holds at most the difference length[l] = most[l] / susceptance[l].  The areas are the parts of the network of the step that
    the sure lines connect.

        both ends of q in one area      D = the length of the shortest path between them over the sure lines
        else                            D = Σ over the areas of the longest of the shortest paths between two of its nodes
                                            + the (number of areas − 1) longest lengths of the other switched lines between two areas
                                        where that is at most ANGLE_BOUND, only the paths between nodes from which a switched line
                                        leads to another area count

    Whatever is built, a path between the ends of q goes through each area at most once, and only the lines that are built can be on it, so a
    shortest path over lines that may not be there is no bound.  Where no path is built the angles of the parts can shift against each other, but
    not outside ± ANGLE_BOUND: with S the first sum, the angles of each part (the lines that are built join it) span at most S.  S ≤ ANGLE_BOUND:
    the parts can hang on the one with the reference node with no difference over the unbuilt lines that join them, and no node
    is further than S from the reference.  Above it: all parts fit into one window of min(S, 2 · ANGLE_BOUND) that holds the part with the reference,
    so no difference is larger than that."""
    susceptance = susceptances(flex_data)
    ends = {p: (s, k) for p, s, k in _dc_arcs_utf8(flex_data).select("p", "source", "sink").iter_rows()}
    nodes = sorted(_frame_values(flex_data.node_dc_power_flow, "n"))
    length: dict[str, dict[str, float]] = {}
    for p, d, mw in most.iter_rows():
        if p in ends:
            length.setdefault(d, {})[p] = mw / susceptance[p]
    can_switch: dict[str, set[str]] = {}
    for p, d in switched.iter_rows():
        can_switch.setdefault(d, set()).add(p)
    differences: dict[tuple[str, frozenset[str]], dict[str, float]] = {}
    rows = []
    for (d, t), lines in lines_in_service(flex_data, flex_data.dc_line_period, [flex_data.dc_line_out]).items():
        of_period = can_switch.get(d, set())
        if (d, lines) not in differences:
            there = sorted(lines & of_period)
            differences[d, lines] = angle_differences(
                nodes, {p: (*ends[p], length[d][p]) for p in sorted(lines - of_period)}, {p: (*ends[p], length[d][p]) for p in there}, bound=ANGLE_BOUND) if there else {}
        rows += [(p, d, t, susceptance[p] * min(most_apart, 2.0 * ANGLE_BOUND)) for p, most_apart in differences[d, lines].items()]
    return Param(("p", "d", "t"), pl.DataFrame(rows, schema={**_PDT, "value": pl.Float64}, orient="row").sort("p", "d", "t"))


def angle_differences(nodes: list[str], sure: dict[str, tuple[str, str, float]], switched: dict[str, tuple[str, str, float]],
                      bound: float = math.inf) -> dict[str, float]:
    """``{switched line: D}`` (:func:`_switched_bounds`) of one network, the lines given as ``{name: (node, node, length)}``.  *bound*: that of
    the angles; without one the parts of the network shift freely, and D is the smaller sum."""
    neighbours: dict[str, dict[str, float]] = {}
    for a, b, length in sure.values():
        for one, other in ((a, b), (b, a)):
            at = neighbours.setdefault(one, {})
            at[other] = min(length, at.get(other, length))
    area = network_of(nodes, [(a, b) for a, b, _length in sure.values()])
    paths = {n: shortest_from(n, neighbours) for n in sorted({n for a, b, _length in switched.values() for n in (a, b)})}
    between = {p: (a, b, length) for p, (a, b, length) in switched.items() if area[a] != area[b]}
    out = {p: paths[a][b] for p, (a, b, _length) in switched.items() if p not in between}
    if not between:
        return out
    network = network_of(nodes, [(area[a], area[b]) for a, b, _length in between.values()])     # of the areas, by their first nodes
    areas = {area[n] for a, b, _length in between.values() for n in (a, b)}

    def through_areas(ends: set[str]) -> dict[str, float]:
        """``{network: Σ over its areas of the longest of the shortest paths between two of the nodes *ends*}``."""
        longest: dict[str, float] = {}
        for n in ends:
            path = max(length for other, length in shortest_from(n, neighbours).items() if other in ends)
            longest[area[n]] = max(path, longest.get(area[n], 0.0))
        return {net: sum(path for first, path in longest.items() if network[first] == net) for net in network.values()}

    tight = through_areas({n for a, b, _length in between.values() for n in (a, b)})
    whole = through_areas({n for n in nodes if area[n] in areas}) if bound < math.inf else tight
    count = Counter(network[first] for first in areas)
    lengths = sorted(((length, p) for p, (_a, _b, length) in between.items()), reverse=True)
    for p, (a, _b, _length) in between.items():
        net = network[area[a]]
        lines = sum([length for length, q in lengths if q != p and network[area[switched[q][0]]] == net][:count[net] - 1])
        out[p] = lines + (tight[net] if lines + whole[net] <= bound else whole[net])
    return out


__all__ = ["angle_differences", "apply_dc_line_outages", "apply_dc_network", "apply_switched_lines", "lines_in_service", "most_power", "steps_out",
           "susceptances", "without_existing"]
