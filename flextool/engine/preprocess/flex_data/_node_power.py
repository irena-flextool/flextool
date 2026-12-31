"""The most power that a line or a link can carry, and that a process can bring to a node or take from it.

A plant or a link without an investment limit has ``max_flow_for_unconstrained_variables`` in ``p_flow_upper``, and one with an ``existing`` that stands for "enough" a number like it.  As the loss of an outage, or as a bound of a line that the solve
switches, that number is so large that a MIP solver no longer tells a yes from a no: it takes a binary of 1e-6 for 0, and 1e-6 of 1e6 MW is 1 MW.  What a process brings to a
node also has to leave it (:func:`most_brought`)::

    to one node n        what the lines and links there can carry away                         (:func:`most_power`)
                       + what is used there: demand, the inputs of units, the charge of storages
    to one network       what is used at all nodes that AC lines can join to n, if the process has no other node there: AC lines have no losses, so each MW is used

the smaller of the two.  What a process takes away has to come there, in the same way.  A flow above that is only dumped at ``penalty_down`` (or made up for at ``penalty_up``): that is for
nothing where the solve builds the capacity for it, but something else can keep a capacity that exists running (its minimum load, the heat that it also gives, a profile).  So the bound is never
below the existing capacity, unless that is :data:`TOO_MUCH_LOST` or more and stands for no limit: then only what a profile (*lower_limit*, *fixed*) forces counts above what can leave the node
(:func:`_forced`), and W-0418 names the process.  :func:`most_brought` is used by the rows of N-1 security, of the reserve for a failure beside them, and of lines in whole units
(``model/_reserve``, ``model/_n_1_injection``, :mod:`._n_1_switched`, :mod:`._dc_network`)."""
from __future__ import annotations

import polars as pl

from flextool.engine.input._axis_enums import frame_of, keys_utf8, utf8_select
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model._common import _connection_procs, _has_rows
from flextool.engine.model._dc_power_flow import ANGLE_BOUND
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess.flex_data._coarse import _dc_arcs_utf8
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.flex_data._line_capacity import most_capacity

#: MW: no process counts with less, so that a node without any use still has a scale.
_LEAST = 1.0
#: MW: an outage that can take away this much has no real limit, and the solver cannot tell well whether a line is there (W-0418).
TOO_MUCH_LOST = 1e5
_ARC = ["p", "source", "sink"]


def susceptances(flex_data: FlexData) -> dict[str, float]:
    """``{line: MW per radian}``."""
    return dict(flex_data.p_connection_susceptance.frame.select(pl.col("p").cast(pl.Utf8), "value").iter_rows())


def most_power(flex_data: FlexData, procs: pl.DataFrame) -> pl.DataFrame:
    """``(p, d, most)`` (Utf8 keys), MW: the most power that each line or link of *procs* ``(p)`` can carry in a step of the period: the most
    capacity that it can have (of a line in whole units p_dc_line_most_units and p_new_line_one_unit), times its ``availability``, which can be
    above 1; of an AC line no more than its angles allow, of a link between two nodes of the network no more than can leave the node that it brings power to."""
    d = flex_data
    most = most_capacity(d, procs)
    size = keys_utf8(frame_of(d.p_unitsize), ["p"]).select("p", size="value")
    for units in (d.p_dc_line_most_units, d.p_new_line_one_unit):
        if units is not None:
            own = keys_utf8(units.frame, ["p", "d"]).join(size, on="p").select("p", "d", __most=pl.col("value") * pl.col("size"))
            most = most.join(own, on=["p", "d"], how="left").select("p", "d", most=pl.coalesce("__most", "most"))
    if d.p_process_availability is not None:
        most = most.join(_above_one(d), on=["p", "d"], how="left").select("p", "d", most=pl.col("most") * pl.col("above").fill_null(1.0))
    lines = _dc_arcs_utf8(d)
    if lines is None:
        return most
    of_angles = pl.DataFrame([(p, 2.0 * ANGLE_BOUND * b) for p, b in susceptances(d).items()], schema={"p": pl.Utf8, "angles": pl.Float64}, orient="row")
    most = most.join(of_angles, on="p", how="left").select("p", "d", most=pl.min_horizontal("most", "angles"))
    nodes = utf8_select(d.node_dc_power_flow, ("n",))["n"].unique().to_list()
    links = (utf8_select(d.process_source_sink, tuple(_ARC)).join(most.select("p").unique(), on="p", how="semi").join(lines, on="p", how="anti")
             .filter(pl.col("source").is_in(nodes) & pl.col("sink").is_in(nodes)))
    if links.height == 0 or not _capacity_says_little(d):
        return most
    brought = most_brought(d, links.select("p", n="sink")).group_by("p", "d").agg(brought=pl.col("most").max())
    return most.join(brought, on=["p", "d"], how="left").select("p", "d", most=pl.min_horizontal("most", "brought"))


def _network_decides(d: FlexData) -> bool:
    """N-1 security, or new or switched lines in whole units."""
    return any(getattr(d, name, None) is not None for name in ("n_1_case", "p_dc_line_most_units", "p_new_line_one_unit"))


def bounds_apply(d: FlexData) -> bool:
    """The reserve for a failure is bounded by :func:`most_brought`: in a solve with N-1 security or with new or switched lines in whole units in which capacities are no real limits
    (:func:`_capacity_says_little`)."""
    return _network_decides(d) and _capacity_says_little(d)


def flows_above_capacity(d: FlexData) -> "pl.LazyFrame | None":
    """``(p, d, above)`` of the processes whose ``availability`` lets them carry more than their capacity, in the solves of :func:`_network_decides`; None without any."""
    if not _network_decides(d) or getattr(d, "p_process_availability", None) is None:
        return None
    above = _above_one(d).filter(pl.col("above") > 1.0)
    return above.lazy() if above.height > 0 else None


def can_add(d: FlexData) -> bool:
    """Whether the solve can give a process more capacity than exists."""
    there = getattr(d, "p_flow_upper_existing", None)
    if there is None:
        return False
    keys = [*_ARC, "d"]
    most, exist = (keys_utf8(param.frame.lazy().select(*keys, "value"), keys).group_by(keys).agg(pl.col("value").max()) for param in (d.p_flow_upper, there))
    return most.join(exist, on=keys, how="left", suffix="_there").filter(pl.col("value") > pl.col("value_there").fill_null(0.0) * (1.0 + 1e-9) + 1e-9).head(1).collect().height > 0


def _capacity_says_little(d: FlexData) -> bool:
    """Whether the solve can add capacity, or a plant or link that can fail has an existing capacity of :data:`TOO_MUCH_LOST` or more.  Else the capacities are the bounds."""
    return can_add(d) or len(without_real_limit(d)) > 0


def without_real_limit(d: FlexData) -> list[str]:
    """The plants and links that can fail and whose existing capacity is :data:`TOO_MUCH_LOST` or more, sorted: such an ``existing`` stands for no limit."""
    ratios, links, lines = utf8_select(d.process_reserve_upDown_node_large_failure_ratio, ("p",)), _connection_procs(d), _dc_arcs_utf8(d)
    can_fail = [frame.select(pl.col("p").cast(pl.Utf8)) for frame in (ratios, links) if _has_rows(frame)]
    if getattr(d, "p_flow_upper_existing", None) is None or not can_fail:
        return []
    found = _of_no_real_size(d).join(pl.concat(can_fail).unique(), on="p", how="semi")
    return (found if lines is None else found.join(lines, on="p", how="anti"))["p"].sort().to_list()


def _of_no_real_size(d: FlexData) -> pl.DataFrame:
    """``(p)`` (Utf8): the processes whose existing capacity is :data:`TOO_MUCH_LOST` or more."""
    return (keys_utf8(d.p_flow_upper_existing.frame.lazy().select("p", "value"), ["p"]).group_by("p").agg(pl.col("value").max())
            .join(keys_utf8(frame_of(d.p_unitsize).lazy().select("p", size="value"), ["p"]), on="p").filter(pl.col("value") * pl.col("size") >= TOO_MUCH_LOST).select("p").collect())


def _above_one(d: FlexData) -> pl.DataFrame:
    """``(p, d, above)``: the largest ``availability`` of the period, at least 1."""
    return (keys_utf8(promote_param_to_dt(d.p_process_availability, d.dt).select("p", "d", "value"), ["p", "d"])
            .group_by("p", "d").agg(above=pl.col("value").max().clip(lower_bound=1.0)).collect())


def most_brought(d: FlexData, cells: pl.DataFrame, taken: bool = False) -> pl.DataFrame:
    """``(p, n, d, most)`` (Utf8 keys), MW, of the *cells* ``(p, n)``: the most that process p brings to node n in a step of the period, net of what a connection takes from it
    (module docstring); with *taken* the most that it takes away."""
    cells = keys_utf8(cells.select("p", "n"), ["p", "n"]).unique()
    away, own = ("brings", "takes") if taken else ("takes", "brings")       # what the others do with it, and what p does
    flows, used = _flows(d), _used(d).select("n", "d", "longer", used="supply" if taken else "use")
    network = _networks(d, used)
    connections = _connection_procs(d)
    flows = flows.join(network, on=["n", "d"]).with_columns(connection=pl.lit(True) if connections is None else pl.col("p").is_in(connections["p"].unique().to_list()))
    at_node = flows.group_by("n", "d").agg(others=pl.col(away).sum())
    of_network = (used.join(network, on=["n", "d"]).group_by("network", "d").agg(pl.col("used").sum(), pl.col("longer").max())
                  .join(flows.filter(~pl.col("line")).group_by("network", "d").agg(others=pl.col(away).sum()), on=["network", "d"], how="left")
                  .select("network", "d", longer_there="longer", within=pl.col("used") + pl.col("others").fill_null(0.0)))
    nodes_of = flows.group_by("p", "network", "d").agg(nodes=pl.col("n").n_unique())
    mine = (cells.join(flows, on=["p", "n"]).join(nodes_of, on=["p", "network", "d"]).join(at_node, on=["n", "d"]).join(used, on=["n", "d"]).join(of_network, on=["network", "d"]))
    # A connection that takes power from the node it brings it to does not bring that much more.
    back = pl.when("connection").then(pl.col(away)).otherwise(0.0)
    of_node = (pl.col("others") - back + pl.col("used")) * pl.col("longer")
    of_all = pl.when((pl.col("nodes") == 1) & ~pl.col("line")).then((pl.col("within") - back) * pl.col("longer_there")).otherwise(float("inf"))
    return mine.select("p", "n", "d", most=pl.max_horizontal(pl.min_horizontal(of_node, of_all), pl.col(f"{own}_floor"), pl.lit(_LEAST))).sort("p", "n", "d")


def _flows(d: FlexData) -> pl.DataFrame:
    """``(p, n, d, takes, brings, takes_floor, brings_floor, line)`` (Utf8 keys), MW: the most that process p takes from node n and brings to it in a step of the period, with the
    most capacity that it can have, and (*_floor*) with that which exists, of which only what a profile forces counts where it stands for no limit; *line*: an AC line of the network."""
    from flextool.engine.model._reserve import _back_arcs, _with_full_load_draw

    cells = [*_ARC, "d", "t"]
    arcs = keys_utf8(promote_param_to_dt(d.p_flow_upper, d.dt).select(*cells, "value"), cells)
    size = keys_utf8(frame_of(d.p_unitsize).lazy().select("p", size="value"), ["p"])
    there = keys_utf8(promote_param_to_dt(d.p_flow_upper_existing, d.dt).select(*cells, there="value"), cells)
    arcs = (arcs.join(utf8_select(d.process_source_sink, tuple(_ARC)).lazy().unique(), on=_ARC, how="semi").join(there, on=cells, how="left").join(size, on="p", how="left"))
    # Per unit of capacity more than 1 can flow: availability, max_share_of_capacity and the input at full load.
    more = pl.lit(1.0)
    for name, keys in (("p_process_availability", ["p", "d", "t"]), ("p_arc_max_cap_coef", _ARC), ("p_indirect_input_cap", cells)):
        param = getattr(d, name, None)
        if param is not None:
            rows = param.frame.lazy() if name == "p_arc_max_cap_coef" else promote_param_to_dt(param, d.dt)
            arcs = arcs.join(keys_utf8(rows.select(*keys, pl.col("value").alias(f"__{name}")), keys), on=keys, how="left")
            more = more * pl.col(f"__{name}").fill_null(1.0).clip(lower_bound=1.0)
    unlimited = _of_no_real_size(d)
    part = {c: pl.when(pl.col("p").is_in(unlimited["p"].to_list())).then(pl.col(c).fill_null(0.0)).otherwise(1.0) for c in ("forth", "back")}
    arcs = arcs.join(_forced(d, arcs.select(*_ARC).unique().join(unlimited.lazy(), on="p", how="semi")), on=cells, how="left").select(
        *cells, more=more * pl.col("size"), top=pl.col("value"), **{c: pl.col("there").fill_null(0.0) * share for c, share in part.items()})
    drawn = _with_full_load_draw(d, arcs.select(*cells, value=pl.lit(1.0))).select(*cells, draw=pl.col("value").clip(lower_bound=1.0))
    arcs = (arcs.join(drawn, on=cells, how="left").group_by(*_ARC, "d")
            .agg(*((pl.col(c) * pl.col("more")).max() for c in ("top", "forth", "back")), draw=pl.col("draw").max()).collect())
    lines = _dc_arcs_utf8(d)
    arcs = arcs.with_columns(line=pl.lit(False) if lines is None else pl.col("p").is_in(lines["p"].unique().to_list()))
    if lines is not None:
        carried = most_power(d, lines.select("p").unique())
        arcs = arcs.join(carried, on=["p", "d"], how="left").with_columns(pl.when("line").then(pl.min_horizontal(c, "most")).otherwise(pl.col(c)).alias(c) for c in ("top", "forth", "back"))
    back = _back_arcs(d)
    reverse = arcs.clear() if back is None else arcs.join(keys_utf8(back.select(_ARC), _ARC).unique(), on=_ARC, how="semi")

    def at(rows: pl.DataFrame, node: str, brings: bool, times: pl.Expr, floor: str = "forth") -> pl.DataFrame:
        values = {"takes": pl.lit(0.0), "takes_floor": pl.lit(0.0), "brings": pl.lit(0.0), "brings_floor": pl.lit(0.0)}
        way = "brings" if brings else "takes"
        values |= {way: pl.col("top") * times, f"{way}_floor": pl.col(floor) * times}
        return rows.select("p", "d", "line", n=node, **values)

    one = pl.lit(1.0)
    ends = pl.concat([at(arcs, "source", False, pl.col("draw")), at(arcs, "sink", True, one), at(reverse, "source", True, one, "back"), at(reverse, "sink", False, one, "back")])
    return ends.group_by("p", "n", "d", "line").agg(pl.col("takes", "brings", "takes_floor", "brings_floor").sum())


def _forced(d: FlexData, arcs: pl.LazyFrame) -> pl.LazyFrame:
    """``(p, source, sink, d, t, forth, back)`` (Utf8 keys) of the *arcs* ``(p, source, sink)`` of processes with a profile that is a lower limit or fixed: the part of the capacity in service that
    must flow, against the arc where the profile is below 0.  Another arc of such a process than those with the profile can have to pass on all of it: 1."""
    dt = keys_utf8(d.dt.lazy().select("d", "t"), ["d", "t"])
    sets = [utf8_select(frame, (*_ARC, "f")) for frame in (d.process_profile_lower, d.process_profile_fixed) if _has_rows(frame)]
    if not sets or d.p_profile_value is None:
        return arcs.join(dt, how="cross").select(*_ARC, "d", "t", forth=pl.lit(0.0), back=pl.lit(0.0)).head(0)
    profiles = pl.concat(sets).unique().lazy()
    values = keys_utf8(promote_param_to_dt(d.p_profile_value, d.dt).select("f", "d", "t", "value"), ["f", "d", "t"])
    own = (profiles.join(values, on="f").group_by(*_ARC, "d", "t")
           .agg(forth=pl.col("value").clip(lower_bound=0.0).max(), back=(-pl.col("value")).clip(lower_bound=0.0).max()))
    others = arcs.join(profiles, on="p", how="semi").join(profiles, on=_ARC, how="anti").join(dt, how="cross").with_columns(forth=pl.lit(1.0), back=pl.lit(1.0))
    return pl.concat([own, others.select(own.collect_schema().names())])


def _used(d: FlexData) -> pl.DataFrame:
    """``(n, d, use, supply, longer)`` (Utf8 keys), MW: what is used at each node in a step without a process, demand and the charge of its own state, and what is there; infinite of a node
    without a balance in each step.  ``longer``: how many times the shortest step fits into the longest coarse step of the node, which has one balance for it: all of the power
    of that can be in one step."""
    lengths = keys_utf8(d.p_step_duration.frame.lazy().select("d", "t", length="value"), ["d", "t"]).join(keys_utf8(d.dt.lazy().select("d", "t"), ["d", "t"]), on=["d", "t"], how="semi")
    shortest = lengths.group_by("d").agg(shortest=pl.col("length").min())
    ends = keys_utf8(d.process_source_sink.lazy().select("source", "sink"), ["source", "sink"])
    nodes = pl.concat([ends.select(n="source"), ends.select(n="sink")]).unique()
    inflow = (keys_utf8(promote_param_to_dt(d.p_inflow, d.dt).select("n", "d", "t", "value"), ["n", "d", "t"]).join(lengths, on=["d", "t"])
              .with_columns(mw=pl.col("value") / pl.col("length")).group_by("n", "d").agg(use=(-pl.col("mw")).clip(lower_bound=0.0).max(), supply=pl.col("mw").clip(lower_bound=0.0).max()))
    out = nodes.join(shortest, how="cross").join(inflow, on=["n", "d"], how="left").with_columns(pl.col("use", "supply").fill_null(0.0), longer=pl.lit(1.0))
    if _has_rows(getattr(d, "startup_to_balance", None)) and d.p_startup_energy is not None:
        keys = [*_ARC, "d"]
        units = (keys_utf8(d.p_flow_upper.frame.lazy().select(*keys, "value"), keys).group_by("p", "d").agg(units=pl.col("value").max())
                 .join(keys_utf8(frame_of(d.p_unitsize).lazy().select("p", size="value"), ["p"]), on="p"))
        started = (keys_utf8(d.p_startup_energy.frame.lazy().select("p", "n", "d", "value"), ["p", "n", "d"])
                   .join(keys_utf8(d.startup_to_balance.lazy().select("p", "n"), ["p", "n"]), on=["p", "n"], how="semi").join(units, on=["p", "d"])
                   .group_by("n", "d").agg(started=(pl.col("value") * pl.col("units") * pl.col("size")).sum()))
        out = out.join(started, on=["n", "d"], how="left").with_columns(use=pl.col("use") + pl.col("started").fill_null(0.0) / pl.col("shortest"))
    if d.p_state_upper is not None and d.p_state_unitsize is not None:
        state = (keys_utf8(promote_param_to_dt(d.p_state_upper, d.dt).select("n", "d", "value"), ["n", "d"]).group_by("n", "d").agg(pl.col("value").max())
                 .join(keys_utf8(frame_of(d.p_state_unitsize).lazy().select("n", size="value"), ["n"]), on="n").select("n", "d", state=pl.col("value") * pl.col("size")))
        out = out.join(state, on=["n", "d"], how="left").with_columns(state=pl.col("state").fill_null(0.0) / pl.col("shortest"))
        loss = pl.lit(0.0)
        if d.p_state_self_discharge is not None:
            out = out.join(keys_utf8(promote_param_to_dt(d.p_state_self_discharge, d.dt).select("n", "d", "value"), ["n", "d"]).group_by("n", "d").agg(loss=pl.col("value").max()),
                           on=["n", "d"], how="left")
            loss = pl.col("loss").fill_null(0.0)
        out = out.with_columns(use=pl.col("use") + pl.col("state") + pl.col("state") * loss * pl.col("shortest"), supply=pl.col("supply") + pl.col("state"))
    if _has_rows(d.node_coarse_step):
        steps = keys_utf8(d.node_coarse_step.lazy().select("n", "d", "b_first", "t"), ["n", "d", "b_first", "t"]).join(lengths, on=["d", "t"])
        whole = steps.group_by("n", "d", "b_first").agg(pl.col("length").sum()).group_by("n", "d").agg(coarse=pl.col("length").max())
        out = out.join(whole, on=["n", "d"], how="left").with_columns(longer=pl.max_horizontal(pl.lit(1.0), pl.col("coarse") / pl.col("shortest")))
    balanced = utf8_select(d.nodeBalance, ("n",))["n"].unique().to_list()
    other = [n for frame in (d.nodeBalancePeriod, d.nodeStateBlock) if _has_rows(frame) for n in frame["n"].cast(pl.Utf8).unique().to_list()]
    each_step = pl.col("n").is_in(balanced) & ~pl.col("n").is_in(other)
    return out.with_columns(pl.when(each_step).then(pl.col(c)).otherwise(float("inf")).alias(c) for c in ("use", "supply")).select("n", "d", "use", "supply", "longer").collect()


def _networks(d: FlexData, cells: pl.DataFrame) -> pl.DataFrame:
    """``(n, d, network)`` of the *cells* ``(n, d)``: the nodes that AC lines join with every line that the solve may have, by their first node; every other node is one of its own."""
    out = cells.select("n", "d", network="n")
    lines = _dc_arcs_utf8(d)
    if lines is None or d.dc_line_period is None:
        return out
    ends = {p: (s, k) for p, s, k in lines.select("p", "source", "sink").iter_rows()}
    nodes = tuple(sorted({n for pair in ends.values() for n in pair}))
    rows = []
    for (period,), there in utf8_select(d.dc_line_period, ("p", "d")).group_by("d"):
        rows += [(n, period, first) for n, first in network_of(nodes, [ends[p] for p in there["p"].to_list()]).items()]
    found = pl.DataFrame(rows, schema={"n": pl.Utf8, "d": pl.Utf8, "of_lines": pl.Utf8}, orient="row")
    return out.join(found, on=["n", "d"], how="left").select("n", "d", network=pl.coalesce("of_lines", "network"))


__all__ = ["TOO_MUCH_LOST", "bounds_apply", "can_add", "flows_above_capacity", "most_brought", "most_power", "susceptances", "without_real_limit"]
