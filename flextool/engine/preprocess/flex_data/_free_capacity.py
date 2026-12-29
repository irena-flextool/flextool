"""New AC lines beside a line whose outage splits the network: they carry a part of its flow after the outage, so they count beside the reserve.

A line (or an ``is_DC`` connection between two nodes of the network) k with a ``large_failure_ratio`` at its node u must have reserve for its flow
(the requirement row of k, ``model/_reserve.py``).  A line q joins the same two sides.  After the outage of k it can take over what it has free, so that much less
reserve is needed (``model/_free_capacity.py`` has the terms).  Only a line in whole units (``process_whole_units``) without any ``existing`` of the user
counts, one that this solve can build or that an earlier solve built: the requirement of k is then the same in the solve that builds q and in those after it.

What the two sides are is judged without all such lines: those that the user gave, in service in the step.  q counts where

* k fails as a whole (``_failure.failing_share``) and is the only one that joins its two nodes, and
* lines that this solve cannot take out of service join one end of q to u and the other to the other node of k.  Else q may lead nowhere: to a third area, or to
  nodes that are cut off when an old line is retired.  Then all of the reserve is asked for, the safe side.

FlexData fields (None without such a line):

* ``reserve_free_line`` ``(p_fail, n, p, node, d, t)``: line p has free capacity towards the node n of p_fail after the outage of p_fail; it ends at *node* on the side of n.
* ``p_reserve_free_rate`` ``(p, d, t)``: what a line p carries after an outage per unit of its capacity, ``availability`` · ``post_outage_rating_ratio``
  (``_line_capacity.line_rates``)."""
from __future__ import annotations

import polars as pl
from polar_high import Param

from flextool.engine.input._axis_enums import keys_utf8, utf8_select
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._failure import failing_share
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess.flex_data._coarse import _dc_arcs_utf8, _frame_values
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.flex_data._dc_network import lines_in_service, without_existing
from flextool.engine.preprocess.flex_data._line_capacity import line_rates
from flextool.engine.preprocess.params._direct._process import p_post_outage_rating_ratio_from_source

_LINE = {"p_fail": pl.Utf8, "n": pl.Utf8, "p": pl.Utf8, "node": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8}


def apply_free_capacity(flex_data: FlexData, source) -> None:
    """Set the fields of the module text, after ``_dc_network.apply_switched_lines`` and ``_line_capacity.former_count``."""
    d = flex_data
    lines = d.dc_line_period
    ratios = utf8_select(d.process_reserve_upDown_node_large_failure_ratio, ("p", "n"))
    if lines is None or ratios is None or d.process_whole_units is None or d.reserve_upDown_group_method_n_1 is None:
        return
    new = without_existing(source, _frame_values(d.process_whole_units, "p") & _frame_values(lines, "p"))
    if not new:
        return
    nodes = tuple(sorted(_frame_values(d.node_dc_power_flow, "n")))
    ends = {p: (s, k) for p, s, k in _dc_arcs_utf8(d).select("p", "source", "sink").iter_rows()}
    failing = [(p, n, other) for p, n, other in _failing(d, ratios, ends, set(nodes))]
    if not failing:
        return
    share = failing_share(d)
    in_part = set() if share is None else set(keys_utf8(share.frame, ["p", "d", "t"]).select("p", "d", "t").iter_rows())
    can_go: dict[str, set[str]] = {}
    if d.dc_line_switched is not None:
        for p, period in utf8_select(d.dc_line_switched, ("p", "d")).iter_rows():
            can_go.setdefault(period, set()).add(p)
    found: dict[tuple[str, frozenset[str]], list[tuple[str, str, str, str]]] = {}
    rows = []
    for (period, t), in_service in lines_in_service(d, utf8_select(lines, ("p", "d")), [d.dc_line_out]).items():
        key = period, in_service
        if key not in found:
            found[key] = _beside(nodes, ends, failing, in_service, new, can_go.get(period, set()))
        rows += [(k, u, q, node, period, t) for k, u, q, node in found[key] if (k, period, t) not in in_part]
    if not rows:
        return
    d.reserve_free_line = pl.DataFrame(rows, schema=_LINE, orient="row").sort(list(_LINE))
    counted = d.reserve_free_line.select("p").unique()
    rates = line_rates(d, counted, p_post_outage_rating_ratio_from_source(source, period_filter=d.dt))
    if low := rates.filter(pl.col("rate") < pl.col("available"))["p"].unique().sort().to_list():
        raise FlexToolConfigError(
            f"post_outage_rating_ratio below 1: {', '.join(low)}.  It is the rating of a line after an outage divided by its capacity, and a line cannot be "
            "allowed to carry less after an outage than before it.  Give 1 or more.")
    d.p_reserve_free_rate = Param(("p", "d", "t"), rates.select("p", "d", "t", value="rate").sort("p", "d", "t"))


def _failing(d: FlexData, ratios: pl.DataFrame, ends: dict[str, tuple[str, str]], nodes: set[str]) -> list[tuple[str, str, str]]:
    """``(line or link, its node with a ratio, its other node)`` of what fails between two *nodes* of the network."""
    links = {p: (s, k) for p, s, k in utf8_select(d.process_source_sink, ("p", "source", "sink")).iter_rows() if s in nodes and k in nodes}
    out = []
    for p, n in ratios.unique().sort("p", "n").iter_rows():
        a, b = ends.get(p) or links.get(p) or (None, None)
        if n in (a, b):
            out.append((p, n, b if n == a else a))
    return out


def _beside(nodes: tuple[str, ...], ends: dict[str, tuple[str, str]], failing: list[tuple[str, str, str]], in_service: frozenset[str], new: set[str],
            can_go: set[str]) -> list[tuple[str, str, str, str]]:
    """``(k, u, q, the node of q on the side of u)`` with the lines *in_service* (module text); *can_go*: those that the solve may not have."""
    given = in_service - new
    out = []
    for k, u, other in failing:
        if k in ends and k not in in_service:
            continue
        # A line that the solve can build again after the end of its life is not there for sure either.
        parts = network_of(nodes, [ends[p] for p in sorted(given - {k})])
        if parts[u] == parts[other]:
            continue
        sure = network_of(nodes, [ends[p] for p in sorted(given - can_go - {k})])
        for q in sorted((in_service & new) - {k}):
            for node, far in (ends[q], ends[q][::-1]):
                if sure[node] == sure[u] and sure[far] == sure[other]:
                    out.append((k, u, q, node))
    return out


__all__ = ["apply_free_capacity"]
