"""The DC power-flow network of a solve: the lines in it, per period and step, and the reference node of each connected
network of a period.

A line that cannot carry anything is not in the network: a power-flow row would hold the angles of its two nodes equal,
as if they were one node.  That is a line without capacity in the period (``dc_line_period`` has the others), and in the steps
where its ``availability`` is 0 a line with capacity (``dc_line_out``).  Only what is known before the solve is left out: a line
whose capacity the solve decides (a new line, an extension, a complete retirement) stays in the network, and its row holds the
angles equal where the solve gives it none.
"""
from __future__ import annotations

import polars as pl

from flextool.engine.input._axis_enums import utf8_select
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess._provider_io import _provider_get
from flextool.engine.preprocess.flex_data._coarse import _dc_arcs_utf8, _frame_values
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.flex_data._line_capacity import in_network, line_capacity


def apply_dc_network(flex_data: FlexData, provider) -> None:
    """Set ``dc_line_period`` (p, d) and ``node_reference_angle`` (n, d) from the lines of each period.

    The reference node of a connected network is the one the input derivation chose for the network of all lines
    (``input/node_reference_angle``), and in a part without it the first node of ``input/node_reference_order`` (the
    largest existing capacity, then by name).  Nothing without DC power flow."""
    lines = _frame_values(flex_data.connection_dc_power_flow, "p")
    nodes = _frame_values(flex_data.node_dc_power_flow, "n")
    if not nodes or flex_data.dt is None:
        return
    there = line_capacity(flex_data, pl.DataFrame({"p": sorted(lines)}, schema={"p": pl.Utf8})).filter(
        in_network()).select("p", "d")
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


__all__ = ["apply_dc_line_outages", "apply_dc_network", "steps_out"]
