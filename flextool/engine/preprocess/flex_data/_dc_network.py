"""The DC power-flow network of a solve, period by period: the lines in it and the reference node of each connected
network.

A line without capacity in a period is not in the network of that period: it carries no flow, so a power-flow row
would hold the angles of its two nodes equal, as if they were one node.  A line that the solve can build stays in the
network (its row holds the angles equal until it is built): only what is known before the solve is left out.
"""
from __future__ import annotations

import polars as pl

from flextool.engine.input._axis_enums import frame_of
from flextool.engine.preprocess._line_graph import network_of
from flextool.engine.preprocess._provider_io import _provider_get
from flextool.engine.preprocess.flex_data._coarse import _dc_arcs_utf8, _frame_values
from flextool.engine.preprocess.flex_data._container import FlexData
from flextool.engine.preprocess.params._cohorts import in_service


def _lines_by_period(flex_data: FlexData, lines: set[str]) -> pl.DataFrame:
    """``(p, d)`` (Utf8): the DC lines *lines* with existing capacity in ``d`` (``p_process_existing_count``) or with an
    investment option of this solve that is in service in ``d``."""
    periods = flex_data.dt.select(pl.col("d").cast(pl.Utf8)).unique(maintain_order=True)
    every = pl.DataFrame({"p": sorted(lines)}, schema={"p": pl.Utf8}).join(periods, how="cross")
    existing = frame_of(flex_data.p_process_existing_count)
    built = in_service(flex_data).alive
    parts = [built.select(pl.col("e").cast(pl.Utf8).alias("p"), pl.col("d").cast(pl.Utf8))]
    if existing is not None:
        parts.append(existing.filter(pl.col("value") > 0.0).select(pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8)))
    return every.join(pl.concat(parts).unique(), on=["p", "d"], how="semi")


def apply_dc_network(flex_data: FlexData, provider) -> None:
    """Set ``dc_line_period`` (p, d) and ``node_reference_angle`` (n, d) from the lines of each period.

    The reference node of a connected network is the one the input derivation chose for the network of all lines
    (``input/node_reference_angle``), and in a part without it the first node of ``input/node_reference_order`` (the
    largest existing capacity, then by name).  Nothing without DC power flow."""
    lines = _frame_values(flex_data.connection_dc_power_flow, "p")
    nodes = _frame_values(flex_data.node_dc_power_flow, "n")
    if not nodes or flex_data.dt is None:
        return
    in_network = _lines_by_period(flex_data, lines)
    arcs = _dc_arcs_utf8(flex_data)
    order = _provider_get(provider, "input/node_reference_order", nonempty=True)
    rank = dict(order.select("node", "order").iter_rows()) if order is not None else {}
    chosen = _provider_get(provider, "input/node_reference_angle", nonempty=True)
    rank |= dict.fromkeys(chosen["node"].to_list() if chosen is not None else (), -1)
    references: list[tuple[str, str]] = []
    for d in flex_data.dt.select(pl.col("d").cast(pl.Utf8)).unique(maintain_order=True)["d"].to_list():
        ends = [] if arcs is None else arcs.join(
            in_network.filter(pl.col("d") == d), on="p", how="semi").select("source", "sink").rows()
        network = network_of(nodes, ends)
        first: dict[str, str] = {}
        for n in sorted(nodes, key=lambda n: (rank.get(n, len(nodes)), n)):
            first.setdefault(network[n], n)
        references += [(n, d) for n in sorted(first.values())]
    flex_data.dc_line_period = in_network.sort("p", "d")
    flex_data.node_reference_angle = pl.DataFrame(references, schema={"n": pl.Utf8, "d": pl.Utf8}, orient="row")


__all__ = ["apply_dc_network"]
