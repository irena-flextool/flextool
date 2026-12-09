"""Compliance fees on profiles (priced limits): ``fee_above`` / ``fee_below`` of the profile links.

A flow profile (``unit__node__profile`` (unit, node, profile), ``connection__profile`` (connection, profile)) and a
storage state profile (the engine's ``node__profile`` (node, profile), made from ``storage__profile`` with
``profile_target`` *state* by the storage view; a *charge* / *discharge* target becomes the internal unit's or
connection's flow profile there, values included) may carry a fee on each side.  Each side's fee is read with
:func:`params._fees.fee_from_source` (any shape: a constant is a one-tier ladder) and put on the rows the link
limits:

    p_process_profile_fee_<side>[p, source, sink, f, d, (t), tier]   CUR/MWh (per MW of flow deviation and hour)
    p_process_profile_fee_<side>_quantity[p, source, sink, f, d, tier]   MW, inf = unlimited
    process_profile_priced[p, source, sink, f, method]   the profiled arcs with a fee on a side in some period

    p_node_profile_fee_<side>[n, f, d, (t), tier]   CUR/MWh per hour (per MWh of state deviation held an hour)
    p_node_profile_fee_<side>_quantity[n, f, d, tier]   MWh, inf = unlimited
    node_profile_priced[n, f, method]   the state profiles with a fee

A unit link's fee goes to the arcs of the unit at its node (``params._projection.profile_arcs``), a connection
link's to the connection's profiled arcs (all of them, or those into the node of its ``connection__profile_sink``).
``method`` is the link's ``profile_method``: it says which sides are hard (:data:`HARD_SIDES`); a fee makes a side
priced (priced_limits §3.4, ``model/core/_profile_fees``).  A fee of 0 on an unlimited tier of a hard side makes the
limit free there: warning W-0654.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool.engine.input._axis_enums import align_join_dtypes
from flextool.engine.preprocess.params._fees import TIER, fee_from_source

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

SIDES: tuple[str, ...] = ("above", "below")
#: The sides of a profile row that its ``profile_method`` makes hard (the others are free).
HARD_SIDES: dict[str, tuple[str, ...]] = {
    "upper_limit": ("above",), "lower_limit": ("below",), "fixed": ("above", "below"), "none": (),
}
#: The arc key of a flow profile row and the key of a state profile row.
ARC_KEYS: tuple[str, ...] = ("p", "source", "sink", "f")
NODE_KEYS: tuple[str, ...] = ("n", "f")


def _collected(param: Param) -> pl.DataFrame:
    frame = param.frame
    return frame.collect() if isinstance(frame, pl.LazyFrame) else frame


def _join(rows: pl.DataFrame, frame: pl.DataFrame, on: "tuple[str, ...]") -> pl.DataFrame:
    """``rows`` inner-joined with ``frame`` on ``on`` (the dtypes aligned: the rows' Enum axes win)."""
    left, right = align_join_dtypes(rows, frame, list(on))
    return left.join(right, on=list(on), how="inner")


def _on_rows(fees: "list[tuple[Param, Param, pl.DataFrame, tuple[str, ...]]]", keys: tuple[str, ...],
             dt: pl.DataFrame) -> "tuple[Param, Param] | None":
    """The fee and quantity Params of several link classes put on their rows: each entry ``(fee, quantity, rows,
    on)`` joins the rows (``keys`` + ``on`` columns) to the link's fee on ``on``.  A time-varying fee of one class
    makes the others' fees per step too (each step of the period, ``dt``)."""
    fee_parts, qty_parts = [], []
    timed = any("t" in fee.dims for fee, _q, _r, _on in fees)
    for fee, quantity, rows, on in fees:
        rows = rows.select(*dict.fromkeys((*keys, *on))).unique()
        fee_frame = _join(rows, _collected(fee), on)
        if timed and "t" not in fee.dims:
            fee_frame = _join(fee_frame, dt.select("d", "t").unique(), ("d",))
        fee_parts.append(fee_frame.select(*keys, "d", *(("t",) if timed else ()), TIER, "value"))
        qty_parts.append(_join(rows, _collected(quantity), on).select(*keys, "d", TIER, "value"))
    fee_frame = pl.concat(fee_parts, how="vertical_relaxed")
    if fee_frame.height == 0:
        return None
    dims = (*keys, "d", *(("t",) if timed else ()), TIER)
    qty_frame = pl.concat(qty_parts, how="vertical_relaxed").unique(subset=[*keys, "d", TIER], keep="first")
    return (Param(dims, fee_frame.unique(subset=list(dims), keep="first").sort(list(dims))),
            Param((*keys, "d", TIER), qty_frame.sort([*keys, "d", TIER])))


def _priced(rows: pl.DataFrame, keys: tuple[str, ...], quantities: "list[Param]") -> pl.DataFrame:
    """The rows of ``rows`` (``keys`` + ``method``) that have a fee tier in some period of any of ``quantities``."""
    have = pl.concat([_collected(q).select(*keys) for q in quantities], how="vertical_relaxed").unique()
    left, right = align_join_dtypes(rows, have, list(keys))
    return left.join(right, on=list(keys), how="semi").select(*keys, "method").unique().sort(*keys)


def _zero_on_hard(fee: Param, quantity: Param, rows: pl.DataFrame, keys: tuple[str, ...], side: str
                  ) -> list[str]:
    """The rows (``keys`` joined by ', ') whose ``side`` the method makes hard and whose fee there is 0 on an
    unlimited tier (the limit becomes free)."""
    price, cap = _collected(fee), _collected(quantity)
    zero = (price.filter(pl.col("value") == 0.0).select(*keys, "d", TIER).unique()
            .join(cap.filter(pl.col("value").is_infinite()), on=[*keys, "d", TIER], how="semi"))
    hard = rows.filter(pl.col("method").is_in([m for m, sides in HARD_SIDES.items() if side in sides]))
    left, right = align_join_dtypes(zero.select(*keys).unique(), hard.select(*keys).unique(), list(keys))
    hit = left.join(right, on=list(keys), how="semi")
    return sorted({", ".join(str(v) for v in r) for r in hit.iter_rows()})


def apply_profile_fees(source: "InputSource", flex_data: object, dt: "pl.DataFrame | None") -> None:
    """The fee fields of the profile links (module docstring) on ``flex_data``; None where no link has a fee."""
    from flextool.engine.preprocess.params._projection import profile_arcs, profile_nodes

    for name in ("process_profile_priced", "node_profile_priced",
                 *(f"p_{kind}_profile_fee_{side}{q}" for kind in ("process", "node") for side in SIDES
                   for q in ("", "_quantity"))):
        setattr(flex_data, name, None)
    if dt is None or dt.height == 0:
        return
    flow = {side: (fee_from_source(source, "unit__node__profile", f"fee_{side}",
                                   {"unit": "p", "node": "n", "profile": "f"}, dt),
                   fee_from_source(source, "connection__profile", f"fee_{side}", {"connection": "p", "profile": "f"},
                                   dt))
            for side in SIDES}
    state = {side: fee_from_source(source, "node__profile", f"fee_{side}", {"node": "n", "profile": "f"}, dt)
             for side in SIDES}
    zero: list[tuple[str, str]] = []
    if any(f is not None for pair in flow.values() for f in pair):
        arcs = profile_arcs(source)
        units, conns = arcs.filter(pl.col("n").is_not_null()), arcs.filter(pl.col("n").is_null())
        quantities = []
        for side, (unit_fee, conn_fee) in flow.items():
            entries = []
            if unit_fee is not None:
                entries.append((*unit_fee, units, ("p", "n", "f")))
            if conn_fee is not None:
                entries.append((*conn_fee, conns, ("p", "f")))
            on_rows = _on_rows(entries, ARC_KEYS, dt) if entries else None
            if on_rows is None:
                continue
            setattr(flex_data, f"p_process_profile_fee_{side}", on_rows[0])
            setattr(flex_data, f"p_process_profile_fee_{side}_quantity", on_rows[1])
            quantities.append(on_rows[1])
            zero += [(r, side) for r in _zero_on_hard(*on_rows, arcs, ARC_KEYS, side)]
        if quantities:
            flex_data.process_profile_priced = _priced(arcs, ARC_KEYS, quantities)
    if any(f is not None for f in state.values()):
        nodes = profile_nodes(source)
        quantities = []
        for side, fee in state.items():
            on_rows = _on_rows([(*fee, nodes, NODE_KEYS)], NODE_KEYS, dt) if fee is not None else None
            if on_rows is None:
                continue
            setattr(flex_data, f"p_node_profile_fee_{side}", on_rows[0])
            setattr(flex_data, f"p_node_profile_fee_{side}_quantity", on_rows[1])
            quantities.append(on_rows[1])
            zero += [(r, side) for r in _zero_on_hard(*on_rows, nodes, NODE_KEYS, side)]
        if quantities:
            flex_data.node_profile_priced = _priced(nodes, NODE_KEYS, quantities)
    if zero:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0654", [row for row, _side in zero], per_run=True,
                                  details={row: f"fee_{side} 0" for row, side in zero})
