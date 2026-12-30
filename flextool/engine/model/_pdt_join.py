"""On-demand cross-join helpers for the persistent scratch
frames ``pss_dt`` / ``nodeBalance_dt`` / ``nodeState_dt`` /
``process_indirect_dt`` (plus the RP-blended-weights
``nodeState_rp_block_first_dt``).

:class:`FlexData` does not carry these as eager DataFrames: on
y2050-scale fixtures the largest of them — ``pss_dt`` =
``process_source_sink × dt`` — is ~1.75 GB and would live for the whole
LP build alongside ``v_flow.frame`` (which already carries the same
``(p, source, sink, d, t)`` key set after
:func:`polar_high.Problem.add_var`).  Consumers call the helpers below
at the point of use.

Each helper accepts a :class:`FlexData` instance and returns either an
eager DataFrame (suitable as ``index=`` for ``add_var`` / ``over=`` for
``add_cstr`` / ``Sum``) or ``None`` if any constituent set is empty / not
populated for the current scenario.

Consumers that reference any of these multiple times within the same
function MUST cache the result in a local variable — calling the helper
twice rebuilds the cross-join.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:  # pragma: no cover
    from flextool.engine.preprocess.flex_data import FlexData


__all__ = (
    "compute_pss_dt",
    "compute_nodeBalance_dt",
    "compute_nodeState_dt",
    "compute_nodeState_rp_block_first_dt",
    "compute_process_indirect_dt",
)


def _cross(left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
    """``left × right`` in left-major order (each left row, then every
    right row in order).

    The order is part of the contract: with sorted inputs the product
    is sorted by ``(*left.columns, *right.columns)`` — the canonical
    order that ``add_var`` / ``add_cstr`` assign ids in (the
    determinism wrapper skips its sort when the frame is already
    sorted) and that :mod:`._warm` relies on to align a rolled
    sub-solve's RHS vector with the warm problem's rows by position.
    ``maintain_order`` must be explicit: polars 2 no longer keeps
    left-major order by default for a lazy cross join (it may swap the
    sides and emit right-major order).
    """
    return (left.lazy()
            .join(right.lazy(), how="cross", maintain_order="left_right")
            .collect())


def compute_pss_dt(flex_data: "FlexData") -> pl.DataFrame | None:
    """Lazy-build the ``(p, source, sink, d, t)`` cross-product from
    ``flex_data.process_source_sink`` × ``flex_data.dt``.

    Returns ``None`` when either constituent is missing / empty.
    """
    pss = getattr(flex_data, "process_source_sink", None)
    dt = getattr(flex_data, "dt", None)
    if pss is None or dt is None or pss.height == 0 or dt.height == 0:
        return None
    return _cross(pss, dt)


def compute_nodeBalance_dt(flex_data: "FlexData") -> pl.DataFrame | None:
    """Lazy-build the ``(n, d, t)`` cross-product from
    ``flex_data.nodeBalance`` × ``flex_data.dt``.

    Returns ``None`` when either constituent is missing / empty.
    """
    nb = getattr(flex_data, "nodeBalance", None)
    dt = getattr(flex_data, "dt", None)
    if nb is None or dt is None or nb.height == 0 or dt.height == 0:
        return None
    return _cross(nb, dt)


def compute_nodeState_dt(flex_data: "FlexData") -> pl.DataFrame | None:
    """Lazy-build the ``(n, d, t)`` cross-product from
    ``flex_data.nodeState`` × ``flex_data.dt``.

    Returns ``None`` when either constituent is missing / empty.
    """
    ns = getattr(flex_data, "nodeState", None)
    dt = getattr(flex_data, "dt", None)
    if ns is None or dt is None or ns.height == 0 or dt.height == 0:
        return None
    return _cross(ns, dt)


def compute_nodeState_rp_block_first_dt(
    flex_data: "FlexData",
) -> pl.DataFrame | None:
    """Lazy-build the ``(n, d, t)`` cross-product from
    ``flex_data.nodeState_rp`` × ``flex_data.rp_block_first``.

    Index frame for the RP-blended-weights ``v_state_rp_start``
    variable: one variable per (n, d, t) with t restricted
    to the first step of each RP block.  ``rp_block_first`` already
    carries the ``(d, t)`` schema, so a straight cross-join
    with the ``(n,)`` ``nodeState_rp`` set yields the desired index.

    Returns ``None`` when ``nodeState_rp`` or ``rp_block_first`` is
    missing / empty.
    """
    nsrp = getattr(flex_data, "nodeState_rp", None)
    rpbf = getattr(flex_data, "rp_block_first", None)
    if (nsrp is None or rpbf is None
            or nsrp.height == 0 or rpbf.height == 0):
        return None
    return _cross(nsrp, rpbf)


def compute_process_indirect_dt(flex_data: "FlexData") -> pl.DataFrame | None:
    """The ``(p, d, t)`` of the units that convert: ``flex_data.process_indirect`` with an input, × ``flex_data.dt``.

    A unit without an input (no arc from a node into the unit in ``process_source_sink``: wind that feeds several nodes) converts nothing.  In
    a conversion row its outputs would add up to 0.

    Returns ``None`` when either constituent is missing / empty.
    """
    pi = getattr(flex_data, "process_indirect", None)
    dt = getattr(flex_data, "dt", None)
    if pi is None or dt is None or pi.height == 0 or dt.height == 0:
        return None
    pss = getattr(flex_data, "process_source_sink", None)
    if pss is not None:
        p, sink = pl.col("p").cast(pl.Utf8), pl.col("sink").cast(pl.Utf8)
        with_input = pss.filter(sink == p).select(_p=p).unique()
        pi = pi.join(with_input, left_on=p, right_on="_p", how="semi", maintain_order="left")
        if pi.height == 0:
            return None
    return _cross(pi, dt)
