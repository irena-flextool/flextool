"""Row filters for polars frames and :class:`Param` objects by an entity set (the region / master keep-filters)."""
from __future__ import annotations

import polars as pl

from polar_high import Param
from flextool.engine.input._axis_enums import cast_dim


# ---------------------------------------------------------------------------
# Helpers for filtering polars frames / Params
# ---------------------------------------------------------------------------


def _is_in_keep(col: str, keep: set[str]) -> pl.Expr:
    """Membership test for ``pl.col(col)`` against *keep* that tolerates
    keep elements outside the column's *original* Enum vocabulary by
    upcasting the column to the live (widened) Enum first.

    ``keep`` is built by the region splitter and may include synthetic
    virtual-entity tokens (``hf_pipe_*`` / ``*__export__*`` /
    ``*__import__*``) that the Spine-DB-derived axis_enums don't
    contain.  ``split()`` widens the global axis_enums ContextVar to
    include those virtual tokens before the filter runs; here we
    upcast the column to that widened vocabulary via
    :func:`cast_dim` (``enums=None`` reads the live ContextVar).  The
    upcast is a strict superset operation (every original value is in
    the wider Enum), the ``is_in`` then succeeds natively, and the
    filter's output retains the widened Enum dtype.
    """
    return cast_dim(pl.col(col), None, col).is_in(list(keep))


def _filter_frame(df: pl.DataFrame | None, col: str,
                  keep: set[str]) -> pl.DataFrame | None:
    if df is None:
        return None
    if col not in df.columns:
        return df
    return df.filter(_is_in_keep(col, keep))


def _filter_frame_multi(df: pl.DataFrame | None,
                        cond_cols: list[tuple[str, set[str]]]) -> pl.DataFrame | None:
    if df is None:
        return None
    out = df
    for col, keep in cond_cols:
        if col in out.columns:
            out = out.filter(_is_in_keep(col, keep))
    return out


def _filter_param(p: Param | None, col: str,
                  keep: set[str]) -> Param | None:
    if p is None:
        return None
    if col not in p.dims:
        return p
    new_frame = p.frame.filter(_is_in_keep(col, keep))
    return Param(p.dims, new_frame, name=p.name)


#: The storage view's internal frames of the built-in storages: ``(field, (column, kind))`` with kind ``n`` (node)
#: or ``p`` (process).  A side of the split (a region, the master) keeps a built-in storage's rows where it keeps
#: the storage's state node: the state node is in its node's region or in the master with it
#: (``group_follow_node``), and the storage's connection joins the two.
STORAGE_VIEW_FIELDS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("group_follow_node", (("n", "n"),)),
    ("storage_tie", (("p", "p"), ("n", "n"))),
    ("storage_group_scale", (("n", "n"),)),
    ("storage_combined_limit", (("p", "p"),)),
    ("storage_exclusive", (("p", "p"),)),
    ("connection_cost_sink", (("p", "p"),)),
)


def filter_storage_view_fields(new, src, keep_nodes: set[str]) -> None:
    """Set the :data:`STORAGE_VIEW_FIELDS` of *new* to *src*'s rows of the nodes in *keep_nodes* and of the
    processes whose arcs have both ends there.  (A process in no region is kept in every region whatever its
    nodes, so the region's process set does not say where a built-in storage is.)"""
    pss = src.process_source_sink
    procs: set[str] = set()
    if pss is not None and pss.height > 0:
        ends = pss.select(pl.col("p").cast(pl.Utf8), pl.col("source").cast(pl.Utf8), pl.col("sink").cast(pl.Utf8))
        outside = set(ends.filter(~pl.col("source").is_in(list(keep_nodes)) | ~pl.col("sink").is_in(list(keep_nodes)))
                      ["p"].to_list())
        procs = set(ends["p"].to_list()) - outside
    keep = {"n": keep_nodes, "p": procs}
    for name, cols in STORAGE_VIEW_FIELDS:
        frame = getattr(src, name, None)
        for col, kind in cols:
            frame = _filter_frame(frame, col, keep[kind])
        setattr(new, name, frame)
