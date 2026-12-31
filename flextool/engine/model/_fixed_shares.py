"""The limits of units whose ``fixed_flow_share`` splits a flow over several nodes.

The rows ``fixed_flow_share`` and ``fixed_reserve_share`` tie the flows v[k] of the nodes k, and the reserves held there, to their shares: v[k] = D[k] · S, S the sum.
In the data every limit of node k is D[k] times one limit L of the sum (``preprocess/params/_fixed_flow_share``), so a row v[k] ≤ D[k] · L says S ≤ L at every k.  Written
like that, a small share, or a share times a low profile, has a right-hand side below ``small_number_threshold``: it becomes 0 and stops the whole unit.  So

* a limit is one row, at the node k* with the largest share of those that have the row, and
* the row is divided by that share: v[k*] / D[k*] ≤ L, with the numbers of a unit at one node.

Three kinds of rows stay at other nodes too, divided by their own share:

* where the node holds a reserve that k* does not hold.  The row counts flow and reserve together, and the row at k* does not see that reserve;
* a profile with a fee: the fee is for the energy at its own node;
* rows that count MW of many units (node balances, group limits, capacity margin, N-1 rows) are not limits of the unit: there a flow has its full coefficient, and a share is
  only in what the unit adds to a sum, where the threshold is at most that many MW."""
from __future__ import annotations

import polars as pl
from polar_high import Param

from flextool.engine.model._common import _has_rows

_ARC = ("p", "source", "sink")
_LINK = ("p", "r", "ud", "n")


def _utf8(*columns: str) -> list[pl.Expr]:
    return [pl.col(c).cast(pl.Utf8) for c in columns]


def node_shares(d) -> "pl.DataFrame | None":
    """``(p, out, n, source, sink, share)`` (Utf8 keys) of the arcs with a share: node *n*, an output of p (*out*) or an input; None without any."""
    shares = getattr(d, "p_arc_fixed_flow_share", None)
    if shares is None or shares.frame.height == 0:
        return None
    arcs = shares.frame.select(*_utf8(*_ARC), share=pl.col("value")).with_columns(out=pl.col("source") == pl.col("p"))
    return arcs.select("p", "out", pl.when("out").then("sink").otherwise("source").alias("n"), "source", "sink", "share").sort("p", "out", "n")


def link_shares(d) -> "pl.DataFrame | None":
    """``(p, n, out, share)`` of :func:`node_shares` for the reserve of the units: a node on both sides of a unit counts as an output."""
    shares = node_shares(d)
    if shares is None:
        return None
    return shares.sort("p", "n", "out", descending=[False, False, True]).unique(["p", "n"], keep="first", maintain_order=True).select("p", "n", "out", "share")


def _first(rows: pl.DataFrame, group: list[str], names: list[str]) -> pl.DataFrame:
    """*rows* with ``__first``: whether the row is the one with the largest share of its *group*, the first by *names* of equal ones; and ``__first_n``, its node."""
    ordered = rows.sort([*group, "share", *names], descending=[*([False] * len(group)), True, *([False] * len(names))])
    return ordered.with_columns(__first=pl.int_range(pl.len()).over(group) == 0, __first_n=pl.col("__n").first().over(group))


def _holds_more(d, pairs: pl.DataFrame) -> pl.DataFrame:
    """The *pairs* ``(p, __n, __first_n)`` of nodes of a unit where it can hold a reserve at ``__n`` that it cannot hold at ``__first_n``."""
    links = getattr(d, "prundt", None)
    if not _has_rows(links):
        return pairs.head(0)
    held: dict[tuple[str, str], set] = {}
    for p, r, ud, n in links.select(_LINK).unique().select(_utf8(*_LINK)).iter_rows():
        held.setdefault((p, n), set()).add((r, ud))
    return pairs.filter(pl.Series([not held.get((p, n), set()) <= held.get((p, first), set()) for p, n, first in pairs.iter_rows()], dtype=pl.Boolean))


def _divided(over: pl.DataFrame, kept: pl.DataFrame, rows: pl.DataFrame, keys: list[str], terms: "tuple[dict | None, ...]") -> tuple:
    """*kept* (rows of *over*, with ``__row``) and the *terms* divided by the share of each of its *rows*."""
    share = rows.select("__row", "share")
    factors = (kept.join(share, on="__row", how="left").select(*keys, value=1.0 / pl.col("share").fill_null(1.0)).unique(maintain_order=True))
    factor = Param(tuple(keys), factors)
    return (kept.select(over.columns),
            *(None if part is None else {name: term if isinstance(term, (int, float)) else term * factor for name, term in part.items()} for part in terms))


def limits_at_one_node(b, over: pl.DataFrame, *terms: "dict | None") -> tuple:
    """The rows *over* ``(p, source, sink, …)`` of limits of flows and their *terms* ``{name: term}``, as the module docstring says.  The same objects where no
    unit has a share.  Flows with the share 0 have no limit: their row ``fixed_flow_share`` makes them 0."""
    shares = node_shares(b.d)
    if shares is None or over.height == 0:
        return over, *terms
    indexed = over.with_row_index("__row")
    rest = [c for c in over.columns if c not in _ARC]
    tied = indexed.with_columns(_utf8(*_ARC, *rest)).join(shares.rename({"n": "__n"}), on=list(_ARC), how="inner")
    if tied.height == 0:
        return over, *terms
    stay = tied.head(0)
    if "f" in rest:
        # A profile has a name of its own at each node (profile_with_share): the rows of one profile are those of one limit.
        priced = getattr(b.d, "process_profile_priced", None)
        if _has_rows(priced):
            own = priced.select(_utf8(*_ARC, "f")).unique()
            stay, tied = tied.join(own, on=[*_ARC, "f"], how="semi"), tied.join(own, on=[*_ARC, "f"], how="anti")
        names = getattr(b.d, "profile_with_share", None)
        if _has_rows(names):
            tied = tied.join(names.select(_utf8("f", "profile")), on="f", how="left").with_columns(f=pl.coalesce("profile", "f"))
    tied = _first(tied.filter(pl.col("share") > 0.0), ["p", "out", *rest], ["__n"])
    others = tied.filter(~pl.col("__first"))
    more = _holds_more(b.d, others.select("p", "__n", "__first_n").unique())
    rows = pl.concat([part.select("__row", "share") for part in
                      (stay.filter(pl.col("share") > 0.0), tied.filter("__first"), others.join(more, on=["p", "__n", "__first_n"], how="semi"))])
    split = indexed.with_columns(_utf8(*_ARC)).join(shares, on=list(_ARC), how="semi").select("__row")
    kept = indexed.join(split.join(rows, on="__row", how="anti"), on="__row", how="anti", maintain_order="left")
    return _divided(over, kept, rows, [*_ARC, *(["f"] if "f" in rest else [])], terms)


def reserve_limits_at_one_node(d, over: pl.DataFrame, *terms: "dict | None") -> tuple:
    """:func:`limits_at_one_node` for rows ``(p, r, ud, n, …)`` of the reserve that a process holds at a node.  A reserve held only at nodes with the share 0
    keeps its row, which makes it 0."""
    shares = link_shares(d)
    if shares is None or over.height == 0:
        return over, *terms
    indexed = over.with_row_index("__row")
    rest = [c for c in over.columns if c not in _LINK]
    tied = indexed.with_columns(_utf8(*_LINK, *rest)).join(shares, on=["p", "n"], how="inner").with_columns(__n="n")
    if tied.height == 0:
        return over, *terms
    tied = _first(tied, ["p", "out", "r", "ud", *rest], ["__n"])
    kept = indexed.join(tied.filter(~pl.col("__first")).select("__row"), on="__row", how="anti", maintain_order="left")
    return _divided(over, kept, tied.with_columns(pl.when(pl.col("share") > 0.0).then("share")), list(_LINK), terms)


def at_all_nodes(d, rows: pl.DataFrame, node: str, side: str) -> pl.DataFrame:
    """*rows* (Utf8 ``p``, *node*, and *side*: ``output`` or ``input`` arcs, or ``reserve`` links with ``r`` and ``ud``) with ``__weight``, 1, and in place of a row at a node
    with a share a row at each such node of the unit, with ``__weight`` = the share there / the share at the row's own node.  What a slack of the row takes from the unit it takes at all
    of them: the price of the slack is the sum of the prices there × ``__weight``."""
    shares = link_shares(d) if side == "reserve" else node_shares(d)
    if shares is None:
        return rows.with_columns(__weight=pl.lit(1.0))
    if side != "reserve":
        shares = shares.filter(pl.col("out") == (side == "output"))
    own = shares.filter(pl.col("share") > 0.0).select("p", "out", pl.col("n").alias(node), __own="share")
    tied = rows.join(own, on=["p", node], how="inner")
    every = tied.join(shares.select("p", "out", __n="n", __share="share"), on=["p", "out"], how="inner")
    if side == "reserve":
        active = d.process_reserve_upDown_node_active.select(*_utf8("p", "r", "ud"), __n=pl.col("n").cast(pl.Utf8)).unique()
        every = every.join(active, on=["p", "r", "ud", "__n"], how="semi")
    every = every.with_columns(pl.col("__n").alias(node), __weight=pl.col("__share") / pl.col("__own")).select(*rows.columns, "__weight")
    return pl.concat([rows.join(own, on=["p", node], how="anti").with_columns(__weight=pl.lit(1.0)), every])
