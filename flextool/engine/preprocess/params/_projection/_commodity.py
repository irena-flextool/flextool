"""Commodity sets: the commodity price ladders.

Part of :mod:`flextool.engine.preprocess.params._projection` (see the package docstring).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import (
    alias_to_axis,
    rename_to_axis,
)
from flextool.engine.input._param_shapes import (
    facet_long_frame,
    resolve_facet_groups,
)
from flextool.engine.preprocess.params._projection._common import (
    _empty,
    _try_param,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# §1.19 — Commodity ladder Projections
# ---------------------------------------------------------------------------

_LADDER_METHODS = ("price_ladder_annual", "price_ladder_cumulative")


def commodity_with_ladder(source: "InputSource") -> pl.DataFrame:
    """Commodities with ``price_method`` in the ladder family.  Schema: ``[c]``."""
    df = _try_param(source, "commodity", "price_method")
    if df is None:
        return _empty({"c": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value").is_in(_LADDER_METHODS))
              .select(alias_to_axis("name", "c"))
              .sort("c")
              .collect())


def commodity_with_ladder_annual(source: "InputSource") -> pl.DataFrame:
    df = _try_param(source, "commodity", "price_method")
    if df is None:
        return _empty({"c": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == "price_ladder_annual")
              .select(alias_to_axis("name", "c"))
              .sort("c")
              .collect())


def commodity_with_ladder_cumulative(source: "InputSource") -> pl.DataFrame:
    df = _try_param(source, "commodity", "price_method")
    if df is None:
        return _empty({"c": pl.Utf8})
    return (df.lazy()
              .filter(pl.col("value") == "price_ladder_cumulative")
              .select(alias_to_axis("name", "c"))
              .sort("c")
              .collect())


def _commodity_tier_pairs(source: "InputSource", parameter_name: str) -> pl.DataFrame:
    """Distinct ``(c, i)`` pairs of a price-ladder parameter, read by shape at every depth it is
    authored (:func:`._param_shapes.resolve_facet_groups`), never by column name — a depth-2 ladder
    (``tier -> {price, quantity}``) has no ``period`` column at all, and an ``x``-labelled ladder has no
    ``tier`` column either (the reader names the tier level ``x`` / ``x_2`` too when its own
    ``index_name`` is unset), so a literal ``"tier" in cols`` check missed both and left this empty.
    """
    groups = resolve_facet_groups(source, "commodity", parameter_name)
    if not groups:
        return _empty({"c": pl.Utf8, "i": pl.Utf8})
    ent_col = groups[0].entity_dim_columns[0]
    frames = [facet_long_frame(g, None) for g in groups]
    long = pl.concat(frames, how="diagonal_relaxed")
    return (long.lazy()
              .pipe(rename_to_axis, {ent_col: "c"})
              .select("c", "i")
              .unique()
              .sort("c", "i")
              .collect())


def commodity__tier_ann(source: "InputSource") -> pl.DataFrame:
    """Distinct ``(c, i)`` pairs from the annual price ladder.

    Schema: ``[c, i]``.  ``commodity.price_ladder_annual`` is a depth-2 Map(tier → {price, quantity})
    (the same ladder in every model period) OR a depth-3 Map(period → tier → {price, quantity}); either
    way every tier of every commodity that authors this parameter is included, independently of the
    active solve's periods (the depth-2 form's per-period cross-join is the emit's job, not this
    membership projection's).
    """
    return _commodity_tier_pairs(source, "price_ladder_annual")


def commodity__tier_cum(source: "InputSource") -> pl.DataFrame:
    """Distinct ``(c, i)`` pairs from the cumulative price ladder, of every period that lists them."""
    return _commodity_tier_pairs(source, "price_ladder_cumulative")
