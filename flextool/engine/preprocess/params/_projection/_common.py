"""Shared helpers of the projections: the entity-union cast and the tolerant ``source`` reads.

Part of :mod:`flextool.engine.preprocess.params._projection` (see the package docstring).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import (
    cast_dim,
    get_global_axis_enums,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


def _to_e(expr: pl.Expr) -> pl.Expr:
    """Cast *expr* to the entity-union (``e``) axis enum if active.

    Used at ``pl.col("p").alias("source"/"sink")`` sites where a
    process-typed column is reused as an entity-union slot.  Without
    the cast, ``vertical_relaxed`` concat downstream raises
    ``SchemaError: failed to determine supertype of enum and enum``.
    """
    return cast_dim(expr, get_global_axis_enums(), "e")


# ---------------------------------------------------------------------------
# Helpers for the common shape of "rename source to polar_high column names"
# ---------------------------------------------------------------------------

def _empty(schema: dict[str, type[pl.DataType]]) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def _try_param(source: "InputSource", entity_class: str,
                parameter_name: str) -> pl.DataFrame | None:
    """Return ``source.parameter(...)`` or ``None`` if unknown / empty."""
    try:
        df = source.parameter(entity_class, parameter_name)
    except KeyError:
        return None
    if df.height == 0:
        return None
    return df


def _try_entities(source: "InputSource", entity_class: str) -> pl.DataFrame | None:
    try:
        df = source.entities(entity_class)
    except KeyError:
        return None
    if df.height == 0:
        return None
    return df
