"""Shared helpers of the projections: the entity-union cast and the tolerant ``source`` reads.

Part of :mod:`flextool.engine.preprocess.params._projection` (see the package docstring).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl


if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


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


def _try_param_in_map_order(source: "InputSource", entity_class: str,
                            parameter_name: str) -> pl.DataFrame | None:
    """:func:`_try_param` with each entity's rows in its value's own order (the reader's
    ``parameter_in_map_order``; a source without it gives its frames in that order)."""
    fn = getattr(source, "parameter_in_map_order", None) or source.parameter
    try:
        df = fn(entity_class, parameter_name)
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
