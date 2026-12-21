"""The frame-cell helper shared by the period-parameter families."""
from __future__ import annotations

import polars as pl


def _utf8_frame(columns: dict[str, list[str]]) -> pl.DataFrame:
    """Build an all-Utf8 ``pl.DataFrame`` from column-name → string-list.

    All columns (including ``value``) are stored as ``Utf8`` so the
    legacy ``f"...,{repr(v)}\\n"`` byte-emission round-trips identically
    through ``pl.DataFrame.write_csv``.  See
    :mod:`._chain_params._ed_value_frame` for the rationale on
    using ``repr(v)`` directly rather than coercing to ``float`` first.
    """
    schema = {name: pl.Utf8 for name in columns}
    return pl.DataFrame(columns, schema=schema)
