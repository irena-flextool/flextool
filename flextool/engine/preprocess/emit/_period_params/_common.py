"""The frame-cell helpers and CSV readers shared by the period-parameter families."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import (
    _cell_str,
    _provider_key,
)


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


# ---------------------------------------------------------------------------
# Shared CSV readers (mirror legacy helpers byte-for-byte).
# ---------------------------------------------------------------------------


def _read_singles(path: Path,
                  *, provider: "object | None" = None) -> list[str]:
    df = provider.get(_provider_key(path))
    if df is None:
        return []
    out: list[str] = []
    for row in df.iter_rows():
        c0 = _cell_str(row[0]) if row else ""
        if c0:
            out.append(c0)
    return out


