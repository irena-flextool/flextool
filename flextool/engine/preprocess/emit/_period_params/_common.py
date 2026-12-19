"""The frame-cell helpers and CSV readers shared by the period-parameter families."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import (
    _provider_key,
)


def _cell_str(value: "object | None") -> str:
    """Reproduce a ``csv.reader`` cell string for a native frame value.

    ``DataFrame.write_csv`` renders ``null`` as the empty string and every
    other scalar as its textual form; ``csv.reader`` then reads those
    strings back.  Mirror that here so dict keys / structural string
    columns stay byte-identical to the legacy CSV round-trip — ``None`` →
    ``""`` (skipped by the original truthiness guards) while a literal
    ``"0"`` is kept.  ``provider.get`` returns DATA rows only (no header
    row to skip); an empty / missing frame yields the same empty output
    the legacy loop produced.
    """
    return "" if value is None else str(value)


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


def _read_pairs(path: Path,
                *, provider: "object | None" = None) -> list[tuple[str, str]]:
    df = provider.get(_provider_key(path))
    if df is None:
        return []
    out: list[tuple[str, str]] = []
    for row in df.iter_rows():
        if len(row) < 2:
            continue
        c0, c1 = _cell_str(row[0]), _cell_str(row[1])
        if c0 and c1:
            out.append((c0, c1))
    return out


def _read_pairs_to_dict(path: Path, key_col: int,
                        *, provider: "object | None" = None,
                        ) -> dict[str, list[str]]:
    """Generic two-col CSV → ``key_col → list[other_col]``."""
    out: dict[str, list[str]] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    other_col = 1 - key_col
    for row in df.iter_rows():
        if len(row) < 2:
            continue
        c0, c1 = _cell_str(row[0]), _cell_str(row[1])
        if c0 and c1:
            cells = (c0, c1)
            out.setdefault(cells[key_col], []).append(cells[other_col])
    return out


def _read_triples(path: Path,
                  *, provider: "object | None" = None,
                  ) -> list[tuple[str, str, str]]:
    df = provider.get(_provider_key(path))
    if df is None:
        return []
    out: list[tuple[str, str, str]] = []
    for row in df.iter_rows():
        if len(row) < 3:
            continue
        c0, c1, c2 = _cell_str(row[0]), _cell_str(row[1]), _cell_str(row[2])
        if c0 and c1 and c2:
            out.append((c0, c1, c2))
    return out
