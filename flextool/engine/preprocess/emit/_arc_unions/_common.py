"""The CSV readers and frame builders shared by the arc-union writers."""
from __future__ import annotations

from pathlib import Path

import polars as pl


# ---------------------------------------------------------------------------
# CSV I/O — same conventions as the sibling emit/_*.py modules.
# ---------------------------------------------------------------------------

# Provider-aware open helper — re-exported from the shared module.
# Step 2.5 Phase B collapsed the local copy that carried a disk-fallback
# arm; cascade code uses the Provider-only shim.

from flextool.engine.preprocess._provider_io import (  # noqa: E402
    _provider_key,
)


def _cell_str(value: "object | None") -> str:
    """Reproduce a ``csv.reader`` cell string for a native frame value.

    ``DataFrame.write_csv`` renders ``null`` as the empty string and every
    other scalar as its textual form; ``csv.reader`` then reads those
    strings back.  Mirror that here so dict/set keys and string
    comparisons stay byte-identical to the legacy CSV round-trip.
    """
    return "" if value is None else str(value)


def _read_csv(path: Path, columns: list[str],
              *,
              provider: "object | None" = None) -> pl.DataFrame:
    """Provider-only — Step 2.5 Phase C dropped the disk-fallback arm.

    Returns the Provider's frame sliced to *columns* with positional
    rename; returns an empty all-Utf8 frame when the Provider misses
    the key (matches legacy missing-CSV behaviour).
    """
    from flextool.engine.preprocess._provider_io import (
        _provider_lookup_positional,
    )
    seeded = _provider_lookup_positional(
        provider, _provider_key(path), path, columns,
    )
    if seeded is not None:
        return seeded
    return pl.DataFrame(
        {c: [] for c in columns}, schema={c: pl.Utf8 for c in columns},
    )


def _drop_blank_rows(df: pl.DataFrame, required_cols: list[str]) -> pl.DataFrame:
    expr = pl.col(required_cols[0]) != ""
    for c in required_cols[1:]:
        expr = expr & (pl.col(c) != "")
    return df.filter(expr)


def _read_n_col_rows(path: Path, columns: list[str],
                      *,
                      provider: "object | None" = None) -> list[tuple[str, ...]]:
    """Read a CSV as a list of tuples preserving CSV row order.

    Mirrors the legacy ``_read_n_col`` helper — used where the legacy
    code iterates a list (not a set) to drive deterministic dedupe via
    ``dict.fromkeys``.
    """
    df = _read_csv(path, columns, provider=provider)
    df = _drop_blank_rows(df, columns)
    return list(df.iter_rows())


def _read_singles_list(path: Path,
                        *,
                        provider: "object | None" = None) -> list[str]:
    """Read column 0 of a small CSV into a list (preserves CSV order)."""
    return [
        r[0] for r in _read_n_col_rows(path, ["c0"], provider=provider)
    ]


def _rows_to_frame_2(rows: list[tuple[str, str]],
                     cols: tuple[str, str]) -> pl.DataFrame:
    return pl.DataFrame(
        {cols[0]: [r[0] for r in rows], cols[1]: [r[1] for r in rows]},
        schema={cols[0]: pl.Utf8, cols[1]: pl.Utf8},
    )


def _rows_to_frame_3(rows: list[tuple[str, str, str]],
                     cols: tuple[str, str, str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            cols[0]: [r[0] for r in rows],
            cols[1]: [r[1] for r in rows],
            cols[2]: [r[2] for r in rows],
        },
        schema={c: pl.Utf8 for c in cols},
    )


# ===========================================================================
# Phase 1 follow-up 5 — small_set_derivations + arc-union small writers
# ===========================================================================

# Helpers used by the small writers below.  These are byte-for-byte parity
# with the legacy ``_read_singles`` / ``_read_pairs`` / ``_write_csv``
# helpers in ``process_arc_unions``; we keep them local to this module
# rather than reaching into the legacy module so the native port has no
# transitive import from preprocessing.


def _read_singles_csv(path: Path,
                       *,
                       provider: "object | None" = None) -> list[str]:
    df = provider.get(_provider_key(path))
    if df is None:
        return []
    out: list[str] = []
    for row in df.iter_rows():
        if not row:
            continue
        c0 = _cell_str(row[0])
        if c0:
            out.append(c0)
    return out


def _read_pairs_csv(path: Path,
                     *,
                     provider: "object | None" = None) -> list[tuple[str, str]]:
    df = provider.get(_provider_key(path))
    if df is None:
        return []
    out: list[tuple[str, str]] = []
    for row in df.iter_rows():
        if len(row) >= 2:
            c0, c1 = _cell_str(row[0]), _cell_str(row[1])
            if c0 and c1:
                out.append((c0, c1))
    return out


def _read_n_col_csv(path: Path, n: int,
                     *,
                     provider: "object | None" = None) -> list[tuple[str, ...]]:
    df = provider.get(_provider_key(path))
    if df is None:
        return []
    out: list[tuple[str, ...]] = []
    for row in df.iter_rows():
        if len(row) >= n:
            cells = tuple(_cell_str(row[i]) for i in range(n))
            if all(cells):
                out.append(cells)
    return out


def _rows_to_frame(rows, header: tuple[str, ...]) -> pl.DataFrame:
    """Build an all-Utf8 ``pl.DataFrame`` from rows + a header tuple.

    Header becomes column names; each tuple element a string cell.
    Uses column-of-tuples projection so empty-row frames still carry
    the requested schema.
    """
    n = len(header)
    cols: list[list[str]] = [[] for _ in range(n)]
    for r in rows:
        for i in range(n):
            cols[i].append(r[i])
    return pl.DataFrame(
        {header[i]: cols[i] for i in range(n)},
        schema={h: pl.Utf8 for h in header},
    )
