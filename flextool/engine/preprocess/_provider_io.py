"""Shared Provider I/O helpers for the writer-port modules.

Post-Step-2.5 (items 17/19/20) the cascade has a single data pathway:
the :class:`FlexDataProvider` carries every frame a writer needs.
Disk reads are forbidden in cascade modules — the meta-test
``tests/engine/test_meta_provider_invariants.py`` enforces it.

These helpers therefore consult the Provider only.  When the Provider
does not carry the requested key they return ``None`` (or the caller's
sentinel) — callers tolerate the miss by returning their own empty
result.  The disk-fallback arm that used to exist for the (deleted)
``test_writer_port_phase1`` byte-parity tests was removed in Step 2.5
Phase B.

The *path* argument is retained at every helper signature so call
sites can keep using the canonical ``input/<stem>.csv`` /
``solve_data/<stem>.csv`` paths to derive the Provider key via
:func:`_provider_key`.  No I/O against the path occurs here.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl


def _emit(provider, key: str, df: pl.DataFrame) -> None:
    """Register *df* in *provider* under *key* (canonical form).

    *key* must be of the form 'parent/basename' (e.g. 'solve_data/foo').
    It is an **in-memory Provider key, not a file path** — in a normal
    run nothing is written to disk; the frame lives in the Provider's
    dict.  The path-like ``parent/basename`` form mirrors the layout
    that ``--csv-dump`` writes (``work_folder/parent/basename.csv``), so
    the key reads the same as the debug-dump path.  A trailing ``.csv``
    in *key* is cosmetic — the Provider strips it on registration — so
    consumers must query the suffix-free key.

    The Provider's bidirectional lookup (see
    :class:`FlexDataProvider.get`) resolves bare-basename consumer
    queries to the qualified key, so a single registration is
    sufficient for every consumer.
    """
    provider.put(key, df)


def _provider_key(path: "Path | str") -> str:
    """Build the canonical Provider key for *path*.

    Returns ``"<parent>/<stem>"`` when *path* has a parent dir, else the
    bare stem.  Matches the parent-qualified dual-key semantics that
    :func:`_emit` registers each frame under.
    """
    p = Path(path)
    parent = p.parent.name
    stem = p.stem
    if parent:
        return f"{parent}/{stem}"
    return stem


def _provider_lookup_positional(
    provider: "object | None",
    name: str,
    path: "Path | str",   # noqa: ARG001 — path kept for API
    columns: list[str],
):
    """Return a frame sliced to *columns* from the Provider, or ``None``.

    Resolution: if *provider* has *name*, slice its frame to the first
    ``len(columns)`` columns and rename them by position to *columns*.
    Otherwise return ``None`` so the caller falls back to its own
    empty-frame branch.  *path* is retained in the signature so call
    sites can derive the key via :func:`_provider_key`; no disk I/O
    happens here.

    Raises :class:`ValueError` when *provider* is missing.
    """
    if provider is None:
        raise ValueError(
            "_provider_lookup_positional requires a FlexDataProvider; the "
            "disk-fallback arm was removed in Step 2.5.  Plumb a provider "
            "through to the caller."
        )
    if not provider.has(name):
        return None
    df = provider.get(name)
    if df.width < len(columns):
        return None
    keep = df.columns[: len(columns)]
    out = df.select(keep)
    out.columns = columns
    return out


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


def _read_pairs(path: Path,
                *, provider: "object | None" = None) -> list[tuple[str, str]]:
    """First-two-column reader → list of (c0, c1) with both non-empty."""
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


__all__ = [
    "_cell_str",
    "_emit",
    "_provider_key",
    "_provider_lookup_positional",
    "_read_pairs",
]
