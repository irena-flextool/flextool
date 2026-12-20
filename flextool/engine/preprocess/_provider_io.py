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


def _provider_get(provider, path: "Path | str", *, nonempty: bool = False) -> "pl.DataFrame | None":
    """The provider's frame for ``path``, or None when the provider is missing or lacks it — and, with
    ``nonempty``, when the frame has no rows."""
    key = _provider_key(path)
    if provider is None or not provider.has(key):
        return None
    df = provider.get(key)
    if df is None or (nonempty and df.height == 0):
        return None
    return df


def _provider_column(provider, path: "Path | str", col_in: str, col_out: str) -> "pl.DataFrame | None":
    """The one-column frame of ``path``'s ``col_in`` renamed to ``col_out``; None when missing or empty."""
    df = _provider_get(provider, path, nonempty=True)
    if df is None:
        return None
    if col_in in df.columns and col_in != col_out:
        df = df.rename({col_in: col_out})
    return df.select(col_out)


def _provider_has_key(provider, path: "Path | str") -> bool:
    """Provider-only existence check.  Returns ``True`` iff the live
    :class:`FlexDataProvider` carries the artefact for *path* (under
    its canonical name); ``False`` when *provider* is ``None`` or the
    key is missing.  The disk-fallback arm was removed in Step 2.5 —
    cascade modules consume frames exclusively from the Provider.
    """
    if provider is None:
        return False
    return provider.has(_provider_key(path))


def _provider_frame(provider, path: "Path | str") -> "pl.DataFrame":
    """Provider-only read.  Returns the frame for *path* (under its
    canonical key) from the Provider.  Caller must guard with
    :func:`_provider_has_key` first; calling with ``provider=None``
    raises :class:`ValueError`.
    """
    if provider is None:
        raise ValueError(
            "_provider_frame requires a FlexDataProvider; guard with "
            "_provider_has_key first."
        )
    return provider.get(_provider_key(path))


def _drop_blank_rows(df: pl.DataFrame, required_cols: list[str]) -> pl.DataFrame:
    """*df* without the rows that hold an empty string in any of *required_cols*."""
    expr = pl.col(required_cols[0]) != ""
    for c in required_cols[1:]:
        expr = expr & (pl.col(c) != "")
    return df.filter(expr)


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

def _read_csv(path: Path, columns: list[str],
              *, provider: "object | None" = None) -> pl.DataFrame:
    """The first ``len(columns)`` columns of *path*'s Provider frame, renamed by position to *columns*; an empty
    all-Utf8 frame on a Provider miss.

    Step 2.5 Phase C dropped the disk-fallback arm.  The
    canonical-schema empty frame is the documented behaviour when an
    upstream writer hasn't populated *path*'s key (legacy behaviour
    for a missing on-disk CSV).
    """
    seeded = _provider_lookup_positional(
        provider, _provider_key(path), path, columns,
    )
    if seeded is not None:
        return seeded
    return pl.DataFrame(
        {c: [] for c in columns}, schema={c: pl.Utf8 for c in columns},
    )


def _read_raw_singles(path: Path,
                      *, provider: "object | None" = None) -> list[str]:
    """The first column of *path*'s frame, dropping falsy cells.  The cells are returned as the frame holds them
    (:func:`_read_singles` renders each through :func:`_cell_str` instead)."""
    df = _read_csv(path, ["v"], provider=provider)
    return [v for v in df["v"].to_list() if v]


def _read_raw_pairs(path: Path,
                    *, provider: "object | None" = None) -> list[tuple[str, str]]:
    """2-tuples of the first two columns of *path*'s frame, dropping rows with a falsy cell.  The cells are
    returned as the frame holds them (:func:`_read_pairs` renders each through :func:`_cell_str` instead)."""
    df = _read_csv(path, ["a", "b"], provider=provider)
    return [(a, b) for a, b in zip(df["a"].to_list(), df["b"].to_list())
            if a and b]


# ---------------------------------------------------------------------------
# Native-frame row readers.
#
# These read the in-memory polars frame directly from the Provider via
# ``provider.get(_provider_key(path))`` instead of round-tripping through
# CSV text (the former write-CSV + manual ``line.split(",")``
# path, which had no quoted-field handling).
#
# Type-fidelity contract — reproduce *exactly* what the legacy
# ``line.rstrip("\n").split(",")`` over a ``DataFrame.write_csv``
# serialisation would have yielded:
#
#   * Key columns (single-value entries and dict-key positions) were
#     split strings.  ``write_csv`` serialises ``null`` → ``""`` and any
#     scalar (Enum / Int / Float / Utf8) → its string form.  We coerce
#     each key cell with :func:`_cell_str` (``None`` → ``""``, else
#     ``str``) and apply the original truthiness guard to the *string*
#     form so a null cell is skipped (matching the legacy ``if parts[i]``
#     test) while a literal ``"0"`` is kept.
#   * Value columns were re-coerced with ``float(...)``.  We apply
#     ``float(...)`` to the native cell — harmless on an already-float
#     frame, necessary on an int frame, and identical to the legacy
#     ``float(str_cell)`` on a stringified-value frame.  A value that
#     cannot be parsed as a float is skipped: the legacy ``except
#     ValueError`` is widened to ``except (ValueError, TypeError)`` so a
#     native ``None`` value cell (``float(None)`` raises ``TypeError``)
#     is skipped exactly as the legacy ``float("")`` ``ValueError`` was.
#
# ``provider.get`` returns data rows only (no header), so there is no
# header row to skip; an empty / missing frame yields the same empty
# list / dict the legacy loop produced.
# ---------------------------------------------------------------------------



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


def _read_singles(path: Path,
                  *, provider: "object | None" = None) -> list[str]:
    """First-column reader → list of non-empty first-column strings."""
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


def _read_triples(path: Path,
                  *, provider: "object | None" = None) -> list[tuple[str, str, str]]:
    """First-three-column reader → list of (c0, c1, c2) with all three non-empty."""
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


def _read_n_col(path: Path, n: int,
                *, provider: "object | None" = None) -> list[tuple[str, ...]]:
    """First-*n*-column reader → list of n-tuples with every cell non-empty."""
    df = provider.get(_provider_key(path))
    if df is None:
        return []
    out: list[tuple[str, ...]] = []
    for row in df.iter_rows():
        if len(row) < n:
            continue
        cells = tuple(_cell_str(row[i]) for i in range(n))
        if all(cells):
            out.append(cells)
    return out


def _read_pairs_to_dict(path: Path, key_col: int,
                        *, provider: "object | None" = None,
                        ) -> dict[str, list[str]]:
    """Two-col frame → {row[key_col]: [row[other_col], ...]} preserving order."""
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


def _read_keyed_float(path: Path,
                      *, provider: "object | None" = None,
                      ) -> dict[str, float]:
    """Two-col frame (key, value) → {key: float}."""
    out: dict[str, float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 2:
            continue
        c0 = _cell_str(row[0])
        if c0:
            try:
                out[c0] = float(row[1])
            except (ValueError, TypeError):
                continue
    return out


def _read_keyed2_float(path: Path,
                       *, provider: "object | None" = None,
                       ) -> dict[tuple[str, str], float]:
    """Three-col frame (key1, key2, value) → {(k1, k2): float}.

    Malformed or non-numeric rows silently skipped.
    """
    out: dict[tuple[str, str], float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 3:
            continue
        c0, c1 = _cell_str(row[0]), _cell_str(row[1])
        if c0 and c1:
            try:
                out[(c0, c1)] = float(row[2])
            except (ValueError, TypeError):
                continue
    return out


def _read_keyed3_float(path: Path,
                       *, provider: "object | None" = None,
                       ) -> dict[tuple[str, str, str], float]:
    """Four-col frame (k1, k2, k3, value) → {(k1, k2, k3): float}."""
    out: dict[tuple[str, str, str], float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 4:
            continue
        c0, c1, c2 = _cell_str(row[0]), _cell_str(row[1]), _cell_str(row[2])
        if c0 and c1 and c2:
            try:
                out[(c0, c1, c2)] = float(row[3])
            except (ValueError, TypeError):
                continue
    return out


def _read_keyed4_float(path: Path,
                       *, provider: "object | None" = None) -> dict[tuple[str, str, str, str], float]:
    """Five-col frame (k1, k2, k3, k4, value) → {(k1, k2, k3, k4): float}."""
    out: dict[tuple[str, str, str, str], float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 5:
            continue
        c = [_cell_str(row[i]) for i in range(4)]
        if all(c):
            try:
                out[(c[0], c[1], c[2], c[3])] = float(row[4])
            except (ValueError, TypeError):
                continue
    return out


def _read_keyed5_float(path: Path,
                       *, provider: "object | None" = None) -> dict[tuple[str, str, str, str, str], float]:
    """Six-col frame (k1, …, k5, value) → {(k1, …, k5): float}, e.g. (entity, param, branch, time_start, time)."""
    out: dict[tuple[str, str, str, str, str], float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 6:
            continue
        c = [_cell_str(row[i]) for i in range(5)]
        if all(c):
            try:
                out[(c[0], c[1], c[2], c[3], c[4])] = float(row[5])
            except (ValueError, TypeError):
                continue
    return out



__all__ = [
    "_cell_str",
    "_emit",
    "_provider_key",
    "_provider_lookup_positional",
    "_read_csv",
    "_read_keyed2_float",
    "_read_keyed3_float",
    "_read_keyed4_float",
    "_read_keyed5_float",
    "_read_keyed_float",
    "_read_n_col",
    "_read_pairs",
    "_read_pairs_to_dict",
    "_read_singles",
    "_read_triples",
]
