"""The row index of the outputs: the provider lookup, the realized (period, time) / period loaders, the
canonical period and step orders, and the roll-level solve name.

Part of :mod:`flextool.process_outputs.read_highs_solution` (see the package docstring).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence, TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from flextool.engine.preprocess.flex_data import FlexData


# ---------------------------------------------------------------------------
# Provider-aware lookup helper — Provider-first, then ``None`` (caller
# falls back to its own disk read).  Provider key uses the
# parent-qualified convention (``"<parent>/<basename>"`` without
# ``.csv``).

def _provider_lookup(provider: "object | None", path: "Path | str"):
    """Return the polars frame for *path* sourced from the Provider, or
    ``None`` when the Provider doesn't carry it (caller falls back to
    its own disk read).
    """
    p = Path(path)
    parent = p.parent.name
    stem = p.stem
    name = f"{parent}/{stem}" if parent else stem
    if provider is not None and provider.has(name):
        return provider.get(name)
    return None


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _load_realized_set(
    realized_dispatch_csv: Path | str | None,
    *,
    provider: "object | None" = None,
) -> set[tuple[str, str]] | None:
    """Return ``{(period, time), …}`` from the provider's ``realized_dispatch`` frame, or None.

    Used for O(1) membership checks in :func:`extract_variable`.  For
    synthesis of empty-frame row order (which must match the canonical
    iteration order in phase-1 printfs), use
    :func:`_load_realized_list` instead — an ordered variant.

    Item 163: ``realized_dispatch_csv`` is a key selector only (its
    ``<parent>/<stem>`` names the provider key) — no disk read.  A
    ``None`` provider or a missing key gives ``None`` (caller treats
    every (period, time) as realized).
    """
    if realized_dispatch_csv is None:
        return None
    seeded = _provider_lookup(provider, realized_dispatch_csv)
    if seeded is None:
        return None
    period_col = "period"
    time_col = "step" if "step" in seeded.columns else "time"
    return set(zip(
        seeded[period_col].cast(str).to_list(),
        seeded[time_col].cast(str).to_list(),
    ))


def _load_realized_list(
    realized_dispatch_csv: Path | str | None,
    *,
    provider: "object | None" = None,
) -> list[tuple[str, str]] | None:
    """Return ``[(period, time), …]`` from the provider's ``realized_dispatch`` frame, in frame order.

    The frame's row order matches the canonical
    ``for {(d, t) in dt_realize_dispatch}`` iteration order that every
    dt-indexed phase-1 printf used — so synthesizing empty-frame rows
    in this order reproduces the CSV-read parameter's row order exactly.

    Item 163: key selector only, no disk read (see :func:`_load_realized_set`).
    """
    if realized_dispatch_csv is None:
        return None
    seeded = _provider_lookup(provider, realized_dispatch_csv)
    if seeded is None:
        return None
    period_col = "period"
    time_col = "step" if "step" in seeded.columns else "time"
    return list(zip(
        seeded[period_col].cast(str).to_list(),
        seeded[time_col].cast(str).to_list(),
    ))


def _load_realized_periods(
    realized_periods_csv: Path | str | None,
    *,
    provider: "object | None" = None,
) -> set[str] | None:
    """Return ``{period, …}`` from the provider's frame at *realized_periods_csv*'s key, or None.

    Item 163: key selector only, no disk read."""
    if realized_periods_csv is None:
        return None
    seeded = _provider_lookup(provider, realized_periods_csv)
    if seeded is None:
        return None
    return set(seeded["period"].cast(str).to_list())


def _load_realized_invest_periods_list(
    realized_periods_csv: Path | str | None,
    *,
    provider: "object | None" = None,
) -> list[str] | None:
    """Return the roll's realized-INVEST ``[period, …]`` in source order.

    Canonical row source for the investment-axis variables
    (``v_invest`` / ``v_divest``).  Sourced from the in-memory provider frame
    (``solve_data/realized_invest_periods_of_current_solve``) — item 163: no disk
    fallback.  Returns the (possibly EMPTY) ordered period list when the
    source is present — an empty list means this roll realizes no
    investment, so the variable extractor must emit no rows for it.
    Returns ``None`` only when no source is available at all (a ``None``
    provider or a missing key), signalling the caller to fall back to the
    dispatch-axis canonical order (e.g. single-solve fixtures that never
    emit the invest-period set).
    """
    if realized_periods_csv is None:
        return None
    seeded = _provider_lookup(provider, realized_periods_csv)
    if seeded is None:
        return None
    return list(seeded["period"].cast(str).to_list())


def _name_regex(var_name: str) -> re.Pattern[str]:
    """Return a compiled regex matching ``<var_name>[...]``."""
    return re.compile(rf"^{re.escape(var_name)}\[(.+)\]$")


def _load_canonical_dt_order(
    solve_name: str,
    *,
    flex_data: "FlexData | None" = None,
) -> list[tuple[str, str]] | None:
    """Return ``[(period, time), …]`` in the canonical iteration order, or ``None``.

    Item 163: the work folder is never read here any more.  The source is the
    in-memory ``flex_data.realized_dispatch`` (already a polars frame of
    ``(period, step)``) — the cascade's authoritative per-roll dispatch order,
    which every dt-indexed output follows.  ``None`` (no ``flex_data``, or
    ``flex_data.realized_dispatch`` not populated this roll) means the caller
    falls back to its own ``realized_dispatch_csv``-keyed provider lookup
    (:func:`_load_realized_list`) or, failing that, the defensive first-
    appearance order in :func:`extract_variable`.
    """
    if flex_data is not None and getattr(flex_data, "realized_dispatch", None) is not None:
        try:
            rd = flex_data.realized_dispatch
            cols = rd.columns
            time_col = "step" if "step" in cols else ("time" if "time" in cols else cols[1])
            return list(zip(
                rd["period"].cast(str).to_list(),
                rd[time_col].cast(str).to_list(),
            ))
        except Exception:  # noqa: BLE001
            pass
    return None


def _fan_labels(flex_data) -> set[str]:
    """The period labels of the solve's stochastic fans (``fan_period_labels`` of ``period_branch_full``)."""
    pbf = getattr(flex_data, "period_branch_full", None) if flex_data is not None else None
    if pbf is None or pbf.height == 0:
        return set()
    from flextool.engine.preprocess.params._branch import fan_period_labels
    return fan_period_labels({(str(a), str(b)) for a, b in zip(pbf["d"].to_list(), pbf["b"].to_list())})


def _invest_branch_periods(flex_data, realized_invest: list[str]) -> list[str]:
    """The forecast branch periods ``b ≠ d`` of ``period_branch_full`` whose period ``d`` is in
    ``realized_invest``, in the frame's order; empty for a deterministic solve."""
    pbf = getattr(flex_data, "period_branch_full", None) if flex_data is not None else None
    if pbf is None or pbf.height == 0:
        return []
    keep = set(realized_invest)
    out: list[str] = []
    for a, b in zip(pbf["d"].cast(str).to_list(), pbf["b"].cast(str).to_list()):
        if a in keep and b != a and b not in out:
            out.append(b)
    return out


def _load_canonical_d_order(
    solve_name: str,
    *,
    flex_data: "FlexData | None" = None,
) -> list[str] | None:
    """Return ``[period, …]`` in the canonical iteration order, or ``None``.

    Item 163: no disk fallback.  Derives the ordered distinct period list
    from the in-memory ``flex_data.realized_dispatch`` when populated this
    roll; ``None`` otherwise (see :func:`_load_canonical_dt_order`).
    """
    if flex_data is not None and getattr(flex_data, "realized_dispatch", None) is not None:
        try:
            rd = flex_data.realized_dispatch
            seen: list[str] = []
            seen_set: set[str] = set()
            for p in rd["period"].cast(str).to_list():
                if p not in seen_set:
                    seen.append(p)
                    seen_set.add(p)
            return seen
        except Exception:  # noqa: BLE001
            pass
    return None


def _row_index_names(*, has_period: bool, has_time: bool) -> list[str]:
    if not has_period:
        return ["solve"]
    if has_time:
        return ["solve", "period", "time"]
    return ["solve", "period"]


def _empty_columns(col_names: Sequence[str]) -> pd.Index:
    if len(col_names) >= 2:
        return pd.MultiIndex.from_tuples([], names=list(col_names))
    return pd.Index([], name=col_names[0])


def _actual_solve_name(fallback: str, *, provider: "object | None" = None) -> str:
    """Return the roll-level solve name from the provider's ``solve_data/solve_current`` frame.

    In rolling-window scenarios, ``solver.run(complete_solve[solve])`` is
    invoked with the PARENT solve name (the ``complete_solve``) while
    every per-solve frame stores the child ROLL name under its ``solve``
    column (the set ``solve_current`` in the retired GMPL model).  When
    filtering those frames or emitting rows whose format the model
    produced, use the ROLL name — otherwise Python output won't line up
    with the model's.

    Item 163: ``provider`` is the sub-solve's in-memory source; there is no
    disk fallback.  A ``None`` provider or a missing/empty key gives
    ``fallback`` (the ``complete_solve`` name the caller already has).
    """
    seeded = _provider_lookup(provider, "solve_data/solve_current.csv")
    if seeded is None or seeded.height == 0 or len(seeded.columns) == 0:
        return fallback
    return str(seeded[0, 0])
