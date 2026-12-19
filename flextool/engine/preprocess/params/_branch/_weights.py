"""Branch weights and the dispatch non-anticipativity gate: ``pd_branch_weight`` / ``pdt_branch_weight``,
``dt_non_anticipativity``, ``period_branch_full``, and their collect-at-boundary Param / frame helpers.

Part of :mod:`flextool.engine.preprocess.params._branch` (see the package docstring).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._axis_enums import (
    alias_to_axis,
    cast_dim,
    schema_dtype,
)
from flextool.engine.preprocess.params._branch._readers import (
    _empty_lf,
    _enums,
    fan_period_labels,
    first_timesteps_lf,
    period_branch_pairs_lf,
    period_in_use_set_lf,
    plan_timesteps_lf,
    _provider_get,
    realized_dispatch_lf,
    solve_branch_weights_lf,
    steps_in_use_lf,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# pd_branch_weight / pdt_branch_weight — lazy normalisation
# ---------------------------------------------------------------------------


def pd_branch_weight_lf(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.LazyFrame:
    """Per-period branch weight (lazy) — full multi-branch cascade.

    Mirrors flextool's
    ``preprocessing/period_calculated_params.py:write_branch_weights:364-451``
    pd loop::

        pd_branch_weight[d] = w[d] / sum w[b] over branches b such that
            (d2, b) ∈ period__branch
            AND (b, ts) ∈ period__time_first
            AND (d, ts) ∈ period__time_first    (same first-step as d)
            AND (d2, d) ∈ period__branch        (same parent)

    The (d2, b) pair iteration deliberately counts a branch ``b`` once
    per parent ``d2`` it shares with ``d`` (so multi-parent siblings
    contribute to the denominator multiple times — matching the .mod's
    ``sum {d2, b in period__branch}`` semantics).

    Defaults to ``1.0`` per realised period when ``period__branch`` is
    silent (deterministic fixtures).

    Returns a lazy ``(d, value)`` frame.  Empty frame when no
    ``period_in_use`` rows exist.
    """
    pb = period_branch_pairs_lf(workdir, ctx=ctx, provider=provider).collect()
    piu = period_in_use_set_lf(workdir, source, active_solve, ctx=ctx,
                               provider=provider).collect()
    if piu.height == 0:
        return _empty_lf({"d": pl.Utf8, "value": pl.Float64})
    if pb.height == 0:
        # Deterministic fallback: 1.0 per realised period.
        return (piu.lazy()
                  .select(pl.col("d"))
                  .with_columns(value=pl.lit(1.0))
                  .sort("d"))
    bw = solve_branch_weights_lf(workdir, ctx=ctx, provider=provider).collect()
    ft = first_timesteps_lf(workdir, provider=provider).collect()
    # weights mapping with fallback 1.0 (mirrors flextool's
    # ``branch_weight.get(b, 1.0)``).
    w_lookup = {row["b"]: float(row["w"]) for row in bw.iter_rows(named=True)
                if row["w"] is not None}

    # Build the parent set: pb_set = frozenset((d2, b)).
    pb_set = {(row["d"], row["b"]) for row in pb.iter_rows(named=True)}
    # Forecasts-only cohort rule (R2/W7, unconditional) — a PHANTOM period is a
    # trunk self-row ``(d, d) ∈ pb`` that ALSO fans out to ≥1 forecast member
    # ``(d, b), b ≠ d``.  The stochastic fan is forecasts-only (Σ=1), so the
    # phantom trunk carries NO probability mass: it is skipped from every
    # denominator and emits weight 0; the forecast members renormalise among
    # themselves.  A trunk with NO fan member is a genuine pre-reveal cohort-of-
    # one (or a deterministic period) and is NOT phantom → it stays 1.0 (the
    # ``has_fan`` guard).  This is the W4d-A exclusion made unconditional (no
    # ``dispatch_realization_method`` marker) and extended to the invest weight.
    phantom = fan_period_labels(pb_set)
    # times_with_first[ts] = {b : (b, ts) ∈ first_ts}
    first_ts_map = {row["d"]: row["ts"] for row in ft.iter_rows(named=True)}
    times_with_first: dict[str, set[str]] = {}
    for d, ts in first_ts_map.items():
        times_with_first.setdefault(ts, set()).add(d)

    def w(b: str) -> float:
        return w_lookup.get(b, 1.0)

    rows: list[tuple[str, float]] = []
    period_list = piu["d"].to_list()
    for d in period_list:
        if d in phantom:
            # A period label has no steps (no first timestep) but keeps its weight-0 row.
            rows.append((d, 0.0))
            continue
        ts = first_ts_map.get(d)
        if ts is None:
            continue
        branches_at_ts = times_with_first.get(ts, set())
        denom = 0.0
        # Iterate (d2, b) pairs (mirrors mod's ``sum {d2, b in pb}``)
        for row in pb.iter_rows(named=True):
            d2, b = row["d"], row["b"]
            if b not in branches_at_ts:
                continue
            if (d2, d) not in pb_set:
                continue
            if b in phantom:
                continue
            denom += w(b)
        if denom == 0.0:
            continue
        rows.append((d, w(d) / denom))
    if not rows:
        return _empty_lf({"d": pl.Utf8, "value": pl.Float64})
    out = pl.DataFrame(rows, schema={"d": schema_dtype(_enums, "d"),
                                       "value": pl.Float64},
                       orient="row").sort("d")
    return out.lazy()


def pdt_branch_weight_lf(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    dt: pl.DataFrame | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.LazyFrame:
    """Per-(d, t) branch weight (lazy) — full multi-branch cascade.

    Mirrors flextool's
    ``preprocessing/period_calculated_params.py:write_branch_weights:364-451``
    pdt loop::

        pdt_branch_weight[d, t] = w[d] / sum w[b] over branches b such that
            (d2, b) ∈ period__branch
            AND (b, t) ∈ dt
            AND (d2, d) ∈ period__branch

    The output is dense over ``dt`` (the flex_data loaders' cascade
    overrides any helper output with a dt × value left-join, so we
    must supply at least every (d, t) in dt).  When no
    ``period__branch`` rows are present, defaults to 1.0 per (d, t).

    The denominator-zero rows fall through to 1.0 so dense semantics
    are preserved (matching the flex_data loaders' coalesce default).

    Returns a lazy ``(d, t, value)`` frame.
    """
    schema = {"d": schema_dtype(_enums, "d"),
              "t": schema_dtype(_enums, "t"),
              "value": pl.Float64}
    if dt is None or dt.height == 0:
        # Fall back to steps_in_use as the dense domain.
        dt_lf = steps_in_use_lf(workdir, provider=provider).collect()
        if dt_lf.height == 0:
            return _empty_lf(schema)
        dt_pairs_df = dt_lf
    else:
        dt_pairs_df = dt.select("d", "t").unique()
    pb = period_branch_pairs_lf(workdir, ctx=ctx, provider=provider).collect()
    if pb.height == 0:
        # Default 1.0 per (d, t).
        return (dt_pairs_df.lazy()
                  .select(cast_dim(pl.col("d"), _enums, "d"),
                          cast_dim(pl.col("t"), _enums, "t"))
                  .with_columns(value=pl.lit(1.0))
                  .sort("d", "t"))
    bw = solve_branch_weights_lf(workdir, ctx=ctx, provider=provider).collect()
    w_lookup = {row["b"]: float(row["w"]) for row in bw.iter_rows(named=True)
                if row["w"] is not None}
    pb_set = {(row["d"], row["b"]) for row in pb.iter_rows(named=True)}
    # Forecasts-only cohort rule (R2, unconditional) — see
    # :func:`pd_branch_weight_lf`.  A PHANTOM period (``(d, d) ∈ pb`` that also
    # fans out to a forecast member) carries no probability mass: emit 0 and
    # skip it from every forecast denominator.  Applied unconditionally (no
    # ``dispatch_realization_method`` marker); a lone pre-reveal / deterministic
    # trunk has no fan member and is NOT phantom → stays 1.0.
    phantom = fan_period_labels(pb_set)
    # branches_for_t[t] = {b : (b, t) ∈ dt} — derived from the dt set.
    # Mirrors flextool's ``branches_for_t`` from steps_in_use rows.
    branches_for_t: dict[str, set[str]] = {}
    dt_pairs: list[tuple[str, str]] = []
    for r in dt_pairs_df.iter_rows(named=True):
        d, t = str(r["d"]), str(r["t"])
        dt_pairs.append((d, t))
        branches_for_t.setdefault(t, set()).add(d)

    def w(b: str) -> float:
        return w_lookup.get(b, 1.0)

    rows: list[tuple[str, str, float]] = []
    pb_iter = list(pb.iter_rows(named=True))
    for d, t in dt_pairs:
        if d in phantom:
            # A label's step that none of its forecasts has (a split realization roll: the label dispatches its
            # jump on the realized data) is a cohort of one: weight 1; else the forecasts carry the mass: 0.
            shared = any((d, b) in pb_set for b in branches_for_t.get(t, ()) if b != d)
            rows.append((d, t, 0.0 if shared else 1.0))
            continue
        branches_with_t = branches_for_t.get(t, set())
        denom = 0.0
        for row in pb_iter:
            d2, b = row["d"], row["b"]
            if b not in branches_with_t:
                continue
            if (d2, d) not in pb_set:
                continue
            if b in phantom:
                # Exclude the phantom trunk from the forecast denominator.
                continue
            denom += w(b)
        if denom == 0.0:
            # Dense semantics — fall through to 1.0.
            rows.append((d, t, 1.0))
        else:
            rows.append((d, t, w(d) / denom))
    if not rows:
        return _empty_lf(schema)
    out = pl.DataFrame(rows, schema=schema, orient="row").sort("d", "t")
    return out.lazy()


# ---------------------------------------------------------------------------
# dt_non_anticipativity — (d, t) realised-dispatch ∪ fix-storage-timesteps
# ---------------------------------------------------------------------------


def dt_non_anticipativity_lf(workdir: Path | None,
                              *, provider: "object | None" = None) -> pl.LazyFrame:
    """Read ``dt_non_anticipativity`` lazily as ``(d, t)``.

    Slice G (F1) — the operational non-anticipativity set is now the
    single source of truth materialised by
    ``_per_solve.emit_per_solve_sets`` as
    ``solve_data/dt_non_anticipativity_set.csv``, driven by the solve's
    window (``SolveConfig.operational_window_for``):

    * unset window  -> the committed window, ``realized_dispatch ∪
      committed_in_fan ∪ fix_storage`` (a dispatch solve);
    * empty window  -> a header-only (present-but-empty) CSV -> the
      model's ``if dtna.height == 0: return`` (``model/core/``) skips ALL
      four families -> operations free from t0 (an investment solve).

    The four ``non_anticipativity_*`` constraints fire on this set
    (storage_use, online_int, online_lin, reserve).  This reader sorts,
    so the CSV's row-order is irrelevant to byte-parity.

    Defensive fallback: when the set CSV is absent from the Provider
    (older snapshots / direct callers that never ran per-solve emit),
    recompute the legacy ``realized_dispatch ∪ fix_storage`` union so
    behaviour is unchanged.
    """
    schema = {"d": schema_dtype(_enums, "d"),
              "t": schema_dtype(_enums, "t")}
    if workdir is None:
        return _empty_lf(schema)
    # Authoritative set CSV (emitted every solve; may be header-only).
    p = Path(workdir) / "solve_data" / "dt_non_anticipativity_set.csv"
    df = _provider_get(provider, p)
    if df is not None:
        # Present -> the window has already been resolved into this file.
        # Empty-but-present -> empty window -> operations free from t0.
        if df.height == 0:
            return _empty_lf(schema)
        cols = df.columns
        d_col = "period" if "period" in cols else cols[0]
        t_col = ("step" if "step" in cols else
                 ("time" if "time" in cols else cols[1]))
        return (df.lazy()
                  .select(alias_to_axis(d_col, "d"),
                          alias_to_axis(t_col, "t"))
                  .unique()
                  .sort("d", "t"))
    # Defensive fallback — recompute the legacy union.
    rd = realized_dispatch_lf(workdir, provider=provider).collect()
    fs = plan_timesteps_lf(workdir, provider=provider).collect()
    if rd.height == 0 and fs.height == 0:
        return _empty_lf(schema)
    parts: list[pl.LazyFrame] = []
    if rd.height > 0:
        parts.append(rd.lazy())
    if fs.height > 0:
        parts.append(fs.lazy())
    return pl.concat(parts).unique().sort("d", "t")


# ---------------------------------------------------------------------------
# period_branch_full / period_in_use_set — exposed as Param-side frames
# ---------------------------------------------------------------------------


def period_branch_full_lf(workdir: Path | None,
                           *, provider: "object | None" = None) -> pl.LazyFrame:
    """The unfiltered ``period__branch.csv`` as ``(d, b)`` lazy.

    Distinct from the existing ``period_branch`` rolling-handoff field
    (which renames columns to ``d_upper`` / ``d``).  This is the raw
    anchor → sibling map consumed by the model layer's
    non-anticipativity constraints.
    """
    return period_branch_pairs_lf(workdir, provider=provider).select("d", "b")


# ---------------------------------------------------------------------------
# Public Param helpers (collect-at-boundary)
# ---------------------------------------------------------------------------


def pd_branch_weight_param(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> Param | None:
    """Public ``pd_branch_weight`` :class:`Param` builder.

    Returns ``None`` when no realised periods are available (matches
    the ``apply_derived_g`` skip-on-None contract).
    """
    df = pd_branch_weight_lf(workdir, source, active_solve,
                              ctx=ctx, provider=provider).collect()
    if df.height == 0:
        return None
    return Param(("d",), df)


def pdt_branch_weight_param(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    dt: pl.DataFrame | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> Param | None:
    """Public ``pdt_branch_weight`` :class:`Param` builder."""
    df = pdt_branch_weight_lf(workdir, source, active_solve, dt,
                                ctx=ctx, provider=provider).collect()
    if df.height == 0:
        return None
    return Param(("d", "t"), df)


def dt_non_anticipativity_df(workdir: Path | None,
                              *, provider: "object | None" = None,
                              ) -> pl.DataFrame | None:
    """Public ``dt_non_anticipativity`` plain-DataFrame builder."""
    df = dt_non_anticipativity_lf(workdir, provider=provider).collect()
    if df.height == 0:
        return None
    return df


def period_branch_full_df(workdir: Path | None,
                           *, provider: "object | None" = None,
                           ) -> pl.DataFrame | None:
    """Public ``period_branch_full`` plain-DataFrame builder."""
    df = period_branch_full_lf(workdir, provider=provider).collect()
    if df.height == 0:
        return None
    return df


def period_in_use_set_df(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.DataFrame | None:
    """Public ``period_in_use_set`` plain-DataFrame builder."""
    df = period_in_use_set_lf(workdir, source, active_solve,
                                ctx=ctx, provider=provider).collect()
    if df.height == 0:
        return None
    return df
