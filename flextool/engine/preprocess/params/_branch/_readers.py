"""The solve's branch inputs as lazy frames: the Provider fetch, the ``period__branch`` / branch-weight /
first-step / period-in-use / realized-dispatch / plan-step / steps-in-use readers, and the period labels of a
stochastic fan (:func:`fan_period_labels`).

Part of :mod:`flextool.engine.preprocess.params._branch` (see the package docstring).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import (
    alias_to_axis,
    cast_dim,
    rename_to_axis,
    schema_dtype,
)
from flextool.engine.preprocess._provider_io import _provider_key

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


def _provider_get(provider, path: "Path") -> "pl.DataFrame | None":
    """Provider-only fetch.  Returns ``None`` when the Provider is
    missing or doesn't carry *path*'s canonical key.
    """
    if provider is None:
        return None
    key = _provider_key(path)
    if not provider.has(key):
        return None
    return provider.get(key)

# Substrate handle for the cascade-wide axis enum vocabulary.
# Bare ``None`` here; ``cast_dim`` / ``schema_dtype`` in
# ``_axis_enums`` fall back to ``_LIVE_AXIS_ENUMS_CTX`` (the live
# ContextVar) when this is ``None``, so substrate sites pick up
# activation set by ``load_flextool`` automatically.
_enums: "dict | None" = None


# ---------------------------------------------------------------------------
# Workdir CSV readers — lazy frames
# ---------------------------------------------------------------------------


def _empty_lf(schema: dict[str, pl.DataType]) -> pl.LazyFrame:
    """Return an empty :class:`pl.LazyFrame` with the given schema."""
    return pl.DataFrame(schema=schema).lazy()


def _maybe_provider_lf(provider, path: Path,
                       rename: dict[str, str] | None = None,
                       ) -> pl.LazyFrame | None:
    """Return a lazy frame from the Provider with optional rename.

    Returns ``None`` when the Provider is missing or doesn't carry the
    canonical key for *path*.
    """
    df = _provider_get(provider, path)
    if df is None or df.height == 0:
        return None
    lf = df.lazy()
    if rename:
        # Only rename columns that actually exist (defensive against
        # column-name drift across fixture vintages).
        cols = df.columns
        applied = {k: v for k, v in rename.items() if k in cols}
        if applied:
            lf = lf.pipe(rename_to_axis, applied)
    return lf


def period_branch_pairs_lf(
    workdir: Path | None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.LazyFrame:
    """Read ``solve_data/period__branch.csv`` as a lazy ``(d, b)`` frame.

    Returns an empty frame (with the correct schema) when the file is
    absent / empty — non-stochastic fixtures' "deterministic" path.

    The ``b`` column is the *sibling branch* name (in non-stochastic
    fixtures, ``d == b`` for every row).

    Path B Cat B (WriterSnapshot top-7): when ``ctx`` is supplied, the
    cached ``ctx.period_branch`` (canonical ``[d_anchor, b]``) is
    rewritten to ``[d, b]`` lazily — avoids re-reading the CSV on every
    cascade pass.
    """
    schema = {"d": schema_dtype(_enums, "d"),
              "b": schema_dtype(_enums, "b")}
    if ctx is not None:
        pb_df = getattr(ctx, "period_branch", None)
        # ``ctx.period_branch`` is null-free: under axis Enums its loader
        # raises on a label outside the ``d_anchor`` / ``branch`` vocabulary.
        if (pb_df is not None and pb_df.height > 0
                and "d_anchor" in pb_df.columns):
            return (pb_df.lazy()
                          .select(alias_to_axis("d_anchor", "d"),
                                  cast_dim(pl.col("b"), _enums, "b"))
                          .unique(maintain_order=True))
    if workdir is None:
        return _empty_lf(schema)
    p = Path(workdir) / "solve_data" / "period__branch.csv"
    lf = _maybe_provider_lf(provider, p, rename={"period": "d", "branch": "b"})
    if lf is None:
        return _empty_lf(schema)
    return lf.select(
        cast_dim(pl.col("d"), _enums, "d"),
        cast_dim(pl.col("b"), _enums, "b"),
    ).unique(maintain_order=True)


def solve_branch_weights_lf(
    workdir: Path | None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.LazyFrame:
    """Read ``solve_data/solve_branch_weight.csv`` as ``(b, w)`` lazy.

    The flextool CSV header is either ``branch,p_branch_weight_input``
    (stochastic fixtures) or ``branch,value`` (deterministic).  We
    normalise to ``(b, w)``.

    Defaults to the empty frame (schema only) when the file is absent.

    Path B Cat B (WriterSnapshot top-7): when ``ctx`` is supplied, the
    cached ``ctx.solve_branch_weight`` (canonical
    ``[b, p_branch_weight_input]``) is used directly.
    """
    schema = {"b": schema_dtype(_enums, "b"), "w": pl.Float64}
    if ctx is not None:
        sbw = getattr(ctx, "solve_branch_weight", None)
        if sbw is not None and sbw.height > 0:
            return (sbw.lazy()
                          .select(cast_dim(pl.col("b"), _enums, "b"),
                                  pl.col("p_branch_weight_input").alias("w")))
    if workdir is None:
        return _empty_lf(schema)
    p = Path(workdir) / "solve_data" / "solve_branch_weight.csv"
    df = _provider_get(provider, p)
    if df is None or df.height == 0:
        return _empty_lf(schema)
    cols = df.columns
    b_col = "branch" if "branch" in cols else cols[0]
    if "p_branch_weight_input" in cols:
        v_col = "p_branch_weight_input"
    elif "value" in cols:
        v_col = "value"
    elif len(cols) >= 2:
        v_col = cols[1]
    else:
        return _empty_lf(schema)
    return (df.lazy()
              .select(alias_to_axis(b_col, "b"),
                      pl.col(v_col).cast(pl.Float64, strict=False).alias("w")))


def first_timesteps_lf(workdir: Path | None,
                       *, provider: "object | None" = None) -> pl.LazyFrame:
    """Read ``solve_data/first_timesteps.csv`` as ``(d, ts)`` lazy.

    Maps each period (or branch period) to its first timestep — the
    discriminator the ``pd_branch_weight`` algorithm uses for grouping
    sibling branches.
    """
    schema = {"d": schema_dtype(_enums, "d"), "ts": pl.Utf8}
    if workdir is None:
        return _empty_lf(schema)
    p = Path(workdir) / "solve_data" / "first_timesteps.csv"
    df = _provider_get(provider, p)
    if df is None or df.height == 0:
        return _empty_lf(schema)
    cols = df.columns
    d_col = "period" if "period" in cols else cols[0]
    s_col = ("step" if "step" in cols else
             ("time" if "time" in cols else cols[1]))
    return (df.lazy()
              .select(alias_to_axis(d_col, "d"),
                      pl.col(s_col).cast(pl.Utf8, strict=False).alias("ts")))


def period_in_use_set_lf(workdir: Path | None,
                          source: "InputSource | None" = None,
                          active_solve: str | None = None,
                          *,
                          ctx: "object | None" = None,
                          provider: "object | None" = None,
                          ) -> pl.LazyFrame:
    """Read ``solve_data/period_in_use_set.csv`` as ``(d,)`` lazy.

    When the workdir CSV is absent (single-solve / no chain runner),
    fall back to ``realized_periods ∪ invest_periods`` from the
    ``solve`` parameters.  This is sufficient for non-stochastic
    fixtures.

    Path B Cat B (WriterSnapshot top-7): when ``ctx`` is supplied, the
    cached ``ctx.period_in_use`` (canonical ``[d]``) is used directly.
    """
    schema = {"d": schema_dtype(_enums, "d")}
    if ctx is not None:
        piu_df = getattr(ctx, "period_in_use", None)
        if piu_df is not None and piu_df.height > 0:
            return piu_df.lazy().select("d").unique(maintain_order=True)
    if workdir is not None:
        p = Path(workdir) / "solve_data" / "period_in_use_set.csv"
        df = _provider_get(provider, p)
        if df is not None and df.height > 0 and df.columns:
            col = df.columns[0]
            return (df.lazy()
                      .select(alias_to_axis(col, "d"))
                      .unique(maintain_order=True))
    # Fall back to source-derived realized + invest.
    if source is None or active_solve is None:
        return _empty_lf(schema)
    parts: list[pl.LazyFrame] = []
    for ec, par in (("solve", "realized_periods"),
                     ("solve", "invest_periods")):
        try:
            df = source.parameter(ec, par)
        except KeyError:
            continue
        if df.height == 0:
            continue
        parts.append(df.lazy()
                       .filter(pl.col("name") == active_solve)
                       .select(alias_to_axis("value", "d")))
    if not parts:
        return _empty_lf(schema)
    return pl.concat(parts).unique(maintain_order=True)


def realized_dispatch_lf(workdir: Path | None,
                          *, provider: "object | None" = None) -> pl.LazyFrame:
    """Read ``solve_data/realized_dispatch.csv`` as ``(d, t)`` lazy."""
    schema = {"d": schema_dtype(_enums, "d"),
              "t": schema_dtype(_enums, "t")}
    if workdir is None:
        return _empty_lf(schema)
    p = Path(workdir) / "solve_data" / "realized_dispatch.csv"
    df = _provider_get(provider, p)
    if df is None or df.height == 0:
        return _empty_lf(schema)
    cols = df.columns
    d_col = "period" if "period" in cols else cols[0]
    t_col = ("step" if "step" in cols else
             ("time" if "time" in cols else cols[1]))
    return (df.lazy()
              .select(alias_to_axis(d_col, "d"),
                      alias_to_axis(t_col, "t"))
              .unique(maintain_order=True))


def plan_timesteps_lf(workdir: Path | None,
                              *, provider: "object | None" = None) -> pl.LazyFrame:
    """Read ``solve_data/plan_timesteps.csv`` as ``(d, t)`` lazy."""
    schema = {"d": schema_dtype(_enums, "d"),
              "t": schema_dtype(_enums, "t")}
    if workdir is None:
        return _empty_lf(schema)
    p = Path(workdir) / "solve_data" / "plan_timesteps.csv"
    df = _provider_get(provider, p)
    if df is None or df.height == 0:
        return _empty_lf(schema)
    cols = df.columns
    d_col = "period" if "period" in cols else cols[0]
    t_col = ("step" if "step" in cols else
             ("time" if "time" in cols else cols[1]))
    return (df.lazy()
              .select(alias_to_axis(d_col, "d"),
                      alias_to_axis(t_col, "t"))
              .unique(maintain_order=True))


def steps_in_use_lf(workdir: Path | None,
                     *, provider: "object | None" = None) -> pl.LazyFrame:
    """Read ``solve_data/steps_in_use.csv`` as ``(d, t)`` lazy."""
    schema = {"d": schema_dtype(_enums, "d"),
              "t": schema_dtype(_enums, "t")}
    if workdir is None:
        return _empty_lf(schema)
    p = Path(workdir) / "solve_data" / "steps_in_use.csv"
    df = _provider_get(provider, p)
    if df is None or df.height == 0:
        return _empty_lf(schema)
    cols = df.columns
    d_col = "period" if "period" in cols else cols[0]
    t_col = ("step" if "step" in cols else
             ("time" if "time" in cols else cols[1]))
    return (df.lazy()
              .select(alias_to_axis(d_col, "d"),
                      alias_to_axis(t_col, "t"))
              .unique(maintain_order=True))


def fan_period_labels(pb_set: "set[tuple[str, str]]") -> set[str]:
    """The period labels of a solve: the only definition of a period label.

    A *period label* is a period ``d`` that is both a self-row (``(d, d) ∈ period__branch``) AND the parent of ≥1
    forecast member (``∃ b ≠ d : (d, b) ∈ period__branch``): the original name of a period that opens a stochastic
    fan.  It is bookkeeping only — period-level investment, years / NPV rows, the lineage anchor — and never has
    dispatch ((d, t) rows): the fan is forecasts-only (Σ = 1), so the label carries no probability mass and the
    branch-weight producers emit weight 0 for it and skip it from every forecast denominator.

    A self-row with NO fan member is a pre-reveal period (or a deterministic one) and is NOT a label, so it keeps
    its full 1.0 weight.  Returns the empty set for a deterministic solve (``pb_set`` empty).
    """
    trunk = {d for d, b in pb_set if d == b}
    has_fan = {d for d, b in pb_set if b != d}
    return trunk & has_fan
