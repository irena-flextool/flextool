"""The per-period active steps of the solve (the structure every storage and step-lag frame is
built on)."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import alias_to_axis
from flextool.engine.preprocess.params._branch import period_branch_pairs_lf
from flextool.engine.preprocess.params._per_solve_sets import (
    timeline_steps_lf,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource
    from flextool.engine.preprocess._solve_context import SolveContext

from flextool.engine.preprocess.params._derived._scope import (
    _labels_of_pairs,
    _provider_has_key,
    _provider_frame,
)


# ===========================================================================
# Storage block algebra
#
# Eight sub-sections covering the multi-resolution timeline algebra used by
# storage state, intra-period blocks, arc weighting, and rolling-handoff.
# No defensive gating — these helpers either produce the canonical frame or
# the parity test fails loudly.  See task spec for the architectural shift.
# ===========================================================================


def _dt_period_active_steps_from_workdir(
    source: "InputSource",
    workdir: Path,
    *,
    ctx: "SolveContext | None" = None,
    provider: "object | None" = None,
) -> dict | None:
    """The per-period active steps of :func:`_dt_period_active_steps`, from the solve's own preprocessing
    artefacts (``solve_data/steps_in_use.csv`` + ``solve_data/period_in_use_set.csv``) and the Spine
    ``timeline.timestep_duration`` for the rank / timeline lookup.  The same for Spine solves and for
    synthetic sub-solves (rolls, nested anchors), whose names are not in the database.

    Returns ``None`` when the frames give no active step.

    When ``ctx`` is provided, the in-memory
    :pyattr:`SolveContext.steps_in_use` and
    :pyattr:`SolveContext.period_in_use` frames are consulted first.
    """
    siu: pl.DataFrame | None = None
    if ctx is not None:
        siu_ctx = ctx.steps_in_use
        if siu_ctx.height > 0:
            # Canonical schema [d, t, step_duration]; select the (d, t)
            # subset to match the legacy local frame.
            siu = siu_ctx.select("d", "t").unique()
    if siu is None:
        sd = workdir / "solve_data"
        siu_path = sd / "steps_in_use.csv"
        if not _provider_has_key(provider, siu_path):  # seed-aware
            return None
        siu_raw = _provider_frame(provider, siu_path)
        if siu_raw.height == 0:
            return None
        period_col = next((c for c in ("period", "d") if c in siu_raw.columns),
                            None)
        step_col = next((c for c in ("step", "t", "time")
                           if c in siu_raw.columns), None)
        if period_col is None or step_col is None:
            return None
        siu = siu_raw.select(alias_to_axis(period_col, "d"),
                                alias_to_axis(step_col, "t")).unique()
    if siu.height == 0:
        return None
    sd = workdir / "solve_data"
    # Period order: prefer per_solve_sets.py's ``period_in_use_set.csv``
    # (canonical insertion order); fall back to insertion order in
    # steps_in_use.csv.
    period_order: list[str] = []
    seen: set[str] = set()
    piu_ctx_df = ctx.period_in_use if ctx is not None else None
    if piu_ctx_df is not None and piu_ctx_df.height > 0:
        for d in piu_ctx_df["d"].to_list():
            if d and d not in seen:
                period_order.append(d)
                seen.add(d)
    else:
        piu_path = sd / "period_in_use_set.csv"
        if _provider_has_key(provider, piu_path):  # seed-aware
            piu_df = _provider_frame(provider, piu_path)
            if piu_df.height > 0 and "period" in piu_df.columns:
                for d in piu_df["period"].to_list():
                    if d and d not in seen:
                        period_order.append(d)
                        seen.add(d)
    for d in siu["d"].to_list():
        if d and d not in seen:
            period_order.append(d)
            seen.add(d)
    # A period label is in period_in_use_set for the period-level bookkeeping but has no active steps (except the
    # label of a split realization roll, which holds the jump).
    pb_wd = period_branch_pairs_lf(workdir, ctx=ctx, provider=provider).collect()
    labels = _labels_of_pairs(pb_wd["d"].to_list(), pb_wd["b"].to_list()) - set(siu["d"].cast(pl.Utf8).to_list())
    period_order = [d for d in period_order if str(d) not in labels]
    if not period_order:
        return None
    # Timeline lookup: per period, the timeline is whichever timeline
    # contains the period's first step (per the Spine
    # ``timeline.timestep_duration`` rank).  When multiple timelines
    # match (rare; only for ambiguous step naming) pick the first.
    tl_lf = timeline_steps_lf(source)
    if tl_lf is None:
        return None
    # Pick a single timeline per period via the first step of that period.
    # Mirrors flextool's preprocessing: a period maps to exactly one
    # timeset, which maps to exactly one timeline.  When the timeline
    # is ambiguous (multiple timelines contain the same step name —
    # shouldn't happen with t0001..t8760 naming), prefer the timeline
    # whose first matching step has the smallest rank (i.e. earliest
    # step in the timeline).
    siu_e = siu.lazy().join(tl_lf, on="t", how="inner").collect()
    if siu_e.height == 0:
        return None
    timeline_per_period: dict[str, str] = {}
    per_period: dict[str, list[tuple[str, int]]] = {}
    block_starts_per_period: dict[str, list[str]] = {}
    for d in period_order:
        rows = siu_e.filter(pl.col("d") == d)
        if rows.height == 0:
            per_period[d] = []
            block_starts_per_period[d] = []
            continue
        # When multiple timelines match, pick the timeline with the
        # smallest sum-of-ranks for this period (== smallest first step).
        if rows["timeline"].n_unique() > 1:
            best_tl = (rows.group_by("timeline")
                           .agg(pl.col("rank").min().alias("min_rk"))
                           .sort("min_rk")
                           .select("timeline").to_series()[0])
            rows = rows.filter(pl.col("timeline") == best_tl)
        rows_sorted = rows.sort("rank")
        timeline_per_period[d] = rows_sorted["timeline"][0]
        per_period[d] = list(zip(rows_sorted["t"].to_list(),
                                    rows_sorted["rank"].to_list()))
    # A period label has no steps of its own, but its row list of ``steps_in_timeline`` is its whole timeline: when
    # every period of a timeline is a forecast branch period, no other list has the steps between the blocks.
    timeline_of_rows = dict(timeline_per_period)
    for label, branch in zip(pb_wd["d"].cast(pl.Utf8).to_list(), pb_wd["b"].cast(pl.Utf8).to_list()):
        if branch in timeline_per_period:
            timeline_of_rows.setdefault(label, timeline_per_period[branch])
    step_space = _to_solve_step_space(per_period, timeline_per_period, workdir, provider, timeline_of_rows)
    for d, steps in per_period.items():
        if not steps:
            continue
        # Block starts: indices where the rank gap to the previous step
        # is >1.  Mirrors ``make_period_block``'s detection rule.
        block_firsts: list[str] = [steps[0][0]]
        for j in range(1, len(steps)):
            if steps[j][1] - steps[j - 1][1] > 1:
                block_firsts.append(steps[j][0])
        block_starts_per_period[d] = block_firsts
    return dict(
        per_period=per_period,
        timeline_for_period=timeline_per_period,
        period_order=period_order,
        block_starts_per_period=block_starts_per_period,
        step_space=step_space,
    )


def _solve_step_positions(timeline_of_rows: dict[str, str], workdir: "Path | None",
                          provider: "object | None") -> "dict[tuple[str, str], int] | None":
    """``{(timeline, t): 1-based position}`` of every step in the solve's own timeline of each original timeline.
    *timeline_of_rows* is the original timeline of each period of ``steps_in_timeline``, period labels included.

    Read from ``solve_data/steps_in_timeline`` (every step of each period's timeline, in timeline order; under a
    solve-level ``new_stepduration`` the aggregated timeline, whose gap chunks keep the gaps between timeset
    blocks).  The longest list per timeline wins (stochastic branch rows list only their active steps).  ``None``
    when the frame is absent."""
    if workdir is None:
        return None
    path = Path(workdir) / "solve_data" / "steps_in_timeline.csv"
    if not _provider_has_key(provider, path):
        return None
    df = _provider_frame(provider, path)
    if df.height == 0 or len(df.columns) < 2:
        return None
    steps_of: dict[str, list[str]] = {}
    for d, t in df.select(pl.col(df.columns[0]).cast(pl.Utf8), pl.col(df.columns[1]).cast(pl.Utf8)).iter_rows():
        steps_of.setdefault(d, []).append(t)
    best: dict[str, list[str]] = {}
    for d, steps in steps_of.items():
        tl = timeline_of_rows.get(d)
        if tl is not None and len(steps) > len(best.get(tl, ())):
            best[tl] = steps
    return {(tl, t): i + 1 for tl, steps in best.items() for i, t in enumerate(steps)}


def _to_solve_step_space(per_period: dict[str, list[tuple[str, int]]], timeline_for_period: dict[str, str],
                         workdir: "Path | None", provider: "object | None",
                         timeline_of_rows: "dict[str, str] | None" = None) -> bool:
    """Re-rank ``per_period`` in place by position in the solve's own timeline (:func:`_solve_step_positions`).

    The rank difference of two steps is then ``make_step_jump``'s ``jump``: 1 exactly for steps adjacent on the
    timeline, also for aggregated ``new_stepduration`` steps, and > 1 across a gap.  Without the solve's timeline
    (or when a step is missing from it) the raw timeline ranks stay; returns whether the re-rank was applied.
    *timeline_of_rows*: *timeline_for_period* and the period labels (default: without labels)."""
    positions = _solve_step_positions(timeline_of_rows or timeline_for_period, workdir, provider)
    if not positions:
        return False
    reranked: dict[str, list[tuple[str, int]]] = {}
    for d, steps in per_period.items():
        tl = timeline_for_period.get(d)
        new = [(t, positions.get((tl, str(t)))) for t, _rk in steps]
        if any(rk is None for _t, rk in new):
            return False
        reranked[d] = sorted(new, key=lambda r: r[1])
    per_period.update(reranked)
    return True


def _dt_period_active_steps(source: "InputSource",
                              active_solve: str,
                              workdir: Path | None = None,
                              *,
                              ctx: "SolveContext | None" = None,
                              provider: "object | None" = None,
                              ) -> dict | None:
    """Build the per-period active-step structure used by every storage
    block-algebra helper.

    Returns a dict ``{"per_period": {d -> [(t, global_rank), ...]},
    "timeline_for_period": {d -> timeline_name},
    "period_order": [d in dispatch order],
    "block_starts_per_period": {d -> [t_block_first ordered by rank]},
    "step_space": bool}``, where ``global_rank`` is the step's position in
    the solve's own timeline (:func:`_to_solve_step_space`; ``step_space``
    True), else the raw timeline rank (the list position, ``timeline_steps_lf``).

    Built from the solve's ``steps_in_use`` (:func:`_dt_period_active_steps_from_workdir`): the steps after any
    ``new_stepduration`` aggregation, for Spine solves and synthetic sub-solves (rolls, nested anchors) alike.
    Raises when the solve has no ``steps_in_use`` (every solve the cascade runs has one); ``None`` when it has
    no active step.
    """
    has_steps = ctx is not None and ctx.steps_in_use.height > 0
    if not has_steps and workdir is not None:
        has_steps = _provider_has_key(provider, Path(workdir) / "solve_data" / "steps_in_use.csv")
    if not has_steps or workdir is None:
        raise ValueError(
            f"The active steps of solve {active_solve!r} need its steps_in_use (solve_data/steps_in_use) and work "
            f"folder; neither the solve context nor the provider has them.  This is a FlexTool bug; please "
            f"report it.")
    return _dt_period_active_steps_from_workdir(source, workdir, ctx=ctx, provider=provider)
