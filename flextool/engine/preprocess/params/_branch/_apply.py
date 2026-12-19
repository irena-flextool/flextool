"""The passes that assign the branch frames to ``flex_data``: :func:`apply_lineage_frames` and
:func:`apply_branch_cluster`.

Part of :mod:`flextool.engine.preprocess.params._branch` (see the package docstring).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._axis_enums import (
    alias_to_axis,
)
from flextool.engine.preprocess.params._branch._weights import (
    dt_non_anticipativity_df,
    pd_branch_weight_param,
    pdt_branch_weight_param,
    period_branch_full_df,
    period_in_use_set_df,
)
from flextool.engine.preprocess.params._branch._lineage import (
    d_leaf_df,
    dd_same_scenario_df,
    pd_non_anticipativity_df,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# apply_branch_cluster — single-pass entry for the apply_derived_g
# integration.  Mutates ``flex_data`` in place.
# ---------------------------------------------------------------------------


def apply_lineage_frames(
    flex_data: object,
    workdir: Path,
    source: "InputSource | None",
    active_solve: str | None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> None:
    """Assign the scenario-lineage frames ``dd_same_scenario``,
    ``pd_non_anticipativity`` and ``d_leaf`` to ``flex_data``.

    Shared by single solves (:func:`apply_branch_cluster`) and by the
    synthetic sub-solves (rolls, ``<base>_<anchor>`` sub-solves) that skip
    the per-solve override passes, so every solve of a fan carries its
    scenario paths.  The builders read only ``ctx`` and the solve's own
    workdir CSVs (``period__branch``, ``period_in_use_set``,
    ``solve_branch__time_branch``), so they are solve-agnostic.
    Unconditional assignment: the fields have no CSV seed to preserve
    (the builders always return a typed frame, never None); a solve
    without a fan gets degenerate content (``d_leaf`` = one ``__anchor``
    leaf, so the per-path families keep their legacy rows).
    """
    flex_data.dd_same_scenario = dd_same_scenario_df(
        workdir, source, active_solve, ctx=ctx, provider=provider)
    flex_data.pd_non_anticipativity = pd_non_anticipativity_df(
        workdir, source, active_solve, ctx=ctx, provider=provider)
    # The (d, leaf) partition that keeps the total caps per scenario path.
    flex_data.d_leaf = d_leaf_df(
        workdir, source, active_solve, ctx=ctx, provider=provider)


def apply_branch_cluster(
    flex_data: object,
    source: "InputSource",
    workdir: Path,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> None:
    """Apply Cluster D Params to ``flex_data``.

    Order:
      1. ``period_branch_full`` (no dependencies; trivial CSV unroll).
      2. ``period_in_use_set`` (depends on workdir or source).
      3. ``dt_non_anticipativity`` (depends on realized + fix-storage CSVs).
      2b. ``dd_same_scenario`` / ``pd_non_anticipativity`` / ``d_leaf`` —
         the scenario-lineage frames (:func:`apply_lineage_frames`).
      4. ``pd_branch_weight`` (depends on period_branch_full + first_ts +
         period_in_use_set + branch weights).
      5. ``pdt_branch_weight`` (depends on dt + period_branch_full +
         branch weights).

    Δ.12b — assignment is now unconditional.  Each helper returns
    ``None`` when the corresponding CSV is missing/empty (e.g.
    single-solve fixtures with no branches); ``None`` is the explicit
    "feature inactive" signal — same outcome the seed produces.  No
    silent fall-through to a CSV-loaded value.

    R-O6 invariant: this helper does NOT touch ``invest_periods`` or
    ``v_invest`` — only the operational dispatch-side weights and
    the non-anticipativity gate.  The Slice A lineage frames are
    descriptive bookkeeping only; branches do not enter
    ``invest_periods`` in this slice.
    """
    dt = getattr(flex_data, "dt", None)

    # 1-2. Set frames — None == "no branches / no realized periods" is
    # the legitimate inactive-feature signal.  Seed-preserving overlay:
    # when this lazy override yields nothing (no provider + no workdir
    # CSVs reachable, e.g. fixture-only ``load_flextool`` paths), keep
    # the seed value set by ``_load_branch_artefacts`` — the override is
    # the cascade-side producer, not a forced reset.
    _new_pbf = period_branch_full_df(workdir, provider=provider)
    if _new_pbf is not None or getattr(flex_data, "period_branch_full", None) is None:
        flex_data.period_branch_full = _new_pbf
    _new_piu = period_in_use_set_df(
        workdir, source, active_solve, ctx=ctx, provider=provider)
    if _new_piu is not None or getattr(flex_data, "period_in_use_set", None) is None:
        flex_data.period_in_use_set = _new_piu
    _new_dtn = dt_non_anticipativity_df(workdir, provider=provider)
    if _new_dtn is not None or getattr(flex_data, "dt_non_anticipativity", None) is None:
        flex_data.dt_non_anticipativity = _new_dtn

    # 2b. Scenario-lineage frames.
    apply_lineage_frames(flex_data, workdir, source, active_solve,
                         ctx=ctx, provider=provider)

    # 3-4. Branch-weight Params (lazy ports of the previous eager
    # helpers in ``_derived/_time.py``).
    _new_pd_bw = pd_branch_weight_param(
        workdir, source, active_solve, ctx=ctx, provider=provider)
    if _new_pd_bw is not None or getattr(flex_data, "pd_branch_weight", None) is None:
        flex_data.pd_branch_weight = _new_pd_bw

    pdt_bw = pdt_branch_weight_param(workdir, source, active_solve, dt,
                                          ctx=ctx, provider=provider)
    if pdt_bw is not None and dt is not None and dt.height > 0:
        # Match the flex_data loaders' dense-dt semantics: when dt is supplied,
        # build a (d, t)-dense Param via left-join + coalesce default
        # of 1.0.  This mirrors the previous CSV-cascade behaviour at
        # the flex_data loaders (preserves exact frame shape).
        # Defensive re-cast: cast d/t to canonical Enum so the left-join
        # against ``pdt_bw.lazy`` (Enum d/t) composes cleanly even when
        # ``dt`` arrives with Utf8 columns.
        base = (dt.lazy()
                  .with_columns(value=pl.lit(1.0))
                  .select(alias_to_axis("d", "d"),
                          alias_to_axis("t", "t"),
                          "value"))
        joined = (base
                    .join(pdt_bw.lazy,
                          on=["d", "t"], how="left", suffix="__r")
                    .with_columns(value=pl.coalesce(
                        pl.col("value__r"), pl.col("value")))
                    .select("d", "t", "value")
                    .collect())
        pdt_bw = Param(("d", "t"), joined)
    # Seed-preserving overlay (same rationale as the set frames above):
    # only overwrite the seed when this cascade-side path produces a
    # value.  Fixture-only loads (no provider, no workdir scaffolding)
    # rely on ``_load_branch_artefacts``' disk-fallback seed.
    if pdt_bw is not None or getattr(flex_data, "pdt_branch_weight", None) is None:
        flex_data.pdt_branch_weight = pdt_bw
