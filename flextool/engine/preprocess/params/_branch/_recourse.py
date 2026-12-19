"""The recourse NPV preconditions: the three obligations that make the lineage-filtered NPV walks correct
when investments branch (:func:`check_recourse_npv_preconditions`, raising wrapper
:func:`assert_recourse_npv_preconditions`).

Part of :mod:`flextool.engine.preprocess.params._branch` (see the package docstring).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.preprocess.params._branch._readers import (
    _provider_get,
)
from flextool.engine.preprocess.params._branch._weights import (
    pd_branch_weight_lf,
)
from flextool.engine.preprocess.params._branch._lineage import (
    _classify_lineage,
    _lineage_inputs,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# check_recourse_npv_preconditions — the three obligations that make the
# lineage-filtered NPV walks correct when investments branch, as a pure
# checker.  Run (raising) by the investment-cost builders of a solve whose
# investments branch per forecast (``_derived``, ``_lifetime_costs``).
# ---------------------------------------------------------------------------


def _read_solve_data_csv(workdir: Path | None,
                         provider: "object | None",
                         name: str) -> pl.DataFrame | None:
    """Provider-only fetch of ``solve_data/<name>`` — the canonical
    cascade pathway (matches every other reader in this module).
    Returns ``None`` when the Provider is missing or does not carry the
    frame.

    The obligation checker verifies the *emitted* solve_data year rows
    (design §6.2 obligation (iii)); post-Step-2 those bytes reach the
    cascade through the Provider, so this reader routes through
    ``provider.get`` and never touches disk.  The caller owns ensuring
    the Provider carries the true emitted CSVs — in tests the fixtures
    seed the Provider from the workdir (``provider_from_csv_dirs`` /
    ``_mk_provider``); at the Slice D activation site the same
    solve_data frames the rest of the cascade already consumes are in
    the Provider by construction.  ``workdir`` is retained in the
    signature only to key the canonical Provider path.
    """
    if workdir is None:
        return None
    p = Path(workdir) / "solve_data" / name
    df = _provider_get(provider, p)
    if df is not None and df.height > 0:
        return df
    return None


def _p_years_d_rows(workdir: Path | None,
                    provider: "object | None",
                    ) -> dict[str, float] | None:
    """``{period: cumulative year}`` from ``solve_data/p_years_d.csv``
    (fallback ``period_with_history.csv``, ``param`` column) — the
    canonical emitted CSVs that carry the fan-member byte-copies
    (``_solve_writers.py`` years-represented / period-years
    copy loops)."""
    df = _read_solve_data_csv(workdir, provider, "p_years_d.csv")
    val_col = None
    if df is not None and "period" in df.columns:
        val_col = "value" if "value" in df.columns else df.columns[-1]
    else:
        df = _read_solve_data_csv(workdir, provider,
                                  "period_with_history.csv")
        if df is not None and "period" in df.columns:
            val_col = "param" if "param" in df.columns else df.columns[-1]
    if df is None or val_col is None:
        return None
    out: dict[str, float] = {}
    for d, v in zip(df["period"].to_list(), df[val_col].to_list()):
        if d is None or v is None:
            continue
        try:
            out[str(d)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def _p_years_represented_rows(workdir: Path | None,
                              provider: "object | None",
                              ) -> dict[str, list[tuple[str, float]]] | None:
    """Ordered ``{period: [(year_label, width), ...]}`` from
    ``solve_data/p_years_represented.csv`` (canonical columns
    ``period, years_from_solve, p_years_from_solve,
    p_years_represented`` — label = second column, width = last)."""
    df = _read_solve_data_csv(workdir, provider,
                              "p_years_represented.csv")
    if df is None or "period" not in df.columns or len(df.columns) < 2:
        return None
    label_col = df.columns[1]
    width_col = df.columns[-1]
    out: dict[str, list[tuple[str, float]]] = {}
    for d, y, w in zip(df["period"].to_list(), df[label_col].to_list(),
                       df[width_col].to_list()):
        if d is None or y is None or w is None:
            continue
        try:
            out.setdefault(str(d), []).append((str(y), float(w)))
        except (TypeError, ValueError):
            continue
    return out


def check_recourse_npv_preconditions(
        workdir: Path | None,
        source: "InputSource | None" = None,
        active_solve: str | None = None,
        *,
        ctx: "object | None" = None,
        provider: "object | None" = None,
        weight_tol: float = 1e-9,
        ) -> list[str]:
    """Return violation messages for the three NPV obligations of a solve whose
    investments branch per forecast (``invest_solve_branching_method``
    ``investments_after_reveal_period`` or ``investments_at_reveal_period``:
    ``SolveConfig.recourse_invest``); empty list == all hold, deterministic
    order.  Raising wrapper: :func:`assert_recourse_npv_preconditions`, run
    by the investment-cost builders (``_derived``, ``_lifetime_costs``) when
    the branch invest axis is present.  These obligations pin the
    arithmetic that makes a SET-shaped (unweighted) lineage filter
    numerically correct for trunk-crossing and realized-anchor windows, on
    the invest AND divest side.

    The fan is forecasts-only (Σ = 1): a trunk period that is both a
    self-row and the parent of ≥1 forecast is a PHANTOM carrying weight 0,
    and the forecast members renormalise among themselves.  Under that
    model:

      (i)  leaf-weight constancy — the probability-weight is constant along
           each post-reveal forecast chain (a weight-0 phantom / pre-reveal
           anchor is excluded, not a violation);
      (ii) cohort sum-to-1 — the forecast members of a revealing cohort sum
           to 1.  The producer (``pd_branch_weight_lf``) renormalises each
           first-step group to 1 and zeroes the phantom, so a well-formed
           cohort satisfies (ii) BY CONSTRUCTION; (ii) retains diagnostic
           power only against a malformed cohort straddling different
           first-step groups (see ``test_p3b_cohort_sum_violation``);
      (iii) byte-equal fan-member year rows.

    Obligation (iii) is checked against the emitted solve_data year frames
    (``p_years_d`` / ``period_with_history`` / ``p_years_represented``).
    The checker does NO disk I/O — it reads frames through the Provider, so
    the CALLER must seed the true emitted CSVs onto the Provider first.  The
    check underwrites the filter arithmetic only if the walker's year/factor
    source is those same CSVs.

    Obligation (i)'s chains are defined against SBTB (which carries the
    realized branch's real-named members, so the trunk chain is covered).
    A strictly pre-reveal shared-trunk anchor is a certain first-stage
    decision carrying weight 1.0, so the obligation-(i) loop below excludes
    it from the constancy chains — mixing its 1.0 with a branch's scenario
    weight would be a false violation.  For fan-at-first-step / det solves
    there are no pre-reveal anchors, so the exclusion is a no-op and the
    check is byte-unchanged.  That excluded anchor's weight-1.0 is a
    cohort-of-one (verified by neither obligation) — an acceptable
    structural blind spot, not an unchecked assumption.
    """
    violations: list[str] = []
    pb_rows, piu, tb_of = _lineage_inputs(
        workdir, source, active_solve, ctx=ctx, provider=provider)
    if not piu:
        return []
    piu_set = dict.fromkeys(piu)

    wdf = pd_branch_weight_lf(workdir, source, active_solve,
                              ctx=ctx, provider=provider).collect()
    weights: dict[str, float] = {}
    for d, v in zip(wdf["d"].to_list(), wdf["value"].to_list()):
        if d is not None and v is not None:
            weights[str(d)] = float(v)

    # --- (i) per-leaf weight constancy ------------------------------------
    # Member chains = PIU representatives grouped by SBTB time-branch.  A
    # shared pre-reveal trunk anchor is a cohort-of-one first-stage decision
    # (weight 1.0); the post-reveal members carry the scenario weight — the
    # correct two-stage weighting, not a violation.  Constancy is required
    # only over the POST-REVEAL segment, so pre-reveal anchors are excluded
    # (a no-op, byte-unchanged, for fan-at-first-step / deterministic solves).
    anchors_i, pos_i, synthetic_i, anchor_of_i = _classify_lineage(
        pb_rows, piu, tb_of)
    pre_reveal_anchors: set[str] = set()
    if synthetic_i:
        for br in dict.fromkeys(tb_of[m] for m in synthetic_i):
            br_members = [m for m in synthetic_i if tb_of[m] == br]
            k_reveal = min(pos_i[anchor_of_i[m]] for m in br_members)
            for a in anchors_i:
                if pos_i[a] < k_reveal:
                    pre_reveal_anchors.add(a)
    chains: dict[str, list[str]] = {}
    for m in piu:
        tb = tb_of.get(m)
        if tb is not None and m not in pre_reveal_anchors:
            chains.setdefault(tb, []).append(m)
    for tb, members in chains.items():
        present = [(m, weights[m]) for m in members if m in weights]
        missing = [m for m in members if m not in weights]
        if missing and present:
            violations.append(
                "obligation (i) leaf-weight constancy: chain "
                f"{tb!r} member(s) {missing} carry no pd_branch_weight "
                "row while sibling members do."
            )
        if len({v for _, v in present}) > 1:
            detail = ", ".join(f"{m}={v!r}" for m, v in present)
            violations.append(
                "obligation (i) leaf-weight constancy: chain "
                f"{tb!r} weights are not constant along the leaf: "
                f"{detail}."
            )

    # --- (ii) cohort weights sum to 1 -------------------------------------
    # Forecasts-only (R2/R4): the weight-0 phantom anchor contributes 0 and
    # the forecast members renormalise to 1, so a well-formed cohort sums to
    # 1 BY CONSTRUCTION (a renormalisation tautology on the producer path).
    # This loop still catches a malformed cohort whose forecast members sit
    # in different first-step normalization groups (each → 1.0 → sum > 1).
    # Fan rows (anchor -> members) in period__branch row order.
    fan_of: dict[str, list[str]] = {}
    for d, b in pb_rows:
        if b != d:
            fan_of.setdefault(d, []).append(b)
    for a, members in fan_of.items():
        if a not in piu_set:
            continue
        cohort = [a] + [m for m in members if m in piu_set]
        s = sum(weights.get(m, 0.0) for m in cohort)
        if abs(s - 1.0) > weight_tol:
            violations.append(
                "obligation (ii) cohort weights sum to 1: anchor "
                f"{a!r} cohort {cohort} weights sum to {s!r}."
            )

    # --- (iii) byte-equal fan-member year rows ----------------------------
    fan_pairs = [(a, m) for a, members in fan_of.items()
                 for m in members if a in piu_set and m in piu_set]
    if fan_pairs:
        pyd = _p_years_d_rows(workdir, provider)
        pyr = _p_years_represented_rows(workdir, provider)
        if pyd is None:
            violations.append(
                "obligation (iii) byte-equal year rows: cannot verify "
                "— neither solve_data/p_years_d.csv nor "
                "period_with_history.csv is readable while fan pairs "
                "exist."
            )
        if pyr is None:
            violations.append(
                "obligation (iii) byte-equal year rows: cannot verify "
                "— solve_data/p_years_represented.csv is not readable "
                "while fan pairs exist."
            )
        for a, m in fan_pairs:
            if pyd is not None:
                ya, ym = pyd.get(a), pyd.get(m)
                if ym != ya:
                    violations.append(
                        "obligation (iii) byte-equal year rows: "
                        f"p_years_d[{m!r}] = {ym!r} differs from its "
                        f"anchor p_years_d[{a!r}] = {ya!r}."
                    )
            if pyr is not None:
                ra = pyr.get(a, [])
                rm = pyr.get(m, [])
                if rm != ra:
                    violations.append(
                        "obligation (iii) byte-equal year rows: "
                        f"p_years_represented rows of {m!r} ({rm!r}) "
                        f"differ from its anchor {a!r} ({ra!r})."
                    )
    return violations


def assert_recourse_npv_preconditions(
        workdir: Path | None,
        source: "InputSource | None" = None,
        active_solve: str | None = None,
        *,
        ctx: "object | None" = None,
        provider: "object | None" = None,
        weight_tol: float = 1e-9,
        ) -> None:
    """Raising wrapper for :func:`check_recourse_npv_preconditions`."""
    violations = check_recourse_npv_preconditions(
        workdir, source, active_solve, ctx=ctx, provider=provider,
        weight_tol=weight_tol)
    if violations:
        from flextool.engine.input._solve_state import LineageFilterError
        raise LineageFilterError(
            "recourse NPV preconditions violated:\n  "
            + "\n  ".join(violations)
        )
