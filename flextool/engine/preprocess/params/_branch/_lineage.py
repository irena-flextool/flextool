"""Scenario-lineage frames: ``dd_same_scenario`` (and its annuity-window variant), ``d_leaf``, the forecast
star and ``pd_non_anticipativity``.

Part of :mod:`flextool.engine.preprocess.params._branch` (see the package docstring).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._axis_enums import (
    cast_dim,
    schema_dtype,
)
from flextool.engine.preprocess.params._branch._readers import (
    _empty_lf,
    _enums,
    fan_period_labels,
    period_in_use_set_lf,
    _provider_get,
)

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# Scenario-lineage frames — Slice A of the recourse-investment plan
# (``specs/recourse_investment_plan.md`` §6b; design
# ``specs/sliceA_lineage_frames_design.md``).  Consumed by NOTHING at
# HEAD — pure bookkeeping registered on FlexData for Slices B/D/E.
# ---------------------------------------------------------------------------


def _lineage_inputs(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> tuple[list[tuple[str, str]], list[str], dict[str, str]]:
    """Collect ``(pb_rows, piu_list, tb_of)`` as plain-str structures.

    Shared input acquisition for :func:`dd_same_scenario_lf` and
    :func:`pd_non_anticipativity_lf` (design §3.1.1):

    * ``pb_rows`` — ``period__branch`` (anchor d, member b) pairs in
      CSV row order (period order).  ``ctx.period_branch`` first (its
      loader raises under axis Enums on a label outside the vocabulary,
      so it is null-free); without a ctx frame the raw
      provider/workdir CSV is read directly (NOT via
      :func:`period_branch_pairs_lf`, which de-duplicates the rows —
      ``pos`` below is derived from the (d, d) self-row order, which
      must stay the period order).
    * ``piu_list`` — ``period_in_use`` members, de-duplicated in row
      order.  Order is content-irrelevant for the lineage frames
      (``pos`` comes from the anchors, a forecast star's reference copy
      from ``pb_rows``); it only steers iteration.
    * ``tb_of`` — SBTB member-period → time-branch map (ctx-first via
      ``SolveContext.solve_branch_time_branch``, provider/workdir
      fallback).

    All values are extracted to Python strings — comparisons between
    ``b``-column (branch enum) and ``d``-column (period enum) values
    must never happen Enum-vs-Utf8 or cross-Enum in polars.
    """
    # --- period__branch --------------------------------------------------
    pb_rows: list[tuple[str, str]] = []
    got_pb = False
    if ctx is not None:
        pb_ctx = getattr(ctx, "period_branch", None)
        if pb_ctx is not None and pb_ctx.height > 0:
            pb_rows = [(str(a), str(b)) for a, b in
                       zip(pb_ctx["d_anchor"].to_list(),
                           pb_ctx["b"].to_list())]
            got_pb = True
    if not got_pb and workdir is not None:
        pb_path = Path(workdir) / "solve_data" / "period__branch.csv"
        df = _provider_get(provider, pb_path)
        if df is not None and df.height > 0 and len(df.columns) >= 2:
            cols = df.columns
            d_col = "period" if "period" in cols else cols[0]
            b_col = "branch" if "branch" in cols else cols[1]
            pb_rows = [(str(a), str(b)) for a, b in
                       zip(df[d_col].to_list(), df[b_col].to_list())]
    pb_rows = list(dict.fromkeys(pb_rows))

    # --- period_in_use ---------------------------------------------------
    piu_df = period_in_use_set_lf(workdir, source, active_solve,
                                  ctx=ctx, provider=provider).collect()
    piu = list(dict.fromkeys(
        str(v) for v in piu_df["d"].to_list() if v is not None))

    # --- solve_branch__time_branch (SBTB) --------------------------------
    tb_of: dict[str, str] = {}
    if ctx is not None:
        sbtb = getattr(ctx, "solve_branch_time_branch", None)
        if sbtb is not None and sbtb.height > 0:
            tb_of = {str(d): str(tb) for d, tb in
                     zip(sbtb["d"].to_list(),
                         sbtb["time_branch"].to_list())}
    if not tb_of and workdir is not None:
        sbtb_path = (Path(workdir) / "solve_data"
                     / "solve_branch__time_branch.csv")
        df = _provider_get(provider, sbtb_path)
        if (df is not None and df.height > 0
                and "period" in df.columns and "branch" in df.columns):
            tb_of = {str(d): str(tb) for d, tb in
                     zip(df["period"].to_list(), df["branch"].to_list())}
    return pb_rows, piu, tb_of


def _classify_lineage(
    pb_rows: list[tuple[str, str]],
    piu: list[str],
    tb_of: dict[str, str],
) -> tuple[list[str], dict[str, int], list[str], dict[str, str]]:
    """Classify ``period_in_use`` into anchors / synthetic members.

    Returns ``(anchors, pos, synthetic, anchor_of)``:

    * ``anchors`` — real-named periods: ordered ``d`` values of the
      ``(d, d)`` self-rows of ``period__branch`` restricted to
      ``period_in_use`` (period order).  When ``period__branch`` is
      silent entirely (fixture-only loads without per-solve
      scaffolding), every ``period_in_use`` member is an anchor — the
      deterministic single-trunk fallback, mirroring
      :func:`pd_branch_weight_lf`'s ``pb.height == 0`` branch.
    * ``pos`` — anchor → period-order index.
    * ``synthetic`` — ordered ``period_in_use`` members that are not
      anchors (branch-period fan members with LP variables).
    * ``anchor_of`` — synthetic member → its anchor (from the fan rows
      ``d != b``).

    Failure semantics (design §3.1.1, mirroring ``dtttdt_from_source``
    in ``_derived/_dtttdt.py``): a synthetic ``period_in_use``
    member without a ``period__branch`` fan row, with an anchor that
    has no in-use self-row, or without an SBTB time-branch entry means
    the per-solve artefacts are inconsistent — RAISE instead of
    silently mis-classifying branch periods onto the trunk (the same
    silent-lineage failure class the 4.0.3 fan-out fix eliminated).
    """
    if not pb_rows:
        anchors = list(piu)
        return anchors, {a: i for i, a in enumerate(anchors)}, [], {}
    piu_set = dict.fromkeys(piu)
    anchors = list(dict.fromkeys(
        d for d, b in pb_rows if d == b and d in piu_set))
    pos = {a: i for i, a in enumerate(anchors)}
    anchor_of: dict[str, str] = {}
    for d, b in pb_rows:
        if b != d and b not in anchor_of:
            anchor_of[b] = d
    synthetic = [m for m in piu if m not in pos]
    for m in synthetic:
        if m not in anchor_of:
            raise ValueError(
                "scenario lineage: period_in_use member "
                f"{m!r} has no period__branch row (neither a (d, d) "
                "self-row nor a fan row) — inconsistent per-solve "
                "artefacts; cannot classify the period onto a "
                "scenario leaf."
            )
        if anchor_of[m] not in pos:
            raise ValueError(
                "scenario lineage: synthetic period_in_use member "
                f"{m!r} is anchored to {anchor_of[m]!r}, which has no "
                "in-use (d, d) self-row in period__branch — "
                "inconsistent per-solve artefacts."
            )
        if m not in tb_of:
            raise ValueError(
                "scenario lineage: period__branch declares branch "
                f"period {m!r} (in period_in_use) but "
                "solve_branch__time_branch has no entry for it — "
                "cannot resolve the period's scenario (time-branch).  "
                "The per-solve emitter (emit_branch_weights_and_map) "
                "writes this frame for every solve; its absence "
                "indicates an inconsistent workdir/Provider state."
            )
    return anchors, pos, synthetic, anchor_of


def _lineage_leaves(
    anchors: list[str],
    pos: dict[str, int],
    synthetic: list[str],
    anchor_of: dict[str, str],
    tb_of: dict[str, str],
) -> list[tuple[str, list[str]]]:
    """Build the solve's scenario leaves (design §2.2).

    Returns ``(label, members)`` pairs (F4, Slice E design §6.2): the
    real-named calendar-anchor leaf labeled ``"__anchor"`` (its members
    are exactly the ``anchors`` list — the real-named, calendar-canonical
    periods, owned by the realized branch when one is designated and by no
    branch otherwise; this is NOT a "realized" scenario, just the shared
    real-named chain) and each
    branch leaf labeled its time-branch id — so a caller that keys
    constraint rows off the leaf (``d_leaf``) carries the authoritative
    label rather than re-deriving and zipping it (a brittle
    two-independent-iteration alignment).

    Anchor leaf = all anchors (period order).  One leaf per time-branch
    possessing at least one synthetic ``period_in_use`` member (F3 —
    never iterate SBTB's own time-branches; a forecast branch with an
    empty synthetic-member set contributes no leaf).  Per branch
    leaf, the per-period representative follows the F6 authority rule:
    the branch-local member is authoritative; a real anchor joins the
    leaf only when it is strictly pre-reveal AND the branch has no
    member for that period (Slice E Option B: a shared pre-reveal trunk
    period thus belongs to EVERY branch leaf's path).
    """
    leaves: list[tuple[str, list[str]]] = [("__anchor", list(anchors))]
    branch_tbs = dict.fromkeys(tb_of[m] for m in synthetic)
    for br in branch_tbs:
        members = [m for m in synthetic if tb_of[m] == br]
        covered = dict.fromkeys(anchor_of[m] for m in members)
        k = min(pos[anchor_of[m]] for m in members)
        pre = [a for a in anchors if pos[a] < k and a not in covered]
        leaf = sorted(pre + members,
                      key=lambda x: pos[x] if x in pos
                      else pos[anchor_of[x]])
        leaves.append((br, leaf))
    return leaves


def _finalize_lineage_frame(rows: list[tuple[str, str]],
                            col_a: str, axis_a: str,
                            col_b: str, axis_b: str,
                            what: str) -> pl.LazyFrame:
    """Utf8-construct → non-strict ``cast_dim`` → live null assertion
    → deterministic Utf8-key sort (design §3.1.2 steps 4-5, F7).

    Constructing directly with a strict Enum schema would raise inside
    polars at construction and make the null check dead code; the
    Utf8-construct → non-strict-cast → assert sequence keeps the check
    live.  A nulled row after the cast means a period/branch token is
    missing from the axis vocabulary — a wiring bug, not a data state.
    When activation is off, ``cast_dim`` is a no-op and the assertion
    is trivially true.
    """
    raw = pl.DataFrame({col_a: [r[0] for r in rows],
                        col_b: [r[1] for r in rows]},
                       schema={col_a: pl.Utf8, col_b: pl.Utf8})
    out = raw.select(cast_dim(pl.col(col_a), _enums, axis_a),
                     cast_dim(pl.col(col_b), _enums, axis_b))
    if out[col_a].null_count() or out[col_b].null_count():
        bad = sorted({v for col in (col_a, col_b)
                      for v, c in zip(raw[col].to_list(),
                                      out[col].to_list())
                      if c is None})
        raise ValueError(
            f"{what}: axis-enum cast nulled token(s) {bad} — the "
            "token is missing from the live axis vocabulary (wiring "
            "bug; the 4.0.4 vocabulary splice includes every "
            "continuation branch-period token)."
        )
    out = out.sort(pl.col(col_a).cast(pl.Utf8),
                   pl.col(col_b).cast(pl.Utf8))
    return out.lazy()


def dd_same_scenario_lf(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.LazyFrame:
    """``dd_same_scenario`` — (d, d_other) scenario-lineage pairs.

    "``d_other`` is on ``d``'s information path", formalized as: some
    scenario leaf-path contains both periods (design §2.2).  Symmetric
    and reflexive; domain = ``period_in_use`` only (metadata-only fan
    members and history periods excluded).  For deterministic /
    realized-only solves the frame degenerates to the all-pairs cross
    product over ``period_in_use`` ("everything shares one path").

    Binding consumer rule (F4, restated from the design): a lineage
    semi-join may only REMOVE pairs whose BOTH ends are in
    ``period_in_use``; any pair with either end outside the domain
    passes through unconditionally (history-anchored walk rows).

    Returns a lazy ``(d, d_other)`` frame, deterministically sorted by
    Utf8-cast keys.  Typed empty frame when ``period_in_use`` is
    empty.
    """
    schema = {"d": schema_dtype(_enums, "d"),
              "d_other": schema_dtype(_enums, "d")}
    pb_rows, piu, tb_of = _lineage_inputs(
        workdir, source, active_solve, ctx=ctx, provider=provider)
    if not piu:
        return _empty_lf(schema)
    anchors, pos, synthetic, anchor_of = _classify_lineage(
        pb_rows, piu, tb_of)
    leaves = _lineage_leaves(anchors, pos, synthetic, anchor_of, tb_of)
    seen: dict[tuple[str, str], None] = {}
    for _label, leaf in leaves:
        for x in leaf:
            for y in leaf:
                seen[(x, y)] = None
    if not seen:
        return _empty_lf(schema)
    return _finalize_lineage_frame(list(seen), "d", "d", "d_other",
                                   "d_other", "dd_same_scenario")


def dd_same_scenario_df(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """Collect wrapper for :func:`dd_same_scenario_lf` — always a
    typed frame, never ``None`` (design §2.5)."""
    return dd_same_scenario_lf(workdir, source, active_solve,
                               ctx=ctx, provider=provider).collect()


def dd_same_scenario_annuity_lf(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.LazyFrame:
    """``dd_same_scenario`` for the NPV ANNUITY / fixed-cost window walks
    — the capacity frame :func:`dd_same_scenario_lf` with branch copies
    of the SAME calendar slot collapsed to one representative on the
    ``d_other`` side, per anchor ``d`` (Slice E design §4.1 vs §8.1
    reconciliation).

    The capacity lineage (``dd_same_scenario``, consumed by the ``edd``
    walks) must put a shared pre-reveal trunk period on EVERY branch
    leaf's path — e.g. ``(p2035, p2040_low)`` present — so the shared
    first-stage capacity is alive in every scenario's dispatch.  But the
    ANNUITY window sums an inflation factor over the leaf's periods: if
    the shared trunk's window kept BOTH ``p2040`` and ``p2040_low`` (the
    same calendar year 2040 under two mutually-exclusive scenarios) it
    would charge the first-stage capacity THREE period-annuities instead
    of two — the latent NPV over-count.  The capacity is physically alive
    for ONE second-stage calendar period; the scenario only affects
    dispatch, not the certain capacity payment.  So for the annuity we
    keep one member per CALENDAR anchor (preferring the real-named
    anchor, whose inflation factor is authoritative), giving the shared
    trunk the window ``{p2035, p2040}`` → Σ = 2.

    Byte-parity: deterministic / fan-at-first / single-period solves have
    no shared trunk — no anchor's leaf-union carries two members with the
    same calendar anchor — so the dedup is a no-op and the frame equals
    :func:`dd_same_scenario_lf`.  Deterministic periods that happen to
    share a calendar year are DISTINCT anchors, so they are never
    collapsed (the dedup keys on the anchor, not the year).
    """
    schema = {"d": schema_dtype(_enums, "d"),
              "d_other": schema_dtype(_enums, "d")}
    pb_rows, piu, tb_of = _lineage_inputs(
        workdir, source, active_solve, ctx=ctx, provider=provider)
    if not piu:
        return _empty_lf(schema)
    seen = _annuity_lineage_pairs(*_classify_lineage(pb_rows, piu, tb_of), tb_of)
    if not seen:
        return _empty_lf(schema)
    return _finalize_lineage_frame(seen, "d", "d", "d_other",
                                   "d_other", "dd_same_scenario_annuity")


def _annuity_lineage_pairs(
    anchors: list[str],
    pos: dict[str, int],
    synthetic: list[str],
    anchor_of: dict[str, str],
    tb_of: dict[str, str],
) -> list[tuple[str, str]]:
    """The ``(d, d_other)`` pairs of :func:`dd_same_scenario_annuity_lf`, from a :func:`_classify_lineage`
    result: every ``d_other`` on a lineage leaf through ``d``, one member per calendar anchor (the real-named
    anchor when it is reachable, otherwise the first-seen copy)."""
    leaves = _lineage_leaves(anchors, pos, synthetic, anchor_of, tb_of)
    # Calendar anchor of every in-use period (anchors map to themselves).
    calendar_anchor = {a: a for a in anchors}
    for m in synthetic:
        calendar_anchor[m] = anchor_of[m]
    # Gather every d_other reachable from d across ALL leaves (a shared
    # trunk sits on more than one leaf, so its reachable set unions the
    # branches — exactly the over-count source).
    reachable: dict[str, dict[str, None]] = {}
    for _label, leaf in leaves:
        for x in leaf:
            bucket = reachable.setdefault(x, {})
            for y in leaf:
                bucket[y] = None
    seen: dict[tuple[str, str], None] = {}
    for x, ys in reachable.items():
        best: dict[str, str] = {}
        for y in ys:
            a = calendar_anchor[y]
            # Prefer the real-named anchor member as the representative;
            # otherwise the first-seen member for that calendar slot.
            if a not in best or y == a:
                best[a] = y
        for y in best.values():
            seen[(x, y)] = None
    return list(seen)


def annuity_window_pairs(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    provider: "object | None" = None,
) -> list[tuple[str, str]] | None:
    """The ``(d, d_other)`` lineage of the investment-annuity, salvage and fixed-cost window sums, or None
    when the solve has no stochastic fan.

    Every one of those sums adds a per-period factor (inflation × the period's years) over the periods the
    capacity built in ``d`` serves.  In a fan, ``period_in_use`` holds each calendar period several times:
    the period label and one copy per forecast.  The sum must count each calendar period once along a
    lineage, whatever the invest method: under recourse the branch's own path; under ``none`` the period
    label's path, which is the bookkeeping walk over the calendar periods (the label stands for its
    forecasts, and every forecast copy shares the label's years).  These are exactly the pairs of
    :func:`dd_same_scenario_annuity_lf`.

    None (no filtering) when no ``period_in_use`` member is a forecast copy: deterministic and rolling
    solves, where every pair is on the one path and the filter would be a no-op.
    """
    pb_rows, piu, tb_of = _lineage_inputs(
        workdir, source, active_solve, provider=provider)
    if not piu:
        return None
    classified = _classify_lineage(pb_rows, piu, tb_of)
    if not classified[2]:
        return None
    return _annuity_lineage_pairs(*classified, tb_of)


def annuity_window_lineage_df(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    provider: "object | None" = None,
) -> pl.DataFrame | None:
    """:func:`annuity_window_pairs` as a typed ``(d, d_other)`` frame for the NPV walks; None without a fan."""
    pairs = annuity_window_pairs(workdir, source, active_solve, provider=provider)
    if not pairs:
        return None
    return _finalize_lineage_frame(pairs, "d", "d", "d_other", "d_other",
                                   "annuity_window_lineage").collect()


def dd_same_scenario_annuity_df(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """Collect wrapper for :func:`dd_same_scenario_annuity_lf`."""
    return dd_same_scenario_annuity_lf(workdir, source, active_solve,
                                       ctx=ctx, provider=provider).collect()


def d_leaf_lf(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.LazyFrame:
    """``d_leaf`` — (d, leaf) scenario-path RELATION over ``period_in_use``.

    Without a fan every in-use period is on the one ``"__anchor"`` leaf.
    With a fan there is one leaf per forecast time-branch: its own branch
    periods, the shared pre-reveal periods and the period labels of its fan
    periods (period-level ancestors: no dispatch, a here-and-now investment
    under ``invest_solve_branching_method = operations_only``); no ``"__anchor"`` leaf.  Because the
    continuation fan starts at the solve's first step (§K), leaves
    PARTITION the invest axis — no period is on two leaves — so the map
    is well-defined and the per-leaf invest sums are disjoint.

    Consumed by the per-path total caps
    (``maxInvest/maxDivest_entity_total_path`` — ``model/core/`` — and the
    divest ``maxDivestGroup_entity_total_path`` — ``_cumulative_invest.py``):
    the leaf column joins into each cap row's key so a total cap applies
    once per scenario path, never cross-scenario double-counting.

    Deterministic / flag-off solves degenerate to a single
    ``"__anchor"`` leaf (``period__branch`` silent → every in-use
    member is an anchor, mirroring :func:`_classify_lineage`'s
    ``pb_rows == []`` branch), so the total caps stay on the legacy
    single-row shape (byte-parity).  ``leaf`` is a plain ``Utf8``
    column — it is NOT an axis vocabulary; it only keys constraint rows.
    """
    schema = {"d": schema_dtype(_enums, "d"), "leaf": pl.Utf8}
    pb_rows, piu, tb_of = _lineage_inputs(
        workdir, source, active_solve, ctx=ctx, provider=provider)
    if not piu:
        return _empty_lf(schema)
    anchors, pos, synthetic, anchor_of = _classify_lineage(
        pb_rows, piu, tb_of)
    # Partition → RELATION (Slice E design §6.2).  Under Option B a shared
    # pre-reveal trunk anchor belongs to EVERY scenario leaf's path, so it
    # must count into every leaf's per-path total cap — the strict
    # partition (anchor → __anchor only) would under-count the branch
    # leaves' totals.  Rebuild from ``_lineage_leaves`` (the same relation
    # ``dd_same_scenario`` uses), carrying the authoritative leaf label
    # (F4).  Byte-parity: deterministic / fan-at-first solves have no
    # pre-reveal anchors, so each branch leaf gains nothing and the map is
    # identical to the legacy partition.
    labeled = _lineage_leaves(anchors, pos, synthetic, anchor_of, tb_of)
    if synthetic:
        # A fan's period labels have no dispatch, so the ``__anchor`` chain (pre-reveal periods + labels) is not
        # an operational path.  Each branch leaf holds the labels of its own fan periods as their period-level
        # ancestors instead: a here-and-now investment at a label (invest_solve_branching_method operations_only)
        # counts on every branch path; when the investments branch the label has no investment column, so nothing
        # is double counted.
        labels = fan_period_labels(set(pb_rows))
        joined: list[tuple[str, list[str]]] = []
        for label, members in labeled:
            if label == "__anchor":
                continue
            ancestors = [anchor_of[m] for m in members if m in anchor_of and anchor_of[m] in labels]
            joined.append((label, list(dict.fromkeys(
                sorted(members + [a for a in ancestors if a not in members],
                       key=lambda x: pos[x] if x in pos else pos[anchor_of[x]])))))
        labeled = joined
    rows: list[tuple[str, str]] = []
    for label, members in labeled:
        rows += [(d, label) for d in members]
    raw = pl.DataFrame({"d": [r[0] for r in rows],
                        "leaf": [r[1] for r in rows]},
                       schema={"d": pl.Utf8, "leaf": pl.Utf8})
    out = raw.select(cast_dim(pl.col("d"), _enums, "d"), pl.col("leaf"))
    if out["d"].null_count():
        bad = sorted({v for v, c in zip(raw["d"].to_list(),
                                        out["d"].to_list()) if c is None})
        raise ValueError(
            f"d_leaf: axis-enum cast nulled period token(s) {bad} — the "
            "token is missing from the live d-axis vocabulary (wiring "
            "bug; the 4.0.4 vocabulary splice includes every continuation "
            "branch-period token)."
        )
    out = out.sort(pl.col("d").cast(pl.Utf8), "leaf")
    return out.lazy()


def d_leaf_df(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """Collect wrapper for :func:`d_leaf_lf` — always a typed frame."""
    return d_leaf_lf(workdir, source, active_solve,
                     ctx=ctx, provider=provider).collect()


def _read_invest_tie_periods(
    workdir: Path | None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
) -> "frozenset[str] | None":
    """Resolve the v72 invest-NA window (the periods to tie) for this solve.

    Returns ``None`` when no ``pd_non_anticipativity_invest_periods.csv``
    was emitted (no tie).  Returns a ``frozenset`` of period tokens
    otherwise (possibly empty, though the emitter only writes the CSV
    for a non-empty window).

    The per-solve CSV materialised by
    ``_per_solve.emit_per_solve_sets`` is authoritative and requires
    a ``provider``.  The ``ctx`` argument is accepted for signature parity
    with sibling readers but is deliberately NOT a source for this window:
    ``SolveConfig.invest_tie_periods_for`` is per solve, so reading it off ctx would silently
    iterate solve-name keys — the CSV avoids that footgun.
    """
    if workdir is None:
        return None
    p = Path(workdir) / "solve_data" / "pd_non_anticipativity_invest_periods.csv"
    df = _provider_get(provider, p)
    if df is None:
        return None
    if df.height == 0:
        return frozenset()
    col = "period" if "period" in df.columns else df.columns[0]
    return frozenset(str(v) for v in df[col].to_list() if v is not None)


def forecast_star_pairs(forecasts_by_anchor: "dict[str, list[str]]") -> "list[tuple[str, str]]":
    """The forecast star of each anchor period: ``(d_ref, b)`` for every other forecast ``b`` of the anchor.

    ``d_ref`` is the anchor's first forecast in the given order (its reference forecast; the callers list the
    forecasts in solve order: ``dt`` or ``period__branch`` order, never by name).  Ties join forecasts to each other, never to the period label
    (which has no dispatch and, under recourse, no investment), so they hold without a realized branch.  An anchor
    with fewer than two forecasts has nothing to tie.  Anchors in sorted order.
    """
    pairs: list[tuple[str, str]] = []
    for anchor in sorted(forecasts_by_anchor):
        forecasts = list(dict.fromkeys(forecasts_by_anchor[anchor]))
        pairs.extend((forecasts[0], b) for b in forecasts[1:])
    return pairs


def pd_non_anticipativity_lf(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
    tie_periods: "frozenset[str] | None" = None,
) -> pl.LazyFrame:
    """``pd_non_anticipativity`` — (d, b) invest-NA period pairs: the branch copies whose investment, retirement
    and extension decisions are one decision of all forecasts.

    ``tie_periods`` is the solve's invest tie window, a ``frozenset`` of anchor periods
    (``SolveConfig.invest_tie_periods_for``: the reveal period under ``invest_solve_branching_method``
    ``investments_after_reveal_period``, none otherwise).  When ``None`` it is read from the per-solve CSV
    (:func:`_read_invest_tie_periods`); no CSV means no tie.  The synthetic members whose anchor is in the window
    are tied in the forecast star of that anchor (:func:`forecast_star_pairs`: ``(d_ref, m)`` for every other
    member ``m``; members − 1 pairs).  The anchor itself is a period label with no investment column when the
    investments branch, so nothing is tied to it.

    Returns a lazy ``(d, b)`` frame (``d`` = the reference copy on the d axis, ``b`` = the tied copy on the branch
    axis, mirroring dispatch ``db_pairs`` column roles).
    """
    schema = {"d": schema_dtype(_enums, "d"),
              "b": schema_dtype(_enums, "b")}
    if tie_periods is None:
        tie_periods = _read_invest_tie_periods(
            workdir, ctx=ctx, provider=provider)
    pb_rows, piu, tb_of = _lineage_inputs(
        workdir, source, active_solve, ctx=ctx, provider=provider)
    if not piu:
        return _empty_lf(schema)
    _anchors, _pos, synthetic, anchor_of = _classify_lineage(
        pb_rows, piu, tb_of)
    if not tie_periods:
        return _empty_lf(schema)
    by_anchor: dict[str, list[str]] = {}
    for m in synthetic:
        if anchor_of[m] in tie_periods:
            by_anchor.setdefault(anchor_of[m], []).append(m)
    # Each anchor's members in period__branch order (solve order), so its reference copy is the first forecast.
    rank = {}
    for _a, b in pb_rows:
        rank.setdefault(b, len(rank))
    by_anchor = {a: sorted(ms, key=lambda m: (rank.get(m, len(rank)), m)) for a, ms in by_anchor.items()}
    rows = forecast_star_pairs(by_anchor)
    if not rows:
        return _empty_lf(schema)
    return _finalize_lineage_frame(rows, "d", "d", "b", "b",
                                   "pd_non_anticipativity")


def pd_non_anticipativity_df(
    workdir: Path | None,
    source: "InputSource | None" = None,
    active_solve: str | None = None,
    *,
    ctx: "object | None" = None,
    provider: "object | None" = None,
    tie_periods: "frozenset[str] | None" = None,
) -> pl.DataFrame:
    """Collect wrapper for :func:`pd_non_anticipativity_lf` — always a
    typed frame, never ``None`` (design §2.5)."""
    return pd_non_anticipativity_lf(
        workdir, source, active_solve, ctx=ctx, provider=provider,
        tie_periods=tie_periods).collect()
