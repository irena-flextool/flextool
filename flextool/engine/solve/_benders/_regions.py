"""Region subproblems: their autoscale stack (:func:`_apply_region_autoscale`), the :class:`_Region` record
and the TIER-1 whole-system invest assembly from the region and master decisions.

Part of :mod:`flextool.engine.solve._benders` (see the package docstring)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import numpy as np
import polars as pl

from polar_high import Problem, WarmProblem

from flextool.engine.autoscale import (
    Layer2Plan,
    ScalingMode,
    apply_layer2,
    apply_scaling,
    detect_ranges,
    enforce_scaling_guard,
    mode_enables_layer1,
    mode_enables_layer3,
    recommend_scaling,
    resolve_guard_mode,
    run_guard,
    warn_guard_could_not_run,
)
from flextool.engine.solve._benders._options import _logger
from flextool.engine.solve._benders._coupling import _ArcMaster


# The investment/divestment decision variables assembled into a whole-system
# handoff for the TIER-1 invest->dispatch chain.  Each is declared over dims
# whose FIRST element is the entity axis ("p" for process / connection vars,
# "n" for node vars) and whose last is the period axis "d":
# ``v_invest`` / ``v_divest`` (existing capacity) over ``(entity, d)``
# (``model/core/``), and the retirements of model-built capacity
# (``model/_retire_built.py``): ``v_divest_built`` per cohort over
# ``(entity, "cohort", d)`` (the handoff carries them per cohort in
# ``realized_retire``) and ``v_divested_built`` over ``(entity, d)`` (the
# built capacity retired so far, read by the solve's capacity results), and the
# life extensions (``model/_extend.py``): ``v_extend`` per extended cohort over
# ``(entity, "cohort", d)`` (the handoff carries each as a cohort of its own in
# ``realized_cohort``) and ``v_extended`` over ``(entity, d)`` (the extended
# capacity in service, read by the solve's capacity results).
# ``Var.dims`` is read at runtime to recover the exact key columns — we do
# not hard-code them.
_INVEST_VAR_NAMES = ("v_invest_p", "v_invest_n", "v_divest_p", "v_divest_n",
                     "v_divest_built_p", "v_divest_built_n", "v_divested_built_p", "v_divested_built_n",
                     "v_extend_p", "v_extend_n", "v_extended_p", "v_extended_n")

# Absolute tolerance below which a non-owner region's invest value for an
# entity is treated as a numerically-collapsed zero (the expected case for
# an out-of-region invest var).  A non-owner value above this triggers a
# (non-fatal) canary warning.
_NONOWNER_NONZERO_ABS_TOL = 1e-6


def _apply_region_autoscale(
    pb: Problem, cfg, region_name: str, *, guard: "dict | None" = None,
) -> "Layer2Plan | None":
    """Apply the monolith's full autoscale (Layer-2 + Layer-3) to a Benders
    region subproblem ``pb``, in place, and return the Layer-2 inverse
    :class:`Layer2Plan` (or ``None`` when Layer-2 was skipped/failed).

    Mirrors the monolith's two pre-solve hooks
    (:func:`_orchestration._autoscale_hooks._autoscale_apply_layer2_pre_solve` +
    :func:`_orchestration._autoscale_hooks._autoscale_apply_layer3_pre_solve`) so the region
    subproblems condition exactly like the monolith LP — which runs this same
    ``scale_the_objective`` + Layer-2 + Layer-3 stack on every solve.

    * **Layer 2** (per-type var/constraint rescale) fires only in
      :class:`ScalingMode.FULL` and only when the pre-solve Layer-1 range
      detector trips.  Its :class:`Layer2Plan` is a *fixed* transform that must
      persist for the life of the region ``WarmProblem`` (built once, then only
      grown by master cuts) — the caller stores it on the :class:`_Region` and
      uses it to scale the boundary-flow pins and unscale the region solution.
    * **Layer 3** (HiGHS-native top-up: ``user_objective_scale`` /
      ``user_bound_scale`` / ``simplex_scale_strategy``) runs unconditionally
      whenever the mode enables it, derived from the *post-Layer-2* coefficient
      ranges.  It needs NO stored plan and is transparent to the cut math:
      ``user_*_scale`` are HiGHS-internal power-of-two options that HiGHS
      un-scales on output, so ``sol.obj`` and the boundary-flow duals come back
      in the same coordinates the Layer-2-only path produces (the monolith
      relies on this exact stacking — see ``_LEGACY_DEFAULT_OBJECTIVE_SCALE``).

    Layer 2 re-raises under ``FLEXTOOL_AUTOSCALE_STRICT=1`` (CLAUDE.md invariant
    #1): a var/cstr/parameter family missing from the autoscale registries would
    otherwise be swallowed here and silently revert the region to an un-scaled
    LP, defeating the fix.  Layer 3, like the monolith, is best-effort (a
    failure just leaves HiGHS' own equilibration to fill in) and never fatal.

    ``guard`` (``{"solve_name", "run_options"}``) runs the scaling guard on
    the region after its Layer 3 (as the monolith,
    :mod:`flextool.engine.autoscale._guard`), keyed per region: a warning
    prints once per run and region, an error under ``--scaling-guard error``
    raises :class:`ScalingRangeError` naming the region.  The guard acts
    outside every ``except`` here, so the best-effort handling of Layer 3
    never swallows it.  ``None`` (a direct call) skips the guard.
    """
    plan: "Layer2Plan | None" = None
    ranges_pre = None
    # --- Layer 2 (FULL mode + Layer-1 trigger). ----------------------------
    if mode_enables_layer1(cfg.mode):
        try:
            ranges_pre = detect_ranges(pb, cfg)
        except Exception:  # pragma: no cover — guard against future API drift
            if os.environ.get("FLEXTOOL_AUTOSCALE_STRICT") == "1":
                raise
            _logger.exception(
                "Benders: Layer-2 range readout failed for region %r; "
                "solving it un-scaled", region_name,
            )
            ranges_pre = None
        if (
            ranges_pre is not None
            and cfg.mode is ScalingMode.FULL
            and ranges_pre.trigger
        ):
            try:
                plan = apply_layer2(pb, cfg)
            except Exception:  # pragma: no cover
                if os.environ.get("FLEXTOOL_AUTOSCALE_STRICT") == "1":
                    raise
                _logger.exception(
                    "Benders: Layer-2 apply failed for region %r; solving it "
                    "un-scaled", region_name,
                )
                plan = None
            else:
                # Log the chosen per-type exponents.  (The cross-region
                # half-flows carry no capacity row: their existing capacity is
                # inf, so they do not enter the bound range.)
                _logger.info(
                    "Benders Layer-2 [region %s]: exponents=%s, rows=%d, "
                    "skipped_rows=%d, integer_cols=%d",
                    region_name,
                    {t.value: e for t, e in plan.type_exponents.items()},
                    plan.row_factors.shape[0],
                    len(plan.skipped_rows),
                    len(plan.skipped_integer_cols),
                )
    # --- Layer 3 (HiGHS-native top-up; unconditional when enabled). --------
    # Derived from POST-Layer-2 ranges (the residual spread after Layer 2's
    # per-type rescale) — so this re-reads the ranges off the now-mutated
    # ``pb``, unless Layer 2 was not attempted (the LP is unchanged: reuse
    # the pre-Layer-2 readout, as the monolith does).
    ranges_post = None
    l3 = None
    if mode_enables_layer3(cfg.mode):
        l2_attempted = (ranges_pre is not None and cfg.mode is ScalingMode.FULL
                        and ranges_pre.trigger)
        try:
            ranges_post = (ranges_pre if plan is None and ranges_pre is not None and not l2_attempted
                           else detect_ranges(pb, cfg))
            l3 = recommend_scaling(ranges_post, cfg, problem=pb)
            apply_scaling(pb, l3)
        except Exception:  # pragma: no cover — best-effort, mirrors monolith
            _logger.exception(
                "Benders: Layer-3 apply failed for region %r; HiGHS internal "
                "scaling will fill in", region_name,
            )
        else:
            _logger.info(
                "Benders Layer-3 [region %s]: user_objective_scale=%d, "
                "user_bound_scale=%d, simplex_scale_strategy=%d",
                region_name, l3.user_objective_scale, l3.user_bound_scale,
                l3.simplex_scale_strategy,
            )
    # --- Scaling guard (outside every ``except``: its error must stop the
    # loop, never be swallowed by the best-effort Layer 3 handling above).
    # A region whose readout failed (logged above) says so as the monolith
    # does: once per run, the same text.
    if guard is not None and mode_enables_layer3(cfg.mode) and ranges_post is None:
        warn_guard_could_not_run(readout_failed=True)
    elif guard is not None and ranges_post is not None:
        outcome = None
        try:
            outcome = run_guard(
                pb, ranges=ranges_post, ranges_pre=ranges_pre, plan=l3,
                solve_name=guard.get("solve_name") or "benders",
                mode=resolve_guard_mode(guard.get("run_options")),
                region=region_name, layer2_applied=plan is not None,
            )
        except Exception:  # noqa: BLE001 — a failed check must not stop the solve
            if os.environ.get("FLEXTOOL_AUTOSCALE_STRICT") == "1":
                raise
            warn_guard_could_not_run(readout_failed=False)
            _logger.exception("Benders: scaling guard could not run for region %r", region_name)
        enforce_scaling_guard(outcome, base_solve=guard.get("solve_name") or "benders")
    return plan


# ---------------------------------------------------------------------------
# Region subproblem assembly.
# ---------------------------------------------------------------------------


@dataclass
class _Region:
    name: str
    wp: WarmProblem
    # forward arcs this region touches, with (region pin col-ids, master f
    # col-ids) aligned by (d,t).
    forward: list[tuple[_ArcMaster, np.ndarray, np.ndarray]]  # (arc, region_cols, master_cols)
    # reverse half-flow region col-ids to pin to 0.
    reverse_cols: np.ndarray
    # Layer-2 autoscale inverse plan for this region's subproblem (a FIXED
    # transform for the life of ``wp``), or ``None`` when Layer-2 did not fire.
    # Used to (a) scale the physical boundary-flow pins into the region's
    # scaled column space before ``fix_cols`` and (b) unscale the region
    # Solution (duals/cost/primal) back to master space after solve.
    plan: "Layer2Plan | None" = None


# ---------------------------------------------------------------------------
# TIER-1 whole-system invest assembly (region in-region + master trade).
# ---------------------------------------------------------------------------


def _resolve_entity_owner(
    region_membership: dict[str, dict[str, set[str]]],
    regions: list[str],
    by_nodes: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build an ``entity -> owning-region`` map from region membership.

    Covers BOTH node entities (consumed by ``v_invest_n`` / ``v_divest_n``)
    and process/connection entities (consumed by ``v_invest_p`` /
    ``v_divest_p``).  A process is owned by the region that lists it in its
    ``"processes"`` set (the splitter assigns a process to a region via
    ``group_entity`` membership, i.e. the region containing its node(s)).

    *region_membership* is the EXCLUSIVE per-region membership returned by
    :func:`_region_filter.load_region_membership` — a region's OWN
    nodes/processes, NOT the shared set every region carries.  Ownership is
    therefore unambiguous for any entity claimed by exactly one region.

    An entity claimed by MORE than one region (shared, no unique owner) is
    assigned a deterministic owner: the first region in sorted region order
    that claims it (and a warning is emitted).  Iteration is over
    ``sorted(regions)`` so the tie-break is stable regardless of caller list
    order.

    *by_nodes* (:func:`_region_filter.process_region_by_nodes`) gives a
    process that NO region lists the region of its nodes: explicit
    membership always wins, only unlisted processes take it.

    Returns
    -------
    dict[str, str]
        ``{entity_name: region_name}`` for every node/process appearing in
        any region's membership (or in *by_nodes*).
    """
    owner: dict[str, str] = {}
    claims: dict[str, list[str]] = {}
    for region in sorted(regions):
        m = region_membership.get(region, {})
        for entity in m.get("nodes", set()) | m.get("processes", set()):
            claims.setdefault(entity, []).append(region)
    shared: list[str] = []
    for entity, claiming in claims.items():
        owner[entity] = claiming[0]
        if len(claiming) > 1:
            shared.append(entity)
            _logger.debug("Benders invest assembly: entity %r is shared across regions %r; owner %r.",
                          entity, claiming, owner[entity])
    if shared:   # one line for all of them (the debug log has each)
        first = shared[0]
        _logger.warning(
            "Benders invest assembly: %d entit%s shared across regions (no unique owner), e.g. %r in %r; each "
            "is given to the first region in sorted order.  Shared invest-eligible entities are an untested "
            "edge case.", len(shared), "y is" if len(shared) == 1 else "ies are", first, claims[first],
        )
    for entity, region in (by_nodes or {}).items():
        owner.setdefault(entity, region)
    return owner


def _assemble_region_invest_vars(
    subproblems: list[Problem],
    subproblem_col_values: list[np.ndarray],
    owner_of_entity: Callable[[int, str], bool],
) -> dict[str, pl.DataFrame]:
    """Assemble whole-system invest/divest frames from the per-region
    recovered primal, keeping only owner-region rows.

    Parameters
    ----------
    subproblems
        Per-region :class:`polar_high.Problem` objects (region-index
        aligned).  Their ``_vars[name].frame`` carries ``(*dims, col_id)``
        and ``_vars[name].dims`` gives the natural dim order
        (``(entity_col, "d")`` for the invest/divest vars,
        ``(entity_col, "cohort", "d")`` for ``v_divest_built``).
    subproblem_col_values
        Per-region recovered-primal ``col_value`` arrays
        (``Solution.col_value`` of each region's incumbent solve),
        region-index aligned with *subproblems*.  An empty / missing entry
        causes that region to be skipped.
    owner_of_entity
        Predicate ``(region_idx, entity) -> bool`` — ``True`` iff region
        ``region_idx`` OWNS ``entity``.  Only owned rows are kept, so the
        concatenated per-var frame has disjoint entity keys.

    Returns
    -------
    dict[str, pl.DataFrame]
        ``{name: frame}`` for each invest/divest var present in at least
        one region with >=1 owned row.  Each frame's columns exactly match
        ``polar_high.Solution.value(name)`` — the Var's dims, then
        ``"value"`` — so a ``SnapshotSolution`` can serve them via
        ``.value(name)``.
    """
    out: dict[str, pl.DataFrame] = {}
    n_regions = len(subproblems)
    for name in _INVEST_VAR_NAMES:
        per_region_kept: list[pl.DataFrame] = []
        key_cols: tuple[str, ...] = ()
        for i in range(n_regions):
            pb = subproblems[i]
            var = pb._vars.get(name)
            if var is None:
                continue
            if i >= len(subproblem_col_values):
                continue
            col_values = subproblem_col_values[i]
            if col_values is None or len(col_values) == 0:
                continue
            # Materialize this region's long-form frame exactly as
            # ``Solution.value(name)`` does: index the region's recovered
            # ``col_value`` by the Var's ``col_id`` and attach as "value".
            dims = tuple(var.dims)
            ent_col = dims[0]
            key_cols = dims
            frame = var.frame
            ids = frame["col_id"].to_numpy()
            vals = np.asarray(col_values)[ids]
            region_frame = frame.select(*dims).with_columns(
                value=pl.Series("value", vals)
            )
            # Owner-select: keep only rows whose entity is owned by this
            # region, so the concatenated frame has disjoint entity keys.
            entities = region_frame[ent_col].to_list()
            owned_mask = [bool(owner_of_entity(i, e)) for e in entities]
            # Canary: a NON-owner region carrying a materially non-zero
            # value violates the owner-selection assumption.  Warn, keep
            # only the owner's value.
            value_series = region_frame["value"].to_list()
            stray = [(e, v) for e, owned, v in zip(entities, owned_mask, value_series)
                     if (not owned) and v is not None and abs(v) > _NONOWNER_NONZERO_ABS_TOL]
            if stray:   # one line per region and variable (each entity in the debug log)
                _logger.warning(
                    "Benders invest assembly: non-owner region index %d carries non-zero %s values for %d "
                    "entit%s (e.g. %.6g for %r; expected ~0 for an out-of-region invest var); keeping only the "
                    "owner's values.", i, name, len(stray), "y" if len(stray) == 1 else "ies", stray[0][1],
                    stray[0][0],
                )
                for e, v in stray:
                    _logger.debug("Benders invest assembly: region %d, %s, entity %r: %.6g", i, name, e, v)
            kept = region_frame.filter(pl.Series("__owned", owned_mask))
            if kept.height > 0:
                per_region_kept.append(kept)
        if per_region_kept:
            frame = pl.concat(per_region_kept, how="vertical")
            sort_cols = [c for c in key_cols if c in frame.columns]
            if sort_cols:
                frame = frame.sort(sort_cols, maintain_order=True)
            out[name] = frame
    return out


def _assemble_benders_invest_vars(
    *,
    subproblems: list[Problem],
    region_of_index: list[str],
    region_membership: dict[str, dict[str, set[str]]],
    regions: list[str],
    region_col_values: list[np.ndarray] | None,
    master_invest_frames: dict[str, pl.DataFrame] | None,
    trade_conns: set[str],
    process_region_by_nodes: dict[str, str] | None = None,
) -> dict[str, pl.DataFrame]:
    """Assemble the whole-system TIER-1 invest handoff: the UNION of each
    region's owner-selected in-region invest/divest frames and the master's
    own invest/divest frames (:meth:`_BendersMaster.master_invest_frames`).

    The two contributions are DISJOINT by construction, but the partition is
    NOT pure region-membership ownership: a cross-region trade connection
    typically appears in BOTH regions' ``group_entity`` membership (it
    touches a node in each), so ``_resolve_entity_owner`` would otherwise
    hand it to one of them — clobbering the master's correct invested value
    with that region's pinned half-flow model's ZERO invest var.  The MASTER
    owns the trade-connection invest (it is the variable the capacity
    coupling acts on), so we EXCLUDE the trade connections from the region
    invest and take their value SOLELY from the master frames.  The master's
    OTHER invest entities — master-hosted storage nodes (``v_invest_n`` /
    ``v_divest_n``) and master-local units/connections — are in NO region's
    membership and carry no rows in any region frame (the splitter scrubs
    them, F3), so their union is disjoint by construction too; the
    defensive ``unique`` is a belt-and-braces guard only.

    A unit or connection that no region group lists (the documented setup
    lists nodes only) is owned by the region of its nodes
    (*process_region_by_nodes*); the split keeps it in every region as a
    shared process, and only that region's copy has balance rows to serve.

    Returns the same-shaped dict the downstream ``SnapshotSolution`` /
    ``build_handoff_from_solution`` expects (each frame's columns match
    ``Solution.value(name)`` exactly: the Var's dims, then ``"value"``).
    """
    # (a) region in-region invest, owner-de-duplicated, with the cross-region
    # trade connections EXCLUDED (they are the master's, see docstring).
    out: dict[str, pl.DataFrame] = {}
    if region_col_values is not None:
        owner_by_entity = _resolve_entity_owner(region_membership, regions, process_region_by_nodes)

        def _owner_of_entity(region_idx: int, entity: str) -> bool:
            if entity in trade_conns:
                return False  # master-owned; never claimed by a region
            return owner_by_entity.get(entity) == region_of_index[region_idx]

        out = _assemble_region_invest_vars(
            subproblems, region_col_values, _owner_of_entity
        )

    # (b) master invest/divest frames — the trade-connection ``v_invest_p``
    # plus (master-hosted mode) the hosted storage nodes' ``v_invest_n`` /
    # ``v_divest_n`` and the master-local procs' invest.  Union each frame
    # into the matching region frame; deterministic ``_INVEST_VAR_NAMES``
    # order.  Ownership is disjoint (see docstring); ``unique`` is a belt.
    frames = master_invest_frames or {}
    for name in _INVEST_VAR_NAMES:
        frame = frames.get(name)
        if frame is None or frame.height == 0:
            continue
        existing = out.get(name)
        if existing is None:
            out[name] = frame
            continue
        key_cols = [c for c in existing.columns if c != "value"]
        frame = frame.select(existing.columns)
        merged = pl.concat([existing, frame], how="vertical")
        merged = merged.unique(
            subset=key_cols, keep="first", maintain_order=True
        )
        out[name] = (
            merged.sort(key_cols, maintain_order=True)
            if key_cols else merged
        )
    return out
