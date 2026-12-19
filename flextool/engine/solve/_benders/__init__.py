"""Benders (Option C) regional decomposition — master + multi-cut loop.

This module implements the Phase-2 Benders scheme described in
``specs/benders_option_c.md`` (design, Phase-2 revised, and the
PROCEED-WITH-CHANGES critique).  It REPLACES the dual-subgradient scheme's
false-convergence behaviour on GREENFIELD cross-region trade connections: the
Lagrangian splitter severs each cross-region arc into invest-less half-flows
bounded to ~0, collapsing to an autarkic solution with an INVALID bound ABOVE
the true optimum.  Benders puts the trade investment + the trade flow / capacity
coupling in a MASTER and feeds each region the master's chosen flow as a pinned
boundary injection, returning a VALID lower bound and the true optimum.

Architecture (per the spec's locked decisions):

* **Hand-built persistent master** — a single ``polar_high.Problem`` wrapped in a
  ``WarmProblem``, built ONCE and grown by appended optimality cut rows
  (``WarmProblem.add_cut_row``).  Structure MIRRORS the monolith's trade layer:

    - trade flow vars ``f[arc, d, t]`` for every cross-region directed arc, in the
      SAME unitsize-normalised units as the region half-flow ``v_flow`` (so cut
      slopes — reduced costs of the pinned columns — drop in with no rescale);
    - invest vars ``C[conn]`` per cross-region connection (single invest period in
      the prototype);
    - capacity coupling ``f[arc,d,t] ≤ C[conn]`` (NORMALISED — unitsize cancels,
      Phase-1 §A.5);
    - one recourse var ``η_r`` per region, lower-bounded by a large-NEGATIVE
      finite floor sized from the bootstrap region costs (NOT a hard ``η≥0`` —
      FlexTool region costs can be negative, so a blind 0 floor could cut off the
      optimum; the finite floor is a provably valid global under-estimate that
      keeps the cut-less iter-0 master kOptimal, and the f̄=0 bootstrap seeds the
      first real cuts before the first LB-bearing master solve);
    - objective ``Σ_conn C[conn]·unitsize·annu  +  Σ_r η_r`` where ``annu`` is read
      from the SAME source ``build_flextool`` uses
      (``ed_entity_annual_discounted`` + ``ed_lifetime_fixed_cost``) — NOT a
      hand-derived annuity (a mismatch silently yields a wrong-but-plausible
      optimum).

  Master is built AUTOSCALE-OFF (the test path never applies Layer 2), so the
  appended cut rows live on the built-column scale.

* **Region subproblems** are normal FlexTool models via the splitter, with the
  cross-region half-flows UNCAPPED (``benders_uncap_cross_region=True``) so a
  positive master pin is feasible.  Each iteration pins every region's forward
  cross-region half-flows to the current f̄ per-``(d,t)`` (reverse pinned to 0) and
  solves; the cut slope per ``(arc,d,t)`` is the reduced cost of the pinned
  forward column ``Solution.col_dual[pin_col_id]`` (Phase-1-verified =
  ``∂cost_r/∂f̄``, basis-correct, no monolith reference).

Loop (multi-cut Benders): bootstrap f̄=0 → first cuts → master → new f̄ → regions
→ cuts → master → … until ``gap = (best_UB − LB)/|best_UB| ≤ tol``.  ``LB`` =
master objective (a valid lower bound — the whole point vs the Lagrangian bug);
``UB`` = master native cost + Σ cost_r(f̄), incumbent = best (min) UB.

The loop MECHANICS (bootstrap pass, η-floor sizing, cut bookkeeping, LB/UB +
sandwich/monotonicity self-checks, in-out stabilization, stall guard, cut
compaction placement, parallel fan-out, convergence) live in the generic
coordinator :func:`polar_high.benders.solve_benders_loop`.  This module keeps
everything domain-specific: the split/build path (incl. the region autoscale
stack), arc discovery, the subproblem adapter whose ``solve_at`` owns pin+solve
(Layer-2 pin transform, ``fix_cols``, ``retry_on_unknown``, dual unscale, slope
aggregation — order is load-bearing, plan risk R13), the FlexTool-built master
adapter (:class:`_BendersMaster`), the capacity clamp (``project_point``), the
Tier-1 invest handoff, env-knob resolution, and the rendering of the
coordinator's structured exceptions into plain-English diagnostics.

Modules
-------

* ``_options`` — the module logger, HiGHS log silencing and the ``_resolve_benders_*`` run-option and
  environment readers.
* ``_coupling`` — :class:`Coupling` pairs of half-flows, the master's directed arcs (:class:`_ArcMaster`,
  :func:`_build_arcs`) and the reverse half-flow columns.
* ``_diagnostics`` — the failure message format, the cut self-checks, the rendering of the coordinator's
  structured exceptions and the boundary-penalty precondition.
* ``_regions`` — the region autoscale stack, :class:`_Region` and the TIER-1 whole-system invest assembly.
* ``_master`` — :class:`_BendersMaster`, the cut row scale, the master's autarky cost and the capacity clamp.
* ``_loop`` — :func:`solve_benders`, the loop around the coordinator (:func:`_solve_benders_inner`), the pin
  diagnostic and :class:`BendersResult`.

The package re-exports every public name, and the private names that modules outside it import.
"""
from __future__ import annotations

from flextool.engine.solve._benders._options import (
    _BENDERS_CUT_COMPACT_AT_ENV as _BENDERS_CUT_COMPACT_AT_ENV,
    _BENDERS_CUT_POLICY_ENV as _BENDERS_CUT_POLICY_ENV,
    _BENDERS_CUT_WINDOW_DEFAULT as _BENDERS_CUT_WINDOW_DEFAULT,
    _BENDERS_CUT_WINDOW_ENV as _BENDERS_CUT_WINDOW_ENV,
    _BENDERS_IN_OUT_WEIGHT_ENV as _BENDERS_IN_OUT_WEIGHT_ENV,
    _STALL_WINDOW_DEFAULT as _STALL_WINDOW_DEFAULT,
    _resolve_benders_cut_compact_at as _resolve_benders_cut_compact_at,
    _resolve_benders_cut_policy as _resolve_benders_cut_policy,
    _resolve_benders_cut_window as _resolve_benders_cut_window,
    _resolve_benders_in_out_weight as _resolve_benders_in_out_weight,
    _resolve_benders_max_stall as _resolve_benders_max_stall,
    _resolve_benders_region_duals as _resolve_benders_region_duals,
    _resolve_benders_workers as _resolve_benders_workers,
)
from flextool.engine.solve._benders._coupling import (
    Coupling,
    _build_arcs as _build_arcs,
    _identify_coupling_cols as _identify_coupling_cols,
    _reverse_cols as _reverse_cols,
)
from flextool.engine.solve._benders._diagnostics import (
    _assert_finite_boundary_penalties as _assert_finite_boundary_penalties,
    _benders_failure_message as _benders_failure_message,
    _check_cuts_satisfied as _check_cuts_satisfied,
    _cut_separates as _cut_separates,
    _raise_stalled as _raise_stalled,
    _stall_worst_offenders as _stall_worst_offenders,
)
from flextool.engine.solve._benders._regions import (
    _apply_region_autoscale as _apply_region_autoscale,
    _assemble_region_invest_vars as _assemble_region_invest_vars,
    _resolve_entity_owner as _resolve_entity_owner,
)
from flextool.engine.solve._benders._master import (
    _BendersMaster as _BendersMaster,
    _master_autarky_cost as _master_autarky_cost,
)
from flextool.engine.solve._benders._loop import (
    BendersResult,
    _WARM_REPINS_SCHEDULER as _WARM_REPINS_SCHEDULER,
    solve_benders,
)

__all__ = ["BendersResult", "Coupling", "solve_benders"]
