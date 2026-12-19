"""Benders (Option C) Phase 3a — FLEXTOOL-GENERATED master acceptance gate.

Phase 2 proved the HAND-built master converges to the monolith optimum.  Phase
3a SWAPS the hand master for a FlexTool-generated one
(:func:`flextool.engine.solve._region_filter.master_network_data` +
``build_flextool`` + appended ``η_r`` recourse columns), run through the SAME
multi-cut loop on the SAME no-RP 3-region prototype, so the known answer
isolates the reuse-master mechanics (the network-only producer, terminal
omission, native flow / invest / capacity / cost emit) from RP / scale.

GATE (spec ``benders_option_c.md`` §5 sub-stage 3a):

* converges (≤12 iters, tol 1e-4) to ``M = 4.6054965e9`` (rtol 1e-4) on the
  re-tuned sibling ``lh2_trade_invest_retuned`` (both pipes built again since
  c15b; tests/conftest.py);
* a VALID lower bound ``LB ≤ M·(1+1e-9)`` (the whole point vs the Lagrangian
  bug);
* recovered invest ``C`` and trade ``f̄`` match the monolith;
* near-PARITY with the Phase-2 hand-master result (the prototype's pipe flow
  cost is 0, so the FlexTool master's invest+flow objective equals the hand
  master's invest-only objective);
* the master ``build_flextool(reduced)`` SOLVE SUCCEEDS with the trade
  terminals OMITTED from balance (the §1.2 unbalanced-terminal claim, executed
  here for the first time).

The loop's Phase-2 self-checks (master kOptimal, LB monotone non-decreasing,
each appended cut SATISFIED at the new master point, finite boundary penalties,
LB ≤ M) run INSIDE ``solve_benders`` and raise on violation — so a green run is
itself the self-check assertion.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from polar_high import Problem

from flextool.engine import build_flextool
from flextool.engine.solve import _region_filter
from flextool.engine.solve._benders import solve_benders
from flextool.engine.solve._orchestration._highs_options import _LEGACY_DEFAULT_OBJECTIVE_SCALE
from tests._support.benders import benders_reference_data
from tests._support.load import load_scenario

_REGIONS = ["region_A", "region_B", "region_C"]
# Monolith optimum of the re-tuned trade-invest sibling (``lh2_trade_invest_retuned``,
# tests/conftest.py): both pipes built, A→B→C trade.
_M_EXPECTED = 4.6054965e9


@pytest.fixture(scope="module")
def ti_run(scenario_run):
    return scenario_run(
        "lh2_three_region_trade_invest", db_fixture="lh2_trade_invest_retuned"
    )


@pytest.fixture(scope="module")
def ti_data(ti_run):
    return load_scenario(ti_run)


@pytest.fixture(scope="module")
def monolith(ti_data):
    """The reference is the LP the decomposition solves: the cross-region pipes keep the
    solve's step there, so the monolith keeps them fine too (``benders_reference_data``)."""
    pb = Problem()
    build_flextool(pb, benders_reference_data(ti_data, _REGIONS))
    sol = pb.solve()
    assert sol.optimal, "monolith solve not optimal"
    return sol


def _arc_sum(sol, p, source, sink) -> float:
    f = sol.value("v_flow").filter(
        (pl.col("p") == p) & (pl.col("source") == source) & (pl.col("sink") == sink)
    )
    return float(f["value"].sum()) if f.height else 0.0


def _invest(sol, p) -> float:
    inv = sol.value("v_invest_p").filter(pl.col("p") == p)
    return float(inv["value"].sum()) if inv.height else 0.0


# ---------------------------------------------------------------------------
# (1) The network-only master producer builds a solvable master with the trade
#     terminals OMITTED from balance (the §1.2 unbalanced-terminal claim).
# ---------------------------------------------------------------------------


def test_master_network_data_builds_and_solves(ti_data) -> None:
    reduced = _region_filter.master_network_data(ti_data, _REGIONS)

    # INCLUDES exactly the cross arcs (pipe_AB / pipe_BC, both directions).
    pss = reduced.process_source_sink
    assert pss is not None and pss.height == 4, (
        f"expected 4 cross arcs, got {None if pss is None else pss.height}"
    )
    assert set(pss["p"].cast(pl.Utf8).unique().to_list()) == {"pipe_AB", "pipe_BC"}

    # OMITS the trade TERMINAL nodes (lh2_A/B/C) from balance.
    nb_nodes = set(reduced.nodeBalance["n"].cast(pl.Utf8).to_list())
    assert not (nb_nodes & {"lh2_A", "lh2_B", "lh2_C"}), (
        f"trade terminals not omitted from nodeBalance: {nb_nodes}"
    )
    # Storage / block / inflow node frames emptied.
    assert reduced.nodeStateBlock is None
    assert reduced.nodeState is None
    # KEEPS the invest set for the cross connections.
    assert set(reduced.pd_invest_set["p"].cast(pl.Utf8).to_list()) == {
        "pipe_AB", "pipe_BC"
    }

    # The §1.2 claim, EXECUTED: build_flextool succeeds on the reduced data
    # with unbalanced terminals; the master skeleton emits v_flow, v_invest_p.
    pb = Problem()
    build_flextool(pb, reduced)
    assert "v_flow" in pb._vars and "v_invest_p" in pb._vars
    sol = pb.solve()
    assert sol.optimal, "network-only master build_flextool solve not optimal"
    # No cost pressure yet (no recourse) → invest 0, flow 0, obj 0.
    assert abs(sol.obj) < 1e-3, f"cut-less master obj should be ~0, got {sol.obj}"


# ---------------------------------------------------------------------------
# (2) The FlexTool master converges to M with a VALID lower bound.
# ---------------------------------------------------------------------------


def test_flextool_master_converges_to_monolith(ti_data, monolith) -> None:
    M = monolith.obj
    assert np.isclose(M, _M_EXPECTED, rtol=1e-3), f"monolith M drifted: {M}"

    res = solve_benders(
        ti_data, _REGIONS, max_iters=20, tol=1e-4,
        monolith_objective=M, master="flextool",
    )

    assert res.converged, (
        f"FlexTool-master Benders did not converge: gap={res.gap:.3e} after "
        f"{res.iterations} iters (LB={res.lower_bound:.6e} "
        f"UB={res.upper_bound:.6e})"
    )
    assert 3 <= res.iterations <= 12, f"iterations {res.iterations} outside 3..12 (a multi-iteration loop)"

    # total_objective (best UB) reconciles to the monolith optimum.
    assert np.isclose(res.total_objective, M, rtol=1e-4), (
        f"FlexTool-master UB {res.total_objective:.8e} != monolith M {M:.8e} "
        f"(LB={res.lower_bound:.8e}, gap={res.gap:.3e}, iters={res.iterations})"
    )

    # VALID lower bound: LB <= M (the whole point vs the Lagrangian bug).
    assert res.lower_bound <= M * (1 + 1e-9), (
        f"FlexTool-master LB {res.lower_bound:.8e} EXCEEDS M {M:.8e} — "
        f"invalid bound"
    )

    # Region recourse + master (invest + flow) cost reconciles to M.
    assert np.isclose(res.upper_bound, M, rtol=1e-4), (
        f"Σ cost_r + master trade cost = {res.upper_bound:.8e} != M {M:.8e}"
    )


# ---------------------------------------------------------------------------
# (3) Recovered pipe investment + A→B / B→C trade match the monolith.
# ---------------------------------------------------------------------------


def test_flextool_master_recovers_invest_and_trade(ti_data, monolith) -> None:
    C_ab_star = _invest(monolith, "pipe_AB")
    C_bc_star = _invest(monolith, "pipe_BC")
    f_ab_star = _arc_sum(monolith, "pipe_AB", "lh2_A", "lh2_B")
    f_bc_star = _arc_sum(monolith, "pipe_BC", "lh2_B", "lh2_C")

    res = solve_benders(
        ti_data, _REGIONS, max_iters=20, tol=1e-4,
        monolith_objective=monolith.obj, master="flextool",
    )
    assert res.converged

    C_ab = res.invest.get("pipe_AB", 0.0)
    C_bc = res.invest.get("pipe_BC", 0.0)
    assert C_ab > 1e-3 and C_bc > 1e-3, f"pipes not invested: {res.invest}"
    assert np.isclose(C_ab, C_ab_star, rtol=2e-2, atol=1e-3), (
        f"pipe_AB invest {C_ab} != monolith {C_ab_star}"
    )
    assert np.isclose(C_bc, C_bc_star, rtol=2e-2, atol=1e-3), (
        f"pipe_BC invest {C_bc} != monolith {C_bc_star}"
    )

    f_ab = float(res.trade_flow[("pipe_AB", "lh2_A", "lh2_B")]["value"].sum())
    f_bc = float(res.trade_flow[("pipe_BC", "lh2_B", "lh2_C")]["value"].sum())
    assert np.isclose(f_ab, f_ab_star, rtol=2e-2, atol=1e-3), (
        f"A→B trade {f_ab} != monolith {f_ab_star}"
    )
    assert np.isclose(f_bc, f_bc_star, rtol=2e-2, atol=1e-3), (
        f"B→C trade {f_bc} != monolith {f_bc_star}"
    )

    # Reverse arcs go to ~0 at the optimum (carried but not omitted).
    f_ba = float(res.trade_flow[("pipe_AB", "lh2_B", "lh2_A")]["value"].sum())
    f_cb = float(res.trade_flow[("pipe_BC", "lh2_C", "lh2_B")]["value"].sum())
    assert abs(f_ba) < 1e-3 and abs(f_cb) < 1e-3, (
        f"reverse trade not ~0: B→A={f_ba}, C→B={f_cb}"
    )


# ---------------------------------------------------------------------------
# (4) FlexTool master ≈ Phase-2 hand master (near-parity; prototype flow cost 0
#     ⇒ the invest+flow FlexTool objective equals the hand invest-only one).
# ---------------------------------------------------------------------------


def test_flextool_master_matches_hand_master(ti_data, monolith) -> None:
    M = monolith.obj
    # Both masters at the objective scale a FlexTool solve uses (1e-6); scale 1
    # is test_cut_rows_are_well_scaled_at_objective_scale_one.
    hand = solve_benders(
        ti_data, _REGIONS, max_iters=20, tol=1e-4,
        monolith_objective=M, master="hand",
        scale_the_objective=_LEGACY_DEFAULT_OBJECTIVE_SCALE,
    )
    flex = solve_benders(
        ti_data, _REGIONS, max_iters=20, tol=1e-4,
        monolith_objective=M, master="flextool",
        scale_the_objective=_LEGACY_DEFAULT_OBJECTIVE_SCALE,
    )
    assert hand.converged and flex.converged

    # Both reconcile to M; LB / UB within a tight relative tolerance.
    assert np.isclose(hand.lower_bound, flex.lower_bound, rtol=1e-6), (
        f"LB mismatch: hand={hand.lower_bound:.10e} flex={flex.lower_bound:.10e}"
    )
    assert np.isclose(hand.upper_bound, flex.upper_bound, rtol=1e-6), (
        f"UB mismatch: hand={hand.upper_bound:.10e} flex={flex.upper_bound:.10e}"
    )
    for conn in ("pipe_AB", "pipe_BC"):
        assert np.isclose(
            hand.invest[conn], flex.invest[conn], rtol=1e-6, atol=1e-6
        ), (
            f"invest[{conn}] mismatch: hand={hand.invest[conn]} "
            f"flex={flex.invest[conn]}"
        )


def _cut_rows(*cuts, common=False):
    """The rows ``add_cut`` hands polar-high for *cuts* ``(f_bar, cost, slopes)`` of one region."""
    from flextool.engine.solve._benders import _BendersMaster

    stored: list = []

    class _Wp:
        def add_cut_row(self, col_ids, coefs, rhs):
            stored.append((col_ids, coefs, rhs))
            return 0

    master = object.__new__(_BendersMaster)
    master._eta_col = {"region_A": 7}
    master._wp = _Wp()
    master._cut_scale = {}
    master.common_cut_scale = common
    for f_bar, cost, slopes in cuts:
        master.add_cut("region_A", f_bar, cost, slopes)
    return stored


def test_each_cut_row_is_divided_by_its_own_power_of_two() -> None:
    """Every cut is divided by the power of two nearest sqrt(max · min) of η's
    1, |cost|, |rhs| and its slopes (all divisions exact):

    * ``η − 9.6e8·f ≥ 9.5e9 − 9.6e8·1``: max 9.5e9, min 1, sqrt 97468 =
      2^16.57 → 2^17 = 131072: η 1/131072 = 7.62939453125e-06,
      f −9.6e8/131072 = −7324.21875, RHS 8.54e9/131072 = 65155.029296875;
    * then ``η − 4e6·f ≥ 1e9 − 4e6·2``: max 1e9, sqrt 31623 = 2^14.95 → 2^15
      = 32768 (its own scale): η 3.0517578125e-05, f −122.0703125,
      RHS 9.92e8/32768 = 30273.4375."""
    assert _cut_rows(({3: 1.0}, 9.5e9, {3: 9.6e8}), ({3: 2.0}, 1e9, {3: 4e6})) == [
        ([7, 3], [7.62939453125e-06, -7324.21875], 65155.029296875),
        ([7, 3], [3.0517578125e-05, -122.0703125], 30273.4375)]


def test_a_cut_without_slopes_or_with_a_noise_slope_is_scaled_by_its_cost() -> None:
    """A cut with no slope (``η ≥ 1e10``) or only a noise-level one (1e-10,
    below 1e-9 · 1e10) is scaled by sqrt(1 · 1e10) = 1e5 = 2^16.61 → 2^17:
    η 7.62939453125e-06, RHS 1e10/131072 = 76293.9453125 (1e10 − 1e-10 is
    1e10 in double precision).  The next cut (slope 9.6e8) gets its own
    scale, 2^17 as in the test above, not one fixed by the first cut."""
    rows = _cut_rows(({}, 1e10, {}), ({3: 1.0}, 1e10, {3: 1e-10}), ({3: 1.0}, 9.5e9, {3: 9.6e8}))
    assert rows[0] == ([7], [7.62939453125e-06], 76293.9453125)
    assert rows[1] == ([7, 3], [7.62939453125e-06, -1e-10 / 131072], 76293.9453125)
    assert rows[2] == ([7, 3], [7.62939453125e-06, -7324.21875], 65155.029296875)


def test_dominance_compaction_keeps_one_scale_per_region() -> None:
    """Under the dominance compaction the region's first cut fixes the scale
    (η's coefficient must be the same in every cut of one η): the second cut
    of the first test is divided by 2^17 too: f −4e6/131072 = −30.517578125,
    RHS 9.92e8/131072 = 7568.359375."""
    rows = _cut_rows(({3: 1.0}, 9.5e9, {3: 9.6e8}), ({3: 2.0}, 1e9, {3: 4e6}), common=True)
    assert rows[1] == ([7, 3], [7.62939453125e-06, -30.517578125], 7568.359375)


@pytest.mark.parametrize("master", ["hand", "flextool"])
def test_cut_rows_are_well_scaled_at_objective_scale_one(
    ti_data, monolith, master, monkeypatch
) -> None:
    """At ``scale_the_objective = 1`` the raw cut rows of this model reach
    right-hand sides near 1e10, where HiGHS's absolute primal tolerance (1e-7)
    is below double precision (the last master solve ended with 2.9e-6
    residual).  Normalised cut rows solve every master to optimality with a
    residual within the tolerance, and give the investments of the
    production-scale run (within the Benders tolerance)."""
    from flextool.engine.solve._benders import _BendersMaster

    residuals: list[float] = []
    real_solve = _BendersMaster.solve

    def _spy_solve(self):
        sol = real_solve(self)
        residuals.append(float(self._wp._h.getInfo().max_primal_infeasibility))
        return sol

    monkeypatch.setattr(_BendersMaster, "solve", _spy_solve)
    M = monolith.obj
    at_one = solve_benders(
        ti_data, _REGIONS, max_iters=20, tol=1e-4,
        monolith_objective=M, master=master, scale_the_objective=1.0,
    )
    production = solve_benders(
        ti_data, _REGIONS, max_iters=20, tol=1e-4,
        monolith_objective=M, master=master,
        scale_the_objective=_LEGACY_DEFAULT_OBJECTIVE_SCALE,
    )
    assert at_one.converged
    assert residuals and max(residuals) <= 1e-7, residuals
    for conn in ("pipe_AB", "pipe_BC"):
        assert np.isclose(
            at_one.invest[conn], production.invest[conn], rtol=1e-4, atol=1e-6
        ), (conn, at_one.invest[conn], production.invest[conn])


# ---------------------------------------------------------------------------
# (5) Region subproblem Layer-2 autoscale: the scaled path FIRES on this
#     fixture (guards against a silent no-op regression) AND yields the same
#     optimum + valid LB as the un-autoscaled path.  The two "sharp edges" —
#     the physical→scaled boundary-flow PIN (×col_factor) and the dual/cost
#     UNSCALE (×col_factor) that keeps the cut math consistent — are exercised
#     end-to-end here: a wrong factor direction breaks convergence or the
#     objective/LB reconciliation below.  Run under FLEXTOOL_AUTOSCALE_STRICT=1
#     so a missing autoscale-registry family is loud (CLAUDE.md invariant #1)
#     rather than a silent revert to an un-scaled LP.
# ---------------------------------------------------------------------------


def test_region_layer2_fires_and_matches_unscaled(
    ti_data, monolith, monkeypatch
) -> None:
    from flextool.engine.solve import _benders as _b

    M = monolith.obj
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")

    # --- Scaled run (default ScalingMode.FULL).  Spy on the region Layer-2
    # apply so we can assert it ACTUALLY fired (non-None plan) on >= 1 region —
    # without this guard the whole suite could stay green while the fix
    # silently no-ops (e.g. a broken trigger gate).
    seen = {"regions": 0, "with_plan": 0}
    _real_apply = _b._apply_region_autoscale

    def _spy_apply(pb, cfg, name, **kwargs):
        plan = _real_apply(pb, cfg, name, **kwargs)
        seen["regions"] += 1
        seen["with_plan"] += int(plan is not None)
        return plan

    monkeypatch.setattr(_b._loop, "_apply_region_autoscale", _spy_apply)
    monkeypatch.setenv("FLEXTOOL_SCALING", "full")
    # The regions' own spread does not reach the default 9-decade trigger
    # since the cross-region half-flows carry an inf capacity (no limit, no
    # row) instead of the former 1e12 stand-in, which alone tripped it.  A
    # 1-decade trigger keeps Layer 2 firing here, so this still guards the
    # region pin / unscale sharp edges.
    import dataclasses

    from flextool.engine.autoscale import resolve_scaling_config

    low_trigger = dataclasses.replace(resolve_scaling_config(None), threshold_decades=1.0)
    scaled = solve_benders(
        ti_data, _REGIONS, max_iters=20, tol=1e-4,
        monolith_objective=M, master="flextool", scaling_config=low_trigger,
    )

    assert seen["regions"] == len(_REGIONS)
    assert seen["with_plan"] >= 1, (
        "Layer-2 did not fire on ANY region — the scaled path is a no-op, so "
        "this fixture no longer guards the region-autoscale code; lower the "
        "trigger threshold or pick a wider-spread fixture"
    )
    assert scaled.converged, (
        f"autoscaled Benders did not converge: gap={scaled.gap:.3e} after "
        f"{scaled.iterations} iters"
    )
    assert np.isclose(scaled.total_objective, M, rtol=1e-4), (
        f"autoscaled UB {scaled.total_objective:.8e} != monolith M {M:.8e}"
    )
    assert scaled.lower_bound <= M * (1 + 1e-9), (
        f"autoscaled LB {scaled.lower_bound:.8e} EXCEEDS M {M:.8e} — invalid"
    )

    # --- Unscaled run (Layer-2 OFF): must reach the same optimum.  The two
    # solves take different simplex paths (differently-scaled matrices), so
    # compare the OBJECTIVE strictly but do not require identical vertices.
    monkeypatch.setattr(_b._loop, "_apply_region_autoscale", _real_apply)
    monkeypatch.setenv("FLEXTOOL_SCALING", "off")
    unscaled = solve_benders(
        ti_data, _REGIONS, max_iters=20, tol=1e-4,
        monolith_objective=M, master="flextool",
    )
    assert unscaled.converged
    assert np.isclose(scaled.total_objective, unscaled.total_objective, rtol=1e-4), (
        f"autoscaled UB {scaled.total_objective:.8e} != un-autoscaled "
        f"{unscaled.total_objective:.8e} — Layer-2 changed the optimum"
    )
