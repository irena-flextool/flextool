"""The solver noise of a solution is snapped once, where the solution is read (``engine.output._solution_noise``).

Floor of a column, model units: ``tol_p · 2^(−ubs) / cf``.  Every case below uses HiGHS' default tolerance 1e-7,
``user_bound_scale`` −3 and the Layer-2 column factor 2 (``x_LP = 2 · x``) unless it says otherwise, so the floor
is 1e-7 · 8 / 2 = 4e-7 and the interior threshold 100 × 4e-7 = 4e-5.  Reduced costs ``z`` are in model units
(``z_LP = z / cf``); the at-bound test compares ``|x_LP − b_LP|`` with ``|z_LP|``.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from flextool.engine.output._solution_noise import INTERIOR_K, UNKNOWN_TOLERANCE, snap_solution, solve_method


class _Var:
    def __init__(self, col_ids, lower=0.0, upper=float("inf"), integer=False):
        self.frame = pl.DataFrame({"col_id": col_ids})
        self.lower, self.upper, self.integer = lower, upper, integer

    def col_lower(self):
        return self.lower

    def col_upper(self):
        return self.upper


def _sol(x, z=None, *, vars, facts=None, cf=2.0, **attrs):
    n = len(x)
    sol = SimpleNamespace(col_value=np.array(x, dtype=float),
                          col_dual=np.array(z if z is not None else [0.0] * n, dtype=float),
                          _vars=vars, layer2_col_factors=np.full(n, cf) if cf is not None else None, **attrs)
    if facts is not None:
        sol.pre_unscale_highs_outcome = facts
    return sol


_PROBLEM = SimpleNamespace(_solver_options={})
_INTERIOR = {"basis_validity": 0, "user_bound_scale": -3}
_VERTEX = {"basis_validity": 1, "user_bound_scale": -3}


def test_interior_column_at_its_bound_by_its_reduced_cost_is_zero() -> None:
    """x = 5e-5 (x_LP 1e-4) is above 100 × floor (4e-5), but its reduced cost z = 4e-3 (z_LP 2e-3) shows it at its
    lower bound 0: |1e-4 − 0| < 2e-3 → 0.  The same value with z = 4e-5 (z_LP 2e-5 < 1e-4) may be real: kept.
    3.9e-5 ≤ 4e-5 → 0 by the threshold.  10 is kept.  A column at its lower bound 1 (b_LP 2) with x = 1.00001
    (|2.00002 − 2| = 2e-5 < z_LP 2e-3) takes its bound, 1."""
    sol = _sol([5e-5, 5e-5, 3.9e-5, 10.0, 1.00001], [4e-3, 4e-5, 0.0, 0.0, 4e-3],
               vars={"v_flow": _Var([0, 1, 2, 3]), "v_state": _Var([4], lower=2.0)}, facts=_INTERIOR)
    floors = snap_solution(sol, _PROBLEM)
    assert sol.col_value.tolist() == [0.0, 5e-5, 0.0, 10.0, 1.0]
    assert floors.interior and floors.k == INTERIOR_K
    assert floors.threshold("v_flow") == pytest.approx(4e-5)


def test_vertex_floor_is_the_tolerance_in_the_column_units() -> None:
    """Vertex (a valid basis): 3.9e-7 ≤ 4e-7 → 0, 4.1e-7 kept, −3.9e-7 → 0; the reduced cost is not read (5e-5
    with z 4e-3 is kept).  The same 3.9e-5 of an interior solve is 0 (threshold 4e-5)."""
    sol = _sol([3.9e-7, 4.1e-7, -3.9e-7, 5e-5], [0.0, 0.0, 0.0, 4e-3], vars={"v_flow": _Var([0, 1, 2, 3],
                                                                                             lower=-np.inf)},
               facts=_VERTEX)
    floors = snap_solution(sol, _PROBLEM)
    assert sol.col_value.tolist() == [0.0, 4.1e-7, 0.0, 5e-5]
    assert not floors.interior and floors.threshold("v_flow") == pytest.approx(4e-7)
    interior = _sol([3.9e-5], vars={"v_flow": _Var([0])}, facts=_INTERIOR)
    snap_solution(interior, _PROBLEM)
    assert interior.col_value.tolist() == [0.0]


def test_a_small_real_value_above_the_floor_is_kept() -> None:
    """A 14 571 MW VRE plant (unit size 1000) curtailed by 0.01 MW: v_flow 14.57099 (flow 14 570.99 MW) and every
    value ≥ 1e-5 is far above the floor 4e-7: nothing moves (the old relative rule hid ≤ 0.015 MW)."""
    sol = _sol([14.57099, 1e-5], vars={"v_flow": _Var([0, 1])}, facts=_VERTEX)
    snap_solution(sol, _PROBLEM)
    assert sol.col_value.tolist() == [14.57099, 1e-5]


def test_integer_columns_round_within_the_integrality_tolerance() -> None:
    """mip_feasibility_tolerance 1e-6 (HiGHS default): 2.0000004 → 2, 1.9 kept; a MIP is a vertex."""
    sol = _sol([2.0000004, 1.9, 3e-7], vars={"v_online_integer": _Var([0, 1], integer=True), "v_flow": _Var([2])},
               facts=_INTERIOR, cf=1.0)
    floors = snap_solution(sol, _PROBLEM)
    assert sol.col_value.tolist() == [2.0, 1.9, 0.0]
    assert not floors.interior and floors.threshold("v_online_integer") == 1e-6


def test_unknown_tolerance_falls_back_to_1e_6() -> None:
    """A commercial solve whose options name no tolerance: 1e-6, no user_bound_scale, no Layer 2 → floor 1e-6:
    9e-7 → 0, 1.1e-6 kept.  Its FeasibilityTol 1e-8 → floor 1e-8.  Crossover 0 → interior, 100 × 1e-6."""
    assert UNKNOWN_TOLERANCE == 1e-6
    sol = _sol([9e-7, 1.1e-6], vars={"v_flow": _Var([0, 1])}, cf=None, shim_solver="gurobi")
    snap_solution(sol, None)
    assert sol.col_value.tolist() == [0.0, 1.1e-6]
    option = SimpleNamespace(name="FeasibilityTol", value="1e-8", layer="solver_arguments")
    tight = _sol([9e-9, 1.1e-8], vars={"v_flow": _Var([0, 1])}, cf=None, shim_solver="gurobi",
                 flextool_commercial_options=[option])
    snap_solution(tight, None)
    assert tight.col_value.tolist() == [0.0, 1.1e-8]
    barrier = _sol([9e-5], vars={"v_flow": _Var([0])}, cf=None, shim_solver="gurobi",
                   flextool_commercial_options=[SimpleNamespace(name="Crossover", value="0", layer="opt")])
    assert solve_method(barrier, None)[1]
    snap_solution(barrier, None)
    assert barrier.col_value.tolist() == [0.0]


def test_save_memory_highs_reads_the_basis_of_the_solution_file(tmp_path) -> None:
    """``--save-memory``: the solution file's basis section (``None`` after an interior point without crossover)
    tells the method; without it the options do (ipx with run_crossover off → interior)."""
    from flextool.engine.solve._subprocess_solve import _parse_highs_sol

    text = ("Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 1\n# Columns 1\nC0000001 1\n"
            "# Rows 1\nR0000002 1\n\n# Dual solution values\nFeasible\n# Columns 1\nC0000001 0\n# Rows 1\n"
            "R0000002 1\n\n# Basis\nHiGHS_basis_file v2\nNone\n")
    path = tmp_path / "s.sol"
    path.write_text(text, encoding="utf-8")
    facts: dict = {}
    _parse_highs_sol(path, 1, 1, require_primal=True, facts=facts)
    assert facts == {"basis_valid": False, "dual_valid": True}
    sol = _sol([0.0], vars={"v_flow": _Var([0])}, shim_solver="highs", shim_basis_valid=False)
    assert solve_method(sol, _PROBLEM)[1]
    sol.shim_basis_valid = True
    assert not solve_method(sol, _PROBLEM)[1]
    sol.shim_basis_valid = None
    options = SimpleNamespace(_solver_options={"solver": "ipx", "run_crossover": "off", "user_bound_scale": -3})
    assert solve_method(sol, options)[1:4] == (True, 1e-7, -3)


def test_merged_floors_take_the_largest_threshold_of_each_family() -> None:
    """A Benders master (vertex, tol 1e-7: v_invest_p 1e-7) and a region (interior, tol 1e-7: v_invest_p 1e-5,
    v_flow 4e-5): v_invest_p max(1e-7, 1e-5) = 1e-5, v_flow 4e-5 (the master has none), interior, k = 100."""
    from flextool.engine.output._solution_noise import NoiseFloors, merge_floors

    master = NoiseFloors(interior=False, tolerance=1e-7, bound_scale=0, k=1.0, integrality=1e-6,
                         family={"v_invest_p": 1e-7}, snapped=2)
    region = NoiseFloors(interior=True, tolerance=1e-7, bound_scale=-3, k=INTERIOR_K, integrality=1e-6,
                         family={"v_invest_p": 1e-5, "v_flow": 4e-5}, snapped=3)
    merged = merge_floors([master, None, region])
    assert merged.family == {"v_invest_p": 1e-5, "v_flow": 4e-5}
    assert merged.interior and merged.k == INTERIOR_K and merged.snapped == 5
    assert merge_floors([None]) is None
