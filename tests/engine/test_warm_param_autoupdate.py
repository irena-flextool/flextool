"""What polar-high's ``WarmProblem.update_param`` refuses, and where it changes nothing.

FlexTool does not call it: it reuses a built LP only for an identical sub-solve (``solve/_warm``).  polar-high's own
tests hold the update of the LP cells, not the three rules here.
"""
from __future__ import annotations

import polars as pl
import pytest

from polar_high import Param, Problem, Sum, WarmProblem

pytestmark = pytest.mark.solver


def _toy_problem(p_cap: Param, p_price: Param, p_dur: Param) -> Problem:
    """Tiny 2-time-step LP:

        min Σ_t  v[t] * p_price[t] * p_dur[t]
        s.t.    v[t]                        ≤ p_cap[t]      ∀ t
                Σ_t v[t] * p_dur[t]         ≥ 5                       (demand)
                v[t]                        ≥ 0
    """
    p = Problem()
    dt = pl.DataFrame({"t": [0, 1]})
    v = p.add_var("v", ("t",), dt, lower=0.0)
    # bound:  v[t] ≤ p_cap[t]
    p.add_cstr("cap_eq", over=dt, sense="<=",
               lhs_terms={"v": v},
               rhs_terms={"cap": p_cap})
    # demand:  Σ v[t] * p_dur[t] ≥ 5
    p.add_cstr("demand_eq", over=None, sense=">=",
               lhs_terms={"v_dur": Sum(v * p_dur)},
               rhs_terms={"target": 5.0})
    # obj:  Σ v[t] * p_price[t] * p_dur[t]
    p.set_objective(Sum(v * p_price * p_dur), sense="min")
    return p


def _solve_cold(p_cap: Param, p_price: Param,
                p_dur: Param) -> float:
    p = _toy_problem(p_cap, p_price, p_dur)
    sol = p.solve()
    assert sol.optimal
    return float(sol.obj)


def test_update_param_obj_skipped_no_corruption() -> None:
    """When ``Sum(...)`` over a Param's dim collapses it, the engine
    drops tracking for that Param on the affected term — calling
    ``update_param`` for it then reaches no LP cells and silently
    no-ops on those terms.  This is correct behaviour: callers who
    need objective coef updates use ``update_obj_coef`` (which
    overwrites the cost vector).  The test verifies that misuse
    does NOT corrupt the LP — the warm solve still matches a cold
    rebuild WITH THE OLD VALUES (because the price update never
    landed)."""
    cap = Param(("t",), pl.DataFrame({"t": [0, 1], "value": [10.0, 10.0]}),
                name="p_cap")
    price = Param(("t",), pl.DataFrame({"t": [0, 1], "value": [3.0, 4.0]}),
                  name="p_price")
    dur = Param(("t",), pl.DataFrame({"t": [0, 1], "value": [2.0, 2.0]}),
                name="p_dur")

    p = _toy_problem(cap, price, dur)
    wp = WarmProblem(p)
    wp.declare_mutable("p_price")  # tracked, but Sum eats the dim
    wp.solve()

    new_price = Param(("t",),
                      pl.DataFrame({"t": [0, 1], "value": [10.0, 1.0]}),
                      name="p_price")
    # Should not corrupt the LP — but won't actually update obj coefs.
    wp.update_param("p_price", new_price)
    sol = wp.solve()

    obj_cold_old_price = _solve_cold(cap, price, dur)
    assert abs(sol.obj - obj_cold_old_price) < 1e-9, (
        f"warm={sol.obj} should still match cold-with-old-price "
        f"{obj_cold_old_price} since Sum eats the dim")


def test_undeclared_update_raises() -> None:
    """``update_param("p_x", ...)`` for a Param that wasn't declared
    mutable BEFORE the first solve must raise a clear error rather
    than silently no-op."""
    cap = Param(("t",), pl.DataFrame({"t": [0, 1], "value": [10.0, 10.0]}),
                name="p_cap")
    price = Param(("t",), pl.DataFrame({"t": [0, 1], "value": [3.0, 4.0]}),
                  name="p_price")
    dur = Param(("t",), pl.DataFrame({"t": [0, 1], "value": [1.0, 1.0]}),
                name="p_dur")

    p = _toy_problem(cap, price, dur)
    wp = WarmProblem(p)
    # NOTE: deliberately did NOT call declare_mutable.
    wp.solve()
    with pytest.raises(ValueError, match="not declared mutable"):
        wp.update_param("p_price", price)


def test_declare_mutable_after_build_raises() -> None:
    """``declare_mutable`` must be called BEFORE the first solve;
    after the LP is built the tracking state is fixed."""
    cap = Param(("t",), pl.DataFrame({"t": [0, 1], "value": [10.0, 10.0]}),
                name="p_cap")
    price = Param(("t",), pl.DataFrame({"t": [0, 1], "value": [3.0, 4.0]}),
                  name="p_price")
    dur = Param(("t",), pl.DataFrame({"t": [0, 1], "value": [1.0, 1.0]}),
                name="p_dur")

    p = _toy_problem(cap, price, dur)
    wp = WarmProblem(p)
    wp.solve()
    with pytest.raises(RuntimeError, match="already been built"):
        wp.declare_mutable("p_price")
