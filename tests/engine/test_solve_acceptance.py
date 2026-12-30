"""Unit tests for the solve accept/reject policy.

Exercises :func:`flextool.engine.solve._acceptance.classify_acceptance`
as a pure function over synthesised solver diagnostics — no DB, no live
solve.  The central regression case is the observed crossover-off roll:
HiGHS status ``kUnknown``, primal feasible, ``primal_dual_objective_error
== 0.00477`` — which must be ACCEPTED as near-optimal, with no misleading
scaling hint.
"""

from __future__ import annotations

import dataclasses
import math
import types

import pytest

from polar_high import SolveDiagnostics
from polar_high.autoscale import RangeReport

from flextool.engine.solve._acceptance import classify_acceptance

pytestmark = pytest.mark.platform


# --- stubs ------------------------------------------------------------------


class _StubSolution:
    """Minimal stand-in for :class:`polar_high.Solution`.

    Exposes only what ``classify_acceptance`` touches: ``optimal``,
    ``primal_feasibility_tolerance`` and ``solve_diagnostics()``.
    """

    def __init__(
        self,
        *,
        optimal: bool,
        diagnostics: SolveDiagnostics | None,
        primal_feasibility_tolerance: float = 1e-7,
    ) -> None:
        self.optimal = optimal
        self._diag = diagnostics
        self.primal_feasibility_tolerance = primal_feasibility_tolerance

    def solve_diagnostics(self) -> SolveDiagnostics | None:
        return self._diag


def _diag(
    *,
    status_name: str,
    primal_feasible: bool = True,
    dual_feasible: bool = False,
    num_primal_infeasibilities: int = 0,
    max_primal_infeasibility: float = 7.16e-8,
    max_relative_primal_infeasibility: float = 1.89e-11,
    primal_dual_objective_error: float = 0.00477,
) -> SolveDiagnostics:
    """Build a SolveDiagnostics; defaults reproduce the observed roll."""
    return SolveDiagnostics(
        model_status=None,
        model_status_name=status_name,
        primal_feasible=primal_feasible,
        dual_feasible=dual_feasible,
        num_primal_infeasibilities=num_primal_infeasibilities,
        num_dual_infeasibilities=0,
        max_primal_infeasibility=max_primal_infeasibility,
        max_relative_primal_infeasibility=max_relative_primal_infeasibility,
        max_dual_infeasibility=1e-7,
        primal_dual_objective_error=primal_dual_objective_error,
        objective_value=3196.89,
    )


def _range_report(*, trigger: bool) -> RangeReport:
    return RangeReport(
        matrix=(1e-3, 8e4),
        cost=(6e-3, 2e2),
        bound=(math.nan, math.nan),
        rhs=(1e-4, 5e3),
        cross_group_max_ratio=8e7,
        trigger=trigger,
    )


# --- accept paths -----------------------------------------------------------


def test_optimal_accepted_outright() -> None:
    acc = classify_acceptance(
        _StubSolution(optimal=True, diagnostics=None),
        ranges_post=None,
        solve_name="s",
    )
    assert acc.accepted
    assert not acc.near_optimal
    assert acc.message == ""
    assert acc.scaling_hint is None


def test_kunknown_near_optimal_accepted() -> None:
    """The exact observed failure: kUnknown, primal feasible, pd=0.00477."""
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_diag(status_name="kUnknown")),
        ranges_post=_range_report(trigger=False),
        solve_name="st_roll",
    )
    assert acc.accepted
    assert acc.near_optimal
    assert "st_roll" in acc.message
    assert "0.477%" in acc.message
    assert "Using the primal solution" in acc.message
    # A well-conditioned accepted solve must never carry a scaling hint.
    assert acc.scaling_hint is None


def test_kunknown_near_optimal_notes_dual_feasibility() -> None:
    acc = classify_acceptance(
        _StubSolution(
            optimal=False,
            diagnostics=_diag(status_name="kUnknown", dual_feasible=True),
        ),
        ranges_post=None,
        solve_name="s",
    )
    assert acc.accepted and acc.near_optimal
    assert "dual solution is also feasible" in acc.message


# --- reject paths -----------------------------------------------------------


def test_kunknown_large_gap_rejected() -> None:
    acc = classify_acceptance(
        _StubSolution(
            optimal=False,
            diagnostics=_diag(
                status_name="kUnknown", primal_dual_objective_error=0.03
            ),
        ),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert "objective error" in acc.message
    assert "3.000%" in acc.message


def test_kunknown_primal_infeasible_rejected() -> None:
    acc = classify_acceptance(
        _StubSolution(
            optimal=False,
            diagnostics=_diag(
                status_name="kUnknown",
                primal_feasible=False,
                num_primal_infeasibilities=5,
                max_relative_primal_infeasibility=1e-3,
            ),
        ),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert "NOT" in acc.message and "feasible" in acc.message
    assert "5 infeasibilities" in acc.message


def test_kunknown_abs_infeasibility_over_margin_rejected() -> None:
    """Primal passes the relative check but blows the absolute backstop
    (max_primal_infeasibility > tol * margin)."""
    acc = classify_acceptance(
        _StubSolution(
            optimal=False,
            diagnostics=_diag(
                status_name="kUnknown",
                max_primal_infeasibility=1e-4,  # >> 1e-7 * 10
            ),
            primal_feasibility_tolerance=1e-7,
        ),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted


def test_reject_message_names_the_failing_checks_not_the_passing_one() -> None:
    """Relative 4e-7 <= 1e-6 passes, but 12 rows and absolute 2.5 >
    1e-7 x 10 = 1e-6 fail.  The message must not claim 4e-7 > 1e-6."""
    acc = classify_acceptance(
        _StubSolution(
            optimal=False,
            diagnostics=_diag(
                status_name="kUnknown",
                primal_feasible=False,
                num_primal_infeasibilities=12,
                max_primal_infeasibility=2.5,
                max_relative_primal_infeasibility=4e-7,
            ),
            primal_feasibility_tolerance=1e-7,
        ),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert "4.00e-07 > " not in acc.message
    assert "max relative primal infeasibility 4.00e-07 <= 1.0e-06 passes" in acc.message
    assert "12 infeasibilities" in acc.message
    assert "max absolute primal infeasibility 2.5 > 1.0e-06" in acc.message


@pytest.mark.parametrize(
    "status_name,needle",
    [
        ("kInfeasible", "infeasible"),
        ("kUnbounded", "unbounded"),
        ("kTimeLimit", "time limit"),
        ("kIterationLimit", "iteration limit"),
        ("kSolveError", "solve stage"),
        ("kPresolveError", "presolve stage"),
        ("kPostsolveError", "postsolve stage"),
    ],
)
def test_failure_status_rejected_with_precise_cause(
    status_name: str, needle: str
) -> None:
    acc = classify_acceptance(
        _StubSolution(
            optimal=False,
            diagnostics=_diag(status_name=status_name, primal_feasible=False),
        ),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert not acc.near_optimal
    assert needle in acc.message
    # The scaling advice must NOT masquerade as the cause of a real failure.
    assert "scaling MAY be" not in acc.message


def test_unrecognised_status_says_unknown_reason() -> None:
    acc = classify_acceptance(
        _StubSolution(
            optimal=False,
            diagnostics=_diag(status_name="kSomethingNew"),
        ),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert "could not be determined" in acc.message


def test_no_diagnostics_rejected_honestly() -> None:
    """Subprocess/commercial shim path: no queryable handle → cannot verify
    → reject with an honest 'no diagnostics available' message."""
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=None),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert "no solver diagnostics are available" in acc.message
    assert acc.scaling_hint is None


def test_missing_solve_diagnostics_method_degrades_not_crashes() -> None:
    """A result object without ``solve_diagnostics`` (a solver shim's stand-in) must degrade to the
    honest 'cannot diagnose → reject' path, never AttributeError the cascade."""

    class _OldSolution:
        optimal = False
        primal_feasibility_tolerance = 1e-7
        # deliberately no ``solve_diagnostics`` attribute

    acc = classify_acceptance(
        _OldSolution(),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert "no solver diagnostics are available" in acc.message
    assert acc.scaling_hint is None


# --- scaling-hint gating ----------------------------------------------------


def test_reject_scaling_hint_only_when_post_trigger() -> None:
    # post-ranges still ill-conditioned → hint present
    acc = classify_acceptance(
        _StubSolution(
            optimal=False, diagnostics=_diag(status_name="kInfeasible")
        ),
        ranges_post=_range_report(trigger=True),
        solve_name="s",
    )
    assert acc.scaling_hint is not None
    assert "scaling MAY be" in acc.scaling_hint

    # post-ranges well-conditioned → no hint
    acc2 = classify_acceptance(
        _StubSolution(
            optimal=False, diagnostics=_diag(status_name="kInfeasible")
        ),
        ranges_post=_range_report(trigger=False),
        solve_name="s",
    )
    assert acc2.scaling_hint is None

    # no post-ranges computed → no hint
    acc3 = classify_acceptance(
        _StubSolution(
            optimal=False, diagnostics=_diag(status_name="kInfeasible")
        ),
        ranges_post=None,
        solve_name="s",
    )
    assert acc3.scaling_hint is None



@pytest.mark.parametrize(("highs_options", "suggests_one_thread"), [
    ({"parallel": "off", "threads": 1}, False),  # a serial solve has done what the line suggests
    ({"parallel": "on", "threads": 4}, True),    # --highs-threads 4
    ({"threads": 4}, True),                      # parallel absent: HiGHS' own default, choose
    (None, False),                               # another solver: --highs-threads does not apply
])
def test_scaling_hint_suggests_one_thread_only_for_parallel_highs(highs_options, suggests_one_thread) -> None:
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_diag(status_name="kInfeasible")),
        ranges_post=_range_report(trigger=True),
        solve_name="s",
        highs_options=highs_options,
    )
    assert acc.scaling_hint is not None
    assert ("--highs-threads 1" in acc.scaling_hint) is suggests_one_thread
    assert "--scaling=solver_only" in acc.scaling_hint

# --- env overrides ----------------------------------------------------------


def test_kill_switch_disables_near_optimal(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_ACCEPT_NEAR_OPTIMAL", "0")
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_diag(status_name="kUnknown")),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert "FLEXTOOL_ACCEPT_NEAR_OPTIMAL=0" in acc.message


def test_pd_gap_env_override_tightens(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_ACCEPT_PD_GAP", "1e-3")
    # 0.00477 now exceeds the tightened 1e-3 gap → reject.
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_diag(status_name="kUnknown")),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert "objective error" in acc.message


def test_pd_gap_env_override_loosens(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_ACCEPT_PD_GAP", "5e-2")
    acc = classify_acceptance(
        _StubSolution(
            optimal=False,
            diagnostics=_diag(
                status_name="kUnknown", primal_dual_objective_error=0.03
            ),
        ),
        ranges_post=None,
        solve_name="s",
    )
    assert acc.accepted and acc.near_optimal


# --- relative ceiling follows the solve's own tolerance ----------------------
#
# Ceiling = max(1e-6, 10 x primal_feasibility_tolerance), unless
# FLEXTOOL_ACCEPT_PRIMAL_REL is set.  Hand derivation:
#   tol 1e-7 (HiGHS default): 10 x 1e-7 = 1e-6, max(1e-6, 1e-6) = 1e-6
#   tol 1e-3:                 10 x 1e-3 = 1e-2, max(1e-6, 1e-2) = 1e-2
#   tol 0 (no live handle):   max(1e-6, 0)                      = 1e-6


@pytest.mark.parametrize(
    ("tolerance", "ceiling"), [(1e-7, 1e-6), (1e-3, 1e-2), (1e-8, 1e-6), (0.0, 1e-6)],
)
def test_relative_ceiling_follows_the_tolerance(monkeypatch, tolerance, ceiling) -> None:
    from flextool.engine.solve._acceptance import primal_rel_ceiling

    monkeypatch.delenv("FLEXTOOL_ACCEPT_PRIMAL_REL", raising=False)
    assert primal_rel_ceiling(tolerance) == pytest.approx(ceiling, rel=1e-12)


def _reported_unknown_status(tolerance: float) -> _StubSolution:
    """The reported dual-simplex solve: status Unknown with 124 dual
    infeasibilities, 0 primal infeasibilities, max primal infeasibility
    9.93e-4 (relative 5.82e-5), primal-dual objective error 7.4e-13."""
    return _StubSolution(
        optimal=False,
        diagnostics=_diag(
            status_name="kUnknown",
            max_primal_infeasibility=9.93e-4,
            max_relative_primal_infeasibility=5.82e-5,
            primal_dual_objective_error=7.4e-13,
        ),
        primal_feasibility_tolerance=tolerance,
    )


def test_loose_tolerance_solve_accepted_near_optimal(monkeypatch) -> None:
    """tol 1e-3: 5.82e-5 <= ceiling 1e-2; absolute 9.93e-4 <= 10 x 1e-3;
    gap 7.4e-13 <= 1e-2 -> accepted.  5.82e-5 > 1e-6, so it passes only
    because of the tolerance-derived ceiling (the notice flag is set)."""
    monkeypatch.delenv("FLEXTOOL_ACCEPT_PRIMAL_REL", raising=False)
    acc = classify_acceptance(_reported_unknown_status(1e-3), ranges_post=None, solve_name="s")
    assert acc.accepted and acc.near_optimal, acc.message
    assert acc.above_fixed_ceiling


def test_default_tolerance_rejects_the_same_residual(monkeypatch) -> None:
    """tol 1e-7: ceiling 1e-6 < 5.82e-5 -> rejected as primal infeasible."""
    monkeypatch.delenv("FLEXTOOL_ACCEPT_PRIMAL_REL", raising=False)
    acc = classify_acceptance(_reported_unknown_status(1e-7), ranges_post=None, solve_name="s")
    assert not acc.accepted
    assert "NOT feasible" in acc.message
    assert "5.82e-05 > 1.0e-06" in acc.message


def test_accept_within_the_fixed_floor_needs_no_notice(monkeypatch) -> None:
    """The observed crossover-off roll (relative 1.89e-11 <= 1e-6) was
    accepted before too: no behaviour-change notice."""
    monkeypatch.delenv("FLEXTOOL_ACCEPT_PRIMAL_REL", raising=False)
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_diag(status_name="kUnknown")),
        ranges_post=None,
        solve_name="s",
    )
    assert acc.accepted and not acc.above_fixed_ceiling


def test_explicit_primal_rel_knob_wins_over_the_derived_ceiling(monkeypatch) -> None:
    """A set FLEXTOOL_ACCEPT_PRIMAL_REL replaces the derived ceiling, both
    ways: 1e-6 rejects the tol-1e-3 solve (derived would accept), 1e-4
    accepts 5.82e-5 at tol 1e-7 (derived 1e-6 would reject; the absolute
    backstop is moved out of the way with the margin knob)."""
    from flextool.engine.solve._acceptance import primal_rel_ceiling

    monkeypatch.setenv("FLEXTOOL_ACCEPT_PRIMAL_REL", "1e-6")
    assert primal_rel_ceiling(1e-3) == 1e-6
    acc = classify_acceptance(_reported_unknown_status(1e-3), ranges_post=None, solve_name="s")
    assert not acc.accepted
    assert "5.82e-05 > 1.0e-06" in acc.message

    monkeypatch.setenv("FLEXTOOL_ACCEPT_PRIMAL_REL", "1e-4")
    monkeypatch.setenv("FLEXTOOL_ACCEPT_PRIMAL_ABS_MARGIN", "1e5")
    acc = classify_acceptance(_reported_unknown_status(1e-7), ranges_post=None, solve_name="s")
    assert acc.accepted and acc.near_optimal
    assert not acc.above_fixed_ceiling  # the user's own limit, not the new rule


def test_malformed_primal_rel_knob_falls_back_to_the_derived_ceiling(monkeypatch) -> None:
    from flextool.engine.solve._acceptance import primal_rel_ceiling

    for raw in ("abc", "0", "-1e-3"):
        monkeypatch.setenv("FLEXTOOL_ACCEPT_PRIMAL_REL", raw)
        assert primal_rel_ceiling(1e-3) == pytest.approx(1e-2, rel=1e-12)


# --- an LP with rows but no variables (HiGHS: kModelEmpty) -------------------


def _variable_free_highs(row_lower: list[float], row_upper: list[float]):
    """A real HiGHS run of an LP with these rows and no column: HiGHS reports ``kModelEmpty`` and ignores the
    rows."""
    import highspy
    import numpy as np

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    lp = highspy.HighsLp()
    lp.num_col_ = 0
    lp.num_row_ = len(row_lower)
    lp.row_lower_ = np.array(row_lower, dtype=np.float64)
    lp.row_upper_ = np.array(row_upper, dtype=np.float64)
    lp.a_matrix_.start_ = np.array([0])
    h.passModel(lp)
    h.run()
    assert h.getModelStatus().name == "kModelEmpty"
    return h


def _variable_free_solution(row_lower, row_upper, row_names):
    sol = _StubSolution(optimal=False, diagnostics=_diag(status_name="kModelEmpty", primal_feasible=False))
    sol.highs = _variable_free_highs(row_lower, row_upper)
    sol.row_names = row_names
    return sol


def test_variable_free_row_that_cannot_hold_is_infeasible() -> None:
    """A hard balance ``0 = 589`` with nothing in it: infeasible, not "no variables or constraints"."""
    acc = classify_acceptance(
        _variable_free_solution([0.0, 589.0, -1.0], [0.0, 589.0, 2.0], ["holds", "balance[west,t1]", "range"]),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert acc.model_status == "kInfeasible"
    assert acc.message == (
        "solve for s is infeasible: the model has no variables, and 1 of its 3 constraints cannot hold with "
        "nothing in them: balance[west,t1] (0 not in [589, 589])")


def test_variable_free_failing_rows_are_capped_in_the_message() -> None:
    n = 7
    acc = classify_acceptance(
        _variable_free_solution([-math.inf] * n, [-1.0] * n, [f"r{i}" for i in range(n)]),
        ranges_post=None,
        solve_name="s",
    )
    assert acc.model_status == "kInfeasible"
    assert acc.message.endswith("r4 (0 not in [-inf, -1]) and 2 more")
    assert "r5" not in acc.message


def test_variable_free_rows_that_hold_say_there_is_nothing_to_solve() -> None:
    acc = classify_acceptance(
        _variable_free_solution([0.0, -math.inf], [0.0, 3.0], ["a", "b"]),
        ranges_post=None,
        solve_name="s",
    )
    assert not acc.accepted
    assert acc.model_status == "kModelEmpty"
    assert acc.message == (
        "solve for s has no variables: its 2 constraints hold with nothing in them, so there is nothing to solve")


def test_model_empty_without_a_readable_lp_keeps_the_plain_message() -> None:
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_diag(status_name="kModelEmpty", primal_feasible=False)),
        ranges_post=None,
        solve_name="s",
    )
    assert acc.model_status == "kModelEmpty"
    assert acc.message == "solve for s has no variables or constraints"


# --- time limit: a MIP keeps its incumbent with a warning, an LP stops (every solver) ------------------------


class _Var:
    def __init__(self, integer: bool) -> None:
        import polars as pl

        self.integer = integer
        self.frame = pl.DataFrame({"col_id": [0]})


def _time_limited(*, mip: bool, diagnostics=None, shim_gap: float | None = None) -> _StubSolution:
    sol = _StubSolution(optimal=False, diagnostics=diagnostics)
    sol._vars = {"x": _Var(integer=False), "u": _Var(integer=mip)}
    if diagnostics is None:  # a commercial / --save-memory result file
        sol.shim_status = "TIME_LIMIT"
        sol.shim_mip_gap = shim_gap
    return sol


@pytest.mark.parametrize("source", ["highs", "result_file"])
def test_time_limited_mip_with_a_solution_is_kept_with_a_warning(source: str) -> None:
    diagnostics = _diag(status_name="kTimeLimit", primal_feasible=True) if source == "highs" else None
    acc = classify_acceptance(
        _time_limited(mip=True, diagnostics=diagnostics, shim_gap=0.010101), ranges_post=None, solve_name="s",
    )
    assert acc.accepted and acc.limit_stopped and acc.model_status == "kTimeLimit"
    assert "time limit" in acc.message
    if source == "result_file":
        assert "1.0101%" in acc.message


@pytest.mark.parametrize("source", ["highs", "result_file"])
def test_time_limited_lp_stops_the_run(source: str) -> None:
    diagnostics = _diag(status_name="kTimeLimit", primal_feasible=True) if source == "highs" else None
    acc = classify_acceptance(_time_limited(mip=False, diagnostics=diagnostics), ranges_post=None, solve_name="s")
    assert not acc.accepted and not acc.limit_stopped and acc.model_status == "kTimeLimit"
    assert "time limit" in acc.message


def _highs_time_limit_diag(**mip_gap: float) -> types.SimpleNamespace:
    """kTimeLimit diagnostics with a feasible incumbent, with ``mip_gap`` set to the given value or absent.

    Built from a dict, so ``mip_gap`` can be left out: a diagnostics object without it (the warning then points
    to the log)."""
    d = dataclasses.asdict(_diag(status_name="kTimeLimit", primal_feasible=True))
    d.pop("mip_gap", None)
    d.update(mip_gap)
    return types.SimpleNamespace(**d)


def test_time_limited_highs_mip_names_the_gap() -> None:
    acc = classify_acceptance(
        _time_limited(mip=True, diagnostics=_highs_time_limit_diag(mip_gap=0.002286)),
        ranges_post=None, solve_name="invest_2030",
    )
    assert acc.accepted and acc.limit_stopped
    assert "not proven optimal (relative MIP gap 0.2286%)." in acc.message


@pytest.mark.parametrize(("gap", "text"), [
    (3.2e-7, "3.2e-05%"),     # below 0.01 %: significant digits, not "0.0000%" next to "not proven optimal"
    (5e-5, "0.005%"),
    (1e-4, "0.0100%"),        # from 0.01 % up: four decimals
    (0.0, "0.0000%"),
])
def test_time_limited_mip_gap_formatting(gap: float, text: str) -> None:
    acc = classify_acceptance(_time_limited(mip=True, shim_gap=gap), ranges_post=None, solve_name="s")
    assert acc.accepted and f"not proven optimal (relative MIP gap {text})." in acc.message


@pytest.mark.parametrize("gap", ["absent", math.inf, math.nan])
def test_time_limited_highs_mip_without_a_gap_points_to_the_log(gap) -> None:
    diagnostics = _highs_time_limit_diag() if gap == "absent" else _highs_time_limit_diag(mip_gap=gap)
    acc = classify_acceptance(_time_limited(mip=True, diagnostics=diagnostics), ranges_post=None, solve_name="s")
    assert acc.accepted and acc.limit_stopped
    assert "(the remaining gap is in the solver log above)" in acc.message


def test_time_limited_highs_mip_reads_the_gap_from_the_pre_unscale_snapshot() -> None:
    """The Layer-2 unscale resets the live HiGHS info; the gap comes from the snapshot taken before it."""
    sol = _time_limited(mip=True, diagnostics=_highs_time_limit_diag())   # live handle: no gap
    sol.pre_unscale_diagnostics = _highs_time_limit_diag(mip_gap=0.002286)
    acc = classify_acceptance(sol, ranges_post=None, solve_name="s")
    assert acc.accepted and "relative MIP gap 0.2286%" in acc.message


def test_time_limited_result_file_with_a_non_finite_gap_points_to_the_log() -> None:
    acc = classify_acceptance(_time_limited(mip=True, shim_gap=math.inf), ranges_post=None, solve_name="s")
    assert acc.accepted and "(the remaining gap is in the solver log above)" in acc.message


def test_time_limited_mip_without_a_solution_stops_the_run() -> None:
    acc = classify_acceptance(
        _time_limited(mip=True, diagnostics=_diag(status_name="kTimeLimit", primal_feasible=False)),
        ranges_post=None, solve_name="s",
    )
    assert not acc.accepted and acc.model_status == "kTimeLimit"


# --- every search limit and the objective target / bound: the time-limit rule extended (item 246) ----------


def _limit_diag(status_name: str, *, primal_feasible: bool, **mip_gap: float) -> types.SimpleNamespace:
    """HiGHS diagnostics of a solve stopped with *status_name*, with ``mip_gap`` set to the given value or absent
    (works with and without the ``SolveDiagnostics.mip_gap`` field)."""
    d = dataclasses.asdict(_diag(status_name=status_name, primal_feasible=primal_feasible))
    d.pop("mip_gap", None)
    d.update(mip_gap)
    return types.SimpleNamespace(**d)


def _stopped(*, mip: bool, diagnostics=None, shim_status: str | None = None, shim_solver: str | None = None,
             shim_gap: float | None = None) -> _StubSolution:
    sol = _StubSolution(optimal=False, diagnostics=diagnostics)
    sol._vars = {"x": _Var(integer=False), "u": _Var(integer=mip)}
    if diagnostics is None:  # a commercial / --save-memory result file
        sol.shim_status = shim_status
        sol.shim_mip_gap = shim_gap
        if shim_solver is not None:
            sol.shim_solver = shim_solver
    return sol


_HIGHS_NODE_OPTIONS = "HiGHS mip_max_nodes, mip_max_leaves, mip_max_stall_nodes or mip_max_improving_sols"
_WHERE = "in the solver's option file or the solve's solver_arguments"


@pytest.mark.parametrize(("name", "sol", "accepted", "model_status", "message"), [
    ("A", lambda: _stopped(mip=True, diagnostics=_limit_diag("kSolutionLimit", primal_feasible=True, mip_gap=0.0103)),
     True, "kSolutionLimit",
     "Solve invest_2030 stopped at its node or solution limit with a feasible integer solution that is not proven "
     "optimal (relative MIP gap 1.0300%). FlexTool uses this solution; raise or remove the limit "
     f"({_HIGHS_NODE_OPTIONS}, {_WHERE}) or the MIP gap for a proven one."),
    ("B", lambda: _stopped(mip=True, diagnostics=_limit_diag("kSolutionLimit", primal_feasible=False)),
     False, "kSolutionLimit",
     "solve for invest_2030 hit the node or solution limit before finding a feasible solution, so there is no "
     f"solution to use. Raise or remove the limit ({_HIGHS_NODE_OPTIONS}, {_WHERE})"),
    ("C", lambda: _stopped(mip=False, diagnostics=_limit_diag("kIterationLimit", primal_feasible=True)),
     False, "kIterationLimit",
     "solve for invest_2030 hit the iteration limit before proving optimality: it is a linear problem, and a "
     "linear solve stopped at its iteration limit has no usable solution. Raise or remove the limit (HiGHS "
     f"simplex_iteration_limit, ipm_iteration_limit or pdlp_iteration_limit, {_WHERE})"),
    ("D", lambda: _stopped(mip=True, shim_status="NODE_LIMIT", shim_solver="gurobi", shim_gap=3.2e-7),
     True, "kSolutionLimit",
     "Solve invest_2030 stopped at its node limit with a feasible integer solution that is not proven optimal "
     "(relative MIP gap 3.2e-05%). FlexTool uses this solution; raise or remove the limit (Gurobi NodeLimit, "
     f"{_WHERE}) or the MIP gap for a proven one."),
    ("E", lambda: _stopped(mip=True, diagnostics=_limit_diag("kObjectiveTarget", primal_feasible=True,
                                                               mip_gap=0.10799)),
     True, "kObjectiveTarget",
     "Solve invest_2030 stopped at its objective target with a feasible integer solution that is not proven "
     "optimal (relative MIP gap 10.7990%). FlexTool uses this solution; change or remove the objective target "
     f"(HiGHS objective_target, {_WHERE}) or the MIP gap for a proven one."),
    ("F", lambda: _stopped(mip=False, diagnostics=_limit_diag("kObjectiveBound", primal_feasible=False)),
     False, "kObjectiveBound",
     "solve for invest_2030 stopped at an objective bound before finding a feasible solution, so there is no "
     f"solution to use. Change or remove the objective bound (HiGHS objective_bound, {_WHERE})"),
    ("G", lambda: _stopped(mip=True, shim_status="USER_OBJ_LIMIT", shim_solver="gurobi", shim_gap=0.05),
     True, "kObjectiveTarget",
     "Solve invest_2030 stopped at its objective limit with a feasible integer solution that is not proven "
     "optimal (relative MIP gap 5.0000%). FlexTool uses this solution; change or remove the objective limit "
     f"(Gurobi BestObjStop or BestBdStop, {_WHERE}) or the MIP gap for a proven one."),
    ("H", lambda: _stopped(mip=True, diagnostics=_limit_diag("kMemoryLimit", primal_feasible=True)),
     False, "kMemoryLimit", "solve for invest_2030 hit the memory limit before proving optimality"),
])
def test_limit_verdict_oracle(name, sol, accepted, model_status, message) -> None:
    """Oracle cases A-H (hand-written from the rule, item 246): exact verdict and message."""
    acc = classify_acceptance(sol(), ranges_post=None, solve_name="invest_2030")
    assert (acc.accepted, acc.model_status, acc.message) == (accepted, model_status, message), name
    assert acc.limit_stopped is accepted and acc.near_optimal is accepted


def test_time_limited_lp_message_is_unchanged() -> None:
    """The LP time-limit text stays byte-identical (only the options of the other limits are new)."""
    acc = classify_acceptance(
        _stopped(mip=False, diagnostics=_limit_diag("kTimeLimit", primal_feasible=True)),
        ranges_post=None, solve_name="dispatch",
    )
    assert acc.message == (
        "solve for dispatch hit the time limit before proving optimality: it is a linear problem, and a linear "
        "solve stopped at its time limit has no usable solution. Raise the time limit (--solver-time-limit, or "
        "the solver's own time-limit parameter)"
    )


@pytest.mark.parametrize(("solver", "shim_status", "model_status", "options"), [
    ("gurobi", "NODE_LIMIT", "kSolutionLimit", "Gurobi NodeLimit"),
    ("cplex", "SOLUTION_LIMIT", "kSolutionLimit", "CPLEX mip limits solutions"),
    ("gurobi", "WORK_LIMIT", "kTimeLimit", "Gurobi WorkLimit"),
    ("copt", "NODE_LIMIT", "kSolutionLimit", "COPT NodeLimit"),
    ("highs", "SOLUTION_LIMIT", "kSolutionLimit", _HIGHS_NODE_OPTIONS),   # the --save-memory child
])
def test_result_file_limit_keeps_a_mip_and_stops_an_lp(solver, shim_status, model_status, options) -> None:
    kept = classify_acceptance(
        _stopped(mip=True, shim_status=shim_status, shim_solver=solver, shim_gap=0.02),
        ranges_post=None, solve_name="s",
    )
    assert kept.accepted and kept.limit_stopped and kept.model_status == model_status
    assert f"({options}, {_WHERE})" in kept.message and "(relative MIP gap 2.0000%)" in kept.message
    rejected = classify_acceptance(
        _stopped(mip=False, shim_status=shim_status, shim_solver=solver), ranges_post=None, solve_name="s",
    )
    assert not rejected.accepted and not rejected.limit_stopped and rejected.model_status == model_status
    assert "it is a linear problem" in rejected.message and f"({options}, {_WHERE})" in rejected.message


def test_result_file_limit_without_a_known_solver_names_the_solvers_own_parameter() -> None:
    acc = classify_acceptance(_stopped(mip=True, shim_status="NODE_LIMIT"), ranges_post=None, solve_name="s")
    assert acc.accepted and "raise or remove the limit (the solver's own node limit parameter)" in acc.message


def test_save_memory_child_limit_without_a_feasible_primal_is_rejected() -> None:
    sol = _stopped(mip=True, shim_status="SOLUTION_LIMIT", shim_solver="highs")
    sol.shim_primal_feasible = False
    acc = classify_acceptance(sol, ranges_post=None, solve_name="s")
    assert not acc.accepted and acc.model_status == "kSolutionLimit"
    assert "before finding a feasible solution" in acc.message


@pytest.mark.parametrize("shim_status", ["MEM_LIMIT", "SUBOPTIMAL", "NUMERIC", "INTERRUPTED", "OBJECTIVE_LIMIT"])
def test_other_stops_still_stop_the_run(shim_status: str) -> None:
    """A memory limit, an interrupt, Gurobi SUBOPTIMAL / NUMERIC and CPLEX's LP objective-limit abort stay
    rejected, a MIP included."""
    acc = classify_acceptance(
        _stopped(mip=True, shim_status=shim_status, shim_solver="gurobi"), ranges_post=None, solve_name="s",
    )
    assert not acc.accepted and not acc.limit_stopped


def test_kill_switch_rejects_a_limit_stopped_mip(monkeypatch) -> None:
    """``FLEXTOOL_ACCEPT_NEAR_OPTIMAL=0`` rejects every status other than optimal, a limit-stopped MIP too."""
    monkeypatch.setenv("FLEXTOOL_ACCEPT_NEAR_OPTIMAL", "0")
    for sol in (
        _stopped(mip=True, diagnostics=_limit_diag("kTimeLimit", primal_feasible=True, mip_gap=0.01)),
        _stopped(mip=True, shim_status="NODE_LIMIT", shim_solver="gurobi", shim_gap=0.01),
    ):
        acc = classify_acceptance(sol, ranges_post=None, solve_name="s")
        assert not acc.accepted and not acc.limit_stopped
        assert "near-optimal acceptance is disabled (FLEXTOOL_ACCEPT_NEAR_OPTIMAL=0)" in acc.message


def test_a_solve_that_only_suggests_something_is_not_judged_by_the_rules_of_the_user(monkeypatch) -> None:
    """Stopped at its first solution, as the search for the rows of an integer problem asks for."""
    monkeypatch.setenv("FLEXTOOL_ACCEPT_NEAR_OPTIMAL", "0")
    first = _stopped(mip=True, diagnostics=_limit_diag("kSolutionLimit", primal_feasible=True, mip_gap=0.5))
    assert [classify_acceptance(first, ranges_post=None, solve_name="s", rules_of_user=rules).accepted for rules in (True, False)] == [False, True]


def _knapsack(*, integer: bool = True):
    """60 binaries, 5 rows (``numpy.default_rng(1)``, weights and values in [10, 100), each capacity a third of
    its row's weight); MIP optimum -1747."""
    import numpy as np
    import polars as pl
    from polar_high import Param, Problem, Sum

    rng = np.random.default_rng(1)
    w, v = rng.integers(10, 100, (5, 60)), rng.integers(10, 100, 60)
    items = pl.DataFrame({"item": [f"i{j}" for j in range(60)]})
    p = Problem()
    x = p.add_var("x", ("item",), items, lower=0.0, upper=1.0, integer=integer)
    for i in range(5):
        weight = Param(("item",), items.with_columns(value=pl.Series(w[i].astype(float))), name=f"w{i}")
        p.add_cstr(f"c{i}", over=pl.DataFrame({"r": [0]}), sense="<=", lhs_terms={"a": Sum(x * weight, over=("item",))},
                   rhs_terms={"d": Param(("r",), pl.DataFrame({"r": [0], "value": [float(w[i].sum() / 3)]}))})
    value = Param(("item",), items.with_columns(value=pl.Series(-v.astype(float))), name="v")
    p.set_objective(Sum(x * value, over=("item",)), sense="min")
    return p


def test_real_highs_mip_at_its_improving_solution_limit_is_kept() -> None:
    from flextool.engine.solve._acceptance import _format_gap

    sol = _knapsack().solve(options={"mip_max_improving_sols": 1, "threads": 1, "output_flag": False},
                            keep_solver=True)
    acc = classify_acceptance(sol, ranges_post=None, solve_name="s")
    assert acc.accepted and acc.limit_stopped and acc.model_status == "kSolutionLimit", acc
    assert "mip_max_improving_sols" in acc.message
    gap = getattr(sol.solve_diagnostics(), "mip_gap", None)
    gap_text = (f"(relative MIP gap {_format_gap(gap)})" if gap is not None and math.isfinite(gap)
                else "(the remaining gap is in the solver log above)")
    assert gap_text in acc.message


def test_real_highs_mip_at_a_node_limit_without_a_solution_is_rejected() -> None:
    sol = _knapsack().solve(options={"mip_max_nodes": 0, "threads": 1, "output_flag": False}, keep_solver=True)
    acc = classify_acceptance(sol, ranges_post=None, solve_name="s")
    assert not acc.accepted and acc.model_status == "kSolutionLimit"
    assert "before finding a feasible solution" in acc.message


def test_highs_mip_with_an_objective_bound_warns_that_optimal_may_not_be_optimal() -> None:
    """HiGHS treats a MIP's ``objective_bound`` as a cutoff: with -1760 (below the optimum -1747) it reports
    kOptimal for a worse solution.  The run is told so, from whatever layer set the option."""
    from flextool.engine.solve._acceptance import highs_objective_bound_warning

    options = {"objective_bound": -1760.0, "threads": 1, "output_flag": False}
    sol = _knapsack().solve(options=options, keep_solver=True)
    acc = classify_acceptance(sol, ranges_post=None, solve_name="s")
    assert acc.accepted and acc.model_status == "kOptimal" and not acc.limit_stopped
    assert highs_objective_bound_warning(sol, "s", options) == (
        "Solve s is a MIP solved by HiGHS with objective_bound -1760 (unscaled currency): HiGHS treats the bound "
        "as a cutoff and "
        "reports the best solution within it as optimal, so this solution may not be optimal. Remove "
        "objective_bound for a proven optimum."
    )
    assert highs_objective_bound_warning(sol, "s", {"objective_bound": "-1760"}) is not None   # highs.opt text
    for no_bound in ({}, None, {"objective_bound": math.inf}, {"objective_bound": "inf"}):
        assert highs_objective_bound_warning(sol, "s", no_bound) is None
    lp = _stopped(mip=False)
    assert highs_objective_bound_warning(lp, "s", {"objective_bound": -1760.0}) is None


# --- user scaling: count and absolute check in the space HiGHS solved ----------------------------------------
#
# HiGHS reports its counters after removing ``user_bound_scale = N`` without rescaling its tolerance; polar-high
# adds the solved-space counters (``user_scaled_*``).  Built as a namespace so a test can leave a field out.
# Synthetic numbers.


def _user_scaled_diag(status_name: str = "kUnknown", **fields) -> types.SimpleNamespace:
    d = dataclasses.asdict(_diag(status_name=status_name))
    d.update(fields)
    return types.SimpleNamespace(**d)


# user_bound_scale -20: a residual r in the solved problem reads r * 2**20 after unscaling.  The solved problem's
# largest residual 4.76837158203125e-08 (= 0.05 / 2**20) is within 1e-7 there, and reads 0.05 afterwards, where
# 40 entries exceed 1e-7 and HiGHS calls the solution infeasible.
_SCALED_FEASIBLE = dict(
    user_bound_scale=-20,
    user_objective_scale=0,
    primal_feasible=False,
    num_primal_infeasibilities=40,
    max_primal_infeasibility=0.05,
    max_relative_primal_infeasibility=3e-7,
    user_scaled_num_primal_infeasibilities=0,
    user_scaled_max_primal_infeasibility=4.76837158203125e-08,
    dual_feasible=False,
    num_dual_infeasibilities=7,
    user_scaled_num_dual_infeasibilities=0,
    user_scaled_max_dual_infeasibility=2e-8,
    primal_dual_objective_error=0.002,
)


def test_user_scaled_feasible_solve_is_accepted_although_the_unscaled_count_is_not_zero() -> None:
    """Solved space: 0 infeasibilities, max 4.77e-8 <= 10 x 1e-7 = 1e-6; relative 3e-7 <= 1e-6; gap 0.2% <= 1%
    -> accepted, although after unscaling 40 entries exceed the tolerance and the maximum is 0.05."""
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_user_scaled_diag(**_SCALED_FEASIBLE)),
        ranges_post=None, solve_name="s",
    )
    assert acc.accepted and acc.near_optimal, acc.message
    assert "max relative primal infeasibility (unscaled) 3.00e-07 <= 1.0e-06" in acc.message
    assert "; 0 infeasibilities in the scaled problem HiGHS solved (user_bound_scale -20))" in acc.message
    # The dual counters are read in the same space: 0 there.
    assert "dual solution is also feasible" in acc.message


def test_user_scaled_infeasible_solve_is_rejected() -> None:
    """Solved space: 3 entries over 1e-7, max 2e-6 > 1e-6 -> rejected; the message says which space each number
    is in, and does not cite HiGHS's unscaled verdict."""
    fields = dict(
        _SCALED_FEASIBLE,
        user_scaled_num_primal_infeasibilities=3,
        user_scaled_max_primal_infeasibility=2e-6,
    )
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_user_scaled_diag(**fields)), ranges_post=None, solve_name="s",
    )
    assert not acc.accepted
    assert acc.message == (
        "non-optimal solve for s: the solver could not certify optimality and the returned primal solution is "
        "NOT feasible (3 infeasibilities in the scaled problem HiGHS solved (user_bound_scale -20); max absolute "
        "primal infeasibility 2e-06 > 1.0e-06 (10 x the solver tolerance 1e-07) in the scaled problem HiGHS "
        "solved (user_bound_scale -20); max relative primal infeasibility (unscaled) 3.00e-07 <= 1.0e-06 passes). "
        "The solution cannot be used"
    )


def test_user_scaled_count_alone_rejects() -> None:
    """One solved-space entry over the tolerance, its maximum 5e-7 within 1e-6: the count still rejects."""
    fields = dict(
        _SCALED_FEASIBLE,
        user_scaled_num_primal_infeasibilities=1,
        user_scaled_max_primal_infeasibility=5e-7,
    )
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_user_scaled_diag(**fields)), ranges_post=None, solve_name="s",
    )
    assert not acc.accepted
    assert "(1 infeasibilities in the scaled problem HiGHS solved (user_bound_scale -20); max relative" in (
        acc.message
    )
    assert "max absolute" not in acc.message


def test_without_user_scaling_the_plain_counters_decide() -> None:
    """No user scaling (exponents 0): HiGHS's own counters and verdict decide, as before, and the message names
    no space.  The user-scaled fields are set to different values here only to show they are not read."""
    fields = dict(
        _SCALED_FEASIBLE,
        user_bound_scale=0,
        user_objective_scale=0,
        num_primal_infeasibilities=5,
        max_primal_infeasibility=2.5,
    )
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_user_scaled_diag(**fields)), ranges_post=None, solve_name="s",
    )
    assert not acc.accepted
    assert acc.message == (
        "non-optimal solve for s: the solver could not certify optimality and the returned primal solution is "
        "NOT feasible (5 infeasibilities; max absolute primal infeasibility 2.5 > 1.0e-06 (10 x the solver "
        "tolerance 1e-07); the solver reports the primal solution infeasible; max relative primal infeasibility "
        "3.00e-07 <= 1.0e-06 passes). The solution cannot be used"
    )


def test_user_scaling_without_solved_space_counters_keeps_the_unscaled_check() -> None:
    """A polar-high that reports the exponent but no solved-space counters: the unscaled counters decide."""
    fields = dict(
        _SCALED_FEASIBLE,
        user_scaled_num_primal_infeasibilities=None,
        user_scaled_max_primal_infeasibility=None,
    )
    acc = classify_acceptance(
        _StubSolution(optimal=False, diagnostics=_user_scaled_diag(**fields)), ranges_post=None, solve_name="s",
    )
    assert not acc.accepted
    assert "(40 infeasibilities; max absolute primal infeasibility 0.05 > 1.0e-06" in acc.message


def test_user_scaled_limit_stopped_mip_is_kept() -> None:
    """A time-limited MIP whose incumbent is feasible in the solved space (0 entries over the tolerance there)
    but not after unscaling: kept with the warning, as HiGHS judged it."""
    diag = _user_scaled_diag("kTimeLimit", **_SCALED_FEASIBLE, mip_gap=0.002286)
    acc = classify_acceptance(_time_limited(mip=True, diagnostics=diag), ranges_post=None, solve_name="s")
    assert acc.accepted and acc.limit_stopped
    infeasible = _user_scaled_diag(
        "kTimeLimit", **dict(_SCALED_FEASIBLE, user_scaled_num_primal_infeasibilities=2), mip_gap=0.002286
    )
    acc = classify_acceptance(_time_limited(mip=True, diagnostics=infeasible), ranges_post=None, solve_name="s")
    assert not acc.accepted


# --- the --save-memory HiGHS child: the limit-stop verdict in the space HiGHS solved ---------------------------


def _child_highs(col_value: list[float], user_bound_scale: int):
    """A HiGHS handle holding x0 (continuous) + x1 (integer) = 5, 0 <= x <= 10, and the given column values
    (HiGHS computes the row value)."""
    import highspy
    import numpy as np

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = 2, 1
    lp.col_cost_ = np.array([1.0, 1.0])
    lp.col_lower_, lp.col_upper_ = np.array([0.0, 0.0]), np.array([10.0, 10.0])
    lp.row_lower_, lp.row_upper_ = np.array([5.0]), np.array([5.0])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.array([0, 1, 2], dtype=np.int32)
    lp.a_matrix_.index_ = np.array([0, 0], dtype=np.int32)
    lp.a_matrix_.value_ = np.array([1.0, 1.0])
    lp.integrality_ = [highspy.HighsVarType.kContinuous, highspy.HighsVarType.kInteger]
    h.passModel(lp)
    h.setOptionValue("user_bound_scale", user_bound_scale)
    solution = highspy.HighsSolution()
    solution.col_value = col_value
    solution.value_valid = True
    h.setSolution(solution)
    return h, highspy


@pytest.mark.parametrize(("col_value", "user_bound_scale", "expected"), [
    # x0 10.5 > 10: x 1/4 -> 2.625 > 2.5 by 0.125 > 1e-7.
    ([10.5, 0.0], -2, False),
    # Row 5 + 2e-7 vs 5: 2e-7 > 1e-7 unscaled, but x 1/4 -> 5e-8 <= 1e-7 in the solved problem.
    ([5.0 + 2e-7, 0.0], -2, True),
    # The integer x1 keeps its scale: -3e-7 is 3e-7 > 1e-7 below 0 in both spaces.
    ([5.0 + 3e-7, -3e-7], -2, False),
    # No user scaling: HiGHS's own verdict is already in the solved space.
    ([10.5, 0.0], 0, None),
])
def test_child_solved_space_primal_feasible(col_value, user_bound_scale, expected) -> None:
    from flextool.cli.cmd_solve_mps import solved_space_primal_feasible

    h, highspy = _child_highs(col_value, user_bound_scale)
    assert solved_space_primal_feasible(h, highspy) is expected


def test_parent_reads_the_child_verdict(tmp_path) -> None:
    from flextool.engine.solve._subprocess_solve import _read_highs_primal_feasible

    path = tmp_path / "s.primalfeasible"
    assert _read_highs_primal_feasible(path) is None  # not written
    path.write_text("1")
    assert _read_highs_primal_feasible(path) is True
    path.write_text("0")
    assert _read_highs_primal_feasible(path) is False
    path.write_text("garbled")
    assert _read_highs_primal_feasible(path) is None


# ---------------------------------------------------------------------------
# The --save-memory HiGHS child that ends Unknown sends its diagnostics: judged as in process


def test_child_diagnostics_equal_the_in_process_ones() -> None:
    """The child's ``solve_diagnostics`` of a handle hold the values polar-high's ``Solution.solve_diagnostics``
    reads from the same handle (an interior-point solve without crossover of a two-column LP)."""
    import numpy as np
    from polar_high.engine import Solution

    from flextool.cli.cmd_solve_mps import solve_diagnostics

    h, highspy = _child_highs([0.0, 0.0], 0)
    for name, value in (("solver", "ipm"), ("run_crossover", "off"), ("output_flag", False)):
        h.setOptionValue(name, value)
    h.run()
    facts = solve_diagnostics(h, highspy)
    sol = Solution(optimal=False, obj=0.0, col_value=np.zeros(2), row_dual=np.zeros(1), col_dual=np.zeros(2),
                   col_names=["x0", "x1"], row_names=["r"],
                   vars={}, highs=h)
    expected = dataclasses.asdict(sol.solve_diagnostics())
    expected.pop("model_status")
    expected["mip_gap"] = None if math.isinf(expected["mip_gap"]) else expected["mip_gap"]
    for field in ("user_scaled_num_primal_infeasibilities", "user_scaled_max_primal_infeasibility",
                  "user_scaled_num_dual_infeasibilities", "user_scaled_max_dual_infeasibility"):
        expected.pop(field)
    tolerance = facts.pop("primal_feasibility_tolerance")
    assert facts == expected
    assert tolerance == 1e-7


@pytest.mark.parametrize(("col_value", "count", "largest"), [
    # x0 10.5 > 10 by 0.5: 0.125 in the solved problem (x 1/4); the row 10.5 > 5 by 5.5: 1.375.
    ([10.5, 0.0], 2, 1.375),
    # The row 5 + 2e-7: 5e-8 outside in the solved problem, within the tolerance; nothing counted.
    ([5.0 + 2e-7, 0.0], 0, 5e-8),
])
def test_child_counts_the_solved_space_primal_infeasibilities(col_value, count, largest) -> None:
    from flextool.cli.cmd_solve_mps import solved_space_primal_infeasibilities

    h, highspy = _child_highs(col_value, -2)
    got = solved_space_primal_infeasibilities(h, highspy)
    assert got[0] == count and got[1] == pytest.approx(largest, rel=1e-6)


def _child_unknown_facts(**changes) -> dict:
    """An interior-point solve without crossover that HiGHS left Unknown: feasible primal, P-D error 2.07e-5."""
    facts = {
        "model_status_name": "kUnknown", "primal_feasible": True, "dual_feasible": True,
        "num_primal_infeasibilities": 0, "num_dual_infeasibilities": 0, "max_primal_infeasibility": 0.0,
        "max_relative_primal_infeasibility": 0.0, "max_dual_infeasibility": 0.0,
        "primal_dual_objective_error": 2.07e-5, "objective_value": 100.0, "mip_gap": None,
        "user_bound_scale": 0, "user_objective_scale": 0, "primal_feasibility_tolerance": 1e-7,
    }
    facts.update(changes)
    return facts


@pytest.mark.parametrize(("changes", "accepted"), [
    ({}, True),
    # The primal-dual objective error above the accepted gap (1 %): refused, as in process.
    ({"primal_dual_objective_error": 0.02}, False),
    # An infeasible primal: refused.
    ({"primal_feasible": False, "num_primal_infeasibilities": 3, "max_primal_infeasibility": 1e-3}, False),
])
def test_parent_judges_a_child_unknown_on_its_diagnostics(tmp_path, changes, accepted) -> None:
    import json

    from flextool.engine.solve._subprocess_solve._highs_subprocess import _read_highs_diagnostics

    path = tmp_path / "s.diagnostics.json"
    path.write_text(json.dumps(_child_unknown_facts(**changes)), encoding="utf-8")
    diag, tolerance = _read_highs_diagnostics(path, 5.0)
    assert diag.objective_value == 105.0 and math.isinf(diag.mip_gap) and tolerance == 1e-7
    sol = _stopped(mip=False, shim_status="UNKNOWN", shim_solver="highs")
    acc = classify_acceptance(sol, ranges_post=None, solve_name="s")
    assert not acc.accepted and "no solver diagnostics are available" in acc.message   # without the file
    sol.shim_diagnostics, sol.shim_primal_feasibility_tolerance = diag, tolerance
    acc = classify_acceptance(sol, ranges_post=None, solve_name="s")
    assert acc.accepted is accepted and acc.near_optimal is accepted and acc.model_status == "kUnknown"


def test_parent_reads_no_diagnostics_from_a_missing_or_garbled_file(tmp_path) -> None:
    from flextool.engine.solve._subprocess_solve._highs_subprocess import _read_highs_diagnostics

    path = tmp_path / "s.diagnostics.json"
    assert _read_highs_diagnostics(path, 0.0) is None
    path.write_text("{garbled", encoding="utf-8")
    assert _read_highs_diagnostics(path, 0.0) is None
