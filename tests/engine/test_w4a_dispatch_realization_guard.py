"""W4 — ``dispatch_realization_method`` guard.

``solve.dispatch_realization_method`` selects how realized operations are produced: ``'deterministic'`` (the
shipped default since 4.7.0) and ``'within_solve'``.  ``'separate_dispatch'`` is a two-stage market design since data
version 89 (the upgrade writes it), so the value is refused like any other unrecognised one.

The guard (:func:`_dispatch_realization_raw_guard`) reads the RAW authored value because the normalizing accessor
(:meth:`SolveConfig.dispatch_realization_method_for`) would silently collapse a typo to ``'deterministic'``.  It is
wired at BOTH call sites: ``_validate_model_solve`` (fail-fast over top-level solves) and the authoritative
``run(complete_solve_name)`` site (which strips the ``_roll_\\d+$`` suffix and fires for every solve that RUNS).
"""
from __future__ import annotations

import dataclasses
import re

import pytest

from flextool.engine.input._solve_config import SolveConfig
from flextool.engine.input._solve_state import FlexToolConfigError


def _solve_config_with_method(
    model_solve,
    method_map,
    *,
    solve_modes=None,
    contains_solves=None,
    stochastic_branches=None,
) -> SolveConfig:
    sc = object.__new__(SolveConfig)
    sc.model_solve = model_solve
    sc.dispatch_realization_method = method_map
    # The W4b eligibility predicate reads these (via getattr/.get defaults,
    # so partial stubs are tolerated); set them explicitly where a test
    # exercises the non-single_solve / nested shapes.
    sc.solve_modes = solve_modes if solve_modes is not None else {}
    sc.contains_solves = contains_solves if contains_solves is not None else {}
    # ``_validate_model_solve`` also runs the invest_solve_branching_method
    # fail-fast pass; keep it inert.
    sc.invest_solve_branching_method = {}
    # One ``realized: yes`` row per solve by default (period, branch, analysis_time, realized, weight).
    sc.stochastic_branches = (stochastic_branches if stochastic_branches is not None
                              else {s: [("p1", "real", "t0001", "yes", 1.0)] for s in method_map})
    return sc


def test_resolver_normalisation():
    sc = _solve_config_with_method(
        {"m": ["s"]},
        {"s": "within_solve", "loud": "WITHIN_SOLVE", "sep": "separate_dispatch", "blank": "", "junk": "xyz"},
    )
    assert sc.dispatch_realization_method_for("s") == "within_solve"
    assert sc.dispatch_realization_method_for("loud") == "within_solve"
    # Absent / blank: the shipped default since 4.7.0; an unrecognised value reads it too (the raw guard refuses
    # it), the former separate_dispatch included.
    for name in ("sep", "blank", "junk", "absent"):
        assert sc.dispatch_realization_method_for(name) == "deterministic"


def test_raw_guard_accepts_the_methods():
    from flextool.engine.solve._orchestration._guards import _dispatch_realization_raw_guard

    for ok in ("within_solve", "WITHIN_SOLVE", "", "  within_solve  ", "deterministic"):
        _dispatch_realization_raw_guard(_solve_config_with_method({"m": ["s"]}, {"s": ok}), "s")  # no raise
    _dispatch_realization_raw_guard(_solve_config_with_method({"m": ["s"]}, {}), "s")  # absent: no raise


@pytest.mark.parametrize("bad", ["wihtin_solve", "expected_value", "separate_dispatch"])
def test_raw_guard_rejects_other_values(bad):
    """An unrecognised value is a hard reject naming the value and the supported ones (the resolver would read it
    as deterministic)."""
    from flextool.engine.solve._orchestration._guards import _dispatch_realization_raw_guard

    sc = _solve_config_with_method({"m": ["s"]}, {"s": bad}, solve_modes={"s": "single_solve"})
    with pytest.raises(FlexToolConfigError, match=f"Solve 's' sets dispatch_realization_method='{bad}'.*"
                                                  "Supported: 'deterministic' \\(default\\) and 'within_solve'"):
        _dispatch_realization_raw_guard(sc, "s")


def test_validate_model_solve_passes_within_solve_and_absent():
    from flextool.engine.solve._orchestration._entry import _validate_model_solve

    sc = _solve_config_with_method({"m": ["s1", "s2"]}, {"s1": "within_solve"})
    assert _validate_model_solve(dataclasses.make_dataclass("S", ["solve"])(solve=sc)) == ["s1", "s2"]
    sc2 = _solve_config_with_method({"m": ["s1", "s2"]}, {})
    assert _validate_model_solve(dataclasses.make_dataclass("S", ["solve"])(solve=sc2)) == ["s1", "s2"]


def test_validate_model_solve_rejects_an_unrecognised_value():
    from flextool.engine.solve._orchestration._entry import _validate_model_solve

    sc = _solve_config_with_method({"m": ["s1"]}, {"s1": "separate_dispatch"})
    with pytest.raises(FlexToolConfigError, match="s1"):
        _validate_model_solve(dataclasses.make_dataclass("S", ["solve"])(solve=sc))


def test_run_site_strips_the_roll_suffix():
    from flextool.engine.solve._orchestration._guards import _dispatch_realization_raw_guard

    guard_base = re.sub(r"_roll_\d+$", "", "my_solve_roll_7")
    assert guard_base == "my_solve"
    _dispatch_realization_raw_guard(_solve_config_with_method({"m": ["my_solve"]}, {"my_solve": "within_solve"}),
                                    guard_base)  # no raise
    _dispatch_realization_raw_guard(_solve_config_with_method({"m": ["my_solve"]}, {}), guard_base)  # no raise
    with pytest.raises(FlexToolConfigError):
        _dispatch_realization_raw_guard(_solve_config_with_method({"m": ["my_solve"]}, {"my_solve": "xyz"}),
                                        guard_base)


def test_run_site_sibling_name_no_ops():
    """An engine-added realization solve authors no dispatch_realization_method (it lives only in
    ``runner.state.solve``, not the guard's config), so the run()-site guard no-ops for it."""
    from flextool.engine.solve._orchestration._guards import _dispatch_realization_raw_guard

    sc = _solve_config_with_method({"m": ["my_solve"]}, {"my_solve": "within_solve"},
                                   solve_modes={"my_solve": "single_solve"})
    _dispatch_realization_raw_guard(sc, "my_solve__realized_dispatch")


def test_within_solve_without_realized_branch_passes():
    """within_solve needs no realized branch at the guard."""
    from flextool.engine.solve._orchestration._guards import _dispatch_realization_raw_guard

    sc = _solve_config_with_method({"m": ["my_solve"]}, {"my_solve": "within_solve"},
                                   stochastic_branches={"my_solve": []})
    _dispatch_realization_raw_guard(sc, "my_solve")  # no raise
