"""Cluster D — multi-branch / stochastic propagation (Δ.8).

Lazy-polars port of flextool's stochastic-branch derived helpers.
Cluster D is the fourth of six derived-helper port phases per
``audit/native_data_path_design_derived_clusters.md``.

Cluster D fields (per
``audit/native_data_path_design_derived_clusters.md``):

* ``pd_branch_weight`` — per-period branch probability weight.  In
  deterministic / non-stochastic fixtures, defaults to 1.0 per
  realised period.  In multi-branch fixtures: normalises
  ``solve_branch_weight[d]`` against the sum across sibling branches
  that share the same ``(d2, b)`` parent and the same first-step.
* ``pdt_branch_weight`` — per-(d, t) variant.  Same normalisation but
  iterating over ``dt`` rows instead of period × first-step pairs.
  Output is dense over ``dt`` (mirroring the .mod's ``param
  pdt_branch_weight {(d, t) in dt}`` declaration).
* ``dt_non_anticipativity`` — (d, t) where the four
  ``non_anticipativity_*`` constraints fire.  Built as
  ``realized_dispatch ∪ plan_timesteps``.  Empty when
  stochastics are inactive.
* ``period_branch_full`` — full ``period__branch.csv`` (anchor →
  sibling).  Used by the model layer's storage / online / reserve
  non-anticipativity coupling.
* ``period_in_use_set`` — periods active in the active solve.
  ``realized_periods ∪ stochastic_branches ∪ invest_periods ∪
  plans_to_lower_solve_periods``.
* ``dd_same_scenario`` — (d, d_other) scenario-lineage pairs: some
  scenario leaf-path contains both periods.  All-pairs over
  ``period_in_use`` for deterministic solves.  The NPV window walks of
  a recourse fan read the pairs on demand (``dd_same_scenario_df``,
  ``annuity_window_lineage_df``); the FlexData field is not read.
* ``d_leaf`` — the leaf period of each scenario path; keys the
  per-path total caps (investment, CO2, commodity ladder) and the cost
  outputs.
* ``pd_non_anticipativity`` — (d, b) period pairs whose investment
  decisions are tied under ``investments_after_reveal_period``
  (``model/_non_anticipativity.py``).

All helpers are lazy ``pl.LazyFrame`` chains; the public
``apply_branch_cluster`` entry collects once per emitted Param.

Algorithm reference: flextool's
``preprocessing/period_calculated_params.py:write_branch_weights:364-451``
and ``preprocessing/per_solve_sets.py:96-101, 267-276``.

R-O6 invariant (per ``audit/a6_b_dim_alternative.md``): branches stay
realised-only for invest.  This module does NOT introduce per-branch
``v_invest`` variables; it only emits the *operational* probability
weights and the non-anticipativity gate that pin storage / online /
reserve dispatch across siblings.  The Slice A scenario-lineage
frames (``dd_same_scenario`` / ``pd_non_anticipativity``) are
descriptive bookkeeping only — the invariant still holds; branches do
not enter ``invest_periods`` in this slice.

Workdir CSV reads (deferred to in-memory ``SolveContext`` per Δ.9+):

* ``solve_data/period__branch.csv`` — anchor → sibling pairs.
* ``solve_data/solve_branch_weight.csv`` — branch → input weight.
* ``solve_data/first_timesteps.csv`` — period → first step.
* ``solve_data/period_in_use_set.csv`` — output domain (active set).
* ``solve_data/realized_dispatch.csv`` — realised dispatch (d, t).
* ``solve_data/plan_timesteps.csv`` — fix-storage (d, t).
* ``input/groupIncludeStochastics.csv`` — stochastic-coupling groups.

Modules
-------
* ``_readers``: the Provider fetch and the lazy readers of the solve's branch inputs; :func:`fan_period_labels`.
* ``_weights``: ``pd_branch_weight`` / ``pdt_branch_weight``, ``dt_non_anticipativity``, ``period_branch_full`` and
  their Param / frame helpers.
* ``_anchors``: branch periods inheriting their anchor period's values; the solve's and the load's anchor pairs.
* ``_lineage``: the scenario-lineage frames (``dd_same_scenario``, annuity window, ``d_leaf``,
  ``pd_non_anticipativity``).
* ``_recourse``: the recourse NPV precondition checks.
* ``_apply``: :func:`apply_lineage_frames`, :func:`apply_branch_weights` and :func:`apply_branch_cluster`.

This package re-exports the names read from outside it.  A test that patches a reader patches the module whose code
reads it: ``check_recourse_npv_preconditions`` on ``_recourse`` (read there by ``assert_recourse_npv_preconditions``).
"""
from __future__ import annotations

from flextool.engine.preprocess.params._branch._readers import (
    fan_period_labels as fan_period_labels,
    first_timesteps_lf,
    period_branch_pairs_lf,
    period_in_use_set_lf,
    plan_timesteps_lf,
    realized_dispatch_lf,
    solve_branch_weights_lf,
    steps_in_use_lf,
)
from flextool.engine.preprocess.params._branch._weights import (
    dt_non_anticipativity_df,
    dt_non_anticipativity_lf,
    pd_branch_weight_lf,
    pd_branch_weight_param,
    pdt_branch_weight_lf,
    pdt_branch_weight_param,
    period_branch_full_df,
    period_branch_full_lf,
    period_in_use_set_df,
)
from flextool.engine.preprocess.params._branch._anchors import (
    activate_branch_anchor_pairs as activate_branch_anchor_pairs,
    active_branch_anchor_key as active_branch_anchor_key,
    active_branch_anchor_pairs as active_branch_anchor_pairs,
    branch_anchor_pairs as branch_anchor_pairs,
    branch_periods_inherit_carry as branch_periods_inherit_carry,
    deactivate_branch_anchor_pairs as deactivate_branch_anchor_pairs,
    inherit_active_branch_periods as inherit_active_branch_periods,
    inherit_anchor_period as inherit_anchor_period,
    solve_branch_anchor_pairs as solve_branch_anchor_pairs,
)
from flextool.engine.preprocess.params._branch._lineage import (
    annuity_window_lineage_df,
    annuity_window_pairs,
    d_leaf_df,
    d_leaf_lf,
    dd_same_scenario_df,
    dd_same_scenario_lf,
    forecast_star_pairs as forecast_star_pairs,
    pd_non_anticipativity_df,
    pd_non_anticipativity_lf,
)
from flextool.engine.preprocess.params._branch._recourse import (
    assert_recourse_npv_preconditions,
    check_recourse_npv_preconditions,
)
from flextool.engine.preprocess.params._branch._apply import (
    apply_branch_cluster,
    apply_branch_weights as apply_branch_weights,
    apply_lineage_frames as apply_lineage_frames,
)


__all__ = [
    "period_branch_pairs_lf",
    "solve_branch_weights_lf",
    "first_timesteps_lf",
    "period_in_use_set_lf",
    "realized_dispatch_lf",
    "plan_timesteps_lf",
    "steps_in_use_lf",
    "pd_branch_weight_lf",
    "pdt_branch_weight_lf",
    "dt_non_anticipativity_lf",
    "period_branch_full_lf",
    "dd_same_scenario_lf",
    "dd_same_scenario_df",
    "annuity_window_pairs",
    "annuity_window_lineage_df",
    "d_leaf_lf",
    "d_leaf_df",
    "pd_non_anticipativity_lf",
    "pd_non_anticipativity_df",
    "pd_branch_weight_param",
    "pdt_branch_weight_param",
    "dt_non_anticipativity_df",
    "period_branch_full_df",
    "period_in_use_set_df",
    "apply_branch_cluster",
    "check_recourse_npv_preconditions",
    "assert_recourse_npv_preconditions",
]
