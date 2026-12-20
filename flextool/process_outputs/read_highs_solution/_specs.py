"""The variable registry: :class:`VariableSpec`, :data:`VARIABLE_SPECS` and the objective-scale helpers.

Part of :mod:`flextool.process_outputs.read_highs_solution` (see the package docstring).
"""
from __future__ import annotations

from typing import NamedTuple


# ---------------------------------------------------------------------------
# Variable registry
# ---------------------------------------------------------------------------


class VariableSpec(NamedTuple):
    """Describes one HiGHS result quantity for parquet extraction.

    Covers three source arrays on the solved ``Highs`` instance:

    * ``col_value`` (default) — primal variable values, keyed by
      ``allVariableNames()``.
    * ``col_dual`` — variable reduced costs, same keying as
      ``col_value``.  Used for ``v_invest.dual`` / ``v_divest.dual``.
    * ``row_dual`` — constraint dual values, keyed by
      ``getLp().row_names_``.  Used for investment-cap duals,
      ``nodeBalance_eq``, CO2-limit duals, …

    Attributes
    ----------
    name:
        Name as it appears in the MPS.  Variable name for
        ``col_value``/``col_dual`` sources; constraint name for
        ``row_dual``.  Must match the prefix in ``<name>[idx1,...]``.
    col_names:
        Names of the leading "column" indices before the trailing
        ``period[, time]`` (or just ``period``, or nothing — see
        :attr:`has_time` and :attr:`has_period`).
    has_time:
        True when indexed by both period and time.  False for
        period-only quantities.
    has_period:
        True (default) when the trailing index (after ``col_names``)
        includes at least a period.  False for quantities indexed only
        by the column fields (e.g. ``co2_max_total[g]``) — in that case
        the row index collapses to just ``(solve,)``.
    source:
        Which HiGHS array the values come from — one of
        ``"col_value"`` (default), ``"col_dual"``, ``"row_dual"``.
    value_scale:
        Multiplier applied to every raw value.  Typically ``1e6``
        (``1 / scale_the_objective``) for duals.
    output_name:
        Parquet file prefix.  Defaults to :attr:`name`.  Set when the
        constraint name differs from the desired output identifier —
        e.g. constraint ``maxInvest_entity_period`` is written as
        ``v_dual_maxInvest_period``.
    """

    name: str
    col_names: tuple[str, ...]
    has_time: bool = True
    has_period: bool = True
    source: str = "col_value"
    value_scale: float = 1.0
    output_name: str | None = None
    # Column fields that appear AFTER the period (and time) in the
    # bracket list.  Needed for variables whose declared subscript order
    # puts a column index after the period — e.g. ``v_trade[c, n, d, i]``
    # where ``i`` (tier) is a column but sits to the right of ``d``
    # (period).  Parsed-out values are concatenated onto ``col_names`` to
    # form the full column tuple.
    trailing_col_names: tuple[str, ...] = ()
    # Multi-source fan-out: when the output quantity is the sum of two or
    # more HiGHS variables (e.g. a two-tier slack split into
    # ``vq_foo_primary`` + ``vq_foo_escape``), list the source variable
    # names here.  ``name`` then becomes a pure logical identifier used
    # for the parquet file name; the extractor reads each source
    # separately, aligns on the row+column MultiIndex, and adds them.
    # ``None`` (default) preserves the legacy single-source behaviour.
    # All sources must share the same index shape — ``col_names``,
    # ``has_time``, ``has_period``, ``trailing_col_names`` apply
    # uniformly to every source in the tuple.
    derived_from: tuple[str, ...] | None = None
    # Agent 9 — row-scaling un-scaling.  When non-None, the extracted
    # frame is multiplied element-wise by the corresponding row scaler
    # read from ``solve_data/{node,group}_capacity_for_scaling.csv``
    # before parquet emission.  Column names in ``col_names`` supply
    # the entity axis of the scaler; scalers are per-(entity, period).
    # Recognised values:
    #   * "node_cap"  — multiply cell[(d, t), n] by node_cap[n, d].
    #                   Used for vq_state_up / vq_state_down.  Also
    #                   divides by node_cap when the quantity is a dual
    #                   of a row-scaled balance constraint (see
    #                   ``unscale_dual=True`` below for that case).
    #   * "group_cap" — multiply by group_cap[g, d]; used for
    #                   vq_non_synchronous,
    #                   vq_capacity_margin (no t axis).
    # Mode A (flag off): node_cap / group_cap CSVs default to 1 so this
    # is a no-op.  Mode B: recovers absolute CSV magnitudes matching the
    # pre-row-scaling (Agent 1) baselines.
    unscale_by: str | None = None
    # Canonical-row period axis for period-only (``has_period and not
    # has_time``) variables.  ``"dispatch"`` (default) sources the row
    # order from the roll's realized-DISPATCH periods
    # (``flex_data.realized_dispatch`` / ``p_years_from_start_d.csv``);
    # ``"invest"`` sources it from the roll's realized-INVEST periods
    # (``realized_invest_periods_of_current_solve.csv`` / provider).  Only
    # ``v_invest`` / ``v_divest`` use ``"invest"`` — they are decided on
    # the investment axis, so a dispatch-only roll must contribute no
    # rows (see the registry note on those specs).  ``"invest_branches"``
    # is ``"invest"`` plus the forecast branch periods of the realized-
    # invest periods (``vq_capacity_margin``: one slack per forecast branch
    # period of a fan, which no dispatch axis holds).  ``"invest_dual"``
    # (the investment duals, item 266) is ``"invest"`` on a deterministic
    # solve and ``"dispatch"`` on a stochastic fan solve: a fan's invest
    # columns sit on its forecast branch periods (recourse), which the
    # fan's period labels would replace by 0 rows.  Ignored for
    # ``has_time`` and ``has_period=False`` variables.
    period_source: str = "dispatch"
    # A purchase over the solve's steps of each period (``v_trade``: one per period, no time axis) of which the
    # solve realizes the part its realized steps draw: the extracted value of each (commodity, node, period) is
    # multiplied by that share (``_handoff_commodity.ladder_realized_shares``, the measure of the run's realized
    # ladder total, passed in by the writer), so the rolls that each realize a part of a period add up.
    realized_part: bool = False


# Registry — add a new line here to add a new variable to the pipeline.
#
# ``scale_the_objective`` was a hardcoded ``1e-6`` in ``flextool_base.dat``
# (legacy); Agent 12 centralised it in Python — the value is written per
# solve to ``solve_data/scale_the_objective.csv`` from the Agent-8
# ScaleTable.  Every dual of an objective-scaled constraint needs
# multiplication by ``1/scale_the_objective`` to undo the scaling.
#
# ``_INV_SCALE_THE_OBJECTIVE`` is retained as the **default** multiplier
# (matches the legacy 1e-6 scalar) — used as the sentinel value wired
# into ``VariableSpec.value_scale`` for dual specs.  At write time,
# :func:`_resolve_inv_scale_the_objective` reads the current solve's
# ``solve_data/scale_the_objective.csv`` and replaces this default with
# the live reciprocal so per-solve scalar changes propagate correctly.
_INV_SCALE_THE_OBJECTIVE = 1e6

_DEFAULT_SCALE_THE_OBJECTIVE = 1e-6


def _resolve_inv_scale_the_objective(
    scale_the_objective: float | None = None,
) -> float:
    """Return ``1 / scale_the_objective`` for the current solve.

    Item 163: the output writers never read the work folder, so the disk
    arm (``<work_folder>/solve_data/scale_the_objective.csv``) is gone —
    every caller is in-process and already threads the cascade's live
    ``scale_the_objective`` (Agent 12; emitted by
    :func:`flextool.engine.preprocess.emit._solve_writers.write_scale_the_objective`).
    A ``None`` or non-positive value falls back to ``1 / 1e-6`` — mirrors
    the ``default 1e-6`` clause on ``param scale_the_objective`` in the
    retired GMPL model.
    """
    if scale_the_objective is not None and scale_the_objective > 0:
        return 1.0 / float(scale_the_objective)
    return 1.0 / _DEFAULT_SCALE_THE_OBJECTIVE


# Helper — every investment-constraint-dual entry uses the same scale to
# undo ``scale_the_objective`` and writes its parquet under ``v_dual_<…>``.
def _invest_dual(
    mps_name: str,
    col: str,
    output_suffix: str,
    *,
    has_period: bool = True,
    derived_from: tuple[str, ...] | None = None,
) -> VariableSpec:
    # ``derived_from`` is set for invest-cap families whose producer
    # splits the LHS into process-side (``..._p``) and node-side
    # (``..._n``) constraints (model/core/ / _cumulative_invest.py).  The
    # bracketed entity columns of the two sides are disjoint (process
    # names vs. node names), so ``df.add(fill_value=0.0)`` cleanly
    # unions them into one wide frame at the output boundary.
    # A per-period cap / floor holds the investment of its period, so its dual is read on the investment axis
    # as ``v_invest`` is (item 266): the solve that realizes a period's investment writes its row, also for a
    # period it does not dispatch, and a dispatch-only solve writes none.  ``drop_levels`` then keeps the
    # realizing solve's row (``_V_REALIZING_SOLVE``).
    return VariableSpec(
        name=mps_name,
        col_names=(col,),
        has_time=False,
        has_period=has_period,
        source="row_dual",
        value_scale=_INV_SCALE_THE_OBJECTIVE,
        output_name=f"v_dual_{output_suffix}",
        derived_from=derived_from,
        period_source="invest_dual",
    )


VARIABLE_SPECS: list[VariableSpec] = [
    # -- Time-indexed decision variables ------------------------------------
    # The variables of _coarse_flows.COARSE_VARS live on coarse steps for their coarse entities; extract_variable
    # copies them to every step.  Every other variable lives on the solve's steps (a coarse node's state is
    # constant within its coarse step by stateConstantCoarse_eq).
    VariableSpec("v_flow",             ("process", "source", "sink")),
    # Reverse-flow auxiliary for method_2way_1var_off arcs.  The signed
    # net flow on such an arc is ``v_flow - v_flow_back``; the output layer
    # folds it into ``r.flow_dt`` (calc_capacity_flows) so the reported
    # connection flow carries the correct sign (negative = sink→source).
    VariableSpec("v_flow_back",        ("process", "source", "sink")),
    # The increase / decrease of v_flow from its ramp predecessor on the arcs with a ramp cost (units of
    # unitsize, as v_flow); a coarse process's change is at the first fine step of its coarse step.
    VariableSpec("v_ramp_up",          ("process", "source", "sink")),
    VariableSpec("v_ramp_down",        ("process", "source", "sink")),
    VariableSpec("v_reserve",          ("process", "reserve", "updown", "node")),
    VariableSpec("v_state",            ("node",)),
    VariableSpec("v_online_linear",    ("process",)),
    VariableSpec("v_startup_linear",   ("process",)),
    VariableSpec("v_shutdown_linear",  ("process",)),
    VariableSpec("v_online_integer",   ("process",)),
    VariableSpec("v_startup_integer",  ("process",)),
    VariableSpec("v_shutdown_integer", ("process",)),
    VariableSpec("v_angle",            ("node",)),

    # -- Time-indexed slack / penalty variables -----------------------------
    # Agent 9 ``unscale_by="node_cap"`` / ``"group_cap"`` un-scales row
    # scaling when ``use_row_scaling=yes`` (no-op in Mode A where the
    # scaler defaults to 1).  See flextool/SLACK_CONVENTION.md for the
    # single-variable slack convention.
    VariableSpec(
        "vq_state_up", ("node",),
        unscale_by="node_cap",
    ),
    VariableSpec(
        "vq_state_down", ("node",),
        unscale_by="node_cap",
    ),
    # Column level names must match the CSV reader
    # (``read_variables._read_from_csv``) so cross-reader mul aligns
    # cleanly — both readers use ('reserve', 'updown', 'node_group').
    # Reserves + inertia pinned to default block (Agent 1.7 V1) — no
    # expansion needed.
    VariableSpec("vq_reserve", ("reserve", "updown", "node_group")),
    VariableSpec("vq_inertia", ("group",)),
    VariableSpec(
        "vq_non_synchronous", ("group",),
        unscale_by="group_cap",
    ),

    # -- Period-only (no time) decision / slack variables -------------------
    # ``v_invest`` / ``v_divest`` are realized on the INVEST axis, not the
    # dispatch axis.  In nested / rolling-dispatch cascades the dispatch
    # rolls realize a period for dispatch but NO investment, yet the
    # densified column union (8e2de938 / a9058c66) still materialises a
    # zero-valued ``(roll, dispatch_period)`` row for every invest-eligible
    # entity.  After ``drop_levels`` strips the ``solve`` level and dedups
    # ``keep='last'``, that trailing dispatch-roll zero overwrites the
    # invest step's real value for the shared period, zeroing the
    # ``invested`` breakdown in ``unit_capacity__d`` (and friends).  Pin
    # the canonical row axis to the roll's realized-INVEST periods so a
    # dispatch-only roll emits no spurious invest rows and the invest
    # step's value is the sole contributor at union time.
    VariableSpec("v_invest", ("entity",), has_time=False, period_source="invest"),
    VariableSpec("v_divest", ("entity",), has_time=False, period_source="invest"),
    # No t axis; the row scaler is still keyed by (g, d).  Item 85: the slack lives on the investment axis, as
    # ``v_invest`` does.  With the dispatch axis a dispatch roll's densified zero row for the period won the
    # ``keep='last'`` union over the investment solve's shortfall, so an invest → dispatch chain reported no
    # shortfall and no penalty.  A fan keeps one slack per forecast branch period (``invest_branches``).
    VariableSpec(
        "vq_capacity_margin", ("group",), has_time=False,
        unscale_by="group_cap", period_source="invest_branches",
    ),

    # -- Commodity-ladder period-level trade ---------------------------------
    # ``v_trade[c, n, d, i]`` — no time, no branch; written as the solve's realized part of it (``realized_part``).
    # ``tier`` sits after
    # the period in the MPS bracket order so it's declared via
    # ``trailing_col_names`` (as opposed to ``col_names`` which are
    # parsed from the leading positions).  Output column MultiIndex is
    # ``(commodity, node, tier)`` — the logical column tuple.
    VariableSpec(
        "v_trade", ("commodity", "node"),
        has_time=False,
        trailing_col_names=("tier",),
        realized_part=True,
    ),

    # -- Investment-cap duals (period-only, simple 1/scale transform) -------
    # Most of these families are emitted by a split process/node producer
    # — ``maxInvest_entity_period_p`` (model._eq_invest_period_caps) for the process arm
    # and ``maxInvest_entity_period_n`` (same function) for the node arm
    # etc. — so the reader matches both via ``derived_from`` and unions
    # the resulting frames.
    _invest_dual("maxInvest_entity_period",          "entity", "maxInvest_period",
                 derived_from=("maxInvest_entity_period_p",
                                "maxInvest_entity_period_n")),
    # ``maxInvest_entity_total`` is asymmetric: process side keeps the
    # bare name, node side gets the ``_n`` suffix
    # (model._eq_invest_total_caps).  Period is summed out inside ``Sum(over=("d",))``
    # — no period component in either constraint name.
    _invest_dual("maxInvest_entity_total",           "entity", "maxInvest_total",
                 has_period=False,
                 derived_from=("maxInvest_entity_total",
                                "maxInvest_entity_total_n")),
    # The units cap ``max{Invest}_var_bound[_n]`` (core/_invest.py: v_invest ≤ max_units, the units the period and
    # total limits leave) runs parallel to the capacity caps above, so the solver may put a binding limit's dual on
    # it instead.  Its dual is per unit of v_invest (the synthesis divides it by the unit size).
    _invest_dual("maxInvest_var_bound",              "entity", "maxInvest_units",
                 derived_from=("maxInvest_var_bound",
                                "maxInvest_var_bound_n")),
    _invest_dual("maxCumulative_capacity",           "entity", "maxCumulative",
                 derived_from=("maxCumulative_capacity_p",
                                "maxCumulative_capacity_n")),
    _invest_dual("maxInvestGroup_entity_period",     "group",  "maxInvestGroup_period",
                 derived_from=("maxInvestGroup_entity_period_p",
                                "maxInvestGroup_entity_period_n")),
    # maxInvestGroup_entity_total is now one row per group over the
    # chain horizon (period summed out, like maxInvest_entity_total) —
    # has_period=False.  Under recourse it is renamed to _path (not read
    # here, same as the entity-level _path rows).
    _invest_dual("maxInvestGroup_entity_total",      "group",  "maxInvestGroup_total",
                 has_period=False,
                 derived_from=("maxInvestGroup_entity_total_p",
                                "maxInvestGroup_entity_total_n")),
    # ``maxInvestGroup_entity_cumulative`` keeps a single non-suffixed
    # name (_cumulative_invest._eq_group_invest_cumulative).
    _invest_dual("maxInvestGroup_entity_cumulative", "group",  "maxInvestGroup_cumulative"),

    # -- Investment-floor (min-side) duals ----------------------------------
    # Mirror of the maxInvest families above, reading the row duals of the
    # ``>=`` lower-floor constraints emitted by ``_eq_min_*`` /
    # ``_eq_group_*`` (flextool/engine/model/_cumulative_invest.py).
    # Purely additive (Increment 3): makes ``v_dual_min*`` available for the
    # later synthesis increment; nothing consumes these yet.  Same scale
    # sentinel + ``source="row_dual"`` as the max-side; absent families
    # degrade to an empty frame identically.
    #
    # ``minInvest_entity_period`` splits process (``_p``) / node (``_n``)
    # arms (_cumulative_invest._eq_min_entity_period) — same shape as the max-side.
    _invest_dual("minInvest_entity_period",          "entity", "minInvest_period",
                 derived_from=("minInvest_entity_period_p",
                                "minInvest_entity_period_n")),
    # ``minInvest_entity_total_path_{p,n}`` is now one row per entity
    # over the whole chain horizon (period summed out, like the max-side
    # ``maxInvest_entity_total`` — model._eq_invest_total_caps), always named
    # ``_path`` even with a single scenario leaf (_cumulative_invest._eq_min_invest_total).
    # ``has_period=False`` to match the row bracket; the old per-(entity,
    # period) "invested and still alive" shape is gone.  Under recourse this
    # row is per (entity, leaf) — not read for duals here, same as the
    # existing entity ``_path`` max rows (CHANGELOG: the group min-total
    # shadow price under recourse is dropped the same way, see below).
    _invest_dual("minInvest_entity_total_path",      "entity", "minInvest_total",
                 has_period=False,
                 derived_from=("minInvest_entity_total_path_p",
                                "minInvest_entity_total_path_n")),
    _invest_dual("minCumulative_capacity",           "entity", "minCumulative",
                 derived_from=("minCumulative_capacity_p",
                                "minCumulative_capacity_n")),
    _invest_dual("minInvestGroup_entity_period",     "group",  "minInvestGroup_period",
                 derived_from=("minInvestGroup_entity_period_p",
                                "minInvestGroup_entity_period_n")),
    # minInvestGroup_entity_total_path_{p,n} is now one row per group
    # over the chain horizon (period summed out, always named _path -- see
    # minInvest_entity_total_path above); has_period=False.
    _invest_dual("minInvestGroup_entity_total_path", "group",  "minInvestGroup_total",
                 has_period=False,
                 derived_from=("minInvestGroup_entity_total_path_p",
                                "minInvestGroup_entity_total_path_n")),
    # ``minInvestGroup_entity_cumulative`` keeps a single non-suffixed
    # name (_cumulative_invest._eq_group_invest_cumulative), like the max-side cumulative.
    _invest_dual("minInvestGroup_entity_cumulative", "group",  "minInvestGroup_cumulative"),

    # -- CO2 emission-cap duals ---------------------------------------------
    # The model writes ``co2_max_*.dual / scale_the_objective``.  Downstream
    # Python processing applies the extra ``/1000`` (scaled RHS) and
    # ``/inflation`` corrections — not our concern here.
    VariableSpec(
        name="co2_max_period", col_names=("group",),
        has_time=False, source="row_dual",
        value_scale=_INV_SCALE_THE_OBJECTIVE,
        output_name="v_dual_co2_max_period",
    ),
    VariableSpec(
        name="co2_max_total", col_names=("group",),
        has_time=False, has_period=False, source="row_dual",
        value_scale=_INV_SCALE_THE_OBJECTIVE,
        output_name="v_dual_co2_max_total",
    ),
    # A stochastic solve with several scenario paths names the total cap
    # ``co2_max_total_path[g, leaf]`` (one row per path, model/core/
    # _eq_co2_max_total) instead of ``co2_max_total[g]``.  Each path's dual
    # carries the path's branch weight; read_variables sums them over the
    # paths into ``dual_co2_max_total`` (item 183).
    VariableSpec(
        name="co2_max_total_path", col_names=("group", "leaf"),
        has_time=False, has_period=False, source="row_dual",
        value_scale=_INV_SCALE_THE_OBJECTIVE,
        output_name="v_dual_co2_max_total_path",
    ),

    # Not in VARIABLE_SPECS (handled by dedicated writers below):
    # * v_dual_node_balance — per-period inflation scaling needs a
    #   custom writer (see write_v_dual_node_balance below).
    # * v_dual_node_balance_period — the period price of balance_within_period
    #   nodes (period_node_prices.write_v_dual_node_balance_period).
    # * v_dual_reserve__upDown__group__period__t — the sum of the duals of the
    #   group's requirement rows per (r,ud,g,d,t) (see write_v_dual_reserve_balance).
    # * v_dual_invest_{unit,connection,node} — v_invest.dual split by
    #   entity class (see write_v_dual_invest_by_class below).
    # * v_obj — scalar, see write_v_obj below.
]
