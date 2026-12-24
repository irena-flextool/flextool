"""The per-parameter allow-list :data:`PARAM_ALLOWED_SHAPES` and the parameter sets derived from it or kept
beside it (:data:`PERIOD_TIME_PARAMS`, :data:`STOCHASTIC_TIME_PARAMS`, :data:`LADDER_PARAMS`,
:data:`PERIOD_AXIS_PARAMS`).

Part of :mod:`flextool.engine.input._param_shapes` (see the package docstring)."""
from __future__ import annotations

from flextool.engine.input._param_shapes._types import AxisName, Shape, shape_to_axes


# Per-(entity_class, parameter_name) allow-list.  Each entry lists the
# shapes preprocessing accepts for that parameter.
#
# The cascade in `write_pdtX` (mod L1227 etc.) is:
#     pbt → pd → pt → p → def1 → 0
# meaning: 2d_map(period, time) preferred, then 1d_map(period), then
# 1d_map(time), then scalar.  All four shapes are valid authoring options
# for parameters in the relevant ``X_TIME_PARAM`` taxonomy.
#
# `write_pdX` cascade (mod L1115) is:
#     pd → period__branch fold → p → 5000-default-set → 0
# meaning: 1d_map(period) or scalar, no time variant.  Used for
# parameters in ``X_PERIOD_PARAM`` but NOT ``X_TIME_PARAM``.
#
# `write_pdtCommodity` cascade is pbt fold → pt → pd → p → 0 (the pbt fold: STOCHASTIC_TIME_PARAMS).
PARAM_ALLOWED_SHAPES: dict[tuple[str, str], set[Shape]] = {
    # ─── group: (period, time) Params ────────────────────────────────────
    # GROUP_TIME_PARAM = {co2_price, max_instant_flow, min_instant_flow}.
    # Cascade: pbt → pd → pt → p (entity_period_calc_params:write_pdtGroup).
    ("group", "co2_price"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    # The inertia and non-synchronous limits apply per time step: constant, period, time or period + time
    # (read by broadcast_to_period_time; the Param keeps the authored dims ⊆ (g, d, t)).
    ("group", "inertia_limit"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("group", "non_synchronous_limit"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    # v58: the four flow-limit params live on the ``flowGroup`` class.
    ("flowGroup", "max_instant_flow"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("flowGroup", "min_instant_flow"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    # Compliance fees of the flow-group limits (priced limits, as ``constraint.fee_above``): a number or a fee ladder;
    # time shapes only on the per-step instant-flow rows (a cumulative row is one per period).
    **{("flowGroup", f"fee_{side}_instant_flow"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
        Shape.MAP_TIER_FACET, Shape.MAP_PERIOD_TIER_FACET,
    } for side in ("above_max", "below_min")},
    **{("flowGroup", f"fee_{side}_cumulative_flow"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIER_FACET, Shape.MAP_PERIOD_TIER_FACET,
    } for side in ("above_max", "below_min")},
    # ─── group: period-only Params (no time variant) ─────────────────────
    # GROUP_PERIOD_PARAM \ GROUP_TIME_PARAM ⊇ {co2_max_period}.
    # Cascade: pd → p (entity_period_calc_params:write_pdGroup).
    ("group", "co2_max_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # Compliance fees of the CO2 caps (priced limits): a number or a fee ladder, no time shape (rows per period / one).
    ("group", "fee_above_co2_max_period"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIER_FACET, Shape.MAP_PERIOD_TIER_FACET},
    ("group", "fee_above_co2_max_total"): {Shape.SCALAR, Shape.MAP_TIER_FACET},
    # Tier-1 silent-default migration (pdGroup_* / p_group_* 1d_map[period]).
    # Each parameter was previously routed through a per-period scalar
    # reader that cross-joined silent-default Maps
    # (index_name="x") against the period filter, producing duplicate
    # (g, d) rows.  Migrating to ``resolve_param_shape`` +
    # ``broadcast_to_period`` carries the silent-default disambiguation
    # via ``_infer_silent_default_labels`` (allow-list {SCALAR,
    # MAP_PERIOD} ⇒ depth-1 silent default unambiguously resolves to
    # ``period``).  Cascade: pd → p (entity_period_calc_params:write_pdGroup
    # — same as ``co2_max_period``).
    ("group", "capacity_margin_absolute"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "capacity_margin_relative"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "penalty_capacity_margin"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "penalty_inertia"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "penalty_non_synchronous"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "invest_max_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "invest_min_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "retire_max_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "retire_min_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "storage_balance_window"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node", "storage_balance_window"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "storage_max_advance_time"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "storage_max_delay_time"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node", "storage_max_advance_time"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node", "storage_max_delay_time"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # group.cumulative_{max,min}_capacity — schema "Constant or period", same shapes as
    # the entity-level cumulative_max_capacity / cumulative_min_capacity.
    ("group", "cumulative_max_capacity"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("group", "cumulative_min_capacity"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("flowGroup", "max_cumulative_flow"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # Window limits (params/_window_limits.py): window lengths constant or period; limits any of the four shapes.
    **{key: {Shape.SCALAR, Shape.MAP_PERIOD} for key in (("flowGroup", "flow_window"), ("constraint", "constraint_window"))},
    **{("flowGroup", f"{side}_window_flow"): {Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME}
       for side in ("max", "min")},
    ("flowGroup", "min_cumulative_flow"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # ─── unit: period-only Params (no time variant) ──────────────────────
    # UC startup cost — Spine schema declares ``unit.startup_cost`` as
    # scalar OR 1d_map(period).  Cascade: pd → p (write_pUnit / startup
    # cost wiring in ``_load_online``).
    # User-constraint right-hand side: constant or a period map covering the solve; time shapes only on window_total.
    ("constraint", "constant"): {Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME},
    # Compliance fees of a user constraint (priced limits): constant, period, time, period + time, or a fee ladder
    # (tier -> {price, quantity}, optionally under a period).  Both numeric and ladder shapes: a value is a ladder when
    # its tier level is named ``tier`` (:func:`ladder_entities`); read by ``params/_fees.fee_from_source``.
    ("constraint", "fee_above"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
        Shape.MAP_TIER_FACET, Shape.MAP_PERIOD_TIER_FACET,
    },
    ("constraint", "fee_below"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
        Shape.MAP_TIER_FACET, Shape.MAP_PERIOD_TIER_FACET,
    },
    # Compliance fees of the profile links (priced limits), the same shapes; read by params/_profile_fees.
    # node__profile is the storage view's (a storage__profile with profile_target state); storage__profile itself is
    # listed for the input checks.
    **{(cls, f"fee_{side}"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
        Shape.MAP_TIER_FACET, Shape.MAP_PERIOD_TIER_FACET,
    } for cls in ("unit__node__profile", "connection__profile", "node__profile", "storage__profile")
      for side in ("above", "below")},
    ("unit", "startup_cost"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # Connection startup cost (connections with a startup_method): same shapes as the unit's.
    ("connection", "startup_cost"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # Start-up input energy [MWh per MW started] of a unit__inputNode arc with a startup_input_method other than
    # just_input: constant or period, as startup_cost (read by params/_direct.p_startup_energy_from_source).
    ("unit__inputNode", "startup_energy"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # Tier-2 silent-default migration (ed_* multi-class union 1d_map(period)).
    # These six parameters are declared on each of unit/node/connection and
    # are unioned in :func:`_e_period_param_union` into a single
    # ``Param(("e", "d"))`` frame.  Pre-migration the helper had a partial
    # ``"x" → "period"`` workaround but silently dropped scalar authoring
    # and didn't value-domain probe.  Routing each class through
    # ``resolve_param_shape`` + ``broadcast_to_period`` fixes both: the
    # registry's {SCALAR, MAP_PERIOD} allow-list resolves silent-default
    # ``index_name`` at depth-1 structurally, and SCALAR rows are
    # broadcast across the active solve's periods instead of being
    # dropped.  Cascade: pd → p (write_ed* via apply_direct_params_b).
    ("unit",       "invest_max_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "invest_max_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "invest_max_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "invest_min_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "invest_min_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "invest_min_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "retire_max_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "retire_max_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "retire_max_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "retire_min_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "retire_min_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "retire_min_period"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "cumulative_max_capacity"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "cumulative_max_capacity"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "cumulative_max_capacity"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "cumulative_min_capacity"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "cumulative_min_capacity"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "cumulative_min_capacity"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # Investment cost / salvage value: constant or 1d_map(period) per the docs; read through
    # _e_period_param_union (the annuities, and the notice of investment offered without a cost).
    ("unit",       "invest_cost"):   {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "invest_cost"):   {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "invest_cost"):   {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "net_salvage_value"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "net_salvage_value"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "net_salvage_value"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # Technical lifetime, payback time and interest rate: constant or 1d_map(period); read through
    # _e_period_param_union (``_period_values``: the annuities, the investment and retirement windows, the end of
    # life of existing capacity), so an unnamed ``x`` map is a period map and any other index is an error.
    ("unit",       "lifetime_technical"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "lifetime_technical"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "lifetime_technical"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "payback_time"):  {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "payback_time"):  {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "payback_time"):  {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "life_extension_cost"):  {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "life_extension_cost"):  {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "life_extension_cost"):  {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "life_extension_years"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "life_extension_years"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "life_extension_years"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("unit",       "discount_rate"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("node",       "discount_rate"): {Shape.SCALAR, Shape.MAP_PERIOD},
    ("connection", "discount_rate"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # The shortfall penalty of follow_quantity (read by the cascade: _run_model._nested_storage).
    ("node",       "storage_nested_shortfall_penalty"): {Shape.SCALAR, Shape.MAP_PERIOD},
    # ─── node: (period, time) Params ─────────────────────────────────────
    # NODE_TIME_PARAM ⊇ {availability, storage_state_reference_value, self_discharge_loss}.
    # Cascade: pbt → pt → pd → p (write_pdtNode, time_first_priority=True).
    ("node", "availability"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("node", "storage_state_reference_value"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    # Additive energy margin [MWh per time step] of the investment solve: a constant, a period map or a period + time
    # map (ingested by input_derivation/_specs.py, applied by emit/_energy_margin_adder.py).  A time-only map has
    # no ingestion spec and would be silently ignored: the allow-list refuses it
    # (params/_direct.check_energy_margin_adder_shape).
    ("node", "energy_margin_adder"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_PERIOD_TIME,
    },
    # Self-discharge loss per hour (schema: "Constant or time"; GMPL NODE_TIME_PARAM).  Consumer: the per-step
    # loss weights of model/_self_discharge.py.
    ("node", "self_discharge_loss"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    # Balance slack penalties.  Cascade: pbt → pt → pd → p → class default (write_pdtNode).  Rank 3
    # (stochastic time: branch, analysis_time, time) is not a resolver shape: an entity authoring it is
    # read from the solve's emit fold (STOCHASTIC_TIME_PARAMS).
    ("node", "penalty_up"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("node", "penalty_down"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    # ─── unit / connection: (period, time) Params ────────────────────────
    # PROCESS_TIME_PARAM ⊇ {availability}.
    # Cascade: pbt → pd → pt → p (write_pdtProcess).  ``processes`` in
    # process_arc_unions.py:write_param_in_use_sets reads the ``process.csv``
    # union of unit + connection, so both classes participate in the LP's
    # ``p_process_availability`` (the Spine schema declares the parameter
    # on each class independently).
    ("unit", "availability"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("connection", "availability"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    # ─── unit / connection: efficiency-curve (period, time) Params ────────
    # ``efficiency``, ``efficiency_at_min_load`` and ``min_load`` are all
    # members of ``_PROCESS_TIME_PARAM``
    # (emit ``_arc_unions._param_in_use`` — flextool_base.dat:153), so each admits
    # the full (period, time) shape family exactly like ``availability``.
    # Consumed by :func:`._derived.p_slope_from_source` /
    # :func:`._derived.p_section_from_source` via
    # :func:`._derived._process_flows._eff_param_to_pdt`.  ``efficiency`` is
    # authored on both unit and connection; ``efficiency_at_min_load`` /
    # ``min_load`` only feed the unit ``min_load_efficiency`` linearisation.
    ("unit", "efficiency"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("connection", "efficiency"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("unit", "efficiency_at_min_load"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("unit", "min_load"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    # ─── commodity: time Params ──────────────────────────────────────────
    # commodityTimeParam = {price}.
    # Cascade: pt → pd → p → 0 (write_pdtCommodity); a stochastic-time map is read from the emit fold
    # (STOCHASTIC_TIME_PARAMS).
    ("commodity", "price"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME,
    },
    # ─── Tier-3 silent-default migration ─────────────────────────────────
    # Map(period → time) variable-cost / reservation parameters previously
    # routed through inline helpers in ``params._direct`` that gated on
    # ``{"period", "t"}.issubset(cols)`` — silently dropping silent-default
    # Maps whose ``index_name`` carried spinedb_api's ``"x" / "" / None``
    # instead of the canonical ``"period" / "t"``.  Routing through
    # ``resolve_param_shape`` + ``broadcast_to_period_time`` carries the
    # silent-default disambiguation structurally (allow-list
    # {SCALAR, MAP_PERIOD, MAP_TIME, MAP_PERIOD_TIME} ⇒ value-domain
    # probing for ambiguous depth-1 cases; depth-2 ambiguity falls back
    # to a Map(period → time) reading).
    #
    # Three are on relationship classes (multi-dim entity columns) — the
    # Tier-3 ``broadcast_to_period_time`` extension accepts a per-source-
    # column rename dict to map those into the LP's canonical
    # ``(p / source / sink / r, ud, g)`` axes.
    ("unit__inputNode",        "other_operational_cost"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("unit__outputNode",       "other_operational_cost"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("connection",             "other_operational_cost"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    ("reserve__upDown__group", "reservation"): {
        Shape.SCALAR, Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME,
    },
    # ─── commodity price-ladder Maps (tier-keyed, facet leaf) ────────────
    # ``commodity.price_ladder_cumulative`` — depth-2 Map keyed by ``tier``
    # with a facet-dict leaf ``{price, quantity}``.  Per the schema
    # description (spinedb_schema.json L874) and the input-derivation
    # contract (_commodity_ladder.py:151-156), this is the only valid
    # authoring shape — period-agnostic, one row per tier.  Spine's
    # ``parameter_value_types`` block locks this at ``("commodity",
    # "price_ladder_cumulative", "map", 2)``.
    #
    # ``commodity.price_ladder_annual`` — TWO valid variants per the
    # schema description (L869): a depth-2 form identical to cumulative
    # (the same ``Map(tier -> {price, quantity})`` is expanded across
    # every model period), and a depth-3 form
    # ``Map(period -> Map(tier -> {price, quantity}))`` that varies the
    # cap per period.  Spine's ``parameter_value_types`` declares both:
    # ``("commodity", "price_ladder_annual", "map", 2)`` and
    # ``("commodity", "price_ladder_annual", "map", 3)`` — matching the
    # auto-detect branch in :func:`derive_commodity_ladder_annual`
    # (input_derivation/_commodity_ladder.py:237-243).
    #
    # These entries let :func:`resolve_param_shape` and
    # :func:`resolve_facet_groups` accept the ladder shapes.
    ("commodity", "price_ladder_cumulative"): {Shape.MAP_TIER_FACET},
    ("commodity", "price_ladder_annual"): {
        Shape.MAP_TIER_FACET, Shape.MAP_PERIOD_TIER_FACET,
    },
    # ─── scalar string constrained by parameter_value_list ───────────────
    # ``{node, unit, connection}.invest_method`` — terminal scalar string
    # whose value is constrained by the ``invest_methods`` value list
    # (spinedb_schema.json L358-414 enumerate the allowed tokens).
    # Spine's ``parameter_value_types`` locks each at ``("...",
    # "invest_method", "str", 0)``.
    #
    # Registered as :class:`Shape.SCALAR_STR` so the registry can
    # express that the leaf is a constrained string, not a numeric.
    # These parameters are read by feature-gate logic that bypasses
    # :func:`resolve_param_shape`.
    ("node",       "invest_method"): {Shape.SCALAR_STR},
    ("unit",       "invest_method"): {Shape.SCALAR_STR},
    ("connection", "invest_method"): {Shape.SCALAR_STR},
    # ─── age of existing capacity and the rounding of an end of life ─────
    # ``{node, unit, connection}.age_at_model_start`` / ``build_year`` and ``model.start_year`` are constants
    # (schema type ``float`` only); ``end_of_life_method`` a choice of the ``end_of_life_methods`` list.  Read by
    # ``preprocess/params/_cohorts.py`` (``existing_ages`` / ``end_of_life_methods``) once per run: a map is an
    # authoring error the resolver refuses.
    ("node",       "age_at_model_start"): {Shape.SCALAR},
    ("unit",       "age_at_model_start"): {Shape.SCALAR},
    ("connection", "age_at_model_start"): {Shape.SCALAR},
    ("node",       "build_year"): {Shape.SCALAR},
    ("unit",       "build_year"): {Shape.SCALAR},
    ("connection", "build_year"): {Shape.SCALAR},
    ("model",      "start_year"): {Shape.SCALAR},
    ("node",       "end_of_life_method"): {Shape.SCALAR_STR},
    ("unit",       "end_of_life_method"): {Shape.SCALAR_STR},
    ("connection", "end_of_life_method"): {Shape.SCALAR_STR},
    # ─── timeset: per-timestep weight map ────────────────────────────────
    # ``timeset.timeset_weights`` — a 1-D Map timestep -> weight (schema: map rank 1).  The index is
    # ``time`` (or ``t``), or Spine's silent ``x`` (unique at depth 1, so it resolves to ``time``); any
    # other shape (scalar, a period map, deeper maps) is an authoring error.  Read by
    # ``_derived.p_timestep_weight_from_source`` and validated for the writer by
    # :func:`check_index_name_path` (``_timeline.TimelineConfig.load_from_db``).
    ("timeset", "timeset_weights"): {Shape.MAP_TIME},
    # ─── solve: years each period represents ────────────────────────────
    # ``solve.years_represented`` — a 1-D Map period -> years (schema: map rank 1).  The index is ``period``, or
    # Spine's silent ``x`` (the only shape, so it resolves to ``period``).  Read through
    # :func:`solve_years_represented` by the investment annuities, the period start years and the inflation factors
    # (``params/_derived/``, ``params/_existing.py``); the operations side reads the SolveConfig-written
    # ``p_years_represented``.  Before this entry the readers tested for a ``period`` column, so a map without an
    # index name gave investments one year per period.
    ("solve", "years_represented"): {Shape.MAP_PERIOD},
    # ─── unit: part-load curve of a piecewise_linear unit ───────────────
    # ``unit.piecewise_linear_efficiency`` — a 1-D Map load share -> efficiency (one curve for every period) or a
    # 2-D Map period -> load share -> efficiency (schema: map rank 1 and 2).  No constant and no time level.  The
    # load level may have any index name except ``period`` / ``time``; level 1 of a 2-level value is the period
    # (named ``period`` or unnamed).  The load keys are floats, read into the non-dim column ``load``
    # (:func:`piecewise_curve_frame`).
    ("unit", "piecewise_linear_efficiency"): {Shape.MAP_LOAD, Shape.MAP_PERIOD_LOAD},
}


def _storage_shapes() -> "dict[tuple[str, str], set[Shape]]":
    """The ``storage`` parameters (data version 85): each takes the shapes of the node parameter the storage view
    turns it into (``_storage_view.NODE_PARAMETERS``); the unit size is a constant and the existing count a
    constant or a period map (the node's ``existing`` and ``virtual_unitsize`` have no entry: they are read
    without the registry); a built-in storage's own parameter takes the shapes of the connection or node parameter
    it becomes (``_storage_view.BUILT_IN_ENGINE_PARAMETERS``).  Checked by the storage view (``build_storage_view``)
    on the storage's values."""
    from flextool.engine.input._storage_view import BUILT_IN_ENGINE_PARAMETERS, NODE_PARAMETERS

    out = {("storage", s_name): set(PARAM_ALLOWED_SHAPES[("node", n_name)])
           for s_name, n_name in NODE_PARAMETERS.items() if ("node", n_name) in PARAM_ALLOWED_SHAPES}
    out[("storage", "unit_size_energy")] = {Shape.SCALAR}
    out[("storage", "number_of_existing_storages")] = {Shape.SCALAR, Shape.MAP_PERIOD}
    # The built-in storages' own parameters: the shapes of the connection or node parameter they become.
    out.update({("storage", name): set(PARAM_ALLOWED_SHAPES[engine])
                for name, engine in BUILT_IN_ENGINE_PARAMETERS.items() if engine in PARAM_ALLOWED_SHAPES})
    out[("storage", "unit_size_flow")] = {Shape.SCALAR}
    out[("storage", "fixed_cost_flow")] = {Shape.SCALAR, Shape.MAP_PERIOD}
    out[("storage", "unit_conversion")] = {Shape.SCALAR}
    return out


PARAM_ALLOWED_SHAPES.update(_storage_shapes())


# ---------------------------------------------------------------------------
# PERIOD_TIME_PARAMS — keys that admit a period/time Map shape
# ---------------------------------------------------------------------------
#
# Spec ``fix_map_reading.md`` §3.1.  Every ``PARAM_ALLOWED_SHAPES`` key
# whose allow-list contains at least one of ``MAP_PERIOD`` / ``MAP_TIME``
# / ``MAP_PERIOD_TIME`` — the 16 dual-axis keys PLUS the 38 period-only
# keys ({SCALAR, MAP_PERIOD}).  Period-only keys are included on purpose:
# classifying their rows is what lets the §3.3 per-variant allow-list
# check catch a stray ``Map(time)`` and raise (today silently dropped).
#
# Derived from the registry so the two cannot drift.  Uses the three
# EXACT Shape enum members — NOT substring matching — so facet shapes
# such as ``MAP_PERIOD_TIER_FACET`` are correctly EXCLUDED.
_PERIOD_TIME_SHAPE_MEMBERS: "frozenset[Shape]" = frozenset(
    (Shape.MAP_PERIOD, Shape.MAP_TIME, Shape.MAP_PERIOD_TIME)
)
PERIOD_TIME_PARAMS: "frozenset[tuple[str, str]]" = frozenset(
    key
    for key, shapes in PARAM_ALLOWED_SHAPES.items()
    if _PERIOD_TIME_SHAPE_MEMBERS & set(shapes)
)


# ---------------------------------------------------------------------------
# STOCHASTIC_TIME_PARAMS — period/time parameters that also take a stochastic-time map
# ---------------------------------------------------------------------------
#
# The PERIOD_TIME_PARAMS keys whose schema type list has map rank 3 (stochastic time: branch,
# analysis_time, time; ``spinedb_schema.json`` ``parameter_types``, docs/reference/ "stochastic time").
# An entity authoring such a map gets its values from the per-solve emit, which folds ``pbt_*`` onto the
# solve's (d, t) (emit ``_pdt_params`` PdtLookup / ``_reserve_sets._resolve_pdtReserve``).  Value: (emit
# provider key, emit entity columns in class-dim order).  Pinned against the schema and the pbt specs by
# tests/engine/test_param_shapes_stochastic_time.py.
#
# Emit domain vs the DB-direct consumers' domain (an entity outside the emit domain has no folded rows, so
# the reader warns and the entity gets no value; the domain must cover every entity a consumer reads):
#   node.availability            pdtNode over node__TimeParam_in_use: nodeState nodes; consumer: the
#                                storage-state rows of nodeState nodes                      covered
#   node.penalty_up / _down      pdtNode: balance nodes; consumer: the balance-node grid      covered
#   unit.availability / efficiency
#                                pdtProcess over process_TimeParam_in_use: required for every process;
#                                consumers: all processes                                     covered
#   unit.min_load                pdtProcess: min_load_efficiency units and every online unit
#                                (emit ``_arc_unions._param_in_use._derive_process_time_param_in_use``); consumers:
#                                the minFlow_minload floor of the units with min_load > 0 (no value
#                                = 0), the min_load_efficiency section                       covered
#   unit__inputNode / unit__outputNode.other_operational_cost
#                                pdtProcess_source / _sink: required on every arc; consumer: every arc
#                                                                                             covered
#   reserve__upDown__group.reservation
#                                pdtReserve_upDown_group: every reserve__upDown__group row; consumer:
#                                the same rows                                                covered
#   commodity.price              pdtCommodity: every commodity (per forecast branch when a node of the
#                                commodity is in an include_stochastics group, else the realized branch);
#                                consumer: the commodity cost terms                           covered
# Connection parameters have no rank 3 in the schema and stay out (a labelled rank-3 connection value keeps
# the classifier's "not a valid axis" error).
STOCHASTIC_TIME_PARAMS: "dict[tuple[str, str], tuple[str, tuple[str, ...]]]" = {
    ("node", "availability"): ("solve_data/pdtNode", ("node",)),
    ("node", "penalty_up"): ("solve_data/pdtNode", ("node",)),
    ("node", "penalty_down"): ("solve_data/pdtNode", ("node",)),
    ("unit", "availability"): ("solve_data/pdtProcess", ("process",)),
    ("unit", "efficiency"): ("solve_data/pdtProcess", ("process",)),
    ("unit", "min_load"): ("solve_data/pdtProcess", ("process",)),
    ("unit__inputNode", "other_operational_cost"): ("solve_data/pdtProcess_source", ("process", "source")),
    ("unit__outputNode", "other_operational_cost"): ("solve_data/pdtProcess_sink", ("process", "sink")),
    ("reserve__upDown__group", "reservation"): ("solve_data/pdtReserve_upDown_group",
                                                ("reserve", "upDown", "group")),
    ("commodity", "price"): ("solve_data/pdtCommodity", ("commodity",)),
}

# Accepted index_name per level of a stochastic-time map (a silent ``x`` / empty label is accepted at any
# level); any other label, or a deeper map, is an authoring error.
_STOCHASTIC_TIME_LABELS: "tuple[frozenset[str], ...]" = (
    frozenset(("branch",)),
    frozenset(("analysis_time", "time_start")),
    frozenset(("time", "t")),
)
_FACET_SHAPES: "frozenset[Shape]" = frozenset((Shape.MAP_TIER_FACET, Shape.MAP_PERIOD_TIER_FACET))
#: Part-load curve shapes: the load level is a float level with any name except ``period`` / ``time``.
_CURVE_SHAPES: "frozenset[Shape]" = frozenset((Shape.MAP_LOAD, Shape.MAP_PERIOD_LOAD))


# ---------------------------------------------------------------------------
# LADDER_PARAMS — parameters that take a number / period / time value or a tier ladder
# ---------------------------------------------------------------------------
#
# The compliance fees of the priced limits take both: a constant, period or time value, or a ladder
# ``tier -> {price, quantity}`` (optionally under a period).  The facet recogniser is label-agnostic only where the
# depth is unambiguous; here a depth-2 value can be a period + time map or a ladder, so a value is a ladder when its
# tier level (the level above the price / quantity level) is named ``tier`` (:func:`is_ladder_path`).  Each kind is
# read on its own view (:func:`resolve_ladder_param`).
LADDER_PARAMS: "frozenset[tuple[str, str]]" = frozenset(
    key
    for key, shapes in PARAM_ALLOWED_SHAPES.items()
    if _FACET_SHAPES & set(shapes) and set(shapes) - _FACET_SHAPES
)


# ---------------------------------------------------------------------------
# PERIOD_AXIS_PARAMS — every parameter with a period axis (the input checks' list)
# ---------------------------------------------------------------------------
#
# The period-axis parameters the input checks read (``input_derivation._validators``: map keys that are not periods,
# time-step keys on a parameter that cannot vary over time, the ladder's period coverage).  One statement: the keys of
# PARAM_ALLOWED_SHAPES with a shape that has a period level (derived, so the two cannot drift; this includes the node
# names the storage view gives storage parameters that the table lists, e.g. node.invest_cost), plus the period-axis
# schema parameters that other readers read and PARAM_ALLOWED_SHAPES therefore does not list
# (_PERIOD_AXIS_OTHER_READERS).
# Value: whether the parameter also takes a time map (a shape with a time level).  tests/engine/test_period_axis_table.py
# pins it against the shape sentences of the schema descriptions ("Constant or period.").
_PERIOD_AXIS_OTHER_READERS: "dict[tuple[str, str], bool]" = {
    # Read through the per-entity cohort / existing-capacity readers (params/_cohorts.py, params/_existing.py) and
    # the storage view, not resolve_param_shape: constant or period.
    **{(cls, par): False for cls in ("unit", "connection") for par in ("existing", "fixed_cost")},
    **{(cls, "construction_lead_time"): False for cls in ("unit", "connection", "storage")},
    ("storage", "fixed_cost_energy"): False,
    ("storage", "storage_state_reference_price"): False,
    # Read from the input frames (input_derivation._specs): constant or period.
    ("node", "annual_flow"): False,
    ("node", "peak_inflow"): False,
    # params/_profiles.py: constant, period, time, period + time or stochastic time.
    ("profile", "profile"): True,
}


def _build_period_axis_params() -> "dict[tuple[str, str], bool]":
    out: dict[tuple[str, str], bool] = {}
    for key, shapes in PARAM_ALLOWED_SHAPES.items():
        levels = [shape_to_axes(shape).map_levels for shape in shapes]
        if key[0] not in ("solve", "model") and any(AxisName.D in lv for lv in levels):
            out[key] = any(AxisName.T in lv for lv in levels)
    for key, takes_time in _PERIOD_AXIS_OTHER_READERS.items():
        if key in out:
            raise ValueError(f"{key} is in PARAM_ALLOWED_SHAPES: leave it out of _PERIOD_AXIS_OTHER_READERS")
        out[key] = takes_time
    return out


PERIOD_AXIS_PARAMS: "dict[tuple[str, str], bool]" = _build_period_axis_params()
