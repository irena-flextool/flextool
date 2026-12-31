"""Derive per-column output metadata (unit + semantics) from transforms.

The output stage turns LP variables and input parameters into ~95 processed
tables.  Hand-authoring metadata per column would be a slog and rot on the
next schema change.  Instead we *derive* it: every annual/extensive output is
produced by one of a small, named set of transforms (see :class:`Transform`),
and the displayed unit + temporal semantics fall out of the transform applied
to a base quantity.

This is the "derive from transforms" layer.  ``annualized`` (the single
dt→d aggregation helper all annual outputs now route through, see
``_annualize.py``) is the runtime embodiment of the ``*_ANNUAL`` transforms;
this module is the static counterpart that labels the resulting columns.

A per-output declaration (:data:`OUTPUT_TRANSFORM`) maps an output key to the
transform its (non-dimension) columns underwent.  :func:`derive_column_meta`
expands that to one :class:`ColumnMeta` per column, generating a templated
tooltip and attaching any per-column ``formula`` override.

Coverage is enforced by ``tests/test_output_column_metadata.py`` via a ratchet:
new processed outputs may not land undocumented.

Modules
-------
* ``_transforms``: :class:`Semantics`, :class:`Transform` and its named entries, :class:`ColumnMeta`,
  :data:`OUTPUT_TRANSFORM`, the formula overrides and the documentation anchors.
* ``_dims``: the row level kinds, :class:`OutputDims` and :data:`OUTPUT_DIMS`.
* ``_units``: the column → unit resolver (:class:`UnitContext`, :class:`FooterUnits`, :data:`UNIT_SOURCE`,
  :func:`resolve_columns`, :func:`row_units`, :func:`derive_column_meta`).
* ``_summaries``: the output-level unit summaries, the metadata rows and the datapackage resource.

This package re-exports every public name of its modules, ``_scenario_level`` (read by the Excel writer) and
:data:`OUTPUT_DESCRIPTION` (one sentence per result table, from ``_output_descriptions``).
"""
from __future__ import annotations

from flextool.process_outputs._output_descriptions import OUTPUT_DESCRIPTION as OUTPUT_DESCRIPTION
from flextool.process_outputs._output_meta._transforms import (
    Semantics as Semantics,
    DIMENSION_COLUMNS as DIMENSION_COLUMNS,
    Transform as Transform,
    RATE as RATE,
    ENERGY_ANNUAL as ENERGY_ANNUAL,
    ENERGY_PERIOD as ENERGY_PERIOD,
    PREENERGY_ANNUAL as PREENERGY_ANNUAL,
    MONEY_PERSTEP as MONEY_PERSTEP,
    MONEY_ANNUAL as MONEY_ANNUAL,
    MONEY_DISCOUNTED as MONEY_DISCOUNTED,
    COST_ENTITY_ANNUAL as COST_ENTITY_ANNUAL,
    COST_ENTITY_DISCOUNTED as COST_ENTITY_DISCOUNTED,
    EMISSION_ANNUAL as EMISSION_ANNUAL,
    EMISSION_CUMULATIVE as EMISSION_CUMULATIVE,
    COUNT_ANNUAL as COUNT_ANNUAL,
    AVERAGE_MW as AVERAGE_MW,
    RATIO as RATIO,
    ENERGY_PERSTEP as ENERGY_PERSTEP,
    RAMP as RAMP,
    RAMP_ROOM as RAMP_ROOM,
    TIMESTEP_HOURS as TIMESTEP_HOURS,
    TRANSITION_HOURS as TRANSITION_HOURS,
    CAPACITY_FACTOR as CAPACITY_FACTOR,
    CAPACITY_MW as CAPACITY_MW,
    CAPACITY_MWH as CAPACITY_MWH,
    COHORT_CAPACITY_MW as COHORT_CAPACITY_MW,
    COHORT_CAPACITY_MWH as COHORT_CAPACITY_MWH,
    RETIRED_CAPACITY_MW as RETIRED_CAPACITY_MW,
    RETIRED_CAPACITY_MWH as RETIRED_CAPACITY_MWH,
    STORAGE_STATE as STORAGE_STATE,
    PRICE_ENERGY as PRICE_ENERGY,
    ENERGY_HORIZON as ENERGY_HORIZON,
    EMISSION_MT as EMISSION_MT,
    FACTOR as FACTOR,
    INVEST_COST_DISCOUNTED as INVEST_COST_DISCOUNTED,
    YEARS as YEARS,
    SHARE_OF_YEAR as SHARE_OF_YEAR,
    PRICE_RESERVE as PRICE_RESERVE,
    PRICE_CO2 as PRICE_CO2,
    DUAL_INVEST_KW as DUAL_INVEST_KW,
    DUAL_INVEST_KWH as DUAL_INVEST_KWH,
    INERTIA as INERTIA,
    INERTIA_ANNUAL as INERTIA_ANNUAL,
    ONLINE_COUNT as ONLINE_COUNT,
    ONLINE_AVG as ONLINE_AVG,
    RESERVE_AVG as RESERVE_AVG,
    RESERVE_REQUIREMENT_MW as RESERVE_REQUIREMENT_MW,
    RESERVE_REQUIREMENT_AVG as RESERVE_REQUIREMENT_AVG,
    RESERVE_REQUIREMENT_MAX as RESERVE_REQUIREMENT_MAX,
    RESERVE_PROVIDER_MW as RESERVE_PROVIDER_MW,
    N_1_LOADING as N_1_LOADING,
    N_1_AFTER_OUTAGE as N_1_AFTER_OUTAGE,
    N_1_LOADING_MAX as N_1_LOADING_MAX,
    N_1_OVERLOAD_HOURS as N_1_OVERLOAD_HOURS,
    N_1_OVERLOAD_ENERGY as N_1_OVERLOAD_ENERGY,
    N_1_WORST_OUTAGE as N_1_WORST_OUTAGE,
    N_1_LOST as N_1_LOST,
    N_1_LOST_MAX as N_1_LOST_MAX,
    ANGLE as ANGLE,
    SLACK_CAP_MARGIN as SLACK_CAP_MARGIN,
    CAPACITY_MARGIN_MW as CAPACITY_MARGIN_MW,
    CAPACITY_MARGIN_PENALTY as CAPACITY_MARGIN_PENALTY,
    CAPACITY_MARGIN_PRICE as CAPACITY_MARGIN_PRICE,
    DIMENSION_TABLE as DIMENSION_TABLE,
    ColumnMeta as ColumnMeta,
    FEE_DEVIATION as FEE_DEVIATION,
    FEE_DEVIATION_ANNUAL as FEE_DEVIATION_ANNUAL,
    FEE_COST_ANNUAL as FEE_COST_ANNUAL,
    FLOWGROUP_FEE_DEVIATION as FLOWGROUP_FEE_DEVIATION,
    FLOWGROUP_FEE_DEVIATION_ANNUAL as FLOWGROUP_FEE_DEVIATION_ANNUAL,
    FLOWGROUP_FEE_COST_ANNUAL as FLOWGROUP_FEE_COST_ANNUAL,
    CO2_FEE_DEVIATION_ANNUAL as CO2_FEE_DEVIATION_ANNUAL,
    CO2_FEE_COST_ANNUAL as CO2_FEE_COST_ANNUAL,
    PROFILE_FEE_DEVIATION as PROFILE_FEE_DEVIATION,
    PROFILE_FEE_DEVIATION_ANNUAL as PROFILE_FEE_DEVIATION_ANNUAL,
    OUTPUT_TRANSFORM as OUTPUT_TRANSFORM,
    FORMULA_OVERRIDE as FORMULA_OVERRIDE,
    DOCS_ANCHOR as DOCS_ANCHOR,
)
from flextool.process_outputs._output_meta._dims import (
    TIME_LIKE_LEVELS as TIME_LIKE_LEVELS,
    ENTITY_LEVELS as ENTITY_LEVELS,
    OVERLAPPING_LEVELS as OVERLAPPING_LEVELS,
    LEVEL_KINDS as LEVEL_KINDS,
    default_level_kind as default_level_kind,
    OutputDims as OutputDims,
    OUTPUT_DIMS as OUTPUT_DIMS,
    level_kind as level_kind,
    is_dimension as is_dimension,
)
from flextool.process_outputs._output_meta._units import (
    SCENARIO_LEVEL as SCENARIO_LEVEL,
    UNITLESS as UNITLESS,
    UNIT_CONTEXT_FILE as UNIT_CONTEXT_FILE,
    UNIT_CONTEXT_VERSION as UNIT_CONTEXT_VERSION,
    UnitContext as UnitContext,
    write_unit_context as write_unit_context,
    FooterUnits as FooterUnits,
    replay_unit_context as replay_unit_context,
    load_unit_context as load_unit_context,
    UNIT_SOURCE as UNIT_SOURCE,
    DEFAULT_UNITS_ONLY as DEFAULT_UNITS_ONLY,
    _scenario_level as _scenario_level,
    entity_unit as entity_unit,
    entity_label as entity_label,
    row_keys as row_keys,
    row_units as row_units,
    resolve_columns as resolve_columns,
    column_units as column_units,
    row_unit_label as row_unit_label,
    display_unit as display_unit,
    summarise_units as summarise_units,
    derive_column_meta as derive_column_meta,
)
from flextool.process_outputs._output_meta._summaries import (
    result_key_summary as result_key_summary,
    result_variant_summary as result_variant_summary,
    written_variant_summary as written_variant_summary,
    output_metadata_rows as output_metadata_rows,
    datapackage_resource as datapackage_resource,
)
