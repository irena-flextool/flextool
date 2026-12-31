"""Registry coverage: every parameter has a quantity type, every variable /
constraint named in FlexTool has a Layer-2 family registration.

:data:`flextool.engine.autoscale._quantity_types.PARAMETER_TYPES` holds the
quantity types of the schema parameters (read by the docs build, not by
Layer 2); :data:`VARIABLE_FAMILIES` and
:data:`CONSTRAINT_FAMILIES` the Layer-2 families of every ``add_var`` /
``add_cstr`` call site in ``flextool/engine/``.

What this test pins:

* **Parameter coverage** — for every ``(parameter_name, entity_class)``
  pair the schema declares, ``PARAMETER_TYPES`` must have an entry, so
  the parameter reference shows its unit.
* **Variable coverage** — every string literal passed to ``add_var``
  in non-test, non-autoscale engine sources must appear in
  ``VARIABLE_FAMILIES``.  A new variable that the autoscaler does not
  know about would raise :class:`KeyError` in Layer 2 at solve time;
  surfacing it here gives a clear failure message instead.
* **Constraint coverage** — every string literal passed to
  ``add_cstr`` must resolve via :func:`lookup_cstr` (which knows the
  ``_p`` / ``_n`` / ``_linear`` / ``_integer`` suffix-strip rules).
  Dynamic constraint names (``f"maxOnline_{suffix}"``) are out of
  scope for the static grep — the prefix entry in
  ``CONSTRAINT_FAMILIES`` covers them transparently.  The prefix step
  also resolves a literal that merely extends a registered key
  (``maxFlow_new`` → ``maxFlow``), so this test cannot flag such a
  name: register it under its own name.

We deliberately use a regex scan rather than AST parsing: the
``add_var`` / ``add_cstr`` call shape is unambiguous (the name is
always a leading string literal), the regex catches multi-line calls,
and we avoid the overhead of building a CPython AST for every engine
module.  The cost is that genuinely dynamic names ("f-strings") are
silently skipped — which is the correct behaviour here (no static
name to register).

The template DB lives at the absolute path below; it is read-only
(opened via ``mode=ro`` in the sqlite URI) so this test cannot
mutate it.  We do NOT copy to /tmp because we only read parameter
metadata, never solve.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest


# add_var("name", ...)  /  add_cstr("name", ...).  Both names are
# always the first positional argument as a string literal.  The
# pattern is permissive about whitespace + newlines so the multi-line
# calls in ``_dc_power_flow.py`` (``m.add_var(\n    "v_angle", ...)``)
# are matched too.
_ADD_VAR_PATT = re.compile(r"add_var\(\s*[\"']([a-zA-Z_][a-zA-Z0-9_]*)[\"']")
# add_cstr also matches _coarse_flows.add_cstr(b, "name", ...) and add_row_rule_cstr(b, "name", ...).
_ADD_CSTR_PATT = re.compile(r"add_(?:row_rule_)?cstr\(\s*(?:b\s*,\s*)?[\"']([a-zA-Z_][a-zA-Z0-9_]*)[\"']")


# The solver-license probe in ``_solver_dispatch/_dispatch.py`` builds a
# throwaway Problem with a one-var LP called ``"x"`` purely to check
# whether the solver is licensed.  That variable never appears in a
# FlexTool LP — it lives entirely inside the probe — so excluding it
# from the registry is correct.
_PROBE_ONLY_VARS = {"x"}


def _engine_sources() -> list[Path]:
    """Engine_polars source files, excluding tests and the autoscale
    package (which has no ``add_var`` calls of its own)."""
    engine_dir = Path(__file__).resolve().parents[3] / "flextool" / "engine"
    assert engine_dir.is_dir(), f"engine not found at {engine_dir}"
    return [
        f for f in engine_dir.rglob("*.py")
        if "test" not in f.parts and "autoscale" not in f.parts
    ]


def test_parameter_registry_covers_schema(schema_db_url: str) -> None:
    """Every (parameter, entity_class) pair the schema declares has a
    :class:`QuantityType` registration.

    Reads from a DB built off ``schemas/spinedb_schema.json`` at session
    start (the ``schema_db_url`` fixture) rather than a checked-in
    template SQLite.  The template lags the schema between regenerations
    and silently under-covers — the v56 ``is_enabled`` add was present in
    the schema but missing from ``templates/input_data_template.sqlite``,
    so the old template-DB form of this test stayed green while
    ``PARAMETER_TYPES`` was incomplete.  Building from the schema also
    exercises the real ``import_data`` path.

    If this fails the diagnostic lists the missing pairs — add each to
    ``flextool/engine/autoscale/_quantity_types.py`` with the
    quantity tag from the parameter's description (flags / yes_no gates →
    DIMENSIONLESS).
    """
    from flextool.engine.autoscale._quantity_types import PARAMETER_TYPES

    db_path = schema_db_url.replace("sqlite:///", "")
    # Read-only URI so a buggy test cannot mutate the built DB by accident.
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT pd.name, ec.name "
            "FROM parameter_definition pd "
            "JOIN entity_class ec ON pd.entity_class_id = ec.id"
        ).fetchall()
    finally:
        conn.close()

    pairs = [(p, ec) for p, ec in rows]
    missing = [p for p in pairs if p not in PARAMETER_TYPES]
    assert not missing, (
        f"{len(missing)} (parameter, entity_class) pairs declared in "
        f"spinedb_schema.json are missing from PARAMETER_TYPES (out of "
        f"{len(pairs)} total):\n"
        + "\n".join(f"  {p!r}" for p in missing[:50])
        + ("\n  ..." if len(missing) > 50 else "")
        + "\n\nAdd each pair to "
        "flextool/engine/autoscale/_quantity_types.py with the "
        "QuantityType matching the parameter's description unit."
    )


def test_parameter_registry_names_only_current_parameters() -> None:
    """Every ``PARAMETER_TYPES`` key is a parameter of the shipped schema or a node parameter the storage view
    makes of a ``storage`` parameter (``NODE_PARAMETERS``, ``BUILT_IN_ENGINE_PARAMETERS``, the ``node__profile``
    method and fees).  A name of an older data version has no reader: every run migrates the database first."""
    from flextool.engine.autoscale._quantity_types import PARAMETER_TYPES
    from flextool.engine.input._storage_view import BUILT_IN_ENGINE_PARAMETERS, NODE_PARAMETERS, PROFILE_FEES
    from flextool.update_flextool.shipped_schema import shipped_schema

    allowed = {(name, cls) for (cls, name) in shipped_schema().parameters}
    allowed |= {(name, "node") for name in NODE_PARAMETERS.values()}
    allowed |= {(name, cls) for (cls, name) in BUILT_IN_ENGINE_PARAMETERS.values()}
    allowed |= {(name, "node__profile") for name in ("profile_method", *PROFILE_FEES)}
    stale = sorted(set(PARAMETER_TYPES) - allowed)
    assert not stale, f"PARAMETER_TYPES keys that name no current parameter: {stale}"


def test_variable_registry_covers_engine_sources() -> None:
    """Every static ``add_var("name", ...)`` literal has a
    :class:`VarFamily` registration in :data:`VARIABLE_FAMILIES`.

    A missing entry would cause Layer 2 to raise :class:`KeyError` at
    solve time.  Surfacing it here gives the developer a clean failure
    list instead of an opaque solve-time crash.
    """
    from flextool.engine.autoscale._layer2_types import VARIABLE_FAMILIES

    found: dict[str, list[Path]] = {}
    for src_path in _engine_sources():
        text = src_path.read_text(encoding="utf-8")
        for m in _ADD_VAR_PATT.finditer(text):
            found.setdefault(m.group(1), []).append(src_path)

    # Exclude the solver-probe variable (see _PROBE_ONLY_VARS).
    for name in _PROBE_ONLY_VARS:
        found.pop(name, None)

    missing = sorted(n for n in found if n not in VARIABLE_FAMILIES)
    assert not missing, (
        "add_var names without a VARIABLE_FAMILIES entry:\n"
        + "\n".join(
            f"  {n!r} (in {', '.join(sorted(set(str(p) for p in found[n])))})"
            for n in missing
        )
        + "\n\nAdd each to flextool/engine/autoscale/_layer2_types.py "
        "with the QuantityType matching its column meaning."
    )


def test_constraint_registry_covers_engine_sources() -> None:
    """Every static ``add_cstr("name", ...)`` literal resolves via
    :func:`lookup_cstr` (exact match or known suffix strip).

    Dynamic constraint names (``f"maxOnline_{sfx}"``) are matched via
    prefix entries in the registry — those don't appear as literals in
    the grep, and the registry covers them transparently via the
    prefix dispatch in :func:`lookup_cstr`.
    """
    from flextool.engine.autoscale._layer2_types import lookup_cstr

    found: dict[str, list[Path]] = {}
    for src_path in _engine_sources():
        text = src_path.read_text(encoding="utf-8")
        for m in _ADD_CSTR_PATT.finditer(text):
            found.setdefault(m.group(1), []).append(src_path)

    missing: list[str] = []
    for name in sorted(found):
        try:
            lookup_cstr(name)
        except KeyError:
            missing.append(name)

    assert not missing, (
        "add_cstr names without a CONSTRAINT_FAMILIES entry "
        "(neither exact match nor known suffix strip resolves them):\n"
        + "\n".join(
            f"  {n!r} (in {', '.join(sorted(set(str(p) for p in found[n])))})"
            for n in missing
        )
        + "\n\nAdd each to flextool/engine/autoscale/_layer2_types.py "
        "with the QuantityType matching its row-bound (RHS) meaning, or "
        "``CstrFamily(None)`` if the row carries no per-row scaling."
    )


# Dynamic (f-string) constraint names that the literal grep above CANNOT
# see — ``add_cstr(f"...")`` calls.  These resolve only through
# ``lookup_cstr``'s prefix / suffix dispatch, so the grep test's claim
# that "the registry covers them transparently" is unverified by it.
# The ramp family proved that gap can bite: the ``"ramp"`` prefix entry
# existed but prefix dispatch was unimplemented, so
# ``ramp_sink_up_constraint`` raised KeyError and silently degraded the
# whole solve to an un-scaled LP.  Pin every dynamic family behaviorally
# here.  When a new ``add_cstr(f"...")`` family is added in the engine,
# add a representative instantiation to this list.
_DYNAMIC_CONSTRAINT_SAMPLES = [
    # ramp — model._eq_ramp  f"ramp_{side}_{dir_}_constraint"
    "ramp_sink_up_constraint", "ramp_sink_down_constraint",
    "ramp_source_up_constraint", "ramp_source_down_constraint",
    # unit commitment — _online.py / _unit_floors.py  f"...{sfx}", sfx ∈ {_linear,_integer}
    "maxOnline_linear", "maxOnline_integer",
    "maxStartup_linear", "maxStartup_integer",
    "maxShutdown_linear", "maxShutdown_integer",
    "online_change_linear", "online_change_integer",
    "maxFlow_online_linear", "maxFlow_online_integer",
    "maxOutputSum_online_linear", "maxOutputSum_online_integer",
    "maxInputFlow_online_linear", "maxInputFlow_online_integer",
    "maxFlow_online_shutdown_linear", "maxFlow_online_shutdown_integer",
    "maxInputFlow_online_shutdown_linear", "maxInputFlow_online_shutdown_integer",
    # The pre-shutdown twin's per-successor rows at a branch point.
    "maxFlow_online_shutdown_branch_linear", "maxFlow_online_shutdown_branch_integer",
    "maxInputFlow_online_shutdown_branch_linear", "maxInputFlow_online_shutdown_branch_integer",
    "maxFlow_back_online_linear", "maxFlow_back_online_integer",
    # connection reserve — _reserve_connection.py f"connection_reserve_{ud}[_online_{kind}|_exact]"
    "connection_reserve_up", "connection_reserve_down",
    "connection_reserve_up_online_linear", "connection_reserve_up_online_integer",
    "connection_reserve_down_online_linear", "connection_reserve_down_online_integer",
    "connection_reserve_up_exact", "connection_reserve_down_exact",
    "minFlow_minload_linear", "minFlow_minload_integer",
    "minFlow_output_floor_linear", "minFlow_output_floor_integer",
    "minimum_uptime_linear", "minimum_uptime_integer",
    "minimum_downtime_linear", "minimum_downtime_integer",
    # OC1 #1 sub-slice (b) separate_dispatch sibling v_online pin — _online.py
    # ``online_fix_eq_{linear,integer}`` (resolver strips the UC suffix to
    # the registered ``online_fix_eq`` base).
    "online_fix_eq_linear", "online_fix_eq_integer",
    # lines in whole units — _dc_power_flow.py _eq_dc_flow
    "dc_flow_switched_max", "dc_flow_switched_max_coarse", "dc_flow_switched_min", "dc_flow_switched_min_coarse",
    # the same lines after an outage — _n_1_switched.py add_constraints
    "n_1_switched_in_service_forward", "n_1_switched_in_service_back", "n_1_switched_angle_max", "n_1_switched_angle_min",
    # capacity in whole units — _whole_units.py FAMILIES
    "wholeInvest_p", "wholeDivest_p", "wholeDivest_built_p", "wholeExtend_p",
    # Slice D per-path total caps — model/core/_invest.py ``_eq_invest_total_caps``
    # and _cumulative_invest.py ``_eq_group_divest_total`` pass the
    # constraint name as a variable (legacy vs ``…_path``), so the
    # literal-grep test above cannot see them.  Pin both the legacy and
    # the ``_path`` shapes behaviorally (design §7.3/§14).
    "maxInvest_entity_total", "maxInvest_entity_total_n",
    "maxDivest_entity_total", "maxDivest_entity_total_n",
    "maxInvest_entity_total_path", "maxInvest_entity_total_path_n",
    "maxDivest_entity_total_path", "maxDivest_entity_total_path_n",
    "maxDivestGroup_entity_total_path_p",
    "maxDivestGroup_entity_total_path_n",
    # The group max-invest total gains the same legacy-vs-_path split
    # (_cumulative_invest.py ``_eq_group_invest_total``).
    "maxInvestGroup_entity_total_path_p",
    "maxInvestGroup_entity_total_path_n",
    # Per-period invest/divest caps — model/core/_invest.py ``_eq_invest_period_caps``
    # passes the constraint name from a loop table.
    "maxInvest_entity_period_p", "maxInvest_entity_period_n",
    "maxDivest_entity_period_p", "maxDivest_entity_period_n",
    # Retired capacity within the pre-existing capacity — model/core/_invest.py ``_eq_retired_existing`` builds the name
    # as f"maxRetired_existing_{axis}".
    "maxRetired_existing_p", "maxRetired_existing_n",
    # Non-anticipativity — _non_anticipativity.py passes the online family
    # as f"non_anticipativity_online_{kind}" and the invest/divest families
    # as a variable from a loop table, so the literal grep above cannot see
    # them.  All resolve via an exact CONSTRAINT_FAMILIES entry (RHS = 0,
    # CstrFamily(None)).
    "non_anticipativity_online_integer", "non_anticipativity_online_linear",
    "non_anticipativity_invest_p", "non_anticipativity_invest_n",
    "non_anticipativity_divest_p", "non_anticipativity_divest_n",
    # _n_1_security.py passes the names of its two directions as f"{family}_{forward,back}".
    "n_1_rating_forward", "n_1_rating_forward_coarse", "n_1_rating_back", "n_1_rating_back_coarse",
    "n_1_injection_rating_forward", "n_1_injection_rating_back",
    # _reserve.py passes the n-1 row names from the _N_1_DIRECTIONS table.
    "reserveBalance_up_n_1_eq", "reserveBalance_down_n_1_eq",
    # what one failing subunit takes away — _reserve.py f"reserve_failure_{share,full}_{ud}"
    "reserve_failure_share_up", "reserve_failure_share_down", "reserve_failure_any_online",
    "reserve_failure_full_up", "reserve_failure_full_down",
    # _cumulative_invest.py — every family passes its names from a loop table.
    # {max,min}InvestGroup_entity_cumulative now has a registry entry (CstrFamily(None)).
    "maxInvestGroup_entity_cumulative", "minInvestGroup_entity_cumulative",
    "minInvest_entity_period_p", "minInvest_entity_period_n",
    "minDivest_entity_period_p", "minDivest_entity_period_n",
    # MinInvest/minDivest entity totals are always named _path now
    # (one row per (entity, leaf), required even with a single scenario
    # leaf — see _eq_min_invest_total's EQ. header); the bare names are
    # no longer emitted.
    "minInvest_entity_total_path_p", "minInvest_entity_total_path_n",
    "minDivest_entity_total_path_p", "minDivest_entity_total_path_n",
    "maxCumulative_capacity_p", "maxCumulative_capacity_n",
    "minCumulative_capacity_p", "minCumulative_capacity_n",
    "maxInvestGroup_entity_period_p", "maxInvestGroup_entity_period_n",
    "minInvestGroup_entity_period_p", "minInvestGroup_entity_period_n",
    "maxDivestGroup_entity_period_p", "maxDivestGroup_entity_period_n",
    "minDivestGroup_entity_period_p", "minDivestGroup_entity_period_n",
    "maxInvestGroup_entity_total_p", "maxInvestGroup_entity_total_n",
    "maxDivestGroup_entity_total_p", "maxDivestGroup_entity_total_n",
    # MinInvestGroup/minDivestGroup entity totals are always named
    # _path now (one row per (group, leaf), required even with a single
    # scenario leaf); the bare names are no longer emitted.
    "minInvestGroup_entity_total_path_p", "minInvestGroup_entity_total_path_n",
    "minDivestGroup_entity_total_path_p", "minDivestGroup_entity_total_path_n",
    "maxCumulative_flow_solve", "minCumulative_flow_solve",
    # {max,min}Cumulative_flow_solve gains a per-leaf _path row under recourse
    # (_cumulative_invest.py ``_eq_cumulative_flow_solve``, ``leaf_rows``), same shape as the
    # entity/group total families above.
    "maxCumulative_flow_solve_path", "minCumulative_flow_solve_path",
    "maxCumulative_flow_period", "minCumulative_flow_period",
    "maxInstant_flow", "minInstant_flow",
    # Time windows — model/_window_rows.py passes the window flow limits and the window_total user constraints from
    # its FLOW_FAMILIES / TOTAL_FAMILIES tables; core/_storage_holding.py builds the max holding time rows as
    # f"storage_holding_{advance,delay,baseline}[_group]".
    "maxWindow_flow", "minWindow_flow",
    "process_constraint_equal_window_total", "process_constraint_less_than_window_total",
    "process_constraint_greater_than_window_total",
    "storage_holding_advance", "storage_holding_advance_group", "storage_holding_delay",
    "storage_holding_delay_group", "storage_holding_baseline", "storage_holding_baseline_group",
    # Per-path stochastic caps (#52, #58) — model/core/_co2.py ``_eq_co2_max_cumulative`` and
    # _commodity_ladder.py ``_eq_tier_cap_cumulative`` pass the constraint name as a variable
    # (legacy vs "_path"), so the literal grep above cannot see the "_path" shape.
    "co2_max_cumulative", "co2_max_cumulative_path", "co2_max_cumulative_realized", "co2_max_cumulative_realized_path",
    "ladder_tier_cap_cumulative_roll", "ladder_tier_cap_cumulative_roll_path",
    # Built-in storage ties — model/_storage_ties.py ``_tie`` takes the family name as an argument.
    "storageInvestTie", "storageDivestTie", "storageDivestBuiltTie", "storageExtendTie",
    # Coarse processes — model/_coarse_flows.py add_cstr writes f"{name}_coarse" (and passes the fine family's
    # name as an argument, which the literal grep above cannot see either).
    "maxFlow", "maxFlow_negCap", "maxFlow_back", "combinedFlowLimit", "combinedFlowLimit_coarse", "maxOutputSum",
    "maxOutputSum_negCap", "conversion_indirect",
    "conversion_piecewise", "minInputShare", "profile_flow_upper_limit", "profile_flow_lower_limit", "profile_flow_fixed",
    "maxFlow_coarse", "maxFlow_negCap_coarse", "maxFlow_back_coarse", "maxOutputSum_coarse",
    "maxOutputSum_negCap_coarse", "conversion_indirect_coarse", "conversion_piecewise_coarse",
    "minInputShare_coarse", "fixed_flow_share", "fixed_flow_share_coarse", "fixed_reserve_share", "fixed_reserve_share_coarse",
    "profile_flow_upper_limit_coarse", "profile_flow_lower_limit_coarse", "profile_flow_fixed_coarse",
    # A round_trip storage's net reserve within a profile — core/_profiles.py (and the coarse rows).
    "profile_flow_upper_limit_reserve", "profile_flow_lower_limit_reserve", "profile_flow_upper_limit_reserve_coarse",
    "profile_flow_lower_limit_reserve_coarse",
    # ... within the profiles of both its flows.
    "storage_profiles_reserve_up", "storage_profiles_reserve_down", "storage_profiles_reserve_up_coarse",
    "storage_profiles_reserve_down_coarse",
    # ... of a line within the online capacity of its other direction; of a unit within the profiles at its other end.
    *(f"profile_flow_lower_limit_reserve_online_{kind}{c}" for kind in ("linear", "integer") for c in ("", "_coarse")),
    *(f"unit_profiles_reserve_{change}{c}" for change in ("more", "less") for c in ("", "_coarse")),
    # Coarse online processes — the same add_cstr with the UC class suffix before "_coarse".
    *(f"{fam}_{kind}_coarse" for fam in ("maxFlow_online", "maxFlow_back_online", "maxOutputSum_online",
                                         "minFlow_minload", "minFlow_output_floor", "maxFlow_online_shutdown",
                                         "maxFlow_online_shutdown_branch", "maxInputFlow_online",
                                         "maxInputFlow_online_shutdown", "maxInputFlow_online_shutdown_branch")
      for kind in ("linear", "integer")),
    # Coarse reserve providers — the same add_cstr (and the storage rows by the row rule), the reserve ramp room.
    "minFlow_reserve", "minFlow_reserve_arc", "minFlow_reserve_coarse", "minFlow_reserve_arc_coarse",
    "reserve_process_upward", "reserve_process_downward",
    "reserve_process_upward_coarse", "reserve_process_downward_coarse",
    *(f"connection_reserve_{ud}{sfx}{c}" for ud in ("up", "down")
      for sfx in ("", "_online_linear", "_online_integer", "_exact") for c in ("", "_coarse")),
    "reserve_storage_up_floor", "reserve_storage_down_headroom",
    "reserve_storage_up_floor_coarse", "reserve_storage_down_headroom_coarse",
    *(f"ramp_{side}_{dir_}_reserve_coarse" for side in ("sink", "source") for dir_ in ("up", "down")),
    # Coarse exact connections (add_cstr) and the row rule (add_row_rule_cstr writes f"{name}_coarse").
    "maxFlow_exact_forward_coarse", "maxFlow_exact_reverse_coarse", "dc_flow_eq", "dc_flow_eq_coarse",
    "capacityMargin", "capacityMargin_coarse", "inertia_constraint", "inertia_constraint_coarse",
    "non_sync_constraint", "non_sync_constraint_coarse", "maxInstant_flow_coarse", "minInstant_flow_coarse",
    *(f"process_constraint_{s}{c}" for s in ("equal", "less_than", "greater_than")
      for c in ("", "_coarse", "_period_total")),
    "non_anticipativity_storage_use", "non_anticipativity_storage_use_coarse",
    # The retirement of model-built capacity and the life extension (_retire_built, _extend: f"…_{axis}").
    *(f"{fam}_{axis}" for fam in ("maxDivest_cohort", "divestedBuilt", "non_anticipativity_divest_built",
                                  "maxExtend_cohort", "extendedCapacity", "non_anticipativity_extend")
      for axis in ("p", "n")),
    # Names passed as a variable from a loop table: the user constraints' invest-only period rows
    # (core._user_constraints._eq_user_constraints), the storage state profiles (core._storage_state._eq_state_profiles), the share rows of the
    # roll-end anchor / close (core._storage_state._eq_storage_roll_end).
    *(f"process_constraint_{s}_period" for s in ("equal", "less_than", "greater_than")),
    # The rows whose free side has a compliance fee (core._user_constraints._fee_row_split →
    # _priced_limits.family_with_fee), and their coarse rows (add_row_rule_cstr).
    *(f"process_constraint_{s}{lvl}_with_fee_{side}{c}" for s, side in (("less_than", "below"), ("greater_than", "above"))
      for lvl, c in (("", ""), ("", "_coarse"), ("_period", ""), ("_period_total", ""))),
    # The deviation rows of the profiles' compliance fees (core._profile_fees.add_constraints) and the coarse rows
    # of the flow ones (_coarse_flows.add_cstr).
    *(f"profile_flow_fee_{side}{soft}{c}" for side in ("above", "below") for soft in ("", "_soft")
      for c in ("", "_coarse")),
    *(f"profile_state_fee_{side}{soft}" for side in ("above", "below") for soft in ("", "_soft")),
    "profile_state_fixed", "profile_state_lower_limit", "profile_state_upper_limit",
    "storage_state_roll_anchor_share", "storage_state_roll_close_share",
]


@pytest.mark.parametrize("name", _DYNAMIC_CONSTRAINT_SAMPLES)
def test_dynamic_constraint_names_resolve(name: str) -> None:
    """Every dynamic (f-string) constraint family resolves via
    :func:`lookup_cstr` and :func:`resolve_cstr_rhs_type`.

    Behavioral complement to the literal-grep test above: actually
    instantiating and resolving the dynamic names is the only thing that
    catches a registry entry whose dispatch is broken (the ramp bug) or a
    new dynamic family with no entry at all.
    """
    from flextool.engine.autoscale._layer2_types import (
        lookup_cstr,
        resolve_cstr_rhs_type,
    )

    assert lookup_cstr(name) is not None  # raises KeyError if unresolved
    # The path Layer 2 actually calls; must not raise for these samples
    # (none carry the _p/_n suffix the group_capacity resolver requires).
    resolve_cstr_rhs_type(name)
