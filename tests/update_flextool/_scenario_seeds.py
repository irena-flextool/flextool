"""Seeds for the migration steps that rewrite stored values: values that the step moves, renames or converts, and for
the steps whose old meaning came from the scenario ranking a value in a lower alternative overridden by one in a higher
alternative.  They are read by a scenario with both alternatives and a scenario with the lower one only (no ``Base`` in
either).  Each seed is valid at the data versions of its window (the step's prior versions that a release
shipped or that a migration passes); :func:`add_scenario_seeds` adds those whose window holds the database's version.
Used by ``test_scenario_ranked_steps.py`` (the expected values, derived by hand, are there) and by
``tools/migration_sweep.py`` (its seed data)."""
from __future__ import annotations

from pathlib import Path

from spinedb_api import Array, Map, from_database, to_database

from flextool.update_flextool.db_handle import open_database_mapping

from tests.update_flextool._rerun import url_of

#: The overridden alternative and the overriding one.
LO, HI = "lo", "hi"
#: ``{scenario: [alternative, ...]}`` lowest rank first.
SCENARIOS = {"S_over": [LO, HI], "S_lo": [LO]}


def _value(db, cls: str, byname: tuple, name: str, alternative: str, parsed) -> None:
    val, typ = to_database(parsed)
    db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                           alternative_name=alternative, value=val, type=typ)


def _entity(db, cls: str, *names: str) -> None:
    if len(names) == 1:
        db.add_entity(entity_class_name=cls, name=names[0])
    else:
        db.add_entity(entity_class_name=cls, element_name_list=names)


def _version(db) -> int:
    stamp = db.get_item("parameter_definition", entity_class_name="model", name="version")
    return int(from_database(stamp["default_value"], stamp["default_type"]))


def seed_v25(db) -> None:
    """A timeset under its name before version 25 (version 24): timeblockSet ``ts_old`` on timeline ``tl_old``,
    ``block_duration`` {t0001: 24} [lo]."""
    _entity(db, "timeblockSet", "ts_old")
    _entity(db, "timeline", "tl_old")
    _entity(db, "timeblockSet__timeline", "ts_old", "tl_old")
    _value(db, "timeblockSet", ("ts_old",), "block_duration", LO, Map(["t0001"], [24.0], index_name="timestep"))


def seed_v28(db) -> None:
    """Rates and offsets under their names before version 28 (version 24-27): model ``m_rate`` ``discount_rate`` 0.03
    [lo], ``discount_offset_investment`` 0.75 [lo], 0.5 [hi], ``discount_offset_operations`` 0.25 [lo]; unit
    ``u_rate`` ``interest_rate`` 0.08 [lo], 0.06 [hi]."""
    _entity(db, "model", "m_rate")
    _value(db, "model", ("m_rate",), "discount_rate", LO, 0.03)
    _value(db, "model", ("m_rate",), "discount_offset_investment", LO, 0.75)
    _value(db, "model", ("m_rate",), "discount_offset_investment", HI, 0.5)
    _value(db, "model", ("m_rate",), "discount_offset_operations", LO, 0.25)
    _entity(db, "unit", "u_rate")
    _value(db, "unit", ("u_rate",), "interest_rate", LO, 0.08)
    _value(db, "unit", ("u_rate",), "interest_rate", HI, 0.06)


def seed_v36(db) -> None:
    """Unit flows (version 25-35; ``coefficient`` before 35): ``u_cap`` → ``n_cap_out`` 2.0 [lo], 1.0 [hi];
    ``n_cap_in`` → ``u_cap`` 0.5 [lo], 1.0 [hi]; ``u_half`` → ``n_cap_out`` 0.5 [lo]."""
    name = "coefficient" if _version(db) < 35 else "flow_coefficient"
    _entity(db, "unit", "u_cap")
    for node in ("n_cap_in", "n_cap_out"):
        _entity(db, "node", node)
    _entity(db, "unit__outputNode", "u_cap", "n_cap_out")
    _entity(db, "unit__inputNode", "u_cap", "n_cap_in")
    for cls, byname, lower in (("unit__outputNode", ("u_cap", "n_cap_out"), 2.0),
                               ("unit__inputNode", ("u_cap", "n_cap_in"), 0.5)):
        _value(db, cls, byname, name, LO, lower)
        _value(db, cls, byname, name, HI, 1.0)
    _entity(db, "unit", "u_half")
    _entity(db, "unit__outputNode", "u_half", "n_cap_out")
    _value(db, "unit__outputNode", ("u_half", "n_cap_out"), name, LO, 0.5)


def seed_v38(db) -> None:
    """Nodes (version 25-37), active in [lo]: ``n_split`` ``has_storage`` yes [lo], ``has_balance`` yes [hi];
    ``n_unset`` ``has_balance`` yes [lo], null [hi]."""
    for node in ("n_split", "n_unset"):
        _entity(db, "node", node)
        db.add_entity_alternative(entity_class_name="node", entity_byname=(node,), alternative_name=LO, active=True)
    _value(db, "node", ("n_split",), "has_storage", LO, "yes")
    _value(db, "node", ("n_split",), "has_balance", HI, "yes")
    _value(db, "node", ("n_unset",), "has_balance", LO, "yes")
    _value(db, "node", ("n_unset",), "has_balance", HI, None)


def seed_v41(db) -> None:
    """A storage node (version 25-37; ``has_storage`` and ``has_balance`` yes [lo]) with its end state under the
    misspelt name: ``n_end`` ``storate_state_end`` 0.4 [lo], 0.6 [hi], and ``storage_state_end`` 0.9 [hi]."""
    _entity(db, "node", "n_end")
    db.add_entity_alternative(entity_class_name="node", entity_byname=("n_end",), alternative_name=LO, active=True)
    for name in ("has_storage", "has_balance"):
        _value(db, "node", ("n_end",), name, LO, "yes")
    _value(db, "node", ("n_end",), "storate_state_end", LO, 0.4)
    _value(db, "node", ("n_end",), "storate_state_end", HI, 0.6)
    _value(db, "node", ("n_end",), "storage_state_end", HI, 0.9)


def seed_v42(db) -> None:
    """Groups with output flags (version 25-41, where ``yes`` is their only member): ``g_out_nodes`` (a node)
    ``output_results`` [lo] and ``output_node_flows`` [hi]; ``g_out_flows`` (a unit flow) ``output_results`` [lo] and
    ``output_aggregate_flows`` [hi]."""
    _entity(db, "unit", "u_flag")
    _entity(db, "node", "n_flag")
    for group in ("g_out_nodes", "g_out_flows"):
        _entity(db, "group", group)
        _value(db, "group", (group,), "output_results", LO, "yes")
    _entity(db, "group__node", "g_out_nodes", "n_flag")
    _entity(db, "group__unit__node", "g_out_flows", "u_flag", "n_flag")
    _value(db, "group", ("g_out_nodes",), "output_node_flows", HI, "yes")
    _value(db, "group", ("g_out_flows",), "output_aggregate_flows", HI, "yes")


def seed_v50(db) -> None:
    """Solves that switch timesets per alternative (version 25-49): ``s_step`` ``period_timeset`` {p1: ts_fine} [lo],
    {p1: ts_coarse} [hi], ``ts_coarse`` ``new_stepduration`` 3 [lo]; ``s_two`` {p1: ts_two_a} [lo], {p1: ts_two_b}
    [hi], ``ts_two_a`` 2 [lo] and ``ts_two_b`` 3 [lo] (two coarse timesets of one solve); ``s_unset`` {p1: ts_unset}
    [lo], ``ts_unset`` 3 [lo], null [hi]."""
    for timeset in ("ts_fine", "ts_coarse", "ts_two_a", "ts_two_b", "ts_unset"):
        _entity(db, "timeset", timeset)
    _entity(db, "solve", "s_unset")
    _value(db, "solve", ("s_unset",), "period_timeset", LO, Map(["p1"], ["ts_unset"], index_name="period"))
    _value(db, "timeset", ("ts_unset",), "new_stepduration", LO, 3.0)
    _value(db, "timeset", ("ts_unset",), "new_stepduration", HI, None)
    for solve, (lower, higher) in (("s_step", ("ts_fine", "ts_coarse")), ("s_two", ("ts_two_a", "ts_two_b"))):
        _entity(db, "solve", solve)
        _value(db, "solve", (solve,), "period_timeset", LO, Map(["p1"], [lower], index_name="period"))
        _value(db, "solve", (solve,), "period_timeset", HI, Map(["p1"], [higher], index_name="period"))
    for timeset, step in (("ts_coarse", 3.0), ("ts_two_a", 2.0), ("ts_two_b", 3.0)):
        _value(db, "timeset", (timeset,), "new_stepduration", LO, step)


def seed_v55(db) -> None:
    """Storage nodes (version 38-51: the examples shipped at 52 have other members) with the names of
    ``storage_binding_method`` before version 55: ``n_bind`` bind_within_timeset [lo], bind_using_blended_weights
    [hi]; ``n_bind_model`` bind_within_model [lo]."""
    for node in ("n_bind", "n_bind_model"):
        _entity(db, "node", node)
        db.add_entity_alternative(entity_class_name="node", entity_byname=(node,), alternative_name=LO, active=True)
        _value(db, "node", (node,), "node_type", LO, "storage")
    _value(db, "node", ("n_bind",), "storage_binding_method", LO, "bind_within_timeset")
    _value(db, "node", ("n_bind",), "storage_binding_method", HI, "bind_using_blended_weights")
    _value(db, "node", ("n_bind_model",), "storage_binding_method", LO, "bind_within_model")


def seed_v56(db) -> None:
    """Version 52-55 (``solver_options`` from 52): solve ``s_solver`` ``highs_method`` simplex and
    ``solver_arguments`` [presolve=off] in [lo], ``solver_options`` {parallel: on} in [hi]; ``unit__node__profile``
    (u_prof, n_prof, p_prof) ``profile_method`` upper_limit [hi], (u_res, n_prof, p_prof) null [hi]; solve
    ``s_solver_unset`` ``highs_method`` simplex [lo], ``solver_arguments`` null [hi]; reserve provisions (r_seed, up, u_prof, n_prof)
    active in [hi] and (r_seed, up, u_res, n_prof) active in ``Base``, which no scenario has (made when missing);
    group ``g_co2`` ``co2_method`` price [lo], no_method [hi]."""
    _entity(db, "group", "g_co2")
    _value(db, "group", ("g_co2",), "co2_method", LO, "price")
    _value(db, "group", ("g_co2",), "co2_method", HI, "no_method")
    _entity(db, "solve", "s_solver")
    _value(db, "solve", ("s_solver",), "highs_method", LO, "simplex")
    _value(db, "solve", ("s_solver",), "solver_arguments", LO, Array(["presolve=off"]))
    _value(db, "solve", ("s_solver",), "solver_options", HI, Map(["parallel"], ["on"]))
    for cls, name in (("unit", "u_prof"), ("unit", "u_res"), ("node", "n_prof"), ("profile", "p_prof"),
                      ("reserve", "r_seed")):
        _entity(db, cls, name)
    if not db.get_item("entity", entity_class_name="upDown", name="up"):
        _entity(db, "upDown", "up")
    _entity(db, "unit__node__profile", "u_prof", "n_prof", "p_prof")
    _value(db, "unit__node__profile", ("u_prof", "n_prof", "p_prof"), "profile_method", HI, "upper_limit")
    _entity(db, "unit__node__profile", "u_res", "n_prof", "p_prof")
    _value(db, "unit__node__profile", ("u_res", "n_prof", "p_prof"), "profile_method", HI, None)
    _entity(db, "solve", "s_solver_unset")
    _value(db, "solve", ("s_solver_unset",), "highs_method", LO, "simplex")
    _value(db, "solve", ("s_solver_unset",), "solver_arguments", HI, None)
    if not db.get_item("alternative", name="Base"):
        db.add_alternative(name="Base")
    for unit, alternative in (("u_prof", HI), ("u_res", "Base")):
        byname = ("r_seed", "up", unit, "n_prof")
        _entity(db, "reserve__upDown__unit__node", *byname)
        db.add_entity_alternative(entity_class_name="reserve__upDown__unit__node", entity_byname=byname,
                                  alternative_name=alternative, active=True)


def seed_v58(db) -> None:
    """Groups with flow membership (version 42-57): ``g_flow_no`` ``flow_aggregator`` yes [lo], no [hi];
    ``g_flow_pair`` ``flow_aggregator`` yes [lo], ``output_flowGroup_indicators`` yes [hi], ``max_instant_flow`` 100
    [lo], 80 [hi]."""
    _entity(db, "unit", "u_flow")
    _entity(db, "node", "n_flow")
    for group in ("g_flow_no", "g_flow_pair"):
        _entity(db, "group", group)
        _entity(db, "group__unit__node", group, "u_flow", "n_flow")
    _value(db, "group", ("g_flow_no",), "flow_aggregator", LO, "yes")
    _value(db, "group", ("g_flow_no",), "flow_aggregator", HI, "no")
    _value(db, "group", ("g_flow_pair",), "flow_aggregator", LO, "yes")
    _value(db, "group", ("g_flow_pair",), "output_flowGroup_indicators", HI, "yes")
    _value(db, "group", ("g_flow_pair",), "max_instant_flow", LO, 100.0)
    _value(db, "group", ("g_flow_pair",), "max_instant_flow", HI, 80.0)


def seed_v62(db) -> None:
    """A decomposed solve (version 60-61): ``s_regions`` ``decomposition`` lagrangian [lo], none [hi]; group
    ``g_region`` ``decomposition_method`` lagrangian_region [lo]."""
    _entity(db, "solve", "s_regions")
    _value(db, "solve", ("s_regions",), "decomposition", LO, "lagrangian")
    _value(db, "solve", ("s_regions",), "decomposition", HI, "none")
    _entity(db, "group", "g_region")
    _value(db, "group", ("g_region",), "decomposition_method", LO, "lagrangian_region")


def seed_v65(db) -> None:
    """A group (version 56-64, where ``no`` is a member): ``g_margin`` ``has_capacity_margin`` yes [lo], no [hi],
    ``capacity_margin`` 50 [lo]."""
    _entity(db, "group", "g_margin")
    _value(db, "group", ("g_margin",), "capacity_margin", LO, 50.0)
    _value(db, "group", ("g_margin",), "has_capacity_margin", LO, "yes")
    _value(db, "group", ("g_margin",), "has_capacity_margin", HI, "no")


def seed_v66(db) -> None:
    """A node with an investment margin (version 65): ``n_margin`` ``energy_margin`` 1.1 [lo], 1.25 [hi]."""
    _entity(db, "node", "n_margin")
    _value(db, "node", ("n_margin",), "energy_margin", LO, 1.1)
    _value(db, "node", ("n_margin",), "energy_margin", HI, 1.25)


def seed_v75(db) -> None:
    """A solve with shared periods (version 73-74): ``s_shared`` ``non_anticipativity_periods`` [p1] [lo] and
    ``non_anticipativity_invest_periods`` [p1, p2] [hi]."""
    _entity(db, "solve", "s_shared")
    _value(db, "solve", ("s_shared",), "non_anticipativity_periods", LO, Array(["p1"]))
    _value(db, "solve", ("s_shared",), "non_anticipativity_invest_periods", HI, Array(["p1", "p2"]))


def seed_v77(db) -> None:
    """A group (version 25-76): ``g_invest`` ``invest_method`` invest_total [lo], not_allowed [hi]."""
    _entity(db, "group", "g_invest")
    _value(db, "group", ("g_invest",), "invest_method", LO, "invest_total")
    _value(db, "group", ("g_invest",), "invest_method", HI, "not_allowed")


def seed_v81(db) -> None:
    """A unit with a lifetime (version 34-80, where ``no_investment`` is a member): ``u_life`` ``lifetime`` {p1: 20,
    p2: 25} [lo], 30 [hi], ``salvage_value`` 50 [lo], {p1: 40, p2: 45} [hi], ``lifetime_method`` no_investment [lo]."""
    _entity(db, "unit", "u_life")
    _value(db, "unit", ("u_life",), "lifetime", LO, Map(["p1", "p2"], [20.0, 25.0], index_name="period"))
    _value(db, "unit", ("u_life",), "lifetime", HI, 30.0)
    _value(db, "unit", ("u_life",), "salvage_value", LO, 50.0)
    _value(db, "unit", ("u_life",), "salvage_value", HI, Map(["p1", "p2"], [40.0, 45.0], index_name="period"))
    _value(db, "unit", ("u_life",), "lifetime_method", LO, "no_investment")


def seed_v83(db) -> None:
    """A unit with start-ups and minimum times (version 25-82), active in [lo]: ``u_start`` ``startup_method`` binary
    [lo], linear [hi], ``min_uptime`` 2 and ``min_downtime`` 3 [lo], without a ``minimum_time_method``."""
    _entity(db, "unit", "u_start")
    db.add_entity_alternative(entity_class_name="unit", entity_byname=("u_start",), alternative_name=LO, active=True)
    _value(db, "unit", ("u_start",), "startup_method", LO, "binary")
    _value(db, "unit", ("u_start",), "startup_method", HI, "linear")
    _value(db, "unit", ("u_start",), "min_uptime", LO, 2.0)
    _value(db, "unit", ("u_start",), "min_downtime", LO, 3.0)


def _branches() -> Map:
    """period p1 → branches ``f1`` (a forecast) and ``real`` (``realized: yes``) → analysis_time t01 → weight."""
    rows = (("f1", "no", 1.0), ("real", "yes", 0.0))
    return Map(["p1"], [Map([b for b, _r, _w in rows],
                            [Map(["t01"], [Map([r], [w], index_name="realized")], index_name="analysis_time")
                             for _b, r, w in rows], index_name="branch")], index_name="period")


def seed_v84(db) -> None:
    """A stochastic investment solve (version 71-83): ``s_recourse`` with ``solve_mode`` single_solve,
    ``invest_periods`` [p1] and ``stochastic_branches`` [lo], ``stochastic_invest_method`` recourse [lo], none [hi]."""
    _entity(db, "solve", "s_recourse")
    _value(db, "solve", ("s_recourse",), "solve_mode", LO, "single_solve")
    _value(db, "solve", ("s_recourse",), "invest_periods", LO, Array(["p1"]))
    _value(db, "solve", ("s_recourse",), "stochastic_branches", LO, _branches())
    _value(db, "solve", ("s_recourse",), "stochastic_invest_method", LO, "recourse")
    _value(db, "solve", ("s_recourse",), "stochastic_invest_method", HI, "none")


def seed_v88(db) -> None:
    """A stochastic ``separate_dispatch`` solve (version 84-87): ``s_sd`` with ``period_timeset``,
    ``realized_periods``, ``stochastic_branches`` and the method in [lo]; ``solve_mode`` rolling_window with its jump
    and horizon in [hi]."""
    _entity(db, "solve", "s_sd")
    _value(db, "solve", ("s_sd",), "period_timeset", LO, Map(["p1"], ["ts"], index_name="period"))
    _value(db, "solve", ("s_sd",), "realized_periods", LO, Array(["p1"]))
    _value(db, "solve", ("s_sd",), "stochastic_branches", LO, _branches())
    _value(db, "solve", ("s_sd",), "dispatch_realization_method", LO, "separate_dispatch")
    _value(db, "solve", ("s_sd",), "solve_mode", HI, "rolling_window")
    _value(db, "solve", ("s_sd",), "rolling_solve_jump", HI, 24.0)
    _value(db, "solve", ("s_sd",), "rolling_solve_horizon", HI, 48.0)


def seed_v89(db) -> None:
    """A storage (version 88): ``st_forced`` ``invest_forced`` 5 [lo], ``invest_max_period`` 3 [hi]."""
    _entity(db, "storage", "st_forced")
    _value(db, "storage", ("st_forced",), "invest_forced", LO, 5.0)
    _value(db, "storage", ("st_forced",), "invest_max_period", HI, 3.0)


#: ``{step: (first data version, last data version, seed, (class, entity) the seed adds)}``: the versions at which
#: the seed is valid input; the entity tells that it is there.
STEP_SEEDS = {
    25: (24, 24, seed_v25, ("timeblockSet", "ts_old")),
    28: (24, 27, seed_v28, ("model", "m_rate")),
    36: (25, 35, seed_v36, ("unit", "u_cap")),
    38: (25, 37, seed_v38, ("node", "n_split")),
    41: (25, 37, seed_v41, ("node", "n_end")),
    42: (25, 41, seed_v42, ("group", "g_out_nodes")),
    50: (25, 49, seed_v50, ("solve", "s_step")),
    55: (38, 51, seed_v55, ("node", "n_bind")),
    56: (52, 55, seed_v56, ("solve", "s_solver")),
    58: (42, 57, seed_v58, ("group", "g_flow_no")),
    62: (60, 61, seed_v62, ("solve", "s_regions")),
    65: (56, 64, seed_v65, ("group", "g_margin")),
    66: (65, 65, seed_v66, ("node", "n_margin")),
    75: (73, 74, seed_v75, ("solve", "s_shared")),
    77: (25, 76, seed_v77, ("group", "g_invest")),
    81: (34, 80, seed_v81, ("unit", "u_life")),
    83: (25, 82, seed_v83, ("unit", "u_start")),
    84: (71, 83, seed_v84, ("solve", "s_recourse")),
    88: (84, 87, seed_v88, ("solve", "s_sd")),
    89: (88, 88, seed_v89, ("storage", "st_forced")),
}


def add_scenario_seeds(path: Path) -> list[int]:
    """Add to the database file *path* the seeds of :data:`STEP_SEEDS` whose window holds its data version and that it
    does not have yet, with the alternatives and scenarios of :data:`SCENARIOS` (added once); returns their steps."""
    with open_database_mapping(url_of(path)) as db:
        stamp = db.get_item("parameter_definition", entity_class_name="model", name="version")
        if not stamp or stamp["default_value"] is None:
            return []  # no data version (the oldest templates): no seed applies
        version = int(from_database(stamp["default_value"], stamp["default_type"]))
        steps = [step for step, (first, last, _seed, (cls, name)) in STEP_SEEDS.items()
                 if first <= version <= last and not db.get_item("entity", entity_class_name=cls, name=name)]
        if not steps:
            return steps
        for alternative in (LO, HI):
            if not db.get_item("alternative", name=alternative):
                db.add_alternative(name=alternative)
        for scenario, alternatives in SCENARIOS.items():
            if not db.get_item("scenario", name=scenario):
                db.add_scenario(name=scenario)
                for rank, alternative in enumerate(alternatives, start=1):
                    db.add_scenario_alternative(scenario_name=scenario, alternative_name=alternative, rank=rank)
        for step in steps:
            STEP_SEEDS[step][2](db)
        db.commit_session(f"scenario seeds of steps {steps}")
    return steps
