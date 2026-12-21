"""Seeds for the migration steps whose old meaning came from the scenario ranking: a value in a lower alternative
overridden by one in a higher alternative, read by a scenario with both and a scenario with the lower one only (no
``Base`` in either).  Each seed is valid at the data versions of its window (the step's prior versions that a release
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


def seed_v58(db) -> None:
    """Groups with flow membership (version 42-57): ``g_flow_no`` ``flow_aggregator`` yes [lo], no [hi];
    ``g_flow_pair`` ``flow_aggregator`` yes [lo], ``output_flowGroup_indicators`` yes [hi]."""
    _entity(db, "unit", "u_flow")
    _entity(db, "node", "n_flow")
    for group in ("g_flow_no", "g_flow_pair"):
        _entity(db, "group", group)
        _entity(db, "group__unit__node", group, "u_flow", "n_flow")
    _value(db, "group", ("g_flow_no",), "flow_aggregator", LO, "yes")
    _value(db, "group", ("g_flow_no",), "flow_aggregator", HI, "no")
    _value(db, "group", ("g_flow_pair",), "flow_aggregator", LO, "yes")
    _value(db, "group", ("g_flow_pair",), "output_flowGroup_indicators", HI, "yes")


def seed_v65(db) -> None:
    """A group (version 56-64, where ``no`` is a member): ``g_margin`` ``has_capacity_margin`` yes [lo], no [hi]."""
    _entity(db, "group", "g_margin")
    _value(db, "group", ("g_margin",), "has_capacity_margin", LO, "yes")
    _value(db, "group", ("g_margin",), "has_capacity_margin", HI, "no")


def _branches() -> Map:
    """period p1 → branches ``f1`` (a forecast) and ``real`` (``realized: yes``) → analysis_time t01 → weight."""
    rows = (("f1", "no", 1.0), ("real", "yes", 0.0))
    return Map(["p1"], [Map([b for b, _r, _w in rows],
                            [Map(["t01"], [Map([r], [w], index_name="realized")], index_name="analysis_time")
                             for _b, r, w in rows], index_name="branch")], index_name="period")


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
    58: (42, 57, seed_v58, ("group", "g_flow_no")),
    65: (56, 64, seed_v65, ("group", "g_margin")),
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
