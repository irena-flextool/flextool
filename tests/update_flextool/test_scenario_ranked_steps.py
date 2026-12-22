"""Steps whose old meaning came from the scenario ranking keep it per scenario: v36 (``max/min_capacity_coefficient``
from ``flow_coefficient``), v38 (``node_type`` from ``has_balance`` / ``has_storage``), v50 (``new_stepduration`` from
the timeset to the solve), v56 (the solver settings folded into ``solver_arguments``; the floor of
``unit__node__profile.profile_method`` and ``is_enabled``), v58 (``flowGroup.flow_aggregator``), v65
(``capacity_margin_method``), v88 (``separate_dispatch`` → market design), v89 (``invest_forced``).

One database: the bundled v25 template migrated step by step; at 31 (v36's, v38's and v50's, the v3.23 stamp), 49
(v58's), 55 (v56's, the 4.0.0a2-a4 stamp), 56 (v65's), 84 (v88's, the 4.7.x stamp) and 88 (v89's, 4.8.0) the seeds of
``_scenario_seeds.py`` are added (each at a version before its step; ``lo`` overridden by ``hi``; scenarios S_over =
[lo, hi] and S_lo = [lo], no ``Base``), then it is migrated on to the current version.  A value is read per scenario
as FlexTool reads it: the highest-ranked alternative of the scenario with a row (the scenario's alternatives as the
database has them, with the floors the steps add), else the definition default.

Expected, by hand from the seeds and the old rules:

* v36 (before: ``coefficient`` u_cap → n_cap_out S_over 1, S_lo 2; n_cap_in → u_cap S_over 1, S_lo 0.5; the old
  formulas: output max = min = coefficient, input max = 1 / coefficient, min = coefficient; 1 = the defaults): at 38
  output max / min lo 2 / 2, hi 1 / 1 (the explicit 1.0 overrides lo in S_over); input max / min lo 2 / 0.5, hi 1 / 1.
  So S_over reads 1 / 1 on both, S_lo 2 / 2 and 2 / 0.5.
* v38 (before: S_over storage and balance → a storage node; S_lo storage alone → storage, with the warning): at 38
  ``node_type`` n_split lo storage, hi storage (S_over's winners are lo and hi: written in hi), the floor commodity.
  At the current version the ``storage`` n_split is active in lo and hi, inactive in the floor: active in both.
  n_unset (``has_balance`` yes [lo], null [hi]; before: S_over no balance (a winning null reads the default no),
  S_lo balance): lo balance, hi commodity.
* v50 (before: S_over runs ts_coarse (3 h) and ts_two_b (3 h), S_lo ts_fine (no step) and ts_two_a (2 h)):
  ``solve.new_stepduration`` s_step hi 3 (S_over's winners: period_timeset hi, step lo); s_two lo 2, hi 3.  So S_over
  reads 3 and 3, S_lo none and 2.  Nothing is printed (the step raised on s_two before).  s_unset (ts_unset 3 [lo],
  null [hi]; before: S_over no step, S_lo 3): lo 3, hi null.
* v56 (before: S_over solver_arguments [presolve=off] (lo), solver_options {parallel: on} (hi), highs_method simplex
  (lo); S_lo [presolve=off], simplex): ``solver_arguments`` s_solver lo {presolve: off, solver: simplex}, hi
  {presolve: off, parallel: on, solver: simplex}.  s_solver_unset (simplex [lo], ``solver_arguments`` null [hi]:
  both scenarios used simplex): lo and hi {solver: simplex}.  ``profile_method`` (u_prof, n_prof, p_prof) (before: S_over
  upper_limit, S_lo no method): hi upper_limit, the v56 floor none; (u_res, n_prof, p_prof) null [hi] (no method in
  both): hi none (a null would read the new default upper_limit), the floor none.  ``is_enabled`` (before: the u_prof provision
  active in hi (S_over), inactive elsewhere: the class was off by default; the u_res provision active in ``Base``,
  which no scenario has): u_prof hi yes, floor no; u_res Base yes, floor no; S_over: u_prof on, u_res off; S_lo: both
  off.  At the current version the same as entity alternatives (v87).
* v58 (before: the two flags, an absent one ``no``): g_flow_no S_over (no, no) → ``none``, S_lo (yes, no) →
  ``dispatch_plots_only``; g_flow_pair S_over (yes from lo, yes from hi) → ``both``, S_lo (yes, no) →
  ``dispatch_plots_only``.  Each is written in the higher of the two winning alternatives: rows hi ``none`` / lo
  ``dispatch_plots_only`` and hi ``both`` / lo ``dispatch_plots_only``.
* v65 (before: S_over ``no``, S_lo ``yes``): ``capacity_margin_method`` lo ``manual`` (``absolute`` since v80), hi
  ``none``: S_over none, S_lo absolute.
* v88 (before: S_over a rolling stochastic separate-dispatch solve, S_lo a single one): both are the market design
  of ``s_sd``: ``solve_mode`` ``market_design`` in lo (the method's alternative) and hi (S_over's ``solve_mode`` is
  there), ``market_stages`` [s_sd_uc, s_sd_dispatch] and the uc stage's ``fixes`` {online: fix_in_uc} in both; the
  stages copy hi's ``rolling_window`` (S_over's stages roll as the solve did) and get ``single_solve`` in lo (S_lo had
  no ``solve_mode``: a single solve; a stage without one would roll); the method row of ``s_sd`` is gone, the
  stages' is ``within_solve`` in lo.  "Results are the same" is printed.
* v89: ``invest_forced`` 5 [lo] with ``invest_max_period`` 3 [hi]: S_over would read min 5 and max 3, so nothing
  is moved (before, S_over read max 3 and no min, S_lo nothing); the notice names st_forced [lo], S_over and hi.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest
from spinedb_api import Array, Map, to_database

from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.common import add_value_list_manual
from flextool.update_flextool.initialize_database import initialize_database

from tests.update_flextool._rerun import TEMPLATES, already_applied_records, copy_db, url_of, version_of
from tests.update_flextool._scenario_seeds import HI, LO, SCENARIOS, add_scenario_seeds


#: ``{data version: the steps whose seeds are added there}``: v36's, v38's and v50's at the v3.23 stamp, v58's at
#: the v3.28 stamp, v56's at the 4.0.0a2-a4 stamp, v65's at the 4.0.0a5-b4 stamp, the 4.7.x stamp, the 4.8.0 stamp;
#: at 38, 57 and 64 nothing (the copy gives a step's result or its input as the step meets it).
SEEDED_AT = {31: [36, 38, 50], 38: [], 49: [58], 55: [56], 56: [65], 57: [], 64: [], 84: [88], 88: [89]}


def _migrate(path: Path, up_to: int | None = None) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(url_of(path), up_to=up_to, backup=False)
    return out.getvalue()


@pytest.fixture(scope="module")
def chain(tmp_path_factory) -> dict:
    """``{version: path}`` at each seeding version (after the seeds), ``"head"``: the migrated file, ``"printed"``:
    what the migration printed."""
    folder = tmp_path_factory.mktemp("scenario_ranked")
    path = folder / "db.sqlite"
    with contextlib.redirect_stdout(io.StringIO()):
        initialize_database(str(TEMPLATES / "flextool_template_v25.json"), str(path))
    out: dict = {}
    printed = []
    for version in SEEDED_AT:
        printed.append(_migrate(path, up_to=version))
        assert int(version_of(path)) == version
        assert add_scenario_seeds(path) == SEEDED_AT[version]
        out[version] = copy_db(path, folder / f"k{version}.sqlite")
    printed.append(_migrate(path))
    assert int(version_of(path)) == FLEXTOOL_DB_VERSION
    out["head"], out["printed"] = path, "".join(printed)
    return out


def _rows(path: Path, cls: str, name: str) -> dict:
    """``{(entity name, alternative): parsed value}`` of *cls*.*name*."""
    with open_database_mapping(url_of(path)) as db:
        if not db.get_item("parameter_definition", entity_class_name=cls, name=name):
            return {}
        return {("/".join(pv["entity_byname"]), pv["alternative_name"]): pv["parsed_value"]
                for pv in db.find_parameter_values(entity_class_name=cls, parameter_definition_name=name)}


def _ranking(path: Path, scenario: str) -> list[str]:
    """The alternatives of *scenario* in the database, lowest rank first (with the floors the steps add)."""
    with open_database_mapping(url_of(path)) as db:
        return [sa["alternative_name"] for sa in sorted(db.find_scenario_alternatives(scenario_name=scenario),
                                                        key=lambda sa: sa["rank"])]


def _read(path: Path, cls: str, entity: str, name: str, scenario: str):
    """What *scenario* reads for *entity*'s *name*: the highest-ranked alternative's row, else the default."""
    rows = {alt: v for (e, alt), v in _rows(path, cls, name).items() if e == entity}
    assert _ranking(path, scenario)[-len(SCENARIOS[scenario]):] == SCENARIOS[scenario]
    for alternative in reversed(_ranking(path, scenario)):
        if alternative in rows:
            return rows[alternative]
    with open_database_mapping(url_of(path)) as db:
        return db.get_item("parameter_definition", entity_class_name=cls, name=name)["parsed_value"]


def _active(path: Path, cls: str, byname: tuple, scenario: str) -> bool:
    """Whether *scenario* has the entity *byname* of *cls* on: its highest-ranked entity alternative, else the
    class's ``active_by_default``."""
    with open_database_mapping(url_of(path)) as db:
        rows = {ea["alternative_name"]: ea["active"] for ea in db.find_entity_alternatives(
            entity_class_name=cls, entity_byname=byname)}
        by_default = db.get_item("entity_class", name=cls)["active_by_default"]
    for alternative in reversed(_ranking(path, scenario)):
        if alternative in rows:
            return rows[alternative]
    return by_default


def _entity_rows(path: Path, cls: str, name: str, entity: str) -> dict:
    """``{alternative: parsed value}`` of *entity* (its names joined by ``/``)."""
    return {alt: v for (e, alt), v in _rows(path, cls, name).items() if e == entity}


def test_v36_an_explicit_one_keeps_the_default_capacity_coefficients(chain) -> None:
    flows = (("unit__outputNode", "u_cap/n_cap_out"), ("unit__inputNode", "u_cap/n_cap_in"))
    assert {(cls, s): _read(chain[31], cls, e, "coefficient", s) for cls, e in flows for s in SCENARIOS} == {
        ("unit__outputNode", "S_over"): 1.0, ("unit__outputNode", "S_lo"): 2.0,
        ("unit__inputNode", "S_over"): 1.0, ("unit__inputNode", "S_lo"): 0.5}
    k38 = chain[38]
    assert {(cls, name): _entity_rows(k38, cls, name, entity) for cls, entity in flows
            for name in ("max_capacity_coefficient", "min_capacity_coefficient")} == {
        ("unit__outputNode", "max_capacity_coefficient"): {LO: 2.0, HI: 1.0},
        ("unit__outputNode", "min_capacity_coefficient"): {LO: 2.0, HI: 1.0},
        ("unit__inputNode", "max_capacity_coefficient"): {LO: 2.0, HI: 1.0},
        ("unit__inputNode", "min_capacity_coefficient"): {LO: 0.5, HI: 1.0}}
    assert {(cls, s): (_read(k38, cls, e, "max_capacity_coefficient", s),
                       _read(k38, cls, e, "min_capacity_coefficient", s))
            for cls, e in flows for s in SCENARIOS} == {
        ("unit__outputNode", "S_over"): (1.0, 1.0), ("unit__outputNode", "S_lo"): (2.0, 2.0),
        ("unit__inputNode", "S_over"): (1.0, 1.0), ("unit__inputNode", "S_lo"): (2.0, 0.5)}


def test_v38_node_type_combines_the_flags_of_each_scenario(chain) -> None:
    assert {(n, s): (_read(chain[31], "node", n, "has_storage", s), _read(chain[31], "node", n, "has_balance", s))
            for n in ("n_split", "n_unset") for s in SCENARIOS} == {
        ("n_split", "S_over"): ("yes", "yes"), ("n_split", "S_lo"): ("yes", None),
        ("n_unset", "S_over"): (None, None), ("n_unset", "S_lo"): (None, "yes")}
    k38 = chain[38]
    floor = "default_node_type_from_migration"
    assert {n: _entity_rows(k38, "node", "node_type", n) for n in ("n_split", "n_unset")} == {
        "n_split": {LO: "storage", HI: "storage", floor: "commodity"},
        "n_unset": {LO: "balance", HI: "commodity", floor: "commodity"}}
    assert {(n, s): _read(k38, "node", n, "node_type", s) for n in ("n_split", "n_unset") for s in SCENARIOS} == {
        ("n_split", "S_over"): "storage", ("n_split", "S_lo"): "storage",
        ("n_unset", "S_over"): "commodity", ("n_unset", "S_lo"): "balance"}
    assert {s: _active(chain["head"], "storage", ("n_split",), s) for s in SCENARIOS} == {
        "S_over": True, "S_lo": True}
    assert "v38: has_balance and has_storage" not in chain["printed"]


def test_v50_each_scenario_keeps_the_step_of_its_timesets(chain) -> None:
    head = chain["head"]
    solves = ("s_step", "s_two", "s_unset")
    assert {solve: _entity_rows(head, "solve", "new_stepduration", solve) for solve in solves} == {
        "s_step": {HI: 3.0}, "s_two": {LO: 2.0, HI: 3.0}, "s_unset": {LO: 3.0, HI: None}}
    assert {(solve, s): _read(head, "solve", solve, "new_stepduration", s) for solve in solves for s in SCENARIOS} == {
        ("s_step", "S_over"): 3.0, ("s_step", "S_lo"): None, ("s_two", "S_over"): 3.0, ("s_two", "S_lo"): 2.0,
        ("s_unset", "S_over"): None, ("s_unset", "S_lo"): 3.0}
    assert "v50: new_stepduration" not in chain["printed"]


def test_v56_solver_settings_fold_per_scenario(chain) -> None:
    before = {s: tuple(_read(chain[55], "solve", "s_solver", name, s)
                       for name in ("solver_arguments", "solver_options", "highs_method")) for s in SCENARIOS}
    assert before == {"S_over": (Array(["presolve=off"]), Map(["parallel"], ["on"]), "simplex"),
                      "S_lo": (Array(["presolve=off"]), None, "simplex")}
    expected = {LO: {"presolve": "off", "solver": "simplex"},
                HI: {"presolve": "off", "parallel": "on", "solver": "simplex"}}
    for path in (chain[56], chain["head"]):
        assert {alt: dict(zip(v.indexes, v.values)) for alt, v in
                _entity_rows(path, "solve", "solver_arguments", "s_solver").items()} == expected
        assert {alt: dict(zip(v.indexes, v.values)) for alt, v in
                _entity_rows(path, "solve", "solver_arguments", "s_solver_unset").items()} == {
            LO: {"solver": "simplex"}, HI: {"solver": "simplex"}}


def test_v56_profile_method_and_reserve_floor_in_every_scenario(chain) -> None:
    floor = "former_defaults_from_v56_migration"
    profile = ("u_prof", "n_prof", "p_prof")
    provisions = {"u_prof": ("r_seed", "up", "u_prof", "n_prof"), "u_res": ("r_seed", "up", "u_res", "n_prof")}
    assert {s: _read(chain[55], "unit__node__profile", "u_prof/n_prof/p_prof", "profile_method", s)
            for s in SCENARIOS} == {"S_over": "upper_limit", "S_lo": None}
    assert {(u, s): _active(chain[55], "reserve__upDown__unit__node", byname, s)
            for u, byname in provisions.items() for s in SCENARIOS} == {
        ("u_prof", "S_over"): True, ("u_prof", "S_lo"): False, ("u_res", "S_over"): False, ("u_res", "S_lo"): False}
    k56, head = chain[56], chain["head"]
    assert {s: _ranking(k56, s)[0] for s in SCENARIOS} == {"S_over": floor, "S_lo": floor}
    assert {s: _read(chain[55], "unit__node__profile", "u_res/n_prof/p_prof", "profile_method", s)
            for s in SCENARIOS} == {"S_over": None, "S_lo": None}
    for path in (k56, head):
        assert _entity_rows(path, "unit__node__profile", "profile_method", "/".join(profile)) == {
            HI: "upper_limit", floor: "none"}
        assert _entity_rows(path, "unit__node__profile", "profile_method", "u_res/n_prof/p_prof") == {
            HI: "none", floor: "none"}
        assert {s: _read(path, "unit__node__profile", "/".join(profile), "profile_method", s)
                for s in SCENARIOS} == {"S_over": "upper_limit", "S_lo": "none"}
    assert {u: _entity_rows(k56, "reserve__upDown__unit__node", "is_enabled", "/".join(byname))
            for u, byname in provisions.items()} == {"u_prof": {HI: "yes", floor: "no"},
                                                    "u_res": {"Base": "yes", floor: "no"}}
    assert {(u, s): _active(head, "reserve__upDown__unit__node", byname, s)
            for u, byname in provisions.items() for s in SCENARIOS} == {
        ("u_prof", "S_over"): True, ("u_prof", "S_lo"): False, ("u_res", "S_over"): False, ("u_res", "S_lo"): False}


def test_v58_flow_aggregator_follows_the_ranking(chain) -> None:
    before = {(g, s): (_read(chain[57], "group", g, "flow_aggregator", s),
                       _read(chain[57], "group", g, "output_flowGroup_indicators", s))
              for g in ("g_flow_no", "g_flow_pair") for s in SCENARIOS}
    assert before == {("g_flow_no", "S_over"): ("no", None), ("g_flow_no", "S_lo"): ("yes", None),
                      ("g_flow_pair", "S_over"): ("yes", "yes"), ("g_flow_pair", "S_lo"): ("yes", None)}
    head = chain["head"]
    assert {k: v for k, v in _rows(head, "flowGroup", "flow_aggregator").items() if k[0].startswith("g_flow")} == {
        ("g_flow_no", HI): "none", ("g_flow_no", LO): "dispatch_plots_only",
        ("g_flow_pair", HI): "both", ("g_flow_pair", LO): "dispatch_plots_only"}
    assert {(g, s): _read(head, "flowGroup", g, "flow_aggregator", s)
            for g in ("g_flow_no", "g_flow_pair") for s in SCENARIOS} == {
        ("g_flow_no", "S_over"): "none", ("g_flow_no", "S_lo"): "dispatch_plots_only",
        ("g_flow_pair", "S_over"): "both", ("g_flow_pair", "S_lo"): "dispatch_plots_only"}
    assert "v58: flow_aggregator and output_flowGroup_indicators" not in chain["printed"]


def test_v65_an_explicit_no_keeps_the_margin_off(chain) -> None:
    assert {s: _read(chain[64], "group", "g_margin", "has_capacity_margin", s) for s in SCENARIOS} == {
        "S_over": "no", "S_lo": "yes"}
    head = chain["head"]
    assert {k: v for k, v in _rows(head, "group", "capacity_margin_method").items() if k[0] == "g_margin"} == {
        ("g_margin", LO): "absolute", ("g_margin", HI): "none"}
    assert {s: _read(head, "group", "g_margin", "capacity_margin_method", s) for s in SCENARIOS} == {
        "S_over": "none", "S_lo": "absolute"}


def test_v88_market_design_in_every_scenario_of_separate_dispatch(chain) -> None:
    assert {s: (_read(chain[84], "solve", "s_sd", "solve_mode", s),
                _read(chain[84], "solve", "s_sd", "dispatch_realization_method", s)) for s in SCENARIOS} == {
        "S_over": ("rolling_window", "separate_dispatch"), "S_lo": ("single_solve", "separate_dispatch")}
    head = chain["head"]
    stages = Array(["s_sd_uc", "s_sd_dispatch"])
    fixes = Map(["online"], ["fix_in_uc"], index_name="decision_type")

    def own(name: str, solve: str) -> dict:
        return {alt: v for (e, alt), v in _rows(head, "solve", name).items() if e == solve}

    assert own("solve_mode", "s_sd") == {LO: "market_design", HI: "market_design"}
    assert own("market_stages", "s_sd") == {LO: stages, HI: stages}
    assert own("fixes", "s_sd_uc") == {LO: fixes, HI: fixes}
    assert own("dispatch_realization_method", "s_sd") == {}
    for stage in ("s_sd_uc", "s_sd_dispatch"):
        assert own("solve_mode", stage) == {LO: "single_solve", HI: "rolling_window"}
        assert own("dispatch_realization_method", stage) == {LO: "within_solve"}
    assert {s: (_read(head, "solve", "s_sd", "solve_mode", s), _read(head, "solve", "s_sd_uc", "solve_mode", s),
                _read(head, "solve", "s_sd_dispatch", "solve_mode", s)) for s in SCENARIOS} == {
        "S_over": ("market_design", "rolling_window", "rolling_window"),
        "S_lo": ("market_design", "single_solve", "single_solve")}
    line = next(x for x in chain["printed"].splitlines() if x.startswith("v88: solve s_sd "))
    assert line.endswith("(the realization). Results are the same.")


def test_v89_a_forced_value_under_a_higher_limit_is_not_moved(chain) -> None:
    head = chain["head"]
    assert {k: v for k, v in _rows(head, "storage", "invest_max_period").items() if k[0] == "st_forced"} == {
        ("st_forced", HI): 3.0}
    assert not any(k[0] == "st_forced" for k in _rows(head, "storage", "invest_min_period"))
    assert "  storage st_forced [lo]: scenario S_over takes invest_max_period from hi\n" in chain["printed"]


def test_v38_rerun_keeps_the_node_type_an_earlier_run_wrote(chain, tmp_path) -> None:
    """A kill inside v38's removals (they commit in batches) can leave the node_type rows written and has_storage
    removed while has_balance is still there: the rerun must not read n_split as a balance node.  Made by hand from
    the seed at 37: v38's list members, node_type storage in lo and hi, commodity in the floor, the has_storage values gone."""
    path = copy_db(chain[31], tmp_path / "db.sqlite")
    _migrate(path, up_to=37)
    floor = "default_node_type_from_migration"
    with open_database_mapping(url_of(path)) as db:
        add_value_list_manual(db, [["node_type", "commodity"], ["node_type", "balance"], ["node_type", "storage"]])
        db.add_alternative(name=floor)
        for alternative, value in ((LO, "storage"), (HI, "storage"), (floor, "commodity")):
            val, typ = to_database(value)
            db.add_parameter_value(entity_class_name="node", entity_byname=("n_split",),
                                   parameter_definition_name="node_type", alternative_name=alternative,
                                   value=val, type=typ)
        db.remove_items("parameter_value", *[pv["id"] for pv in db.find_parameter_values(
            entity_class_name="node", parameter_definition_name="has_storage")])
        db.commit_session("an interrupted v38")
    with already_applied_records() as records:
        _migrate(path, up_to=38)
    assert "node n_split has its node_type" in " ".join(records)
    assert _entity_rows(path, "node", "node_type", "n_split") == {LO: "storage", HI: "storage", floor: "commodity"}
