"""Steps whose old meaning came from the scenario ranking keep it per scenario: v58 (``flowGroup.flow_aggregator``),
v65 (``capacity_margin_method``), v88 (``separate_dispatch`` → market design), v89 (``invest_forced``).

One database: the bundled v25 template migrated step by step; at 57 (v58's and v65's), 84 (v88's, the 4.7.x stamp)
and 88 (v89's, 4.8.0) the seeds of ``_scenario_seeds.py`` are added (each at a version before its step; ``lo`` overridden by ``hi``;
scenarios S_over = [lo, hi] and S_lo = [lo], no ``Base``), then it is migrated on to the current version.  A value is
read per scenario as FlexTool reads it: the highest-ranked alternative of the scenario with a row, else the
definition default.

Expected, by hand from the seeds and the old rules:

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
from spinedb_api import Array, Map

from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.initialize_database import initialize_database

from tests.update_flextool._rerun import TEMPLATES, copy_db, url_of, version_of
from tests.update_flextool._scenario_seeds import HI, LO, SCENARIOS, add_scenario_seeds


#: ``{data version: the steps whose seeds are added there}``: v58's and v65's (both valid at 57), the 4.7.x stamp,
#: the 4.8.0 stamp; at 64 nothing (the copy gives v65's input as the step meets it).
SEEDED_AT = {57: [58, 65], 64: [], 84: [88], 88: [89]}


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


def _read(path: Path, cls: str, entity: str, name: str, scenario: str):
    """What *scenario* reads for *entity*'s *name*: the highest-ranked alternative's row, else the default."""
    rows = {alt: v for (e, alt), v in _rows(path, cls, name).items() if e == entity}
    for alternative in reversed(SCENARIOS[scenario]):
        if alternative in rows:
            return rows[alternative]
    with open_database_mapping(url_of(path)) as db:
        return db.get_item("parameter_definition", entity_class_name=cls, name=name)["parsed_value"]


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
