"""The upgrade to data version 85 keeps a value that only cancels the one of a lower alternative.

A null, or an empty Map (what the Excel import writes for a cell marked empty), in a higher alternative means "no value
here"; FlexTool 4.7 (data version 84) read a scenario with it as if nobody had given the parameter.  It also ignored a
``virtual_unitsize`` of 0 or less, which still hides the one of a lower alternative.  A null for a period of a period
map was 0 in that period.

The model, built at 84: two one-hour steps, scenarios ``S_lo`` = [lo] and ``S`` = [lo, hi], and storage nodes with
``bind_within_solve``, inflow +10 MWh in t01 and -10 MWh in t02 and penalties of 1000 CUR/MWh.  Two steps stand for the
year, 4380 h each: a MWh of spill or unserved energy costs 1000 × 4380 = 4.38 M CUR.  By hand:

* a storage of 100 MWh (``lo`` in every case: 100 without a unit size, or 2 units of 50) moves the 10 MWh: cost 0;
* no storage: 10 spilled + 10 unserved = 20 MWh, 87.6 M CUR;
* a storage of 2 MWh: 8 + 8 = 16 MWh, 70.08 M CUR.  That is ``S`` where ``hi`` cancels the unit size of 50: without a
  unit size the ``existing`` 2 is 2 MWh.

FlexTool 4.7.3 gives these costs on the database at 84.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest
from spinedb_api import Array, Map, to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.v85 import given_existing, given_unit_sizes, v85_sizes

from tests.engine._unit_db import utf8
from tests.update_flextool._rerun import migrate, url_of

CUR_PER_MWH = 1000.0 * 4380.0
NO_STORAGE, TWO_MWH = 87.6e6, 70.08e6


def _empty() -> Map:
    return Map([], [], index_type=str, index_name="period")


def _period(*values) -> Map:
    return Map([f"p{i}" for i, _v in enumerate(values, start=1)], list(values), index_name="period")


#: ``{node: ([(parameter, alternative, value), ...], cost of S)}``.
_CAPACITY = [("existing", "lo", 100.0)]
_COUNT = [("existing", "lo", 2.0), ("virtual_unitsize", "lo", 50.0)]
NULLS = {
    "zero": ([*_CAPACITY, ("existing", "hi", 0.0)], NO_STORAGE),  # the control: not a cancelled value
    "null": ([*_CAPACITY, ("existing", "hi", None)], NO_STORAGE),
    "null_period": ([*_CAPACITY, ("existing", "hi", _period(None))], NO_STORAGE),
    "null_count": ([*_COUNT, ("existing", "hi", None)], NO_STORAGE),
    "null_unit_size": ([*_COUNT, ("virtual_unitsize", "hi", None)], TWO_MWH),
    "zero_unit_size": ([*_COUNT, ("virtual_unitsize", "hi", 0.0)], TWO_MWH),
}
#: Without a unit size and with one, the upgrade read the Map in two places; either stopped it.
EMPTY = {"empty": ([*_CAPACITY, ("existing", "hi", _empty())], NO_STORAGE)}
EMPTY_COUNT = {"empty_count": ([*_COUNT, ("existing", "hi", _empty())], NO_STORAGE)}


def _database(folder: Path, v84_schema_db_url: str, nodes: dict) -> Path:
    path = folder / "db.sqlite"
    shutil.copy(v84_schema_db_url.removeprefix("sqlite:///"), path)
    values = [
        ("timeline", "tl", "timestep_duration", "lo", Map(["t01", "t02"], [1.0, 1.0])),
        ("timeset", "ts", "timeline", "lo", "tl"),
        ("timeset", "ts", "timeset_duration", "lo", Map(["t01"], [2.0])),
        ("model", "m", "solves", "lo", Array(["s1"])),
        ("solve", "s1", "solve_mode", "lo", "single_solve"),
        ("solve", "s1", "period_timeset", "lo", Map(["p1"], ["ts"], index_name="period")),
        ("solve", "s1", "realized_periods", "lo", Array(["p1"])),
        ("solve", "s1", "years_represented", "lo", Map(["p1"], [1.0], index_name="period")),
    ]
    for node, (rows, _cost) in nodes.items():
        values += [("node", node, "node_type", "lo", "storage"),
                   ("node", node, "storage_binding_method", "lo", "bind_within_solve"),
                   ("node", node, "inflow", "lo", Map(["t01", "t02"], [10.0, -10.0], index_name="time")),
                   ("node", node, "penalty_up", "lo", 1000.0), ("node", node, "penalty_down", "lo", 1000.0),
                   *(("node", node, *row) for row in rows)]
    with open_database_mapping(url_of(path)) as db:
        for name in ("lo", "hi", "dry"):  # dry is in no scenario
            db.add_alternative(name=name)
        for scenario, alternatives in (("S_lo", ("lo",)), ("S", ("lo", "hi"))):
            db.add_scenario(name=scenario)
            for rank, alternative in enumerate(alternatives, start=1):
                db.add_scenario_alternative(scenario_name=scenario, alternative_name=alternative, rank=rank)
        for cls, entity in dict.fromkeys(row[:2] for row in values):
            db.add_entity(entity_class_name=cls, name=entity)
            if cls == "node":
                db.add_entity_alternative(entity_class_name=cls, entity_byname=(entity,), alternative_name="lo",
                                          active=True)
        for cls, entity, name, alternative, value in values:
            raw, typ = to_database(value)
            db.add_parameter_value(entity_class_name=cls, entity_byname=(entity,), parameter_definition_name=name,
                                   alternative_name=alternative, value=raw, type=typ)
        db.commit_session("a storage model at 84")
    return path


def _costs(path: Path, scenario: str, folder: Path) -> tuple[dict[str, float], float]:
    """``({node: the cost of its spill and unserved energy}, objective)`` of the solved *scenario*."""
    from flextool.engine import run_chain_from_db

    folder.mkdir()
    step, = run_chain_from_db(url_of(path), scenario, work_folder=folder, keep_solutions=True).values()
    slack = pl.concat([utf8(step.solution.value(name)).select("n", "value")
                       for name in ("vq_state_up", "vq_state_down")])
    return ({n: mwh * CUR_PER_MWH for n, mwh in slack.group_by("n").agg(pl.col("value").sum()).iter_rows()},
            float(step.solution.obj))


@pytest.mark.solver
@pytest.mark.parametrize("nodes", [NULLS, EMPTY, EMPTY_COUNT], ids=["nulls", "empty_map", "empty_map_of_counts"])
def test_a_scenario_costs_after_the_upgrade_what_it_did_before(v84_schema_db_url, tmp_path, nodes) -> None:
    path = _database(tmp_path, v84_schema_db_url, nodes)
    migrate(path)
    want = {node: cost for node, (_rows, cost) in nodes.items()}
    costs, total = _costs(path, "S", tmp_path / "s")
    assert costs == pytest.approx(want, rel=1e-9)
    assert total == pytest.approx(sum(want.values()), rel=1e-9)
    costs, total = _costs(path, "S_lo", tmp_path / "s_lo")
    assert costs == pytest.approx(dict.fromkeys(nodes, 0.0), abs=1e-3)
    assert total == pytest.approx(0.0, abs=1e-3)


@pytest.mark.solver
def test_a_cancelled_unit_size_of_an_unused_alternative_is_there_for_a_later_scenario(v84_schema_db_url,
                                                                                    tmp_path) -> None:
    """``dry``, in no scenario, cancels the unit size of 50.  A scenario T = [lo, dry] made after the upgrade reads
    ``existing`` 2 as 2 MWh, as it would have before: 70.08 M CUR."""
    path = _database(tmp_path, v84_schema_db_url, {"bat": ([*_COUNT, ("virtual_unitsize", "dry", None)], TWO_MWH)})
    migrate(path)
    with open_database_mapping(url_of(path)) as db:
        db.add_scenario(name="T")
        for rank, alternative in enumerate(("lo", "dry"), start=1):
            db.add_scenario_alternative(scenario_name="T", alternative_name=alternative, rank=rank)
        db.commit_session("a scenario with dry")
    costs, _total = _costs(path, "T", tmp_path / "t")
    assert costs == pytest.approx({"bat": TWO_MWH}, rel=1e-9)
    costs, _total = _costs(path, "S_lo", tmp_path / "s_lo")
    assert costs == pytest.approx({"bat": 0.0}, abs=1e-3)


# --- the size rules, by hand ----------------------------------------------------------------------------------------

def test_a_null_entry_of_a_period_map_is_0() -> None:
    """4.7.3 on a two-period model: {p1: 100, p2: null} costs nothing in p1 and 87.6 M in p2, as {p1: 100, p2: 0} does;
    2 units of 50 and {p1: null, p2: 2} the reverse.  A map of nulls only has no capacity in any period, also in one
    it leaves out: the constant 0, as a map must name every period of the run."""
    ex = given_existing({"a": _period(100.0, None), "b": _period(None, 2.0), "c": _period(None), "d": _empty(), "e": None})
    assert list(ex["a"].values) == [100.0, 0.0] and list(ex["b"].values) == [0.0, 2.0]
    assert ex["c"] == 0.0 and list(ex["d"].values) == [] and ex["e"] is None
    u, n, changed = v85_sizes({}, {"a": ex["a"]}, ["a"], {"s": ["a"]})
    assert u == {"a": 100.0} and list(n["a"].values) == [1.0, 0.0] and changed == []
    u, n, changed = v85_sizes({"b": 50.0}, {"b": ex["b"]}, ["b"], {"s": ["b"]})
    assert u == {"b": 50.0} and list(n["b"].values) == [0.0, 2.0] and changed == []


def test_a_cancelled_unit_size_leaves_the_other_scenarios_alone() -> None:
    """base: unit size 50; b: existing 100; c: unit size null.  s1 [base, b] has 100 units of 50 (5000 MWh); s2 [base,
    b, c] reads the 100 as MWh.  b stays the count 100, and c gets one unit of 100."""
    u, n, changed = v85_sizes(given_unit_sizes({"base": 50.0, "c": None}), {"b": 100.0}, ["base"],
                              {"s1": ["base", "b"], "s2": ["base", "b", "c"]})
    assert u == {"base": 50.0, "c": 100.0} and n == {"b": 100.0, "c": 1.0}
    assert changed == []


def test_a_unit_size_above_a_cancelled_one_still_counts_units() -> None:
    """base: 2 units of 50; b: unit size 0; c: unit size 10.  s1 [base, b]: 2 MWh.  s2 [base, b, c]: 2 units of 10,
    so c repeats the count that b's one unit of 2 MWh would hide."""
    u, n, changed = v85_sizes(given_unit_sizes({"base": 50.0, "b": 0.0, "c": 10.0}), {"base": 2.0}, ["base"],
                              {"s1": ["base", "b"], "s2": ["base", "b", "c"]})
    assert u == {"base": 50.0, "b": 2.0, "c": 10.0} and n == {"base": 2.0, "b": 1.0, "c": 2.0}
    assert changed == []


def test_a_cancelled_existing_keeps_the_unit_size_of_the_scenario() -> None:
    """base: unit size 50; b: existing null; c: existing 4.  s1 [base, b]: no capacity, still in units of 50.  s2
    [base, b, c]: 4 units of 50.  b gets no unit size of its own."""
    u, n, changed = v85_sizes({"base": 50.0}, {"b": None, "c": 4.0}, ["base"],
                              {"s1": ["base", "b"], "s2": ["base", "b", "c"]})
    assert u == {"base": 50.0} and n == {"b": None, "c": 4.0}
    assert changed == []


def test_a_cancelled_unit_size_that_two_scenarios_read_differently_is_reported() -> None:
    """a: 2 units of 50; b: 3 units of 50; c: unit size null.  s1 [a, c] had 2 MWh and s2 [b, c] 3 MWh; no single value
    in c gives both, so both are reported: 100 and 150 MWh after the upgrade."""
    u, n, changed = v85_sizes(given_unit_sizes({"a": 50.0, "b": 50.0, "c": None}), {"a": 2.0, "b": 3.0}, ["a", "b"],
                              {"s1": ["a", "c"], "s2": ["b", "c"]})
    assert u == {"a": 50.0, "b": 50.0} and n == {"a": 2.0, "b": 3.0}
    assert changed == [("s1", (2.0, 2.0), (50.0, 100.0)), ("s2", (3.0, 3.0), (50.0, 150.0))]


def test_an_existing_of_an_unused_alternative_counts_units_where_a_scenario_gives_the_size() -> None:
    """lo: 2 units of 50; dry, in no scenario: existing 3.  Planned as added to S_lo it is 3 units of 50, 150 MWh."""
    u, n, changed = v85_sizes({"lo": 50.0}, {"lo": 2.0, "dry": 3.0}, ["lo"],
                              {"S_lo": ["lo"], ("S_lo", "dry"): ["lo", "dry"]})
    assert u == {"lo": 50.0} and n == {"lo": 2.0, "dry": 3.0} and changed == []


def test_an_unused_alternative_that_no_value_suits_is_named(v84_schema_db_url, tmp_path, capsys) -> None:
    """``dry`` cancels the unit size of 50; S_lo = [lo] has 2 units of 50 and S = [lo, hi] 3 units.  Added to S_lo, dry gave
    2 MWh, added to S 3 MWh: no single value does both, so the upgrade names the two and what they get, 100 and
    150 MWh."""
    path = _database(tmp_path, v84_schema_db_url, {
        "bat": ([*_COUNT, ("existing", "hi", 3.0), ("virtual_unitsize", "dry", 0.0)], None)})
    capsys.readouterr()
    migrate_database(url_of(path), backup=False)
    notes = [line for line in capsys.readouterr().out.splitlines() if "alternative dry" in line]
    assert notes == [
        "  storage bat if alternative dry (in no scenario now) is added to scenario S_lo: unit size 2 -> 50, existing "
        "capacity 2 -> 100",
        "  storage bat if alternative dry (in no scenario now) is added to scenario S: unit size 3 -> 50, existing "
        "capacity 3 -> 150"]
