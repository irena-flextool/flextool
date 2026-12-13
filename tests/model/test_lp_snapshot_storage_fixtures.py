"""The built-in storage fixtures of the ``lp_snapshot`` corpus (``tools/lp_snapshot.py``, ``st_*``) build the models they
claim: each fixture's patch is run as the corpus runs it, and its dispatch and investments are checked against values
derived by hand here.

Every fixture is ``tests.json`` alternative ``init`` with the timeset cut to a few 1-h steps, balance node ``elec``
(penalties 10 000 CUR/MWh), unit ``cheap`` (1000 MW, 10 CUR/MWh) and, unless noted, unit ``peak`` (200 MW, 100 CUR/MWh).
The storage starts empty.  Flow sizes are measured at the output of each conversion (D46): a charge into the storage, a
discharge into ``elec``.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.model.test_round_trip_storage import _capacity, _flows, _obj

REPO = Path(__file__).resolve().parents[2]


def _lp_snapshot():
    """``tools/lp_snapshot.py`` (fixture patches), loaded by path."""
    name = "_lp_snapshot_for_tests"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / "tools" / "lp_snapshot.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _build(tmp_path_factory, fixture: str) -> Path:
    """The fixture's DB as the corpus builds it (tests.json + its patch, migrated)."""
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db

    lps = _lp_snapshot()
    data = lps.PATCHES[fixture](json.loads((REPO / lps._T).read_text(encoding="utf-8")))
    work = tmp_path_factory.mktemp(fixture)
    (work / "fixture.json").write_text(json.dumps(data), encoding="utf-8")
    url = json_to_db(work / "fixture.json", work / "fixture.sqlite")
    migrate_database(url)
    return work / "fixture.sqlite"


def _solve(db: Path, scenario: str):
    from flextool.engine import run_chain_from_db

    steps = run_chain_from_db(f"sqlite:///{db.resolve().as_posix()}", scenario, work_folder=db.parent / "work",
                              keep_solutions=True)
    assert len(steps) == 1, list(steps)
    step = next(iter(steps.values()))
    assert step.solution is not None
    return step


def _run(tmp_path_factory, fixture: str):
    return _solve(_build(tmp_path_factory, fixture), fixture)


def test_the_storage_fixtures_are_in_the_corpus() -> None:
    names = {f.name for f in _lp_snapshot().FIXTURES}
    assert {"st_round_trip_invest", "st_round_trip_exclusive_tv", "st_round_trip_kg_avail",
            "st_flatten_battery"} <= names


# ── st_round_trip_invest ─────────────────────────────────────────────────────────────────────────────────────────
#
# 8 steps; cheap available in t1-t4 only; elec -10 in t5-t8; no peak unit, so only the storage can serve t5-t8.  No
# existing storage, invest_no_limit, E 100, F 100, efficiency 0.81 (0.9 each way), invest cost 1 on the energy and on the
# flow: each part is invested on its own (D48).  Discharging 10 into elec takes 10 / 0.9 from the storage in each of
# t5-t8: 400 / 9 = 44.44 MWh.  Charged evenly over t1-t4: 100 / 9 = 11.11 MW into the storage (the flow size binds
# on the charge, above the 10 MW discharge), drawing 11.11 / 0.9 = 12.35 MW from elec.


@pytest.mark.solver
def test_st_round_trip_invest(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, "st_round_trip_invest")
    assert _capacity(step, "v_invest_n", "n", "S|state", 100.0) == pytest.approx(400.0 / 9.0, rel=1e-6)
    assert _capacity(step, "v_invest_p", "p", "S|flow", 100.0) == pytest.approx(100.0 / 9.0, rel=1e-6)
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")] == pytest.approx([100.0 / 9.0] * 4 + [0.0] * 4, abs=1e-6)
    assert flows[("S|flow", "S|state", "elec")] == pytest.approx([0.0] * 4 + [10.0] * 4, abs=1e-6)
    assert flows[("cheap", "cheap", "elec")] == pytest.approx([100.0 / 8.1] * 4 + [0.0] * 4, abs=1e-6)


# ── st_round_trip_exclusive_tv ───────────────────────────────────────────────────────────────────────────────────
#
# The same load.  round_trip_exclusive_mip, E / F unit sizes 100, invest cost 1 on the energy and on the flow (each
# part on its own, D48).  efficiency 0.64 in t1-t4 and t7-t8 (0.8 each way), 0.25 in t5-t6 (0.5 each way).
# Discharging 10 into elec takes 20, 20, 12.5, 12.5 from the storage: 65 MWh.  Charged evenly over t1-t4: 65 / 4 =
# 16.25 MW into the storage (the flow size binds on the charge, above the 10 MW discharge), drawing 16.25 / 0.8 =
# 20.3125 MW from elec.  The storage never charges and discharges in one step (exclusive_mip), which this load never
# asks for.


@pytest.mark.solver
def test_st_round_trip_exclusive_tv(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, "st_round_trip_exclusive_tv")
    assert _capacity(step, "v_invest_n", "n", "S|state", 100.0) == pytest.approx(65.0, rel=1e-6)
    assert _capacity(step, "v_invest_p", "p", "S|flow", 100.0) == pytest.approx(16.25, rel=1e-6)
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")] == pytest.approx([16.25] * 4 + [0.0] * 4, abs=1e-6)
    assert flows[("S|flow", "S|state", "elec")] == pytest.approx([0.0] * 4 + [10.0] * 4, abs=1e-6)
    assert flows[("cheap", "cheap", "elec")] == pytest.approx([20.3125] * 4 + [0.0] * 4, abs=1e-6)


# ── st_round_trip_kg_avail ───────────────────────────────────────────────────────────────────────────────────────
#
# 2 steps; cheap in t1 only; elec [0, -1].  A hydrogen tank in kg, c = 1/30 MWh/kg: E 10 kg, F 1 kg/h, efficiency 0.81, one
# existing, availability 0.5.  The state node is in MWh (E = 1/3 MWh) and the connection's capacity is F x c = 1/30
# MW, of which availability leaves 1/60 MW.  A stored MWh costs 10 / 0.9 and gives 0.9 * 100 at elec.  t1: 1/60 MWh
# into the tank (the available flow binds), drawing (1/60) / 0.9 = 1/54 MWh from elec.  t2: 0.9 / 60 = 0.015 MWh
# into elec (the stored energy binds); peak 1 - 0.015.


@pytest.mark.solver
def test_st_round_trip_kg_avail(tmp_path_factory) -> None:
    flows = _flows(_run(tmp_path_factory, "st_round_trip_kg_avail"))
    assert flows[("S|flow", "elec", "S|state")] == pytest.approx([1.0 / 60.0, 0.0], abs=1e-9)
    assert flows[("S|flow", "S|state", "elec")] == pytest.approx([0.0, 0.015], abs=1e-9)
    assert flows[("cheap", "cheap", "elec")] == pytest.approx([1.0 / 54.0, 0.0], abs=1e-9)
    assert flows[("peak", "peak", "elec")] == pytest.approx([0.0, 0.985], abs=1e-9)


# ── st_flatten_battery ───────────────────────────────────────────────────────────────────────────────────────────
#
# 2 steps; cheap in t1 only; elec [0, -80].  node_is_the_storage battery on node bat (E 100 MWh, no slack) and a
# regular connection link elec - bat, efficiency 0.9, 22.5 MW.  A stored MWh costs 10 / 0.9 and gives 0.9 * 100 at
# elec.  t1: 22.5 into bat (the connection binds), drawing 25 (cheap 25).  t2: bat holds 22.5 and gives 22.5 * 0.9 =
# 20.25 at elec; peak 59.75.  flextool-flatten-storages converts it into a built-in storage bat on elec (efficiency 0.81,
# round_trip_simultaneous_allowed, F 22.5), which gives the same flows on bat|flow and the same objective.


@pytest.mark.solver
def test_st_flatten_battery(tmp_path_factory) -> None:
    from flextool.update_flextool.flatten_storages import flatten_database

    db = _build(tmp_path_factory, "st_flatten_battery")
    old = _solve(db, "st_flatten_battery")
    fo = _flows(old)
    assert fo[("link", "elec", "bat")] == pytest.approx([22.5, 0.0], abs=1e-6)
    assert fo[("link", "bat", "elec")] == pytest.approx([0.0, 20.25], abs=1e-6)
    assert fo[("cheap", "cheap", "elec")] == pytest.approx([25.0, 0.0], abs=1e-6)
    assert fo[("peak", "peak", "elec")] == pytest.approx([0.0, 59.75], abs=1e-6)

    flat = db.with_name("flat.sqlite")
    result = flatten_database(db, flat, storages=["bat"])
    assert result.written and "bat" not in result.refused, result.report_text()
    converted = result.converted["bat"]
    assert (converted.method, converted.node) == ("round_trip_simultaneous_allowed", "elec")
    new = _solve(flat, "st_flatten_battery")
    fn = _flows(new)
    assert fn[("bat|flow", "elec", "bat|state")] == pytest.approx([22.5, 0.0], abs=1e-6)
    assert fn[("bat|flow", "bat|state", "elec")] == pytest.approx([0.0, 20.25], abs=1e-6)
    assert fn[("peak", "peak", "elec")] == pytest.approx([0.0, 59.75], abs=1e-6)
    assert _obj(new) == pytest.approx(_obj(old), rel=1e-9)
