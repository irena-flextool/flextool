"""The min up / down rows are built only when ``minimum_time_method`` enables the time (cases T1-T4).

``_process_min_time`` keeps a unit's ``min_uptime`` with ``minimum_time_method`` ``min_uptime`` / ``both``, its
``min_downtime`` with ``min_downtime`` / ``both``; an unset method is ``none``, which enables neither.  W-0231 names a
unit whose time its method leaves out when the method is not set (a forgotten switch); an explicit method is a
choice and is not named.

Hand-derived oracles.  T1 / T2 on ``tests.json`` with a plant and a town for each method (one 500 MW unit, efficiency
0.4, coal 20 €/MWh, so 50 €/MWh of fuel; the town: penalty_up 900, penalty_down 800 €/MWh; ``startup_method linear``,
``min_load 0.5``, no start-up cost), 1 h steps.  The methods that are set stand in one model per time, which no other
time is in; the plants without a method in a model where no method is set.  A unit online at min load with no demand dumps 250 MW: 250 · 800 + 250 · 50 =
212 500 per step.  The first step of a solve is a free start (no start-up, so no minimum up time from it).

* T1, demand 500 / 0 / 500 MW, ``min_downtime 2``.  t1 and t3 need the whole unit (unmet demand 900 > 50).
  Enabled: going off at t2 (share x) keeps it off at t3, 500 · x MW unmet there (450 000 · x) against 212 500 · x
  for staying on: online (1, 1, 1).  Disabled: nothing binds t3, so off at t2: (1, 0, 1).
* T2, demand 0 / 500 / 0 / 0 MW, ``min_uptime 3``.  t2 needs the whole unit.  Enabled: a share a online at the free
  t1 makes no start-up at t2; the rest (1 - a) starts at t2 and must stay on at t3 and t4: 212 500 · a +
  425 000 · (1 - a), least at a = 1: (1, 1, 0, 0).  Disabled: t1 online only costs: (0, 1, 0, 0).

T3 (two-stage) on ``stoch_t0_commit.json`` reshaped (wind removed; its market design ``stoch_rd``:
the stochastic stage ``stoch_rd_uc`` fixes the units online of the group ``fix_in_uc``, the realization stage
``stoch_rd_dispatch``): one ``integer`` ``peaker`` in ``fix_in_uc`` (``existing`` 1, ``virtual_unitsize`` 100 MW, ``min_load 0.5``, 10 €/MWh, no investment), demand
100 / 0 / 100 MW, penalty_up = penalty_down = 10 000 €/MWh, ``min_downtime 2``, ``both`` in ``base`` and ``none`` in
the top alternative.  Each forecast sees the T1 shape: off at t2 costs nothing (none), on costs 50 · 10 000, so
(1, 0, 1); under the old ungated rows the shutdown at t2 would keep it off at t3 (100 · 10 000 unmet), so (1, 1, 1).
The rolling stages (horizon 2 h, jump 1 h, the ``realized: yes`` branch at each roll start) give the same per
realized step.  The realization stage of the single stages keeps the reference forecast's units online.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import polars as pl
import pytest
from spinedb_api import to_database

from tests._support.coded_warnings import capture_coded
from tests.db_utils import named_apart, new_db
from tests.engine._unit_db import COAL, PLANT_CHAIN, b64, make_db, time_map, utf8
from flextool.update_flextool.db_handle import open_database_mapping

FLEXTOOL_ROOT = Path(__file__).resolve().parents[3]
T0_FIXTURE = FLEXTOOL_ROOT / "tests" / "fixtures" / "stoch_t0_commit.json"


def _steps_of(hours: int) -> list:
    return [["timeset", "2day", "timeset_duration",
             b64({"index_type": "str", "index_name": "time", "data": [["t0001", float(hours)]]}, "map")]]


#: The demand of T1 and T2, MW per step, and the time that the cases have.
DEMAND = {"min_downtime": [500.0, 0.0, 500.0], "min_uptime": [0.0, 500.0, 0.0, 0.0]}
TIMES = {"min_downtime": 2.0, "min_uptime": 3.0}


def _plants(cases: dict[str, tuple[str, dict]]) -> tuple[list, list]:
    """A plant ``p_<case>`` and its ``town_<case>`` per case: ``(the time whose demand it serves, its own values)``."""
    entities, values = [], []
    for case, (time, own) in cases.items():
        ents = [["unit", "p", None], ["node", "town", None], ["unit__inputNode", ["p", COAL], None], ["unit__outputNode", ["p", "town"], None]]
        demand = time_map({f"t{i + 1:04d}": -x for i, x in enumerate(DEMAND[time])}, 0.0)
        vals = [["node", "town", "node_type", b64("balance", "str")], ["node", "town", "inflow", demand],
                ["node", "town", "penalty_up", b64(900.0, "float")], ["node", "town", "penalty_down", b64(800.0, "float")],
                ["unit", "p", "efficiency", b64(0.4, "float")], ["unit", "p", "existing", b64(500.0, "float")],
                ["unit", "p", "min_load", b64(0.5, "float")], ["unit", "p", "startup_method", b64("linear", "str")],
                *(["unit", "p", k, b64(v, "str" if isinstance(v, str) else "float")] for k, v in own.items())]
        ents, vals = named_apart(f"_{case}", ents, vals)
        entities, values = entities + ents, values + vals
    return entities, values


def _solve_plants(tmp_path_factory, alt: str, cases: dict, hours: int):
    """``({case: units online by step}, captured coded warnings)`` of the plants of *cases* over *hours* steps."""
    from flextool.engine import run_chain_from_db

    entities, values = _plants(cases)
    url, scen = make_db(tmp_path_factory, alt=alt, values=values + _steps_of(hours), entities=entities, base_chain=PLANT_CHAIN)
    with capture_coded() as got:
        steps = run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp(f"{alt}_w"), keep_solutions=True)
    (step,) = steps.values()
    assert step.solution.optimal
    online = utf8(step.solution.value("v_online_linear")).sort("t")
    return {case: [round(x, 6) + 0.0 for x in online.filter(pl.col("p") == f"p_{case}")["value"]] for case in cases}, got


# ─── T1 / T2: down-time and up-time gates; T4: W-0231 ───────────────────────


@pytest.mark.solver
@pytest.mark.parametrize("time, expected", [
    ("min_downtime", {"both": [1.0, 1.0, 1.0], "min_downtime": [1.0, 1.0, 1.0], "min_uptime": [1.0, 0.0, 1.0], "none": [1.0, 0.0, 1.0]}),
    ("min_uptime", {"both": [1.0, 1.0, 0.0, 0.0], "min_uptime": [1.0, 1.0, 0.0, 0.0], "min_downtime": [0.0, 1.0, 0.0, 0.0],
                    "none": [0.0, 1.0, 0.0, 0.0]})], ids=["T1", "T2"])
def test_a_time_applies_only_when_enabled(tmp_path_factory, time, expected) -> None:
    """T1 / T2, and T4 inside them: any explicit method (none, the other time's, an enabling one) gives no W-0231."""
    online, got = _solve_plants(tmp_path_factory, f"gate_{time}", {
        method: (time, {time: TIMES[time], "minimum_time_method": method}) for method in expected}, len(DEMAND[time]))
    assert online == expected
    assert got.names("W-0231") == []


@pytest.mark.solver
def test_an_unset_method_enables_no_time_and_is_named(tmp_path_factory) -> None:
    """No method is set in the model: T1 (then no demand at t4) and T2 disabled, and one W-0231 that names each plant with
    the time that is left out."""
    online, got = _solve_plants(tmp_path_factory, "unset", {"down": ("min_downtime", {"min_downtime": 2.0}), "up": ("min_uptime", {"min_uptime": 3.0})}, 4)
    assert online == {"down": [1.0, 0.0, 1.0, 0.0], "up": [0.0, 1.0, 0.0, 0.0]}
    assert sorted(got.names("W-0231")) == ["p_down", "p_up"]
    assert got.detail("W-0231", "p_down") == "min_downtime 2 h, minimum_time_method none (not set); no minimum down time constraint"
    assert got.detail("W-0231", "p_up") == "min_uptime 3 h, minimum_time_method none (not set); no minimum up time constraint"


@pytest.mark.solver
def test_startup_method_without_a_time_builds(tmp_path_factory) -> None:
    """A plant with ``min_load 0.5``, ``startup_method`` *linear* and no min up / down time in the model; demand
    500 / 0 / 500 MW: the unit has online variables.  Oracle as T1 disabled: t1 and t3 need the whole unit; at t2 a share
    x online dumps 250 · x MW (212 500 · x), off is free: (1, 0, 1)."""
    online, _got = _solve_plants(tmp_path_factory, "startup_only", {"plain": ("min_downtime", {})}, 3)
    assert online == {"plain": [1.0, 0.0, 1.0]}


# ─── T4: W-0231 on the input derivation ─────────────────────────────────────


class _Provider:
    def __init__(self) -> None:
        self.frames: dict[str, pl.DataFrame] = {}

    def has(self, key: str) -> bool:
        return key in self.frames

    def get(self, key: str) -> pl.DataFrame:
        return self.frames[key]

    def put(self, key: str, frame: pl.DataFrame) -> None:
        self.frames[key] = frame


def _w0231(schema_db_url: str, tmp_path: Path, units: dict[str, dict], *, corrupt: bool = False, markers: dict | None = None) -> dict[str, str]:
    """``{unit: W-0231 detail}`` of ``derive_process_method`` on a current-schema database with *units*
    ``{unit: {param: value}}`` in ``base``."""
    import logging
    import sqlite3

    from flextool.engine import _behaviour_changes as bc
    from flextool.engine.input._piecewise_curve import CURVE_SCHEMA
    from flextool.input_data import load_input
    from flextool.input_derivation._process_method import derive_process_method

    path = tmp_path / "w0231.sqlite"
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    url = f"sqlite:///{path}"
    with open_database_mapping(url) as db:
        db.add_entity(entity_class_name="node", entity_byname=("elec",))
        for unit, params in units.items():
            db.add_entity(entity_class_name="unit", entity_byname=(unit,))
            db.add_entity(entity_class_name="unit__outputNode", entity_byname=(unit, "elec"))
            for param, value in params.items():
                raw, typ = to_database(value)
                db.add_parameter_value(entity_class_name="unit", entity_byname=(unit,),
                                       parameter_definition_name=param, alternative_name="base", value=raw, type=typ)
        db.commit_session("w0231")
    if corrupt:  # item D: the first member overwritten with none, [none, min_downtime, both]
        con = sqlite3.connect(path)
        try:
            lst = "(SELECT id FROM parameter_value_list WHERE name = 'minimum_time_methods')"
            con.execute(f"DELETE FROM list_value WHERE value = ? AND parameter_value_list_id = {lst}", (b'"none"',))
            con.execute(f"UPDATE list_value SET value = ? WHERE value = ? AND parameter_value_list_id = {lst}",
                        (b'"none"', b'"min_uptime"'))
            con.commit()
        finally:
            con.close()
    bc.start_run(markers or {})
    try:
        with capture_coded() as got:
            derive_process_method(load_input(url, alternatives="all"), _Provider(), logging.getLogger(__name__), ct_method_overrides={},
                                  curves=pl.DataFrame(schema=CURVE_SCHEMA))
    finally:
        bc.start_run({})
    return {n: got.detail("W-0231", n) for n in got.names("W-0231")}


LINEAR_DOWN = {"startup_method": "linear", "min_downtime": 2.0}


def test_t4_w0231_cases(schema_db_url: str, tmp_path: Path) -> None:
    """One database: the user's min_uptime method (an explicit choice: silent), an explicit none (silent), unset
    (named), an enabling both (silent), a unit without online variables (no effect)."""
    got = _w0231(schema_db_url, tmp_path, {
        "own": LINEAR_DOWN | {"minimum_time_method": "min_uptime"},
        "off": LINEAR_DOWN | {"minimum_time_method": "none"},
        "unset": LINEAR_DOWN,
        "on": LINEAR_DOWN | {"minimum_time_method": "both"},
        "flow_only": {"min_downtime": 2.0}})
    assert got == {
        "unset": "min_downtime 2 h, minimum_time_method none (not set); no minimum down time constraint",
        "flow_only": ("min_downtime 2 h, minimum_time_method none (not set); the unit has no online variables, so "
                      "the time has no effect")}


def test_t4_a_corrupted_list_names_the_fingerprint(schema_db_url: str, tmp_path: Path) -> None:
    """``minimum_time_methods`` without ``min_uptime``: a value that was ``min_uptime`` reads ``none``, and the
    explicit-none exception is lifted with the fingerprint sentence."""
    got = _w0231(schema_db_url, tmp_path,
                 {"old": {"startup_method": "linear", "min_uptime": 2.0, "minimum_time_method": "min_uptime"}},
                 corrupt=True)
    assert got == {"old": (
        "min_uptime 2 h, minimum_time_method none; no minimum up time constraint. The value list "
        "minimum_time_methods has no min_uptime: an old database upgrade overwrote it, and values that were "
        "min_uptime now read none. Check these units.")}


def test_t4_an_undecided_unit_gets_the_reason(schema_db_url: str, tmp_path: Path) -> None:
    """A unit in the marker's ``undecided`` list is named with the upgrade's reason, also under an explicit none."""
    reason = "a value in alternative base would replace your minimum_time_method in alternative E in scenario S"
    marker = {"minimum_time_method_written": json.dumps(
        {"since": 83, "writes": [], "undecided": [["u", reason, ["S"]]]})}
    got = _w0231(schema_db_url, tmp_path, {"u": LINEAR_DOWN | {"minimum_time_method": "none"}}, markers=marker)
    assert got == {"u": ("min_downtime 2 h, minimum_time_method none; no minimum down time constraint. The database "
                         f"upgrade could not write minimum_time_method for this unit: {reason}.")}


# ─── T3: two-stage ──────────────────────────────────────────────────────────

PARENT = "stoch_rd_uc_roll_0"         # the stochastic stage (single solve: one roll)
SIBLING = "stoch_rd_dispatch_roll_0"    # the realization stage
STAGES = ("stoch_rd_uc", "stoch_rd_dispatch")
STEPS = ("t0001", "t0002", "t0003")


def _leaf(data) -> dict:
    return {"type": "map", "index_type": "str", "data": data}


def _two_stage(rolling: bool):
    """``stoch_t0_commit`` as the T3 model (module docstring); *rolling*: 3 rolls (horizon 2 h, jump 1 h) with the
    forecasts and the realized branch at each roll start."""
    def mutate(data: dict) -> None:
        wind = {"wind", "wprof", "stoch_g"}
        data["entities"] = [e for e in data["entities"] if not (set(e[1] if isinstance(e[1], list) else [e[1]])
                                                                 & wind)]
        data["entities"].append(["group__unit", ["fix_in_uc", "peaker"], None])
        drop = {"invest_method", "invest_cost", "invest_max_total", "lifetime_technical", "discount_rate",
                "min_uptime", "startup_cost", "existing", "virtual_unitsize", "startup_method", "min_downtime"}
        keep = []
        for r in data["parameter_values"]:
            names = set(r[1] if isinstance(r[1], list) else [r[1]])
            if names & wind or (r[1] == "peaker" and r[2] in drop):
                continue
            if r[1] == "elec" and r[2] == "inflow":
                r[3] = b64({"index_type": "str", "data": [["t0001", -100.0], ["t0002", 0.0], ["t0003", -100.0]]},
                            "map")
            if r[0] == "solve" and r[2] == "stochastic_branches" and rolling:
                starts = list(STEPS)
                r[3] = b64({"index_type": "str", "data": [["p2035", _leaf([
                    [b, _leaf([[t, _leaf([[flag, w]])] for t in starts])]
                    for b, flag, w in (("rlz", "yes", 0.0), ("high", "no", 0.5), ("low", "no", 0.5))])]]}, "map")
            keep.append(r)
        keep += [["unit", "peaker", "existing", b64(1.0, "float"), "base"],
                 ["unit", "peaker", "virtual_unitsize", b64(100.0, "float"), "base"],
                 ["unit", "peaker", "startup_method", b64("integer", "str"), "base"],
                 ["unit", "peaker", "min_downtime", b64(2.0, "float"), "base"],
                 ["unit", "peaker", "minimum_time_method", b64("none", "str"), "top"]]
        if rolling:
            for stage in STAGES:
                keep += [["solve", stage, "solve_mode", b64("rolling_window", "str"), "top"],
                         ["solve", stage, "rolling_solve_horizon", b64(2.0, "float"), "top"],
                         ["solve", stage, "rolling_solve_jump", b64(1.0, "float"), "top"]]
        data["parameter_values"] = keep
        data["entity_alternatives"] = [e for e in data.get("entity_alternatives", [])
                                       if not (set(e[1]) & wind)]
        data["alternatives"].append(["top", "minimum_time_method none over both"])
        data["scenario_alternatives"] = [[s, a, "top" if b is None else b] for s, a, b in data["scenario_alternatives"]]
        data["scenario_alternatives"].append(["stoch_t0_commit", "top", None])
    return mutate


def _run_two_stage(tmp_path: Path, rolling: bool) -> dict:
    from flextool.engine import run_chain_from_db

    data = json.loads(T0_FIXTURE.read_text(encoding="utf-8"))
    _two_stage(rolling)(data)
    url = new_db(tmp_path / "t3.sqlite", data)
    work = tmp_path / "work"
    work.mkdir()
    return run_chain_from_db(url, "stoch_t0_commit", work_folder=work, warm=False, keep_solutions=True)


def _online(step) -> pl.DataFrame:
    return utf8(step.solution.value("v_online_integer")).filter(pl.col("p") == "peaker")


@pytest.mark.solver
def test_t3_single_two_stage_forecasts_and_realization(tmp_path: Path) -> None:
    steps = _run_two_stage(tmp_path, rolling=False)
    assert list(steps) == [PARENT, SIBLING]
    assert all(s.solution.optimal for s in steps.values())
    parent = _online(steps[PARENT])
    forecasts = sorted(d for d in set(parent["d"]) if d != "p2035")
    assert forecasts == ["p2035_high", "p2035_low"]
    for d in forecasts:
        assert [round(x, 9) + 0.0 for x in parent.filter(pl.col("d") == d).sort("t")["value"]] == [1.0, 0.0, 1.0], d
    # The realization keeps the reference forecast's (the first sorted) units online.
    sib = _online(steps[SIBLING]).filter(pl.col("d") == "p2035").sort("t")
    assert [round(x, 9) + 0.0 for x in sib["value"]] == [1.0, 0.0, 1.0]


@pytest.mark.solver
def test_t3_rolling_two_stage_forecasts(tmp_path: Path) -> None:
    steps = _run_two_stage(tmp_path, rolling=True)
    rolls = [k for k in steps if k.startswith("stoch_rd_uc_roll_")]
    assert len(rolls) == 3, list(steps)
    assert all(s.solution.optimal for s in steps.values())
    for k, t in zip(rolls, STEPS):
        online = _online(steps[k]).filter((pl.col("t") == t) & (pl.col("d") != "p2035"))
        assert sorted(online["d"].to_list()) == ["p2035_high", "p2035_low"], (k, online)
        expected = 0.0 if t == "t0002" else 1.0
        assert [round(x, 9) + 0.0 for x in online["value"]] == [expected, expected], (k, t)
