"""Tests for the calibrator's per-scenario calibration-alternative writer.

These build a tmp SpineDB from the JSON fixture (never a checked-in
``.sqlite``) and exercise :func:`flextool.calibrate._db_alt.write_calib_alt`
against a real database: the alternative lands at the TOP
rank of the scenario's stack, its value WINS when the scenario filter is
materialised, a changed adder UPDATEs the single row in place (no
duplicate), and an identical re-write is a no-op that does not crash.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from flextool.input_writer import InputWriteError
from flextool.sqlite_url import sqlite_file_path
from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import database_rows, new_db

_TESTS_DIR = Path(__file__).resolve().parent.parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))


from flextool.calibrate._db_alt import (  # noqa: E402
    calib_alt_name,
    keep_calib_alt,
    own_energy_margins,
    restore_calib_alt,
    write_calib_alt,
)

FIXTURE_JSON = _TESTS_DIR / "fixtures" / "tests.json"
SCENARIO = "multi_fullYear_battery_nested_24h_invest_one_solve"
NODE = "west"  # a real node active in the target scenario


@pytest.fixture(scope="module")
def built_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The database of the JSON fixture, built once; no test opens it."""
    path = tmp_path_factory.mktemp("built") / "calib.sqlite"
    new_db(path, FIXTURE_JSON)
    return path


@pytest.fixture
def db_url(built_db: Path, tmp_path: Path) -> str:
    """The test's own copy of that database; returns the sqlite URL."""
    path = tmp_path / "calib.sqlite"
    shutil.copy(built_db, path)
    return f"sqlite:///{path.as_posix()}"


# --- read-back helpers ------------------------------------------------------


def _materialized(url: str, scenario: str, node: str, param: str):
    """Value of *param* on *node* as MATERIALISED under the scenario filter.

    Applies the real ``scenario_filter`` and exports the filtered values,
    so this is exactly the value the engine's scenario read would see —
    i.e. it reflects alternative ranking (the winner of the stack).
    """
    from spinedb_api import export_data
    from spinedb_api.filters.scenario_filter import (
        apply_scenario_filter_to_subqueries,
    )

    with open_database_mapping(url) as db:
        apply_scenario_filter_to_subqueries(db, scenario)
        data = export_data(db)
        for cls, ent, p, *_rest in data.get("parameter_values", []):
            name = ent[0] if isinstance(ent, (list, tuple)) else ent
            if p == param and name == node:
                return _rest[0]  # value
    return None


def _ranked_alts(url: str, scenario: str) -> list[tuple[str, int]]:
    """The scenario's ``(alt_name, rank)`` links, ascending by rank."""

    with open_database_mapping(url) as db:
        scen_id = next(
            s.id for s in db.query(db.scenario_sq).all() if s.name == scenario
        )
        alts = {a.id: a.name for a in db.query(db.alternative_sq).all()}
        links = [
            (alts[s.alternative_id], s.rank)
            for s in db.query(db.scenario_alternative_sq).all()
            if s.scenario_id == scen_id
        ]
    return sorted(links, key=lambda x: x[1])


def _row_count(url: str, alt: str, node: str, param: str) -> int:
    """Number of stored parameter_value rows for (alt, node, param)."""

    with open_database_mapping(url) as db:
        alt_id = next(
            a.id for a in db.query(db.alternative_sq).all() if a.name == alt
        )
        ent_id = next(
            e.id for e in db.query(db.entity_sq).all() if e.name == node
        )
        pdef_id = next(
            p.id
            for p in db.query(db.parameter_definition_sq).all()
            if p.name == param
        )
        return sum(
            1
            for r in db.query(db.parameter_value_sq).all()
            if r.entity_id == ent_id
            and r.alternative_id == alt_id
            and r.parameter_definition_id == pdef_id
        )


def _commits(url: str) -> int:
    with closing(sqlite3.connect(sqlite_file_path(url))) as connection:
        return connection.execute('SELECT count(*) FROM "commit"').fetchone()[0]


# --- tests ------------------------------------------------------------------


def test_calib_alt_name():
    assert calib_alt_name(SCENARIO) == f"{SCENARIO}_adeq_calib"


def test_alt_created_at_top_rank(db_url: str):
    write_calib_alt(db_url, SCENARIO, {NODE: 1234.0})
    ranked = _ranked_alts(db_url, SCENARIO)
    assert ranked, "scenario has alternatives"
    top_name, _top_rank = ranked[-1]
    assert top_name == calib_alt_name(SCENARIO), (
        f"calib alt must be at the highest rank; stack: {ranked}"
    )


def test_calib_value_wins_under_scenario_filter(db_url: str):
    write_calib_alt(db_url, SCENARIO, {NODE: 1234.0})
    assert _materialized(db_url, SCENARIO, NODE, "energy_margin_adder") == 1234.0
    assert (
        _materialized(db_url, SCENARIO, NODE, "energy_margin_method")
        == "inflow_adder"
    )


def test_rewrite_updates_single_row(db_url: str):
    alt = calib_alt_name(SCENARIO)
    write_calib_alt(db_url, SCENARIO, {NODE: 1234.0})
    write_calib_alt(db_url, SCENARIO, {NODE: 5678.0})
    # Value updated in place...
    assert _materialized(db_url, SCENARIO, NODE, "energy_margin_adder") == 5678.0
    # ...and there is exactly one stored row per parameter (no duplicate).
    assert _row_count(db_url, alt, NODE, "energy_margin_adder") == 1
    assert _row_count(db_url, alt, NODE, "energy_margin_method") == 1


def test_identical_rewrite_is_noop(db_url: str):
    write_calib_alt(db_url, SCENARIO, {NODE: 1234.0})
    commits = _commits(db_url)
    write_calib_alt(db_url, SCENARIO, {NODE: 1234.0})
    assert _commits(db_url) == commits
    assert _materialized(db_url, SCENARIO, NODE, "energy_margin_adder") == 1234.0


def test_empty_adder_still_materialises_alt(db_url: str):
    """A baseline (k=0) empty write still creates the alt + scenario link."""
    write_calib_alt(db_url, SCENARIO, {})
    ranked = _ranked_alts(db_url, SCENARIO)
    assert calib_alt_name(SCENARIO) == ranked[-1][0]


# --- 0-based-rank stacks (real FlexTool models) -----------------------------


def _shift_stack_zero_based(url: str, scenario: str) -> None:
    """Rewrite *scenario*'s stack so its ranks start at 0 (real-model layout).

    ``import_data``-built fixtures rank a scenario's alternatives 1-based, but
    real FlexTool databases store the stack 0-based.  We reproduce that by
    dropping the scenario's links and re-adding them in the same order at ranks
    ``0..N-1``.  (In-place rank decrements can't be used: the whole session
    commits as one batch, so the transient ``(scenario, rank)`` states collide
    on the unique key regardless of update order.)
    """

    with open_database_mapping(url) as db:
        items = db.get_scenario_alternative_items(scenario_name=scenario)
        ordered = [it["alternative_name"] for it in sorted(items, key=lambda x: x["rank"])]
        for it in list(items):
            it.remove()
        db.commit_session("drop stack links")
        for i, name in enumerate(ordered):
            db.add_scenario_alternative(
                scenario_name=scenario, alternative_name=name, rank=i
            )
        db.commit_session("rebuild stack 0-based")


def test_writes_onto_zero_based_stack(db_url: str):
    """A stack whose ranks start at 0 gets the calibration alternative on top, and its own ranks stay as they are."""
    _shift_stack_zero_based(db_url, SCENARIO)
    before = _ranked_alts(db_url, SCENARIO)
    assert before[0][1] == 0, f"precondition: stack must be 0-based; got {before}"

    # Baseline (empty) then a real node adder — both on the 0-based stack.
    write_calib_alt(db_url, SCENARIO, {})
    write_calib_alt(db_url, SCENARIO, {NODE: 1234.0})

    after = _ranked_alts(db_url, SCENARIO)
    calib = calib_alt_name(SCENARIO)
    # Calib alt appended at the TOP, exactly once.
    assert after[-1][0] == calib, f"calib alt must be top of stack; got {after}"
    assert sum(1 for name, _ in after if name == calib) == 1
    # Every pre-existing link is preserved at its original 0-based rank.
    assert [(n, r) for n, r in after if n != calib] == before
    # And its value still WINS under the scenario filter.
    assert _materialized(db_url, SCENARIO, NODE, "energy_margin_adder") == 1234.0


def test_zero_based_stack_rewrite_is_idempotent(db_url: str):
    """On a 0-based stack, a second iteration re-writes without a dup link."""
    _shift_stack_zero_based(db_url, SCENARIO)
    write_calib_alt(db_url, SCENARIO, {NODE: 1234.0})
    write_calib_alt(db_url, SCENARIO, {NODE: 5678.0})
    after = _ranked_alts(db_url, SCENARIO)
    calib = calib_alt_name(SCENARIO)
    assert sum(1 for name, _ in after if name == calib) == 1, (
        f"calib link must not duplicate across iterations; stack: {after}"
    )
    assert _materialized(db_url, SCENARIO, NODE, "energy_margin_adder") == 5678.0


# --- timed (Map-valued) adder ----------------------------------------------


def _materialized_map(url: str, scenario: str, node: str):
    """Decode the materialised ``energy_margin_adder`` as ``{(period,time): float}``.

    Reads the value under the scenario filter and, when it is a 2-D
    ``period → time → float`` Map, flattens it to a per-cell dict so the test
    can assert the authored values round-tripped.
    """
    from spinedb_api import export_data
    from spinedb_api.filters.scenario_filter import (
        apply_scenario_filter_to_subqueries,
    )
    from spinedb_api.parameter_value import Map

    with open_database_mapping(url) as db:
        apply_scenario_filter_to_subqueries(db, scenario)
        data = export_data(db)
        for cls, ent, p, value, *_rest in data.get("parameter_values", []):
            name = ent[0] if isinstance(ent, (list, tuple)) else ent
            if p == "energy_margin_adder" and name == node:
                assert isinstance(value, Map), f"expected a Map, got {type(value)}"
                cells: dict[tuple[str, str], float] = {}
                for period, inner in zip(value.indexes, value.values):
                    for t, v in zip(inner.indexes, inner.values):
                        cells[(str(period), str(t))] = float(v)
                return cells
    return None


def test_timed_map_adder_round_trips(db_url: str):
    """A ``timed`` per-cell increment writes a period→time Map that reads back
    as exactly the authored per-cell values."""
    cells = {
        ("y2020", "t0001"): 12.5,
        ("y2020", "t0002"): 7.25,
        ("y2030", "t0001"): 3.0,
    }
    write_calib_alt(db_url, SCENARIO, {NODE: cells})
    got = _materialized_map(db_url, SCENARIO, NODE)
    assert got == pytest.approx(cells)
    # Method still set to inflow_adder.
    assert (
        _materialized(db_url, SCENARIO, NODE, "energy_margin_method")
        == "inflow_adder"
    )


def test_timed_map_adder_idempotent_overwrite(db_url: str):
    """Re-writing a changed per-cell map overwrites in place (one row)."""
    alt = calib_alt_name(SCENARIO)
    write_calib_alt(db_url, SCENARIO, {NODE: {("y2020", "t0001"): 1.0}})
    write_calib_alt(db_url, SCENARIO, {NODE: {("y2020", "t0001"): 9.0,
                                              ("y2020", "t0002"): 4.0}})
    got = _materialized_map(db_url, SCENARIO, NODE)
    assert got == pytest.approx({("y2020", "t0001"): 9.0, ("y2020", "t0002"): 4.0})
    assert _row_count(db_url, alt, NODE, "energy_margin_adder") == 1


# --- a new calibration replaces an earlier one --------------------------------


def _alt_values(url: str, alt: str) -> dict[tuple[str, str, str], object]:
    """``{(class, entity, parameter): value}`` stored in alternative *alt*."""
    from spinedb_api import from_database

    with open_database_mapping(url) as db:
        return {
            (v["entity_class_name"], v["entity_byname"][0], v["parameter_definition_name"]):
                from_database(v["value"], v["type"])
            for v in db.get_parameter_value_items(alternative_name=alt)
        }


def test_clear_removes_an_earlier_calibrations_node_values(db_url: str):
    """The first write of a calibration (``clear=True``) removes the node values an earlier calibration left in
    the alternative: a node the new calibration does not bump has no adder and no method left."""
    alt = calib_alt_name(SCENARIO)
    write_calib_alt(db_url, SCENARIO, {NODE: 1234.0, "east": 99.0})
    links_before = _ranked_alts(db_url, SCENARIO)

    write_calib_alt(db_url, SCENARIO, {}, clear=True)
    assert _alt_values(db_url, alt) == {}

    write_calib_alt(db_url, SCENARIO, {NODE: 5.0})
    assert _alt_values(db_url, alt) == {
        ("node", NODE, "energy_margin_method"): "inflow_adder",
        ("node", NODE, "energy_margin_adder"): 5.0,
    }
    assert _ranked_alts(db_url, SCENARIO) == links_before
    assert _materialized(db_url, SCENARIO, "east", "energy_margin_adder") is None


def test_clear_keeps_values_of_other_classes(db_url: str):
    """``clear`` removes the alternative's node values only."""
    from spinedb_api import import_data

    alt = calib_alt_name(SCENARIO)
    write_calib_alt(db_url, SCENARIO, {NODE: 1234.0})
    with open_database_mapping(db_url) as db:
        _count, errors = import_data(db, parameter_values=[("unit", "coal_plant", "fixed_cost", 7.0, alt)])
        assert not errors, errors
        db.commit_session("a hand-added unit value")

    write_calib_alt(db_url, SCENARIO, {}, clear=True)
    assert _alt_values(db_url, alt) == {("unit", "coal_plant", "fixed_cost"): 7.0}


def test_restore_puts_back_the_earlier_calibration(db_url: str):
    """A failed re-calibration: the earlier calibration's node values (a scalar adder and a timed map) are read
    before the clear and come back in one commit, the failed run's values go."""
    alt = calib_alt_name(SCENARIO)
    cells = {("y2020", "t0001"): 3.0, ("y2020", "t0002"): 4.0}
    write_calib_alt(db_url, SCENARIO, {NODE: cells, "east": 1234.0})
    earlier = keep_calib_alt(db_url, SCENARIO)
    before = _alt_values(db_url, alt)

    write_calib_alt(db_url, SCENARIO, {}, clear=True)
    write_calib_alt(db_url, SCENARIO, {"north": 5.0})
    restore_calib_alt(db_url, SCENARIO, earlier, 1.0)
    assert _alt_values(db_url, alt) == before
    assert _materialized_map(db_url, SCENARIO, NODE) == pytest.approx(cells)
    assert _materialized(db_url, SCENARIO, "north", "energy_margin_adder") is None


def test_restore_gives_back_the_rows_as_they_were_stored(db_url: str):
    """Values that somebody else put into the alternative, in forms that FlexTool does not write: a time series and a map
    without its rank.  The same bytes and types come back, in one commit."""
    alt = calib_alt_name(SCENARIO)
    write_calib_alt(db_url, SCENARIO, {NODE: 4.0})
    series = (b'{"data": [1.0, 2.0], "index": {"start": "2050-01-01 00:00:00", "resolution": "1h"}}', "time_series")
    short_map = (b'{"index_type": "str",  "data": {"t1": 1}}', "map")
    with open_database_mapping(db_url) as db:
        for node, parameter, (value, type_) in ((NODE, "inflow", series), ("battery", "energy_margin_adder", short_map)):
            db.add_parameter_value(entity_class_name="node", entity_byname=(node,), parameter_definition_name=parameter,
                                   alternative_name=alt, value=value, type=type_)
        db.commit_session("by hand")
    before, commits = database_rows(sqlite_file_path(db_url)), _commits(db_url)
    earlier = keep_calib_alt(db_url, SCENARIO)
    write_calib_alt(db_url, SCENARIO, {}, clear=True)
    write_calib_alt(db_url, SCENARIO, {"battery": {("y2020", "t0001"): 1.0}, "coal_market": 5.0})
    restore_calib_alt(db_url, SCENARIO, earlier, 1.0)
    after = database_rows(sqlite_file_path(db_url))
    assert after == before and _commits(db_url) == commits + 3
    assert after["values"]["node", ("battery",), "energy_margin_adder", alt] == short_map[::-1]


def test_a_write_is_one_commit_with_the_values_as_they_are_stored(db_url: str):
    """The alternative, its place in the scenario and the margins come in one commit; periods and steps in their order."""
    alt, commits = calib_alt_name(SCENARIO), _commits(db_url)
    write_calib_alt(db_url, SCENARIO, {NODE: {("y2030", "t0001"): 3, ("y2020", "t0002"): 7.25, ("y2020", "t0001"): 12.5}}, clear=True)
    assert _commits(db_url) == commits + 1
    rows = database_rows(sqlite_file_path(db_url))
    assert rows["scenarios"][SCENARIO][1][-1] == alt
    assert {key: value for key, value in rows["values"].items() if key[-1] == alt} == {
        ("node", (NODE,), "energy_margin_method", alt): ("str", b'"inflow_adder"'),
        ("node", (NODE,), "energy_margin_adder", alt): ("map", (
            b'{"index_type": "str", "rank": 2, "data": ['
            b'["y2020", {"type": "map", "index_type": "str", "rank": 1, "data": [["t0001", 12.5], ["t0002", 7.25]], "index_name": "time"}], '
            b'["y2030", {"type": "map", "index_type": "str", "rank": 1, "data": [["t0001", 3.0]], "index_name": "time"}]'
            b'], "index_name": "period"}'))}


def test_a_first_write_that_fails_leaves_no_alternative_outside_its_scenario(db_url: str):
    """The scenario link cannot be written: the file is as it was, without the alternative."""
    path = sqlite_file_path(db_url)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TRIGGER refuse BEFORE INSERT ON scenario_alternative BEGIN SELECT RAISE(ABORT, 'no room'); END")
        connection.commit()
    before = path.read_bytes()
    with pytest.raises(InputWriteError, match=r"calib.sqlite could not be written: no room\.  It was not changed\."):
        write_calib_alt(db_url, SCENARIO, {NODE: 1.0})
    assert path.read_bytes() == before


def _set_user_margin(url: str, values: list[tuple]) -> None:
    """Write node *values* ``(node, parameter, value)`` into the scenario's own top alternative (below the
    calibration alternative)."""
    from spinedb_api import import_data

    with open_database_mapping(url) as db:
        stack = sorted(db.get_scenario_alternative_items(scenario_name=SCENARIO), key=lambda sa: sa["rank"])
        alt = stack[-1]["alternative_name"]
        _count, errors = import_data(db, parameter_values=[("node", n, p, v, alt) for n, p, v in values])
        assert not errors, errors
        db.commit_session("user margin")


def test_own_energy_margins_lists_the_users_margins(db_url: str):
    """west: inflow_multiplier 1.1 (a margin); coal_market: inflow_adder 0 (no margin); battery: inflow_adder 2.5
    (a margin) — the scenario's three nodes.  The calibration alternative's adder on top (cleared at a calibration's
    start) is not the user's: after the clear only the user's two are listed."""
    _set_user_margin(db_url, [
        (NODE, "energy_margin_method", "inflow_multiplier"), (NODE, "energy_margin_multiplier", 1.1),
        ("coal_market", "energy_margin_method", "inflow_adder"), ("coal_market", "energy_margin_adder", 0.0),
        ("battery", "energy_margin_method", "inflow_adder"), ("battery", "energy_margin_adder", 2.5),
    ])
    write_calib_alt(db_url, SCENARIO, {"coal_market": 4.0})
    assert own_energy_margins(db_url, SCENARIO) == {
        NODE: "inflow_multiplier 1.1", "battery": "inflow_adder 2.5", "coal_market": "inflow_adder 4"}
    write_calib_alt(db_url, SCENARIO, {}, clear=True)
    assert own_energy_margins(db_url, SCENARIO) == {NODE: "inflow_multiplier 1.1", "battery": "inflow_adder 2.5"}


def test_own_energy_margins_of_a_timed_adder(db_url: str):
    """An adder per period and time step is a margin when one of its numbers is not 0.  Each read sees the last write."""
    write_calib_alt(db_url, SCENARIO, {NODE: {("y2020", "t0001"): 0.0, ("y2025", "t0001"): 0.0}})
    assert own_energy_margins(db_url, SCENARIO) == {}
    write_calib_alt(db_url, SCENARIO, {NODE: {("y2020", "t0001"): 0.0, ("y2025", "t0001"): 3.0}})
    assert own_energy_margins(db_url, SCENARIO) == {NODE: "inflow_adder (per period or time step)"}


def test_a_clearing_write_replaces_a_timed_margin(db_url: str):
    """``clear`` and new margins in one write: a time step of the earlier map does not stay in the new one."""
    write_calib_alt(db_url, SCENARIO, {NODE: {("y2020", "t0001"): 3.0, ("y2020", "t0002"): 4.0}})
    write_calib_alt(db_url, SCENARIO, {NODE: {("y2020", "t0003"): 5.0}}, clear=True)
    assert _materialized_map(db_url, SCENARIO, NODE) == {("y2020", "t0003"): 5.0}
