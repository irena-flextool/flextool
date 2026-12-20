"""DC power flow: one reference angle per connected network, not per group.

Database: ``tests/fixtures/tests.json`` + one override alternative.  Nodes a1 - a2 - a3 - a4 in a chain (lines l12,
l23, l34: existing 100 MW, reactance 0.1), a 100 MW unit ``g_a1`` (coal_market -> a1, efficiency 0.4) and a demand
of 50 MW at a4 (``inflow`` -50); node slack costs 10 000 CUR/MWh.  The lines are lossless
(``no_losses_no_variable_cost`` inside a DC power-flow group), so every line carries 50 MW from a1 towards a4 in
every step and no node uses slack (the cheap unit covers the demand).

Hand derivation of the reference (``groups.md`` ``reference_node``): the four nodes are one connected network
whatever the groups, none has an ``existing`` capacity, so its reference is the first node by name, a1, and there
is one reference.  Two groups g1 {a1, a2, a3} and g2 {a2, a3, a4} (l23 in both, the same transfer_method) are the
same network as one group {a1..a4}: the same LP, so the same objective in every solve.  Before the fix each group
pinned its own reference (a1 and a2): l12 then joined two angles fixed at 0, carried nothing, and the demand went to
slack.

Covered on a single solve (``init, west, coal``), a rolling solve (``fullYear_roll`` cut to 12 h: 3 rolls) and the
nested investment sub-solves (``invest_5weeks_<period>``), since rolls and nested sub-solves take another producer
path than a single solve.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import (
    FULLYEAR_ROLL_CHAIN,
    PLANT_CHAIN,
    RunCache,
    b64,
    fullyear_roll_first_hours,
    utf8,
)

NODES = ("a1", "a2", "a3", "a4")
LINES = {"l12": ("a1", "a2"), "l23": ("a2", "a3"), "l34": ("a3", "a4")}
ROLL_CHAIN = FULLYEAR_ROLL_CHAIN[:2] + ["coal"] + FULLYEAR_ROLL_CHAIN[2:]
NESTED_CHAIN = ["init", "west", "coal", "coal_invest", "wind", "battery", "5weeks", "invest_solveSequence_5weeks",
                "invest_allYears_5weeks", "invest_oneYear4Times_5weeks", "invest_twoYears4Times_5weeks"]
NESTED_ONLY = [["solve", "invest_5weeks", "contains_solves",
                b64({"type": "array", "value_type": "str", "data": []}, "array")]]

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _network(groups: dict[str, tuple[str, ...]]) -> tuple[list, list]:
    entities: list = [["node", n, None] for n in NODES]
    entities += [["unit", "g_a1", None], ["unit__inputNode", ["g_a1", "coal_market"], None],
                 ["unit__outputNode", ["g_a1", "a1"], None]]
    values: list = [["unit", "g_a1", "existing", b64(100.0, "float")],
                    ["unit", "g_a1", "efficiency", b64(0.4, "float")],
                    ["node", "a4", "inflow", b64(-50.0, "float")]]
    for n in NODES:
        values += [["node", n, "penalty_up", b64(10000.0, "float")],
                   ["node", n, "penalty_down", b64(10000.0, "float")]]
    for line, (x, y) in LINES.items():
        entities += [["connection", line, None], ["connection__node__node", [line, x, y], None]]
        values += [["connection", line, "existing", b64(100.0, "float")],
                   ["connection", line, "reactance", b64(0.1, "float")]]
    for g, members in groups.items():
        entities += [["group", g, None]] + [["group__node", [g, n], None] for n in members]
        values += [["group", g, "transfer_method", b64("dc_power_flow_with_angles", "str")]]
    return entities, values


ONE_GROUP = {"g": NODES}
TWO_GROUPS = {"g1": ("a1", "a2", "a3"), "g2": ("a2", "a3", "a4")}


def _steps(tmp_path_factory, groups, chain, extra=()) -> dict:
    entities, values = _network(groups)
    alt = f"dcref_{len(groups)}_{chain[-1]}"
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values + list(extra), base_chain=chain,
                                  entities=entities)
    return steps


def _net_flow(step, line: str) -> pl.Series:
    """Net flow of ``line`` from its first node to its second, MW, by (d, t)."""
    x, y = LINES[line]
    size = float(utf8(step.flex_data.p_unitsize.frame).filter(pl.col("p") == line)["value"][0])
    vf = utf8(step.solution.value("v_flow")).filter(pl.col("p") == line)
    fwd = vf.filter((pl.col("source") == x) & (pl.col("sink") == y)).select("d", "t", f=pl.col("value"))
    back = vf.filter((pl.col("source") == y) & (pl.col("sink") == x)).select("d", "t", b=pl.col("value"))
    both = fwd.join(back, on=["d", "t"], how="full", coalesce=True).fill_null(0.0).sort("d", "t")
    assert both.height > 0, f"no v_flow rows for {line}"
    return (both["f"] - both["b"]) * size


@pytest.mark.parametrize("chain, extra", [
    pytest.param(PLANT_CHAIN, [], id="single"),
    pytest.param(ROLL_CHAIN, fullyear_roll_first_hours(12.0), id="rolling"),
    pytest.param(NESTED_CHAIN, NESTED_ONLY, id="nested"),
])
def test_overlapping_dc_groups_are_one_network(tmp_path_factory, chain, extra) -> None:
    one = _steps(tmp_path_factory, ONE_GROUP, chain, extra)
    two = _steps(tmp_path_factory, TWO_GROUPS, chain, extra)
    assert list(one) == list(two)
    for name, step in two.items():
        ref = utf8(step.flex_data.node_reference_angle)
        assert ref[ref.columns[0]].to_list() == ["a1"], name
        assert step.obj == pytest.approx(one[name].obj, rel=1e-9), name
        for line in LINES:
            assert _net_flow(step, line).to_list() == pytest.approx(
                [50.0] * _net_flow(step, line).len(), abs=1e-6), (name, line)
