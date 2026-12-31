"""A built-in storage in its own unit of measure in the selection of representative periods: its ``inflow`` counts in the
unit of its node, as in the model (docs/reference/storages.md, *Unit of measure of a built-in storage*).

The model: node n1 (MWh) in the region *region*, eight steps of 1 h, base periods of two steps that start at t01, t03, t05
and t07.  A hydrogen tank on n1 is in tonnes, 33.3 MWh/t, and hydrogen is taken from it (a negative ``inflow``).

=====================  ====  ====  =====  ====  ====  ====  ====  ====
step                   t01   t02   t03    t04   t05   t06   t07   t08
=====================  ====  ====  =====  ====  ====  ====  ====  ====
demand of n1 [MWh]     10    40    80     20    15    90    30    25
hydrogen taken [t]     0     0     1      0     0     0     1     2
the same [MWh]         0     0     33.3   0     0     0     33.3  66.6
**net load [MWh]**     10    40    113.3  20    15    90    63.3  91.6
t added to MWh         10    40    81     20    15    90    31    27
=====================  ====  ====  =====  ====  ====  ====  ====  ====

The highest step is t03 (113.3), in the period t03; with tonnes added to MWh it was t06 (90), in the period t05.  The highest
mean of a period is that of t07 (77.45; the others 25, 66.65 and 52.5); with tonnes it was that of t05 (52.5; 25, 50.5, 29).
"""

from __future__ import annotations

import pytest
from spinedb_api import Array, Map

from flextool.representative_periods import netload_iterate as ni
from flextool.representative_periods._built_in_storages import built_in_storages
from flextool.representative_periods._scenario_input import read_scenario
from flextool.representative_periods.netload import build_netload_matrix, demand_match_default_caps
from flextool.representative_periods.netload_inputs import read_netload_inputs
from flextool.representative_periods.preprocess import (
    _read_region_maps,
    _read_time_series,
    preprocess_representative_periods,
)
from tests.db_utils import new_db

STEPS = [f"t{i:02d}" for i in range(1, 9)]
DEMAND = [10.0, 40.0, 80.0, 20.0, 15.0, 90.0, 30.0, 25.0]
HYDROGEN = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0]
NET_LOAD = [10.0, 40.0, 113.3, 20.0, 15.0, 90.0, 63.3, 91.6]


def _series(values: list[float]) -> Map:
    return Map(STEPS, values)


def _model(path, storage: dict, *, wind: bool = False) -> str:
    """The model of the module docstring, with the values *storage* on the tank; *wind*: also an investable wind unit that
    produces its capacity in every step."""
    entities = [("node", "n1"), ("group", "region"), ("group__node", ("region", "n1")), ("storage", "tank"),
                ("storage__node", ("tank", "n1")), ("timeline", "main"), ("solve", "invest"), ("model", "m1")]
    values = [("node", "n1", "node_type", "balance"), ("node", "n1", "inflow", _series([-x for x in DEMAND])),
              ("group", "region", "use_for_representative_periods", "yes"),
              ("storage", "tank", "storage_method", "round_trip_combined_limit"),
              ("storage", "tank", "unit_size_energy", 10.0), ("storage", "tank", "unit_size_flow", 2.0),
              *(("storage", "tank", name, value) for name, value in storage.items()),
              ("timeline", "main", "timestep_duration", _series([1.0] * 8)),
              ("solve", "invest", "period_timeset", Map(["p1"], ["all"])),
              ("solve", "invest", "invest_periods", Array(["p1"])), ("model", "m1", "solves", Array(["invest"]))]
    if wind:
        entities += [("unit", "wind"), ("profile", "steady"), ("unit__outputNode", ("wind", "n1")),
                     ("unit__node__profile", ("wind", "n1", "steady"))]
        values += [("unit", "wind", "invest_method", "invest_no_limit"), ("profile", "steady", "profile", _series([1.0] * 8))]
    return new_db(path, alternatives=["base"], scenarios=[("base", True)], scenario_alternatives=[("base", "base")],
                  entities=entities, entity_alternatives=[(cls, name, "base", True) for cls, name in entities],
                  parameter_values=[(*value, "base") for value in values])


IN_TONNES = {"unit_of_measure": "t", "unit_conversion": 33.3, "inflow": _series([-x for x in HYDROGEN])}


def _read(url: str):
    data = read_scenario(url, "base")
    return data, built_in_storages(data)


def test_the_net_load_of_a_storage_in_tonnes_is_in_mwh(tmp_path) -> None:
    """The net load per step of the table: what the inputs add up to, and the matrix that the periods are chosen from (the
    same scaled from its lowest value, 10, to its highest, 113.3)."""
    inputs = read_netload_inputs(*_read(_model(tmp_path / "t.sqlite", IN_TONNES)))
    assert inputs.units_by_group == {"region": ["n1", "tank|state"]}
    of_node = [dict(inputs.demand_ts[node]) for node in inputs.units_by_group["region"]]
    assert [-sum(series[step] for series in of_node) for step in STEPS] == pytest.approx(NET_LOAD)
    matrix, n_periods, _names = build_netload_matrix(inputs, {}, STEPS, 2)
    assert n_periods == 4
    assert matrix.T.ravel().tolist() == pytest.approx([(x - 10.0) / 103.3 for x in NET_LOAD])


@pytest.mark.parametrize("force, in_mwh, as_if_tonnes_were_mwh", [
    ("force_peak_load", "t03", "t05"), ("force_highest_net_load", "t07", "t05")])
def test_the_forced_period_is_that_of_the_net_load_in_mwh(tmp_path, force, in_mwh, as_if_tonnes_were_mwh) -> None:
    """The hull method with a forced period (no profile: the net load is the demand alone).  A tank with 1 MWh/t, whose
    tonnes do count as MWh, has the period that the tool chose for the 33.3 MWh/t too."""
    for conversion, period in ((33.3, in_mwh), (1.0, as_if_tonnes_were_mwh)):
        url = _model(tmp_path / f"{conversion}.sqlite", {**IN_TONNES, "unit_conversion": conversion})
        name = preprocess_representative_periods(url, "base", 1, 2, alternative_name="rp", **{force: True})
        assert ni._read_rep_starts(url, name, "rp") == (period,)


def test_a_constant_inflow_in_tonnes_counts_in_mwh(tmp_path) -> None:
    """2 t taken in every step are 66.6 MWh: the demand level D_r of the region, and in the demand that the investable wind
    is sized for: (310 + 8 x 66.6) MWh / 8 h = 105.35 MW."""
    data, storages = _read(_model(tmp_path / "c.sqlite", {**IN_TONNES, "inflow": -2.0}, wind=True))
    _profiles, _inflows, levels = _read_time_series(data, storages)
    assert _read_region_maps(data, storages, ["region"], levels)[1] == pytest.approx({"region": 66.6})
    inputs = read_netload_inputs(data, storages)
    assert inputs.demand_scalar == pytest.approx({"tank|state": -66.6})
    assert demand_match_default_caps(inputs, STEPS) == pytest.approx({"wind": 105.35})


def test_the_losses_of_the_storage_are_not_counted(tmp_path) -> None:
    """The conversion has no losses, and the ``efficiency`` does not enter the net load: with 0.25 (half each way) the tank
    counts as with 1, as a storage node behind a connection does."""
    lossy, free = (read_netload_inputs(*_read(_model(tmp_path / f"{eff}.sqlite", {**IN_TONNES, "efficiency": eff})))
                   for eff in (0.25, 1.0))
    assert lossy.demand_ts == free.demand_ts
