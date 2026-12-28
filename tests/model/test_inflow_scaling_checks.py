"""Inflow scaling methods refuse inputs they cannot honour (#231).

``scale_to_annual_flow`` / ``scale_in_proportion`` / ``scale_to_annual_and_peak_flow`` need ``annual_flow`` (and
``peak_inflow`` for the peak method) for every period in use, and an ``inflow`` profile to scale
(docs/how_to/basics.md "How to set the demand in a node").  Before the check a missing or zero ingredient made the node's
inflow silently 0, and the peak method without an inflow profile turned the demand into a constant supply of
``annual_flow / 8760`` (+1027 MW for 9e6 MWh).  ``check_inflow_scaling_inputs`` now stops the solve with a
``FlexToolConfigError`` naming node, method, period and the missing input, and warns once per node where the
result is well defined but likely unintended.

Databases are ``tests/fixtures/tests.json`` + one override alternative on ``init, west, coal``: ``west`` is the
demand node, ``p2020`` the period; the solve uses 48 one-hour steps (period share of year 48/8760), over which
west's negative profile sums to -29103 MWh with peak -872 and smallest demand -423.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.preprocess.emit._inflow_scaling_checks import check_inflow_scaling_inputs
from tests.engine._unit_db import PLANT_CHAIN, b64, make_db, run

NULL = ["bnVsbA==", None]  # explicit null: clears the base alternative's value
PEAK = "scale_to_annual_and_peak_flow"


def _west(**params) -> list:
    out = []
    for name, val in params.items():
        if val is None:
            out.append(["node", "west", name, NULL])
        elif isinstance(val, str):
            out.append(["node", "west", name, b64(val, "str")])
        elif isinstance(val, dict):
            out.append(["node", "west", name, b64({"index_type": "str", "index_name": "period",
                                                   "data": [[k, v] for k, v in val.items()]}, "map")])
        else:
            out.append(["node", "west", name, b64(float(val), "float")])
    return out


def _run(tmp_path_factory, alt: str, values: list):
    url, scenario = make_db(tmp_path_factory, alt=alt, values=values, base_chain=PLANT_CHAIN)
    return list(run(tmp_path_factory, url, scenario).values())[-1]


def _west_inflow(step) -> pl.Series:
    f = step.flex_data.p_inflow.frame
    return f.filter(pl.col("n").cast(pl.Utf8) == "west").sort("t")["value"]


@pytest.mark.parametrize("alt, values, needle", [
    ("is_annual_no_af", _west(inflow_method="scale_to_annual_flow"), "annual_flow is not given"),
    ("is_annual_no_inflow", _west(inflow_method="scale_to_annual_flow", annual_flow=9e6, inflow=None),
     "inflow sums to 0"),
    ("is_annual_af_map_misses_period", _west(inflow_method="scale_to_annual_flow", annual_flow={"p2025": 9e6}),
     "annual_flow is not given"),
    ("is_annual_af_negative", _west(inflow_method="scale_to_annual_flow", annual_flow=-9e6), "annual_flow is negative"),
    ("is_prop_no_af", _west(inflow_method="scale_in_proportion"), "annual_flow is not given"),
    ("is_prop_no_inflow", _west(inflow_method="scale_in_proportion", annual_flow=9e6, inflow=None),
     "inflow sums to 0"),
    ("is_peak_no_af", _west(inflow_method=PEAK, peak_inflow=-1100), "annual_flow is not given"),
    ("is_peak_no_peak", _west(inflow_method=PEAK, annual_flow=9e6), "peak_inflow is not given"),
    ("is_peak_no_inflow", _west(inflow_method=PEAK, annual_flow=9e6, peak_inflow=-1100, inflow=None),
     "no inflow profile"),
    ("is_peak_sign", _west(inflow_method=PEAK, annual_flow=9e6, peak_inflow=1100), "demand into supply"),
])
def test_unusable_scaling_input_is_rejected(tmp_path_factory, alt, values, needle) -> None:
    method = next(json.loads(base64.b64decode(v[0])) for _c, _e, p, v in values if p == "inflow_method")
    with pytest.raises(FlexToolConfigError, match="Inflow scaling cannot be applied") as err:
        _run(tmp_path_factory, alt, values)
    msg = str(err.value)
    assert needle in msg and f"node 'west', inflow_method '{method}', period 'p2020'" in msg, msg


def test_zero_annual_flow_is_zero_inflow(tmp_path_factory) -> None:
    """An explicit annual_flow of 0 asks for no flow in the period: accepted, inflow 0 (docs: inflow is scaled to
    sum to annual_flow)."""
    step = _run(tmp_path_factory, "is_annual_af_zero", _west(inflow_method="scale_to_annual_flow", annual_flow=0))
    assert _west_inflow(step).abs().max() == 0.0


def test_peak_scaling_hits_peak_and_annual_flow(tmp_path_factory, coded_log) -> None:
    """Valid peak scaling (no message): the scaled peak is peak_inflow and the period's inflow sums to
    annual_flow x period share of year = 9e6 x 48/8760 = 49315.068... MWh (both by the method's definition)."""
    step = _run(tmp_path_factory, "is_peak_ok", _west(inflow_method=PEAK, annual_flow=9e6, peak_inflow=-1100))
    inflow = _west_inflow(step)
    assert inflow.min() == pytest.approx(-1100.0, rel=1e-9)
    assert inflow.sum() == pytest.approx(-9e6 * 48 / 8760, rel=1e-9)
    assert "W-051" not in coded_log()


def test_peak_scaling_beyond_reach_warns(tmp_path_factory, coded_log) -> None:
    """annual_flow 1e7 > |peak_inflow| x 8760 = 9.636e6: no profile with peak 1100 reaches it; the scaled inflow
    exceeds peak_inflow off-peak (warning, result still matches annual_flow)."""
    step = _run(tmp_path_factory, "is_peak_reach", _west(inflow_method=PEAK, annual_flow=1e7, peak_inflow=-1100))
    out = coded_log()
    assert "Warning: annual_flow is above what peak_inflow can reach ('west') [W-0510]" in out, out
    assert "W-0510 west: period 'p2020': annual_flow 1e+07 is above |peak_inflow| x 8760" in out, out
    assert _west_inflow(step).min() < -1100.0


def test_peak_scaling_at_its_reach_does_not_warn(tmp_path_factory, coded_log) -> None:
    """annual_flow 1100 x 8760 = 9 636 000 MWh is exactly what a flat profile at peak_inflow gives: it can be reached."""
    _run(tmp_path_factory, "is_peak_at_reach", _west(inflow_method=PEAK, annual_flow=9636000, peak_inflow=-1100))
    assert "W-0510" not in coded_log()


def test_peak_scaling_direction_flip_warns(tmp_path_factory, coded_log) -> None:
    """Hand derivation (docs/how_to/basics.md formula): r = peak/peak_old = 1100/872, the profile scaled to the peak
    annualises to S = r x 29103 x 8760/48 = 6.70e6 MWh, N = 1100 x 8760 = 9.636e6, so for annual_flow 1e6
    c = (S - A)/(N - S) = 1.94 and the smallest-demand step becomes r(1+c) x 423 - 1100c = 1569 - 2135 < 0
    in demand terms: the node supplies there (warning)."""
    step = _run(tmp_path_factory, "is_peak_flip", _west(inflow_method=PEAK, annual_flow=1e6, peak_inflow=-1100))
    out = coded_log()
    assert "Warning: the scaled inflow changes direction in some time steps ('west') [W-0511]" in out, out
    assert _west_inflow(step).max() > 0.0


def _two_hour_steps() -> list:
    steps = [f"t{i:04d}" for i in range(1, 73)]
    return ["timeline", "y2020", "timestep_duration",
            b64({"index_type": "str", "index_name": "timestep", "rank": 1, "data": [[t, 2.0] for t in steps]},
                "map")]


@pytest.mark.parametrize("annual_flow, warns", [(6e6, True), (4e6, False)], ids=["above", "below"])
def test_peak_reach_counts_the_time_steps_of_a_year(tmp_path_factory, coded_log, annual_flow, warns) -> None:
    """2 h steps: a year has 8760 / 2 = 4380 time steps, so |peak_inflow| x 4380 = 1100 x 4380 = 4.818e6 is the
    most a profile with peak 1100 reaches.  annual_flow 6e6 is above it (warning), 4e6 below (none).  Before: the
    reach was 1100 x 8760 = 9.636e6 and 6e6 gave no warning."""
    step = _run(tmp_path_factory, f"is_peak_reach_2h_{int(annual_flow)}",
                _west(inflow_method=PEAK, annual_flow=annual_flow, peak_inflow=-1100) + [_two_hour_steps()])
    out = coded_log()
    assert ("above |peak_inflow| x 4380 time steps a year = 4.818e+06" in out) is warns, out
    assert _west_inflow(step).sum() == pytest.approx(-annual_flow * 96 / 8760, rel=1e-9)


@pytest.mark.parametrize("method, frame", [
    ("scale_to_annual_flow", "period_flow_annual_multiplier.csv"),
    ("scale_in_proportion", "period_flow_proportional_multiplier.csv"),
    (PEAK, "new_old_slope.csv")])
def test_a_period_without_a_scaling_factor_stops_the_run(method, frame) -> None:
    """Node n has inflow, annual_flow and peak_inflow, but the scaling frames have no factor for p2 (a fault, or a
    period without a timeline): its inflow would be 0.  A node with an annual_flow of 0 needs none."""
    provider = FlexDataProvider()
    for key, columns in {
            "input/node": {"node": ["n", "z"]}, "input/p_node_type": {"node": ["n", "z"], "type": ["balance"] * 2},
            "solve_data/node__inflow_method": {"node": ["n", "z"], "method": [method] * 2},
            "solve_data/period_in_use_set": {"period": ["p1", "p2"]}, "solve_data/time": {"time": ["t1", "t2"]},
            "input/p_node": {"node": ["n", "n", "z", "z"], "param": ["annual_flow", "peak_inflow"] * 2,
                             "value": ["100", "-9", "0", "-9"]},
            "solve_data/pdNode": {"node": ["n", "n"] * 2 + ["z"] * 2, "param": ["annual_flow", "peak_inflow"] * 2
                                  + ["annual_flow"] * 2, "period": ["p1", "p1", "p2", "p2", "p1", "p2"],
                                  "value": ["100", "-9", "100", "-9", "0", "0"]},
            "input/timeline": {"timeline": ["tl"] * 2, "step": ["t1", "t2"]},
            "solve_data/period__timeline_set": {"period": ["p1", "p2"], "timeline": ["tl", "tl"]},
            "solve_data/pt_node_inflow": {"node": ["n", "n", "z"], "time": ["t1", "t2", "t1"],
                                          "value": ["-5", "-1", "-5"]},
            "solve_data/steps_complete_solve": {"period": ["p1", "p1", "p2", "p2"],
                                                "step": ["t1", "t2"] * 2}}.items():
        provider.put(key, pl.DataFrame(columns))
    one = pl.DataFrame({"node": ["n"], "period": ["p1"], "value": ["1.5"]})
    frames = {"ptNode_inflow.csv": provider.get("solve_data/pt_node_inflow"), "new_old_slope.csv": one,
              "new_old_section.csv": one, frame: one}
    with pytest.raises(FlexToolConfigError) as err:
        check_inflow_scaling_inputs(Path("input"), Path("solve_data"), provider=provider, frames=frames)
    problems = [line for line in str(err.value).splitlines() if line.startswith("  - ")]
    assert len(problems) == 1
    assert f"node 'n', inflow_method '{method}', period 'p2': no scaling factor" in problems[0]
    both = pl.concat([one, one.with_columns(period=pl.lit("p2"))])
    check_inflow_scaling_inputs(Path("input"), Path("solve_data"), provider=provider,
                                frames={**frames, "new_old_slope.csv": both, "new_old_section.csv": both, frame: both})
