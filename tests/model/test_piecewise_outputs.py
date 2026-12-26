"""The written results of piecewise_linear units and the post-solve warning W5 (design §5.1, chunk 4).

The oracle cases (``specs/piecewise_efficiency_oracle.md``) are solved as in ``test_piecewise_oracles.py`` and their
results written (parquet) the way the run does.  Expected values are the oracle's hand calculation (exact fractions; rtol 1e-7):

* O1 (thermal, integer online): the fuel input per step 1450/9, 3025/9, 10000/21 MWh, the output 60 / 130 / 200 MW,
  the units online 1, 2, 2; the CO2 of the period 0.2 t/MWh × Σq × 2920 = 0.2 · 61325/63 · 2920 t, the fuel cost
  10 CUR/MWh · Σq · 2920 / 1e6 M CUR (the step weight 2920 of oracle §0.1).  No W5 (the fuel has a price).
* O3 (disposal): W5 for E — 3 steps above the curve, the largest 1220/77 MWh, the total 3660/77 MWh (oracle §9; the
  step of the largest is a tie over t01-t03, §0.2: not asserted).
* O3-c (flat curve = constant efficiency): no W5 (single-line units keep the equality).
* O3 coarse: O3 on four 1-h steps with power_bal and h2 in a group with ``new_stepduration`` 2 h, so E is coarse:
  one flow per 2-h step (60 MW in, 30 MW out, a rate over the step).  The excess 60 − 3400/77 = 1220/77 MW is in
  each of the 4 fine steps: W5 counts 4 steps, the largest 1220/77 MWh (1 h), the total 4 × 1220/77 = 4880/77 MWh.
  Read at the coarse steps' first fine steps only, it would count 2 steps and a total of 2440/77.
* O3 delayed: O3 with ``delay`` 1 h on E and the power surplus 60 / 50 / 55 MW in t01 / t02 / t03, all of it
  taken by E (curtailment costs 1000).  The period is held whole, so the delay wraps: the sink steps t01 / t02 / t03
  get the input of t03 / t01 / t02, q = 55 / 60 / 50 MW, against the need 3400/77 MW of the 30 MW output.  The
  excess 835/77, 1220/77, 450/77 MW: W5 counts 3 steps, the largest 1220/77 MWh at t02, the total 2505/77 MWh.
"""
from __future__ import annotations

import logging
import warnings
from fractions import Fraction as Fr

import pandas as pd
import pytest

from tests.db_utils import b64
from tests.model._piecewise_oracle_db import balance_node, make_oracle_db, merge, time_settings, unit
from tests.model.test_piecewise_oracles import CASES, E_CURVE, _pw

pytestmark = pytest.mark.solver

RTOL = 1e-7
_W5_LOGGER = "flextool.warnings"  # flextool.run_warnings.LOGGER_NAME: the W-0531 line and its debug details
_RUNS: dict = {}


def _o3_coarse() -> tuple:
    """O3 on four 1-h steps, its two balance nodes in a group with ``new_stepduration`` 2 h (module docstring)."""
    group = ([["group", "two_h", None], ["group__node", ["two_h", "power_bal"], None],
              ["group__node", ["two_h", "h2"], None]],
             [["group", "two_h", "new_stepduration", b64(2.0)]])
    return merge(time_settings(4, ["p2030"]), group,
                 balance_node("power_bal", 60.0, penalty_down=1000.0, penalty_up=10000.0),
                 balance_node("h2", -30.0, penalty_down=1000.0, penalty_up=10000.0),
                 unit("E", ["power_bal"], ["h2"], _pw(E_CURVE, existing=b64(100.0))))


def _o3_delayed() -> tuple:
    """O3 on three 1-h steps with a 1-h ``delay`` on E and the surplus 60 / 50 / 55 MW (module docstring)."""
    return merge(time_settings(3, ["p2030"]),
                 balance_node("power_bal", {"t01": 60.0, "t02": 50.0, "t03": 55.0},
                              penalty_down=1000.0, penalty_up=10000.0),
                 balance_node("h2", -30.0, penalty_down=1000.0, penalty_up=10000.0),
                 unit("E", ["power_bal"], ["h2"], _pw(E_CURVE, existing=b64(100.0), delay=b64(1.0))))


_CASES = {**CASES, "O3-coarse": _o3_coarse, "O3-delayed": _o3_delayed}


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch) -> None:
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _write(tmp_path_factory, name: str, *, caplog):
    """Solve the case and write its parquet results; ``(steps, parquet folder, W5 findings, W5 messages)``."""
    from flextool.engine import run_chain_from_db
    from flextool.process_outputs import calc_piecewise
    from flextool.process_outputs.write_outputs import write_outputs

    if name in _RUNS:
        return _RUNS[name]
    ents, vals = _CASES[name]()
    label = name.replace('-', '_')
    url, scen = make_oracle_db(tmp_path_factory, label, ents, vals)
    work = tmp_path_factory.mktemp(f"{label}_w")
    steps = run_chain_from_db(url, scen, work_folder=work, keep_solutions=False)
    last = next(reversed(steps.values()))
    found: list = []
    real = calc_piecewise.warn_piecewise_excess

    def spy(*args, **kwargs):
        found.extend(real(*args, **kwargs))
        return found

    caplog.clear()
    caplog.set_level(logging.DEBUG, logger=_W5_LOGGER)
    with warnings.catch_warnings(), pytest.MonkeyPatch.context() as mp:
        warnings.simplefilter("ignore")
        mp.setattr(calc_piecewise, "warn_piecewise_excess", spy)
        write_outputs(scenario_name=scen, output_location=str(work), subdir=scen, write_methods=["parquet"],
                      fallback_output_location=str(work), raw_output_dir=str(work / "output_raw"),
                      solution=last.solution, solve_name=last.solve_name,
                      flex_data=last.flex_data, flex_data_provider=last.flex_data_provider)
    messages = [r.getMessage() for r in caplog.records if r.name == _W5_LOGGER and "W-0531" in r.getMessage()]
    _RUNS[name] = (steps, work / "output_parquet" / scen, found, messages)
    return _RUNS[name]


def _column(out_dir, table: str, *key: str) -> list[float]:
    frame = pd.read_parquet(out_dir / f"{table}.parquet")
    col = str((out_dir.name, *key))
    assert col in frame.columns, f"{table}: no column {col} in {list(frame.columns)}"
    return frame[col].astype(float).to_list()


def _close(got: list[float], want: list, *, what: str) -> None:
    assert len(got) == len(want), f"{what}: {got} vs {want}"
    for g, w in zip(got, want):
        assert g == pytest.approx(float(w), rel=RTOL), f"{what}: {got} vs {want}"


def test_O1_result_tables(tmp_path_factory, caplog) -> None:
    _steps, out, found, messages = _write(tmp_path_factory, "O1", caplog=caplog)
    q = [Fr(1450, 9), Fr(3025, 9), Fr(10000, 21)]
    _close([-v for v in _column(out, "unit_inputNode_dt_ee", "G", "fuel_node")], q, what="fuel input [MW]")
    _close(_column(out, "unit_outputNode_dt_ee", "G", "elec"), [60, 130, 200], what="output [MW]")
    _close(_column(out, "unit_online_dt_e", "G"), [1, 2, 2], what="units online")
    _close(_column(out, "process_co2_d_eee", "unit", "G", "fuel", "fuel_node"), [Fr(2, 10) * sum(q) * 2920],
           what="CO2 [t]")
    cost = pd.read_parquet(out / "cost_unit_annualized_d_ec.parquet")
    _close(cost[str((out.name, "commodity_cost"))].astype(float).to_list(), [10 * sum(q) * 2920 / Fr(10**6)],
           what="fuel cost [M CUR]")
    assert found == [] and messages == []


def test_W5_O3_input_above_the_curve(tmp_path_factory, caplog) -> None:
    _steps, _out, found, messages = _write(tmp_path_factory, "O3", caplog=caplog)
    assert [f.unit for f in found] == ["E"]
    f = found[0]
    assert f.steps == 3
    _close([f.largest, f.total], [Fr(1220, 77), Fr(3660, 77)], what="largest, total [MWh]")
    assert len(messages) == 2, messages
    assert messages[0] == "Warning: piecewise unit used more input than its curve needs ('E') [W-0531]"
    msg = messages[1]
    assert msg.startswith(f"W-0531 E: 3 time steps (largest {float(Fr(1220, 77)):.4g} MWh in p2030/")
    assert msg.endswith(f"total {float(Fr(3660, 77)):.4g} MWh)")


def test_W5_coarse_unit_counts_every_fine_step(tmp_path_factory, caplog) -> None:
    steps, _out, found, _messages = _write(tmp_path_factory, "O3-coarse", caplog=caplog)
    fd = next(iter(steps.values())).flex_data
    assert fd.process_coarse_step is not None and "E" in set(fd.process_coarse_step["p"].cast(str).to_list())
    assert [f.unit for f in found] == ["E"]
    f = found[0]
    assert f.steps == 4
    _close([f.largest, f.total], [Fr(1220, 77), Fr(4880, 77)], what="largest, total [MWh]")


def test_W5_delayed_unit_measures_the_input_at_the_sink_step(tmp_path_factory, caplog) -> None:
    _steps, _out, found, _messages = _write(tmp_path_factory, "O3-delayed", caplog=caplog)
    assert [f.unit for f in found] == ["E"]
    f = found[0]
    assert f.steps == 3
    assert f.at == ("p2030", "t02")
    _close([f.largest, f.total], [Fr(1220, 77), Fr(2505, 77)], what="largest, total [MWh]")


def test_W5_not_for_the_flat_curve_O3_c(tmp_path_factory, caplog) -> None:
    steps, _out, found, messages = _write(tmp_path_factory, "O3-c", caplog=caplog)
    fd = next(iter(steps.values())).flex_data
    assert fd.process_piecewise is None or fd.process_piecewise.height == 0
    assert found == [] and messages == []
