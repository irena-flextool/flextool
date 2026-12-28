"""The ``pdtNodeInflow`` derive on synthetic providers.

``pdtNodeInflow`` is the single-entity-key (``node``, no param axis)
3-branch family: (1) stochastic fold, (2) parent-period fold, (3) the
deterministic gated additive sum of the four inflow-scaling methods
(``scale_to_annual_flow``, ``scale_in_proportion``,
``scale_to_annual_and_peak_flow``, ``use_original``).  The tests pin every
branch with hand-derived values, the ``new_stepduration`` step-count factor on
the peak section, and the fan-start fallback of the fold.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.emit._period_params import derive_pdtNodeInflow
from tests.engine._fan_fold_fixture import FAN_CASES


def test_pdtNodeInflow_synthetic_branches(tmp_path):
    """A synthetic fixture exercising every differentiating branch of
    ``pdtNodeInflow``:

    Branch 3 (deterministic gated sum):

    * **scale_to_annual_flow:** ``annN`` (balance, af≠0) → pfa*pti.
    * **scale_in_proportion:** ``propN`` (balance, af≠0) → pfp*pti.
    * **scale_to_annual_and_peak_flow:** ``peakN`` (balance, af≠0 AND
      pk≠0) → slope*pti − section (signed-zero edge: under a period whose
      ``slope*pti − section == 0`` the cell must render ``"0.0"``).
    * **use_original:** ``origN`` (balance) → pti.
    * **af gated OFF (≠0.0, NOT is_not_null):** ``zeroAfN`` authors
      ``pdNode_af == 0.0`` AND a ``scale_to_annual_flow`` method → the
      term gates OFF → 0.0 (a real 0.0 key must NOT pass).
    * **non-balance-union → 0.0 floor:** ``nonBalN`` has a method + pti but
      is NOT in the balance union → 0.0.
    * **no_inflow excluded:** ``noInfN`` has method ``no_inflow`` → it must
      be ABSENT from the output domain entirely.

    Branches 1/2 (the fold):

    * **multi-term stoch fold:** ``stochN`` (stochastic) under ``d1`` has a
      ``pbt_node_inflow`` row hit by TWO ``(tb, ts)`` combos → summed
      (multi-term ⇒ genuine tier probe).
    * **stoch fall-through (branch-1 miss → branch-2 hit):** ``stochN``
      under ``dchild`` has NO branch (branch-1 miss) but its ``b1`` value
      is reached via the parent ``pA`` → branch-2 fold.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    # node domain (entity-major order preserved).  noInfN is no_inflow →
    # excluded; the rest are eligible.
    put("input", "node", pl.DataFrame({
        "node": ["annN", "propN", "peakN", "origN", "zeroAfN",
                 "nonBalN", "stochN", "noInfN"],
    }))
    # inflow methods (single-valued per node).
    put("solve_data", "node__inflow_method", pl.DataFrame({
        "node": ["annN", "propN", "peakN", "origN", "zeroAfN",
                 "nonBalN", "noInfN"],
        "method": ["scale_to_annual_flow", "scale_in_proportion",
                   "scale_to_annual_and_peak_flow", "use_original",
                   "scale_to_annual_flow", "use_original", "no_inflow"],
    }))
    # balance union: everyone EXCEPT nonBalN (and stochN, which folds).
    put("solve_data", "nodeBalance", pl.DataFrame({
        "node": ["annN", "propN", "peakN", "origN", "zeroAfN"],
    }))
    put("solve_data", "nodeBalancePeriod", pl.DataFrame({
        "node": [],
    }, schema={"node": pl.Utf8}))

    # ptNode_inflow: (node, time, value) → pti.
    put("solve_data", "ptNode_inflow", pl.DataFrame({
        "node": ["annN", "propN", "peakN", "origN", "zeroAfN", "nonBalN"],
        "time": ["t1", "t1", "t1", "t1", "t1", "t1"],
        "value": [2.0, 3.0, 5.0, 9.0, 4.0, 11.0],
    }))
    # pdNode: (node, param, period, value).  af for ann/prop/peak ≠0;
    # zeroAfN authors af == 0.0 (gate OFF); peakN also authors peak ≠0.
    put("solve_data", "pdNode", pl.DataFrame({
        "node": ["annN", "propN", "peakN", "peakN", "zeroAfN"],
        "param": ["annual_flow", "annual_flow", "annual_flow",
                  "peak_inflow", "annual_flow"],
        "period": ["d1", "d1", "d1", "d1", "d1"],
        "value": [100.0, 100.0, 100.0, 7.0, 0.0],
    }))
    # period_flow_annual_multiplier: (node, period, value) → pfa.
    put("solve_data", "period_flow_annual_multiplier", pl.DataFrame({
        "node": ["annN"], "period": ["d1"], "value": [1.5]}))
    # period_flow_proportional_multiplier: (node, period, value) → pfp.
    put("solve_data", "period_flow_proportional_multiplier", pl.DataFrame({
        "node": ["propN"], "period": ["d1"], "value": [2.0]}))
    # new_old_slope / new_old_section: (node, period, value).  peakN under
    # d1: slope*pti − section = 4*5 − 20 = 0.0 (signed-zero edge → "0.0").
    put("solve_data", "new_old_slope", pl.DataFrame({
        "node": ["peakN"], "period": ["d1"], "value": [4.0]}))
    put("solve_data", "new_old_section", pl.DataFrame({
        "node": ["peakN"], "period": ["d1"], "value": [20.0]}))

    # --- fold inputs (branches 1/2) for stochN ---------------------------
    # pbt_node_inflow: (node, branch, time_start, time, value).  stochN b1
    # under d1 hit by TWO (tb, ts) combos (b1×s1, b1×s2) → multi-term
    # stoch sum 5+5 = 10.  b1 also reached via parent pA under dchild.
    put("solve_data", "pbt_node_inflow", pl.DataFrame({
        "node": ["stochN", "stochN"],
        "branch": ["b1", "b1"],
        "time_start": ["s1", "s2"],
        "time": ["t1", "t1"],
        "value": [5.0, 5.0],
    }))
    # first_timesteps: (period, time_start) → ts_for_d.  d1 has TWO starts
    # (s1, s2) → the stoch fold sums two terms; dchild has s1.
    put("solve_data", "first_timesteps", pl.DataFrame({
        "period": ["d1", "d1", "dchild"],
        "time_start": ["s1", "s2", "s1"]}))
    # Every period is a fan period whose fan start is its own first step (its tiers stay [own]); without
    # these rows each period would lie before the reveal, where only the solve's start is read (item 250).
    put("solve_data", "branch_time_start", pl.DataFrame({
        "period": ["d1", "dchild"], "step": ["s1", "s1"], "read_first": ["own", "own"]}))
    # solve_branch__time_branch: (period, branch) → tb_for_d.  d1 has b1;
    # dchild has NONE (forces stochN's stoch fall-through); parent pA has b1.
    put("solve_data", "solve_branch__time_branch", pl.DataFrame({
        "period": ["d1", "pA"],
        "branch": ["b1", "b1"]}))
    # period__branch: read key_col=1 → pe_for_d[dchild] = [pA].
    put("solve_data", "period__branch", pl.DataFrame({
        "parent": ["pA"], "child": ["dchild"]}))
    # Stochastic group holding stochN.
    put("input", "group__node", pl.DataFrame({
        "group": ["g_node"], "node": ["stochN"]}))
    put("input", "groupIncludeStochastics", pl.DataFrame({
        "group": ["g_node"]}))

    # steps_in_use: (period, time).  Two periods d1, dchild (single time
    # t1 each) so the fold + branch-3 cells coexist.
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": ["d1", "dchild"], "time": ["t1", "t1"]}))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"

    df = derive_pdtNodeInflow(inp, sdd, provider=provider)

    # Every differentiating branch landed where expected.
    # (node, period) -> value-string (time is constant "t1").
    leg = {(r[0], r[1]): r[3] for r in df.iter_rows()}
    assert ("noInfN", "d1") not in leg, (
        "no_inflow node leaked into the domain")  # excluded
    assert leg[("annN", "d1")] == repr(1.5 * 2.0), leg     # pfa*pti
    assert leg[("propN", "d1")] == repr(2.0 * 3.0), leg    # pfp*pti
    # peakN: slope*pti − section = 4*5 − 20 = 0.0 (signed-zero → "0.0").
    assert leg[("peakN", "d1")] == repr(0.0), leg
    assert leg[("origN", "d1")] == repr(9.0), leg          # pti
    assert leg[("zeroAfN", "d1")] == repr(0.0), leg        # af==0 → gated
    assert leg[("nonBalN", "d1")] == repr(0.0), leg        # non-balance
    assert leg[("stochN", "d1")] == repr(10.0), leg        # stoch sum 5+5
    assert leg[("stochN", "dchild")] == repr(5.0), leg     # fall-thru b2


def test_pdtNodeInflow_new_step_base_steps(tmp_path):
    """A solve with ``new_stepduration`` whose steps t1, t3 combine two original steps each: the peak term is
    ``slope · pti − section · n(t)`` (n = 2).  By hand: t1: 4 · 5 − 20 · 2 = −20, t3: 4 · 15 − 20 · 2 = 20."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    put("input", "node", pl.DataFrame({"node": ["peakN"]}))
    put("solve_data", "node__inflow_method", pl.DataFrame({
        "node": ["peakN"], "method": ["scale_to_annual_and_peak_flow"]}))
    put("solve_data", "nodeBalance", pl.DataFrame({"node": ["peakN"]}))
    put("solve_data", "nodeBalancePeriod", pl.DataFrame({"node": []}, schema={"node": pl.Utf8}))
    put("solve_data", "ptNode_inflow", pl.DataFrame({
        "node": ["peakN", "peakN"], "time": ["t1", "t3"], "value": [5.0, 15.0]}))
    put("solve_data", "pdNode", pl.DataFrame({
        "node": ["peakN", "peakN"], "param": ["annual_flow", "peak_inflow"],
        "period": ["d1", "d1"], "value": [100.0, 7.0]}))
    put("solve_data", "new_old_slope", pl.DataFrame({"node": ["peakN"], "period": ["d1"], "value": [4.0]}))
    put("solve_data", "new_old_section", pl.DataFrame({"node": ["peakN"], "period": ["d1"], "value": [20.0]}))
    put("solve_data", "new_step_base_steps", pl.DataFrame({
        "time": ["t1", "t2", "t3", "t4"], "new_step": ["t1", "t1", "t3", "t3"], "value": [2.0] * 4}))
    put("solve_data", "steps_in_use", pl.DataFrame({"period": ["d1", "d1"], "time": ["t1", "t3"]}))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"
    df = derive_pdtNodeInflow(inp, sdd, provider=provider)
    got = {r[2]: r[3] for r in df.iter_rows()}
    assert got == {"t1": repr(-20.0), "t3": repr(20.0)}, got


@pytest.mark.parametrize("case", FAN_CASES)
def test_pdtNodeInflow_fan_start_fallback(case, tmp_path):
    """Items 228 / 255: a non-empty ``fan_for_d`` (``branch_time_start``) -- each fold cell reads the forecast at
    the fan start (``read_first`` = ``fan``, as every solve writes it; a cell it does not cover that a later
    forecast does is an input error), or at its period's own first step first in a frame that says
    ``own`` -- values hand-derived in
    :mod:`tests.engine._fan_fold_fixture` (a cell without a fold value takes branch 3: 0.0 here)."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from tests.engine._fan_fold_fixture import (
        STEPS, expected_fold, fan_case, pbt_frame, put_fan_scaffold, uncovered_error)

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    rolling, rows = fan_case(case)
    put_fan_scaffold(put, rolling=rolling)
    put("solve_data", "pbt_node_inflow", pbt_frame({"node": "entity"}, rows=rows))
    put("input", "node", pl.DataFrame({"node": ["X", "Y"]}))
    put("input", "group__node", pl.DataFrame({"group": ["g"], "node": ["X"]}))

    inp, sdd = tmp_path / "input", tmp_path / "solve_data"
    if case == "uncovered":
        with pytest.raises(FlexToolConfigError, match=uncovered_error("node 'Y'", "inflow")):
            derive_pdtNodeInflow(inp, sdd, provider=provider)
        return
    df = derive_pdtNodeInflow(inp, sdd, provider=provider)
    leg = {(r[0], r[1], r[2]): r[3] for r in df.iter_rows()}
    for e in ("X", "Y"):
        for d, t in STEPS:
            assert leg[(e, d, t)] == repr(expected_fold(rolling).get((e, d, t), 0.0)), (e, d, t, leg)


def test_pdtNodeInflow_last_row_and_missing_values(tmp_path):
    """``use_original``: the last of two rows of a step counts, and a step without a readable value has no inflow."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()
    for key, columns, rows in (
            ("input/node", ["node"], [("n",)]),
            ("solve_data/nodeBalance", ["node"], [("n",)]),
            ("solve_data/node__inflow_method", ["node", "method"], [("n", "use_original")]),
            ("solve_data/steps_in_use", ["period", "time"], [("p1", "t1"), ("p1", "t2"), ("p1", "t3")]),
            ("solve_data/ptNode_inflow", ["node", "time", "value"], [("n", "t1", "-5.0"), ("n", "t1", "-6.0"),
                                                                     ("n", "t3", None)])):
        provider.put(key, pl.DataFrame(rows, schema=columns, orient="row"))
    df = derive_pdtNodeInflow(tmp_path / "input", tmp_path / "solve_data", provider=provider)
    assert df.rows() == [("n", "p1", "t1", "-6.0"), ("n", "p1", "t2", "0.0"), ("n", "p1", "t3", "0.0")]
