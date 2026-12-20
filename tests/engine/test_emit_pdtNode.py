"""The ``pdtNode`` derive on synthetic providers.

The cascade (``PdtLookup``, time-first): stochastic fold → parent-period
fold → ``pdt`` → ``pt`` → ``pd`` → ``p`` → def1 {availability} → 1.0 →
class default (param) → 0.0.  The tests pin every branch with hand-derived
values, the branch-period inheritance of the anchor's ``pd`` / ``pdt`` rows,
and the fan-start fallback of the fold.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.emit._pdt_params import derive_pdtNode
from tests.engine._fan_fold_fixture import FAN_CASES, SPLIT_CASES


def test_pdtNode_synthetic_fold_and_cascade(tmp_path):
    """A synthetic fixture that exercises every differentiating branch of
    ``pdtNode``:

    * **Stoch fold (branch 1):** ``riverA`` (stochastic) under ``d1``
      sums two branches ``b1``+``b2`` of its ``inflow`` pbt → 1+2 = 3.0.
    * **Stoch fall-through:** ``riverA`` is stochastic but has
      no branch under ``dchild`` (branch-1 miss) → falls through to the
      branch-2 parent fold → 2.0.
    * **Multi-parent multiplicity:** ``riverB`` (non-stoch) has a
      single ``(b1, s1, t1)`` pbt value shared by two parents
      ``pA``/``pB`` of ``dchild`` → summed ONCE PER PARENT = 20.0.
    * **time-first (branch 3 before 4):** ``lake.storage`` has BOTH a
      ``pt`` value (time-first → 7.0) and a ``pd`` value (5.0) for the
      same cell → time-first must pick ``pt`` = 7.0.
    * **``pd`` only (branch 4):** ``lake.cost`` has only a ``pd`` value
      → 9.0.
    * **``p`` (branch 5):** ``lake.eff`` has only a scalar ``p`` value
      → 0.5.
    * **def1 (branch 6):** ``lake.availability`` (∈ NODE_PARAM_DEF1)
      with no pt/pd/p → 1.0.
    * **class-default (branch 7):** ``lake.penalty`` has no pt/pd/p, is
      NOT in def1, but has a class-default → 3.14.
    * **literal 0.0 (branch 8):** ``lake.other`` resolves nowhere → 0.0.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    # pbt_node: (node, param, branch, time_start, time, value)
    put("solve_data", "pbt_node", pl.DataFrame({
        "node": ["riverA", "riverA", "riverB"],
        "param": ["inflow", "inflow", "inflow"],
        "branch": ["b1", "b2", "b1"],
        "time_start": ["s1", "s1", "s1"],
        "time": ["t1", "t1", "t1"],
        "value": [1.0, 2.0, 10.0],
    }))
    # pd_node: (node, param, period, value)
    put("input", "pd_node", pl.DataFrame({
        "node": ["lake", "lake"],
        "param": ["storage", "cost"],
        "period": ["d1", "d1"],
        "value": [5.0, 9.0],
    }))
    # pt_node: (node, param, time, value) — time-first override on storage.
    put("solve_data", "pt_node", pl.DataFrame({
        "node": ["lake"],
        "param": ["storage"],
        "time": ["t1"],
        "value": [7.0],
    }))
    # p_node: (node, param, value)
    put("input", "p_node", pl.DataFrame({
        "node": ["lake"],
        "param": ["eff"],
        "value": [0.5],
    }))
    # default_values: class-default lookup for "node" class. The reader
    # filters to the node class and yields {param: value}.
    put("input", "default_values", pl.DataFrame({
        "class": ["node", "node"],
        "parameter": ["penalty", "availability"],
        "value": [3.14, 99.0],
    }))
    # first_timesteps: (period, time_start) → ts_for_d.
    put("solve_data", "first_timesteps", pl.DataFrame({
        "period": ["d1", "dchild"], "time_start": ["s1", "s1"]}))
    # Every period is a fan period whose fan start is its own first step (its tiers stay [own]); without
    # these rows each period would lie before the reveal, where only the solve's start is read (item 250).
    put("solve_data", "branch_time_start", pl.DataFrame({
        "period": ["d1", "dchild"], "step": ["s1", "s1"], "read_first": ["own", "own"]}))
    # solve_branch__time_branch: (period, branch) → tb_for_d. d1 has 2
    # branches; parents pA/pB each have b1; dchild has NONE (forces the
    # stoch fall-through for riverA).
    put("solve_data", "solve_branch__time_branch", pl.DataFrame({
        "period": ["d1", "d1", "pA", "pB"],
        "branch": ["b1", "b2", "b1", "b1"]}))
    # period__branch: read with key_col=1 → pe_for_d[child] = [parent].
    put("solve_data", "period__branch", pl.DataFrame({
        "parent": ["pA", "pB"], "child": ["dchild", "dchild"]}))
    # group__node + groupIncludeStochastics → riverA is stochastic.
    put("input", "group__node", pl.DataFrame({
        "group": ["g"], "node": ["riverA"]}))
    put("input", "groupIncludeStochastics", pl.DataFrame({"group": ["g"]}))
    # Domain (node, param) — entity-major order preserved.
    put("solve_data", "node__TimeParam_in_use", pl.DataFrame({
        "node": ["riverA", "riverB", "lake", "lake", "lake", "lake",
                 "lake", "lake"],
        "param": ["inflow", "inflow", "storage", "cost", "eff",
                  "availability", "penalty", "other"],
    }))
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": ["d1", "dchild"], "time": ["t1", "t1"]}))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"

    df = derive_pdtNode(inp, sdd, provider=provider)

    # Every differentiating branch landed where expected.
    # (node, param, period) -> value-string (time is constant "t1").
    leg = {(r[0], r[1], r[2]): r[4] for r in df.iter_rows()}
    assert leg[("riverA", "inflow", "d1")] == repr(3.0), leg     # stoch fold
    assert leg[("riverA", "inflow", "dchild")] == repr(2.0), leg  # fall-thru
    assert leg[("riverB", "inflow", "dchild")] == repr(20.0), leg  # multi-par
    assert leg[("lake", "storage", "d1")] == repr(7.0), leg      # time-first
    assert leg[("lake", "cost", "d1")] == repr(9.0), leg         # pd only
    assert leg[("lake", "eff", "d1")] == repr(0.5), leg          # p scalar
    assert leg[("lake", "availability", "d1")] == repr(1.0), leg  # def1
    assert leg[("lake", "penalty", "d1")] == repr(3.14), leg     # class-def
    assert leg[("lake", "other", "d1")] == repr(0.0), leg        # literal 0


def test_pdtNode_branch_period_inherits_anchor_pd(tmp_path):
    """A stochastic branch period without a ``pd`` row of its own takes its
    anchor period's ``pd`` row (#55); time-first still holds:

    * ``city.penalty_up``: ``pd`` only for the anchor ``d1`` (8000) →
      ``d1_b`` gets 8000, not the class default 5000 (non-vacuous).
    * ``lake.storage``: ``pt`` 7.0 and anchor ``pd`` 5.0 → ``pt`` wins in
      ``d1_b`` as in ``d1`` (time-first, the inherited ``pd`` is below it).
    * ``lake.cost``: ``d1_b`` authors its own ``pd`` (2.0) → it wins.
    * ``lake.flow``: a genuine period x time (``pdt``) row for the anchor on
      top of a ``pd`` row AND a ``pt`` row of the same param — the pdt tier
      outranks both on the anchor, and ``d1_b`` (no pdt row of its own)
      inherits the anchor's pdt row rather than falling through to ``pt``.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    put("solve_data", "pbt_node", pl.DataFrame(schema={
        "node": pl.Utf8, "param": pl.Utf8, "branch": pl.Utf8,
        "time_start": pl.Utf8, "time": pl.Utf8, "value": pl.Float64}))
    put("input", "pd_node", pl.DataFrame({
        "node": ["city", "lake", "lake", "lake", "lake"],
        "param": ["penalty_up", "storage", "cost", "cost", "flow"],
        "period": ["d1", "d1", "d1", "d1_b", "d1"],
        "value": [8000.0, 5.0, 9.0, 2.0, 10.0],
    }))
    put("solve_data", "pt_node", pl.DataFrame({
        "node": ["lake", "lake"], "param": ["storage", "flow"], "time": ["t1", "t1"],
        "value": [7.0, 20.0]}))
    put("solve_data", "pdt_node", pl.DataFrame({
        "node": ["lake"], "param": ["flow"], "period": ["d1"], "time": ["t1"],
        "value": [30.0]}))
    put("input", "p_node", pl.DataFrame(schema={
        "node": pl.Utf8, "param": pl.Utf8, "value": pl.Float64}))
    put("input", "default_values", pl.DataFrame({
        "class": ["node"], "parameter": ["penalty_up"], "value": [5000.0]}))
    put("solve_data", "first_timesteps", pl.DataFrame({
        "period": ["d1", "d1_b"], "time_start": ["s1", "s1"]}))
    # Every period is a fan period whose fan start is its own first step (its tiers stay [own]); without
    # these rows each period would lie before the reveal, where only the solve's start is read (item 250).
    put("solve_data", "branch_time_start", pl.DataFrame({
        "period": ["d1", "d1_b"], "step": ["s1", "s1"], "read_first": ["own", "own"]}))
    put("solve_data", "solve_branch__time_branch", pl.DataFrame({
        "period": ["d1"], "branch": ["b1"]}))
    put("solve_data", "period__branch", pl.DataFrame({
        "period": ["d1", "d1"], "branch": ["d1", "d1_b"]}))
    put("input", "group__node", pl.DataFrame(schema={
        "group": pl.Utf8, "node": pl.Utf8}))
    put("input", "groupIncludeStochastics", pl.DataFrame(schema={
        "group": pl.Utf8}))
    put("solve_data", "node__TimeParam_in_use", pl.DataFrame({
        "node": ["city", "lake", "lake", "lake"],
        "param": ["penalty_up", "storage", "cost", "flow"]}))
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": ["d1", "d1_b"], "time": ["t1", "t1"]}))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"
    df = derive_pdtNode(inp, sdd, provider=provider)

    leg = {(r[0], r[1], r[2]): r[4] for r in df.iter_rows()}
    assert leg[("city", "penalty_up", "d1_b")] == repr(8000.0), leg
    assert leg[("lake", "storage", "d1")] == leg[("lake", "storage", "d1_b")] == repr(7.0), leg
    assert leg[("lake", "cost", "d1")] == repr(9.0), leg
    assert leg[("lake", "cost", "d1_b")] == repr(2.0), leg
    assert leg[("lake", "flow", "d1")] == repr(30.0), "pdt must outrank pt and pd on the anchor"
    assert leg[("lake", "flow", "d1_b")] == repr(30.0), "d1_b must inherit the anchor's pdt row, not fall through"


@pytest.mark.parametrize("case", FAN_CASES + SPLIT_CASES)
def test_pdtNode_fan_start_fallback(case, tmp_path):
    """Items 228 / 255: a non-empty ``fan_for_d`` (``branch_time_start``) -- each fold cell reads the forecast at
    the fan start (``read_first`` = ``fan``, as every solve writes it; a cell it does not cover that a later
    forecast does is an input error), or at its period's own first step first in a frame that says
    ``own`` -- values hand-derived in
    :mod:`tests.engine._fan_fold_fixture`."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from tests.engine._fan_fold_fixture import (
        EXPECTED_SPLIT, SPLIT_STEPS, STEPS, expected_fold, fan_case, pbt_frame, put_fan_scaffold,
        put_split_scaffold, split_rows, split_uncovered_error, uncovered_error)

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    # A split realization roll (flat jump, fan tails) or one of the fans.
    split = case in SPLIT_CASES
    rolling, rows = (True, split_rows(case)) if split else fan_case(case)
    put_split_scaffold(put) if split else put_fan_scaffold(put, rolling=rolling)
    put("solve_data", "pbt_node", pbt_frame({"node": "entity", "param": "cap"}, rows=rows))
    put("input", "pd_node", pl.DataFrame(schema={
        "node": pl.Utf8, "param": pl.Utf8, "period": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "pt_node", pl.DataFrame(schema={
        "node": pl.Utf8, "param": pl.Utf8, "time": pl.Utf8, "value": pl.Float64}))
    put("input", "p_node", pl.DataFrame(schema={
        "node": pl.Utf8, "param": pl.Utf8, "value": pl.Float64}))
    put("input", "default_values", pl.DataFrame(schema={
        "class": pl.Utf8, "parameter": pl.Utf8, "value": pl.Float64}))
    put("input", "group__node", pl.DataFrame({"group": ["g"], "node": ["X"]}))
    put("solve_data", "node__TimeParam_in_use", pl.DataFrame({
        "node": ["X", "Y"], "param": ["cap", "cap"]}))

    inp, sdd = tmp_path / "input", tmp_path / "solve_data"
    if case in ("uncovered", "split_uncovered"):
        with pytest.raises(FlexToolConfigError, match=(split_uncovered_error("node 'X'", "cap") if split
                                                else uncovered_error("node 'Y'", "cap"))):
            derive_pdtNode(inp, sdd, provider=provider)
        return
    df = derive_pdtNode(inp, sdd, provider=provider)
    leg = {(r[0], r[2], r[3]): r[4] for r in df.iter_rows()}
    for e in ("X", "Y"):
        for d, t in (SPLIT_STEPS if split else STEPS):
            want = EXPECTED_SPLIT if split else expected_fold(rolling)
            assert leg[(e, d, t)] == repr(want.get((e, d, t), 0.0)), (e, d, t, leg)
