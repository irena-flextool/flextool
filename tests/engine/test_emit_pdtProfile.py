"""The ``pdtProfile`` derive on synthetic providers.

``pdtProfile`` is the single-entity-key (``profile``, no param axis)
inline 5-branch cascade: (1) stochastic fold, (2) parent-period fold,
(3) ``pt_profile[(profile, time)]``, (4) ``p_profile[profile]``, (5)
literal ``0.0``.  A profile is stochastic when a process, node or
process-node of a stochastic group references it.  The tests pin every
branch with hand-derived values and the fan-start fallback of the fold.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.emit._period_params import derive_pdtProfile
from tests.engine._fan_fold_fixture import FAN_CASES, SPLIT_CASES


def test_pdtProfile_synthetic_fold_and_cascade(tmp_path):
    """A synthetic fixture exercising every differentiating branch of
    ``pdtProfile`` plus the process+node stochastic UNION:

    * **Stoch branch-sum (multi-term):** ``solarA`` (stoch via a
      stochastic PROCESS) under ``d1`` sums two DISTINCT branches
      ``b1``+``b2`` of its ``pbt_profile`` → 1+2 = 3.0.
    * **Stoch fall-through + multi-parent:** ``solarA`` is
      stochastic but has no branch under ``dchild`` (branch-1 miss) →
      falls through to the branch-2 parent fold; its ``b1`` value is
      reached via BOTH parents ``pA``/``pB`` → summed once per parent
      → 1+1 = 2.0.
    * **Multi-parent multiplicity (non-stoch):** ``windB`` (non-stoch)
      has a single ``(b1, s1, t1)`` pbt value shared by two parents
      ``pA``/``pB`` of ``dchild`` → summed ONCE PER PARENT = 20.0; under
      ``d1`` (no parent mapping) it folds to nothing → falls to 0.0.
    * **pt branch (3):** ``loadC`` has a ``pt_profile`` value → 7.0.
    * **p branch (4):** ``loadD`` has only a scalar ``p_profile`` → 0.5.
    * **literal 0.0 (5):** ``loadE`` resolves nowhere → 0.0.
    * **process+node UNION:** ``solarA`` reached via a stochastic
      PROCESS (``process__profile``), ``hydroN`` via a stochastic NODE
      (``node__profile``), ``coGenP`` via a stochastic process_node
      (``process__node__profile``); all three must be in ``stoch_profile``
      so their pbt rows fold in.  ``hydroN``/``coGenP`` also fall through
      to the multi-parent branch-2 fold under ``dchild`` (4→8, 6→12),
      exercising the stoch fall-through on the node/process_node UNION
      members too.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    # pbt_profile: (profile, branch, time_start, time, value) — 4-tuple key
    # (profile, tb, ts, t).  solarA: TWO DISTINCT branches b1=1, b2=2
    # under d1 (stoch sum → 3); b1 reached via parents pA/pB under dchild
    # (fall-through, multi-parent → 1+1 = 2).  windB: b1=10 shared by
    # pA/pB.  hydroN / coGenP each one branch (stoch via node /
    # process_node UNION).
    put("solve_data", "pbt_profile", pl.DataFrame({
        "profile": ["solarA", "solarA", "windB", "hydroN", "coGenP"],
        "branch": ["b1", "b2", "b1", "b1", "b1"],
        "time_start": ["s1", "s1", "s1", "s1", "s1"],
        "time": ["t1", "t1", "t1", "t1", "t1"],
        "value": [1.0, 2.0, 10.0, 4.0, 6.0],
    }))
    # pt_profile: (profile, time, value).
    put("solve_data", "pt_profile", pl.DataFrame({
        "profile": ["loadC"],
        "time": ["t1"],
        "value": [7.0],
    }))
    # p_profile: (profile, value).
    put("input", "p_profile", pl.DataFrame({
        "profile": ["loadD"],
        "value": [0.5],
    }))
    # profile.csv domain — entity-major order preserved.
    put("input", "profile", pl.DataFrame({
        "profile": ["solarA", "windB", "hydroN", "coGenP",
                    "loadC", "loadD", "loadE"],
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
    # stoch fall-through for solarA).
    put("solve_data", "solve_branch__time_branch", pl.DataFrame({
        "period": ["d1", "d1", "pA", "pB"],
        "branch": ["b1", "b2", "b1", "b1"]}))
    # period__branch: read with key_col=1 → pe_for_d[child] = [parent].
    put("solve_data", "period__branch", pl.DataFrame({
        "parent": ["pA", "pB"], "child": ["dchild", "dchild"]}))
    # Stochastic groups: g_proc holds the stochastic process, g_node the
    # stochastic node.
    put("input", "group__process", pl.DataFrame({
        "group": ["g_proc"], "process": ["procX"]}))
    put("input", "group__node", pl.DataFrame({
        "group": ["g_node"], "node": ["nodeY"]}))
    put("input", "groupIncludeStochastics", pl.DataFrame({
        "group": ["g_proc", "g_node"]}))
    # process__profile__profile_method: procX (stoch) refs solarA → UNION.
    put("input", "process__profile__profile_method", pl.DataFrame({
        "process": ["procX"],
        "profile": ["solarA"],
        "profile_method": ["upper_limit"]}))
    # node__profile__profile_method: nodeY (stoch) refs hydroN → UNION.
    put("input", "node__profile__profile_method", pl.DataFrame({
        "node": ["nodeY"],
        "profile": ["hydroN"],
        "profile_method": ["upper_limit"]}))
    # process__node__profile__profile_method: procX (stoch) col0, profile
    # in col2 → coGenP → UNION.
    put("input", "process__node__profile__profile_method", pl.DataFrame({
        "process": ["procX"],
        "node": ["nodeZ"],
        "profile": ["coGenP"],
        "profile_method": ["upper_limit"]}))
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": ["d1", "dchild"], "time": ["t1", "t1"]}))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"

    df = derive_pdtProfile(inp, sdd, provider=provider)

    # Every differentiating branch landed where expected.
    # (profile, period) -> value-string (time is constant "t1").
    leg = {(r[0], r[1]): r[3] for r in df.iter_rows()}
    assert leg[("solarA", "d1")] == repr(3.0), leg       # stoch sum (1+2)
    assert leg[("solarA", "dchild")] == repr(2.0), leg   # fall-thru+2 par
    assert leg[("windB", "d1")] == repr(0.0), leg        # no parent → 0.0
    assert leg[("windB", "dchild")] == repr(20.0), leg   # multi-parent
    assert leg[("hydroN", "d1")] == repr(4.0), leg       # stoch via node
    assert leg[("hydroN", "dchild")] == repr(8.0), leg   # node fall-thru
    assert leg[("coGenP", "d1")] == repr(6.0), leg       # stoch via p_n_p
    assert leg[("coGenP", "dchild")] == repr(12.0), leg  # p_n_p fall-thru
    assert leg[("loadC", "d1")] == repr(7.0), leg        # pt branch
    assert leg[("loadD", "d1")] == repr(0.5), leg        # p branch
    assert leg[("loadE", "d1")] == repr(0.0), leg        # literal 0.0


@pytest.mark.parametrize("case", FAN_CASES + SPLIT_CASES)
def test_pdtProfile_fan_start_fallback(case, tmp_path):
    """Items 228 / 255: a non-empty ``fan_for_d`` (``branch_time_start``) -- each fold cell reads the forecast at
    the fan start (``read_first`` = ``fan``, as every solve writes it; a cell it does not cover that a later
    forecast does is an input error), or at its period's own first step first in a frame that says
    ``own`` -- values hand-derived in
    :mod:`tests.engine._fan_fold_fixture` (profile ``X`` is stochastic through its process ``px``)."""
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
    put("solve_data", "pbt_profile", pbt_frame({"profile": "entity"}, rows=rows))
    put("input", "profile", pl.DataFrame({"profile": ["X", "Y"]}))
    put("input", "group__process", pl.DataFrame({"group": ["g"], "process": ["px"]}))
    put("input", "process__profile__profile_method", pl.DataFrame({
        "process": ["px", "py"], "profile": ["X", "Y"], "method": ["upper_limit", "upper_limit"]}))

    inp, sdd = tmp_path / "input", tmp_path / "solve_data"
    if case in ("uncovered", "split_uncovered"):
        with pytest.raises(FlexToolConfigError, match=(split_uncovered_error("profile 'X'", "profile") if split
                                                else uncovered_error("profile 'Y'", "profile"))):
            derive_pdtProfile(inp, sdd, provider=provider)
        return
    df = derive_pdtProfile(inp, sdd, provider=provider)
    leg = {(r[0], r[1], r[2]): r[3] for r in df.iter_rows()}
    for e in ("X", "Y"):
        for d, t in (SPLIT_STEPS if split else STEPS):
            want = EXPECTED_SPLIT if split else expected_fold(rolling)
            assert leg[(e, d, t)] == repr(want.get((e, d, t), 0.0)), (e, d, t, leg)
