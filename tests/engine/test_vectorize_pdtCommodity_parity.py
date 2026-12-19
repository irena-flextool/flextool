"""Byte-parity gate for the vectorized ``pdtCommodity`` derive.

Tier A (design §1): the vectorized
``derive_pdtCommodity_vectorized`` must produce a frame BYTE-IDENTICAL to
the legacy per-cell-loop ``derive_pdtCommodity`` on BOTH fixtures:

* ``fullYear``                     — rolling, non-stochastic.
* ``2_day_stochastic_dispatch``    — stochastic.

``pdtCommodity`` is the stochastic + parent-period fold of
``pbt_commodity`` followed by the inline cascade (``pt_commodity`` →
``pd_commodity`` → ``p_commodity`` → ``0.0``); neither fixture has a
stochastic-time price, so the fold case is the synthetic one below.

The Provider is reconstructed by globbing EVERY CSV in ``work/input``
and ``work/solve_data`` and dual-registering each under both the
parent-qualified key (``solve_data/<stem>``) and the bare ``<stem>``
key (design §6 / S6 — glob, do not under-register).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from flextool.engine.preprocess.emit._period_params import (
    derive_pdtCommodity,
    derive_pdtCommodity_vectorized,
)


def _provider_from_workdir(workdir: Path):
    """Reconstruct a Provider from every CSV in input/ + solve_data/.

    Dual-registers each frame under ``"<parent>/<stem>"`` AND the bare
    ``"<stem>"`` key so both ``_provider_key``-qualified lookups and any
    bare lookup resolve.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()
    for parent in ("input", "solve_data"):
        d = workdir / parent
        if not d.is_dir():
            continue
        for csv_path in sorted(d.glob("*.csv")):
            try:
                df = pl.read_csv(csv_path)
            except Exception:
                continue
            stem = csv_path.stem
            provider.put(f"{parent}/{stem}", df)
            provider.put(stem, df)
    return provider


_CASES = [
    ("fullYear", "main"),
    ("2_day_stochastic_dispatch", "stochastic"),
]


@pytest.mark.parametrize("scenario,db_fixture", _CASES)
def test_vectorized_pdtCommodity_matches_legacy(
    scenario, db_fixture, scenario_workdir,
):
    work = scenario_workdir(scenario, db_fixture=db_fixture)
    p = _provider_from_workdir(work)
    inp = work / "input"
    sdd = work / "solve_data"

    df_legacy = derive_pdtCommodity(inp, sdd, provider=p)
    df_vec = derive_pdtCommodity_vectorized(inp, sdd, provider=p)

    # A fixture with an empty commodity domain produces 0 rows; parity at
    # 0 rows is still valid parity, so no height assertion is forced.

    # Tier A — strict byte-parity.
    assert df_vec.equals(df_legacy), (
        f"{scenario}: vectorized pdtCommodity != legacy (Tier-A byte "
        f"parity). legacy {df_legacy.shape}, vec {df_vec.shape}"
    )


def test_vectorized_pdtCommodity_branch_period_inherits_anchor_pd(tmp_path):
    """A stochastic branch period without a ``pd_commodity`` row of its own
    takes its anchor period's (#55), in both twins; time-first still holds:

    * ``coal``: anchor ``pd`` 17 → ``d1_b`` gets 17, not the ``p`` scalar 16
      it got before (non-vacuous).
    * ``gas``: ``d1_b`` authors its own ``pd`` (8) → it wins.
    * ``oil``: ``pt`` at ``t2`` (40) beats the inherited ``pd`` (30) in
      ``d1_b`` as in ``d1``.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    put("input", "commodity", pl.DataFrame({"commodity": ["coal", "gas", "oil"]}))
    put("solve_data", "period__branch", pl.DataFrame({
        "period": ["d1", "d1"], "branch": ["d1", "d1_b"]}))
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": ["d1", "d1", "d1_b", "d1_b"],
        "time": ["t1", "t2", "t1", "t2"]}))
    put("input", "pd_commodity", pl.DataFrame({
        "commodity": ["coal", "gas", "gas", "oil"], "param": ["price"] * 4,
        "period": ["d1", "d1", "d1_b", "d1"], "value": [17.0, 6.0, 8.0, 30.0]}))
    put("solve_data", "pt_commodity", pl.DataFrame({
        "commodity": ["oil"], "param": ["price"], "time": ["t2"], "value": [40.0]}))
    put("input", "p_commodity", pl.DataFrame({
        "commodity": ["coal"], "param": ["price"], "value": [16.0]}))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"
    df_legacy = derive_pdtCommodity(inp, sdd, provider=provider)
    df_vec = derive_pdtCommodity_vectorized(inp, sdd, provider=provider)

    leg = {(r[0], r[2], r[3]): r[4] for r in df_legacy.iter_rows()}
    assert leg[("coal", "d1_b", "t1")] == leg[("coal", "d1", "t1")] == repr(17.0), leg
    assert leg[("coal", "d1_b", "t1")] != repr(16.0), "branch period still on the p scalar"
    assert leg[("gas", "d1", "t1")] == repr(6.0), leg
    assert leg[("gas", "d1_b", "t1")] == repr(8.0), leg
    assert leg[("oil", "d1_b", "t1")] == repr(30.0), leg
    assert leg[("oil", "d1_b", "t2")] == leg[("oil", "d1", "t2")] == repr(40.0), leg
    assert df_vec.equals(df_legacy), (
        f"branch-period pd_commodity: vectorized != legacy.\n"
        f"legacy:\n{df_legacy}\nvec:\n{df_vec}")


def test_vectorized_pdtCommodity_stochastic_fold(tmp_path):
    """A stochastic-time price (``pbt_commodity``), in both twins:

    * ``coal`` has a node in an ``include_stochastics`` group: each forecast period reads its own branch
      (``d1_a`` 40, ``d1_b`` 20) and the anchor ``d1`` its realized branch ``r`` (30).
    * ``gas`` has no such node: every period reads the realized branch (30), not its scalar 9.
    * ``oil`` has no stochastic value: its scalar 7 everywhere.
    * ``lad`` has a price ladder: its stochastic-time price (a forecast left out, which would otherwise be an
      error) is not read, so its scalar 5 stays.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    periods = ["d1", "d1_a", "d1_b"]
    put("input", "commodity", pl.DataFrame({"commodity": ["coal", "gas", "oil", "lad"]}))
    put("solve_data", "commodity_with_ladder", pl.DataFrame({"commodity": ["lad"]}))
    put("input", "commodity__node", pl.DataFrame({"commodity": ["coal", "gas"], "node": ["coal_n", "gas_n"]}))
    put("input", "group__node", pl.DataFrame({"group": ["sg", "other"], "node": ["coal_n", "gas_n"]}))
    put("input", "groupIncludeStochastics", pl.DataFrame({"group": ["sg"]}))
    put("input", "p_commodity", pl.DataFrame({
        "commodity": ["gas", "oil", "lad"], "param": ["price"] * 3, "value": [9.0, 7.0, 5.0]}))
    put("solve_data", "period__branch", pl.DataFrame({"period": ["d1"] * 3, "branch": periods}))
    put("solve_data", "solve_branch__time_branch", pl.DataFrame({"period": periods, "branch": ["r", "a", "b"]}))
    put("solve_data", "first_timesteps", pl.DataFrame({"period": periods, "step": ["t1"] * 3}))
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": [d for d in periods for _ in (1, 2)], "time": ["t1", "t2"] * 3}))
    price = {"a": 40.0, "b": 20.0, "r": 30.0}
    rows = [(c, "price", b, "t1", t, v) for c in ("coal", "gas") for b, v in price.items() for t in ("t1", "t2")]
    rows += [("lad", "price", "a", "t1", t, 50.0) for t in ("t1", "t2")]
    put("solve_data", "pbt_commodity", pl.DataFrame(rows, orient="row", schema=[
        "commodity", "commodityParam", "branch", "time_start", "time", "pbt_commodity"]))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"
    df_legacy = derive_pdtCommodity(inp, sdd, provider=provider)
    df_vec = derive_pdtCommodity_vectorized(inp, sdd, provider=provider)

    got = {(r[0], r[2], r[3]): r[4] for r in df_legacy.iter_rows()}
    want = {"d1": 30.0, "d1_a": 40.0, "d1_b": 20.0}
    for t in ("t1", "t2"):
        for d in periods:
            assert got[("coal", d, t)] == repr(want[d]), (d, t, got)
            assert got[("gas", d, t)] == repr(30.0), (d, t, got)
            assert got[("oil", d, t)] == repr(7.0), (d, t, got)
            assert got[("lad", d, t)] == repr(5.0), (d, t, got)
    assert df_vec.equals(df_legacy), (
        f"stochastic pdtCommodity: vectorized != legacy.\nlegacy:\n{df_legacy}\nvec:\n{df_vec}")
