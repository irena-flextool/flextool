"""The ``pdtGroup`` derive: a branch period inherits its anchor's ``pd_group``.

``pdtGroup`` is an inline cascade (``pt_group`` → ``pd_group`` → ``p_group``
→ ``0.0``).  The synthetic provider below pins the branch-period arm and
that a time-varying value still beats the inherited period value.
"""
from __future__ import annotations

import polars as pl

from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.preprocess.emit._period_params import derive_pdtGroup


def test_pdtGroup_branch_period_inherits_anchor_pd(tmp_path):
    """A stochastic branch period without a ``pd_group`` row of its own takes
    its anchor period's (#55); time-first still holds:

    * ``g1.co2_price``: anchor ``pd`` 50 → ``d1_b`` gets 50, not the ``p``
      scalar 10.
    * ``g2.co2_price``: ``d1_b`` authors its own ``pd`` (70) → it wins.
    * ``g3.co2_price``: ``pt`` at ``t2`` (90) beats the inherited ``pd`` in
      ``d1_b`` as it beats the anchor's in ``d1``.
    """
    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    # Anchor d1 with one branch period d1_b; both in steps_in_use.
    put("input", "group", pl.DataFrame({"group": ["g1", "g2", "g3"]}))
    put("solve_data", "period__branch", pl.DataFrame({
        "period": ["d1", "d1"], "branch": ["d1", "d1_b"]}))
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": ["d1", "d1", "d1_b", "d1_b"],
        "time": ["t1", "t2", "t1", "t2"]}))
    put("input", "pd_group", pl.DataFrame({
        "group": ["g1", "g2", "g2", "g3"], "param": ["co2_price"] * 4,
        "period": ["d1", "d1", "d1_b", "d1"], "value": [50.0, 60.0, 70.0, 80.0]}))
    put("solve_data", "pt_group", pl.DataFrame({
        "group": ["g3"], "param": ["co2_price"], "time": ["t2"], "value": [90.0]}))
    put("input", "p_group", pl.DataFrame({
        "group": ["g1"], "param": ["co2_price"], "value": [10.0]}))

    df = derive_pdtGroup(tmp_path / "input", tmp_path / "solve_data", provider=provider)

    got = {(r[0], r[1], r[2], r[3]): r[4] for r in df.iter_rows()}
    c = "co2_price"
    assert got[("g1", c, "d1_b", "t1")] == got[("g1", c, "d1", "t1")] == repr(50.0), got
    assert got[("g1", c, "d1_b", "t1")] != repr(10.0), "branch period still on the p scalar"
    assert got[("g2", c, "d1", "t1")] == repr(60.0), got
    assert got[("g2", c, "d1_b", "t1")] == repr(70.0), got
    assert got[("g3", c, "d1_b", "t1")] == repr(80.0), got
    assert got[("g3", c, "d1_b", "t2")] == got[("g3", c, "d1", "t2")] == repr(90.0), got
