"""The period-only ``pdGroup`` derive: the branch-sum fold.

``pdGroup`` is a period-only cascade (``pd_group`` direct → branch-sum over
the branch periods of ``d`` → ``p_group`` → the 5000 default set → ``0``).
These synthetic cases pin the branch-sum arm: a ``(g, param, d)`` with two
branch periods, each carrying a distinct ``pd_group`` value, sums both; and a
group listed twice in ``group.csv`` does not double the sum.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.preprocess.emit._period_params import derive_pdGroup


def _synthetic_provider(*, group_rows, pd_group_rows, p_group_rows,
                        branch_rows, period_rows):
    """Build a Provider for the period-only pdGroup derive.

    Keys match ``_provider_key`` for ``input_dir="input"`` /
    ``solve_data_dir="solve_data"``: readers fetch
    ``input/<stem>`` and ``solve_data/<stem>``.

    * group_rows:   list[str]            → input/group.csv (col "group")
    * pd_group_rows:list[(g,param,d,v)]  → input/pd_group.csv
    * p_group_rows: list[(g,param,v)]    → input/p_group.csv
    * branch_rows:  list[(branch_d, d)]  → solve_data/period__branch.csv
    * period_rows:  list[str]            → solve_data/period_in_use_set.csv
    """
    provider = FlexDataProvider()

    g_df = pl.DataFrame({"group": group_rows}, schema={"group": pl.Utf8})
    provider.put("input/group", g_df)

    pd_df = pl.DataFrame(
        {
            "group": [r[0] for r in pd_group_rows],
            "param": [r[1] for r in pd_group_rows],
            "period": [r[2] for r in pd_group_rows],
            "value": [r[3] for r in pd_group_rows],
        },
        schema={
            "group": pl.Utf8, "param": pl.Utf8,
            "period": pl.Utf8, "value": pl.Float64,
        },
    )
    provider.put("input/pd_group", pd_df)

    p_df = pl.DataFrame(
        {
            "group": [r[0] for r in p_group_rows],
            "param": [r[1] for r in p_group_rows],
            "value": [r[2] for r in p_group_rows],
        },
        schema={"group": pl.Utf8, "param": pl.Utf8, "value": pl.Float64},
    )
    provider.put("input/p_group", p_df)

    # period__branch.csv is (branch_period, period) — branch in col 0.
    pb_df = pl.DataFrame(
        {
            "branch_period": [r[0] for r in branch_rows],
            "period": [r[1] for r in branch_rows],
        },
        schema={"branch_period": pl.Utf8, "period": pl.Utf8},
    )
    provider.put("solve_data/period__branch", pb_df)

    piu_df = pl.DataFrame(
        {"period": period_rows}, schema={"period": pl.Utf8})
    provider.put("solve_data/period_in_use_set", piu_df)

    return provider


def test_synthetic_multiterm_branch_sum():
    """A (g, param, d) with two branch periods, each carrying a distinct
    ``pd_group`` value, sums both.

    Uses ``max_cumulative_flow`` (a ``_GROUP_PERIOD_PARAM`` member, not in
    the 5000-default set) so the fold path is the active branch.
    """
    param = "max_cumulative_flow"
    # Period "d1" has two branch periods "b1", "b2"; no direct
    # pd_group[(g,param,d1)], so the branch-sum fires with 2 terms.
    provider = _synthetic_provider(
        group_rows=["gA"],
        pd_group_rows=[
            ("gA", param, "b1", 1.25),
            ("gA", param, "b2", 2.5),
        ],
        p_group_rows=[],
        branch_rows=[("b1", "d1"), ("b2", "d1")],
        period_rows=["d1"],
    )
    df = derive_pdGroup(Path("input"), Path("solve_data"), provider=provider)

    # The (gA, max_cumulative_flow, d1) cell must be 1.25 + 2.5 = 3.75.
    cell = df.filter(
        (pl.col("group") == "gA")
        & (pl.col("param") == param)
        & (pl.col("period") == "d1")
    )
    assert cell.height == 1
    assert float(cell["value"][0]) == pytest.approx(3.75, rel=1e-12)


def test_synthetic_duplicate_group_no_double_count():
    """A group listed twice does not double-count the branch-sum.

    ``group.csv`` lists ``gA`` twice; the domain therefore has each
    ``(gA, param)`` twice, and each duplicate row must carry the SAME
    branch-sum (3.75), not double it.
    """
    param = "max_cumulative_flow"
    provider = _synthetic_provider(
        group_rows=["gA", "gA"],  # duplicated group
        pd_group_rows=[
            ("gA", param, "b1", 1.25),
            ("gA", param, "b2", 2.5),
        ],
        p_group_rows=[],
        branch_rows=[("b1", "d1"), ("b2", "d1")],
        period_rows=["d1"],
    )
    df = derive_pdGroup(Path("input"), Path("solve_data"), provider=provider)

    # Every (gA, param, d1) cell — there are two (one per dup group row) —
    # must be 3.75, NOT 7.5.
    cells = df.filter(
        (pl.col("group") == "gA")
        & (pl.col("param") == param)
        & (pl.col("period") == "d1")
    )
    assert cells.height == 2
    for v in cells["value"]:
        assert float(v) == pytest.approx(3.75, rel=1e-12)
