"""One length per period from the ``complete_period_share_of_year`` of several solves (``drop_levels._reduce_share_per_period``).

An investment solve and the dispatch solves below or after it all store a share for the period.  The dispatch tables (Σ power · dur ÷ share)
need that of the solves that realize the dispatch, whatever the order of the solves, and whether the investment solve holds less time (a
sample of 72 h: the results were 8760 / 72 ≈ 121.7 times too large) or more time than the run realizes (the results were too small).
"""
from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

from flextool.process_outputs import drop_levels
from tests._support.result_frames import frame, table

# Hand numbers: 3×24 h invest window over a 8760 h year.
_INVEST_SHARE = 72.0 / 8760.0          # ≈ 0.00821917808219
_DISPATCH_SHARE = 1.0                  # full-year dispatch


def _reduce_share_per_period(share: pd.Series) -> pd.Series:
    """The reduced *share*; the solves whose name starts with ``dispatch`` realize the dispatch of their periods."""
    realized = [key for key in share.index if key[0].startswith("dispatch")]
    return frame(drop_levels._reduce_share_per_period(
        table(share), pl.DataFrame(realized, schema={"solve": pl.String, "period": pl.String}, orient="row")))


def _share_series(rows: list[tuple[str, str, float]]) -> pd.Series:
    """Build a ``(solve, period)``-indexed share Series from rows."""
    idx = pd.MultiIndex.from_tuples(
        [(solve, period) for solve, period, _ in rows],
        names=["solve", "period"],
    )
    return pd.Series([v for *_, v in rows], index=idx, name="value")


@pytest.mark.parametrize(
    "rows",
    [
        # invest first, dispatch last (manifest-present / correct order)
        [("invest", "p2020", _INVEST_SHARE),
         ("dispatch_p2020", "p2020", _DISPATCH_SHARE)],
        # dispatch first, invest last (glob-order fallback — the flaky bug;
        # old keep='last' picked invest here and inflated by 121.7×)
        [("dispatch_p2020", "p2020", _DISPATCH_SHARE),
         ("invest", "p2020", _INVEST_SHARE)],
    ],
    ids=["invest_first", "dispatch_first"],
)
def test_reduction_is_order_independent(rows):
    out = _reduce_share_per_period(_share_series(rows))
    assert list(out.index) == ["p2020"]
    # Always the full-year dispatch share — never the 0.0082 window share.
    assert out.loc["p2020"] == pytest.approx(1.0, rel=1e-12)
    assert out.loc["p2020"] != pytest.approx(_INVEST_SHARE, rel=1e-6)


def test_single_solve_share_unchanged():
    # Pure dispatch (S2-style): one row → value preserved.
    out = _reduce_share_per_period(_share_series([("dispatch", "p2020", 1.0)]))
    assert out.loc["p2020"] == pytest.approx(1.0, rel=1e-12)


def test_invest_only_period_keeps_its_window_share():
    # A period realised ONLY by the invest sub-solve (no dispatch sub-solve
    # for it) keeps the sampled-window share — that IS its correct
    # annualisation denominator (only the window was modelled).
    out = _reduce_share_per_period(
        _share_series([("invest", "p2099", _INVEST_SHARE)])
    )
    assert out.loc["p2099"] == pytest.approx(_INVEST_SHARE, rel=1e-12)


def test_multi_period_mixed_order():
    # Two periods, rows interleaved/reversed across solves; each period must
    # independently resolve to its full-coverage dispatch share, and period
    # first-appearance order is preserved (sort=False).
    rows = [
        ("dispatch_p2025", "p2025", 1.0),
        ("invest", "p2020", _INVEST_SHARE),
        ("invest", "p2025", _INVEST_SHARE),
        ("dispatch_p2020", "p2020", 1.0),
    ]
    out = _reduce_share_per_period(_share_series(rows))
    assert list(out.index) == ["p2025", "p2020"]      # first-appearance order
    assert out.loc["p2020"] == pytest.approx(1.0, rel=1e-12)
    assert out.loc["p2025"] == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("order", [1, -1], ids=["invest_first", "dispatch_first"])
def test_a_planning_solve_with_more_time_than_the_run_realizes(order):
    # 8 h planned, 4 h realized by two solves that share the period.
    rows = [("invest", "p2020", 8 / 8760), ("dispatch_a", "p2020", 4 / 8760), ("dispatch_b", "p2020", 4 / 8760)]
    out = _reduce_share_per_period(_share_series(rows[::order]))
    assert out.to_dict() == {"p2020": pytest.approx(4 / 8760, rel=1e-12)}


def test_dispatch_solves_that_disagree_stop_the_results():
    with pytest.raises(ValueError, match="'p2020' give it different shares of a year .dispatch_a: 0.5, dispatch_b: 0.25."):
        _reduce_share_per_period(_share_series([("dispatch_a", "p2020", 0.5), ("dispatch_b", "p2020", 0.25)]))
