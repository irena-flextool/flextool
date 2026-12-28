"""Rolling rows: the ``(n, d, t)`` cross-join helpers are left-major, a roll never reuses an LP, and the
fingerprint of a sub-solve sees how its time axis is divided.

``compute_nodeBalance_dt`` & co. build the ``over`` frames of ``model/core/``; their row order must
follow the sorted inputs.  Under polars 2 a lazy cross join with a small left side emitted right-major
order unless ``maintain_order`` was given.  That once misplaced the positional ``p_inflow`` push of the
warm path onto the wrong node.  The warm path no longer pushes anything: a rolled sub-solve (shifted
``t`` labels) always builds its own LP, which the second test pins at the unit level.

``_fingerprint`` is the cheap filter before the full comparison.  It once held frame heights only, so two rolls with
the same number of steps and periods but another split between the periods passed it, and the LP of the previous roll
was reused with the wrong ``(d, t)`` → period membership.
"""
from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest
from polar_high import Param

from flextool.engine.model._pdt_join import (
    compute_nodeBalance_dt,
    compute_nodeState_dt,
    compute_process_indirect_dt,
    compute_pss_dt,
)
from flextool.engine.solve._warm import _apply_warm_updates, _fingerprint, _IncompatibleUpdate

NODES = ["heat", "west"]


def _dt(first: int, n: int = 24) -> pl.DataFrame:
    return pl.DataFrame({"d": ["p2020"] * n,
                         "t": [f"t{first + i:04d}" for i in range(n)]})


def _inflow(dt: pl.DataFrame) -> Param:
    """heat 0, west −1000 − hour index (distinct per row)."""
    frame = (pl.DataFrame({"n": NODES})
             .join(dt.with_row_index("i"), how="cross")
             .with_columns(pl.when(pl.col("n") == "west")
                           .then(-1000.0 - pl.col("i"))
                           .otherwise(0.0).alias("value"))
             .select("n", "d", "t", "value"))
    return Param(("n", "d", "t"), frame)


def test_cross_join_helpers_are_left_major() -> None:
    """Sorted inputs give a product sorted by (left cols, right cols)."""
    dt = _dt(1, 30)
    d = SimpleNamespace(
        dt=dt,
        nodeBalance=pl.DataFrame({"n": NODES}),
        nodeState=pl.DataFrame({"n": NODES}),
        process_indirect=pl.DataFrame({"p": ["a", "b"]}),
        process_source_sink=pl.DataFrame(
            {"p": ["a", "b"], "source": ["x", "y"], "sink": ["a", "b"]}))
    for fn in (compute_nodeBalance_dt, compute_nodeState_dt,
               compute_process_indirect_dt, compute_pss_dt):
        out = fn(d)
        assert out.equals(out.sort(out.columns)), fn.__name__


def test_rolled_transition_is_not_reused() -> None:
    """A roll shifts the ``t`` labels of ``dt``: the reuse decision names ``dt`` and the LP is rebuilt."""
    prior = SimpleNamespace(dt=_dt(1), nodeBalance=pl.DataFrame({"n": NODES}),
                            p_inflow=_inflow(_dt(1)))
    nxt_dt = _dt(13)
    nxt = SimpleNamespace(dt=nxt_dt, nodeBalance=pl.DataFrame({"n": NODES}),
                          p_inflow=_inflow(nxt_dt))
    with pytest.raises(_IncompatibleUpdate, match="'dt'"):
        _apply_warm_updates(object(), prior, nxt)
    same = SimpleNamespace(dt=_dt(1), nodeBalance=pl.DataFrame({"n": NODES}),
                           p_inflow=_inflow(_dt(1)))
    assert _apply_warm_updates(object(), prior, same) == 0


def _window(first: int, split: dict[str, int]) -> SimpleNamespace:
    """A sub-solve of hourly steps from ``t<first>`` on, ``split[d]`` of them in each period ``d``."""
    periods = [d for d, n in split.items() for _ in range(n)]
    return SimpleNamespace(dt=_dt(first, len(periods)).with_columns(d=pl.Series(periods)))


def test_fingerprint_sees_period_split() -> None:
    """30 steps over two periods, 18 h + 12 h and 12 h + 18 h: the same heights, another fingerprint.  Two windows
    inside one period keep the same one (only their labels differ, which the full comparison rejects)."""
    early, late = _window(1, {"p2020": 18, "p2025": 12}), _window(7, {"p2020": 12, "p2025": 18})
    assert early.dt.height == late.dt.height == 30
    assert _fingerprint(early) != _fingerprint(late)
    assert _fingerprint(_window(1, {"p2020": 30})) == _fingerprint(_window(7, {"p2020": 30}))


def test_fingerprint_sees_moved_block_start() -> None:
    """A timeblock that starts at another step of the window changes the fingerprint, at the same heights.

    12 steps in two blocks; the first step of a block has the block's last step as its previous step within the
    timeset, every other step the step before it.  Blocks of 6 + 6 steps against 4 + 8."""
    def linked(*blocks: int) -> SimpleNamespace:
        dt = _dt(1, 12)
        t = dt["t"].to_list()
        before = [t[-1], *t[:-1]]
        within, start = [], 0
        for length in blocks:
            within += [t[start + length - 1], *t[start:start + length - 1]]
            start += length
        links = dt.with_columns(t_previous=pl.Series(before), t_previous_within_timeset=pl.Series(within),
                                d_previous=pl.col("d"), t_previous_within_solve=pl.Series(before))
        return SimpleNamespace(dt=dt, dtttdt=links)

    six_six, four_eight = linked(6, 6), linked(4, 8)
    assert six_six.dtttdt.height == four_eight.dtttdt.height == 12
    assert _fingerprint(six_six) != _fingerprint(four_eight)
    assert _fingerprint(six_six) == _fingerprint(linked(6, 6))
