"""Unit tests for cross-solve realization overlap (issue #321).

Pure tests of :mod:`flextool.engine.solve._realized_overlap` — no DB, no
solve.  Covers the LAST-WINS dispatch resolution (including the partial-
overlap cases that used to leave timesteps realized by no solve), the
aggregated dispatch-overlap warning, and the investment-period overlap
warning.
"""
from __future__ import annotations

import logging

import pytest

from flextool.engine.preprocess._period_reach import PeriodHours, share_reached
from flextool.engine.solve._realized_overlap import (
    DispatchOverlap,
    HeldAgain,
    InvestOverlap,
    effective_realized_invest_periods,
    find_realized_invest_overlaps,
    held_again,
    look_ahead_steps,
    period_hours,
    replaced_rolls,
    replaced_rolls_lines,
    resolve_realized_dispatch_overlap,
    split_period_hours,
    unrealized_steps,
    warn_realized_dispatch_overlaps,
    warn_realized_invest_overlaps,
    warn_unrealized_steps,
)
from flextool.engine.input._solve_state import ActiveTimeEntry

from flextool import run_warnings

LOGGER_NAME = run_warnings.LOGGER_NAME


def _ts(i: int) -> str:
    return f"t{i:04d}"


def _window(first: int, last: int) -> list[ActiveTimeEntry]:
    """Inclusive ``first..last`` run of hourly entries."""
    return [ActiveTimeEntry(_ts(i), i - 1, "1") for i in range(first, last + 1)]


def _steps(time_list: dict, period: str) -> list[str]:
    return [e.timestep for e in time_list.get(period, [])]


@pytest.fixture(autouse=True)
def _fresh_run():
    run_warnings.start_run()
    yield
    run_warnings.start_run()


def _warnings(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.name == LOGGER_NAME and r.levelno == logging.WARNING
    ]


# ---------------------------------------------------------------------------
# Dispatch overlap — resolution
# ---------------------------------------------------------------------------


def test_full_overlap_drops_earlier_and_warns(caplog):
    rtl = {
        "invest": {"p2020": _window(1, 100)},
        "dispatch": {"p2020": _window(1, 100)},
    }
    overlaps = resolve_realized_dispatch_overlap(rtl)

    assert "p2020" not in rtl["invest"]
    assert _steps(rtl["dispatch"], "p2020") == [_ts(i) for i in range(1, 101)]
    assert overlaps == [DispatchOverlap("invest", "dispatch", "p2020", 100)]

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert warn_realized_dispatch_overlaps(overlaps) == 1
    (msg,) = _warnings(caplog)
    assert msg == ("Warning: solves realize the same 100 time steps (1 period); the later is kept "
                   "('invest, dispatch') [W-0500]")


def test_later_solve_covers_start_earlier_keeps_tail():
    rtl = {
        "earlier": {"p2020": _window(1, 100)},
        "later": {"p2020": _window(1, 10)},
    }
    overlaps = resolve_realized_dispatch_overlap(rtl)

    # No hole: t0011..t0100 stay with the earlier solve.
    assert _steps(rtl["earlier"], "p2020") == [_ts(i) for i in range(11, 101)]
    assert _steps(rtl["later"], "p2020") == [_ts(i) for i in range(1, 11)]
    assert overlaps == [DispatchOverlap("earlier", "later", "p2020", 10)]


def test_later_solve_covers_middle_earlier_keeps_both_sides():
    rtl = {
        "earlier": {"p2020": _window(1, 100)},
        "later": {"p2020": _window(40, 60)},
    }
    overlaps = resolve_realized_dispatch_overlap(rtl)

    expected = [_ts(i) for i in list(range(1, 40)) + list(range(61, 101))]
    assert _steps(rtl["earlier"], "p2020") == expected  # order preserved
    assert _steps(rtl["later"], "p2020") == [_ts(i) for i in range(40, 61)]
    assert overlaps == [DispatchOverlap("earlier", "later", "p2020", 21)]


def test_kept_entries_are_the_original_objects_in_order():
    original = _window(1, 10)
    rtl = {"earlier": {"p": list(original)}, "later": {"p": _window(4, 6)}}
    resolve_realized_dispatch_overlap(rtl)
    assert rtl["earlier"]["p"] == original[:3] + original[6:]


def test_disjoint_lists_no_overlap_no_warning(caplog):
    rtl = {
        "a": {"p2020": _window(1, 50)},
        "b": {"p2020": _window(51, 100), "p2025": _window(1, 10)},
    }
    overlaps = resolve_realized_dispatch_overlap(rtl)

    assert overlaps == []
    assert _steps(rtl["a"], "p2020") == [_ts(i) for i in range(1, 51)]
    assert _steps(rtl["b"], "p2020") == [_ts(i) for i in range(51, 101)]
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert warn_realized_dispatch_overlaps(overlaps) == 0
    assert _warnings(caplog) == []


def test_rolling_rolls_with_consecutive_jump_windows_do_not_overlap():
    """Rolls of one rolling solve realize consecutive, disjoint jumps."""
    rtl = {
        f"disp_roll_{k}": {"p2020": _window(24 * k + 1, 24 * (k + 1))}
        for k in range(5)
    }
    assert resolve_realized_dispatch_overlap(rtl) == []
    for k in range(5):
        assert len(rtl[f"disp_roll_{k}"]["p2020"]) == 24


def test_same_period_name_in_different_periods_is_not_an_overlap():
    rtl = {"a": {"p2020": _window(1, 5)}, "b": {"p2025": _window(1, 5)}}
    assert resolve_realized_dispatch_overlap(rtl) == []
    assert len(rtl["a"]["p2020"]) == 5 and len(rtl["b"]["p2025"]) == 5


def test_last_solve_wins_among_three_and_counts_per_pair():
    rtl = {
        "first": {"p": _window(1, 30)},
        "second": {"p": _window(11, 30)},
        "third": {"p": _window(21, 30)},
    }
    overlaps = resolve_realized_dispatch_overlap(rtl)

    assert _steps(rtl["first"], "p") == [_ts(i) for i in range(1, 11)]
    assert _steps(rtl["second"], "p") == [_ts(i) for i in range(11, 21)]
    assert _steps(rtl["third"], "p") == [_ts(i) for i in range(21, 31)]
    # "first" lost t0011-20 to "second" and t0021-30 to "third"; ordered
    # by earlier solve, then later solve, in cascade order.
    assert overlaps == [
        DispatchOverlap("first", "second", "p", 10),
        DispatchOverlap("first", "third", "p", 10),
        DispatchOverlap("second", "third", "p", 10),
    ]


def test_one_warning_line_per_pair_with_the_periods_counted(caplog):
    rtl = {
        "invest": {"p2020": _window(1, 10), "p2025": _window(1, 10)},
        "dispatch": {"p2020": _window(1, 10), "p2025": _window(1, 4)},
    }
    overlaps = resolve_realized_dispatch_overlap(rtl)
    assert overlaps == [
        DispatchOverlap("invest", "dispatch", "p2020", 10),
        DispatchOverlap("invest", "dispatch", "p2025", 4),
    ]
    assert _steps(rtl["invest"], "p2025") == [_ts(i) for i in range(5, 11)]
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert warn_realized_dispatch_overlaps(overlaps) == 1
    (msg,) = _warnings(caplog)
    assert "the same 14 time steps (2 periods)" in msg and "('invest, dispatch')" in msg


def test_rolls_count_as_their_solve(caplog):
    """The overlaps of the rolls of a nested rolling solve with its parent make one line (every level)."""
    overlaps = [DispatchOverlap("invest", f"dispatch_roll_{k}", "p2020", 24) for k in range(5)]
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert warn_realized_dispatch_overlaps(overlaps) == 1
    (msg,) = _warnings(caplog)
    assert "the same 120 time steps (1 period)" in msg and "('invest, dispatch')" in msg


def test_rolls_of_one_solve_that_overlap_get_their_own_line(caplog):
    """Two rolls of one rolling solve realizing the same steps (a rolling_jump / horizon mix-up) are not dropped
    silently: one W-0506 line for the solve."""
    overlaps = [DispatchOverlap("dispatch_roll_1", "dispatch_roll_2", "p2020", 3),
                DispatchOverlap("dispatch_roll_2", "dispatch_roll_3", "p2020", 3)]
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert warn_realized_dispatch_overlaps(overlaps) == 1
    (msg,) = _warnings(caplog)
    assert msg == ("Warning: rolls of solve 'dispatch' realize the same 6 time steps (1 period); the later is kept "
                   "[W-0506]")


def test_later_solve_that_does_not_realize_the_period_claims_nothing():
    """A solve whose realized_periods omit a period realizes nothing there,
    so it must not take that period's cells away from an earlier solve."""
    rtl = {
        "earlier": {"p2020": _window(1, 10)},
        "later": {"p2020": _window(1, 10), "p2025": _window(1, 10)},
    }
    overlaps = resolve_realized_dispatch_overlap(
        rtl, {"earlier": {"p2020"}, "later": {"p2025"}},
    )
    assert overlaps == []
    assert len(rtl["earlier"]["p2020"]) == 10
    # Entries outside the realized periods are left untouched.
    assert len(rtl["later"]["p2020"]) == 10


def test_empty_period_lists_are_removed():
    rtl = {"a": {"p": [], "q": _window(1, 2)}, "b": {"q": _window(3, 4)}}
    resolve_realized_dispatch_overlap(rtl)
    assert "p" not in rtl["a"]
    assert len(rtl["a"]["q"]) == 2


def test_silent_pair_suppresses_only_that_pair(caplog):
    overlaps = [
        DispatchOverlap("uc", "uc__realized_dispatch", "p", 24),
        DispatchOverlap("invest", "uc__realized_dispatch", "p", 24),
    ]
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        n = warn_realized_dispatch_overlaps(
            overlaps, silent_pairs={("uc", "uc__realized_dispatch")},
        )
    assert n == 1
    (msg,) = _warnings(caplog)
    assert "('invest, uc__realized_dispatch')" in msg


# ---------------------------------------------------------------------------
# Investment overlap
# ---------------------------------------------------------------------------


def test_invest_overlap_warns_with_both_solves_and_period(caplog):
    overlaps = find_realized_invest_overlaps([
        ("invest_a", ["p2020", "p2025"]),
        ("dispatch", []),
        ("invest_b", ["p2025", "p2030"]),
    ])
    assert overlaps == [InvestOverlap("invest_a", "invest_b", "p2025")]

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert warn_realized_invest_overlaps(overlaps) == 1
    (msg,) = _warnings(caplog)
    assert msg == ("Warning: two solves both realize the investments of period 'p2025' ('invest_a, invest_b') "
                   "[W-0501]")


def test_invest_disjoint_periods_no_warning(caplog):
    overlaps = find_realized_invest_overlaps([
        ("invest_p2020", ["p2020"]),
        ("invest_p2025", ["p2025"]),
    ])
    assert overlaps == []
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert warn_realized_invest_overlaps(overlaps) == 0
    assert _warnings(caplog) == []


def test_invest_overlap_chain_reports_previous_claimant():
    overlaps = find_realized_invest_overlaps([
        ("a", ["p"]), ("b", ["p"]), ("c", ["p"]),
    ])
    assert overlaps == [InvestOverlap("a", "b", "p"), InvestOverlap("b", "c", "p")]


def test_effective_realized_invest_periods_reads_p_in_and_dedups():
    assert effective_realized_invest_periods(
        "s",
        realized_invest_periods={"s": [("p2020", "p2020"), ("p2020", "p2025"),
                                       ("p2025", "p2025")]},
        invest_periods={},
        realized_periods={},
    ) == ["p2020", "p2025"]


def test_effective_realized_invest_periods_falls_back_to_realized_periods():
    kwargs = dict(
        realized_invest_periods={},
        invest_periods={"s": [("p2020", "p2020")]},
        realized_periods={"s": [("p2020", "p2020")]},
    )
    assert effective_realized_invest_periods("s", **kwargs) == ["p2020"]
    # A pure dispatch solve (no invest_periods) realizes no investment.
    assert effective_realized_invest_periods(
        "s",
        realized_invest_periods={},
        invest_periods={},
        realized_periods={"s": [("p2020", "p2020")]},
    ) == []


def test_effective_realized_invest_periods_fallback_keeps_only_invest_periods():
    """#319: the fallback realizes the realized_periods that are also invest_periods (realized order)."""
    assert effective_realized_invest_periods(
        "s",
        realized_invest_periods={},
        invest_periods={"s": [("p1", "p1")]},
        realized_periods={"s": [("p1", "p1"), ("p2", "p2")]},
    ) == ["p1"]
    assert effective_realized_invest_periods(
        "s",
        realized_invest_periods={},
        invest_periods={"s": [("p3", "p3"), ("p1", "p1")]},
        realized_periods={"s": [("p1", "p1"), ("p2", "p2"), ("p3", "p3")]},
    ) == ["p1", "p3"]
    # An explicit realized_invest_periods is used as it is.
    assert effective_realized_invest_periods(
        "s",
        realized_invest_periods={"s": [("p2", "p2")]},
        invest_periods={"s": [("p1", "p1"), ("p2", "p2")]},
        realized_periods={"s": [("p1", "p1"), ("p2", "p2")]},
    ) == ["p2"]


# ---------------------------------------------------------------------------
# Steps of different lengths compare by time (item 1072)


def _hourly_span(period: str, step: str, duration):
    """Steps t0001, t0002, ... on an hourly base timeline: t000k starts at base index k − 1."""
    start = int(step[1:]) - 1
    return ("tl", start, start + int(float(duration)))


def _coarse(first: int, last: int, hours: int) -> list[ActiveTimeEntry]:
    """Steps of *hours* h from ``first`` to ``last`` (inclusive), named by their first hour."""
    return [ActiveTimeEntry(_ts(i), i - 1, str(hours)) for i in range(first, last + 1, hours)]


def test_hourly_steps_inside_a_later_coarse_step_are_dropped():
    """s1 hourly t1-t12, s2 6 h steps t7 and (none else): s2 covers t7-t12, so s1 keeps t1-t6.  By name only t7
    was s2's."""
    rtl = {"s1": {"p": _window(1, 12)}, "s2": {"p": _coarse(7, 12, 6)}}
    overlaps = resolve_realized_dispatch_overlap(rtl, span=_hourly_span)
    assert _steps(rtl["s1"], "p") == [_ts(i) for i in range(1, 7)]
    assert overlaps == [DispatchOverlap("s1", "s2", "p", 6)]


def test_coarse_steps_covered_by_later_hourly_steps_are_dropped():
    """s1 6 h steps t1, t7; s2 hourly t7-t12 (one roll) and t1-t6 (a later roll): every s1 step is covered."""
    rtl = {"s1": {"p": _coarse(1, 12, 6)}, "s2_roll_0": {"p": _window(7, 12)}, "s2_roll_1": {"p": _window(1, 6)}}
    overlaps = resolve_realized_dispatch_overlap(rtl, span=_hourly_span)
    assert "p" not in rtl["s1"]
    assert overlaps == [DispatchOverlap("s1", "s2_roll_0", "p", 1), DispatchOverlap("s1", "s2_roll_1", "p", 1)]


def test_a_coarse_step_covered_in_part_is_refused():
    """s1 6 h steps t1, t7; s2 hourly t5-t12: s1's t1 is half covered (t5, t6), t7 whole."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    rtl = {"s1": {"p": _coarse(1, 12, 6)}, "s2": {"p": _window(5, 12)}}
    with pytest.raises(FlexToolConfigError, match=r"step 't0001' \(6 h\) of period 'p' in solve 's1' is realized "
                                                  r"in part by 's2'"):
        resolve_realized_dispatch_overlap(rtl, span=_hourly_span)


def test_a_step_without_a_place_compares_by_name():
    """A span that cannot place s2's steps: s2's t0003 takes s1's t0003 by name, t0004 (covered by no name) stays."""
    rtl = {"s1": {"p": _window(1, 4)}, "s2": {"p": _coarse(3, 4, 2)}}
    resolve_realized_dispatch_overlap(rtl, span=lambda p, t, d: None if d == "2" else _hourly_span(p, t, d))
    assert _steps(rtl["s1"], "p") == [_ts(1), _ts(2), _ts(4)]


# ---------------------------------------------------------------------------
# Periods that the solves of a run split (item 1071)


def test_split_period_hours_sums_the_realized_parts_of_two_complete_solves():
    """s1 realizes p1 t1-t3 and s2 (two rolls) t4-t12: p1 is split, 3 + 9 = 12 h for both.  p2, realized by s2's
    rolls only, is not split.  inv sees p1 but realizes nothing (its steps were taken by s1 and s2): not counted."""
    lists = {"inv": {"p1": []},
             "s1": {"p1": _window(1, 3)},
             "s2_roll_0": {"p1": _window(4, 8)},
             "s2_roll_1": {"p1": _window(9, 12), "p2": _window(13, 14)}}
    complete = {"inv": "inv", "s1": "s1", "s2_roll_0": "s2", "s2_roll_1": "s2"}
    realized = {s: {"p1", "p2"} for s in lists}
    assert split_period_hours(lists, complete, realized) == {"s1": {"p1": 12.0}, "s2": {"p1": 12.0}}


def test_split_period_hours_count_the_weights_of_each_solve():
    """s1 realizes the first 3 steps of p1, which weigh a half in it, s2 the other 9 at weight 1: 1.5 + 9 = 10.5 h, so the
    weighted uses of both add up to one year of the period."""
    lists = {"s1": {"p1": _window(1, 3)}, "s2": {"p1": _window(4, 12)}}
    hours = split_period_hours(lists, {"s1": "s1", "s2": "s2"}, {s: {"p1"} for s in lists},
                               lambda solve, _period, step: float(step.duration) * (0.5 if solve == "s1" else 1.0))
    assert hours == {"s1": {"p1": 10.5}, "s2": {"p1": 10.5}}


def test_split_period_hours_ignores_a_period_a_solve_does_not_realize():
    """s2 lists p1's steps but does not realize p1: only s1 realizes it, so nothing is split."""
    lists = {"s1": {"p1": _window(1, 2)}, "s2": {"p1": _window(3, 4)}}
    assert split_period_hours(lists, {"s1": "s1", "s2": "s2"}, {"s1": {"p1"}, "s2": set()}) == {}


# ---------------------------------------------------------------------------
# What a solve holds of a period that earlier solves have begun


def test_period_hours_find_by_time_what_an_earlier_solve_realized():
    """p of 4 h: s1 realizes t2 and s3 the other hours, both hourly; s2 only sees p, in steps of 2 h (t1, t3), first
    whole and then, a second roll, its last step.  s2's t1 holds the hour t2 again (no name tells it): the period counts
    for the first roll as if it were not held, 1/4 reached.  The second roll holds only open hours; they stand for the
    3 h that are left, over the 2 h of s2's steps that nobody realized: 3/4 · 4/2 = 1.5, and all of p is reached."""
    windows = {"s1": {"p": _window(2, 2)}, "s2_0": {"p": _coarse(1, 4, 2)}, "s2_1": {"p": _coarse(3, 4, 2)},
               "s3": {"p": [*_window(1, 1), *_window(3, 4)]}}
    complete = {"s1": "s1", "s2_0": "s2", "s2_1": "s2", "s3": "s3"}
    realizes = {"s1": {"p"}, "s2_0": set(), "s2_1": set(), "s3": {"p"}}
    hours = period_hours(list(windows), complete, windows, {"s1": windows["s1"], "s2": windows["s2_0"],
                                                            "s3": windows["s3"]}.__getitem__,
                         windows, realizes, _hourly_span, {}, {}, {})
    assert {s: rows["p"] for s, rows in hours.items()} == {
        "s1": PeriodHours(run=4.0, before=0.0, window=1.0, length=1.0, left=1.0, planned=0.0, realizes=True,
                          again=False, own=1.0, furthest=0.25),
        "s2_0": PeriodHours(run=4.0, before=1.0, window=4.0, length=4.0, left=2.0, planned=0.0, realizes=False,
                            again=True, own=4.0, furthest=0.25),
        "s2_1": PeriodHours(run=4.0, before=1.0, window=2.0, length=4.0, left=2.0, planned=0.0, realizes=False,
                            again=False, own=2.0, furthest=1.0),
        "s3": PeriodHours(run=4.0, before=1.0, window=3.0, length=3.0, left=3.0, planned=0.0, realizes=True,
                          again=False, own=3.0, furthest=1.0)}
    assert {s: share_reached(rows["p"]) for s, rows in hours.items()} == {
        "s1": (0.25, 1.0), "s2_0": (0.25, 0.0), "s2_1": (1.0, 1.5), "s3": (1.0, 1.0)}


def test_time_held_again_is_found_by_time_between_solves_beside_each_other():
    """a, contained in u, realizes the hours t01-t06.  The 4 h steps of b, which is contained in u too, start at t05: it holds t05 and t06
    again, and p2 is ahead.  c is contained in a and e has the place of a (its realization solve, say): they hold all of it on purpose,
    as u does.  The hours of d come after them, and f is a solve of the model beside u."""
    windows = {"a": {"p1": _window(1, 6)}, "b": {"p1": _coarse(5, 9, 4), "p2": _coarse(1, 1, 4)}, "c": {"p1": _window(1, 6)},
               "d": {"p1": _window(7, 8)}, "e": {"p1": _window(1, 6)}, "u": {"p1": _window(1, 6)}, "f": {"p1": _window(6, 7)}}
    found = held_again(list(windows), {s: s for s in windows}, windows, {"a": {"p1": _window(1, 6)}}, {"a": {"p1"}}, _hourly_span,
                       {"a": ("u", "a"), "b": ("u", "b"), "c": ("u", "a", "c"), "d": ("d",), "e": ("u", "a"), "u": ("u",), "f": ("f",)}.__getitem__)
    assert found == [HeldAgain("b", "a", ("p1",), ("p2",)), HeldAgain("f", "a", ("p1",), ())]


def test_the_look_ahead_of_a_solve_and_how_far_its_rolls_have_looked():
    """p of 4 h: ``up`` contains the rolls d_0 (t1, t2) and d_1 (t2..t4), which realize t1 and t2..t4.  Before them the rolls a_0
    (t1..t4) and a_1 (t3, t4) only look at p.  ``st`` holds p too, and its realization solve ``re`` realizes nothing of it any
    more but q, which st holds as well.  What a roll of the same solve or its realization solve realizes is no look-ahead."""
    windows = {"a_0": {"p": _window(1, 4)}, "a_1": {"p": _window(3, 4)}, "up": {"p": _window(1, 4)},
               "d_0": {"p": _window(1, 2)}, "d_1": {"p": _window(2, 4)}, "st": {"p": _window(1, 4), "q": _window(5, 6)},
               "re": {"q": _window(5, 6)}}
    realized = {"d_0": {"p": _window(1, 1)}, "d_1": {"p": _window(2, 4)}, "re": {"q": _window(5, 6)}}
    complete = {"a_0": "a", "a_1": "a", "up": "up", "d_0": "d", "d_1": "d", "st": "st", "re": "re"}
    realizes = {solve: set(realized.get(solve, ())) for solve in windows}
    parent = {"d_0": "up", "d_1": "up"}
    ahead = look_ahead_steps(list(windows), complete, windows, realized, realizes, _hourly_span, {"re": "st"}, parent)
    assert {s: {p: _steps(rows, p) for p in rows} for s, rows in ahead.items()} == {
        "a_0": {"p": [_ts(k) for k in range(1, 5)]}, "a_1": {"p": [_ts(3), _ts(4)]}, "up": {"p": [_ts(k) for k in range(1, 5)]},
        "st": {"p": [_ts(k) for k in range(1, 5)]}}
    whole = {"p": _window(1, 4), "q": _window(5, 6)}
    hours = period_hours(list(windows), complete, windows, lambda _solve: whole, realized, realizes, _hourly_span, {}, ahead, parent)
    assert {s: (share_reached(rows["p"])[0], rows["p"].furthest, rows["p"].own) for s, rows in hours.items() if s not in ("st", "re")} == {
        "a_0": (1.0, 1.0, 0.0), "a_1": (0.5, 1.0, 0.0), "up": (1.0, 1.0, 0.0), "d_0": (0.5, 0.5, 2.0), "d_1": (1.0, 1.0, 3.0)}
    assert (hours["st"]["q"].own, hours["re"]["q"].own) == (2.0, 2.0)


def test_the_steps_that_no_solve_realizes_are_found_and_named(caplog):
    """The rolls of ``d`` realize t1, t2 and t6 of the 9 h of p, and ``u`` t3 and t4 in one step of 2 h: t5 and t7 to t9 are
    missing.  ``d`` holds r too but does not realize it.  ``c`` realizes t1 and t3 of the 6 h of q, and a ``rolling_duration`` cuts
    off t5 and t6: these are no loss, t2 and t4 are."""
    realized = {"u": {"p": _coarse(3, 4, 2)}, "d_roll_0": {"p": _window(1, 2)}, "d_roll_1": {"p": _window(6, 6)},
                "c_roll_0": {"q": _window(1, 1)}, "c_roll_1": {"q": _window(3, 3)}}
    complete = {"u": "u", "d_roll_0": "d", "d_roll_1": "d", "c_roll_0": "c", "c_roll_1": "c"}
    missing = unrealized_steps({"d": {"p": _window(1, 9), "r": _window(1, 9)}, "c": {"q": _window(1, 6)}},
                               {"q": _window(5, 6)}, realized,
                               complete, {solve: {"q" if solve.startswith("c") else "p"} for solve in realized}, _hourly_span)
    assert {solve: {p: _steps(periods, p) for p in periods} for solve, periods in missing.items()} == {
        "d": {"p": [_ts(5), _ts(7), _ts(8), _ts(9)]}, "c": {"q": [_ts(2), _ts(4)]}}

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        assert warn_unrealized_steps(missing) == 2
    assert _warnings(caplog) == ["Warning: the results lack 4 time steps of solve 'd' (1 period) [W-0560]",
                                 "Warning: the results lack 2 time steps of solve 'c' (1 period) [W-0560]"]
    assert "p: t0005, t0007-t0009" in caplog.text


# ---------------------------------------------------------------------------
# Rolls whose results a later run replaces whole
# ---------------------------------------------------------------------------

_ROLLING_ABOVE = {"s1_0": None, "a_0": "s1_0", "s1_1": None, "a_1": "s1_1", "a_2": "s1_1"}


@pytest.mark.parametrize(("parent", "times", "gone"), [
    # s1 (p, q) and s2 (q, r) above a: the rolls of q below s1, and not s1, which has p too.
    pytest.param({"s1": None, "a_0": "s1", "a_1": "s1", "a_2": "s1", "s2": None, "a_3": "s2", "a_4": "s2"},
                 {"a_0": "p", "a_1": "q", "a_2": "q", "a_3": "q", "a_4": "r"}, {"a_1", "a_2"}, id="single"),
    # s1 rolls: its roll of q contains only such rolls.
    pytest.param({**_ROLLING_ABOVE, "s2": None, "a_3": "s2"}, {"a_0": "p", "a_1": "q", "a_2": "q", "a_3": "q"},
                 {"s1_1", "a_1", "a_2"}, id="rolling"),
    # Another solve dispatches q again.
    pytest.param({"s1": None, "a_0": "s1", "a_1": "s1", "s2": None, "b_0": "s2"}, {"a_0": "p", "a_1": "q", "b_0": "q"}, {"a_1"},
                 id="another_dispatch"),
    # a_2 has r, which nobody dispatches again, and goes on from a_1.
    pytest.param({"s1": None, "a_0": "s1", "a_1": "s1", "a_2": "s1", "s2": None, "a_3": "s2"},
                 {"a_0": "p", "a_1": "q", "a_2": "r", "a_3": "q"}, set(), id="a_later_roll_stays"),
    # st realizes p itself, and the dispatch that it contains realizes p again: the later rolls follow the plan of st.
    pytest.param({"st_0": None, "a_0": "st_0"}, {"st_0": "p", "a_0": "p"}, set(), id="a_plan_above_its_dispatch"),
    pytest.param({"a_0": None, "b_0": None}, {"a_0": "p", "b_0": "p"}, set(), id="not_contained"),
    # inv is no rolling solve, and it may decide investments.
    pytest.param({"s1": None, "inv_0": "s1", "s2": None, "a_0": "s2"}, {"inv_0": "p", "a_0": "p"}, set(), id="may_not_go"),
    pytest.param({"s1": None, "a_0": "s1", "s2": None, "a_1": "s2"}, {"a_0": "p", "a_1": "q"}, set(), id="nothing_shared"),
])
def test_rolls_that_a_later_run_replaces(parent, times, gone):
    """*times*: the period, 2 steps long, that each sub-solve is to realize, for two rolls in one period one step each."""
    order = {solve: list(times.values())[:i].count(period) for i, (solve, period) in enumerate(times.items())}
    halves = {"a_1", "a_2"} if times.get("a_1") == times.get("a_2") else set()
    lists = {solve: {times[solve]: _window(*((order[solve] + 1,) * 2 if solve in halves else (1, 2)))} if solve in times else {}
             for solve in parent}
    overlaps = resolve_realized_dispatch_overlap(lists)
    complete = {solve: solve.split("_")[0] for solve in parent}
    assert replaced_rolls(list(parent), overlaps, lambda s: bool(lists[s]), parent, complete, lambda cs: cs != "inv") == gone


def test_the_log_names_the_rolls_that_are_left_out():
    """s1 (p, q) and s2 (q) above a, and s3 (r) above a and s4 (r) above b.  The roll a_2 of s1 stays."""
    parent = {"s1_0": None, "a_0": "s1_0", "a_1": "s1_0", "a_2": "s1_0", "s2_0": None, "a_3": "s2_0", "s3_0": None, "a_4": "s3_0",
              "s4_0": None, "b_0": "s4_0"}
    complete = {solve: solve.split("_")[0] for solve in parent}
    overlaps = [DispatchOverlap("a_0", "a_3", "q", 2), DispatchOverlap("a_1", "a_3", "q", 1), DispatchOverlap("a_1", "a_3", "q2", 1),
                DispatchOverlap("a_2", "a_3", "q2", 3), DispatchOverlap("a_4", "b_0", "r", 2)]
    gone = {"a_0", "a_1", "a_4", "s3_0"}
    assert replaced_rolls_lines(gone, overlaps, parent, complete) == [
        "Not solved: 2 rolls of solve 'a' in 's1' (q, q2), because solve 'a' in 's2' dispatches the same time later",
        "Not solved: 1 roll of solve 'a' in 's3' (r), because solve 'b' in 's4' dispatches the same time later",
        "Not solved: 1 roll of solve 's3', because all the rolls in it are left out"]


def test_the_log_names_enough_levels_to_tell_the_solves_apart():
    """t1 and t2 both contain mid, which contains dp."""
    parent = {"t1_0": None, "mid_0": "t1_0", "dp_0": "mid_0", "dp_1": "mid_0", "t2_0": None, "mid_1": "t2_0", "dp_2": "mid_1"}
    complete = {solve: solve.split("_")[0] for solve in parent}
    overlaps = [DispatchOverlap("dp_0", "dp_2", "q", 2), DispatchOverlap("dp_1", "dp_2", "q", 1)]
    assert replaced_rolls_lines({"dp_0", "dp_1", "mid_0"}, overlaps, parent, complete) == [
        "Not solved: 2 rolls of solve 'dp' in 'mid' in 't1' (q), because solve 'dp' in 'mid' in 't2' dispatches the same time later",
        "Not solved: 1 roll of solve 'mid' in 't1', because all the rolls in it are left out"]


def test_a_roll_that_keeps_a_part_of_its_time_stays():
    """a_1 has the end of p, which nobody else realizes, and the start of q."""
    parent = {"s1": None, "a_0": "s1", "a_1": "s1", "a_2": "s1", "s2": None, "a_3": "s2"}
    lists = {"s1": {}, "a_0": {"p": _window(1, 2)}, "a_1": {"p": _window(3, 3), "q": _window(1, 1)}, "a_2": {"q": _window(2, 3)},
             "s2": {}, "a_3": {"q": _window(1, 3)}}
    overlaps = resolve_realized_dispatch_overlap(lists)
    complete = {solve: solve.split("_")[0] for solve in parent}
    assert replaced_rolls(list(parent), overlaps, lambda s: bool(lists[s]), parent, complete, lambda _cs: True) == {"a_2"}
