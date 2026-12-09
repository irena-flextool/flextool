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

from flextool.engine.solve._realized_overlap import (
    check_period_total_on_split_periods,
    DispatchOverlap,
    InvestOverlap,
    effective_realized_invest_periods,
    find_realized_invest_overlaps,
    resolve_realized_dispatch_overlap,
    split_period_hours,
    warn_realized_dispatch_overlaps,
    warn_realized_invest_overlaps,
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


def test_split_period_hours_ignores_a_period_a_solve_does_not_realize():
    """s2 lists p1's steps but does not realize p1: only s1 realizes it, so nothing is split."""
    lists = {"s1": {"p1": _window(1, 2)}, "s2": {"p1": _window(3, 4)}}
    assert split_period_hours(lists, {"s1": "s1", "s2": "s2"}, {"s1": {"p1"}, "s2": set()}) == {}


def _period_total_cfg(enforcing: set[str]):
    from types import SimpleNamespace

    return SimpleNamespace(period_total_constraints=["gas_share"], period_total_enforcing_solves=set(enforcing))


def test_period_total_on_a_split_period_warns_for_the_solves_that_hold_a_part(caplog):
    """s1 holds p1 whole (t1-t4, 4 h) and p0; s2 re-realizes t3-t4 of p1: p1 is split (4 h).  s1's own 4 h are the
    whole period, so it writes the row; s2 holds a part: W-0598 for p1, the debug line names s2 only.  s1 enforces
    the constraint, so the run goes on."""
    split = {"s1": {"p1": 4.0}, "s2": {"p1": 4.0}}
    own = {"s1": {"p0": _window(1, 1), "p1": _window(1, 4)}, "s2": {"p1": _window(3, 4)}}
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        check_period_total_on_split_periods(_period_total_cfg({"s1", "s2"}), {}, {}, own)
        assert _warnings(caplog) == []
        check_period_total_on_split_periods(_period_total_cfg({"s1", "s2"}), split, {}, own)
    (msg,) = _warnings(caplog)
    assert msg == ("Warning: no period_total rows in the solves holding a part of period 'p1' ('gas_share') "
                   "[W-0598]")
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any("'s2'" in line and "'s1'" not in line for line in debug)


def test_period_total_held_only_in_parts_of_split_periods_is_an_error():
    """s1 holds t1-t2 of p1 and s2 t3-t4 (the run's 4 h): each holds only a part of its only period, so no solve
    writes the period_total rows and the run stops."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    split = {"s1": {"p1": 4.0}, "s2": {"p1": 4.0}}
    own = {"s1": {"p1": _window(1, 2)}, "s2": {"p1": _window(3, 4)}}
    with pytest.raises(FlexToolConfigError, match="no solve of the run enforces them"):
        check_period_total_on_split_periods(_period_total_cfg({"s1", "s2"}), split, {}, own)
