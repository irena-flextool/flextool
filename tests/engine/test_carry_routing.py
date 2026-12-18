"""The routing rule of the end states carried between sub-solves (``RealizedTimeline.state_at``,
``flextool.engine.solve._realized_timeline``), on synthetic solve trees: no LP, no database.

A sub-solve continues from the latest end realised before it at its own nesting level or deeper; a level's first
appearance has none (fix_start); a realised-dispatch sibling starts where its parent starts, or after the dispatch its
parent realised when it starts later.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import polars as pl
import pytest

from flextool.engine.solve._carry_routing import make_position, make_time_index, with_end_position
from flextool.engine.solve._realized_timeline import Cell, RealizedEnd, RealizedTimeline


def _end(value: float, step: tuple[str, str], node: str = "s") -> RealizedEnd:
    return RealizedEnd(
        roll_end_state=pl.DataFrame({"node": [node], "value": [value]}),
        roll_end_step=pl.DataFrame({"period": [step[0]], "step": [step[1]], "duration": [1.0]}))


def _place(period: str, step: str, duration: float) -> Cell:
    """Synthetic time: periods p1 < p2 < …, steps tNN at hour NN."""
    return Cell(period, int(period[1:]), float(step[1:]), float(duration))


def _timeline(parent_roll: dict, siblings: "dict | None" = None) -> RealizedTimeline:
    return RealizedTimeline(_place, siblings=siblings, parent_roll=parent_roll)


def _value(frame, node: str = "s"):
    return None if frame is None else frame.filter(pl.col("node") == node)["value"][0]


def _run(timeline, order, realised, firsts):
    """Run ``order``; each sub-solve writes ``realised[solve]`` = (value, end step) after it; returns the carry
    each sub-solve got."""
    got = {}
    for solve in order:
        timeline.start(solve)
        got[solve] = _value(timeline.state_at(solve, firsts[solve]).roll_end_state)
        if solve in realised:
            timeline.write_end(_end(*realised[solve]), solve=solve)
    return got


def test_top_level_sequence_continues():
    """y1 → y2 → y3, each realising its own period: every later solve takes the previous solve's end."""
    router = _timeline({"y1": None, "y2": None, "y3": None})
    got = _run(router, ["y1", "y2", "y3"],
               {"y1": (10.0, ("p1", "t48")), "y2": (20.0, ("p2", "t48")), "y3": (30.0, ("p3", "t48"))},
               {"y1": ("p1", "t01"), "y2": ("p2", "t01"), "y3": ("p3", "t01")})
    assert got == {"y1": None, "y2": 10.0, "y3": 20.0}


def test_rolling_under_rolling():
    """Storage rolls S0, S1 (level 0, realising nothing) ⊃ dispatch rolls D0–D3 (level 1, two per storage roll):
    D0 is the first of its level; D1 takes D0; S1 takes D1 (upward feedback); D2 (the first child of S1) takes D1;
    D3 takes D2."""
    parent = {"S0": None, "S1": None, "D0": "S0", "D1": "S0", "D2": "S1", "D3": "S1"}
    router = _timeline(parent)
    assert [router.nesting_level(s) for s in ("S0", "D0", "D3")] == [0, 1, 1]
    got = _run(router, ["S0", "D0", "D1", "S1", "D2", "D3"],
               {"D0": (1.0, ("p1", "t06")), "D1": (2.0, ("p1", "t12")), "D2": (3.0, ("p1", "t18")),
                "D3": (4.0, ("p1", "t24"))},
               {"S0": ("p1", "t01"), "D0": ("p1", "t01"), "D1": ("p1", "t07"), "S1": ("p1", "t13"),
                "D2": ("p1", "t13"), "D3": ("p1", "t19")})
    assert got == {"S0": None, "D0": None, "D1": 1.0, "S1": 2.0, "D2": 2.0, "D3": 3.0}


def _window_end(step: tuple[str, str], flows: dict, limit: "float | None" = None,
                start: "float | None" = None) -> RealizedEnd:
    """An end at ``step`` with the realized part of the window 0 of flow group fg: ``flows`` {step: MWh} (1 h each),
    the limit when this solve resolved it, the window start state when it resolved one."""
    key = ("max_window_flow", "fg", "p1", 0.0)
    out = _end(0.0, step)
    out.series = {"window_flow": [(key, "p1", t, 1.0, v) for t, v in flows.items()],
                  "window_hours": [(key, "p1", t, 1.0, 1.0) for t in flows]}
    if limit is not None:
        out.series["window_limit"] = [(key, "p1", min(flows), 0.0, limit)]
    if start is not None:
        out.series["window_start"] = [(("node", "s", "p1", 0.0), "p1", min(flows), 0.0, start)]
    return out


def test_window_realized_follows_the_realised_dispatch_of_nested_rolls():
    """The realised part of a window is read through the ends a solve continues from, as the storage state is.
    Upper rolls U0, U1 (level 0) ⊃ dispatch rolls D0, D1 (level 1) in U0.  U0 realises t01-t12 with its own plan of
    the window (12 × 10 = 120 MWh, limit 10, start state 7); D0 and D1 then dispatch t01-t06 (5+5+5+5+10+10 = 40 MWh,
    limit 8, start state 3: the first of its level resolves its own) and t07-t12 (5+5+10+10+10+10 = 50 MWh).  D0 reads
    nothing (U0 is shallower), D1 reads D0's 40 MWh / 6 h; U1 (t13...) reads what was dispatched, not U0's plan: D0's
    and D1's cells replace U0's hours, 90 MWh / 12 h, D0's limit and start state (the latest written)."""
    from flextool.engine.solve._realized_windows import carried_frames

    parent = {"U0": None, "U1": None, "D0": "U0", "D1": "U0"}
    router = _timeline(parent)
    hours = [f"t{h:02d}" for h in range(1, 13)]
    got = {}
    for solve, first, realised in (
            ("U0", ("p1", "t01"), _window_end(("p1", "t12"), dict.fromkeys(hours, 10.0), 10.0, 7.0)),
            ("D0", ("p1", "t01"), _window_end(("p1", "t06"), dict(zip(hours[:6], [5.0] * 4 + [10.0] * 2)), 8.0, 3.0)),
            ("D1", ("p1", "t07"), _window_end(("p1", "t12"), dict(zip(hours[6:], [5.0] * 2 + [10.0] * 4)))),
            ("U1", ("p1", "t13"), None)):
        router.start(solve)
        router.state_at(solve, first)
        frames = carried_frames(router, solve)
        part, start = frames["window_realized"], frames["window_start_state"]
        got[solve] = (None if part is None else part.select("value", "hours", "limit").row(0),
                      None if start is None else start["value"][0])
        if realised is not None:
            router.write_end(realised, solve=solve)
    assert got == {"U0": (None, None), "D0": (None, None), "D1": ((40.0, 6.0, 8.0), 3.0),
                   "U1": ((90.0, 12.0, 8.0), 3.0)}


def test_a_window_started_anew_does_not_continue_the_part_before_it():
    """U0 (level 0) realises t07-t12 of window 0 (10 MWh/h, limit 10).  The dispatch level first appears in U1: D0
    cannot see U0's end, starts the window anew (its own limit 8) and realises t13-t18 (5 MWh/h); D1 continues it
    with t19-t24.  U2 reads the part D0 and D1 realised, 60 MWh / 12 h (as D1 handed it over), not U0's hours too."""
    from flextool.engine.solve._realized_windows import carried_frames

    router = _timeline({"U0": None, "U1": None, "U2": None, "D0": "U1", "D1": "U1"})
    steps = [f"t{h:02d}" for h in range(7, 25)]
    for solve, first, realised in (
            ("U0", ("p1", "t07"), _window_end(("p1", "t12"), dict.fromkeys(steps[:6], 10.0), 10.0)),
            ("U1", ("p1", "t13"), None),
            ("D0", ("p1", "t13"), _window_end(("p1", "t18"), dict.fromkeys(steps[6:12], 5.0), 8.0)),
            ("D1", ("p1", "t19"), _window_end(("p1", "t24"), dict.fromkeys(steps[12:], 5.0)))):
        router.start(solve)
        router.state_at(solve, first)
        if realised is not None:
            router.write_end(realised, solve=solve)
    router.start("U2")
    router.state_at("U2", ("p1", "t25"))
    part = carried_frames(router, "U2")["window_realized"]
    assert part.select("value", "hours", "limit").row(0) == (60.0, 12.0, 8.0)


def _holding_end(step: tuple[str, str], levels: dict, history: dict) -> RealizedEnd:
    """An end at ``step`` with storage levels ``levels`` {node: MWh} and the holding history ``history`` {node:
    (from_hour, baseline, [(step, q_in, lnk, duration)], first_hour)} (p1; ``first_hour`` when the end continues the
    history it read from that hour back, else None)."""
    out = _end(0.0, step)
    out.roll_end_state = pl.DataFrame({"node": list(levels), "value": list(levels.values())})
    out.holding_end = pl.DataFrame([(n, "p1", f, b, first is not None, first)
                                    for n, (f, b, _c, first) in history.items()],
                                   schema={"node": pl.Utf8, "period": pl.Utf8, "from_hour": pl.Float64,
                                           "baseline": pl.Float64, "continues": pl.Boolean,
                                           "first_hour": pl.Float64}, orient="row")
    out.series = {q: [((n, "p1"), "p1", t, dur, (q_in if q == "holding_in" else 0.0 if q == "holding_out" else lnk))
                      for n, (_f, _b, cells, _first) in history.items() for t, q_in, lnk, dur in cells]
                  for q in ("holding_in", "holding_out", "holding_lnk")}
    return out


def test_parent_realising_its_window_is_not_a_child_start():
    """A parent that realises its own window (level 0) does not start its child (level 1): the child's level appears
    for the first time; and the parent's realised end lies after the child's start anyway."""
    router = _timeline({"P": None, "C": "P"})
    got = _run(router, ["P", "C"], {"P": (9.0, ("p1", "t48"))}, {"P": ("p1", "t01"), "C": ("p1", "t01")})
    assert got == {"P": None, "C": None}


def test_sibling_starts_where_its_parent_starts():
    """Rolling separate_dispatch: uc_k and its realised-dispatch sibling disp_k both continue from disp_{k−1}; disp_k
    never takes uc_k's end-of-window state (recorded after uc_k, before disp_k)."""
    parent = {"uc0": None, "d0": None, "uc1": None, "d1": None}
    router = _timeline(parent, siblings={"d0": "uc0", "d1": "uc1"})
    got = _run(router, ["uc0", "d0", "uc1", "d1"],
               {"uc0": (100.0, ("p1", "t24")), "d0": (7.0, ("p1", "t24")), "uc1": (200.0, ("p1", "t48")),
                "d1": (8.0, ("p1", "t48"))},
               {"uc0": ("p1", "t01"), "d0": ("p1", "t01"), "uc1": ("p1", "t25"), "d1": ("p1", "t25")})
    assert got == {"uc0": None, "d0": None, "uc1": 7.0, "d1": 7.0}


def test_sibling_starting_after_its_parents_dispatch_continues_from_it():
    """The realization of an investment solve starts at the reveal (p2) when the investment solve realized p1 itself:
    the sibling continues from the parent's p1 end (as a later solve does), while a sibling over its parent's own
    window still does not (the parent's end lies at or after its start)."""
    router = _timeline({"inv": None, "real": None}, siblings={"real": "inv"})
    got = _run(router, ["inv", "real"], {"inv": (40.0, ("p1", "t02"))}, {"inv": ("p1", "t01"), "real": ("p2", "t03")})
    assert got == {"inv": None, "real": 40.0}
    router = _timeline({"inv": None, "real": None}, siblings={"real": "inv"})
    got = _run(router, ["inv", "real"], {"inv": (40.0, ("p1", "t02"))}, {"inv": ("p1", "t01"), "real": ("p1", "t01")})
    assert got == {"inv": None, "real": None}


def test_per_node_latest():
    """Per node, the value of the latest entry holding it."""
    router = _timeline({"a": None, "b": None, "c": None})
    router.start("a")
    router.write_end(RealizedEnd(roll_end_state=pl.DataFrame({"node": ["x", "y"], "value": [1.0, 2.0]}),
                                 roll_end_step=pl.DataFrame({"period": ["p1"], "step": ["t10"]})))
    router.start("b")
    router.write_end(RealizedEnd(roll_end_state=pl.DataFrame({"node": ["x"], "value": [3.0]}),
                                 roll_end_step=pl.DataFrame({"period": ["p2"], "step": ["t10"]})))
    router.start("c")
    frame = router.state_at("c", ("p3", "t01")).roll_end_state
    assert frame.rows() == [("x", 3.0), ("y", 2.0)]


def test_entry_not_before_the_start_is_not_carried(coded_log):
    """Routing guard: an entry whose realised end is not before the consumer's first step (a re-solve of the same
    time) is not carried, with a warning naming both solves."""
    router = _timeline({"a": None, "b": None})
    got = _run(router, ["a", "b"], {"a": (5.0, ("p1", "t48"))}, {"a": ("p1", "t01"), "b": ("p1", "t01")})
    assert got == {"a": None, "b": None}
    assert "Warning: a realised state ends after solve 'b' starts; not carried ('a') [W-0502]" in coded_log()


def test_level_first_appearing_later_warns(coded_log):
    """y1 (level 0, realised) then I2 (level 0) ⊃ D2 (level 1): I2 continues from y1, D2 is the first of its level
    and starts from fix_start (owner rule) — visible as a warning."""
    router = _timeline({"y1": None, "I2": None, "D2": "I2"})
    got = _run(router, ["y1", "I2", "D2"], {"y1": (4.0, ("p1", "t48"))},
               {"y1": ("p1", "t01"), "I2": ("p2", "t01"), "D2": ("p2", "t01")})
    assert got == {"y1": None, "I2": 4.0, "D2": None}
    out = coded_log()
    assert "Warning: solve 'D2' starts a level: storage not from the higher level ('s') [W-0503]" in out, out
    assert "solve 'y1' realised" in out


def test_registry_is_per_run():
    """Two realized timelines (two runs) share nothing."""
    first = _timeline({"a": None})
    first.start("a")
    first.write_end(_end(1.0, ("p1", "t10")))
    second = _timeline({"a": None})
    second.start("a")
    assert second.state_at("a", ("p2", "t01")).roll_end_state is None


def test_position_uses_the_base_timeline_and_branch_anchor():
    """Steps of an aggregated solve (6-h timeline) and of an hourly solve compare by their base-timeline index; a
    stochastic branch period ranks with the period it branches from."""
    E = SimpleNamespace
    hourly = [E(timestep=f"t{i:02d}", index=i - 1, duration="1") for i in range(1, 13)]
    six = [E(timestep="t01", index=0, duration="6"), E(timestep="t07", index=1, duration="6")]
    pos = make_position(
        ["agg", "hour"], {"agg": {"p1": six}, "hour": {"p1": hourly, "p1_hi": hourly[6:]}},
        {"hour": [("p1", "p1"), ("p1", "p1_hi")]},
        complete_solve={"agg": "agg", "hour": "hour"},
        timesets_used_by_solves={"agg": [("p1", "ts6")], "hour": [("p1", "ts1"), ("p1_hi", "ts1")]},
        timesets__timeline={"ts6": "tl6", "ts1": "tl"},
        timelines={"tl": [(f"t{i:02d}", 1.0) for i in range(1, 13)], "tl6": [("t01", 6.0), ("t07", 6.0)]},
        original_timeline={"tl6": "tl"})
    assert pos("p1", "t07") == (0, 6)
    assert pos("p1", "t06") < pos("p1", "t07") < pos("p1", "t08")
    assert pos("p1_hi", "t09") == pos("p1", "t09")
    assert pos("p9", "t01") is None


def test_end_of_places_a_step_end_on_the_base_timeline():
    """end_of: where a step ends on the base timeline.  The 6-h step t07 of the aggregated solve starts at base
    index 6 and ends at 6 + 6 = 12; the hourly t12 starts at 11 and ends at 12, so the two ends compare equal.  A
    duration that does not cover whole base steps (2.5 h of 1-h steps) has no end; a branch period carries its own
    name; a step two solves place on different base indices has no end."""
    E = SimpleNamespace
    hourly = [E(timestep=f"t{i:02d}", index=i - 1, duration="1") for i in range(1, 13)]
    six = [E(timestep="t01", index=0, duration="6"), E(timestep="t07", index=1, duration="6")]
    index = make_time_index(
        ["agg", "hour"], {"agg": {"p1": six}, "hour": {"p1": hourly, "p1_hi": hourly[6:]}},
        {"hour": [("p1", "p1"), ("p1", "p1_hi")]},
        complete_solve={"agg": "agg", "hour": "hour"},
        timesets_used_by_solves={"agg": [("p1", "ts6")], "hour": [("p1", "ts1"), ("p1_hi", "ts1")]},
        timesets__timeline={"ts6": "tl6", "ts1": "tl"},
        timelines={"tl": [(f"t{i:02d}", 1.0) for i in range(1, 13)], "tl6": [("t01", 6.0), ("t07", 6.0)]},
        original_timeline={"tl6": "tl"})
    assert index.end_of("p1", "t07", 6.0) == (0, "tl", 12, None)
    assert index.end_of("p1", "t12", "1") == (0, "tl", 12, None)
    assert index.end_of("p1", "t01", 2.5) is None
    assert index.end_of("p1_hi", "t12", 1.0) == (0, "tl", 12, "p1_hi")
    assert index.end_of("p9", "t01", 1.0) is None
    step = pl.DataFrame({"period": ["p1"], "step": ["t12"], "duration": [1.0]})
    routed = with_end_position(step, index.end_of)
    assert routed.select("end_rank", "end_root", "end_index", "end_branch").row(0) == ("0", "tl", "12", "")
    clash = make_time_index(
        ["a", "b"], {"a": {"p1": hourly[:2]}, "b": {"p1": hourly[:2]}}, {},
        complete_solve={"a": "a", "b": "b"},
        timesets_used_by_solves={"a": [("p1", "ts1")], "b": [("p1", "tsx")]},
        timesets__timeline={"ts1": "tl", "tsx": "tlx"},
        timelines={"tl": [("t01", 1.0), ("t02", 1.0)], "tlx": [("t00", 1.0), ("t01", 1.0), ("t02", 1.0)]},
        original_timeline={})
    assert clash.end_of("p1", "t01", 1.0) is None


@pytest.mark.parametrize("end", [None, RealizedEnd(),
                                 RealizedEnd(roll_end_state=pl.DataFrame({"node": [], "value": []}))])
def test_no_realised_state_records_nothing(end):
    router = _timeline({"a": None, "b": None})
    router.start("a")
    router.write_end(end)
    router.start("b")
    assert router.state_at("b", ("p2", "t01")).roll_end_state is None


def test_warm_fingerprint_sees_the_carried_nodes():
    """The carried node set swaps start rows in or out (fix_start pin / carry terms): two sub-solves that differ only
    in it never share a warm LP (the fingerprint pre-filter already differs)."""
    from polar_high import Param

    from flextool.engine.solve._warm import _fingerprint

    def data(nodes):
        carry = None if nodes is None else Param(("n",), pl.DataFrame({"n": nodes, "value": [1.0] * len(nodes)}))
        return SimpleNamespace(p_roll_continue_state=carry)

    assert _fingerprint(data(None)) != _fingerprint(data(["battery"]))
    assert _fingerprint(data(["battery"])) != _fingerprint(data(["battery", "hydro"]))
    assert _fingerprint(data(["hydro", "battery"])) == _fingerprint(data(["battery", "hydro"]))


def test_step_group_comes_whole_from_the_latest_end_with_a_step():
    """The units online, ramp flows, step and online history come together from the latest end with a realised step:
    a later end without units online for a process leaves it without a carry (no mix of two ends); an end with a
    storage level but no step does not hide the earlier step group."""
    router = _timeline({"a": None, "b": None, "c": None, "d": None})
    online = pl.DataFrame({"process": ["g1", "g2"], "value": [1.0, 2.0]})
    router.start("a")
    router.write_end(RealizedEnd(roll_end_online=online,
                                 roll_end_step=pl.DataFrame({"period": ["p1"], "step": ["t10"], "duration": [1.0]})))
    router.start("b")
    router.write_end(RealizedEnd(roll_end_online=online.head(1),
                                 roll_end_step=pl.DataFrame({"period": ["p1"], "step": ["t20"], "duration": [1.0]})))
    router.start("c")
    router.write_end(RealizedEnd(roll_end_state=pl.DataFrame({"node": ["s"], "value": [5.0]})))
    router.start("d")
    got = router.state_at("d", ("p2", "t01"))
    assert got.roll_end_online.rows() == [("g1", 1.0)]
    assert got.end_step() == ("p1", "t20")
    assert _value(got.roll_end_state) == 5.0
    assert router.read("d") is got


def test_holding_history_follows_the_carried_level_per_node():
    """Per node the holding history of the end whose level the node continues from; none when that end has none."""
    from flextool.engine.solve._realized_windows import carried_frames

    router = _timeline({"a": None, "b": None, "c": None})
    router.start("a")
    router.write_end(_holding_end(("p1", "t09"), {"x": 1.0, "y": 2.0},
                                  {"x": (8.0, 0.0, [("t09", 1.0, 0.0, 1.0)], None),
                                   "y": (8.0, 0.0, [("t09", 2.0, 0.0, 1.0)], None)}))
    router.start("b")
    router.write_end(_holding_end(("p1", "t20"), {"x": 3.0}, {}))
    router.start("c")
    router.state_at("c", ("p2", "t01"))
    assert carried_frames(router, "c")["holding_history"].rows() == [("y", "p1", 9.0, 1.0, 2.0, 0.0, 0.0)]


def test_holding_history_chains_back_through_the_earlier_ends():
    """a realises to hour 10 and hands on the steps t07-t09 of y, z and w (q_in 1, 2, 3; lnk −0.1 each).  b realises
    t10-t11 (q_in 4, 5; lnk −0.2 each), its holding window back from hour 12 starting at hour 9.
    y: b's walk reached its first step (hour 10), which continued the history it read: c reads b's steps and a's that
    end after hour 9: t09 (3·e^{−0.4}), t10 (4·e^{−0.2}), t11 (5), b's baseline 6.
    z: b's walk stopped at a gap before t11 (it does not continue): b's t11 alone.
    w: b continued w without history (W-0668): its deviation 7 MWh, a cell of no duration at hour 10, is handed on
    decayed by b's steps (7·e^{−0.4}); a's steps are not read."""
    from flextool.engine.solve._realized_windows import carried_frames

    router = _timeline({"a": None, "b": None, "c": None})
    router.start("a")
    a_steps = [("t07", 1.0, -0.1, 1.0), ("t08", 2.0, -0.1, 1.0), ("t09", 3.0, -0.1, 1.0)]
    router.write_end(_holding_end(("p1", "t09"), {"y": 1.0, "z": 1.0, "w": 1.0},
                                  {n: (7.0, 5.0, a_steps, None) for n in ("y", "z", "w")}))
    router.start("b")
    router.state_at("b", ("p1", "t10"))
    b_steps = [("t10", 4.0, -0.2, 1.0), ("t11", 5.0, -0.2, 1.0)]
    router.write_end(_holding_end(("p1", "t11"), {"y": 2.0, "z": 2.0, "w": 2.0},
                                  {"y": (9.0, 6.0, b_steps, 10.0),
                                   "z": (9.0, 6.0, [("t11", 5.0, -0.2, 1.0)], None),
                                   "w": (9.0, 6.0, b_steps + [("t10", 7.0, 0.0, 0.0)], None)}))
    router.start("c")
    router.state_at("c", ("p1", "t12"))
    rows = carried_frames(router, "c")["holding_history"].rows()
    assert rows == [("w", "p1", 10.0, 0.0, pytest.approx(7.0 * math.exp(-0.4)), 0.0, 6.0),
                    ("w", "p1", 10.0, 1.0, pytest.approx(4.0 * math.exp(-0.2)), 0.0, 6.0),
                    ("w", "p1", 11.0, 1.0, 5.0, 0.0, 6.0),
                    ("y", "p1", 9.0, 1.0, pytest.approx(3.0 * math.exp(-0.4)), 0.0, 6.0),
                    ("y", "p1", 10.0, 1.0, pytest.approx(4.0 * math.exp(-0.2)), 0.0, 6.0),
                    ("y", "p1", 11.0, 1.0, 5.0, 0.0, 6.0),
                    ("z", "p1", 11.0, 1.0, 5.0, 0.0, 6.0)]


def test_a_later_end_of_the_same_sub_solve_replaces_its_earlier_one():
    """One end per sub-solve: the final solve after a Benders investment solve replaces the investment solve's end,
    its window series with it (t09 of the first write is gone: 5 MWh in t10 alone)."""
    from flextool.engine.solve._realized_windows import carried_frames

    router = _timeline({"a": None, "b": None})
    router.start("a")
    first = _window_end(("p1", "t10"), {"t09": 4.0, "t10": 1.0}, 9.0)
    first.roll_end_state = pl.DataFrame({"node": ["s"], "value": [1.0]})
    router.write_end(first)
    second = _window_end(("p1", "t10"), {"t10": 5.0}, 9.0)
    second.roll_end_state = pl.DataFrame({"node": ["s"], "value": [2.0]})
    router.write_end(second)
    router.start("b")
    assert _value(router.state_at("b", ("p2", "t01")).roll_end_state) == 2.0
    assert _value(router.written("a").roll_end_state) == 2.0
    assert carried_frames(router, "b")["window_realized"].select("value", "hours").row(0) == (5.0, 1.0)


def test_a_step_placed_on_two_timelines_still_orders_by_its_first_placement(coded_log):
    """Two solves put p1 on different base timelines (``tl`` t01..t03, ``tlx`` t00..t03): the clock places a step
    where ``position`` does (its first placement), so an end at t03 does not lie before a first step t01 and is not
    carried (W-0502), as with the base-timeline index."""
    from flextool.engine.solve._realized_timeline import clock_from_time_index

    E = SimpleNamespace
    steps = [E(timestep=f"t{i:02d}", index=i - 1, duration="1") for i in range(1, 4)]
    index = make_time_index(
        ["early", "late"], {"early": {"p1": steps}, "late": {"p1": steps}}, {},
        complete_solve={"early": "early", "late": "late"},
        timesets_used_by_solves={"early": [("p1", "ts1")], "late": [("p1", "tsx")]},
        timesets__timeline={"ts1": "tl", "tsx": "tlx"},
        timelines={"tl": [("t01", 1.0), ("t02", 1.0), ("t03", 1.0)],
                   "tlx": [("t00", 1.0), ("t01", 1.0), ("t02", 1.0), ("t03", 1.0)]},
        original_timeline={})
    timeline = RealizedTimeline(clock_from_time_index(index), parent_roll={"early": None, "late": None})
    assert timeline.point("p1", "t03") is not None
    got = _run(timeline, ["early", "late"], {"early": (5.0, ("p1", "t03"))},
               {"early": ("p1", "t01"), "late": ("p1", "t01")})
    assert got == {"early": None, "late": None}
    assert "not carried ('early') [W-0502]" in coded_log()
