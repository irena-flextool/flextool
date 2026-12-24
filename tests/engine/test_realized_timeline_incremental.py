"""The realized timeline reads each roll's end states and running totals from what the reads before it found
(``solve/_realized_timeline.py``: a level's chain of ends, a running fold per total), so a rolling solve's
bookkeeping does not grow with the square of its roll count.  These sequences pin that the incremental reads give
what a read from every write gives: a rolling sequence, readers out of order, an end left out and taken later, a
replaced end, interleaved nesting levels, and totals read before, after and out of order.

Synthetic clock: periods p1 < p2, step tNN at hour NN.  Expected values by hand from the writes.
"""
from __future__ import annotations

import polars as pl

from flextool.engine.solve._realized_timeline import Cell, RealizedEnd, RealizedTimeline


def _place(period: str, step: str, duration: float) -> Cell:
    return Cell(period, int(period[1:]), float(step[1:]), float(duration))


def _end(levels: dict, step: "str | None", period: str = "p1") -> RealizedEnd:
    state = pl.DataFrame({"node": list(levels), "value": list(levels.values())},
                         schema={"node": pl.Utf8, "value": pl.Float64})
    return RealizedEnd(
        roll_end_state=state,
        roll_end_step=(None if step is None else
                       pl.DataFrame({"period": [period], "step": [step], "duration": [1.0]})))


def _levels(end: RealizedEnd) -> "list | None":
    return None if end.roll_end_state is None else end.roll_end_state.rows()


def _step(end: RealizedEnd) -> "str | None":
    return None if end.roll_end_step is None else end.roll_end_step["step"][0]


def test_rolling_ends_continue_per_node_from_the_latest_holder() -> None:
    """r0 ends at t00 with s 1; r1 at t01 with s 2, x 5; r2 at t02 with x null (read 0.0); r3 realizes t03 without a
    storage state; r4 ends at t04 with s 7.  Each roll starts at the hour after the one before ends:
    r1 reads s 1; r2 reads s 2, x 5; r3 reads s 2, x 0; r4 the same, its step group from r3 (t03); r5 reads s 7, x 0
    and continues the step of r4."""
    tl = RealizedTimeline(_place)
    writes = [{"s": 1.0}, {"s": 2.0, "x": 5.0}, {"x": None}, {}, {"s": 7.0}]
    got = []
    for k in range(6):
        tl.start(f"r{k}")
        read = tl.state_at(f"r{k}", ("p1", f"t{k:02d}"))
        got.append((_levels(read), _step(read)))
        if k < len(writes):
            tl.write_end(_end(writes[k], f"t{k:02d}"))
    assert got == [
        (None, None),
        ([("s", 1.0)], "t00"),
        ([("s", 2.0), ("x", 5.0)], "t01"),
        ([("s", 2.0), ("x", 0.0)], "t02"),
        ([("s", 2.0), ("x", 0.0)], "t03"),
        ([("s", 7.0), ("x", 0.0)], "t04"),
    ]
    assert [w.writer for w in tl.ends_read("r5")] == ["r0", "r1", "r2", "r3", "r4"]
    assert [w.writer for w in tl.ends_read("r2")] == ["r0", "r1"]
    # what r2 continues each node from, and its writes as a set of write numbers
    assert {n: w.writer for n, w in tl.levels_read("r3").items()} == {"s": "r1", "x": "r2"}
    assert tl.level_end("r3", "x").writer == "r2"
    assert tl.level_end("r3", "y") is None
    seqs = tl.seqs_read("r2")
    r0, r1, r2 = (tl.end_write(f"r{k}").seq for k in range(3))
    assert r0 in seqs and r1 in seqs and r2 not in seqs
    assert sorted(seqs) == [r0, r1]
    assert sorted(tl.seqs_read("r2", also=r2)) == [r0, r1, r2]
    assert sorted(tl.seqs_read("r2").at_least(r1)) == [r1]
    assert not tl.seqs_read("r0")


def test_readers_out_of_order_and_an_end_taken_later(coded_log) -> None:
    """a ends at t10 (s 1), b starts at t11 and reads it; c ends at t20 (s 3); d starts at t05: neither end lies
    before it (W-0502 for a and c), it reads nothing; e starts at t30 and reads both (s 3); f starts at t12, before
    c's end: it reads a only (s 1), c is left out (W-0502); g starts at t31 and takes c again (s 3)."""
    tl = RealizedTimeline(_place)
    order = [("a", "t00", {"s": 1.0}, "t10"), ("b", "t11", None, None), ("c", "t12", {"s": 3.0}, "t20"),
             ("d", "t05", None, None), ("e", "t30", None, None), ("f", "t12", None, None),
             ("g", "t31", None, None)]
    got = {}
    for solve, first, levels, end in order:
        tl.start(solve)
        got[solve] = _levels(tl.state_at(solve, ("p1", first)))
        if levels is not None:
            tl.write_end(_end(levels, end))
    assert got == {"a": None, "b": [("s", 1.0)], "c": [("s", 1.0)], "d": None, "e": [("s", 3.0)],
                   "f": [("s", 1.0)], "g": [("s", 3.0)]}
    assert [w.writer for w in tl.ends_read("f")] == ["a"]
    assert [w.writer for w in tl.ends_read("g")] == ["a", "c"]
    out = coded_log()
    # one warning per reader, naming every end it leaves out: d (a, c), f (c)
    assert "solve 'd' starts; not carried ('a') [W-0502]" in out and "W-0502 also in solve 'd': c" in out, out
    assert "solve 'f' starts; not carried ('c') [W-0502]" in out, out
    assert out.count("[W-0502]") == 2, out


def test_a_replaced_end_leaves_the_later_readers() -> None:
    """a writes s 1 at t10; b reads it; a writes again (the final solve after a Benders investment solve) s 2 at t10,
    replacing its first end; c reads s 2 from the second write; b keeps what it read."""
    tl = RealizedTimeline(_place)
    tl.start("a")
    tl.write_end(_end({"s": 1.0}, "t10"))
    first = tl.end_write("a").seq
    tl.start("b")
    assert _levels(tl.state_at("b", ("p1", "t11"))) == [("s", 1.0)]
    tl.write_end(_end({"s": 2.0}, "t10"), solve="a")
    tl.start("c")
    assert _levels(tl.state_at("c", ("p1", "t11"))) == [("s", 2.0)]
    assert [w.seq for w in tl.ends_read("c")] == [tl.end_write("a").seq]
    assert [w.seq for w in tl.ends_read("b")] == [first]


def test_interleaved_levels_keep_their_own_chains() -> None:
    """U1 (level 0) contains N1, N2 (level 1): N1 ends t05 with s 1, N2 ends t10 with s 2, then U1 ends t10 with s 3.
    U2 (level 0, from t11) reads every level: U1's s 3.  N3 (level 1, in U2, from t11) reads levels 1 and deeper:
    N2's s 2, not U1's.  N3 ends t11 with s 4: N4 (level 1, from t12) reads it, and so does U3 (level 0, from t13):
    N3's end was written after U1's."""
    tl = RealizedTimeline(_place, parent_roll={"U1": None, "N1": "U1", "N2": "U1", "U2": None, "N3": "U2",
                                               "N4": "U2", "U3": None})
    got = {}

    def run(solve, first, levels=None, end=None):
        tl.start(solve)
        got[solve] = _levels(tl.state_at(solve, ("p1", first)))
        if levels is not None:
            tl.write_end(_end(levels, end), solve=solve)

    tl.start("U1")
    tl.state_at("U1", ("p1", "t01"))
    run("N1", "t01", {"s": 1.0}, "t05")
    run("N2", "t06", {"s": 2.0}, "t10")
    tl.write_end(_end({"s": 3.0}, "t10"), solve="U1")
    run("U2", "t11")
    run("N3", "t11", {"s": 4.0}, "t11")
    run("N4", "t12")
    run("U3", "t13")
    assert got == {"N1": None, "N2": [("s", 1.0)], "U2": [("s", 3.0)], "N3": [("s", 2.0)], "N4": [("s", 4.0)],
                   "U3": [("s", 4.0)]}


def _co2(value: float, represented: "float | None" = 1.0) -> pl.DataFrame:
    return pl.DataFrame([("g", "p1", value, represented)], orient="row",
                        schema={"group": pl.Utf8, "period": pl.Utf8, "value": pl.Float64, "represented": pl.Float64})


def test_totals_read_as_they_grow_and_out_of_order() -> None:
    """Rolls add 0.1, 0.2, 0.3 t; each reads what the rolls before it added, the run the whole after each write:
    0.1, 0.1 + 0.2 = 0.30000000000000004, + 0.3 = 0.6000000000000001 (the same additions in the same order as one
    fold).  A sibling of r1 reads what r1 could (0.1) after the fold went further; the next roll reads on."""
    tl = RealizedTimeline(_place, siblings={"d1": "r1"})
    read, after = [], []
    for k, value in enumerate((0.1, 0.2, 0.3)):
        tl.start(f"r{k}")
        frame = tl.total("co2", solve=f"r{k}")
        read.append(None if frame is None else frame["value"][0])
        tl.write_total("co2", _co2(value))
        after.append(tl.total("co2")["value"][0])
    assert read == [None, 0.1, 0.30000000000000004]
    assert after == [0.1, 0.30000000000000004, 0.6000000000000001]
    tl.start("d1")
    assert tl.total("co2", solve="d1").rows() == [("g", "p1", 0.1, 1.0)]
    tl.start("r3")
    assert tl.total("co2", solve="r3").rows() == [("g", "p1", 0.6000000000000001, 3.0)]


def test_scoped_totals_fold_per_instance() -> None:
    """Instances A and B alternate: A draws 1 then 3 MWh, B 2 MWh.  A's second roll reads 1, B's second 2, A's third
    1 + 3 = 4; the unscoped flow group of every roll adds regardless."""
    tl = RealizedTimeline(_place, scope_of={"a0": "A", "b0": "B", "a1": "A", "b1": "B", "a2": "A"})
    use = {"node": pl.Utf8, "period": pl.Utf8, "value": pl.Float64}
    got = {}
    for solve, drawn in (("a0", 1.0), ("b0", 2.0), ("a1", 3.0), ("b1", None), ("a2", None)):
        tl.start(solve)
        frame = tl.total("storage_usage", solve=solve, scope=tl.scope(solve))
        got[solve] = None if frame is None else frame["value"][0]
        if drawn is not None:
            tl.write_total("storage_usage", pl.DataFrame([("s", "p1", drawn)], schema=use, orient="row"))
    assert got == {"a0": None, "b0": None, "a1": 1.0, "b1": 2.0, "a2": 4.0}
    assert tl.total("storage_usage", scope="B").rows() == [("s", "p1", 2.0)]
